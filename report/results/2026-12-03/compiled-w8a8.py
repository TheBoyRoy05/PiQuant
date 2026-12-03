"""Compare compiled pi0.5 BF16 and prefix W8A8 on a fixed GPU fixture."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from types import MethodType

import torch
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS

# The fused W8A8 helpers are archived with the 2026-11-28 runs, next to this folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2026-11-28"))
from benchmark import make_forward, quantize_rows  # noqa: E402
from piquant.profile import POLICY, _load_policy, _synthetic_batch


@torch.inference_mode()
def run(variant, output):
    torch.set_float32_matmul_precision("high")
    policy = _load_policy(POLICY, 10, True)
    if policy.config.compile_mode != "max-autotune":
        raise RuntimeError(f"Unexpected compile mode: {policy.config.compile_mode}")
    model = policy.model
    projections = []
    if variant == "w8a8":
        language = model.paligemma_with_expert.paligemma.model.language_model
        for name, layer in language.named_modules():
            if not isinstance(layer, torch.nn.Linear) or not any(
                part in name.split(".") for part in ("self_attn", "mlp")
            ):
                continue
            if layer.weight.dtype != torch.bfloat16 or any(size % 64 for size in layer.weight.shape):
                raise ValueError(f"Unsupported projection {name}: {layer.weight.shape} {layer.weight.dtype}")
            weight, scale = quantize_rows(layer.weight)
            layer.forward = MethodType(make_forward(weight, scale), layer)
            projections.append(name)
        if len(projections) != 126:
            raise RuntimeError(f"Expected 126 W8A8 projections, found {len(projections)}")

    torch.manual_seed(0)
    batch = _synthetic_batch(policy.config)
    config = policy.config
    noise = model.sample_noise(
        (batch[OBS_LANGUAGE_TOKENS].shape[0], config.chunk_size, config.max_action_dim), "cuda"
    )

    def predict():
        torch.compiler.cudagraph_mark_step_begin()
        return policy.predict_action_chunk(batch, noise=noise)

    print(f"{variant}: warmup with {config.compile_mode}", flush=True)
    for index in range(20):
        actions = predict()
        torch.cuda.synchronize()
        if index == 0:
            print(f"{variant}: first compiled call completed", flush=True)
    action_values = actions.float().cpu().tolist()
    if not torch.isfinite(actions).all().item():
        raise RuntimeError("Nonfinite actions")
    del actions

    print(f"{variant}: collecting 100 timed calls", flush=True)
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(100):
        start.record()
        predict()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))

    record = {
        "variant": variant,
        "checkpoint": POLICY,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "compile_mode": config.compile_mode,
        "seed": 0,
        "denoising_steps": config.num_inference_steps,
        "warmup_calls": 20,
        "projections": projections,
        "actions": action_values,
        "median_ms": statistics.median(samples),
        "p90_ms": sorted(samples)[math.ceil(len(samples) * 0.9) - 1],
        "calls_ms": samples,
        "cuda_graph_launch_events": None,
    }
    output.write_text(json.dumps(record, indent=2) + "\n")
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profiler:
            predict()
            torch.cuda.synchronize()
        record["cuda_graph_launch_events"] = [
            event.name for event in profiler.events() if "graphlaunch" in event.name.lower()
        ]
    except (RuntimeError, ImportError) as error:
        record["profiler_error"] = str(error)
    output.write_text(json.dumps(record, indent=2) + "\n")
    print({key: record[key] for key in ("variant", "median_ms", "p90_ms", "cuda_graph_launch_events")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("bf16", "w8a8"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.variant, args.output)
