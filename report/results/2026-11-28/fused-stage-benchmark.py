import json
import statistics
import sys
from pathlib import Path
from types import MethodType

import torch
import triton
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS

from fused_reference import fused_gemm, quantize_rows
from piquant.profile import POLICY, _load_policy, _synthetic_batch
from piquant.timing import Stage, _StageTimer


def make_forward(packed, weight_scale):
    def forward(module, values):
        if values.dtype != torch.bfloat16:
            raise TypeError(f"Expected BF16 activations, got {values.dtype}")
        n, k = packed.shape
        x = values.reshape(-1, k)
        m = x.shape[0]
        x8, scales = quantize_rows(x)
        output = torch.empty((m, n), device=x.device, dtype=values.dtype)
        fused_gemm[(triton.cdiv(m, 32), n // 64)](
            x8, packed, scales, weight_scale, output, m, n, k,
            num_warps=4, enable_fp_fusion=False,
        )
        if module.bias is not None:
            output.add_(module.bias)
        return output.reshape(*values.shape[:-1], n)

    return forward


@torch.inference_mode()
def main(path):
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    policy = _load_policy(POLICY, None, False)
    batch = _synthetic_batch(policy.config)
    model = policy.model
    language = model.paligemma_with_expert.paligemma.model.language_model
    projections = []
    for name, module in language.named_modules():
        if not isinstance(module, torch.nn.Linear) or not any(
            part in name.split(".") for part in ("self_attn", "mlp")
        ):
            continue
        if module.weight.dtype != torch.bfloat16 or any(size % 64 for size in module.weight.shape):
            raise ValueError(f"Unsupported projection {name}: {module.weight.shape} {module.weight.dtype}")
        weight, scale = quantize_rows(module.weight)
        projections.append((name, module, module.forward, MethodType(make_forward(weight, scale), module)))
    if not projections:
        raise RuntimeError("No language projections found")
    print(f"Packed {len(projections)} prefix projections", flush=True)

    config = policy.config
    noise = model.sample_noise(
        (batch[OBS_LANGUAGE_TOKENS].shape[0], config.chunk_size, config.max_action_dim), "cuda"
    )

    def run(quantized):
        for _, module, original, fused in projections:
            module.forward = fused if quantized else original
        return policy.predict_action_chunk(batch, noise=noise)

    baseline = run(False).float()
    candidate = run(True).float()
    if not torch.isfinite(candidate).all().item():
        raise RuntimeError("Nonfinite actions")
    diff = candidate - baseline
    error = {"max_abs": diff.abs().max().item(), "mean_abs": diff.abs().mean().item()}
    print(f"Paired action difference: {error}", flush=True)

    for _ in range(10):
        run(False)
        run(True)
    torch.cuda.synchronize()

    timer = _StageTimer()

    def identify_prefix(*args, inputs_embeds, **kwargs):
        prefix, suffix = inputs_embeds
        return Stage.LLM if prefix is not None and suffix is None else None

    timer.wrap(model.paligemma_with_expert, "forward", identify_prefix)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = {"bf16": [], "fused_w8a8_prefix": []}
    prefix_samples = {key: [] for key in samples}
    for pair in range(50):
        for mode in (False, True) if pair % 2 == 0 else (True, False):
            for _, module, original, fused in projections:
                module.forward = fused if mode else original
            start.record()
            policy.predict_action_chunk(batch, noise=noise)
            end.record()
            end.synchronize()
            key = "fused_w8a8_prefix" if mode else "bf16"
            samples[key].append(start.elapsed_time(end))
            prefix, = timer.read()[Stage.LLM]
            prefix_samples[key].append(prefix)

    summary = {mode: {"median_ms": statistics.median(times), "p90_ms": sorted(times)[44]}
               for mode, times in samples.items()}
    record = {
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "checkpoint": POLICY,
        "scope": "full eager policy call with fused W8A8 in language-prefix attention and MLP linears",
        "steps": config.num_inference_steps, "seed": 0, "warmup_pairs": 10,
        "projections": [name for name, *_ in projections], "action_error": error,
        "summary": summary, "calls_ms": samples,
        "prefix_calls_ms": prefix_samples,
        "prefix_summary": {mode: {"median_ms": statistics.median(times), "p90_ms": sorted(times)[44]}
                           for mode, times in prefix_samples.items()},
    }
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"full_policy": summary, "prefix": record["prefix_summary"]}, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
