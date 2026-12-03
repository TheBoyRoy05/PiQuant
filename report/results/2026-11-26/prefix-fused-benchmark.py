import json
import statistics
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def fused_gemm(x, w, xs, ws, y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.program_id(0) * 32 + tl.arange(0, 32)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 64)
    acc = tl.full((32, 64), 0, tl.int32)
    for block in range(K // 64):
        col = block * 64 + k
        a = tl.load(x + m[:, None] * K + col[None, :], m[:, None] < M, 0)
        b = tl.load(w + n[None, :] * K + col[:, None])
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    row_scale = tl.load(xs + m, m < M, 0)
    weight_scale = tl.load(ws + n)
    scaled = acc.to(tl.float32) * row_scale[:, None] * weight_scale[None, :]
    tl.store(y + m[:, None] * N + n[None, :], scaled.to(tl.bfloat16), m[:, None] < M)

from torch.nn.functional import linear


def quantize_rows(tensor):
    values = tensor.float()
    scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    quantized = (values / scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


@torch.inference_mode()
def main(output):
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    tokens, hidden, width = 968, 2048, 16384
    x = torch.randn((tokens, hidden), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((width, hidden), device="cuda", dtype=torch.bfloat16) / hidden**0.5
    w8, w_scale = quantize_rows(w)
    packed = w8.T

    def bf16():
        return linear(x, w)

    def w8a8():
        x8, x_scale = quantize_rows(x)
        acc = torch._int_mm(x8, packed)
        return (acc.float() * x_scale * w_scale.T).to(torch.bfloat16)

    x8, x_scale = quantize_rows(x)

    def int8_gemm():
        return torch._int_mm(x8, packed)

    acc = int8_gemm()
    assert acc.dtype == torch.int32
    reference = x8[:32].float() @ w8[:128].float().T
    torch.testing.assert_close(acc[:32, :128].float(), reference, rtol=0, atol=0)
    bf16_sample = bf16()[:32, :128].float().contiguous()
    int8_sample = w8a8()[:32, :128].float().contiguous()
    assert torch.isfinite(int8_sample).all().item()
    delta = int8_sample - bf16_sample
    print("INT8 accumulator check passed; measuring steady-state latency", flush=True)

    def fused_w8a8():
        activations, scales = quantize_rows(x)
        output = torch.empty((tokens, width), device=x.device, dtype=torch.bfloat16)
        fused_gemm[(triton.cdiv(tokens, 32), width // 64)](
            activations, w8, scales, w_scale, output, tokens, width, hidden,
            num_warps=4, enable_fp_fusion=False,
        )
        return output

    torch.testing.assert_close(fused_w8a8(), w8a8(), rtol=0, atol=0)
    print("Fused output matches unfused W8A8", flush=True)


    calls = {"fused_w8a8": fused_w8a8, "bf16": bf16, "w8a8_with_scales": w8a8, "int8_gemm_only": int8_gemm}
    samples = {key: [] for key in calls}
    for _ in range(20):
        for call in calls.values():
            call()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(100):
        for key, call in calls.items():
            start.record()
            result = call()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end))
            del result

    summary = {
        key: {"median_ms": statistics.median(times), "p90_ms": sorted(times)[89]}
        for key, times in samples.items()
    }
    record = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "shape_mkn": [tokens, hidden, width],
        "fixture": "seeded synthetic BF16 input and weight, Gemma 2B prefix gate shape",
        "seed": 0,
        "mode": "eager",
        "warmup": 20,
        "iterations": 100,
        "weight_layout": list(packed.stride()),
        "sample_max_abs_error_vs_bf16": delta.abs().max().item(),
        "sample_relative_rmse_vs_bf16": (delta.norm() / bf16_sample.norm()).item(),
        "summary": summary,
        "calls_ms": samples,
    }
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
