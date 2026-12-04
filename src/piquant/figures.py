"""The Q1 report's figures, drawn as vector PDFs straight from the archived run records.

Run from the repository root: `uv run python -m piquant.figures`. It needs matplotlib, which the
LIBERO dependencies install on Linux.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # the figures only go to files
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("report/results")
OUT_DIR = Path("report/fig")

# Palette: muted colorblind-safe publication tones
C_GRAY = "#7f8c8d"
C_SLATE = "#4a6fa5"
C_BLUE = "#1f5a8a"
C_TEAL = "#1b9e77"
C_CORAL = "#d95f02"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            # TrueType instead of Type 3 fonts, which some PDF viewers render badly.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_latency_progression(out_dir: Path, preview_dir: Path | None) -> None:
    """Figure 2: eager, graph-replay and compiled latency on the RTX 3090, compiled on the RTX 5080."""
    cg = json.loads((RESULTS / "2026-11-26/cuda-graph-paired.json").read_text())
    r3090_bf16 = json.loads((RESULTS / "2026-12-03/compiled-bf16.json").read_text())
    r3090_w8a8 = json.loads((RESULTS / "2026-12-03/compiled-w8a8.json").read_text())
    r5080_bf16 = json.loads((RESULTS / "2026-12-03/rtx5080/compiled-bf16.json").read_text())
    r5080_w8a8 = json.loads((RESULTS / "2026-12-03/rtx5080/compiled-w8a8.json").read_text())

    eager_3090 = statistics.median(c["total"][0] for c in cg["eager_calls_ms"])
    graph_3090 = statistics.median(c["total"][0] for c in cg["graph_calls_ms"])
    c_bf16_3090 = r3090_bf16["median_ms"]
    c_w8a8_3090 = r3090_w8a8["median_ms"]
    c_bf16_5080 = r5080_bf16["median_ms"]
    c_w8a8_5080 = r5080_w8a8["median_ms"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.65, 1.0]}, sharey=True
    )

    # Panel A: RTX 3090
    labels_1 = ["Eager\nBF16", "Standalone\nCUDA Graph", "Compiled\nBF16", "Compiled\nFused W8A8"]
    vals_1 = [eager_3090, graph_3090, c_bf16_3090, c_w8a8_3090]
    colors_1 = [C_GRAY, C_SLATE, C_BLUE, C_TEAL]
    bars_1 = ax1.bar(labels_1, vals_1, color=colors_1, width=0.58, zorder=3)
    ax1.set_title("RTX 3090")
    ax1.set_ylabel("Median action-chunk latency (ms) ↓")
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax1.set_ylim(0, max(vals_1) * 1.18)

    for bar, val in zip(bars_1, vals_1):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 6,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    pct_3090 = (1.0 - c_w8a8_3090 / c_bf16_3090) * 100
    ax1.annotate(
        f"-{pct_3090:.1f}%\n({c_bf16_3090 / c_w8a8_3090:.2f}x)",
        xy=(3, c_w8a8_3090 + 26),
        xytext=(3, c_w8a8_3090 + 68),
        ha="center",
        fontsize=8.2,
        color=C_TEAL,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.1},
    )

    # Panel B: RTX 5080
    labels_2 = ["Compiled\nBF16", "Compiled\nFused W8A8"]
    vals_2 = [c_bf16_5080, c_w8a8_5080]
    colors_2 = [C_BLUE, C_TEAL]
    bars_2 = ax2.bar(labels_2, vals_2, color=colors_2, width=0.52, zorder=3)
    ax2.set_title("RTX 5080")
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    for bar, val in zip(bars_2, vals_2):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 6,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    pct_5080 = (1.0 - c_w8a8_5080 / c_bf16_5080) * 100
    ax2.annotate(
        f"-{pct_5080:.1f}%\n({c_bf16_5080 / c_w8a8_5080:.2f}x)",
        xy=(1, c_w8a8_5080 + 26),
        xytext=(1, c_w8a8_5080 + 68),
        ha="center",
        fontsize=8.2,
        color=C_TEAL,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.1},
    )

    fig.tight_layout()
    fig.savefig(out_dir / "latency_progression.pdf", bbox_inches="tight")
    if preview_dir:
        fig.savefig(preview_dir / "latency_progression.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_gate_projection(out_dir: Path, preview_dir: Path | None) -> None:
    """Figure 1: one gate projection in BF16, in INT8 alone, and in the two complete W8A8 paths."""
    data = json.loads((RESULTS / "2026-11-26/prefix-fused-benchmark.json").read_text())["summary"]
    bf16 = data["bf16"]["median_ms"]
    unfused = data["w8a8_with_scales"]["median_ms"]
    fused = data["fused_w8a8"]["median_ms"]
    int8_only = data["int8_gemm_only"]["median_ms"]

    labels = [
        "W8A8, separate rescale",
        "BF16 reference",
        "W8A8, fused Triton",
        "INT8 matmul only\n(prequantized)",
    ]
    vals = [unfused, bf16, fused, int8_only]
    colors = [C_CORAL, C_BLUE, C_TEAL, C_SLATE]

    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    y = range(len(labels))
    bars = ax.barh(y, vals, color=colors, height=0.56, zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Median latency (ms) ↓")
    ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)
    ax.axvline(bf16, color=C_BLUE, linestyle="--", linewidth=0.9, alpha=0.65, zorder=2)
    ax.set_xlim(0, max(vals) * 1.28)

    for bar, val in zip(bars, vals):
        delta = (val / bf16 - 1.0) * 100
        suffix = "" if abs(delta) < 0.05 else f"  ({delta:+.1f}%)"
        ax.text(
            val + 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f} ms{suffix}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if val in (bf16, fused) else "normal",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
            zorder=4,
        )

    fig.tight_layout()
    fig.savefig(out_dir / "gate_projection.pdf", bbox_inches="tight")
    if preview_dir:
        fig.savefig(preview_dir / "gate_projection.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()
    plot_latency_progression(args.out, args.preview_dir)
    plot_gate_projection(args.out, args.preview_dir)
    print(f"Wrote figures to {args.out}")


if __name__ == "__main__":
    main()
