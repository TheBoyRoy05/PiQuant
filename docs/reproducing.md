# Reproducing the Q1 report

Set up the environment as the [README](../README.md#setup) describes. The default `run.py` targets use the pinned checkpoint and settings in `config/`. Table 1, the success table, and both figures can be rebuilt on a CPU. Table 6 combines archived success and timing data. New timing runs and rollouts need Linux and an NVIDIA GPU. Latency depends on the GPU, and eager latency also depends on the host CPU.

## The command and record behind each table and figure

| Report | How to rerun it | Evidence |
|---|---|---|
| Table 1, floors | `uv run python -m piquant.roofline` | computed on the CPU |
| Table 2, stage latency | `piquant.profile` as in the README: eager, eager with `--steps 2`, and `--compile`. Use `--warmup 3 --iters 20` on the RTX 5080 and `--warmup 20 --iters 200` on the RTX 3090 Ti. | [RTX 5080 timing summary](https://github.com/TheBoyRoy05/PiQuant/pull/3) and [RTX 3090 Ti timing summary](https://github.com/TheBoyRoy05/PiQuant/pull/5) |
| Table 3, graph replay | `piquant.profile --cuda-graph --warmup 10 --iters 100` | `2026-11-26/cuda-graph-paired.json` |
| Table 3, compiled modes | `piquant.profile --compile --iters 100`, without and then with `--compile-mode max-autotune-no-cudagraphs` | `2026-11-26/max-autotune.json`, `2026-11-26/max-autotune-no-cudagraphs.json` |
| Table 4, LIBERO success | `uv run python run.py tables` rebuilds the table from records at `outputs/run/tables/success.tex`. Use `uv run python run.py eval` to rerun the rollouts. | `*-eval.json` files under `report/results/` |
| Figure 1, gate projection | `prefix-fused-benchmark.py` and `prefix-int8.py`, below | `2026-11-26/prefix-fused-benchmark.json`, `2026-11-26/prefix-int8.json` |
| Table 5, eager rows | `benchmark.py`, then `fused-stage-benchmark.py`, below | `2026-11-28/full-policy-latency.json`, `2026-11-28/fused-stage-latency.json` |
| Table 5 and Figure 2, compiled rows | `compiled-w8a8.py` with `bf16` and with `w8a8` on each GPU, below | `2026-12-03/compiled-*.json` for the RTX 3090, `2026-12-04/rtx3090ti/`, `2026-12-03/rtx5080/` |
| Figure 2, eager and graph bars | the Table 3 graph-replay run | `2026-11-26/cuda-graph-paired.json` |
| Table 6, success next to latency | combines Table 4's success with Table 5's compiled rows | the records of both |
| Section 3.4, adaRMS timing | `piquant.profile --compile --iters 30` with `--adarms` set to `fp32`, `bf16`, and `precomputed` | [RTX 5080 timing summary](https://github.com/TheBoyRoy05/PiQuant/pull/12#pullrequestreview-5930671709) |

Record filenames in the table are relative to `report/results/`. The Table 2 and Section 3.4 timing summaries are the available evidence for those measurements. The LaTeX tables in `report/` are maintained separately from the generated files under `outputs/run/`.

## LIBERO evaluations

`uv run python run.py eval` reruns both BF16 suites and each quantized condition listed in `config/eval.json`. Use `python run.py eval` in an activated conda environment. To run a wrapper directly, first export the pinned `PIQUANT_POLICY` as shown in the [README](../README.md#individual-commands). Set the suite to `libero_object` for the Object comparison:

```bash
export MUJOCO_GL=egl
flags=(
  "--policy.path=$PIQUANT_POLICY"
  --policy.compile_model=false --policy.n_action_steps=10
  --env.type=libero --env.task=libero_spatial --eval.batch_size=1 --eval.n_episodes=10 --seed=1000
)
PIQUANT_W8A8_TARGET=prefix uv run python -m piquant.w8a8 "${flags[@]}" <<< n                                    # simulated W8A8, or =expert
PIQUANT_W8A8_TARGET=prefix uv run python report/results/2026-11-28/w4a8-spatial-evaluate.py "${flags[@]}" <<< n # simulated W4A8, or =expert
uv run python report/results/2026-11-28/fused-spatial-evaluate.py "${flags[@]}" <<< n                          # fused INT8 W8A8, language prefix
uv run python report/results/2026-12-03/adarms-spatial-evaluate.py "${flags[@]}" <<< n                         # precomputed adaRMS
```

## INT8 benchmarks

`uv run python run.py gemm fused-eager fused-compiled` runs the three benchmark targets. To run the scripts directly, export the pinned `PIQUANT_POLICY` for the full-policy benchmarks and pass the path of the JSON record to write:

```bash
uv run python report/results/2026-11-26/prefix-int8.py projection.json
uv run python report/results/2026-11-26/prefix-fused-benchmark.py fused.json
uv run python report/results/2026-11-28/benchmark.py policy.json
uv run python report/results/2026-11-28/fused-stage-benchmark.py stages.json
uv run python report/results/2026-12-03/compiled-w8a8.py bf16 compiled-bf16.json
uv run python report/results/2026-12-03/compiled-w8a8.py w8a8 compiled-w8a8.json
```

## Figures

Redraw both figures from the records in `report/results/` into `report/fig/`. This needs matplotlib, which the LIBERO dependencies install on Linux:

```bash
uv run python -m piquant.figures
```

## Building the LaTeX report and Q2 proposal

The Quarter 1 report lives in `report/` and builds on Overleaf as is (upload the folder as a zip). To build it locally you need:

- A TeX distribution with XeLaTeX and latexmk: [MacTeX](https://www.tug.org/mactex/), [TeX Live](https://www.tug.org/texlive/), or [MiKTeX](https://miktex.org/) (MiKTeX also needs [Perl](https://strawberryperl.com/) for latexmk)
- The fonts the course style file loads: XCharter (ships with TeX Live and MacTeX), Arial, and [Fira Code](https://github.com/tonsky/FiraCode)

```bash
cd report && latexmk report.tex
```

`report/.latexmkrc` selects XeLaTeX, so the VS Code LaTeX Workshop extension builds it on save.

The Quarter 2 project proposal and 7-week execution schedule live in `proposal/` and use the same LaTeX setup:

```bash
cd proposal && latexmk proposal.tex schedule.tex
```

## NRP cluster

To run evaluations on the National Research Platform cluster, see [docs/nrp_kub_tutorial.md](nrp_kub_tutorial.md).
