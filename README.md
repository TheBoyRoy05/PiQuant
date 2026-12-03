# PiQuant

Where does Pi0.5 spend its inference time on consumer GPUs, and does quantizing the bottleneck turn into a real speedup? DSC 180A group D38, mentored by [Zhijian Liu](https://github.com/zhijian-liu) ([Z-Lab](https://github.com/z-lab)).

## Data

- Model: [`lerobot/pi05_libero_finetuned`](https://huggingface.co/lerobot/pi05_libero_finetuned), Pi0.5 fine-tuned on LIBERO (about 14.5 GB, downloaded on first run)
- Benchmark: [LIBERO](https://libero-project.github.io/) simulated manipulation suites, run through [LeRobot](https://huggingface.co/docs/lerobot/libero)

## Requirements

- Linux with an NVIDIA GPU, since LIBERO requires Linux
- [uv](https://docs.astral.sh/uv/)
- CMake 3.x, to build LIBERO's `egl-probe` dependency, which fails to build under CMake 4. Without root: `uv tool install "cmake<4"`
- Python headers, because the checkpoint turns on `torch.compile` and its Triton backend compiles C against `Python.h`. A system Python often lacks them (`python3.12-dev` on Ubuntu). Without root, let uv use its own Python, which ships them: `uv sync --managed-python`

## Setup

```bash
git clone git@github.com:TheBoyRoy05/PiQuant.git
cd PiQuant
uv sync
```

## Run

Evaluate Pi0.5 on one LIBERO suite (default `libero_spatial`, 10 episodes per task). The run also writes the token counts the model sees to `outputs/token_counts.json`:

```bash
scripts/eval_libero.sh libero_spatial 10
```

Evaluate simulated W8A8 in the Pi0.5 action expert's attention and MLP linears:

```bash
MUJOCO_GL=egl uv run python -m piquant.w8a8 \
  --policy.path=lerobot/pi05_libero_finetuned --policy.compile_model=false --policy.n_action_steps=10 \
  --env.type=libero --env.task=libero_spatial --eval.batch_size=1 --eval.n_episodes=10
```

Set `PIQUANT_W8A8_TARGET=prefix` to quantize only the language-model prefix's attention and MLP
linears. Both variants use floating-point kernels to measure the accuracy impact of INT8 rounding.

Print the latency floor of each Pi0.5 stage on each GPU and format (runs on CPU):

```bash
uv run python -m piquant.roofline
```

Measure the latency of each Pi0.5 stage on this GPU, next to its roofline floor (needs a GPU and the checkpoint):

```bash
uv run python -m piquant.profile                                # eager, per-stage breakdown
uv run python -m piquant.profile --steps 2                      # fewer denoising steps
uv run python -m piquant.profile --compile                      # the checkpoint's torch.compile, total only
uv run python -m piquant.profile --cuda-graph --warmup 10 --iters 100 --output outputs/graph.json
uv run python -m piquant.profile --output outputs/profile.json  # keep every call's timings
uv run python -m piquant.profile --adarms precomputed           # adaRMS layers as per-step tables (or bf16)
```

The paired CUDA Graph run checks action parity with fixed inputs and noise before measuring warm
policy-call latency on the same GPU. Inputs are already on the device. The graph prepares LeRobot's
literal masks and timestep tensors during warmup so capture can reuse them.

### Reproducing Q1 Report Benchmarks

Archived evaluation JSONs, per-call timings, and standalone experiment scripts live under `report/results/` (`2026-11-26/`, `2026-11-28/`, and `2026-12-03/`):

- **Baseline LIBERO eval** (change `--env.task` to `libero_object` for Object):
  ```bash
  MUJOCO_GL=egl uv run lerobot-eval \
    --policy.path=lerobot/pi05_libero_finetuned \
    --policy.compile_model=false --policy.n_action_steps=10 \
    --env.type=libero --env.task=libero_spatial \
    --eval.batch_size=1 --eval.n_episodes=10 --seed=1000
  ```
- **Quantized and precomputed LIBERO evals:** Pass the same flags to `report/results/2026-11-28/w4a8-spatial-evaluate.py` (with `PIQUANT_W8A8_TARGET=prefix|expert`), `report/results/2026-11-28/fused-spatial-evaluate.py`, or `report/results/2026-12-03/adarms-spatial-evaluate.py`.
- **INT8 projection, prefix, and policy latency benchmarks** (pass an output JSON path):
  ```bash
  uv run python report/results/2026-11-26/prefix-int8.py projection.json
  uv run python report/results/2026-11-26/prefix-fused-benchmark.py fused.json
  uv run python report/results/2026-11-28/benchmark.py policy.json
  uv run python report/results/2026-11-28/fused-stage-benchmark.py stages.json
  uv run python report/results/2026-12-03/compiled-w8a8.py bf16 compiled-bf16.json
  uv run python report/results/2026-12-03/compiled-w8a8.py w8a8 compiled-w8a8.json
  ```

## Demo

Two Pi0.5 rollouts on LIBERO-Spatial from our first baseline evaluation, played back in real time. On the left, the policy places the bowl on the plate in 3.9 s. On the right, it runs out the 280-step limit without completing the task.

<p align="center">
  <img src="docs/demo/success.gif" width="256" alt="Pi0.5 places the black bowl on the plate">
  <img src="docs/demo/failure.gif" width="256" alt="Pi0.5 runs out of time before completing the task">
</p>

## Test

```bash
uv run pytest
```

## Report

The LaTeX report lives in `report/` and builds on Overleaf as is (upload the folder as a zip). To build it locally you need:

- A TeX distribution with XeLaTeX and latexmk: [MacTeX](https://www.tug.org/mactex/), [TeX Live](https://www.tug.org/texlive/) or [MiKTeX](https://miktex.org/) (MiKTeX also needs [Perl](https://strawberryperl.com/) for latexmk)
- The fonts the course style file loads: XCharter (ships with TeX Live and MacTeX), Arial and [Fira Code](https://github.com/tonsky/FiraCode)

```bash
cd report && latexmk report.tex
```

`report/.latexmkrc` selects XeLaTeX, so the VS Code LaTeX Workshop extension builds it on save.

## AI Use

We used AI assistants to research papers and hardware specifications, to write scripts and unit tests, and to draft the first version of the report, which we then revised ourselves. A person checked every number an AI produced against its source or our own measurements. We own every line of code and every sentence of the report. Every pull request into `main` needs an approval from at least one other teammate before it merges, so at least two of us have read and stand behind each change. The report's appendix describes our AI use in more detail, and [AI_USE.md](AI_USE.md) records prompts we used.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the review rules and the course's code requirements. To run on the NRP cluster, see [docs/nrp_kub_tutorial.md](docs/nrp_kub_tutorial.md).
