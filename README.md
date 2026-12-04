# PiQuant

Where does Pi0.5 spend its inference time on consumer GPUs, and does quantizing the bottleneck turn into a real speedup? DSC 180A group D38, mentored by [Zhijian Liu](https://github.com/zhijian-liu) ([Z-Lab](https://github.com/z-lab)).

## Key Results

- **Fused W8A8 makes the compiled policy faster on three consumer GPUs.** Our fused Triton W8A8 kernel in all 126 language-prefix projections slows eager execution by 1.2%. Under `torch.compile` with CUDA Graphs, it cuts median full-policy latency by 16.6% on an RTX 3090 (130.69 to 109.04 ms, 1.20×), by 15.0% on an RTX 3090 Ti (114.89 to 97.61 ms, 1.18×), and by 18.0% on an RTX 5080 (80.88 to 66.30 ms, 1.22×).
- **LIBERO success stays within one episode of BF16.** Simulated round-to-nearest W8A8 and W4A8 stay within one success of the 98/100 BF16 baseline on LIBERO-Spatial, and the real fused INT8 W8A8 prefix scores 99/100.
- **Precomputing adaRMS saves another 3.8%.** Precomputing the action expert's normalization for the fixed 10-step schedule cuts compiled latency on an RTX 5080 from 80.66 to 77.61 ms, and matches the 98/100 LIBERO-Spatial baseline episode for episode in eager mode.

## Demo

Two Pi0.5 rollouts on LIBERO-Spatial from our first baseline evaluation, played back in real time. On the left, the policy places the bowl on the plate in 3.9 s. On the right, it runs out the 280-step limit without completing the task.

<p align="center">
  <img src="docs/demo/success.gif" width="256" alt="Pi0.5 places the black bowl on the plate">
  <img src="docs/demo/failure.gif" width="256" alt="Pi0.5 runs out of time before completing the task">
</p>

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
git clone https://github.com/TheBoyRoy05/PiQuant.git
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
  --env.type=libero --env.task=libero_spatial --eval.batch_size=1 --eval.n_episodes=10 <<< n
```

Set `PIQUANT_W8A8_TARGET=prefix` to quantize only the language-model prefix's attention and MLP linears. Both variants use floating-point kernels to measure the accuracy impact of INT8 rounding. The first time LIBERO runs on a machine it asks whether to set a custom dataset path. `<<< n` answers no, so the command also runs unattended, as `scripts/eval_libero.sh` does.

Print the latency floor of each Pi0.5 stage on each GPU and format (runs on CPU):

```bash
uv run python -m piquant.roofline
```

Measure the latency of each Pi0.5 stage on this GPU, next to its roofline floor (needs a GPU and the checkpoint):

```bash
uv run python -m piquant.profile                                # eager, per-stage breakdown
uv run python -m piquant.profile --steps 2                      # fewer denoising steps
uv run python -m piquant.profile --compile                      # the checkpoint's torch.compile, total only
uv run python -m piquant.profile --compile --compile-mode max-autotune-no-cudagraphs  # the same, without CUDA Graphs
uv run python -m piquant.profile --cuda-graph --warmup 10 --iters 100 --output outputs/graph.json
uv run python -m piquant.profile --output outputs/profile.json  # keep every call's timings
uv run python -m piquant.profile --adarms precomputed           # adaRMS layers as per-step tables (or bf16)
```

The paired CUDA Graph run checks action parity with fixed inputs and noise before measuring warm policy-call latency on the same GPU. Inputs are already on the device. The graph prepares LeRobot's literal masks and timestep tensors during warmup so capture can reuse them.

## Reproduce the report

[docs/reproducing.md](docs/reproducing.md) maps every table and figure in the report to the command that produced it and to its run record under `report/results/`. It also lists the evaluation and benchmark commands, and how to redraw the figures and rebuild the PDF.

## Test

```bash
uv run pytest
```

## Report and Q2 Proposal

The Quarter 1 report lives in `report/` ([report/report.pdf](report/report.pdf)), and the Quarter 2 project proposal and 7-week schedule live in `proposal/` ([proposal/proposal.pdf](proposal/proposal.pdf), [proposal/schedule.pdf](proposal/schedule.pdf)). Local LaTeX build steps are in [docs/reproducing.md](docs/reproducing.md#building-the-latex-report-and-q2-proposal).

The Quarter 2 project proposal and 7-week execution schedule live in `proposal/` and use the same LaTeX setup:

```bash
cd proposal && latexmk proposal.tex schedule.tex
```

## AI Use

We used AI assistants to research papers and hardware specifications, to write scripts and unit tests, and to draft the first version of the report and later edit it for clarity, which we then revised ourselves. A person checked every number an AI produced against its source or our own measurements. We own every line of code and every sentence of the report. Every pull request into `main` needs an approval from at least one other teammate before it merges, so at least two of us have read and stand behind each change. The report's appendix describes our AI use in more detail, and [AI_USE.md](AI_USE.md) records prompts we used.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). To run on the NRP cluster, see [docs/nrp_kub_tutorial.md](docs/nrp_kub_tutorial.md).
