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

There is nothing to download by hand. The first run that needs each item below fetches it into a cache.

- **Model:** [`lerobot/pi05_libero_finetuned`](https://huggingface.co/lerobot/pi05_libero_finetuned_v044), Pi0.5 fine-tuned on LIBERO, about 14.5 GB. `run.py` loads revision `7152f13`, pinned in `config/checkpoint.json`. Hugging Face has since renamed the repository to `lerobot/pi05_libero_finetuned_v044` and redirects the old name to it, so this is the same checkpoint VLAQuantBench evaluates.
- **Tokenizer:** Pi0.5 reads its prompt with the tokenizer of [`google/paligemma-3b-pt-224`](https://huggingface.co/google/paligemma-3b-pt-224), a gated repository. Accept its license on that page, then run `hf auth login` or set `HF_TOKEN`.
- **Benchmark:** [LIBERO](https://libero-project.github.io/) simulated manipulation suites, run through [LeRobot](https://huggingface.co/docs/lerobot/libero). The task definitions and initial states install with the `hf-libero` package. The scene assets download on first use from [`lerobot/libero-assets`](https://huggingface.co/datasets/lerobot/libero-assets) into `~/.cache/libero/assets`.
- **Results:** the JSON record behind each number in the report lives under `report/results/<date>/`. New runs write to `outputs/`, which git ignores.

## Requirements

- **`python run.py test`** needs only conda or uv. It runs on a CPU, without the checkpoint.
- **The experiments** need Linux, because LIBERO and Triton do, and an NVIDIA GPU with at least 16 GB. On Windows, use WSL 2. We ran them on an RTX 3090, an RTX 3090 Ti, an RTX 5080 and an A10. They also need these system packages:
  - a C compiler, which Triton calls at run time: `build-essential` on Ubuntu
  - EGL, GL and GLib, for headless MuJoCo rendering and OpenCV: `sudo apt-get install libegl1 libgl1 libglib2.0-0`, or `libglib2.0-0t64` on Ubuntu 24.04

## Setup

Clone the repository, then create the environment with conda or with uv. Both install the versions locked in `uv.lock`.

```bash
git clone https://github.com/TheBoyRoy05/PiQuant.git
cd PiQuant
```

**Conda.** `environment.yml` installs Python 3.12 and CMake below 4. It then installs `requirements.txt`, which is exported from `uv.lock`, and this package:

```bash
conda env create -f environment.yml
conda activate piquant
```

**uv.** `uv sync` builds `.venv` from `uv.lock`. Run the commands below with `uv run` in front, for example `uv run python run.py test`. uv needs two things that conda's route brings itself:

- CMake 3.x, to build LIBERO's `egl-probe` dependency, which fails to build under CMake 4. Without root: `uv tool install "cmake<4"`
- Python headers, because Triton compiles C against `Python.h`. A system Python often lacks them (`python3.12-dev` on Ubuntu). Without root, let uv use its own Python, which ships them: `uv sync --managed-python`

## Reproduce

`run.py` runs each experiment with the settings in `config/*.json`, and writes to `outputs/run/<target>/`:

```bash
python run.py test            # unit tests, the roofline, the success table and the figures, on a CPU
python run.py all             # every experiment below, on a GPU, for several hours
python run.py fused-compiled  # any single target
python run.py all --dry-run   # print the commands without running them
python run.py clean           # delete what the targets wrote
```

| Target | What it runs | Report | Needs |
|---|---|---|---|
| `roofline` | the latency floor of each stage, for each GPU and format | Table 1 | CPU |
| `tables` | LIBERO success from the committed records, with 95% Wilson intervals, plus the precomputed adaRMS row | Table 4, Section 3.4 | CPU |
| `profile` | stage latency eager and compiled, both `torch.compile` modes, CUDA Graph replay, the adaRMS variants | Tables 2 and 3, Section 3.4 | GPU |
| `figures` | Figures 1 and 2, redrawn from the committed records | Figures 1 and 2 | CPU |
| `gemm` | INT8 and fused W8A8 against BF16 on one gate projection | Figure 1 | GPU |
| `fused-eager` | fused W8A8 in the language prefix: full policy and prefix stage, eager | Table 5, eager rows | GPU |
| `fused-compiled` | fused W8A8 in the language prefix against BF16, both compiled | Table 5 and Figure 2, compiled rows | GPU |
| `eval` | LIBERO success for each condition in `config/eval.json`, 15–30 minutes per suite | Table 4 | GPU |

`config/profile.json` times the stage profile over 200 calls after 20 warmup calls, as Table 2's RTX 3090 Ti column did. Its RTX 5080 column used 20 calls after 3, so compare a rerun with the column that used the same counts.

## Individual commands

The targets wrap the commands below, which also run on their own. With conda, leave out `uv run`.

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

## The command and record behind each table

[docs/reproducing.md](docs/reproducing.md) maps every table and figure in the report to the command that produced it and to its run record under `report/results/`. It also lists the evaluation and benchmark commands, and how to redraw the figures and rebuild the PDF.

## Test

```bash
uv run pytest
```

Tests that need a GPU or Triton skip with a reason. `python run.py test` runs them too, along with the roofline, the success table and the figures.

## Report and Q2 Proposal

The Quarter 1 report lives in `report/` ([report/report.pdf](report/report.pdf)), and the Quarter 2 project proposal and 7-week schedule live in `proposal/` ([proposal/proposal.pdf](proposal/proposal.pdf), [proposal/schedule.pdf](proposal/schedule.pdf)). Local LaTeX build steps are in [docs/reproducing.md](docs/reproducing.md#building-the-latex-report-and-q2-proposal).

## AI Use

We used AI assistants to research papers and hardware specifications, to write scripts and unit tests, and to draft the first version of the report and later edit it for clarity, which we then revised ourselves. A person checked every number an AI produced against its source or our own measurements. We own every line of code and every sentence of the report. Every pull request into `main` needs an approval from at least one other teammate before it merges, so at least two of us have read and stand behind each change. The report's appendix describes our AI use in more detail, and [AI_USE.md](AI_USE.md) records prompts we used.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the review rules and the course's code requirements. To run on the NRP cluster, see [docs/nrp_kub_tutorial.md](docs/nrp_kub_tutorial.md).
