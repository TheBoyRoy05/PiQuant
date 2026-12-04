# PiQuant

Where does Pi0.5 spend its inference time on consumer GPUs, and does quantizing the bottleneck turn into a real speedup? DSC 180A group D38, mentored by [Zhijian Liu](https://github.com/zhijian-liu) ([Z-Lab](https://github.com/z-lab)).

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
python run.py test            # unit tests, the roofline and the success table, on a CPU
python run.py all             # every experiment below, on a GPU, for several hours
python run.py fused-compiled  # any single target
python run.py all --dry-run   # print the commands without running them
python run.py clean           # delete what the targets wrote
```

| Target | What it runs | Report | Needs |
|---|---|---|---|
| `roofline` | the latency floor of each stage, for each GPU and format | Table 1 | CPU |
| `tables` | LIBERO success from the committed records, with 95% Wilson intervals | Table 4 | CPU |
| `profile` | stage latency eager and compiled, both `torch.compile` modes, CUDA Graph replay, the adaRMS variants | Tables 2 and 3, Section 3.4 | GPU |
| `gemm` | INT8 and fused W8A8 against BF16 on one gate projection | Table 5 | GPU |
| `fused-eager` | fused W8A8 in the language prefix: full policy and prefix stage, eager | Table 6, eager rows | GPU |
| `fused-compiled` | fused W8A8 in the language prefix against BF16, both compiled | Table 6, compiled rows | GPU |
| `eval` | LIBERO success for each condition in `config/eval.json`, 15–30 minutes per suite | Table 4 | GPU |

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

Set `PIQUANT_W8A8_TARGET=prefix` to quantize only the language-model prefix's attention and MLP
linears. Both variants use floating-point kernels to measure the accuracy impact of INT8 rounding.
The first time LIBERO runs on a machine it asks whether to set a custom dataset path. `<<< n` answers
no, so the command also runs unattended, as `scripts/eval_libero.sh` does.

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

The paired CUDA Graph run checks action parity with fixed inputs and noise before measuring warm
policy-call latency on the same GPU. Inputs are already on the device. The graph prepares LeRobot's
literal masks and timestep tensors during warmup so capture can reuse them.

### The command and record behind each table

The run records behind each table are archived under `report/results/<date>/`. Everything except
Table 1 needs an NVIDIA GPU and the checkpoint, and the INT8 scripts also need Triton, which PyTorch
installs on Linux. Latency depends on the GPU, and eager latency also on the host CPU, so expect
different numbers on other machines.

| Report | How to rerun it | Records in `report/results/` |
|---|---|---|
| Table 1, floors | `uv run python -m piquant.roofline` | computed on the CPU |
| Table 2, stage latency | `piquant.profile` as above: default, `--steps 2` and `--compile` | not archived |
| Table 3, graph replay | `piquant.profile --cuda-graph --warmup 10 --iters 100` | `2026-11-26/cuda-graph-paired.json` |
| Table 3, compiled modes | `piquant.profile --compile --iters 100`, without and then with `--compile-mode max-autotune-no-cudagraphs` | `2026-11-26/max-autotune.json`, `2026-11-26/max-autotune-no-cudagraphs.json` |
| Table 4, LIBERO success | the evaluation commands below | the `*-eval.json` files in each dated folder |
| Table 5, and the gate benchmark before it | `prefix-fused-benchmark.py` and `prefix-int8.py`, below | `2026-11-26/prefix-fused-benchmark.json`, `2026-11-26/prefix-int8.json` |
| Table 6, eager rows | `benchmark.py`, then `fused-stage-benchmark.py`, below | `2026-11-28/full-policy-latency.json`, `2026-11-28/fused-stage-latency.json` |
| Table 6, compiled rows | `compiled-w8a8.py` with `bf16` and with `w8a8` on each GPU, below | `2026-12-03/compiled-*.json` for the RTX 3090, `2026-12-03/rtx5080/` |
| Section 3.4, adaRMS timing | `piquant.profile --compile --iters 30`, with `--adarms` set to `fp32`, `bf16` and `precomputed` | not archived; the numbers are in the PR #12 review |

The BF16 rows of Table 4 come from `scripts/eval_libero.sh`, run once for `libero_spatial` and once
for `libero_object`. The other rows pass the same LeRobot flags to a wrapper that changes the policy
before the evaluation starts. For Object, use `--env.task=libero_object`:

```bash
export MUJOCO_GL=egl
FLAGS="--policy.path=lerobot/pi05_libero_finetuned --policy.compile_model=false --policy.n_action_steps=10
  --env.type=libero --env.task=libero_spatial --eval.batch_size=1 --eval.n_episodes=10 --seed=1000"
PIQUANT_W8A8_TARGET=prefix uv run python -m piquant.w8a8 $FLAGS <<< n                                     # simulated W8A8, or =expert
PIQUANT_W8A8_TARGET=prefix uv run python report/results/2026-11-28/w4a8-spatial-evaluate.py $FLAGS <<< n  # simulated W4A8, or =expert
uv run python report/results/2026-11-28/fused-spatial-evaluate.py $FLAGS <<< n                           # fused INT8 W8A8, language prefix
uv run python report/results/2026-12-03/adarms-spatial-evaluate.py $FLAGS <<< n                          # precomputed adaRMS
```

The INT8 latency benchmarks behind Tables 5 and 6 each take the path of the JSON record to write:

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

Tests that need a GPU or Triton skip with a reason. `python run.py test` runs them too, along with the roofline and the success table.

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

See [CONTRIBUTING.md](CONTRIBUTING.md). To run on the NRP cluster, see [docs/nrp_kub_tutorial.md](docs/nrp_kub_tutorial.md).
