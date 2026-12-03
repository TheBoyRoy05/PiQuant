# Q1 plan

The work left for the Quarter 1 final submission, numbered so a pull request or a prompt can name one ("O4"). The pull request that finishes an objective ticks it off here.

## Goal

Quantize the stage of π0.5 that the roofline says W8A8 can speed up, and show that it keeps LIBERO success and gives a real speedup on consumer GPUs.

**Scope: W8A8 in the LLM prefix's 126 attention and MLP linears.** The roofline picks it:

- The prefix is the largest compute-bound stage, 46.95 of the 63.8 ms BF16 floor on the RTX 3090 Ti at 10 denoising steps (the report's Table 1). Table 2's 71.95 ms is a different floor, with the vision encoder in TF32 as the checkpoint runs it.
- 8-bit activations move its matrix multiplies onto INT8 tensor cores, which cuts its floor to 12.96 ms. Weight-only formats leave that floor unchanged.
- The action expert is memory-bound in the roofline and launch-bound in practice, so W8A8 cannot speed it up.
- The vision encoder is also compute-bound, but it is smaller, and LeRobot stores it in FP32, so it is left for Q2.

We compare against VLAQuantBench ([Xu et al., arXiv 2609.25376](https://arxiv.org/abs/2609.25376)). It evaluates the same naive round-to-nearest (RTN) W8A8 in closed loop, but only in simulation, and it never timed π0.5. Its `llm` component is exactly our 126 linears.

**Due Friday 2026-12-04** on Gradescope, one submission per group: the report PDF, graded by the mentor, and the public repo, graded by the TA on reproducibility. The Q2 proposal may be due the same day, so check Gradescope.

The mentor's checkpoint feedback, and where each item stands in PR #17's draft:

1. **Pair the latency results with LIBERO closed-loop success.** Table 4 adds success, but it sits apart from the latency tables. Results item R5 in the checklist joins them.
2. **Add a Conclusion.** Done in #17.
3. **Attribute the compile speedup to stages.** Table 3 answers this for the total, yet the text still calls it unresolved (O3).

## Where we are

These results are on `main` since #17 merged on 2026-12-03, with #18 inside it.

| Condition | Spatial | Object |
|---|---|---|
| BF16 | 98 | 100 |
| Simulated W8A8, LLM prefix (126 linears) | 99 | – |
| Simulated W8A8, expert attention and MLP (126 linears) | 97 | 100 |
| Simulated W4A8, LLM prefix | 98 | – |
| Simulated W4A8, expert attention and MLP | 99 | – |
| Real fused INT8 W8A8, LLM prefix | 99 | – |
| Precomputed adaRMS | 98 | – |

*LIBERO success out of 100: 10 episodes per task, seed 1000, eager.*

- **Real INT8 on two GPUs.** A Triton kernel fuses the INT8 matrix multiply with the output rescaling, applied to the prefix's 126 projections:
  - Eager on an NRP RTX 3090, it is slower: 1.0–1.2% for the whole policy, 6.8% for the prefix.
  - Compiled (`max-autotune`), it is faster: 130.69 to 109.04 ms (1.20×) on the RTX 3090, and 80.88 to 66.30 ms (1.22×) on the RTX 5080 (#18).
- **Compile breakdown on the RTX 3090**, total only:

  | | Launched from Python | Replayed as a CUDA graph |
  |---|---|---|
  | Eager kernels | 323.19 ms | 173.76 ms |
  | Compiled kernels | 135.17 ms | 130.20 ms |

- **Precomputed adaRMS on the RTX 5080.** Compiled latency drops from 80.66 to 77.61 ms, or 3.8%.
- **The report.** A full draft with a Conclusion. Every number checked matches the archived JSONs.

What is still missing:

- a command for Table 3's no-CUDA-graphs row: `--compile-mode`, in PR #20
- the course's code structure: `environment.yml`, `run.py`, and code in `src/`
- the report fixes listed below, which are drafted to go on top of Issac's next report PR
- optionally, a real INT8 timing on the RTX 3090 Ti

## Order for the submission

1. Review and merge PR #20 (`--compile-mode`, the README's table-to-command map and the NRP setup docs) and the code-requirements PR.
2. When Issac opens his report PR, apply the drafted report edits on top of it.
3. Do the course code requirements (O4). Moving the fused-W8A8 code into `src/piquant/` needs a GPU session to verify.
4. Work through the rest of the report checklist, rebuild the PDF, tag `q1-final`, and submit. Check that the Q2 proposal (#19) agrees with the Q2 section below.

## Comparison with VLAQuantBench

| Setting | VLAQuantBench | Ours |
|---|---|---|
| Scope | Each component alone, and all 456 linears together | The LLM prefix's 126 linears, which is the paper's `llm` component |
| Quantizer | RTN. Weights INT8 symmetric per output channel. Activations INT8 symmetric per token, with a dynamic absmax scale | The same, simulated (#16) and as a real fused kernel (#17) |
| W4 weights | Asymmetric, in groups of 128 | Symmetric per output channel, [−7, 7] |
| Kernels | Simulated only, for π0.5 | Simulated, plus real fused INT8 |
| Episodes | 20 per task, 200 per suite | 10 per task, 100 per suite |
| Seed | 0 | 1000 |
| Checkpoint | `lerobot/pi05_libero_finetuned_v044` | `lerobot/pi05_libero_finetuned`, revision not pinned yet |
| GPU | RTX 5080 Laptop | A10 and RTX 3090 for accuracy. RTX 3090, RTX 3090 Ti and RTX 5080 for latency |

The paper's closest Spatial numbers, from its per-episode records at 200 episodes:

| Paper result | Spatial |
|---|---|
| BF16 | 99.0 |
| W8A8, all 456 linears | 98.5 |
| `llm` only, W4 | 97.5 |
| `llm` only, W4A8 | 96.0 |

The paper has no `llm`-only W8A8 run, and its W4 grid differs from ours. Say both when comparing.

## Objectives

**P0** means needed for the submission, **P1** means it strengthens the report, and the **Q2** list goes in the Discussion and the Q2 proposal.

### O1. Land the open pull requests (P0)

**Status:** done. #14 to #17 are merged, and #18 went in through #17.

Merge #14, #15 and #16, then #17 once its command runs. Merging #16 first means the simulated-W8A8 rows in #17's Table 4 have their code on `main`.

**Done when** all four are on `main` and `uv run pytest` passes there.

### O2. Real INT8 on our own GPUs (P0)

**Status:** done on an NRP RTX 3090 and on the RTX 5080 (#18). The RTX 3090 Ti row below is optional.

Run the compiled comparison of BF16 against fused W8A8 in the prefix on the RTX 3090 Ti and the RTX 5080. It takes one run per GPU, a few minutes after compilation. The kernel uses fixed 32×64×64 tiles, so report the RTX 5080's number even if it comes out slower.

**Done when** the compiled comparison has a row for each of the three GPUs.

### O3. Attribute the compile speedup (P0, with a P1 extension)

- **P0:** say what Table 3 already shows.
  - Eager to compiled is a 193 ms gap.
  - Replaying the eager kernels as a CUDA graph removes 149 ms of it: launch overhead.
  - Compiled kernels remove the remaining 44 ms.
  - Launching the compiled kernels from Python costs only 5 ms more than replaying them.

  Eager is limited by the host CPU and varies by NRP node, so say these figures come from one day's runs.
- **P1:**
  - Compile `embed_prefix`, the prefix `forward` and `denoise_step` as separate regions, so the existing CUDA-event timer brackets each stage.
  - Rerun both GPUs in Table 2 with the same warmup and iteration counts.

**Done when** the text replaces "remain unresolved" with this split.

### O4. Meet the course code requirements (P0)

The requirements are in CONTRIBUTING.md.

- **a. Move #17's code into `src/piquant/`.** That covers the fused Triton kernel, `quantize_rows`, the projection selection, and the benchmark and eval entry points. The dated folders keep only JSON.
  - This fixes the `compiled-w8a8.py` import. That script imports `benchmark`, which lives in another folder.
  - It also removes the duplicates: `fused_reference.py` and `prefix-fused-benchmark.py` are byte-identical, and the projection loop appears four times.
  - Add CPU tests for the quantization helpers, and a GPU test that the kernel matches the unfused path exactly.
- **b. An import test.** It imports every entry point, and skips where Triton or CUDA is missing, so a broken README command fails on a CPU.
- **c. Environment files.** `environment.yml` (conda-forge: `python=3.12`, `cmake<4`, pip installing `-r requirements.txt` and `-e .`), plus `requirements.txt` from `uv export --no-hashes --no-emit-project`, with a test that it matches `uv.lock`.
- **d. `run.py`** with `test`, `all` and `clean`, plus one target per experiment: `roofline`, `profile`, `eval`, `bench`, `tables`.
- **e. `config/*.json`** for the experiment settings.
- **f. The README** covers:
  - a table mapping each report table to its command and record (in PR #20)
  - the data: the checkpoint and its revision, LIBERO's assets, and `HF_TOKEN` for the gated tokenizer
  - both environment routes, conda and uv
  - NRP setup: the `hf-token` secret and `k8s/pvc.yaml` (in PR #20)
  - a single baseline command, not both `lerobot-eval` and `scripts/eval_libero.sh` (in PR #20)
- **g. Release.** Pin the checkpoint revision, and tag the commit the report cites as `q1-final`.
- **Stretch:** a Dockerfile with the system libraries (CMake below 4, EGL, GL).

**Done when** a fresh clone on a CPU-only Linux machine passes `conda env create -f environment.yml && conda activate piquant && python run.py test`, following only the README, and every README command at least imports.

### O5. Write the final report (P0)

See the report checklist below.

### O6. One eval entry point for every closed-loop run (P1: the follow-up to #16 and #17)

**Status:** five wrappers each patch `lerobot_eval` on their own:

- `scripts/record_token_counts.py` (#14)
- `piquant.w8a8` (#16)
- `fused-spatial-evaluate.py`, `w4a8-spatial-evaluate.py` and `adarms-spatial-evaluate.py` under `report/results/` (#17)

Replace them with a single `piquant.eval`:

- Flags select the condition: `--quant {bf16,sim-w8a8,sim-w4a8,fused-w8a8}`, `--scope {llm,ah-blocks}` and `--adarms {fp32,precomputed}`. A weight-bits option replaces the copied W4A8 script.
- It records token counts and answers LIBERO's first-run prompt, so NRP jobs run unattended.
- It keeps #14's protocol: eager, `n_action_steps=10`, seed 1000, 10 episodes per task.
- Count each hooked layer's calls during one forward pass, and fail if a quantized layer never ran.
- It writes a run record next to `eval_info.json`: git commit, checkpoint revision, GPU and CPU, library versions, every setting, the layers quantized, and per-episode success with init-state index.
- The NRP job takes the same settings as environment variables, and report runs pin `GIT_REF` to a tag, since the job's `git clone --branch` takes a branch or tag but not a commit.

**Done when** every row of Table 4 reruns through it, with the rows differing only in flags.

### O7. Accuracy coverage for the prefix scope (P1)

1. Fused W8A8 in the prefix on Object, to pair with BF16's 100/100. Then Goal and Long.
2. 200 episodes per cell, to match the paper and tighten the intervals.
3. A second seed, and a second GPU type.

### O8. Generate tables from run records (P1)

**Status:** records are archived under `report/results/<date>/`, but Tables 3–6 are typed into `report.tex` by hand.

Write a `piquant.tables` module that builds the tables from the records, including:

- 95% Wilson intervals
- the paired comparison with BF16: an exact McNemar test on episodes that share an init state and seed

### O9. Kernel depth (P1)

- Extend the GEMM benchmark to every prefix shape on each GPU, against the peaks in `roofline.GPUS`. The shapes are q/o 2048×2048, k/v 256×2048, gate/up 16384×2048 and down 2048×16384.
- Autotune the kernel's tile sizes.
- Measure peak memory with the BF16 weights freed.
- Run one closed-loop eval under `torch.compile`.

### O10. Action-error diagnostic (P1)

The fused benchmarks already record the action difference from BF16: 0.0225 max and 0.0064 mean eager, and 0.0230 and 0.0064 compiled. Extend that to recorded LIBERO observations, next to BF16's own run-to-run noise.

### O11. Stack the reductions that need no quantization (P1)

**Status:** precomputed adaRMS is done: 98/100 success, and 3.8% off compiled latency on the RTX 5080.

The remaining reductions:

- a BF16 vision tower
- one batched SigLIP pass over all three images, where LeRobot runs three separate passes of 256 tokens each
- skipping the empty camera slot

Measure each one combined with fused W8A8 under `torch.compile`.

### Q2: regime-aware quantization

Q1 is naive RTN W8A8 on the compute-bound LLM prefix. Q2 picks each stage's format from its roofline regime on each GPU, and adds more advanced methods.

- **Compute-bound stages (vision encoder, LLM prefix): activation quantization**, with fused kernels.
  - W8A8 in the vision encoder. This is Q1's naive RTN W8A8 applied to another stage, not a new method.
  - FP8 on the RTX 5080.
- **Memory-bound stages (action expert): weight-only W4A16**, where the roofline predicts the gain: 0.86 to 0.48 ms per denoising step on the RTX 3090 Ti.
- **Regime shifts:** how the right format changes with the number of denoising steps, the batch size and the GPU.
- **Advanced methods where RTN loses success:** SmoothQuant-style calibration, and rotations.
- **Evaluation:**
  - LIBERO-plus, since LoopQ shows that standard LIBERO hides losses
  - an embedded GPU such as a Jetson Orin

## Report checklist

The boxes track PR #17's draft: `[x]` is done there, `[ ]` is still to do. Items marked *(if …)* depend on results.

### Throughout

- [x] Findings, not plans.
- [ ] Captions of Tables 3–6 name the command and the record that produced them, as Tables 1 and 2 do.
- [ ] Keep the two 3090s apart everywhere: the local RTX 3090 Ti (Table 2) and the NRP RTX 3090 (Tables 3, 5 and 6).
- [ ] 95% Wilson intervals on success counts. 98/100 is 93.0–99.4%, so differences of one or two episodes are within noise.
- [ ] The code link points at the `q1-final` tag.
- [ ] At least one figure, since the draft has only tables: per-stage latency bars, or latency against success.

### Abstract

- [x] The question, the method, and findings with numbers.
- [x] The compiled W8A8 speedup on the RTX 5080 (#18).

### Introduction

- [ ] State the scope decision and its roofline reason: the prefix is the largest compute-bound stage, 46.95 of Table 1's 63.8 ms BF16 floor, and W8A8 cuts it to 12.96 ms. Say why the vision encoder and action expert are left out.
- [ ] A contributions list of three or four bullets.

### Literature review

- [x] VLAQuantBench and LoopQ. The LoopQ citation checks out. If anything the draft understates it: on LoopQ's H100, every quantized π0.5 configuration is slower than 16-bit at batch size 1.
- [ ] "didn't" becomes "did not".

### Data

- [ ] Hardware: add the NRP RTX 3090 used for latency and the A10 used for accuracy, with their host CPUs.
  - Say that eager is limited by the host. BF16 eager on the same GPU model measured 323, 422 and 508 ms in different runs.
  - Say that graph and compiled numbers are stable: 130.20 and 130.69 ms, a week apart.
- [ ] Pin and state the checkpoint revision.

### Methods

- [ ] Use the same warmup and iteration counts on both GPUs in Table 2, or say why not. Today it is 3 and 20 on the RTX 5080, and 20 and 200 on the RTX 3090 Ti.
- [ ] Say that our W4A8 is symmetric per-channel [−7, 7], unlike VLAQuantBench's asymmetric group-128 W4.
- [ ] State that LeRobot's evaluation runs TF32 matrix multiplications, as the timing runs do. `lerobot-eval` enables TF32 itself, so accuracy and latency runs compute the same math.

### Results

- [x] Closed-loop success, mentor item 1 (Table 4).
- [ ] Mentor item 3: replace "remain unresolved" with Table 3's split (O3).
- [ ] **R5:** join latency and success in one table or plot:
  - compiled BF16: 130.69 ms with 98/100
  - compiled fused W8A8: 109.04 ms with 99/100, though that success was measured eager
  - precomputed adaRMS
- [ ] Put VLAQuantBench's closest numbers next to Table 4: `llm`-only W4A8 96.0 and W4 97.5, and all-layer W8A8 98.5, all on Spatial at 200 episodes. Note the grid and episode differences.
- [x] Compiled BF16 against fused W8A8 on the RTX 5080 (#18). *(if a GPU shows no speedup)* Explain it with the GEMM benchmark's achieved throughput.
- [ ] Archive the RTX 5080 adaRMS timing as a record, and cite it instead of the PR review link.

### Discussion

- [x] Ties the eager slowdown to VLAQuantBench and LoopQ, and the compiled speedup to fusion.
- [ ] Why GeForce cards favor INT8. Their INT8 peak is 4× BF16 with FP32 accumulate, while on datacenter cards such as LoopQ's H100 it is 2×. That likely explains why LoopQ measured W8A8 slower and we measured it faster.
- [ ] A limitations paragraph:
  - one seed and 100 episodes per cell
  - accuracy measured eager, latency measured compiled
  - a synthetic input for latency
  - one checkpoint
  - memory not measured
  - kernel tile sizes not tuned
  - only the prefix quantized
- [ ] Frame the next steps as Q2's regime-aware quantization, consistent with the Q2 proposal. Q1 applied naive RTN W8A8 to the compute-bound LLM prefix. Q2 picks each stage's format from its roofline regime on each GPU: activation quantization for the compute-bound stages, and weight-only W4A16 for the memory-bound action expert. It adds calibration and rotations where RTN loses success.

### Conclusion

- [x] Present, mentor item 2.
- [ ] Update it with any new results.

### Appendix

- [ ] The AI-use "Report" paragraph says the team "is responsible for verifying the claims". Replace that with what the team checked.
- [ ] Every table maps to a working command in the README.
