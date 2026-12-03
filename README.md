# PiQuant

Where does Pi0.5 spend its inference time on consumer GPUs, and does quantizing the bottleneck turn into a real speedup? DSC 180A group D38, mentored by [Zhijian Liu](https://github.com/zhijian-liu) ([Z-Lab](https://github.com/z-lab)).

## Key Results

- **Compiled fused W8A8 beats compiled BF16 on two consumer GPUs:** Replacing all 126 language-prefix projections with our fused Triton W8A8 kernel slows eager execution (+1.2%), but under `torch.compile` (`max-autotune`, `cudaGraphLaunch` confirmed) cuts median full-policy latency by **16.6%** on RTX 3090 (`130.69` to `109.04 ms`, **1.20x**) and **18.0%** on RTX 5080 (`80.88` to `66.30 ms`, **1.22x**).
- **Closed-loop LIBERO accuracy holds:** Simple symmetric round-to-nearest W8A8 and W4A8 stay within one success of the `98/100` BF16 baseline on LIBERO-Spatial; real fused INT8 W8A8 on the language prefix scores **99/100**.
- **Precomputed adaRMS norms:** Caching the action expert's fixed 10-step FP32 normalization tables saves **3.8%** in compiled latency on RTX 5080 (`80.66` to `77.61 ms`) and matches `98/100` LIBERO-Spatial episode for episode in eager mode.

## Demo

Two Pi0.5 rollouts on LIBERO-Spatial from our first baseline evaluation, played back in real time. On the left, the policy places the bowl on the plate in 3.9 s. On the right, it runs out the 280-step limit without completing the task.

<p align="center">
  <img src="docs/demo/success.gif" width="256" alt="Pi0.5 places the black bowl on the plate">
  <img src="docs/demo/failure.gif" width="256" alt="Pi0.5 runs out of time before completing the task">
</p>

## Data

- Model: [`lerobot/pi05_libero_finetuned`](https://huggingface.co/lerobot/pi05_libero_finetuned), Pi0.5 fine-tuned on LIBERO (about 14.5 GB, downloaded on first run)
- Benchmark: [LIBERO](https://libero-project.github.io/) simulated manipulation suites, run through [LeRobot](https://huggingface.co/docs/lerobot/libero)

## Setup, Running, and Reproducibility

See [docs/reproducing.md](docs/reproducing.md) for environment requirements, `uv sync` setup, unit tests (`uv run pytest`), and exact commands to reproduce every table, figure, and LIBERO evaluation in the report. Archived evaluation JSONs and benchmark scripts live under `report/results/`.

## Report and Q2 Proposal

The Quarter 1 report lives in `report/` ([report/report.pdf](report/report.pdf)), and the Quarter 2 project proposal and 7-week schedule live in `proposal/` ([proposal/proposal.pdf](proposal/proposal.pdf), [proposal/schedule.pdf](proposal/schedule.pdf)). Local LaTeX build steps are in [docs/reproducing.md](docs/reproducing.md#building-the-latex-report-and-q2-proposal).

## AI Use

We used AI assistants to research papers and hardware specifications, to write scripts and unit tests, and to draft the first version of the report, which we then revised ourselves. A person checked every number an AI produced against its source or our own measurements. We own every line of code and every sentence of the report. Every pull request into `main` needs an approval from at least one other teammate before it merges, so at least two of us have read and stand behind each change. The report's appendix describes our AI use in more detail, and [AI_USE.md](AI_USE.md) records prompts we used.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). To run on the NRP cluster, see [docs/nrp_kub_tutorial.md](docs/nrp_kub_tutorial.md).
