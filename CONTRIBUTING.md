# Contributing

These rules apply to people and to coding agents alike. If an agent does the work, the person running it owns the result.

## Every change goes through a reviewed pull request

- `main` is protected: no direct pushes, no force pushes, no deletion
- Work on a branch named `<type>/<change>`, using the same type as the pull request title, e.g. `feat/roofline-model` or `fix/eval-seed`
  - Types: `feat`, `fix`, `docs`, `test`, `chore`, and `report` for changes under `report/`
- Open a pull request into `main` and get at least one approval from another teammate
  - GitHub does not let you approve your own pull request
  - A new push after approval needs a fresh approval
- Merge with Squash and merge, the only method enabled, so each pull request lands on `main` as one commit
  - The pull request title becomes the commit title, so write it as one: `feat: add pi0.5 roofline model`
  - The pull request description becomes the commit body: say what changed and why
- GitHub deletes the branch after merge

## Course code requirements

The TA grades this repo for the DSC 180A Quarter 1 project by cloning it and following the README, so it has to reproduce our results for someone who has never seen it. The rules come from the [Q1 spec](https://dsc-capstone.org/2026-27/assignments/projects/q1/), [Lesson 3](https://dsc-capstone.org/2026-27/lessons/03) and the [environments tutorial](https://dsc-capstone.org/2026-27/assignments/methodology/06). Some of what they ask for is still being added, tracked as O4 in [docs/q1_plan.md](docs/q1_plan.md): the environment files, `run.py`, `config/`, and moving the scripts under `report/results/` into `src/piquant/`.

- **README** says what lives where, how to get the data (the checkpoint and its pinned revision, LIBERO's assets, and a Hugging Face token for the gated PaliGemma tokenizer), how to recreate the environment, and which command produces each table and figure in `report/`.
- **Environment.** `pyproject.toml` and `uv.lock` are the source of truth. The course expects a conda `environment.yml`. Ours creates a conda environment with Python 3.12, which ships the headers Triton needs, and CMake below 4. It then installs `requirements.txt`, generated from the lock by `uv export --no-hashes --no-emit-project`. Regenerate `requirements.txt` in the same commit that changes a dependency. List the system libraries neither tool installs in the README, such as EGL and GL for headless MuJoCo and OpenCV.
- **Build script.** `run.py` provides the course's targets:
  - `test` runs on a CPU-only machine without the checkpoint, and must pass. It runs the unit tests and the roofline, and rebuilds the report tables from committed records. Tests that need a GPU or the checkpoint skip with a reason.
  - `all` reruns every experiment on a GPU.
  - `clean` deletes generated files.
  - Each experiment gets its own target, which calls library code in `src/piquant/` so that `run.py` stays thin.
- **Configuration.** Values that change between runs live in `config/*.json`, which `run.py` and the NRP jobs read. These include suites, episodes per task, seeds, quantization scope, denoising steps and the checkpoint revision.
- **Code location.** Code that produces a reported number lives in `src/piquant/` with tests, and runs through `python -m piquant.<module>` or a `run.py` target. Shell wrappers in `scripts/` only set flags. `report/` holds the paper, its tables and the run records.
- **Results.** Raw outputs go to `outputs/`, which is gitignored. Every run also writes a small JSON record of its git commit, checkpoint revision, GPU and CPU, library versions, every setting, and the raw per-call or per-episode values. Commit the records the report uses as JSON under `report/results/<YYYY-MM-DD>/`. A script turns them into `report/table/` and the figures, so each number in the PDF traces to a record and a command.
- **Library code** has a module docstring and docstrings on public functions. Cite any code, formula or number taken from elsewhere in a comment with a link.

## Before asking for review

- `uv run pytest` passes
- The change follows the course code requirements above
- The README still matches how to set up and run the code
- No checkpoints, datasets, rollout videos or other large outputs are committed, because git keeps every version of every file forever
  - The one exception is a few small demo clips under `docs/demo/`, each under 2 MB, shown in the README

## Override

Repository admins can merge a pull request without an approval for an emergency, such as a broken `main` blocking everyone before a deadline. Direct pushes to `main` stay blocked even for admins.

- Say why in the pull request description and tell the team
- Agents never use the override

## For coding agents

- Push your branch and open the pull request, then stop and wait for a human review
- Never merge your own pull request
