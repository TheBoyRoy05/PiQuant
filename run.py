"""Build script with the course's targets: python run.py <target> [<target> ...].

  test            unit tests, roofline, success table and figures; a CPU is enough, no checkpoint
  all             every experiment below; needs Linux, an NVIDIA GPU and several hours
  clean           delete what the targets write

Experiments, each writing under outputs/run/<target>/:

  roofline        latency floor of each stage on each GPU and format (CPU)
  tables          LIBERO success from the committed records, with 95% Wilson intervals (CPU)
  figures         the report's figures, redrawn from the committed records (CPU)
  profile         stage latency eager and compiled, torch.compile modes, CUDA Graph replay, adaRMS variants
  eval            LIBERO success for every condition in config/eval.json
  gemm            INT8 and fused W8A8 against BF16 on one gate projection
  fused-eager     fused W8A8 in the language prefix: full policy and prefix stage, eager
  fused-compiled  fused W8A8 in the language prefix against BF16, both under torch.compile

Settings live in config/*.json. GPU targets load the checkpoint revision pinned in
config/checkpoint.json. --dry-run prints each command without running it.
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config"
# Commands run from ROOT, so they name paths relative to it.
OUTPUTS = Path("outputs/run")
# record_token_counts.py always writes here, so the eval target moves the file next to its run.
TOKEN_COUNTS = Path("outputs/token_counts.json")
RESULTS = "report/results"
VARIANTS = ("bf16", "w8a8")
PYTHON = sys.executable
# Answers LIBERO's first-import question about a custom dataset path, so evaluations run unattended.
LIBERO_ANSWER = "n\n"
LATEX_BUILD_FILES = (
    "*.aux",
    "*.bbl",
    "*.blg",
    "*.log",
    "*.out",
    "*.toc",
    "*.synctex.gz",
    "*.thm",
    "*.fls",
    "*.fdb_latexmk",
    "*.xdv",
)


@dataclass
class Step:
    """One command of a target, with the environment and stdin it needs."""

    args: list[str]
    env: dict[str, str] = field(default_factory=dict)
    stdin: str | None = None
    move: tuple[Path, Path] | None = None  # a file the command writes, and where to keep it
    out_dir: Path | None = None  # created before the command runs

    def __str__(self) -> str:
        args = ["python" if arg == PYTHON else arg for arg in self.args]
        command = shlex.join([*(f"{key}={value}" for key, value in self.env.items()), *args])
        return f"{command} <<< n" if self.stdin == LIBERO_ANSWER else command


class Checkpoint:
    """The checkpoint revision pinned in config/checkpoint.json, downloaded on first use."""

    def __init__(self, dry_run: bool) -> None:
        config = _config("checkpoint")
        self.policy: str = config["policy"]
        self.revision: str = config["revision"]
        self.dry_run = dry_run
        self._path: str | None = None

    @property
    def path(self) -> str:
        """The local snapshot directory, which every GPU target passes as the policy path."""
        if self.dry_run:
            return f"<{self.policy} at revision {self.revision[:7]}>"
        if self._path is None:
            from huggingface_hub import snapshot_download

            self._path = snapshot_download(self.policy, revision=self.revision)
        return self._path


def _config(name: str) -> dict:
    return json.loads((CONFIG / f"{name}.json").read_text())


def test(checkpoint: Checkpoint) -> list[Step]:
    return [
        Step([PYTHON, "-m", "pytest"]),
        *roofline(checkpoint),
        *tables(checkpoint),
        *figures(checkpoint),
    ]


def roofline(_: Checkpoint) -> list[Step]:
    return [Step([PYTHON, "-m", "piquant.roofline"])]


def tables(_: Checkpoint) -> list[Step]:
    latex = OUTPUTS / "tables" / "success.tex"
    return [
        Step(
            [PYTHON, "-m", "piquant.tables", "--config", "config/eval.json", "--latex", str(latex)]
        )
    ]


def figures(_: Checkpoint) -> list[Step]:
    # Writes under outputs/ so a test run leaves the committed report/fig/ untouched.
    return [Step([PYTHON, "-m", "piquant.figures", "--out", str(OUTPUTS / "figures")])]


def profile(checkpoint: Checkpoint) -> list[Step]:
    config = _config("profile")
    out = OUTPUTS / "profile"
    base = [PYTHON, "-m", "piquant.profile", "--policy", checkpoint.path]

    def run(name: str, settings: dict, *flags: str) -> Step:
        counts = ["--warmup", str(settings["warmup"]), "--iters", str(settings["iters"])]
        return Step([*base, *flags, *counts, "--output", str(out / f"{name}.json")], out_dir=out)

    stages, compiled = config["stages"], config["compiled"]
    modes, graph, adarms = config["compile_modes"], config["cuda_graph"], config["adarms"]
    return [
        *(run(f"eager-{steps}-steps", stages, "--steps", str(steps)) for steps in stages["steps"]),
        run("compiled", compiled, "--compile"),
        *(
            run(f"compiled-{mode}", modes, "--compile", "--compile-mode", mode)
            for mode in modes["modes"]
        ),
        run("cuda-graph", graph, "--cuda-graph"),
        *(
            run(f"compiled-adarms-{mode}", adarms, "--compile", "--adarms", mode)
            for mode in adarms["modes"]
        ),
    ]


def evaluate(checkpoint: Checkpoint) -> list[Step]:
    config = _config("eval")
    steps = []
    for condition in config["conditions"]:
        entry = condition["entry"]
        command = [PYTHON, entry] if entry.endswith(".py") else [PYTHON, "-m", entry]
        for suite in condition["records"]:
            out = OUTPUTS / "eval" / f"{condition['name']}-{suite}"
            flags = [
                f"--policy.path={checkpoint.path}",
                # The checkpoint enables torch.compile, which hit a CUDA illegal memory access on an A10.
                "--policy.compile_model=false",
                f"--policy.n_action_steps={config['n_action_steps']}",
                "--env.type=libero",
                f"--env.task={suite}",
                f"--eval.batch_size={config['batch_size']}",
                f"--eval.n_episodes={config['episodes_per_task']}",
                f"--seed={config['seed']}",
                f"--output_dir={out}",
            ]
            env = {"MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"), **condition.get("env", {})}
            move = (
                (TOKEN_COUNTS, out / "token_counts.json")
                if entry.endswith("record_token_counts.py")
                else None
            )
            step = Step([*command, *flags], env=env, stdin=LIBERO_ANSWER, move=move, out_dir=out)
            steps.append(step)
    return steps


def gemm(_: Checkpoint) -> list[Step]:
    """Synthetic fixtures, so no checkpoint. The scripts still live with their records (#17)."""
    out = OUTPUTS / "gemm"
    return [
        Step(
            [PYTHON, f"{RESULTS}/2026-11-26/prefix-int8.py", str(out / "prefix-int8.json")],
            out_dir=out,
        ),
        Step(
            [
                PYTHON,
                f"{RESULTS}/2026-11-26/prefix-fused-benchmark.py",
                str(out / "prefix-fused-benchmark.json"),
            ],
            out_dir=out,
        ),
    ]


def fused_eager(checkpoint: Checkpoint) -> list[Step]:
    out = OUTPUTS / "fused-eager"
    # The benchmarks load piquant.profile.POLICY, which reads PIQUANT_POLICY.
    env = {"PIQUANT_POLICY": checkpoint.path}
    return [
        Step(
            [PYTHON, f"{RESULTS}/2026-11-28/benchmark.py", str(out / "full-policy-latency.json")],
            env=env,
            out_dir=out,
        ),
        Step(
            [
                PYTHON,
                f"{RESULTS}/2026-11-28/fused-stage-benchmark.py",
                str(out / "fused-stage-latency.json"),
            ],
            env=env,
            out_dir=out,
        ),
    ]


def fused_compiled(checkpoint: Checkpoint) -> list[Step]:
    out = OUTPUTS / "fused-compiled"
    env = {"PIQUANT_POLICY": checkpoint.path}
    script = f"{RESULTS}/2026-12-03/compiled-w8a8.py"
    return [
        Step([PYTHON, script, variant, str(out / f"compiled-{variant}.json")], env=env, out_dir=out)
        for variant in VARIANTS
    ]


TARGETS: dict[str, Callable[[Checkpoint], list[Step]]] = {
    "test": test,
    "roofline": roofline,
    "tables": tables,
    "figures": figures,
    "profile": profile,
    "eval": evaluate,
    "gemm": gemm,
    "fused-eager": fused_eager,
    "fused-compiled": fused_compiled,
}
# Quick experiments first, so a broken setup fails before the hours of LIBERO evaluation.
ALL = ("roofline", "tables", "figures", "gemm", "profile", "fused-eager", "fused-compiled", "eval")


def clean(dry_run: bool) -> None:
    """Delete what the targets write: outputs/run, the token counts, caches and LaTeX build files."""
    paths = [ROOT / OUTPUTS, ROOT / TOKEN_COUNTS, ROOT / ".pytest_cache"]
    for folder in (ROOT, ROOT / "src", ROOT / "tests", ROOT / "scripts", ROOT / "report"):
        paths += folder.glob("__pycache__") if folder == ROOT else folder.rglob("__pycache__")
    for pattern in LATEX_BUILD_FILES:
        paths += (ROOT / "report").glob(pattern)
    for path in paths:
        if not path.exists():
            continue
        print(f"delete {path.relative_to(ROOT)}")
        if dry_run:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def _run(step: Step, dry_run: bool) -> None:
    print(f"$ {step}", flush=True)
    if dry_run:
        return
    if step.out_dir:
        (ROOT / step.out_dir).mkdir(parents=True, exist_ok=True)
    subprocess.run(
        step.args, cwd=ROOT, env={**os.environ, **step.env}, input=step.stdin, text=True, check=True
    )
    if step.move and (ROOT / step.move[0]).exists():
        source, destination = ROOT / step.move[0], ROOT / step.move[1]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(source, destination)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("targets", nargs="+", choices=["all", "clean", *TARGETS], metavar="target")
    parser.add_argument(
        "--dry-run", action="store_true", help="print each command without running it"
    )
    args = parser.parse_args(argv)

    checkpoint = Checkpoint(args.dry_run)
    for target in args.targets:
        if target == "clean":
            clean(args.dry_run)
            continue
        for name in ALL if target == "all" else (target,):
            for step in TARGETS[name](checkpoint):
                try:
                    _run(step, args.dry_run)
                except subprocess.CalledProcessError as error:
                    sys.exit(f"run.py {name} failed with exit code {error.returncode}: {step}")


if __name__ == "__main__":
    main()
