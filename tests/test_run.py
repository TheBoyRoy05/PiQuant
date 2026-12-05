"""run.py's targets name files and modules that exist, and read their settings from config/."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run():
    spec = importlib.util.spec_from_file_location("run", ROOT / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _steps(run):
    checkpoint = run.Checkpoint(dry_run=True)
    return [(name, step) for name, target in run.TARGETS.items() for step in target(checkpoint)]


def test_all_runs_every_experiment(run):
    assert set(run.ALL) == set(run.TARGETS) - {"test"}


def test_targets_name_existing_scripts_and_modules(run):
    for name, step in _steps(run):
        for previous, arg in zip(step.args, step.args[1:]):
            if arg.endswith(".py"):
                assert (ROOT / arg).is_file(), f"{name} runs a missing script: {arg}"
            if previous == "-m":
                assert importlib.util.find_spec(arg), f"{name} runs a missing module: {arg}"


def test_eval_reruns_each_suite_with_a_committed_record(run):
    config = json.loads((ROOT / "config" / "eval.json").read_text())
    expected = {(c["name"], suite) for c in config["conditions"] for suite in c["records"]}

    steps = [step for name, step in _steps(run) if name == "eval"]

    assert len(steps) == len(expected)
    for condition in config["conditions"]:
        for record in condition["records"].values():
            assert (ROOT / record).is_file(), (
                f"{condition['name']} cites a missing record: {record}"
            )
    assert all(step.stdin == run.LIBERO_ANSWER for step in steps)
    assert all("--seed=1000" in step.args and "--eval.n_episodes=10" in step.args for step in steps)


def test_gpu_targets_load_the_pinned_checkpoint(run):
    pinned = run.Checkpoint(dry_run=True).path

    for name, step in _steps(run):
        if name in ("profile", "eval"):
            assert pinned in step.args or f"--policy.path={pinned}" in step.args, name
        if name in ("fused-eager", "fused-compiled"):
            assert step.env["PIQUANT_POLICY"] == pinned


def test_profile_reads_the_policy_from_the_environment():
    code = "import piquant.profile as p; print(p.POLICY)"
    env = {**os.environ, "PIQUANT_POLICY": "/snapshots/7152f13"}

    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "/snapshots/7152f13"


def test_dry_run_prints_commands_without_running_them(run, capsys):
    run.main(["fused-compiled", "--dry-run"])

    printed = capsys.readouterr().out
    assert "compiled-w8a8.py bf16" in printed
    assert "compiled-w8a8.py w8a8" in printed
