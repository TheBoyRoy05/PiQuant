"""Every module and script that run.py and the README name imports cleanly, so a broken command fails on a CPU.

runpy executes each script's imports and definitions under a name other than __main__, so scripts with a
main guard stop there. The two eval wrappers that call lerobot_eval.main() at import get a no-op instead.
"""

import importlib
import runpy
import sys
from pathlib import Path

import pytest
from lerobot.scripts import lerobot_eval

ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    "piquant.adarms",
    "piquant.profile",
    "piquant.roofline",
    "piquant.figures",
    "piquant.tables",
    "piquant.timing",
    "piquant.w8a8",
]
SCRIPTS = sorted(
    [*(ROOT / "report" / "results").glob("*/*.py"), ROOT / "scripts" / "record_token_counts.py"]
)


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_script_imports(script, monkeypatch):
    # `python script.py` puts the script's folder first on sys.path, which sibling imports rely on.
    monkeypatch.setattr(sys, "path", [str(script.parent), *sys.path])
    monkeypatch.setattr(lerobot_eval, "main", lambda: None)
    # Records the original, so it comes back after a wrapper replaces it.
    monkeypatch.setattr(lerobot_eval, "make_policy", lerobot_eval.make_policy)
    try:
        runpy.run_path(str(script), run_name="__import_check__")
    except ModuleNotFoundError as error:
        if error.name == "triton":
            pytest.skip("needs Triton, which PyTorch installs on Linux only")
        raise
