"""requirements.txt, which environment.yml installs, lists exactly what uv.lock locks."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project"]


def _requirements(text: str) -> list[str]:
    # The header repeats the command that wrote the file, which differs between stdout and -o.
    return [line for line in text.splitlines() if not line.startswith("#")]


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv to export uv.lock")
def test_requirements_match_the_lock():
    exported = subprocess.run(EXPORT, cwd=ROOT, capture_output=True, text=True, check=True).stdout

    assert _requirements((ROOT / "requirements.txt").read_text()) == _requirements(exported), (
        f"requirements.txt is stale; regenerate it with: {' '.join(EXPORT)} -o requirements.txt"
    )
