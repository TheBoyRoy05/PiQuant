"""The report's figures rebuild from the committed run records, with TrueType fonts embedded."""

from pathlib import Path

import pytest

pytest.importorskip("matplotlib", reason="matplotlib installs with the LIBERO dependencies on Linux")

from piquant import figures  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_figures_rebuild_from_the_committed_records(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # the record paths are relative to the repository root

    figures.main(["--out", str(tmp_path)])

    for name in ("gate_projection", "latency_progression"):
        pdf = (tmp_path / f"{name}.pdf").read_bytes()
        assert b"/Type3" not in pdf, f"{name}.pdf embeds Type 3 fonts"
