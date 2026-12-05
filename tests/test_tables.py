import json
from pathlib import Path

import pytest

from piquant.tables import success_table, successes, to_latex, wilson

ROOT = Path(__file__).resolve().parents[1]


def _record(path: Path, pc_success: float, episodes: int = 100) -> None:
    path.write_text(json.dumps({"overall": {"pc_success": pc_success, "n_episodes": episodes}}))


def test_wilson_interval_for_98_of_100():
    low, high = wilson(98, 100)

    assert (round(100 * low, 1), round(100 * high, 1)) == (93.0, 99.4)


def test_wilson_interval_stays_below_one_at_the_ceiling():
    low, high = wilson(100, 100)

    assert high == pytest.approx(1.0)
    assert 0.96 < low < 0.97


def test_successes_reads_the_overall_rate(tmp_path):
    _record(tmp_path / "eval_info.json", 97.0)

    assert successes(tmp_path / "eval_info.json") == (97, 100)


def test_success_table_marks_suites_without_a_record(tmp_path):
    _record(tmp_path / "spatial.json", 99.0)
    config = {
        "conditions": [
            {
                "arithmetic": "BF16",
                "component": "Reference",
                "records": {"libero_spatial": "spatial.json", "libero_object": "spatial.json"},
            },
            {
                "arithmetic": "Fused INT8 W8A8",
                "component": "Language prefix",
                "records": {"libero_spatial": "spatial.json"},
            },
        ]
    }

    suites, rows = success_table(config, tmp_path)

    assert suites == ["libero_spatial", "libero_object"]
    assert rows[1] == ["Fused INT8 W8A8", "Language prefix", "99/100 (94.6-99.8)", "-"]
    assert "Fused INT8 W8A8 & Language prefix & 99/100 (94.6--99.8) & -- \\\\" in to_latex(
        suites, rows
    )


def test_committed_records_give_the_reported_counts():
    config = json.loads((ROOT / "config" / "eval.json").read_text())

    _, rows = success_table(config, ROOT)

    counts = {(row[0], row[1]): [cell.split(" ")[0] for cell in row[2:]] for row in rows}
    assert counts[("BF16", "Reference")] == ["98/100", "100/100"]
    assert counts[("Simulated W8A8", "Action expert")] == ["97/100", "100/100"]
    assert counts[("Fused INT8 W8A8", "Language prefix")] == ["99/100", "-"]
