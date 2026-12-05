"""LIBERO success for each condition, rebuilt from the committed eval records with 95% Wilson intervals.

Runs on a CPU: `python -m piquant.tables`. The conditions and their records come from config/eval.json,
the same file `run.py eval` reruns the evaluations from.
"""

import argparse
import json
import math
from pathlib import Path

from rich.console import Console
from rich.table import Table

CONFIG = Path("config/eval.json")
SUITES = {
    "libero_spatial": "Spatial",
    "libero_object": "Object",
    "libero_goal": "Goal",
    "libero_10": "Long",
}
Z_95 = 1.959964  # two-sided 95% quantile of the standard normal


def wilson(successes: int, episodes: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a success rate.

    Wilson, "Probable inference, the law of succession, and statistical inference", JASA 1927,
    https://doi.org/10.1080/01621459.1927.10502953. Unlike the normal interval it stays inside [0, 1]
    at 100/100.
    """
    rate = successes / episodes
    denominator = 1 + z**2 / episodes
    center = (rate + z**2 / (2 * episodes)) / denominator
    half_width = (
        z * math.sqrt(rate * (1 - rate) / episodes + z**2 / (4 * episodes**2)) / denominator
    )
    return center - half_width, center + half_width


def successes(record: Path) -> tuple[int, int]:
    """Successful and total episodes in a lerobot-eval `eval_info.json` record."""
    overall = json.loads(record.read_text())["overall"]
    episodes = overall["n_episodes"]
    return round(overall["pc_success"] * episodes / 100), episodes


def success_table(config: dict, root: Path = Path(".")) -> tuple[list[str], list[list[str]]]:
    """The suites that have records, and one row per condition: arithmetic, component, one cell per suite.

    A cell reads "98/100 (93.0-99.4)", the count and its interval in percent, or "-" without a record.
    """
    suites = [suite for suite in SUITES if any(suite in c["records"] for c in config["conditions"])]
    rows = []
    for condition in config["conditions"]:
        cells = []
        for suite in suites:
            record = condition["records"].get(suite)
            if record is None:
                cells.append("-")
                continue
            count, episodes = successes(root / record)
            low, high = wilson(count, episodes)
            cells.append(f"{count}/{episodes} ({100 * low:.1f}-{100 * high:.1f})")
        rows.append([condition["arithmetic"], condition["component"], *cells])
    return suites, rows


def to_latex(suites: list[str], rows: list[list[str]]) -> str:
    """The table as a booktabs tabular, in the style of report/table/."""
    header = ["Arithmetic", "Quantized component", *(f"{SUITES[s]} $\\uparrow$" for s in suites)]
    lines = [
        "\\centering",
        "\\small",
        f"\\begin{{tabular}}{{ll{'r' * len(suites)}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
        # The suite cells' hyphens become en dashes; the labels pass through.
        *(
            " & ".join([*row[:2], *(cell.replace("-", "--") for cell in row[2:])]) + " \\\\"
            for row in rows
        ),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--latex", type=Path, help="also write the table as LaTeX to this path")
    args = parser.parse_args(argv)

    suites, rows = success_table(json.loads(args.config.read_text()))
    table = Table(title="LIBERO success out of 100 episodes, with 95% Wilson intervals in percent")
    table.add_column("Arithmetic")
    table.add_column("Quantized component")
    for suite in suites:
        table.add_column(SUITES[suite], justify="right")
    for row in rows:
        table.add_row(*row)
    Console().print(table)

    if args.latex:
        args.latex.parent.mkdir(parents=True, exist_ok=True)
        args.latex.write_text(to_latex(suites, rows))


if __name__ == "__main__":
    main()
