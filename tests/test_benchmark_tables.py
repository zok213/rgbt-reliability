"""The Section 8 tables in docs/BENCHMARKS.md must match docs/results/m3fd_100ep_corrected.json."""

import json
import re
from pathlib import Path
from statistics import mean, stdev

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = json.loads((ROOT / "docs/results/m3fd_100ep_corrected.json").read_text(encoding="utf-8"))["runs"]
SECTION = (ROOT / "docs/BENCHMARKS.md").read_text(encoding="utf-8").replace("−", "-").split("\n## 8. ")[1].split("\n## 9. ")[0]
PART = {p: SECTION.split(f"\n### {p}. ")[1].split("\n### ")[0] for p in "ABC"}
KEYS = ("clean", "glare_only", "shift_only", "corrupt_shift", "drop_rgb")
CONDITIONS = {
    "`Clean`": ("clean", "mAP50"),
    "`Glare-Only`": ("glare_only", "mAP50"),
    "`Shift-Only`": ("shift_only", "mAP50"),
    "`Corrupt+Shift`": ("corrupt_shift", "mAP50"),
    "`Drop-RGB`": ("drop_rgb", "mAP50"),
    "`Clean`, `mAP@50:95`": ("clean", "mAP50_95"),
}


def row(part, prefix):
    """Numbers in each cell after `prefix`, for the first table row that starts with it."""
    line = next(line for line in PART[part].splitlines() if line.startswith(prefix))
    return [[float(x) for x in re.findall(r"[-+]?\d+\.\d+", cell)] for cell in line[len(prefix) :].split(" | ")]


def scores(variant, condition, metric):
    """Values of seeds 42/43/44 with 50% corrupted batches."""
    runs = sorted((r for r in RUNS if r["variant"] == variant and r["corrupted_batch_share"] == 0.5), key=lambda r: r["seed"])
    assert [r["seed"] for r in runs] == [42, 43, 44]
    return [r[condition][metric] for r in runs]


@pytest.mark.parametrize("label", CONDITIONS)
def test_three_seed_tables_match_the_stored_runs(label):
    concat, dropout, v5 = (scores(f"yolo26n-{v}", *CONDITIONS[label]) for v in ("concat", "concat-dropout", "v5"))
    row_a, row_b = row("A", f"| {label} | "), row("B", f"| {label} | ")
    for cell, values in zip(row_a[:2] + row_b[:3], (concat, v5, concat, dropout, v5)):
        assert cell == pytest.approx([mean(values), stdev(values)], abs=1e-4)

    steps = (row_a[2:], v5, concat), (row("B", f"| {label} | dropout | "), dropout, concat), (row("B", f"| {label} | module | "), v5, dropout)
    for cells, high, low in steps:
        diff = [100 * (h - v) for h, v in zip(high, low)]
        assert cells[0] == pytest.approx(diff, abs=0.06)
        assert cells[1] == pytest.approx([mean(diff)], abs=0.06)


def test_single_seed_table_matches_the_stored_runs():
    for variant, share in (("yolo11n-concat", 0.35), ("yolo11n-v5", 0.5), ("yolo26n-concat", 0.35)):
        run = next(r for r in RUNS if (r["variant"], r["corrupted_batch_share"], r["seed"]) == (variant, share, 42))
        cells = row("C", f"| `{variant}` | `{share:.0%}` | ")
        expected = [run[k]["mAP50"] for k in KEYS] + [run["clean"]["mAP50_95"], run["clean"]["recall"]]
        assert [c[0] for c in cells] == pytest.approx(expected, abs=1e-4)
