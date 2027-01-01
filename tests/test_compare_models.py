"""tools/compare_models.py: the primary comparison of the two learned models, from the verdicts of their rows."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_models", ROOT / "tools" / "compare_models.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)
EVIDENCE = ROOT / "docs" / "evidence"
ROWS = EVIDENCE / "dp_tofu_rows_20261229.csv"
PUBLISHED = {                               # {file: the difference, its interval and the line}
    ROWS.name: (0.193056, [0.143056, 0.245833], "+19.3 points [+14.3, +24.6]")}


@pytest.mark.parametrize("name", PUBLISHED)
def test_the_published_difference_comes_from_the_rows_kept_as_evidence(tmp_path, capsys, name):
    difference, interval, line = PUBLISHED[name]
    assert tool.main(["compare", str(EVIDENCE / name), "--json", str(tmp_path / "out.json")]) == 0
    out = json.loads((tmp_path / "out.json").read_text())
    assert (out["a"], out["b"], out["seeds"]) == ("dp-touch", "dp-vision", [0, 1, 2])
    assert out["primary"]["difference"] == pytest.approx(difference, abs=1e-6)
    assert out["primary"]["interval"] == pytest.approx(interval, abs=1e-6)
    assert f"dp-touch minus dp-vision, seeds [0, 1, 2]: {line}" in capsys.readouterr().out
    # McNemar's p is given for one seed only, and the cell without a force score is not in the score.
    assert all("mcnemar_p" not in c["all_seeds"] and "mcnemar_p" in c["per_seed"]["0"] for c in out["per_cell"].values())
    assert [c for c, q in out["per_cell"].items() if not q["headline"]] == ["ga_s"]


def test_the_rows_kept_as_evidence_are_those_of_the_results_file():
    with open(ROWS, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    body = json.loads((ROOT / "docs/evidence/tofu_dp_h200_20261229/results_pg-t2.json").read_text(encoding="utf-8"))
    entries = [e for e in body["results"] if e["task"] == "PG-T2"]
    assert len(entries) == 2 * 3 * 4
    for e in entries:
        assert tool.starts(rows, f"{e['model']}-s{e['seed']}", e["cell"]) == e["starts"], (e["model"], e["seed"], e["cell"])


def _write(folder, row_ids):
    folder.mkdir(parents=True)
    (folder / tool.EPISODES).write_text("".join(json.dumps(
        {"row_id": r, "cell": "ga_p", "grade": "G1", "start_setting_id": r, "success": True, "non_finite": False}) + "\n" for r in row_ids))


def test_a_seed_without_a_row_is_refused(tmp_path):
    _write(tmp_path / "a" / "seed-0", ["r0", "r1"])
    _write(tmp_path / "b" / "seed-0", ["r0"])
    with pytest.raises(ValueError, match="lack a verdict"):
        tool.read_verdicts([f"a={tmp_path / 'a'}", f"b={tmp_path / 'b'}"])


def test_two_models_need_the_same_seeds():
    row = {k: "x" for k in tool.FIXED}
    with pytest.raises(ValueError, match="same seeds"):
        tool.models_of([{**row, "a-s0": 1, "a-s1": 1, "b-s0": 1}])
