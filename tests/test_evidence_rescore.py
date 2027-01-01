"""The results kept in docs/evidence, computed again from the rows that stand beside them by the scoring code that is here.

A results file is built again by `results.cell_result` and `results.build` from what it says of every start setting, and has to come out as it
is printed: counts and words exactly, and numbers too, which JSON holds in full. Its hashes are held against the frozen rows, limits,
settings and scorers of this repository. In a table the verdicts are taken again from the printed readings, and a number is equal when it
rounds to the digits that are printed.

Three things are taken as printed, for nothing in the repository gives them: the hash of the records, which are not here, the
failure class of a row and, on PG-T3, the grade of a row that failed. Their sums are checked.

Every results file and table is in one of the lists below, and one that is in none fails. Nothing here simulates.
"""

import csv
import functools
import json
from pathlib import Path

import pytest

import test_compare_models
from spaceai_benchmark import aggregate, e4, limits, outside, pgb_t2_report, pgb_t3_report, release, results, rollout

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "evidence"

RESULTS = (
    "tofu_scripts_h200_20261229/results_pg-t2.json", "tofu_scripts_h200_20261229/results_pg-t3.json",
    "tofu_dp_h200_20261229/results_pg-t2.json", "tofu_dp_h200_20261229/results_pg-t3.json",
)
E4_TABLES = ("e4_dp_20261229.csv", "e4_scripts_20261225.csv")
SWEEP, STEPS = "scripted_width_sweep_20261225.csv", "tofu_width_steps.csv"
RESCORED_ELSEWHERE = {test_compare_models.ROWS.name: "test_compare_models.py, against tofu_dp_h200_20261229/results_pg-t2.json"}
NOT_RESCORED = {}       # {file: why it is not computed again}


def table(name) -> list:
    with open(EVIDENCE / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def differences(printed, again, where="") -> list:
    """Every place where two JSON values are not the same, type and all."""
    if isinstance(printed, dict) and isinstance(again, dict):
        return [d for k in sorted({*printed, *again}) for d in
                (differences(printed[k], again[k], f"{where}.{k}") if k in printed and k in again else
                 [f"{where}.{k}: only {'printed' if k in printed else 'computed again'}"])]
    if isinstance(printed, list) and isinstance(again, list) and len(printed) == len(again):
        return [d for i, (a, b) in enumerate(zip(printed, again)) for d in differences(a, b, f"{where}[{i}]")]
    return [] if type(printed) is type(again) and printed == again else [f"{where}: printed {printed!r}, computed again {again!r}"]


def rounds_to(value, text) -> bool:
    """Whether a value is the printed one, to the digits that are printed."""
    digits = len(text.partition(".")[2])
    return abs(value - float(text)) <= 0.5 * 10.0 ** -digits * (1 + 1e-9)


def test_every_results_file_and_table_is_in_one_list():
    listed = [*RESULTS, *E4_TABLES, SWEEP, STEPS, *RESCORED_ELSEWHERE, *NOT_RESCORED]
    there = {p.relative_to(EVIDENCE).as_posix() for kind in ("*.json", "*.csv") for p in EVIDENCE.rglob(kind)}
    assert len(set(listed)) == len(listed)
    assert sorted(there - set(listed)) == [], "new: compute it again here, say in RESCORED_ELSEWHERE where that is done, or name it in NOT_RESCORED with the reason"
    assert sorted(set(listed) - there) == [], "listed and not there"


# ----- Results files -----


@functools.lru_cache(maxsize=None)
def ours(task_id, version) -> dict:
    """`release.of` a task, with the scorers under the version a file names: they sign their version, and a new number alone is no new rule."""
    with pytest.MonkeyPatch.context() as m:
        for module in (aggregate, pgb_t2_report, pgb_t3_report):
            m.setattr(module, "__version__", version)
        return release.of.__wrapped__(task_id, str(ROOT))


def grasp_verdicts(e, frozen_rows) -> list:
    """The verdicts of an entry, from the rows that every start setting passed."""
    at, out = {}, []
    for row_id, start in frozen_rows.items():
        at.setdefault(start, []).append(row_id)
    assert set(e["starts"]) == set(at) and all(n == len(at[s]) for s, (_, n) in e["starts"].items())
    for start, (k, _) in e["starts"].items():
        out += [{"row_id": r, "start_setting_id": start, "success": j < k, "non_finite": False} for j, r in enumerate(at[start])]
    failed = [v for v in out if not v["success"]]
    classes = [c for c, n in e["failures"].items() for _ in range(n)]
    assert len(classes) + e["force_not_valid_rows"] == len(failed), "the failures are not as many as the rows that did not pass"
    for v, c in zip(failed, classes + [None] * e["force_not_valid_rows"]):
        v.update(failure=c, non_finite=c == results.NON_FINITE, force_not_valid=c is None)
    if "grades" in e:
        blocks = e["grades"].items()
        for some, grades in ((failed, [g for g, b in blocks for _ in range(b["rows_scored"] - b["successes"])]),
                             ([v for v in out if v["success"]], [g for g, b in blocks for _ in range(b["successes"])])):
            assert len(some) == len(grades), "the grades do not add up to the starts"
            for v, g in zip(some, grades):
                v["grade"] = g
    return out


def built_again(body) -> dict:
    """The file from its own rows, with the release, the limits and the scorers of this repository."""
    named, = body["release"]["frozen_sets"]
    here = ours(named, body["benchmark_version"])
    cards = {m["name"]: {k: v for k, v in m.items() if k != "status"} for m in body["models"]}
    entries = []
    for e in body["results"]:
        key = e["task"], e["cell"]
        assert e["refused"] == [] and results.POLICY_ERROR not in e["failures"], "rows without a record: teach this test to read them"
        said = grasp_verdicts(e, here["rows"][key])
        signed = e["rollout_signatures"]
        said = [{**v, "record_sha256": "0" * 64, "gpu": e["gpu"], "rollout_signature": signed[i % len(signed)]} for i, v in enumerate(said)]
        scorer, signature = here["scorers"][key]
        entries.append(results.cell_result(cards[e["model"]], e["seed"], *key, scorer, said, here["limits"], signature))
    return json.loads(json.dumps(results.build(here["release"], list(cards.values()), entries, body["benchmark_version"])))


@pytest.mark.parametrize("name", RESULTS)
def test_a_results_file_comes_out_of_its_rows_again(name):
    body = json.loads((EVIDENCE / name).read_text(encoding="utf-8"))
    again = built_again(body)
    # The hash of the records needs the records. A file keeps the format it was written in, and the code reads both.
    assert body["format_version"] in results.READ_VERSIONS
    again["format_version"] = body["format_version"]
    # So does the note of tools/renumber_results.py, which stands in a file that was carried over to a new version.
    again.update({k: body[k] for k in (results.RENUMBERED,) if k in body})
    for mine, e in zip(again["results"], body["results"]):
        mine["records_sha256"] = e["records_sha256"]
    assert differences(body, again) == []
    # What is within the entries: the side of its limit each reading is on, the classes, the signatures.
    named, = body["release"]["frozen_sets"]
    assert results.problems(body, ours(named, body["benchmark_version"])["limits"]) == []


@pytest.mark.parametrize("name", [n for n in RESULTS if n.startswith("tofu_scripts")])
def test_the_scripted_policies_are_those_that_are_here(name):
    """The hash of a script is over its settings, which are in the code."""
    body = json.loads((EVIDENCE / name).read_text(encoding="utf-8"))
    task_id, = body["release"]["frozen_sets"]
    for card in body["models"]:
        made = outside.make(f"spaceai_benchmark.tofu_scripts:{card['name'].replace('scripted-', 'by_')}", task_id)
        assert [s["checkpoint_sha256"] for s in card["seeds"]] == [made.checkpoint_sha256]


# ----- Tables with the forces of every run -----


def force_verdict(task, limit_n, hold_n, peak_n, starts=1, placed=True) -> tuple:
    """`e4.verdict` from printed forces, all of which could be judged."""
    limit_n, peak_n = float(limit_n), float(peak_n)
    return e4.verdict(task, finite=True, placed=placed, eligible=True, limit_n=limit_n, peak_valid=peak_n, over_valid=peak_n > limit_n,
                      over_invalid=False, window_any=True, hold_n=float(hold_n) if hold_n else None, starts=starts)


@pytest.mark.parametrize("name", E4_TABLES)
def test_the_verdicts_of_the_solver_check_follow_from_its_forces(name):
    """The tables do not say how often the pads touched, so that rule of PG-T3 is taken as kept."""
    data, wrong = limits.load(ROOT / release.LIMITS_FILE)[0], []
    frozen_rows = {task: rollout.task_rows(ROOT / "frozen", task) for task in ("PG-T2", "PG-T3")}
    rows = table(name)
    for r in rows:
        row = frozen_rows[r["task"]][r["row_id"]]
        limit = limits.scoring_limit(limits.entry(data, row["species"], row["grade"])) * limits.share_of(row)
        assert (r["cell"], r["grade"]) == (row["cell"], row["grade"]) and rounds_to(limit, r["limit_n"]), r["row_id"]
        replays = {}
        for v in e4.VARIANTS:
            said, why = force_verdict(r["task"], r["limit_n"], r[f"hold_n_{v}"], r[f"peak_n_{v}"])
            replays[v] = {"verdict": said, "finite": True, "peak_valid_n": float(r[f"peak_n_{v}"])}
            if r[f"verdict_{v}"] != (why or said):
                wrong.append((r["controller"], r["row_id"], v, r[f"verdict_{v}"], why or said))
        changed = " ".join(v for v, flip in e4.compare_pair(None, replays)["flips"].items() if flip)
        if r["changed"] != changed:
            wrong.append((r["controller"], r["row_id"], "changed", r["changed"], changed))
    assert rows and wrong == []


def test_the_verdicts_of_the_width_sweep_follow_from_its_forces():
    """Whether a tofu was pressed too hard before or after the lift takes the record; that it was does not."""
    rows = table(SWEEP)
    wrong = []
    for i, r in enumerate(rows):
        said, why = force_verdict(r["task"], r["limit_n"], r["hold_n"], r["peak_n"])
        if r["verdict"].removesuffix("_before_lift") != (why or said):
            wrong.append((i, r["verdict"], why or said))
    assert rows and wrong == []


def test_the_verdicts_of_the_width_steps_follow_from_their_forces():
    rows = table(STEPS)
    wrong = []
    for r in rows:
        peak = max(float(r[k]) for k in ("peak_closing_n", "peak_holding_n", "peak_setting_down_n"))
        said, why = force_verdict(r["task"], r["limit_n"], r["hold_force_n"], peak, int(r["contact_starts"]), r["placed"] == "True")
        if (r["verdict"], r["failure"]) != (said, why or ""):
            wrong.append((r["variant"], r["row_id"], r["verdict"], r["failure"], said, why))
    assert rows and wrong == []
