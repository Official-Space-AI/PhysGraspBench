"""A policy that grips every tofu with one force, whatever limit it is given: what it can score on PG-T2 and PG-T3, with the limits
file that ships (docs/eval_protocol.md, section 10)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from spaceai_benchmark import limits, pgb_t2, pgb_t3, pgb_t3_report, results, tasks  # noqa: E402

from test_pgb_t3 import MARKS, PLACED, episode  # noqa: E402
from test_results import _card  # noqa: E402

LIMITS_FILE = Path(__file__).resolve().parents[1] / "limits" / "limits_20261224_press.json"
SCORERS = {"PG-T2": pgb_t2, "PG-T3": pgb_t3}
FLOOR = pgb_t2.DEFAULT.hold_band[0]


@pytest.fixture(scope="module")
def shipped():
    return limits.load(LIMITS_FILE)[0]


def rows_of(task, data) -> list:
    """(cell, grade, limit of the row, rows) of every part of a task's headline cells that has one limit."""
    return [(c, grade, c.given_share * limits.scoring_limit(limits.entry(data, species, grade)), n)
            for c in task.cells if c.headline for card, n in c.per_object for species, grade in [results._species_grade(card)]]


def passes(task, force, limit_n) -> bool:
    """The verdict of the task's scorer on a carry that is gripped with `force` and set down."""
    return SCORERS[task.id].score_forces(episode(force=force), MARKS, PLACED, True, limit_n)["verdict"] == "success"


def score_of(task, data, force_for) -> tuple:
    """(score line, {(cell, grade): passes}) of a policy that grips a row whose limit is L with force_for(L)."""
    card, got, cells = _card("fixed-width"), {}, {}
    for c, grade, limit_n, n in rows_of(task, data):
        ok = got[c.name, grade] = passes(task, force_for(limit_n), limit_n)
        mine = cells.setdefault(c.name, [])
        # The grades of a PG-T3 start share it; the rows of GA-P have one each.
        first = 0 if c.object_rule == "each" else len(mine)
        mine += [{"row_id": f"{c.name}-{grade}-{i:03d}", "start_setting_id": f"{c.starts_from or c.name}-{first + i:03d}", "grade": grade,
                  "success": ok, "non_finite": False, "rollout_signature": "2" * 64, "record_sha256": "0" * 64, "gpu": "NVIDIA H200"} for i in range(n)]
    entries = [results.cell_result(card, 0, task.id, name, {"id": "x", "version": "0"}, v, data, "5" * 64) for name, v in cells.items()]
    line, = results.task_scores([card], entries)
    return line, got


def forces(task, data) -> list:
    """Every edge of a pass window with the numbers next to it, and a grid over all of them."""
    edges = [e for _, _, limit_n, _ in rows_of(task, data) for e in (FLOOR * limit_n, limit_n)]
    return [f for e in edges for f in (np.nextafter(e, 0.0), e, np.nextafter(e, 99.0))] + list(np.arange(0.1, 1.2 * max(edges), 0.1))


def test_the_pass_window_of_the_soft_pg_t3_grade_meets_no_other(shipped):
    lim = {grade: limit_n for _, grade, limit_n, _ in rows_of(tasks.PG_T3, shipped)}
    assert set(lim) == {o.grade for o in tasks.PG_T3.objects}
    assert all(FLOOR * limit_n > lim["G1"] for grade, limit_n in lim.items() if grade != "G1")
    assert pgb_t3_report.grade_blind_window(shipped)["exists"] is False


def test_one_force_never_passes_every_grade_of_pg_t3_and_scores_nothing(shipped):
    most, seen = 0, set()
    for force in forces(tasks.PG_T3, shipped):
        line, got = score_of(tasks.PG_T3, shipped, lambda limit_n: force)
        assert not all(got.values()) and line["score"] == 0.0, force
        most = max(most, sum(got.values()))
        seen |= {grade for (_, grade), ok in got.items() if ok}
    assert (most, seen) == (2, {"G1", "G2", "G3"})          # up to two thirds of the rows, and each grade by some of the forces


@pytest.mark.parametrize("soft,others,passed,score", [
    (0.9, 0.9, {"G1"}, 0.0), (2.2, 2.2, {"G2", "G3"}, 0.0), (0.9, 2.2, {"G1", "G2", "G3"}, 1.0)])
def test_pg_t3_asks_to_tell_the_soft_grade_from_the_others(shipped, soft, others, passed, score):
    line, got = score_of(tasks.PG_T3, shipped, lambda limit_n: soft if limit_n == 1.0 else others)
    assert {grade for (_, grade), ok in got.items() if ok} == passed and line["score"] == score


def test_one_force_scores_a_quarter_of_pg_t2_at_most(shipped):
    """It passes one of the two grades of GA-P, and no Train start under both limits."""
    scores, of_rows = set(), set()
    for force in forces(tasks.PG_T2, shipped):
        line, got = score_of(tasks.PG_T2, shipped, lambda limit_n: force)
        assert not (got["train", "G3"] and got["train_half", "G3"]) and line["starts_passed"][0]["passed"] == 0, force
        scores.add(line["score"])
        of_rows.add(((got["ga_p", "G1"] + got["ga_p", "G2"]) / 2 + (got["train", "G3"] + got["train_half", "G3"]) / 2) / 2)
    assert max(scores) == 0.25 and max(of_rows) == 0.5          # the second is the score of before, from the rates of the cells
    line, got = score_of(tasks.PG_T2, shipped, lambda limit_n: 1.0)
    assert line["score"] == 0.25 and [k for k, ok in got.items() if ok] == [("ga_p", "G1")]


@pytest.mark.parametrize("task", [tasks.PG_T2, tasks.PG_T3], ids=lambda t: t.id)
def test_a_force_that_follows_the_limit_has_the_whole_score(shipped, task):
    line, got = score_of(task, shipped, lambda limit_n: 0.8 * limit_n)
    assert all(got.values()) and line["score"] == 1.0
