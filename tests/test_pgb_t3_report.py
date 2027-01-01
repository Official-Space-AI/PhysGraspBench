"""pgb_t3_report: a PG-T3 run scored with pgb-t3-v1, its tables per cell and grade, Levels 1 and 2, the grade-blind
marks and experiment 3."""

import dataclasses
import json
import math

import pytest

pytest.importorskip("pyarrow")

from spaceai_benchmark import pgb_t3, pgb_t3_report, protocol, results, signature  # noqa: E402
from spaceai_benchmark.runner import manifest as run_manifest  # noqa: E402

import test_pgb_t2 as t2  # noqa: E402
from test_pgb_t3 import frozen_row, write_t3  # noqa: E402

FROZEN_SET = "e" * 64
FOUR = [(200, 205, 0.3), (210, 215, 0.3), (220, 225, 0.3)]  # three touches before the grip: four contact starts

# (grade, grip force, grade guess, touches): what each Train row of the run does.
EPISODES = [
    ("G1", 0.6, 0, ()),       # success, right guess
    ("G2", 1.1, 1, ()),       # success, right guess
    ("G3", 2.0, 2, ()),       # success, right guess
    ("G3", 1.1, 1, ()),       # guessed G2, which feels the same: a right guess, held below the G3 band
    ("G2", 1.1, None, ()),    # success without a guess
    ("G1", 0.6, 0, FOUR),     # a fourth contact start
]


def manifest():
    m = t2.manifest(policy="ReferenceTouchC3", track="touch",
                    inputs=["sim_time_s", "robot.gripper_width_m", protocol.OBS_LIMIT_KEY, run_manifest.TOUCH_INPUT])
    assert run_manifest.problems(m) == []
    return m


@pytest.fixture
def run(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    copies = tmp_path / "frozen" / "cards"
    copies.mkdir(parents=True)
    for p in t2.CARD_FILES.values():
        (copies / p.name).write_bytes(p.read_bytes())
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest()))
    rows = {}
    for i, (grade, grip, guess, touches) in enumerate(EPISODES):
        _, row_id = write_t3(run_dir, uid=f"pg-t3-train-r{i:03d}", grip=grip, touches=touches, grade_guess=guess)
        rows[("train", row_id)] = frozen_row(row_id, grade=grade, start_setting=f"s{i // 3:03d}")
    release = {"frozen_sets": {"PG-T3": FROZEN_SET}, "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256,
               "limits": {"version": "20261208_b3"}, "rollout_signatures": {"PG-T3": {"reference-touch": "2" * 64}}}
    return {"dir": run_dir, "rows": rows, "release": release, "limits": t2.limits_file(tmp_path),
            "frozen": tmp_path / "frozen", "tmp": tmp_path}


def score_run(run, **kw):
    return pgb_t3_report.score_run(run["dir"], run["limits"], frozen_dir=run["frozen"], release=run["release"],
                                   row_loader=lambda cell, rid: (run["rows"][(cell, rid)], FROZEN_SET), **kw)


def test_the_cell_table_holds_the_verdict_per_grade(run):
    report, episodes = score_run(run, allow_partial=True)
    assert report["status"] == "ok" and report["scorer"]["id"] == "pgb-t3-v1"
    c = report["cells"]["train"]
    assert (c["rows_scored"], c["successes"], c["fails"]) == (6, 4, 2)
    assert c["failure_classes"] == {"hold_below_band": 1, "too_many_contacts": 1}
    assert {g: (t["successes"], t["rows_scored"]) for g, t in c["grades"].items()} == {
        "G1": (1, 2), "G2": (2, 2), "G3": (1, 2)}
    assert c["grades"]["G1"]["rows_frozen"] == 50 and c["rows_frozen"] == 150
    assert c["contact_starts"] == {"1": 5, "4": 1} and c["touch_ok"] == [5, 6]
    assert c["headline_cell"] is True
    passed = report["starts_passed"]          # s000 passes its three rows, s001 one of three
    assert (passed["passed"], passed["starts"], passed["starts_not_complete"], passed["rows_per_start"]) == (1, 2, 0, 3)
    # Each episode names its start setting, for intervals that resample start settings.
    assert sorted(e["start_setting_id"] for e in episodes) == ["s000"] * 3 + ["s001"] * 3


def test_the_hold_columns_are_f_hold_over_the_true_limit(run):
    c = score_run(run, allow_partial=True)[0]["cells"]["train"]
    g3 = c["grades"]["G3"]
    assert g3["hold_over_limit_median"] == pytest.approx((2.0 / 2.9 + 1.1 / 2.9) / 2)
    assert g3["in_band"] == [1, 2] and c["in_band"] == [5, 6]


def test_the_band_share_includes_both_ends():
    rows = [{"hold": {"hold_over_limit": x}} for x in (0.6, 1.0, math.nextafter(0.6, 0.0), math.nextafter(1.0, 2.0))]
    assert pgb_t3_report.hold_columns(rows)["in_band"] == [2, 4]


def test_levels_one_and_two_count_a_missing_guess_as_a_fail(run):
    lv = score_run(run, allow_partial=True)[0]["cells"]["train"]["levels"]
    # With the limits of this run no force passes in both G2 and G3, so Level 2 passes on G1 alone.
    assert lv["guesses_given"] == [5, 6] and lv["level1_correct"] == [5, 6] and lv["level2_pass"] == [2, 6]
    assert lv["level1_accuracy_among_given"] == 1.0
    assert lv["confusion_true_by_guess"] == {"0": {"0": 2}, "1": {"1": 1, "none": 1}, "2": {"2": 1, "1": 1}}
    assert lv["median_abs_e_lim"] == 0.0
    # The prior guesses the middle limit, a firm one: right on the four rows of G2 and G3.
    assert lv["prior"] == {"guess": 1, "level1_rate": pytest.approx(4 / 6)}
    assert lv["skill_accuracy"] == pytest.approx((5 / 6 - 4 / 6) / (1 - 4 / 6))


def test_a_policy_that_never_guesses_has_no_skill():
    limits_now = [1.0, 2.5, 3.4]
    table = pgb_t3_report.level_table([{"levels": pgb_t3.levels(None, limits_now, v)} for v in limits_now])
    assert (table["level1_correct"], table["prior"]["level1_rate"], table["skill_accuracy"]) == ([0, 3], pytest.approx(2 / 3), None)


def test_the_verdicts_feed_results_cell_result(run):
    report, _ = score_run(run, allow_partial=True)
    entries = report["verdicts"]["train"]
    assert sorted(e["success"] for e in entries) == [False, False, True, True, True, True]
    card = {"name": "reference-touch", "seeds": [{"seed": 0, "checkpoint_sha256": "3" * 64}], "track": "touch",
            "recipe": None}
    data, _ = pgb_t3_report.limits.load(run["limits"])
    r = results.cell_result(card, 0, "PG-T3", "train", report["scorer"], entries, data, report["scoring_signature"])
    assert (r["successes"], r["rows_scored"], r["status"]) == (4, 6, "partial")
    assert {g: (b["successes"], b["rows_scored"]) for g, b in r["grades"].items()} == {"G1": (1, 2), "G2": (2, 2), "G3": (1, 2)}
    assert r["failures"] == {"hold_below_band": 1, "too_many_contacts": 1}


def test_rows_the_grade_blind_floors_pass_are_marked(run, tmp_path):
    report, episodes = score_run(run, allow_partial=True)
    floor = tmp_path / "fixed_width_episodes.jsonl"
    floor.write_text("\n".join(json.dumps({"cell": e["cell"], "row_id": e["row_id"], "success": e["grade"] == "G1"})
                               for e in episodes) + "\n")
    report, episodes = score_run(run, allow_partial=True, grade_blind=[floor])
    solved = report["cells"]["train"]["solved_without_adjustment"]
    assert solved["rows_solved_without_adjustment"] == 2
    assert (solved["verdict_on_the_other_rows"]["successes"], solved["verdict_on_the_other_rows"]["rows_scored"]) == (
        3, 4)
    assert sum(e["solved_without_adjustment"] for e in episodes) == 2
    assert report["grade_blind_runs"] == ["fixed_width_episodes.jsonl"]


def test_experiment_3_compares_the_floor_of_c_with_a(run):
    e3 = score_run(run, allow_partial=True)[0]["experiment_3"]
    assert e3["window_n"] == [pytest.approx(1.74), 0.8] and e3["exists"] is False and e3["simulated"] is None


def test_experiment_3_has_a_window_when_the_floor_of_c_is_a(monkeypatch):
    given = dict(zip([o.grade for o in pgb_t3.TASK.objects], (0.9, 1.2, 1.5)))
    monkeypatch.setattr(pgb_t3_report.limits, "entry", lambda data, species, grade: given[grade])
    monkeypatch.setattr(pgb_t3_report.limits, "scoring_limit", lambda e: e)
    e3 = pgb_t3_report.grade_blind_window({})
    assert e3["window_n"] == [pytest.approx(0.9), 0.9] and e3["exists"] is True


def test_the_scoring_signature_follows_the_touch_and_band_constants(run):
    a = score_run(run, allow_partial=True)[0]["scoring_signature"]
    b = score_run(run, allow_partial=True, constants=dataclasses.replace(pgb_t3.DEFAULT, max_contact_starts=4))[0]
    c = score_run(run, allow_partial=True, constants=dataclasses.replace(pgb_t3.DEFAULT, hold_band=(0.4, 1.0)))[0]
    assert len({a, b["scoring_signature"], c["scoring_signature"]}) == 3
    assert b["cells"]["train"]["failure_classes"] == {"hold_below_band": 1}
    assert signature.is_hex64(a)


def test_a_run_without_every_frozen_row_is_refused(run):
    report, _ = score_run(run)
    assert report["status"] == "refused"
    assert {r["refused"] for r in report["run_refusals"]} == {"rows_missing"}


def test_a_record_given_another_list_is_refused_and_listed_once(run):
    write_t3(run["dir"], uid="pg-t3-train-r006", limit_n=[0.8, 1.6, 3.0])
    run["rows"][("train", "pg.t3.train.r006")] = frozen_row("pg.t3.train.r006")
    report, _ = score_run(run, allow_partial=True)
    assert [r["refused"] for r in report["refused_records"]] == ["limit_given"]
    assert {"row_id": "pg.t3.train.r006", "refused": "limit_given"} in report["verdicts"]["train"]


def test_a_force_not_valid_band_stays_in_the_rate_as_the_protocol_decided(run):
    # F_L 1.9 and F_R 1.7 through the whole hold (rows 502 to 651) of a G3 row: no hold substep is valid, so the
    # episode would fail only on substeps that are not valid (protocol section 2).
    _, row_id = write_t3(run["dir"], uid="pg-t3-train-r007", grip=1.7, left=[(502, 652, 1.9)])
    run["rows"][("train", row_id)] = frozen_row(row_id, start_setting="s002")
    report, episodes = score_run(run, allow_partial=True)
    c = report["cells"]["train"]
    assert (c["rows_scored"], c["force_not_valid"], c["force_not_valid_counting"]) == (7, 1, "in_denominator")
    assert (c["rate"], c["rate_force_not_valid_excluded"]) == (4 / 7, 4 / 6)
    assert next(v for v in report["verdicts"]["train"] if v["row_id"] == row_id)["force_not_valid"] is True
    ep = next(e for e in episodes if e["row_id"] == row_id)
    assert (ep["verdict"], ep["hold"]["status"], ep["hold"]["n_hold_invalid"]) == ("force_not_valid", "not_valid",
                                                                                   1500)
    assert ep["hold"]["hold_over_limit"] is None


def test_a_hold_under_the_floor_on_its_valid_substeps_is_a_fail_in_the_run(run):
    # The same imbalance through 52 % of the hold (rows 502 to 579): 1.9 N over every hold substep, 1.7 N over the
    # valid ones, under the 1.74 N floor.
    _, row_id = write_t3(run["dir"], uid="pg-t3-train-r008", grip=1.7, left=[(502, 580, 1.9)])
    run["rows"][("train", row_id)] = frozen_row(row_id, start_setting="s002")
    report, episodes = score_run(run, allow_partial=True)
    ep = next(e for e in episodes if e["row_id"] == row_id)
    assert (ep["verdict"], ep["failure_class"], ep["hold"]["n_hold_invalid"]) == ("fail", "hold_below_band", 780)
    assert report["cells"]["train"]["force_not_valid"] == 0


def test_the_command_line_exits_0_when_nothing_is_refused_and_2_otherwise(run, tmp_path, monkeypatch):
    rows = run["rows"]
    monkeypatch.setattr(pgb_t3_report, "load_row", lambda frozen_dir, cell, rid: (rows[(cell, rid)], FROZEN_SET))
    rel = tmp_path / "release.json"
    rel.write_text(json.dumps({"release": run["release"]}))
    out = tmp_path / "out"
    args = [str(run["dir"]), "--limits", str(run["limits"]), "--frozen", str(run["frozen"]), "--release", str(rel),
            "--out", str(out)]
    assert pgb_t3_report.main(args + ["--allow-partial"]) == pgb_t3_report.EXIT_OK
    report = json.loads((out / pgb_t3_report.REPORT_FILE).read_text())
    assert report["cells"]["train"]["successes"] == 4
    assert len((out / pgb_t3_report.EPISODES_FILE).read_text().splitlines()) == 6
    assert pgb_t3_report.main(args) == pgb_t3_report.EXIT_REFUSED


def test_a_row_whose_policy_failed_fails_its_grade_and_its_start(run):
    failed = {"train": [{"row_id": f"pg.t3.train.r00{i}", "start_setting_id": s, "species": "tofu", "grade": g, "policy_failed": True}
                        for i, s, g in ((7, "s002", "G1"), (8, "s002", "G2"), (9, "s002", "G3"))]}
    floor = run["tmp"] / "floor.jsonl"
    floor.write_text(json.dumps({"cell": "train", "row_id": "pg.t3.train.r007", "success": True}))
    report, episodes = score_run(run, allow_partial=True, failed=failed, grade_blind=[floor])
    c = report["cells"]["train"]
    assert (c["rows_scored"], c["successes"], c["fails"], c["rate"]) == (9, 4, 5, 4 / 9) and len(episodes) == 6
    assert {g: (t["successes"], t["rows_scored"]) for g, t in c["grades"].items()} == {"G1": (1, 3), "G2": (2, 3), "G3": (1, 3)}
    assert c["failure_classes"]["policy_error"] == 3 and c["levels"]["rows"] == 6
    solved = c["solved_without_adjustment"]
    assert (solved["rows_solved_without_adjustment"], solved["verdict_on_the_other_rows"]["rows_scored"]) == (1, 8)
    passed = report["starts_passed"]
    assert (passed["passed"], passed["starts"], passed["starts_not_complete"]) == (1, 3, 0)
    assert [v["grade"] for v in report["verdicts"]["train"][-3:]] == ["G1", "G2", "G3"]
    with pytest.raises(ValueError, match="has a record"):
        score_run(run, allow_partial=True, failed={"train": [{**failed["train"][0], "row_id": "pg.t3.train.r000"}]})
