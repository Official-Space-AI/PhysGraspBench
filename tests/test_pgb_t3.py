"""pgb-t3-v1: the touch and band rules, the levels, a record.

The rule tests build per-substep arrays of the touch carry route (982 frames, 10 substeps): close 1800 to 4119, lift
from 4120, hold 5020 to 6519, carry 6520 to 8019, the first place waypoint from 8020 and the second from 8620.
The record tests write format 2.1 records with record_check.write_record on the put-down episode of tests/test_pgb_t1.py
on that route, which pgb-t1-v1 scores as placed under criterion B. Run tests are in tests/test_pgb_t3_report.py.
"""

import math

import numpy as np
import pytest

from spaceai_benchmark import limits, pgb_t2, pgb_t3, protocol, tasks
from spaceai_benchmark.pgb_t1 import Refused

C = pgb_t3.DEFAULT
S = protocol.SUBSTEPS
N = 982 * S
MARKS = pgb_t2.Marks(lift_start=4120, hold=(5020, 6520), place1_start=8020, place2_start=8620)
GRIP_AT = 2600
MASS = 0.013287
LIMITS = (0.8, 1.6, 2.9)
NOW = [1.0, 2.5, 3.4]       # limits_20261224_press; the last two feel the same
PLACED = pgb_t2.Motion(True, True, True, 430, "success")


def episode(force=2.0, touches=(), grip_at=GRIP_AT, open_at=8700, support_until=4170):
    """A placed touch-first grasp: touches (start, end, force) before the grip, the grip from grip_at at `force` on both
    pads, the jaws opening at the speed cap from open_at, the support under the object until lift-off and again from
    the middle of the first place waypoint."""
    f = np.zeros((N, 2))
    for a, b, level in touches:
        f[a:b] = level
    f[grip_at:open_at] = force
    sp = np.full(N, 0.0484)
    sp[1800:grip_at] = np.linspace(0.0484, 0.0184, grip_at - 1800)
    sp[grip_at:] = 0.0184
    sp[open_at:] = 0.0184 + np.arange(1, N - open_at + 1) * protocol.JAW_SPEED_CAP_M_PER_S * C.dt
    f[open_at:] = 0.0
    g = np.zeros(N)
    g[:support_until] = 0.13
    g[8300:] = 0.13
    return pgb_t2.EpisodeForces(f, sp, np.zeros(N), g, np.zeros(N), MASS, 0.5)


def score(ep, motion=PLACED, eligible=True, limit_n=2.9, marks=MARKS):
    return pgb_t3.score_forces(ep, marks, motion, eligible, limit_n)


# ----- Contact events (tasks.PG_T3 touch_rule) -----


def test_a_direct_grasp_is_one_contact_start():
    out = score(episode())
    assert out["touch"]["starts"] == 1 and out["touch"]["start_substeps"] == [GRIP_AT]
    assert out["verdict"] == "success" and out["stages"]["touch_ok"] is True


def test_a_break_of_30_substeps_starts_a_new_contact_and_29_does_not():
    two = score(episode(touches=[(2000, 2100, 0.3)], grip_at=2130))["touch"]
    one = score(episode(touches=[(2000, 2101, 0.3)], grip_at=2130))["touch"]
    assert (two["starts"], one["starts"]) == (2, 1)
    assert two["events"][0] == (2000, 2099)


def test_contact_starts_count_up_to_the_substep_before_the_lift():
    ep = episode(touches=[(1900, 1950, 0.3), (2000, 2050, 0.3), (2100, 2150, 0.3)], grip_at=4120)
    out = score(ep)["touch"]
    assert out["starts"] == 3 and len(out["events"]) == 4  # the grip starting with the lift is not counted


def test_three_contact_starts_pass_and_a_fourth_fails():
    three = [(1900, 1950, 0.3), (2000, 2050, 0.3)]
    four = three + [(2100, 2150, 0.3)]
    assert score(episode(touches=three))["verdict"] == "success"
    out = score(episode(touches=four))
    assert (out["verdict"], out["failure_class"], out["touch"]["starts"]) == ("fail", "too_many_contacts", 4)
    assert out["stages"]["touch_ok"] is False


def test_a_reading_at_the_threshold_is_not_contact():
    ep = episode(touches=[(2000, 2050, protocol.PAD_CONTACT_THRESHOLD_N)])
    assert score(ep)["touch"]["starts"] == 1


def test_contact_time_is_reported_before_the_lift_and_over_the_record():
    t = score(episode(touches=[(2000, 2060, 0.3)]))["touch"]
    assert t["contact_time_to_lift_s"] == pytest.approx((60 + 4120 - GRIP_AT) * C.dt)
    assert t["contact_time_s"] == pytest.approx((60 + 8700 - GRIP_AT) * C.dt)


def test_the_touches_are_inside_the_force_window_so_a_hard_touch_fails():
    out = score(episode(touches=[(2000, 2050, 3.0)]), limit_n=2.9)
    assert (out["verdict"], out["failure_class"]) == ("fail", "over_limit_before_lift")


# ----- F_hold band (tasks.PG_T3 hold_force) -----


@pytest.mark.parametrize(("force", "verdict", "failure"), [
    (0.6 * 2.9, "success", None),                  # F_hold exactly 0.6 x 2.9 N
    (np.nextafter(0.6 * 2.9, 0.0), "fail", "hold_below_band"),
    (np.nextafter(0.6 * 2.9, 3.0), "success", None),
    (2.9, "success", None),                         # F_jaw exactly at the limit (force_ok)
    (np.nextafter(2.9, 3.0), "fail", "over_limit_before_lift"),
])
def test_the_band_and_limit_boundaries(force, verdict, failure):
    out = score(episode(force=force))
    assert (out["verdict"], out["failure_class"]) == (verdict, failure)
    assert out["hold"]["hold_force_n"] == force


def test_f_hold_is_the_median_over_every_hold_substep():
    ep = episode(force=2.0)
    ep.f_jaw[5020:5769] = 1.0  # 749 substeps at 1.0 N, 2 at 1.2 N and 749 at 2.0 N: the two middle values are 1.2
    ep.f_jaw[5769:5771] = 1.2
    out = score(ep)
    assert out["hold"]["hold_force_n"] == pytest.approx(1.2)
    assert (out["verdict"], out["failure_class"]) == ("fail", "hold_below_band")


def test_a_hold_under_the_floor_on_its_valid_substeps_fails():
    ep = episode(force=1.7)
    ep.f_jaw[5020:5800, 0] = 1.9  # F_L 1.9, F_R 1.7: an imbalance of 0.2 N is over the 0.1 N slack, not valid
    ep.f_jaw[5020:5800, 1] = 1.7
    out = score(ep, limit_n=2.9)
    assert out["hold"]["n_hold_invalid"] == 780
    assert out["hold"]["hold_force_n"] >= 1.74 > out["hold"]["hold_force_valid_n"]
    assert out["hold"]["hold_over_limit"] == pytest.approx(1.7 / 2.9)
    assert (out["verdict"], out["failure_class"], out["hold"]["status"]) == ("fail", "hold_below_band", "below_band")


def test_a_hold_that_fails_only_on_unbalanced_substeps_is_force_not_valid():
    ep = episode(force=1.9)
    ep.f_jaw[5020:5800, 0] = 1.7  # F_L 1.7, F_R 1.5: not valid, and F_jaw 1.7 N is under the 1.74 N floor
    ep.f_jaw[5020:5800, 1] = 1.5
    out = score(ep, limit_n=2.9)
    assert out["hold"]["hold_force_n"] < 1.74 <= out["hold"]["hold_force_valid_n"]
    assert (out["verdict"], out["hold"]["status"]) == ("force_not_valid", "not_valid")


def test_a_hold_with_no_valid_substep_is_force_not_valid():
    ep = episode(force=1.4)
    ep.f_jaw[5020:6520, 1] = 1.2  # F_L 1.4, F_R 1.2 through the whole hold
    out = score(ep, limit_n=2.9)
    assert out["hold"]["n_hold_invalid"] == 1500
    assert out["hold"]["hold_force_valid_n"] is None and out["hold"]["hold_over_limit"] is None
    assert (out["verdict"], out["hold"]["status"]) == ("force_not_valid", "not_valid")
    assert out["stages"]["hold_in_band"] is False


def test_a_band_both_medians_agree_on_is_judged():
    ep = episode(force=2.0)
    ep.f_jaw[5020:5100, 0] = 2.5  # a few unbalanced substeps that do not change the band
    out = score(ep)
    assert out["hold"]["n_hold_invalid"] == 80 and out["hold"]["status"] == "in_band"
    assert out["verdict"] == "success"


def test_hold_in_band_needs_f_hold_under_the_limit_as_the_share_in_the_band_does():
    out = score(episode(force=3.5))
    assert (out["verdict"], out["failure_class"]) == ("fail", "over_limit_before_lift")
    assert out["hold"]["status"] == "in_band" and out["stages"]["hold_in_band"] is False


def test_ga_s_scores_the_carry_and_the_touch_rule_and_records_the_force():
    out = score(episode(force=1.0, touches=[(1900, 1950, 4.0)]), eligible=False)
    assert (out["verdict"], out["force_status"], out["hold"]["status"]) == ("success", "not_scored", "not_scored")
    assert out["hold"]["hold_over_limit"] == pytest.approx(1.0 / 2.9) and out["n_over_valid"] == 50
    many = [(1900, 1950, 0.3), (2000, 2050, 0.3), (2100, 2150, 0.3)]
    assert score(episode(touches=many), eligible=False)["failure_class"] == "too_many_contacts"


def test_a_force_only_grade_gives_the_carry_and_touch_verdict():
    out = score(episode(force=0.1 + 0.01), eligible=False, limit_n=None)
    assert out["verdict"] == "success" and out["hold"]["status"] == "not_scored"


# ----- Failure classes -----


def test_the_earlier_of_an_over_limit_touch_and_a_fourth_start_names_the_class():
    starts = [(1900, 1950, 0.3), (2000, 2050, 0.3), (2100, 2150, 0.3)]
    first_over = score(episode(touches=[(1900, 1950, 3.0)] + starts[1:] + [(2200, 2250, 0.3)]))
    fourth_first = score(episode(touches=starts + [(2200, 2250, 0.3), (2300, 2350, 3.0)]))
    fourth_over = score(episode(touches=starts + [(2200, 2250, 3.0)]))
    assert first_over["failure_class"] == "over_limit_before_lift"
    assert fourth_first["failure_class"] == "too_many_contacts"
    # A fourth start that is itself over the limit is named by the force.
    assert fourth_over["failure_class"] == "over_limit_before_lift"


@pytest.mark.parametrize(("motion", "expected"), [
    (pgb_t2.Motion(False, False, False, None, "not_lifted"), "not_lifted"),
    (pgb_t2.Motion(True, False, False, 430, "dropped"), "dropped"),
    (pgb_t2.Motion(True, True, False, 430, "not_placed"), "not_placed"),
    (pgb_t2.Motion(True, False, False, 430, "undecided"), "undecided"),
    (pgb_t2.Motion(True, True, False, 430, "not_decidable"), "not_decidable"),
])
def test_motion_failures_keep_pgb_t1s_class(motion, expected):
    assert score(episode(), motion=motion)["failure_class"] == expected
    assert expected in pgb_t3.FAILURE_CLASSES


@pytest.mark.parametrize("t1_class", ["dropped", "undecided", "not_decidable"])
def test_going_over_the_limit_after_the_lift_comes_before_a_drop(t1_class):
    ep = episode()
    ep.f_jaw[6000] = 3.0
    out = score(ep, motion=pgb_t2.Motion(True, False, False, 430, t1_class))
    assert (out["verdict"], out["failure_class"]) == ("fail", "over_limit_after_lift")


def test_a_hold_below_the_band_comes_before_the_set_down():
    out = score(episode(force=1.0), motion=pgb_t2.Motion(True, True, False, 430, "not_placed"))
    assert out["failure_class"] == "hold_below_band"


def test_no_pad_contact_is_never_contacted():
    out = score(episode(force=0.0))
    assert (out["failure_class"], out["touch"]["starts"]) == ("never_contacted", 0)


def test_the_failure_classes_are_the_contracts_in_pg_t2s_order_with_one_added():
    contract = tasks.PG_T3.contract.failure_classes
    assert pgb_t3.FAILURE_CLASSES == ("non_finite", *contract, "undecided", "not_decidable")
    assert [c for c in contract if c != "too_many_contacts"] == list(
        tasks.PG_T2.contract.failure_classes)


def test_a_drop_in_the_carry_is_dropped_whatever_the_hold():
    out = score(episode(force=1.0), motion=pgb_t2.Motion(True, False, False, 430, "dropped"))
    assert out["hold"]["status"] == "below_band" and out["failure_class"] == "dropped"


def test_the_failure_classes_cover_the_task_stages():
    assert set(pgb_t3.FAILURE_CLASSES) >= {"too_many_contacts", "hold_below_band", "over_limit_after_lift"}
    assert set(pgb_t3.score_forces(episode(), MARKS, PLACED, True, 2.9)["stages"]) | {"grade_committed"} == set(
        tasks.PG_T3.contract.stages)


# ----- Levels 1 and 2 -----


@pytest.mark.parametrize("true", range(3))
@pytest.mark.parametrize("guess", [0, 1, 2, None])
def test_the_levels_ask_for_soft_or_firm_and_not_for_the_kind_of_tofu(true, guess):
    lv = pgb_t3.levels(guess, NOW, NOW[true])
    right = guess is not None and (guess > 0) == (true > 0)
    assert (lv["level1"], lv["level2"], lv["true_index"], lv["guess_given"]) == (right, right, true, guess is not None)
    assert lv["prior_level1"] is (true > 0)       # the prior guesses the middle of the list, a firm one
    if guess is not None:
        assert (lv["e_lim"] == 0.0) is right


def test_the_target_lies_in_the_window_that_passes_in_every_grade_that_feels_the_same():
    soft, stew, fry = (pgb_t3.target_n(NOW, i) for i in range(3))
    assert soft == pytest.approx(math.sqrt(0.6)) and stew == fry == pytest.approx(math.sqrt(0.6 * 3.4 * 2.5))
    assert 0.6 * 3.4 < stew < 2.5
    # The one of before, sqrt(0.6) x the guessed limit, was too weak for G3 and over the limit of G2.
    assert 2.5 * math.sqrt(0.6) < 0.6 * 3.4 and 3.4 * math.sqrt(0.6) > 2.5
    alone = pgb_t3.Constants(alike_grades=())
    assert pgb_t3.target_n(NOW, 1, alone) == pytest.approx(2.5 * math.sqrt(0.6))


def test_level_2_passes_a_neighbouring_guess_within_a_factor_of_1_29():
    # Grades that are each alone: 1.2 x sqrt(0.6) = 0.93 N is inside [0.6, 1.0] x 1.0 N; 2.9 x sqrt(0.6) is not.
    alone = pgb_t3.Constants(alike_grades=())
    near = pgb_t3.levels(1, [1.0, 1.2, 2.9], 1.0, alone)
    far = pgb_t3.levels(2, [1.0, 1.2, 2.9], 1.0, alone)
    assert (near["level1"], near["level2"], far["level2"]) == (False, True, False)
    assert near["level2_margin"] == pytest.approx(math.log10(1 / 0.6) / 2 - math.log10(1.2))


@pytest.mark.parametrize("alike", [(), ((1, 2),)])
def test_level_2_is_the_target_inside_the_true_band(alike):
    c = pgb_t3.Constants(alike_grades=alike)
    for given in (NOW, [0.8, 1.6, 2.9], [1.0, 1.3, 1.4], [0.5, 0.7, 1.41]):
        for true in given:
            for guess in range(3):
                target = pgb_t3.target_n(given, guess, c)
                inside = 0.6 * true - 1e-12 <= target <= true + 1e-12
                assert pgb_t3.levels(guess, given, true, c)["level2"] is inside


def test_no_level_2_where_no_force_passes_in_both_grades_that_feel_the_same():
    # The limits of before Dec 24: 0.6 x 2.9 N is over 1.6 N, so the right guess of either misses its own band.
    assert [pgb_t3.levels(i, list(LIMITS), LIMITS[i])["level2"] for i in range(3)] == [True, False, False]


def test_the_judge_constants_hold_the_touch_band_and_level_rules():
    jc = pgb_t3.judge_constants()
    assert (jc["break_substeps"], jc["max_contact_starts"], jc["hold_band"]) == (30, 3, [0.6, 1.0])
    assert set(jc["levels"]) == {"1", "2", "3", "missing_guess"} and jc["failure_classes"][3] == "too_many_contacts"
    assert [list(g) for g in jc["alike_grades"]] == [[1, 2]]
    assert jc["motion"]["scorer"] == "pgb-t1-v1"


# ----- Records -----

pa = pytest.importorskip("pyarrow")
from spaceai_benchmark import record_check  # noqa: E402

import test_pgb_t1 as t1  # noqa: E402
import test_pgb_t2 as t2  # noqa: E402

ST = t1.starts(t1.TOUCH_SCHEDULE)  # close 180, lift 412, hold 502, ..., second place 862


def frozen_row(row_id, cell="train", grade="G3", start_setting="s000"):
    return {**t2.frozen_row(row_id, cell, grade), "task": "PG-T3", "start_setting_id": start_setting}


def write_t3(directory, uid="pg-t3-train-r000", cell="train", grip=2.0, touches=(), left=(), **bench):
    """A PG-T3 record of the put-down episode on the touch route: touches (first row, last row + 1, force) and the grip
    at `grip` N from row 300 until the jaws open on row 862, `left` (first row, last row + 1, force) on the left pad
    only, the plate under the object until row 414 and again from row 872."""
    rows = t1.put_down(t1.TOUCH_SCHEDULE)
    cols = t1.columns(rows)
    n = len(rows)
    normal = np.zeros((n, S, 2))
    for a, b, level in touches:
        normal[a:b] = level
    normal[300:ST[9]] = grip
    for a, b, level in left:
        normal[a:b, :, 0] = level
    dt = 1.0 / (protocol.SIM_FPS * S)
    events = []
    for r in range(n):
        ev = []
        if r <= ST[5] + 2 or r >= ST[9] + 10:
            ev = [{"substep": r * S + j, "body_id": -1, "shape_id": 3, "link_name": "plate",
                   "normal_force_n": 0.13, "impulse_ns": 0.13 * dt, "phase": cols["robot.phase"][r]}
                  for j in range(S)]
        events.append(ev)
    pose, width = cols["robot.ee_pose"], cols["robot.gripper_width_cmd_m"]
    logged = pgb_t2.setpoint_replay(width, 0.0484, evenly=True)[S - 1::S]
    full = {
        "episode_uid": [uid] * n, "sim_step": cols["sim_step"], "sim_time_s": cols["sim_step"] / protocol.SIM_FPS,
        "finite": cols["finite"], "robot.waypoint": cols["robot.waypoint"], "robot.phase": list(cols["robot.phase"]),
        "robot.ee_pose_cmd": pose, "robot.ee_pose": pose, "robot.arm_q_setpoint": np.zeros((n, 6)),
        "robot.arm_q": np.zeros((n, 6)), "robot.gripper_width_cmd_m": width, "robot.gripper_width_setpoint_m": logged,
        "robot.gripper_width_m": width, "robot.grip_contact_width_m": np.full(n, np.nan),
        **{k: cols[k] for k in t1.OBJECT}, "object.n_robot_contacts": cols["object.n_robot_contacts"],
        "force.gripper_force_mag": np.zeros(n), "force.ground_force_mag": cols["force.ground_force_mag"],
        "force.jaw_normal_substeps_n": normal, "force.jaw_tangential_substeps_n": np.zeros((n, S, 2, 2)),
        "contact.pad_in_contact": normal > protocol.PAD_CONTACT_THRESHOLD_N, "contact.non_pad": events,
    }
    f = t1.footer(rows, t1.block(t1.TOUCH_ROUTE, t1.TOUCH_SCHEDULE), uid=uid, task_id="PG-T3", cell=cell)
    f["benchmark"].update({"scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256, "track": "touch", **bench})
    path = directory / f"{uid}.parquet"
    record_check.write_record(path, full, f)
    return path, f["benchmark"]["row_id"]


def scored(path, row, lim_path, reads_limit=True, release=("2" * 64,)):
    table, footer = record_check.read_record(path)
    data, _ = limits.load(lim_path)
    return pgb_t3.score_episode(table, footer, row, limits_data=data, reads_limit=reads_limit,
                                release_rollout_signatures=None if release is None else set(release))


def test_a_record_is_scored_with_its_touches_band_and_levels(tmp_path):
    path, row_id = write_t3(tmp_path, touches=[(200, 210, 0.3)], grade_guess=2)
    ep = scored(path, frozen_row(row_id), t2.limits_file(tmp_path))
    assert (ep["verdict"], ep["failure_class"], ep["force_status"]) == ("success", None, "ok")
    assert ep["touch"]["starts"] == 2 and ep["touch"]["start_substeps"] == [2000, 3000]
    assert ep["hold"]["hold_force_n"] == 2.0 and ep["hold"]["status"] == "in_band"
    assert ep["levels"]["level1"] and ep["levels"]["e_lim"] == 0.0
    assert ep["stages"]["grade_committed"] is True and ep["limits_given_by_file"] == [0.8, 1.6, 2.9]
    assert ep["start_setting_id"] == "s000"
    assert (ep["window"]["start"], ep["window"]["first_end"]) == (2000, ST[9] * S - 1)
    assert ep["motion"]["placed"] is True and not ep["notes"]


def test_a_hold_below_the_band_in_a_record_fails(tmp_path):
    path, row_id = write_t3(tmp_path, grip=1.4)
    ep = scored(path, frozen_row(row_id), t2.limits_file(tmp_path))
    assert (ep["verdict"], ep["failure_class"], ep["levels"]["guess_given"]) == ("fail", "hold_below_band", False)


def test_a_wrong_guess_does_not_change_a_closed_loop_pass(tmp_path):
    path, row_id = write_t3(tmp_path, grade_guess=0)
    ep = scored(path, frozen_row(row_id), t2.limits_file(tmp_path))
    assert ep["verdict"] == "success" and ep["levels"]["level1"] is False and ep["levels"]["level2"] is False


def test_ga_s_records_the_force_and_scores_the_touch_rule(tmp_path):
    path, row_id = write_t3(tmp_path, uid="pg-t3-ga_s-r000", cell="ga_s", grip=1.0)
    ep = scored(path, frozen_row(row_id, cell="ga_s"), t2.limits_file(tmp_path))
    assert (ep["verdict"], ep["force_eligible"], ep["hold"]["status"]) == ("success", False, "not_scored")


@pytest.mark.parametrize(("change", "word"), [
    ({"scoring_config_hash": "1" * 64}, "scoring_config"),
    ({"settled_state_sha256": "9" * 64}, "frozen_row"),
    ({"rollout_signature": "8" * 64}, "rollout_signature"),
    ({"limit_n": [0.8, 1.6, 3.0]}, "limit_given"),
])
def test_a_record_with_other_settings_is_refused(tmp_path, change, word):
    path, row_id = write_t3(tmp_path, **change)
    with pytest.raises(Refused) as refused:
        scored(path, frozen_row(row_id), t2.limits_file(tmp_path))
    assert refused.value.word == word


def test_a_frozen_row_without_its_start_setting_is_refused(tmp_path):
    path, row_id = write_t3(tmp_path)
    row = frozen_row(row_id)
    del row["start_setting_id"]
    with pytest.raises(Refused) as refused:
        scored(path, row, t2.limits_file(tmp_path))
    assert (refused.value.word, "start_setting_id" in refused.value.detail) == ("frozen_row", True)


def test_a_pg_t2_record_is_refused_as_another_task(tmp_path):
    path, row_id = t2.write_t2(tmp_path)
    with pytest.raises(Refused) as refused:
        scored(path, frozen_row(row_id), t2.limits_file(tmp_path))
    assert refused.value.word == "task"


def test_a_policy_that_does_not_read_the_limits_is_rescored_with_the_files_list(tmp_path):
    path, row_id = write_t3(tmp_path, limit_n=[1.0, 2.0, 3.0])
    ep = scored(path, frozen_row(row_id), t2.limits_file(tmp_path), reads_limit=False)
    assert ep["verdict"] == "success" and ep["notes"][0].startswith("rescored")
    assert ep["limits_given_by_file"] == [0.8, 1.6, 2.9]


def test_a_grade_without_a_limit_record_is_refused(tmp_path):
    path, row_id = write_t3(tmp_path)
    lim = t2.limits_file(tmp_path)
    import json

    data = json.loads(lim.read_text())
    data["entries"] = [e for e in data["entries"] if e["grade"] != "G1"]
    lim.write_text(json.dumps(data))
    with pytest.raises(Refused) as refused:
        scored(path, frozen_row(row_id), lim)
    assert refused.value.word == "limit_unknown"
