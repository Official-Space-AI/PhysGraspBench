"""pgb-t2-v1: the force rules, a record, and a run.

The rule tests build per-substep arrays of the carry route (870 frames, 10 substeps): close 1800 to 2999, lift from
3000, hold 3900 to 5399, carry 5400 to 6899, the first place waypoint from 6900 and the second from 7500.
The record tests write format 2.1 records with record_check.write_record, so every fixture passes the validator, on
the put-down episode of tests/test_pgb_t1.py, which pgb-t1-v1 scores as placed under criterion B.
"""

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import limits, pgb_t2, pgb_t2_report, protocol, results, signature
from spaceai_benchmark.pgb_t1 import Refused
from spaceai_benchmark.runner import cards

C = pgb_t2.DEFAULT
S = protocol.SUBSTEPS
N = 870 * S
MARKS = pgb_t2.Marks(lift_start=3000, hold=(3900, 5400), place1_start=6900, place2_start=7500)
CONTACT = 2000
MASS = 0.013287
LIMIT = 0.8
PLACED = pgb_t2.Motion(True, True, True, 357, "success")


def episode(f_l=0.6, f_r=0.6, open_at=7600, support_until=3050):
    """A placed grasp: contact at 2000, steady pad forces, support under the object until lift-off and again from
    the middle of the first place waypoint, the setpoint opening at the speed cap from open_at."""
    f = np.zeros((N, 2))
    f[CONTACT:] = (f_l, f_r)
    sp = np.full(N, 0.0484)
    sp[1800:CONTACT] = np.linspace(0.0484, 0.0184, CONTACT - 1800)
    sp[CONTACT:] = 0.0184
    if open_at is not None:
        f[open_at:] = 0.0
        sp[open_at:] = 0.0184 + np.arange(1, N - open_at + 1) * protocol.JAW_SPEED_CAP_M_PER_S * C.dt
    g = np.zeros(N)
    g[:support_until] = 0.13
    g[7200:] = 0.13
    return pgb_t2.EpisodeForces(f, sp, np.zeros(N), g, np.zeros(N), MASS, 0.5)


def score(ep, motion=PLACED, eligible=True, limit_n=LIMIT, marks=MARKS):
    return pgb_t2.score_forces(ep, marks, motion, eligible, limit_n)


# ----- Force window -----


def test_the_window_runs_from_first_contact_to_the_substep_before_opening():
    ep = episode(open_at=7600)
    w = pgb_t2.force_window(ep.f_jaw, ep.setpoint_m, MARKS.place2_start)
    assert (w.start, w.first_end) == (CONTACT, 7599)
    assert w.mask[CONTACT:7600].all() and not w.mask[:CONTACT].any() and not w.mask[7600:].any()


def test_the_window_runs_to_the_end_when_the_jaws_never_open():
    ep = episode(open_at=None)
    w = pgb_t2.force_window(ep.f_jaw, ep.setpoint_m, MARKS.place2_start)
    assert w.first_end is None and w.mask[CONTACT:].all()


def test_an_outward_move_before_the_second_place_waypoint_does_not_end_the_window():
    ep = episode(open_at=None)
    ep.setpoint_m[5500:5510] += np.linspace(1e-5, 1e-4, 10)
    w = pgb_t2.force_window(ep.f_jaw, ep.setpoint_m, MARKS.place2_start)
    assert w.first_end is None and w.mask[5500:].all()


def test_the_window_reopens_when_the_setpoint_moves_inward_again():
    ep = episode(open_at=None)
    sp = ep.setpoint_m
    sp[7600:7700] = 0.0184 + np.arange(1, 101) * 1e-5
    sp[7700:7800] = sp[7699] - np.arange(1, 101) * 1e-5
    sp[7800:] = sp[7799] + np.arange(1, N - 7800 + 1) * 1e-5
    w = pgb_t2.force_window(ep.f_jaw, sp, MARKS.place2_start)
    assert (w.first_end, w.reopen_count, w.closed_spans) == (7599, 1, [(7600, 7700), (7800, N)])
    assert not w.mask[7600:7700].any() and w.mask[7700:7800].all() and not w.mask[7800:].any()


def test_float32_rounding_of_the_setpoint_is_not_a_move():
    ep = episode(open_at=None)
    sp32 = (ep.setpoint_m.astype(np.float32) + np.float32(1.9e-9) * (np.arange(N) % 2)).astype(np.float32)
    w = pgb_t2.force_window(ep.f_jaw, sp32.astype(float), MARKS.place2_start)
    assert w.first_end is None


def test_the_opening_spike_after_the_window_does_not_fail():
    ep = episode(open_at=7600)
    ep.f_jaw[7605, 0] = 10.09  # the Dec 7 opening spike
    out = score(ep)
    assert out["verdict"] == pgb_t2.SUCCESS and out["peak_raw_n"] == pytest.approx(0.6)


# ----- Pad balance -----


def validity(fl, fr, accel=0.0, support=0.0, other=0.0, mu=0.5):
    ep = pgb_t2.EpisodeForces([[fl, fr]], [0.02], [accel], [support], [other], MASS, mu)
    valid, _, bound = pgb_t2.substep_validity(ep)
    return bool(valid[0]), float(bound[0])


def test_pads_only_the_imbalance_may_be_mass_times_acceleration_plus_the_slack():
    assert validity(0.6, 0.5)[0] and not validity(0.6, 0.49)[0]
    ok, bound = validity(0.62, 0.5, accel=2.2)
    assert ok and bound == pytest.approx(MASS * 2.2 + protocol.PAD_BALANCE_SLACK_N)
    assert not validity(0.63, 0.5, accel=2.2)[0]


def test_support_contact_adds_its_friction_bound():
    assert not validity(0.5, 0.2)[0]
    assert validity(0.5, 0.2, support=0.2, mu=1.0)[0]
    assert not validity(0.51, 0.2, support=0.2, mu=1.0)[0]


def test_other_non_pad_contact_adds_sqrt_one_plus_mu_squared_times_its_force():
    ok, bound = validity(0.4, 0.2, other=0.1)
    assert ok and bound == pytest.approx(0.1 + math.sqrt(1.25) * 0.1)
    assert not validity(0.42, 0.2, other=0.1)[0]


def test_a_non_finite_input_makes_the_substep_not_valid():
    assert not validity(0.5, 0.5, accel=float("nan"))[0]


def test_the_support_is_the_runners_three_static_contact_groups():
    def ev(link, body=-1, shape=3):
        return {"body_id": body, "shape_id": shape, "link_name": link}

    # plate (floor and rim), table and photo_box_floor, from scene.py.
    from spaceai_benchmark.runner import plate_cell

    assert pgb_t2.SUPPORT_LINKS == ("plate", "table", "photo_box_floor") == tuple(plate_cell.GROUPS)
    assert all(pgb_t2.is_support(ev(name)) for name in pgb_t2.SUPPORT_LINKS)
    assert not pgb_t2.is_support(ev("panel_back"))  # a static shape that is not a support group
    assert not pgb_t2.is_support(ev("left_inner_finger", body=7, shape=-1))
    assert not pgb_t2.is_support(ev("plate", body=7, shape=-1))  # a body is never the support, whatever its name


def test_a_placed_episode_without_a_force_verdict_keeps_its_motion_verdict_without_pad_contact():
    ep = episode(f_l=0.0, f_r=0.0, open_at=None)
    assert score(ep, eligible=False)["verdict"] == pgb_t2.SUCCESS
    assert score(ep, eligible=True)["failure_class"] == pgb_t2.NEVER_CONTACTED


# ----- Force verdict -----


def test_a_crossing_on_a_valid_substep_fails():
    out = score(episode(f_l=1.04, f_r=1.04))  # the Dec 8 fixed-width case: balanced and over 0.8 N
    assert (out["verdict"], out["force_status"], out["failure_class"]) == (
        pgb_t2.FAIL, pgb_t2.OVER_LIMIT, pgb_t2.OVER_LIMIT_BEFORE_LIFT)


def test_crossings_only_on_unbalanced_substeps_report_force_not_valid():
    ep = episode()
    ep.f_jaw[6000:6100] = (3.21, 0.35)
    out = score(ep)
    assert (out["verdict"], out["failure_class"], out["n_over_invalid"]) == (pgb_t2.FORCE_NOT_VALID, None, 100)
    assert out["peak_valid_n"] == pytest.approx(0.6) and out["peak_raw_n"] == pytest.approx(3.21)


def test_the_n21_set_down_substeps_with_light_support_contact_are_not_valid():
    ep = episode()
    for i, (fl, fr, g) in enumerate([(3.21, 0.35, 0.001), (2.54, 0.36, 0.05), (3.05, 0.39, 0.107)]):
        ep.f_jaw[7300 + i] = (fl, fr)
        ep.support_n[7300 + i] = g
    ep.mu = 1.0
    out = score(ep)
    assert (out["verdict"], out["n_over_invalid"]) == (pgb_t2.FORCE_NOT_VALID, 3)


def test_valid_and_invalid_crossings_together_fail():
    ep = episode()
    ep.f_jaw[6000] = (3.0, 0.6)
    ep.f_jaw[6500] = (0.9, 0.9)
    out = score(ep)
    assert (out["verdict"], out["failure_class"], out["first_over_valid"]) == (
        pgb_t2.FAIL, pgb_t2.OVER_LIMIT_AFTER_LIFT, 6500)


def test_the_peak_reads_valid_window_substeps_only():
    ep = episode()
    ep.f_jaw[4000] = (0.75, 0.75)
    ep.f_jaw[4002] = (2.0, 0.6)
    out = score(ep)
    assert out["peak_valid_n"] == pytest.approx(0.75) and out["peak_over_limit"] == pytest.approx(0.75 / LIMIT)


def test_transient_allowance_columns_are_reported_not_scored():
    ep = episode()
    ep.f_jaw[6000:6036] = (0.9, 0.9)  # 36 substeps, 0.06 s
    out = score(ep)
    assert out["verdict"] == pgb_t2.FAIL
    assert out["longest_over_s"] == pytest.approx(0.06) and out["over_limit_time_s"] == pytest.approx(0.06)
    assert out["ok_at_allowance"] == out["success_at_allowance"] == {"0.05": False, "0.1": True, "0.2": True}


@pytest.mark.parametrize(("motion", "over_at", "expected"), [
    (pgb_t2.Motion(False, False, False, None, "not_lifted"), None, pgb_t2.NOT_LIFTED),
    (pgb_t2.Motion(True, False, False, 357, "dropped"), None, pgb_t2.DROPPED),
    (pgb_t2.Motion(True, True, False, 357, "dropped"), None, pgb_t2.DROPPED),
    (pgb_t2.Motion(True, True, False, 357, "not_placed"), None, pgb_t2.NOT_PLACED),
    (pgb_t2.Motion(True, True, False, 357, "undecided"), None, "undecided"),
    (pgb_t2.Motion(False, False, False, None, "undecided"), None, "undecided"),  # lifted undecided
    (pgb_t2.Motion(True, False, False, 357, "undecided"), None, "undecided"),  # held undecided
    (pgb_t2.Motion(True, False, False, 357, "not_decidable"), None, "not_decidable"),
    (PLACED, 2500, pgb_t2.OVER_LIMIT_BEFORE_LIFT),
    (PLACED, 6000, pgb_t2.OVER_LIMIT_AFTER_LIFT),
    (pgb_t2.Motion(False, False, False, None, "not_lifted"), 2500, pgb_t2.OVER_LIMIT_BEFORE_LIFT),
    # Going over the limit is measured and fails by itself, so it comes before a drop and before what was not decided.
    (pgb_t2.Motion(True, True, False, 357, "dropped"), 6000, pgb_t2.OVER_LIMIT_AFTER_LIFT),
    (pgb_t2.Motion(True, False, False, 357, "undecided"), 6000, pgb_t2.OVER_LIMIT_AFTER_LIFT),
    (pgb_t2.Motion(True, False, False, 357, "not_decidable"), 6000, pgb_t2.OVER_LIMIT_AFTER_LIFT),
    (pgb_t2.Motion(True, True, False, 357, "non_finite"), None, pgb_t2.NON_FINITE),
])
def test_the_failure_class_names_the_first_stage_that_failed(motion, over_at, expected):
    ep = episode()
    if over_at is not None:
        ep.f_jaw[over_at] = (0.9, 0.9)
    out = score(ep, motion)
    assert (out["verdict"], out["failure_class"]) == (pgb_t2.FAIL, expected)


@pytest.mark.parametrize(("lifted", "held", "t1_class"), [
    (None, None, "undecided"),       # no usable rows to decide the lift
    (True, None, "undecided"),       # left the workspace after the 12 cm crossing: hold window truncated
    (True, None, "not_decidable"),   # hold window longer than the recording
])
def test_an_undecided_pgb_t1_verdict_passes_through_from_the_record(lifted, held, t1_class):
    motion = pgb_t2.Motion.from_pgb_t1({pgb_t2.CRITERION: {
        "lifted": lifted, "held": held, "placed": None, "crossing": None if lifted is None else 357,
        "class": t1_class}})
    out = score(episode(), motion)
    assert (out["verdict"], out["failure_class"]) == (pgb_t2.FAIL, t1_class)


def test_f_jaw_exactly_at_the_limit_passes_and_just_above_it_fails():
    ep = episode()
    ep.f_jaw[6000] = (LIMIT, LIMIT)
    assert score(ep)["verdict"] == pgb_t2.SUCCESS
    ep.f_jaw[6000] = (np.nextafter(LIMIT, np.inf), LIMIT)
    out = score(ep)
    assert (out["verdict"], out["failure_class"]) == (pgb_t2.FAIL, pgb_t2.OVER_LIMIT_AFTER_LIFT)


def test_the_limit_role_constants_are_in_the_judge_constants(monkeypatch):
    a = pgb_t2.judge_constants()
    assert a["limit_roles"] == {"status_roles": dict(limits.STATUS_ROLES),
                                "min_hold_force_n": protocol.MIN_HOLD_FORCE_N,
                                "limit_to_hold_min_ratio": protocol.LIMIT_TO_HOLD_MIN_RATIO}
    monkeypatch.setattr(protocol, "LIMIT_TO_HOLD_MIN_RATIO", 2.5)
    assert pgb_t2.judge_constants() != a


def test_never_contacted():
    ep = episode()
    ep.f_jaw[:] = 0.0
    assert score(ep, pgb_t2.Motion(False, False, False, None, "not_lifted"))["failure_class"] == "never_contacted"


def test_a_row_without_a_force_verdict_keeps_the_motion_verdict_and_records_the_force():
    out = score(episode(f_l=1.5, f_r=1.5), eligible=False)
    assert (out["verdict"], out["force_status"]) == (pgb_t2.SUCCESS, pgb_t2.NOT_SCORED)
    assert out["n_over_valid"] > 0 and out["peak_over_limit"] == pytest.approx(1.5 / LIMIT)


# ----- Hold floor -----


@pytest.mark.parametrize(("force", "verdict", "failure"), [
    (0.6 * LIMIT, "success", None), (np.nextafter(0.6 * LIMIT, 0.0), "fail", "hold_below_band"), (0.2, "fail", "hold_below_band")])
def test_a_hold_under_the_floor_fails_and_one_at_the_floor_passes(force, verdict, failure):
    out = score(episode(f_l=force, f_r=force))
    assert (out["verdict"], out["failure_class"], out["force_status"]) == (verdict, failure, "ok")
    assert out["stages"]["hold_in_band"] is (failure is None) and out["hold"]["hold_over_limit"] == pytest.approx(force / LIMIT)
    assert set(out["stages"]) == set(pgb_t2.TASK.contract.stages)


def test_no_single_force_passes_the_whole_limit_and_half_of_it():
    for force in np.arange(0.05, 1.0, 0.01):
        both = [score(episode(f_l=force, f_r=force), limit_n=share * LIMIT)["verdict"] for share in (1.0, 0.5)]
        assert both.count("success") <= 1


def test_the_floor_is_judged_on_force_scored_rows_only_and_reads_valid_substeps():
    low = score(episode(f_l=0.2, f_r=0.2), eligible=False)
    assert (low["verdict"], low["hold"]["status"], low["stages"]["hold_in_band"]) == ("success", "not_scored", None)
    ep = episode()
    ep.f_jaw[MARKS.hold[0]:MARKS.hold[1], 1] = 0.4        # the pads differ by more than the balance rule allows
    out = score(ep)
    assert (out["verdict"], out["hold"]["status"]) == (pgb_t2.FORCE_NOT_VALID, "not_valid")
    before = score(episode(f_l=0.2, f_r=0.2), pgb_t2.Motion(True, True, False, 357, "not_placed"))
    assert before["failure_class"] == "hold_below_band"      # the hold comes before the set-down


# ----- Non-pad window (D3) -----


def test_lift_off_needs_30_substeps_without_support_force():
    g = np.zeros(N)
    g[:3100] = 0.13
    g[3010:3020] = 0.0
    assert pgb_t2.liftoff_substep(g, 3000) == 3100
    assert pgb_t2.liftoff_substep(np.full(N, 0.13), 3000) is None


def test_non_pad_impulse_counts_inside_its_windows_only():
    ep = episode(open_at=7600, support_until=3050)
    ep.other_n[1000] = 5.0  # before the two-pad contact
    ep.other_n[4000] = 2.0
    ep.other_n[7700] = 3.0  # after the window ended
    ep.support_n[5000:5010] = 0.5  # the object touches down in the carry
    nonpad = score(ep)["nonpad"]
    assert nonpad["robot_ns"] == pytest.approx(2.0 * C.dt)
    assert (nonpad["liftoff_substep"], nonpad["liftoff_lag_s"]) == (3050, pytest.approx(50 * C.dt))
    assert nonpad["support_ns"] == pytest.approx(10 * 0.5 * C.dt)


# ----- Records -----

pa = pytest.importorskip("pyarrow")
from spaceai_benchmark import record_check  # noqa: E402

import test_pgb_t1 as t1  # noqa: E402  (the PG-T1 put-down episode and its footer)

ROW_HASHES = {"settled_state_sha256": "5" * 64, "arm_plan_sha256": "4" * 64, "rest_mesh_sha256": "7" * 64,
              "mesh_sha256": "b3cfafbc3faed039adef22344214c62f3a07c818fe6a4e1c262e1acc4f3eb5fb"}


CARD_FILES = {g: Path(__file__).resolve().parents[1] / f"frozen/cards/tofu_{g.lower()}.toml" for g in ("G1", "G2", "G3")}
CARD_SHA = {g: cards.load_card(p)["sha256"] for g, p in CARD_FILES.items()}


def frozen_row(row_id, cell="train", grade="G3"):
    return {"row_id": row_id, "task": "PG-T2", "cell": cell, "species": "tofu", "grade": grade,
            "card_id": f"tofu_{grade.lower()}", "card_sha256": CARD_SHA[grade],
            "axis_scale": {"x": 1.0, "y": 1.0, "z": 1.0},
            "mass_kg": MASS, "mu": 0.5, "start_width_m": 0.0484, **ROW_HASHES}


def write_t2(directory, uid="pg-t2-train-r000", kind="success", cell="train", setpoint="end_of_step", support="plate",
             grip=2.0, **bench):
    """A PG-T2 record of the put-down episode: pads at `grip` N from row 185 until the jaws open on row 750, the plate
    under the object until row 302 and again from row 760; kind adds a fault in the carry."""
    rows = t1.put_down()
    cols = t1.columns(rows)
    n = len(rows)
    normal = np.zeros((n, S, 2))
    normal[185:750] = grip
    if kind == "over":
        normal[600:602] = 3.0
    elif kind == "not_valid":
        normal[600:602, :, 0] = 3.5
    elif kind == "opening_spike":
        normal[750, 0, 0] = 10.09
    dt = 1.0 / (protocol.SIM_FPS * S)
    events = []
    for r in range(n):
        ev = []
        if r <= 302 or r >= 760:
            ev = [{"substep": r * S + j, "body_id": -1, "shape_id": 3, "link_name": support,
                   "normal_force_n": 0.13, "impulse_ns": 0.13 * dt, "phase": cols["robot.phase"][r]}
                  for j in range(S)]
        events.append(ev)
    pose, width = cols["robot.ee_pose"], cols["robot.gripper_width_cmd_m"]
    # The runner's setpoint: the jaw motion replayed from the commands, logged at the end of each step.
    replay = pgb_t2.setpoint_replay(width, 0.0484, evenly=True)
    logged = replay[S - 1::S] if setpoint == "end_of_step" else np.concatenate(([0.0484], replay[S - 1:-1:S]))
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
    f = t1.footer(rows, t1.block(), uid=uid, task_id="PG-T2", cell=cell)
    f["benchmark"].update({"scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256, **bench})
    path = directory / f"{uid}.parquet"
    record_check.write_record(path, full, f)
    return path, f["benchmark"]["row_id"]


def limits_file(directory, g3_status="provisional", g3_flim=2.9, g3_range=(0.0, 5.0)):
    data = {"format": limits.FORMAT, "format_version": limits.FORMAT_VERSION, "version": "20261208_b3",
            "date": "2026-12-08", "source": "b3", "pilot": True, "scoring_rule": "nominal", "entries": []}
    for grade, flim in (("G1", 0.8), ("G2", 1.6), ("G3", g3_flim)):
        status = g3_status if grade == "G3" else "provisional"
        data["entries"].append({"species": "tofu", "grade": grade, "status": status,
                                "flim_n": None if status in limits.FLIM_ABSENT + ("Unscored",) else flim,
                                "fsafe_n": None,
                                "tested_range_n": ([0.0, 5.0] if grade != "G3"
                                                   else None if g3_range is None else list(g3_range)),
                                "n_specimens": 25,
                                "jig": {"name": "test"}, "source_records_sha256": ["a" * 64]})
    p = directory / "limits_20261208_b3.json"
    p.write_text(json.dumps(data))
    return p


def scored(path, row, lim_path, reads_limit=True, release=("2" * 64,)):
    table, footer = record_check.read_record(path)
    data, _ = limits.load(lim_path)
    return pgb_t2.score_episode(table, footer, row, limits_data=data, reads_limit=reads_limit,
                                release_rollout_signatures=None if release is None else set(release))


@pytest.mark.parametrize(("kind", "verdict", "failure", "status"), [
    ("success", "success", None, "ok"),
    ("over", "fail", "over_limit_after_lift", "over_limit"),
    ("not_valid", "force_not_valid", None, "not_valid"),
    ("opening_spike", "success", None, "ok"),
])
def test_a_record_is_scored_with_the_motion_verdict_of_pgb_t1(tmp_path, kind, verdict, failure, status):
    path, row_id = write_t2(tmp_path, kind=kind)
    ep = scored(path, frozen_row(row_id), limits_file(tmp_path))
    assert (ep["verdict"], ep["failure_class"], ep["force_status"]) == (verdict, failure, status)
    assert ep["motion"]["placed"] is True and ep["motion"]["class"] == "success"
    assert (ep["window"]["start"], ep["window"]["first_end"]) == (1850, 7499)
    assert (ep["limit_n"], ep["limit_status"], ep["limit_role"]) == (2.9, "provisional", "scored")
    assert ep["nonpad"]["liftoff_substep"] == 3030 and ep["nonpad"]["support_ns"] == 0.0
    assert ep["success"] is (verdict == "success")
    assert ep["setpoint_check"]["rows_off"] == 0 and not ep["notes"]


def half_row(row_id):
    return {**frozen_row(row_id, cell="train_half"), "given_share": 0.5, "start_setting_id": "pg-t2-train-000"}


@pytest.mark.parametrize(("grip", "failure"), [(1.0, None), (2.0, "over_limit_before_lift"), (0.8, "hold_below_band")])
def test_a_train_half_row_is_given_and_judged_on_half_the_limit(tmp_path, grip, failure):
    path, row_id = write_t2(tmp_path, uid="pg-t2-train_half-r000", cell="train_half", grip=grip, limit_n=1.45)
    ep = scored(path, half_row(row_id), limits_file(tmp_path))
    assert (ep["failure_class"], ep["limit_n"], ep["force_eligible"]) == (failure, 1.45, True)
    assert ep["start_setting_id"] == "pg-t2-train-000"


def test_a_train_half_row_given_the_whole_limit_or_without_its_share_is_refused(tmp_path):
    path, row_id = write_t2(tmp_path, uid="pg-t2-train_half-r000", cell="train_half", limit_n=2.9)
    for row, word in ((half_row(row_id), "limit_given"), (frozen_row(row_id, cell="train_half"), "frozen_row")):
        with pytest.raises(Refused) as refused:
            scored(path, row, limits_file(tmp_path))
        assert refused.value.word == word


def test_ga_s_gives_the_motion_verdict_and_records_the_force(tmp_path):
    path, row_id = write_t2(tmp_path, uid="pg-t2-ga_s-r000", kind="over", cell="ga_s")
    ep = scored(path, frozen_row(row_id, cell="ga_s"), limits_file(tmp_path))
    assert (ep["verdict"], ep["force_eligible"], ep["force_status"]) == ("success", False, "not_scored")
    assert ep["n_over_valid"] == 20


def test_a_force_only_grade_gives_the_motion_verdict(tmp_path):
    path, row_id = write_t2(tmp_path, kind="over", limit_n=5.0)
    ep = scored(path, frozen_row(row_id), limits_file(tmp_path, g3_status="Unscored"))
    assert (ep["verdict"], ep["force_eligible"], ep["limit_n"], ep["limit_role"]) == ("success", False, None,
                                                                                      "force_only")


def test_a_policy_that_does_not_read_the_limit_is_rescored(tmp_path):
    path, row_id = write_t2(tmp_path, limit_n=3.5)
    ep = scored(path, frozen_row(row_id), limits_file(tmp_path), reads_limit=False)
    assert ep["verdict"] == "success" and ep["notes"][0].startswith("rescored")


@pytest.mark.parametrize(("change", "word"), [
    ({"scoring_config_hash": "1" * 64}, "scoring_config"),
    ({"settled_state_sha256": "9" * 64}, "frozen_row"),
    ({"rollout_signature": "8" * 64}, "rollout_signature"),
    ({"limit_n": 3.5}, "limit_given"),
    ({"engine": {"newton": "1.8.1", "warp-lang": "1.19.0"}}, "record_check"),
])
def test_a_record_with_other_settings_is_refused(tmp_path, change, word):
    path = tmp_path / "r.parquet"
    if word == "record_check":
        good, row_id = write_t2(tmp_path)
        table, footer = record_check.read_record(good)
        footer["benchmark"].update(change)
        import pyarrow.parquet as pq

        pq.write_table(table.replace_schema_metadata({record_check.FOOTER_KEY: json.dumps(footer)}), path)
    else:
        path, row_id = write_t2(tmp_path, **change)
    with pytest.raises(Refused) as refused:
        scored(path, frozen_row(row_id), limits_file(tmp_path))
    assert refused.value.word == word


def test_a_record_pgb_t1_refuses_is_refused_with_its_word(tmp_path):
    path, row_id = write_t2(tmp_path)
    table, footer = record_check.read_record(path)
    footer["task"]["judge"]["lift_success_m"] = 0.10
    with pytest.raises(Refused) as refused:
        pgb_t2.score_episode(table, footer, frozen_row(row_id), limits_data=limits.load(limits_file(tmp_path))[0],
                             reads_limit=True)
    assert refused.value.word == "task_block"


# ----- A run -----


FROZEN_SET = "e" * 64


def manifest(**change):
    """A run manifest runner/manifest.py accepts: a standard-track policy that reads limit_n."""
    m = {"policy": "TwoSpeedFixedWidth", "code_commit": "d2aea17", "checkpoint_sha256": "3" * 64,
         "inputs": ["sim_time_s", "robot.gripper_width_m", protocol.OBS_LIMIT_KEY], "reads_limit": True,
         "track": "standard", "normalization": None, "seed": 0, "chunk": {"predict": 1, "execute": 1}}
    m.update(change)
    return m


@pytest.fixture
def run(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    copies = tmp_path / "frozen" / "cards"
    copies.mkdir(parents=True)
    for p in CARD_FILES.values():
        (copies / p.name).write_bytes(p.read_bytes())
    assert pgb_t2_report.run_manifest.problems(manifest()) == []
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest()))
    rows = {}
    for i, kind in enumerate(("success", "over", "not_valid", "opening_spike")):
        _, row_id = write_t2(run_dir, uid=f"pg-t2-train-r{i:03d}", kind=kind)
        rows[("train", row_id)] = frozen_row(row_id)
    release = {"frozen_sets": {"PG-T2": FROZEN_SET}, "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256,
               "limits": {"version": "20261208_b3"}, "rollout_signatures": {"PG-T2": {"fixed-width": "2" * 64}}}
    return {"dir": run_dir, "rows": rows, "release": release, "limits": limits_file(tmp_path),
            "frozen": tmp_path / "frozen"}


def score_run(run, **kw):
    # As freeze.load_frozen_row: (row, frozen_set_sha256).
    return pgb_t2_report.score_run(run["dir"], run["limits"], frozen_dir=run["frozen"], release=run["release"],
                                   row_loader=lambda cell, rid: (run["rows"][(cell, rid)], FROZEN_SET), **kw)


def test_a_partial_run_is_scored_cell_by_cell(run):
    report, episodes = score_run(run, allow_partial=True)
    assert (report["status"], report["episodes"]) == ("ok", {"scored": 4, "refused": 0})
    cell = report["cells"]["train"]
    assert (cell["successes"], cell["fails"], cell["force_not_valid"], cell["rows_scored"]) == (2, 1, 1, 4)
    assert (cell["rate"], cell["rate_force_not_valid_excluded"]) == (0.5, 2 / 3)
    assert cell["interval"] == list(pgb_t2_report.stats.wilson(2, 4))
    assert cell["failure_classes"] == {"over_limit_after_lift": 1} and cell["headline_cell"] is True
    assert cell["force_compliance"] == [2, 3]  # the force-not-valid episode has no force verdict
    assert signature.is_hex64(report["scoring_signature"])
    assert json.loads(json.dumps(report)) == report


def test_the_verdicts_feed_results_cell_result(run):
    report, _ = score_run(run, allow_partial=True)
    card = {"name": "fixed-width", "seeds": [{"seed": 0, "checkpoint_sha256": "3" * 64}], "track": "standard",
            "recipe": None}
    entry = results.cell_result(card, 0, "PG-T2", "train", report["scorer"], report["verdicts"]["train"],
                                limits.load(run["limits"])[0], report["scoring_signature"])
    assert (entry["successes"], entry["rows_scored"], entry["status"]) == (2, 4, "partial")
    assert entry["failures"] == {"over_limit_after_lift": 1} and entry["force_not_valid_rows"] == 1
    # The report and the results give the same two rates.
    cell = report["cells"]["train"]
    assert (entry["rate"], entry["rate_without_force_not_valid"]) == (cell["rate"], cell["rate_force_not_valid_excluded"])


def test_a_run_without_every_frozen_row_is_refused(run):
    report, _ = score_run(run)
    assert report["status"] == "refused"
    assert [r["detail"] for r in report["run_refusals"]] == ["train: 4 of 120 rows", "ga_s: 0 of 60 rows",
                                                             "ga_p: 0 of 60 rows", "train_half: 0 of 120 rows"]


def test_a_start_passes_only_under_both_limits(run):
    for i, grip in enumerate((1.0, 2.0)):
        _, row_id = write_t2(run["dir"], uid=f"pg-t2-train_half-r{i:03d}", cell="train_half", grip=grip, limit_n=1.45)
        run["rows"][("train_half", row_id)] = {**half_row(row_id), "start_setting_id": f"pg.t2.train.r{i:03d}"}
    report, _ = score_run(run, allow_partial=True)
    assert report["cells"]["train_half"]["successes"] == 1
    passed = report["starts_passed"]             # starts 0 and 1 have both rows, 2 and 3 only the Train row
    assert (passed["passed"], passed["starts"], passed["starts_not_complete"], passed["rows_per_start"]) == (1, 2, 2, 2)
    assert passed["interval"] == list(pgb_t2_report.stats.wilson(1, 2))


def test_a_row_scored_twice_and_a_missing_manifest_are_refused(run):
    write_t2(run["dir"], uid="pg-t2-train-r000-again", row_id="pg.t2.train.r000")
    (run["dir"] / "run_manifest.json").unlink()
    report, _ = score_run(run, allow_partial=True)
    assert {r["refused"] for r in report["refused_records"]} == {"row_twice"}
    assert report["run_refusals"][0]["refused"] == "manifest"


def test_a_record_of_another_checkpoint_is_refused(run):
    write_t2(run["dir"], uid="pg-t2-train-r009", checkpoint_sha256="9" * 64)
    report, _ = score_run(run, allow_partial=True)
    assert [r["refused"] for r in report["refused_records"]] == ["checkpoint"]
    assert report["verdicts"]["train"][-1] == {"row_id": "pg.t2.train.r009", "refused": "checkpoint"}


def test_the_scoring_signature_follows_the_numbers_of_the_limits_file(run, tmp_path):
    a = score_run(run, allow_partial=True)[0]["scoring_signature"]
    other = tmp_path / "other"
    other.mkdir()
    run["limits"] = limits_file(other, g3_flim=3.0)
    b = score_run(run, allow_partial=True)[0]["scoring_signature"]
    assert a != b
    data = json.loads(run["limits"].read_text())   # the first numbers again, in a file with another name and other notes
    data.update(version="20261224_other", date="2026-12-24", source="other", pilot=False, note="other words")
    for e in data["entries"]:
        e.update(status="Nominal only", n_specimens=0, jig={"name": "none"}, flim_n={"G3": 2.9}.get(e["grade"], e["flim_n"]))
    run["limits"] = other / "limits_20261224_other.json"
    run["limits"].write_text(json.dumps(data))
    report = score_run(run, allow_partial=True)[0]
    assert report["scoring_signature"] == a and report["limits"]["version"] == "20261224_other"


def test_a_force_not_valid_episode_stays_in_the_rate_as_the_protocol_decided(run):
    assert protocol.FORCE_NOT_VALID_COUNTING == pgb_t2_report.COUNTING_RESULTS_USE == "in_denominator"
    cell = score_run(run, allow_partial=True)[0]["cells"]["train"]
    assert (cell["rows_scored"], cell["force_not_valid"], cell["rate"]) == (4, 1, 0.5)
    assert cell["force_not_valid_counting"] == "in_denominator"
    (run["dir"] / "pg-t2-train-r002.parquet").unlink()  # the not_valid record
    cell = score_run(run, allow_partial=True)[0]["cells"]["train"]
    assert (cell["rows_scored"], cell["force_not_valid"]) == (3, 0)
    assert cell["rate"] == cell["rate_force_not_valid_excluded"] == 2 / 3


def test_the_scoring_signature_follows_the_limit_role_constants(run, monkeypatch):
    a = score_run(run, allow_partial=True)[0]["scoring_signature"]
    monkeypatch.setattr(protocol, "LIMIT_TO_HOLD_MIN_RATIO", 2.5)
    assert score_run(run, allow_partial=True)[0]["scoring_signature"] != a


def test_the_command_line_exits_0_when_nothing_is_refused_and_2_otherwise(run, tmp_path, monkeypatch):
    monkeypatch.setattr(pgb_t2_report, "load_row", lambda frozen_dir, cell, rid: (run["rows"][(cell, rid)], FROZEN_SET))
    rel = tmp_path / "release.json"
    rel.write_text(json.dumps({"release": run["release"]}))
    args = [str(run["dir"]), "--limits", str(run["limits"]), "--frozen", str(run["frozen"]), "--release", str(rel),
            "--out", str(tmp_path / "o")]
    assert pgb_t2_report.main(args + ["--allow-partial"]) == pgb_t2_report.EXIT_OK
    assert len((tmp_path / "o" / pgb_t2_report.EPISODES_FILE).read_text().splitlines()) == 4
    assert pgb_t2_report.main(args) == pgb_t2_report.EXIT_REFUSED
    assert json.loads((tmp_path / "o" / pgb_t2_report.REPORT_FILE).read_text())["status"] == "refused"


# ----- Review fixes of Dec 17 -----


def test_a_setpoint_logged_at_the_start_of_its_step_gets_a_note(tmp_path):
    path, row_id = write_t2(tmp_path, setpoint="start_of_step")
    ep = scored(path, frozen_row(row_id), limits_file(tmp_path))
    assert ep["setpoint_check"]["rows_off"] > 0 and "check the window end" in ep["notes"][0]
    # This is the risk the note guards: read one step late, the window ends at 7509, not 7499.
    assert ep["window"]["first_end"] == 7509


def test_the_replayed_setpoint_moves_at_the_speed_cap():
    cmd = np.array([0.0484] * 3 + [0.0184] * 20 + [0.07] * 5)
    sp = pgb_t2.setpoint_replay(cmd, 0.0484)
    step = protocol.JAW_SPEED_CAP_M_PER_S * C.dt
    assert sp[29] == pytest.approx(0.0484) and sp[30] == pytest.approx(0.0484 - step)
    assert sp[229] == pytest.approx(0.0184 + 0.0)  # 0.03 m in 180 substeps
    assert sp[230] == pytest.approx(0.0184 + step)


@pytest.mark.parametrize(("change", "detail"), [({"mass_kg": None}, "has no mass_kg"),
                                                ({"task": "PG-T3"}, "row_id/cell/task")])
def test_a_frozen_row_without_a_field_or_of_another_task_is_refused(tmp_path, change, detail):
    path, row_id = write_t2(tmp_path)
    row = frozen_row(row_id)
    row.update(change)
    if change.get("mass_kg", 0) is None:
        del row["mass_kg"]
    with pytest.raises(Refused) as refused:
        scored(path, row, limits_file(tmp_path))
    assert refused.value.word == "frozen_row" and detail in refused.value.detail


def test_an_unscored_grade_without_a_tested_range_is_refused_or_rescored(tmp_path):
    path, row_id = write_t2(tmp_path, kind="over")
    lim = limits_file(tmp_path, g3_status="Unscored", g3_range=None)
    with pytest.raises(Refused) as refused:
        scored(path, frozen_row(row_id), lim, reads_limit=True)
    assert refused.value.word == "limit_given"
    ep = scored(path, frozen_row(row_id), lim, reads_limit=False)
    assert (ep["verdict"], ep["force_eligible"]) == ("success", False)
    assert "no limit to give" in ep["notes"][0]


def test_a_second_record_of_a_row_does_not_reach_results(run):
    write_t2(run["dir"], uid="pg-t2-train-r000-again", row_id="pg.t2.train.r000")
    report, _ = score_run(run, allow_partial=True)
    assert [r["refused"] for r in report["refused_records"]] == ["row_twice"]
    card = {"name": "fixed-width", "seeds": [{"seed": 0, "checkpoint_sha256": "3" * 64}], "track": "standard",
            "recipe": None}
    entry = results.cell_result(card, 0, "PG-T2", "train", report["scorer"], report["verdicts"]["train"],
                                limits.load(run["limits"])[0], report["scoring_signature"])
    assert entry["rows_scored"] == 4


def test_a_manifest_the_checker_cannot_read_refuses_the_run(run, monkeypatch):
    def broken(m):
        raise KeyError("chunk")

    monkeypatch.setattr(pgb_t2_report.run_manifest, "problems", broken)
    report, _ = score_run(run, allow_partial=True)
    assert report["status"] == "refused" and report["run_refusals"][0]["refused"] == "manifest"


@pytest.mark.parametrize("body", [[1, 2], "not a manifest", manifest(seed="0")])
def test_a_manifest_that_is_not_valid_refuses_the_run_without_stopping_the_scorer(run, body):
    (run["dir"] / "run_manifest.json").write_text(json.dumps(body))
    report, episodes = score_run(run, allow_partial=True)
    assert report["run_refusals"][0]["refused"] == "manifest" and len(episodes) == 4


def test_a_release_without_pg_t2_signatures_refuses_the_run(run):
    run["release"]["rollout_signatures"] = {"PG-T3": {"fixed-width": "2" * 64}}
    report, _ = score_run(run, allow_partial=True)
    assert report["run_refusals"][0] == {"rule": "6", "refused": "rollout_signature",
                                         "detail": "the release lists no PG-T2 rollout signature"}


def test_the_scoring_signature_is_the_same_for_a_partial_and_a_fuller_run(run):
    a = score_run(run, allow_partial=True)[0]["scoring_signature"]
    (run["dir"] / "pg-t2-train-r003.parquet").unlink()
    assert score_run(run, allow_partial=True)[0]["scoring_signature"] == a


def test_a_row_whose_card_hash_is_not_its_card_file_is_refused(run):
    rid = next(iter(run["rows"]))
    run["rows"][rid] = {**run["rows"][rid], "card_sha256": "0" * 64}
    report, _ = score_run(run, allow_partial=True)
    assert [r["refused"] for r in report["refused_records"]] == ["frozen_row"]


def test_a_record_made_with_the_tofu_cards_of_before_dec_24_is_refused(run):
    """Those cards had the names of today's (G3 was 60 kPa), so the hash of the card is what tells the records apart."""
    old = "0f98d2a58b609c1a1cfd35c0219b6d5b37479fa6152ff4e184aecb23ed7dd5b2"
    first, *others = run["rows"]
    run["rows"][first] = {**run["rows"][first], "card_sha256": old}
    report, _ = score_run(run, allow_partial=True)
    (refused,) = report["refused_records"]
    assert refused["refused"] == "frozen_row" and "card_sha256" in refused["detail"] and report["episodes"]["scored"] == len(others)


def test_a_card_with_other_words_scores_as_before_and_one_with_another_value_refuses_every_record(run):
    path = run["frozen"] / "cards" / "tofu_g3.toml"
    text = path.read_text(encoding="utf-8")
    before = score_run(run, allow_partial=True)[0]
    path.write_text(text + "# other words\n", encoding="utf-8")
    assert score_run(run, allow_partial=True)[0] == before and before["episodes"] == {"scored": 4, "refused": 0}
    assert text.count("E = 10000.0 ") == 1
    path.write_text(text.replace("E = 10000.0 ", "E = 10000.1 "), encoding="utf-8")
    after = score_run(run, allow_partial=True)[0]
    assert [r["refused"] for r in after["refused_records"]] == ["frozen_row"] * 4 and after["episodes"]["scored"] == 0
    assert after["scoring_signature"] != before["scoring_signature"]


def test_a_missing_card_file_refuses_the_run(run):
    (run["frozen"] / "cards" / "tofu_g1.toml").unlink()
    report, _ = score_run(run, allow_partial=True)
    assert report["run_refusals"][0]["refused"] == "force_cards"


# ----- Checks against the runner and the frozen set (Dec 17, second bundle) -----


def test_the_replayed_setpoint_is_the_runners_rate_limiter():
    from spaceai_benchmark.runner import gripper

    rng = np.random.default_rng(0)
    cmd = np.repeat(rng.uniform(0.0, protocol.JAW_WIDTH_RANGE_M[1], 40), 2)  # held for a 30 Hz policy step
    limiter = gripper.JawRateLimiter(0.0484, protocol.JAW_SPEED_CAP_M_PER_S, C.dt)
    runner = [limiter.step(gripper.clip_command(c)[0])[0] for c in np.repeat(cmd, S)]
    assert np.array_equal(pgb_t2.setpoint_replay(cmd, 0.0484), np.array(runner))

    cmd = np.repeat(0.0484 + np.cumsum(rng.uniform(-0.002, 0.002, 40)), 2)  # nearer than the cap allows, so the way is shared out
    limiter = gripper.JawRateLimiter(0.0484, protocol.JAW_SPEED_CAP_M_PER_S, C.dt)
    runner = [limiter.step(gripper.clip_command(cmd[r])[0], 2 * S - (r % 2 * S + i))[0]
              for r in range(80) for i in range(S)]
    replay = pgb_t2.setpoint_replay(cmd, 0.0484, evenly=True)
    assert np.abs(replay - runner).max() < 1e-12
    assert np.abs(replay - pgb_t2.setpoint_replay(cmd, 0.0484)).max() > 5e-4


def test_a_command_at_the_urdf_open_width_gets_no_setpoint_note():
    from spaceai_benchmark.runner import gripper

    cmd = np.repeat([0.0484, gripper.WIDTH_OPEN_M, gripper.WIDTH_OPEN_M], [10, 60, 30])
    limiter = gripper.JawRateLimiter(0.0484, protocol.JAW_SPEED_CAP_M_PER_S, C.dt)
    logged = np.array([limiter.step(c)[0] for c in np.repeat(cmd, S)])[S - 1::S]
    replay = pgb_t2.setpoint_replay(cmd, 0.0484)[S - 1::S]
    gap = np.abs(replay - logged).max()
    assert 3e-5 < gap < pgb_t2.SETPOINT_CHECK_TOL_M  # 0.128535 against the protocol's 0.1285


@pytest.mark.parametrize("name", ["table", "photo_box_floor"])
def test_every_support_group_counts_for_lift_off_and_not_as_robot_contact(tmp_path, name):
    path, row_id = write_t2(tmp_path, support=name)
    ep = scored(path, frozen_row(row_id), limits_file(tmp_path))
    assert ep["nonpad"]["liftoff_substep"] == 3030 and ep["nonpad"]["robot_ns"] == 0.0 and not ep["notes"]


def test_an_unknown_static_shape_is_other_contact_with_a_note(tmp_path):
    path, row_id = write_t2(tmp_path, support="plate_rim_7")
    ep = scored(path, frozen_row(row_id), limits_file(tmp_path))
    assert ep["nonpad"]["robot_ns"] > 0.0 and "plate_rim_7" in ep["notes"][0]


def test_the_policy_reads_the_limit_when_the_manifest_flag_says_so(run):
    report, _ = score_run(run, allow_partial=True)
    assert report["reads_limit"] is True and report["run"]["reads_limit"] is True


def test_the_default_row_loader_unpacks_the_frozen_set(run, monkeypatch):
    calls = []

    def load(frozen_dir, cell, rid):
        calls.append((str(frozen_dir), cell, rid))
        return run["rows"][(cell, rid)], FROZEN_SET

    monkeypatch.setattr(pgb_t2_report, "load_row", load)
    report, episodes = pgb_t2_report.score_run(run["dir"], run["limits"], frozen_dir=run["frozen"],
                                               release=run["release"], allow_partial=True)
    assert len(episodes) == 4 and len(calls) == 4 and report["frozen_set_sha256"] == [FROZEN_SET]
    assert report["status"] == "ok"


def test_rows_of_another_frozen_set_than_the_release_refuse_the_run(run):
    run["release"]["frozen_sets"]["PG-T2"] = "d" * 64
    report, _ = score_run(run, allow_partial=True)
    assert [r["refused"] for r in report["run_refusals"]] == ["frozen_set"]


def test_rows_from_two_frozen_sets_refuse_the_run(run):
    sets = iter(["d" * 64, FROZEN_SET, FROZEN_SET, FROZEN_SET])
    report, _ = pgb_t2_report.score_run(run["dir"], run["limits"], frozen_dir=run["frozen"], release=None,
                                        allow_partial=True,
                                        row_loader=lambda cell, rid: (run["rows"][(cell, rid)], next(sets)))
    assert report["run_refusals"][0]["detail"] == "the rows come from 2 frozen sets"


def test_a_release_with_another_limits_file_refuses_the_run(run):
    run["release"]["limits"] = {"version": "20261215_b3"}
    report, _ = score_run(run, allow_partial=True)
    assert [r["refused"] for r in report["run_refusals"]] == ["limits"]


def test_a_file_that_fails_record_check_does_not_take_its_rows_place(run):
    good = run["dir"] / "pg-t2-train-r000.parquet"
    table, footer = record_check.read_record(good)
    import pyarrow.parquet as pq

    # Sorts before the real record and names the same row, as a frames file with the record's footer would.
    pq.write_table(table.drop_columns(["contact.non_pad"]).replace_schema_metadata(
        {record_check.FOOTER_KEY: json.dumps(footer)}), run["dir"] / "pg-t2-train-r000+frames.parquet")
    report, episodes = score_run(run, allow_partial=True)
    assert [r["refused"] for r in report["refused_records"]] == ["record_check"]
    assert len(episodes) == 4
    ids = [v["row_id"] for v in report["verdicts"]["train"]]
    assert len(ids) == len(set(ids)) == 4


def test_the_records_pattern_selects_the_files_scored(run):
    report, episodes = score_run(run, allow_partial=True, records="*r00[01].parquet")
    assert len(episodes) == 2


def test_a_counting_results_cannot_follow_is_not_used(run):
    import dataclasses

    other = dataclasses.replace(pgb_t2.DEFAULT, force_not_valid_counting="excluded")
    with pytest.raises(ValueError, match="cell_result"):
        score_run(run, allow_partial=True, constants=other)


def test_the_scorer_is_reported_as_pgb_t1_report_reports_its_scorer(run):
    from spaceai_benchmark import __version__

    report, _ = score_run(run, allow_partial=True)
    assert report["scorer"] == {"id": "pgb-t2-v1", "version": __version__} == report["scoring_parts"]["scorer"]


def test_a_footer_whose_row_id_is_not_text_is_refused_not_a_crash(run):
    good = run["dir"] / "pg-t2-train-r000.parquet"
    table, footer = record_check.read_record(good)
    footer["benchmark"]["row_id"] = ["pg.t2.train.r000"]
    import pyarrow.parquet as pq

    pq.write_table(table.replace_schema_metadata({record_check.FOOTER_KEY: json.dumps(footer)}),
                   run["dir"] / "pg-t2-train-r000+list.parquet")
    report, episodes = score_run(run, allow_partial=True)
    assert [r["refused"] for r in report["refused_records"]] == ["record_check"] and len(episodes) == 4
