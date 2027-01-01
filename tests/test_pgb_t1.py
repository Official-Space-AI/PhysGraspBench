"""pgb-t1-v1: the four changes from pg-t1-v1, the judge block and the boundary cases.

Every record is synthetic: a tofu piece picked on the carry route (870 frames) or the touch carry route (982 frames),
carried 10 cm and set down. Most cases are scored from columns in memory; the file cases are written as format 2.1
records with record_check.write_record and read back as the scorer reads them.
Frame numbers are those of the carry route: lift 300 to 389, hold 390 to 539, carry 540 to 689, place 690 to 749
and 750 to 794, retreat 795 to 839 and 840 to 869.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import pgb_t1, protocol, record_format, tasks
from spaceai_benchmark.pgb_t1 import COLUMNS, Refused, score_episode, task_block_problems
from spaceai_benchmark.pgb_t1_report import ROW_KEYS, run_refusals, score_records, wilson_interval

FROZEN = Path(__file__).resolve().parents[1] / "frozen"

ROUTE, TOUCH_ROUTE = "physgraspbench_carry_10cm_v1", "physgraspbench_touch_carry_10cm_v1"
# Design 0-27: close 120 frames on the carry route (870 frames), 232 on the touch carry route (982 frames).
SCHEDULE = [30, 90, 30, 30, 120, 90, 150, 150, 60, 45, 45, 30]
TOUCH_SCHEDULE = SCHEDULE[:4] + [232] + SCHEDULE[5:]
PHASES = ["search", "search", "approach", "descend", "close", "lift", "hold", "carry", "place", "place", "retreat",
          "retreat"]
SUB = protocol.SUBSTEPS
OBJECT = ("object.centroid", "object.bbox_min", "object.bbox_max")

# A tofu piece turned 90 deg on the plate: half sizes along base x (the closing axis), y and z.
HALF = (0.0092, 0.01205, 0.01315)
FLOOR_Z = -0.071
REST = (0.55, -0.03, FLOOR_Z + HALF[2])
Z_GRASP = -0.0098
OFFSET = REST[2] - Z_GRASP
LIFT, CARRY, GAP = 0.17, 0.10, 0.001
GRIP, OPEN = 0.0175, 0.0484
TARGET = {"x_m": REST[0] + CARRY, "y_m": REST[1], "half_extent_m": math.hypot(HALF[0], HALF[1]) + 0.02,
          "centre_x_m": 0.60, "centre_y_m": -0.03}
SECOND_PLACE = "second place waypoint"


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def clamp(u):
    return min(1.0, max(0.0, u))


def starts(schedule):
    return [sum(schedule[:k]) for k in range(len(schedule))]


def waypoints(schedule):
    return [w for w, n in enumerate(schedule) for _ in range(n)]


def tool(i, schedule=SCHEDULE, gap=GAP):
    """tool0 of the route's plan at row i: down to G, lift 0.17 m, hold, carry 0.10 m, set down to gap, retreat."""
    st = starts(schedule)
    x, y, z = REST[0], REST[1], Z_GRASP
    if i < st[3]:
        return x, y, z + LIFT
    if i < st[5]:
        return x, y, z
    if i < st[6]:
        return x, y, z + LIFT * smooth((i - st[5] + 1) / schedule[5])
    if i < st[7]:
        return x, y, z + LIFT
    if i < st[8]:
        return x + CARRY * smooth((i - st[7] + 1) / schedule[7]), y, z + LIFT
    if i < st[9]:
        return x + CARRY, y, z + LIFT - (LIFT - gap) * smooth((i - st[8] + 1) / schedule[8])
    if i < st[10]:
        return x + CARRY, y, z + gap
    if i < st[11]:
        return x + CARRY, y, z + gap + LIFT * smooth((i - st[10] + 1) / schedule[10])
    return x + CARRY, y, z + gap + LIFT


def row(waypoint, centroid, tool_p, width, contacts):
    return {
        "finite": True,
        "robot.waypoint": waypoint,
        "robot.phase": PHASES[waypoint],
        "object.centroid": tuple(centroid),
        "object.bbox_min": tuple(c - h for c, h in zip(centroid, HALF)),
        "object.bbox_max": tuple(c + h for c, h in zip(centroid, HALF)),
        "robot.ee_pose": (*tool_p, 0.0, 0.0, 0.0, 1.0),
        "robot.gripper_width_cmd_m": width,
        "object.n_robot_contacts": contacts,
        "force.ground_force_mag": 0.0,
    }


def put_down(schedule=SCHEDULE, *, gap=GAP, open_at=SECOND_PLACE, fall=None, slip=None, shove=None, wander=None,
             path=None, touch_after_open=None, truncate=None, blowup_at=None):
    """The piece rests, is held under the tool from the close on and falls gap onto the plate when the jaws open.

    open_at is the row the policy opens on (None: never); path(i) moves the tool off its plan where it is not None;
    blowup_at ends the record on a row whose state is not finite, as the runner does.
    """
    st = starts(schedule)
    n = sum(schedule)
    if open_at == SECOND_PLACE:
        open_at = st[9]
    fall = fall or (lambda k: min(gap, gap * k / 3.0))
    rows, settled = [], None
    for i, w in enumerate(waypoints(schedule)):
        t = (path(i) if path else None) or tool(i, schedule, gap)
        if i < st[4]:
            centroid, width = REST, OPEN
        elif open_at is None or i < open_at:
            centroid = (t[0], t[1], max(REST[2], t[2] + OFFSET - (slip(i) if slip else 0.0)))
            width = GRIP
        else:
            if settled is None:
                settled = rows[-1]["object.centroid"]
            centroid = (settled[0], settled[1], max(REST[2], settled[2] - fall(i - open_at)))
            width = OPEN
        for move in (shove, wander):
            if move is not None:
                dx, dy = move(i)
                centroid = (centroid[0] + dx, centroid[1] + dy, centroid[2])
        contacts = 2 if st[4] <= i <= (n if open_at is None else open_at + 30) else 0
        if i == touch_after_open:
            contacts = 1
        rows.append(row(w, centroid, t, width, contacts))
    if blowup_at is not None:
        rows = rows[: blowup_at + 1]
        rows[-1] = dict(rows[-1], finite=False)
    return rows[:truncate]


def columns(rows):
    """The columns the scorer reads, as arrays; the object's values are NaN where the state is not finite."""
    finite = np.array([r["finite"] for r in rows])
    out = {"sim_step": np.arange(1, len(rows) + 1, dtype=np.int64), "finite": finite}
    for name in COLUMNS[2:]:
        values = [r[name] for r in rows]
        if name == "robot.phase":
            out[name] = np.array(values, dtype=object)
        elif name in ("robot.waypoint", "object.n_robot_contacts"):
            out[name] = np.array(values, dtype=np.int32)
        else:
            out[name] = np.array(values, dtype=np.float64)
    for name in OBJECT:
        out[name][~finite] = np.nan
    return out


def block(route=ROUTE, schedule=SCHEDULE, *, stop=None, judge=None, **extra):
    """A valid task block of a route, with the judge values written out as design 1-1 states them."""
    numbers = {
        "lift_success_m": 0.12,
        "approach_height_m": 0.17,
        "place_tol_m": 0.02,
        "place_rest_radius_m": 0.002,
        "place_max_descent_factor": 2.0,
        "place_release_drop_tol_m": 0.01,
        "carry_slip_tol_m": 0.02,
        "set_down_speed_max_m_s": 0.30,
        "grip_force_open_deadband_m": 0.003,
        "open_ramp_frames": 30,
        "opening_to_end_frames": 120,
        "rest_window_frames": 30,
        "place_error_tol_m": None,
    }
    numbers.update(judge or {})
    out = {
        "layout": "pg-t1-task-1",
        "source": "rollout",
        "name": route,
        "phases": list(PHASES),
        "frames_per_waypoint": list(schedule),
        "stop_reason": stop,
        "criterion_id": "physgraspbench-carry-10cm-v1",
        "floor_arm": None,
        "judge": numbers,
        "place_target": dict(TARGET),
        "keep_labels": None,
        "keep_requires_lift": False,
        "stages": None,
        "agreement": None,
        "place": None,
    }
    out.update(extra)
    return out


def footer(rows, task_block, uid="pg-t2-train-r000", task_id="PG-T2", cell="train", bench_changes=None, **changes):
    """A format 2.1 footer as tests/test_records.py builds one, with the task block the scorer reads."""
    n = len(rows)
    bench = {
        "task_id": task_id,
        "cell": cell,
        "row_id": uid.replace("-", "."),
        "track": "standard",
        "engine": {"newton": "1.8.0", "warp-lang": "1.19.0"},
        "scoring_config_hash": "1" * 64,
        "rollout_signature": "2" * 64,
        "checkpoint_sha256": "3" * 64,
        "arm_plan_sha256": "4" * 64,
        "settled_state_sha256": "5" * 64,
        "mesh_id": "tofu_piece",
        "mesh_sha256": "b3cfafbc3faed039adef22344214c62f3a07c818fe6a4e1c262e1acc4f3eb5fb",
        "axis_scale": {"x": 1.0, "y": 1.0, "z": 1.0},
        "rest_mesh_sha256": "7" * 64,
        "limit_n": 2.9 if task_id == "PG-T2" else [0.8, 1.6, 2.9],
        "limits_version": "20261208_b3",
        "limits_sha256": "6" * 64,
        "substeps_per_step": SUB,
        "policy_action_saturated": 0,
        "policy_action_rate_limited": 0,
        "grade_guess": None,
        **(bench_changes or {}),
    }
    out = {
        "format": "physgraspgen-public", "format_version": "2.1", "dataset_name": "physgraspbench-eval",
        "dataset_version": "1.0.0", "license": "CC-BY-4.0", "episode_uid": uid, "object_type": "tofu",
        "object_asset": "tofu_piece", "label": "success", "n_frames": n, "n_steps": n, "n_tets": 4947, "fps": 30,
        "recorded_fps": 60, "channels": ["force"], "cameras": [], "image_size": {}, "segmentation_classes": None,
        "video": None, "ffmpeg_version": None, "video_sha256": None,
        "facts": {"material": {"species": "tofu"}, "placement": {"on": "plate"}, "lighting": {"lights": 1},
                  "camera": {"rig": "plate_cell_v1"}},
        "task": task_block, "header": None, "generation_provenance": {"gpu": "NVIDIA H200"}, "export_provenance": None,
        "source_n_frames": n, "source_cut_at_row": -1, "benchmark": bench,
    }
    out.update(changes)
    return out


def score(rows, task_block, **kw):
    return score_episode(columns(rows), footer(rows, task_block, **kw))


def write(directory, rows, task_block, uid="pg-t2-train-r000", **kw):
    """Write the rows as a valid format 2.1 record; write_record refuses one that the validator does not pass."""
    pytest.importorskip("pyarrow")
    from spaceai_benchmark import record_check

    n = len(rows)
    cols = columns(rows)
    pose, width = cols["robot.ee_pose"], cols["robot.gripper_width_cmd_m"]
    full = {
        "episode_uid": [uid] * n,
        "sim_step": cols["sim_step"],
        "sim_time_s": cols["sim_step"] / protocol.SIM_FPS,
        "finite": cols["finite"],
        "robot.waypoint": cols["robot.waypoint"],
        "robot.phase": list(cols["robot.phase"]),
        "robot.ee_pose_cmd": pose,
        "robot.ee_pose": pose,
        "robot.arm_q_setpoint": np.zeros((n, 6)),
        "robot.arm_q": np.zeros((n, 6)),
        "robot.gripper_width_cmd_m": width,
        "robot.gripper_width_setpoint_m": width,
        "robot.gripper_width_m": width,
        "robot.grip_contact_width_m": np.full(n, np.nan),
        **{k: cols[k] for k in OBJECT},
        "object.n_robot_contacts": cols["object.n_robot_contacts"],
        "force.gripper_force_mag": np.zeros(n),
        "force.ground_force_mag": cols["force.ground_force_mag"],
        "force.jaw_normal_substeps_n": np.zeros((n, SUB, 2)),
        "force.jaw_tangential_substeps_n": np.zeros((n, SUB, 2, 2)),
        "contact.pad_in_contact": np.zeros((n, SUB, 2), dtype=bool),
        "contact.non_pad": [[] for _ in range(n)],
    }
    path = directory / f"{uid}.parquet"
    record_check.write_record(path, full, footer(rows, task_block, uid=uid, **kw))
    return path


def frozen_rows(task_id="PG-T2", cell="train"):
    return [json.loads(line) for line in (FROZEN / task_id.lower() / f"{cell}.jsonl").read_text().splitlines()]


def write_rollout(directory, rows, task_block, row, uid=None, bench=None, **kw):
    """Write the rows as the record of a frozen row's rollout under the protocol's scoring configuration."""
    return write(directory, rows, task_block, uid=uid or row["row_id"], task_id=row["task"], cell=row["cell"],
                 bench_changes={"row_id": row["row_id"], "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256,
                                **{k: row[k] for k in ROW_KEYS}, **(bench or {})}, **kw)


def score_part(paths, listing=None):
    """The report of a run that lacks some of its rows."""
    return score_records(paths, listing, frozen_dir=FROZEN, allow_partial=True)


def drop(start):
    return lambda i: 0.0 if i < start else 0.5 * 9.81 * ((i - start) / 60) ** 2


def at_heights(rows, z):
    """The rows with the piece's centroid at height z(i) and its box around it."""
    return [dict(r, **{"object.centroid": (*r["object.centroid"][:2], z(i)),
                       "object.bbox_min": (*r["object.bbox_min"][:2], z(i) - HALF[2]),
                       "object.bbox_max": (*r["object.bbox_max"][:2], z(i) + HALF[2])})
            for i, r in enumerate(rows)]


def moved_at(rows, at, offset):
    """The rows with the piece moved by offset (x, y, z) on row at."""
    return [dict(r, **{k: tuple(a + d for a, d in zip(r[k], offset)) for k in OBJECT}) if i == at else r
            for i, r in enumerate(rows)]


def widened(rows, first, last, width):
    """The rows with the commanded width set to width on rows first to last."""
    return [dict(r, **{"robot.gripper_width_cmd_m": width}) if first <= i <= last else r for i, r in enumerate(rows)]


def pressed(rows, at, force):
    return [dict(r, **{"force.ground_force_mag": force}) if i == at else r for i, r in enumerate(rows)]


def verdicts(record, criterion):
    return tuple(record[criterion][s] for s in ("lifted", "held", "placed"))


# ----- The scorer and its judge block -----


def test_the_scorer_is_pg_t1_v1_with_the_judge_block_of_design_1_1():
    assert (pgb_t1.SCORER_ID, pgb_t1.CRITERION_ID) == ("pgb-t1-v1", "physgraspbench-carry-10cm-v1")
    assert pgb_t1.ROUTES == (ROUTE, TOUCH_ROUTE) == tasks.JUDGE_CARRY_10CM.routes
    assert (pgb_t1.B_RISE_M, pgb_t1.B_HOLD_S, tasks.JUDGE_CARRY_10CM.held_rule) == (0.12, 4.0, "from_crossing")
    assert tasks.JUDGE_CARRY_10CM.place_error_tol_m is None
    assert pgb_t1.JUDGE_VALUES == {k: v for k, v in block()["judge"].items()
                                   if k not in ("approach_height_m", "place_error_tol_m")}
    assert list(pgb_t1.PUT_DOWN) == PHASES
    # The judged span from an opening on the second place waypoint's first row ends with the record on both routes.
    assert sum(SCHEDULE[9:]) == sum(TOUCH_SCHEDULE[9:]) == 120
    assert (sum(SCHEDULE), sum(TOUCH_SCHEDULE)) == (870, 982)


def test_the_scorer_reads_format_2_1_columns():
    assert (pgb_t1.FORMAT, pgb_t1.FORMAT_VERSION) == ("physgraspgen-public", "2.1")
    assert set(COLUMNS) <= {c.name for c in record_format.COLUMNS}


@pytest.mark.parametrize(("route", "schedule", "task_id"), [(ROUTE, SCHEDULE, "PG-T2"),
                                                            (TOUCH_ROUTE, TOUCH_SCHEDULE, "PG-T3")])
def test_both_routes_are_accepted_and_judged_alike(route, schedule, task_id):
    record = score(put_down(schedule), block(route, schedule), task_id=task_id)
    assert record["task"] == route
    assert record["decidable"] == {"C": True, "B": True}
    for x in ("C", "B"):
        assert verdicts(record, x) == (True, True, True)
        assert (record[x]["class"], record[x]["reasons"]) == ("success", [])
    facts = record["placed_task"]["facts"]
    second_place = starts(schedule)[9]
    assert (facts["opening_frame"], facts["fully_open_frame"]) == (second_place, second_place + 30)
    assert facts["carry_realised_m"] == pytest.approx(0.10, abs=1e-12)
    assert record["non_finite_row"] is None
    assert record["cell"] == ("train" if task_id == "PG-T2" else "aux_pg_t3_train")


@pytest.mark.parametrize("name", ["physgraspbench_carry_20cm_v1", "search_lift_hold_carry_place_10cm", "PG-T1"])
def test_an_unknown_route_is_refused(name):
    with pytest.raises(Refused) as refused:
        score(put_down(), block(name=name))
    assert refused.value.word == "task_block"
    assert refused.value.detail.startswith(f"name: must be one of {ROUTE}, {TOUCH_ROUTE}, got {name!r}")


@pytest.mark.parametrize("source", ["generation", "rollout"])
def test_a_rollout_is_scored_like_a_demonstration(source):
    # PG-T1 re-scores the PG-T2 rollouts of the baselines and policies.
    record = score(put_down(), block(source=source))
    assert (record["B"]["class"], record["B"]["placed"]) == ("success", True)


def test_an_unknown_source_is_refused():
    with pytest.raises(Refused) as refused:
        score(put_down(), block(source="replay"))
    assert refused.value.word == "task_block"
    assert "source: must be one of generation, rollout, got 'replay'" in refused.value.detail


@pytest.mark.parametrize(("key", "value"), [
    ("lift_success_m", 0.10),
    ("place_tol_m", 0.005),
    ("grip_force_open_deadband_m", 0.002),
    ("open_ramp_frames", 31),
    ("opening_to_end_frames", 120.0),
    ("rest_window_frames", 29),
])
def test_a_route_is_judged_only_with_its_judge_block(key, value):
    with pytest.raises(Refused) as refused:
        score(put_down(), block(judge={key: value}))
    want = pgb_t1.JUDGE_VALUES[key]
    assert refused.value.word == "task_block"
    assert refused.value.detail == f"judge.{key}: must be {want!r} under {ROUTE}, got {value!r}"


# ----- Change 3: no centre criterion -----


def test_a_centre_bound_in_the_block_is_refused():
    with pytest.raises(Refused) as refused:
        score(put_down(), block(judge={"place_error_tol_m": 0.005}))
    assert refused.value.word == "task_block"
    assert refused.value.detail == f"judge.place_error_tol_m: must be null or absent under {ROUTE}, got 0.005"


def test_the_distance_from_the_square_centre_is_a_fact_not_a_criterion():
    # The piece ends 15 mm from the square's centre, inside the square; pg-t1-v1's 10 cm task bounded this at 5 mm.
    target = dict(TARGET, x_m=TARGET["x_m"] + 0.015)
    placed = score(put_down(), block(place_target=target))["placed_task"]
    assert (placed["verdict"], placed["reasons"]) == (True, [])
    assert placed["facts"]["place_error_m"] == pytest.approx(0.015, abs=1e-9)
    absent = block(place_target=target)
    del absent["judge"]["place_error_tol_m"]
    assert score(put_down(), absent)["placed_task"] == placed


@pytest.mark.parametrize(("dy", "verdict", "reasons"), [(0.0, True, []), (1e-9, False, ["off_target"]),
                                                        (-1e-9, False, ["off_target"])])
def test_the_piece_must_end_inside_the_place_square_up_to_its_edge(dy, verdict, reasons):
    # The square is as wide as the piece along y, so its bounds lie on the edges; a nanometre more leaves it off.
    rows = put_down()
    x, y = rows[-1]["object.centroid"][:2]
    target = dict(TARGET, x_m=x, y_m=y + dy, half_extent_m=HALF[1])
    placed = score(rows, block(place_target=target))["placed_task"]
    assert (placed["verdict"], placed["reasons"]) == (verdict, reasons)


# ----- Change 4: a non-finite row fails -----


def test_a_record_that_blows_up_in_the_carry_fails_and_is_counted_apart():
    record = score(put_down(blowup_at=600), block())
    assert record["non_finite_row"] == 600
    # pg-t1-v1 would leave the record undecided: the carry the runner cut short cannot be judged.
    assert (record["placed_task"]["verdict"], record["placed_task"]["why"]) == (None, "carry_not_judgeable")
    for x in ("C", "B"):
        assert verdicts(record, x) == (True, True, False)
        assert (record[x]["class"], record[x]["reasons"]) == ("non_finite", ["non_finite_state"])


def test_a_record_that_blows_up_on_its_last_row_fails():
    record = score(put_down(blowup_at=869), block())
    assert record["placed_task"]["why"] == "put_down_incomplete"
    assert record["B"]["placed"] is False and record["B"]["class"] == "non_finite"


def test_a_non_finite_row_fails_the_record_even_where_the_rules_place_it():
    rows = put_down()
    rows[450] = dict(rows[450], finite=False)
    record = score(rows, block())
    assert record["placed_task"]["verdict"] is True
    assert verdicts(record, "B") == (True, True, False)
    assert record["B"]["class"] == record["C"]["class"] == "non_finite"


# ----- Opening, and the judged span cut at the record's end -----


def test_a_late_opening_is_judged_on_a_span_cut_at_the_record_end():
    # Opened 30 rows late, the 120-row span would end at row 900; it is cut at 870, so the rest window is 840 to 869.
    placed = score(put_down(open_at=780), block())["placed_task"]
    assert (placed["verdict"], placed["reasons"]) == (True, [])
    assert (placed["facts"]["opening_frame"], placed["facts"]["fully_open_frame"]) == (780, 810)
    nudge = {at: (lambda i, at=at: (0.003, 0.0) if i == at else (0.0, 0.0)) for at in (839, 840)}
    inside = score(put_down(open_at=780, wander=nudge[840]), block())["placed_task"]
    assert (inside["verdict"], inside["reasons"]) == (False, ["not_at_rest"])
    outside = score(put_down(open_at=780, wander=nudge[839]), block())["placed_task"]
    assert (outside["verdict"], outside["facts"]["rest_wander_m"]) == (True, 0.0)


def test_an_opening_whose_jaws_are_fully_open_only_at_the_end_is_still_touching():
    # The piece rides up in the closed jaws during the retreat; only the cut span is under test.
    placed = score(put_down(open_at=840), block())["placed_task"]
    assert (placed["facts"]["opening_frame"], placed["facts"]["fully_open_frame"]) == (840, 870)
    assert (placed["verdict"], placed["reasons"]) == (False, ["still_touching"])
    assert placed["facts"]["gripper_contacts_after_open"] == 0


@pytest.mark.parametrize("open_at", [None, 841])
def test_jaws_that_never_open_fail_as_never_opened(open_at):
    # From row 841 the wide command lasts 29 rows, one short of the 30 that read as opened.
    record = score(put_down(open_at=open_at), block())
    placed = record["placed_task"]
    assert placed["facts"]["opening_frame"] is None
    assert (placed["verdict"], placed["reasons"]) == (False, ["never_opened"])
    assert (record["B"]["class"], record["B"]["reasons"]) == ("not_placed", ["never_opened"])


def test_the_jaws_open_only_past_the_widest_held_width_and_the_deadband():
    line = GRIP + 0.003
    at = score(widened(put_down(), 700, 729, line), block())["placed_task"]
    assert (at["facts"]["opening_frame"], at["verdict"]) == (750, True)
    past = score(widened(put_down(), 700, 729, math.nextafter(line, 1.0)), block())["placed_task"]
    assert past["facts"]["opening_frame"] == 700


def test_a_command_beyond_the_stroke_opens_the_jaws_only_where_it_moves_them():
    # Held on a command of -20 mm: a rise to -5 mm in the carry moves nothing, and the opening is still the second place's.
    rows = widened(widened(put_down(), 180, 749, -0.020), 600, 660, -0.005)
    placed = score(rows, block())["placed_task"]
    assert (placed["facts"]["opening_frame"], placed["verdict"]) == (750, True)
    assert score(widened(rows, 750, 869, 0.2), block())["placed_task"]["facts"]["opening_frame"] == 750


# ----- Criterion B and its 4 s window -----


def test_the_4_s_window_counts_from_the_crossing_through_the_hold_and_the_carry():
    record = score(put_down(), block())
    crossing, end = record["B"]["crossing"], record["B"]["window_end"]
    assert (crossing, end, end - crossing + 1) == (357, 597, 241)
    # The window starts in the lift, outlasts the 150-row hold and ends in the carry, before the first place row.
    assert 300 <= crossing < 390 and 540 <= end < 690


@pytest.mark.parametrize(("top", "lifted", "held", "crossing"), [
    (0.16, True, True, 389), (math.nextafter(0.16, 0.0), False, None, None)])
def test_criterion_b_counts_a_rise_of_exactly_12_cm_and_has_no_tie(top, lifted, held, crossing):
    assert 0.16 - 0.04 == 0.12
    rows = at_heights(put_down(), lambda i: 0.04 if i < 389 else top)
    b = score(rows, block())["B"]
    assert (b["lifted"], b["held"], b["crossing"]) == (lifted, held, crossing)


@pytest.mark.parametrize(("dip", "held"), [(597, False), (598, True)])
def test_a_dip_counts_up_to_the_last_row_of_the_window(dip, held):
    record = score(moved_at(put_down(), dip, (0.0, 0.0, -0.06)), block())
    assert record["B"]["held"] is held
    if not held:
        assert (record["B"]["class"], record["B"]["reasons"]) == ("dropped", ["below_threshold_in_window"])


@pytest.mark.parametrize(("rise", "up"), [(0.05, True), (0.05 - 2e-9, False)])
def test_criterion_c_stays_an_auxiliary_column_with_its_tie(rise, up):
    rows = at_heights(put_down(), lambda i: 0.04 if i < 389 else 0.04 + rise)
    record = score(rows, block())
    assert record["C"]["lifted"] is up
    assert record["C"]["agreement"]["reason"] == (None if up else "never_crossed")
    assert record["B"]["lifted"] is False


# ----- Dropped, and the put-down checks at and past their bounds -----


def test_a_drop_stop_in_the_carry_fails_as_dropped():
    record = score(put_down(open_at=None, slip=drop(620), truncate=640), block(stop="dropped"))
    assert verdicts(record, "B") == (True, True, False)
    assert {"dropped_in_carry", "slipped_in_jaws"} <= set(record["placed_task"]["reasons"])
    assert (record["B"]["class"], record["B"]["reasons"]) == ("dropped", ["stopped_dropped"])


def test_a_drop_stop_inside_the_4_s_window_fails_the_hold():
    record = score(put_down(open_at=None, slip=drop(450), truncate=470), block(stop="dropped"))
    assert verdicts(record, "B") == (True, False, None)
    assert record["placed_task"]["why"] == "internal_hold_not_met"
    assert record["B"]["class"] == record["C"]["class"] == "dropped"


def dragged(height):
    """A tool that lowers the piece to height over the plate 5 cm short of the square at row 640 and drags it on."""
    return lambda i: ((REST[0] + CARRY - 0.05 + 0.05 * (i - 640) / 50, REST[1], Z_GRASP + height)
                      if 640 <= i < 690 else None)


def set_down_fast(i):
    """A tool that keeps the carry height to row 729, then comes straight down to the plate in 20 rows."""
    return (REST[0] + CARRY, REST[1], Z_GRASP + LIFT * min(1.0, (749 - i) / 20)) if 690 <= i < 750 else None


def pushed(dx):
    return lambda i: (dx * clamp((i - 800) / 20), 0.0)


def nudged(at):
    return lambda i: (0.003, 0.0) if i == at else (0.0, 0.0)


@pytest.mark.parametrize(("rows", "verdict", "reasons", "fact", "value"), [
    (put_down(slip=lambda i: 0.030 * clamp((i - 600) / 60)), False, ["slipped_in_jaws"], "carry_slip_max_m", 0.030),
    (put_down(path=dragged(0.003)), False, ["dragged"], "dragged_max_m", 0.05),
    (put_down(path=dragged(0.02)), True, [], "dragged_max_m", 0.0),
    (put_down(gap=0.018, slip=lambda i: 0.015 * clamp((i - 600) / 3)), False, ["came_down_fast"],
     "came_down_excess_max_m", 0.015),
    (put_down(gap=0.0, path=set_down_fast), False, ["set_down_too_fast"], "set_down_speed_m_s", 0.51),
    (put_down(gap=0.015, fall=lambda k: min(0.015, 0.0025 * k)), False, ["fell_on_release"], "fall_after_open_m",
     0.015),
    (put_down(shove=pushed(0.011)), False, ["pushed_after_release"], "push_after_release_m", 0.011),
    (put_down(shove=pushed(0.009)), True, [], "push_after_release_m", 0.009),
    (put_down(touch_after_open=845), False, ["still_touching"], "gripper_contacts_after_open", 1),
    # The rest window is the last 30 rows of the span, 840 to 869.
    (put_down(wander=nudged(840)), False, ["not_at_rest"], "rest_wander_m", 0.003),
    (put_down(wander=nudged(839)), True, [], "rest_wander_m", 0.0),
    # The plate force peak is read up to the row the jaws are fully open, 780.
    (pressed(put_down(), 780, 5.0), True, [], "set_down_bench_force_peak_n", 5.0),
    (pressed(put_down(), 781, 5.0), True, [], "set_down_bench_force_peak_n", 0.0),
])
def test_each_put_down_check_keeps_the_values_of_pg_t1_v1(rows, verdict, reasons, fact, value):
    placed = score(rows, block())["placed_task"]
    assert (placed["verdict"], placed["reasons"], placed["why"]) == (verdict, reasons, None)
    assert placed["facts"][fact] == pytest.approx(value, abs=1e-9)


# ----- Acceptance -----


@pytest.mark.parametrize(("change", "word"), [
    ({"format_version": "2.0"}, "format"),
    ({"format_version": 2.1}, "format"),
    ({"label": "lost"}, "label"),
    ({"recorded_fps": True}, "recorded_fps"),
    ({"recorded_fps": 30}, "recorded_fps"),
    ({"n_steps": 10}, "n_steps"),
    ({"source_n_frames": None}, "trajectory_cut"),
    ({"task": {"name": ROUTE}}, "task_block"),
    ({"task": None}, "task_block"),
])
def test_a_record_that_breaks_an_acceptance_rule_is_refused(change, word):
    rows = put_down()
    with pytest.raises(Refused) as refused:
        score_episode(columns(rows), {**footer(rows, block()), **change})
    assert refused.value.word == word


def test_a_record_of_format_2_0_is_refused_with_what_it_found():
    rows = put_down()
    with pytest.raises(Refused) as refused:
        score(rows, block(), format_version="2.0")
    assert refused.value.detail == "the record is 'physgraspgen-public' '2.0', not 'physgraspgen-public' '2.1'"


def test_missing_columns_unordered_steps_and_rows_off_the_plan_are_refused():
    rows = put_down()
    cols = columns(rows)
    del cols["force.ground_force_mag"]
    with pytest.raises(Refused, match="columns"):
        score_episode(cols, footer(rows, block()))
    cols = columns(rows)
    cols["sim_step"] = cols["sim_step"] + 1
    with pytest.raises(Refused, match="rows"):
        score_episode(cols, footer(rows, block()))
    off = list(rows)
    off[10] = dict(off[10], **{"robot.waypoint": 6, "robot.phase": "search"})
    with pytest.raises(Refused, match="phase_row"):
        score(off, block())


def test_rows_given_out_of_order_are_read_in_step_order():
    rows = put_down()
    cols = columns(rows)
    order = np.arange(len(rows))[::-1]
    shuffled = {k: v[order] for k, v in cols.items()}
    assert score_episode(shuffled, footer(rows, block())) == score(rows, block())


def test_the_task_block_check_names_every_problem():
    task = block(stop="slipped", place_target={"x_m": 0.65, "half_extent_m": 0})
    del task["keep_requires_lift"]
    task["judge"].update(lift_success_m=0.2, carry_slip_tol_m=float("nan"), open_ramp_frames=1.5,
                         place_error_tol_m=0.005)
    task["frames_per_waypoint"] = [30, 30]
    keys = [p.split(":")[0] for p in task_block_problems(task, 60)]
    assert keys == [
        "frames_per_waypoint",
        "stop_reason",
        "judge.lift_success_m",
        "judge.carry_slip_tol_m",
        "judge.open_ramp_frames",
        "judge.place_error_tol_m",
        "place_target.y_m",
        "place_target.half_extent_m",
        "keep_requires_lift",
    ]
    assert task_block_problems(block(), 60) == []
    assert task_block_problems(block(TOUCH_ROUTE, TOUCH_SCHEDULE), 60) == []
    assert task_block_problems(None) == ["task: missing, or not a mapping"]


@pytest.mark.parametrize("schedule", [[1] * 12, SCHEDULE + [30], [73], TOUCH_SCHEDULE])
def test_a_schedule_that_is_not_the_routes_is_refused(schedule):
    # With one frame per waypoint a piece that never leaves the jaws was `not_decidable` and left the denominator.
    problems = task_block_problems(block(schedule=schedule), 60)
    assert problems == [f"frames_per_waypoint: must be {SCHEDULE} under {ROUTE}, got {schedule}"]
    with pytest.raises(Refused, match="frames_per_waypoint"):
        score(put_down(open_at=None), block(schedule=schedule))


def test_a_record_that_names_the_other_routes_task_is_refused():
    with pytest.raises(Refused) as refused:
        score(put_down(TOUCH_SCHEDULE), block(TOUCH_ROUTE, TOUCH_SCHEDULE), task_id="PG-T2")
    assert refused.value.word == "task"
    assert refused.value.detail == f"the record names task 'PG-T2', and {TOUCH_ROUTE} is the route of PG-T3"


@pytest.mark.parametrize("name", OBJECT)
@pytest.mark.parametrize(("rows", "first"), [(slice(500, 501), 501), (slice(600, None), 601), (slice(869, None), 870)])
def test_an_object_state_lost_on_a_row_flagged_finite_is_refused(name, rows, first):
    record = put_down()
    cols = columns(record)
    cols[name][rows, 2] = np.nan
    with pytest.raises(Refused) as refused:
        score_episode(cols, footer(record, block()))
    assert refused.value.word == "values"
    assert refused.value.detail.startswith(f"{name} is not finite on ") and refused.value.detail.endswith(f" {first}")


def test_an_unknown_route_still_has_its_other_keys_checked():
    task = block(name="lift_and_hold", phases="approach", frames_per_waypoint=[], criterion_id=1,
                 stop_reason="slipped")
    keys = [p.split(":")[0] for p in task_block_problems(task, 60)]
    assert keys == ["name", "phases", "frames_per_waypoint", "criterion_id", "stop_reason"]


def test_criterion_fps_is_compared_only_with_a_recorded_rate():
    criterion = {"id": "physgraspbench-carry-10cm-v1", "task": ROUTE, "fps": 60, "internal": {"hold_s": 4.0}}
    task = block(criterion=criterion)
    assert task_block_problems(task) == task_block_problems(task, 60) == []
    assert task_block_problems(task, 30) == ["criterion.fps: 60 differs from recorded_fps 30"]


@pytest.mark.parametrize(("extra", "problem"), [
    ({"floor_arm": "no_vision_pick"}, "floor_arm"),
    ({"timing_scale": {"place": 0.9}}, "timing_scale"),
    ({"place_target": None}, "place_target"),
    ({"judge": {**block()["judge"], "approach_height_m": 0.12}}, "judge.approach_height_m"),
    ({"keep_labels": None, "keep_requires_lift": True}, "keep_requires_lift"),
    ({"criterion": {"id": "carry-place-10cm-v1"}}, "criterion.id"),
    ({"criterion": {"internal": {"hold_s": 3.0}}}, "criterion.internal.hold_s"),
    ({"criterion": {"internal": {"carry_m": 0.30}}}, "criterion.internal.carry_m"),
])
def test_the_task_block_is_checked_against_its_route(extra, problem):
    assert [p.split(":")[0] for p in task_block_problems(block(**extra), 60)] == [problem]


# ----- The check against verdicts the record carries -----


def test_the_stored_verdicts_and_put_down_record_are_checked_exactly(tmp_path):
    rows = put_down()
    scored = score(rows, block())
    stored = block(stages={"lifted": True, "held": True, "carried": True, "placed": True},
                   agreement=scored["C"]["agreement"], place=scored["placed_task"]["facts"])
    check = score(rows, stored)["check"]
    assert check["exact"] == {"E1": True, "E2": True, "E4": True, "E5": True}
    assert (check["failures"], check["unavailable"]) == ([], [])
    edited = dict(stored, place=dict(stored["place"], fall_after_open_m=0.5))
    paths = [write_rollout(tmp_path, rows, b, r) for b, r in zip((stored, edited), frozen_rows())]
    report, _ = score_part(paths)
    assert report["check"]["exact"]["E4"] == {"applied": 2, "failed": 1}
    assert (report["check"]["result"], report["status"]) == ("failed", "check_failed")


# ----- Records on disk and the report of a run -----


def test_a_record_file_scores_as_its_columns(tmp_path):
    pytest.importorskip("pyarrow")
    from spaceai_benchmark import record_check

    rows = put_down()
    path = write(tmp_path, rows, block())
    assert record_check.validate_record(path) == []
    assert pgb_t1.score_record(path) == score(rows, block())


def test_unreadable_and_listed_twice_records_are_refused(tmp_path):
    pytest.importorskip("pyarrow")
    good = write_rollout(tmp_path, put_down(), block(), frozen_rows()[0], uid="pg-t2-train-r000")
    junk = tmp_path / "junk.parquet"
    junk.write_bytes(b"not parquet")
    report, episodes = score_part([good, junk, good])
    assert report["episodes"]["refusals"] == {"listing": 1, "unreadable": 1}
    assert (report["episodes"]["scored"], report["status"]) == (1, "incomplete")
    listing = [{"episode_uid": "pg-t2-train-r009", "object_type": "tofu", "n_steps": 870}]
    report, _ = score_part([good], listing)
    assert report["episodes"]["refused_episodes"][0]["refused"] == "listing"
    report, _ = score_part([good], [{"episode_uid": "pg-t2-train-r000", "object_type": "tofu", "n_steps": 869}])
    assert report["episodes"]["refused_episodes"][0]["refused"] == "n_steps"


def test_the_report_gives_each_cell_its_rate_interval_and_non_finite_rows(tmp_path):
    pytest.importorskip("pyarrow")
    train = frozen_rows()
    paths = [
        write_rollout(tmp_path, put_down(), block(), train[0]),
        write_rollout(tmp_path, put_down(blowup_at=600), block(), train[1]),
        write_rollout(tmp_path, put_down(open_at=None), block(), train[2]),
        write_rollout(tmp_path, put_down(TOUCH_SCHEDULE), block(TOUCH_ROUTE, TOUCH_SCHEDULE), frozen_rows("PG-T3")[0]),
    ]
    report, episodes = score_part(paths)
    assert report["scorer"]["id"] == "pgb-t1-v1" and report["headline_criterion"] == "B"
    assert (report["status"], report["episodes"]["non_finite"]) == ("ok", 1)
    assert list(report["cells"]) == ["train", "aux_pg_t3_train"]
    train, aux = report["cells"]["train"], report["cells"]["aux_pg_t3_train"]
    assert (train["route"], train["headline_cell"], train["rows_from"]) == (ROUTE, True, ["PG-T2", "train"])
    assert (train["rows_declared"], aux["rows_declared"], report["partial"], report["run_refusals"]) == (120, 150, True, [])
    assert {g: t["n"] for g, t in train["by_grade"].items()} == {"G3": 3}
    assert (aux["route"], aux["headline_cell"], aux["overall"]["non_finite_rows"]) == (TOUCH_ROUTE, False, 0)
    table = train["overall"]
    assert (table["n"], table["non_finite_rows"]) == (3, 1)
    placed = table["B"]["placed"]
    # The non-finite row stays in the denominator as a failure: 1 placed of 3, none left unreached.
    assert (placed["true"], placed["false"], placed["not_reached"]) == (1, 2, 0)
    assert table["B"]["headline"] == {"stage": "placed", "of_all": 1 / 3, "of_all_wilson95": wilson_interval(1, 3)}
    counts = table["B"]["failures"]["counts"]
    assert (counts["success"], counts["non_finite"], counts["not_placed"], counts["undecided"]) == (1, 1, 1, 0)
    assert table["B"]["failures"]["reasons"]["non_finite"] == {"non_finite_state": 1}
    assert [e["episode_uid"] for e in episodes] == ["pg-t2-train-000", "pg-t2-train-001", "pg-t2-train-002",
                                                    "pg-t3-train-000-g1"]
    assert json.loads(json.dumps(report)) == report


# ----- What a report checks before it counts -----


def headline(report, cell="train"):
    table = report["cells"][cell]["overall"]
    return table["n"], table["B"]["headline"]["of_all"]


def refused_words(report):
    return [e["refused"] for e in report["episodes"]["refused_episodes"]]


def written_anyway(path, change):
    """Rewrite a record's footer with change(footer), past the validator that write_record runs."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    key = record_format.FOOTER_KEY.encode()
    meta = json.loads(table.schema.metadata[key])
    change(meta)
    pq.write_table(table.replace_schema_metadata({**table.schema.metadata, key: json.dumps(meta).encode()}), path)
    return path


def test_a_failure_with_a_wrong_schedule_does_not_leave_a_rate_of_one(tmp_path):
    good, bad = frozen_rows()[:2]
    paths = [write_rollout(tmp_path, put_down(), block(), good),
             written_anyway(write_rollout(tmp_path, put_down(open_at=None), block(), bad),
                            lambda m: m["task"].update(frames_per_waypoint=[1] * 12))]
    report, _ = score_part(paths)
    assert (refused_words(report), report["status"]) == (["task_block"], "incomplete")
    assert score_records(paths, frozen_dir=FROZEN)[0]["status"] == "refused"


def test_a_second_record_of_a_row_is_refused(tmp_path):
    row = frozen_rows()[0]
    paths = [write_rollout(tmp_path, put_down(open_at=None), block(), row, uid="first-run"),
             write_rollout(tmp_path, put_down(), block(), row, uid="second-run")]
    report, _ = score_part(paths)
    assert (refused_words(report), headline(report), report["status"]) == (["row_twice"], (1, 0.0), "incomplete")
    assert "pg-t2-train-000" in report["episodes"]["refused_episodes"][0]["detail"]


def test_two_records_with_one_episode_uid_are_not_both_counted(tmp_path):
    a, b = frozen_rows()[:2]
    (tmp_path / "other").mkdir()
    paths = [write_rollout(tmp_path, put_down(), block(), a, uid="e_test"),
             write_rollout(tmp_path / "other", put_down(), block(), b, uid="e_test")]
    assert refused_words(score_part(paths)[0]) == ["listing"]


def test_a_run_without_all_rows_of_its_cells_is_refused_and_says_so_when_it_is_let_through(tmp_path):
    path = write_rollout(tmp_path, put_down(), block(), frozen_rows()[0])
    report, _ = score_records([path], frozen_dir=FROZEN)
    assert report["status"] == "refused" and report["partial"] is False
    assert report["run_refusals"] == [
        {"refused": "rows_missing", "detail": "train: 1 of 120 rows"},
        {"refused": "rows_missing", "detail": "ga_s: 0 of 60 rows"},
        {"refused": "rows_missing", "detail": "ga_p: 0 of 60 rows"}]
    report, _ = score_part([path])
    assert (report["status"], report["partial"], report["run_refusals"]) == ("ok", True, [])
    assert (report["cells"]["train"]["overall"]["n"], report["cells"]["train"]["rows_declared"]) == (1, 120)
    assert score_records([], frozen_dir=FROZEN)[0]["status"] == "refused"


def test_a_whole_run_is_counted_and_a_row_too_many_is_not():
    named = {("PG-T2", c, r["row_id"]) for c in ("train", "ga_s", "ga_p") for r in frozen_rows("PG-T2", c)}
    bench = {"checkpoint_sha256": "3" * 64, "track": "standard"}
    assert len(named) == 240 and run_refusals([bench] * 240, named) == []
    for partial in (False, True):
        more = run_refusals([bench], named | {("PG-T2", "ga_s", "pg-t2-ga-s-060")}, partial)
        assert more == [{"refused": "rows_extra", "detail": "ga_s: 61 rows, the cell has 60"}]


@pytest.mark.parametrize(("key", "value", "word"), [("checkpoint_sha256", "8" * 64, "checkpoint"), ("track", "touch", "track")])
def test_records_of_two_policies_are_not_one_run(tmp_path, key, value, word):
    a, b = frozen_rows()[:2]
    paths = [write_rollout(tmp_path, put_down(), block(), a),
             write_rollout(tmp_path, put_down(), block(), b, bench={key: value})]
    report, _ = score_part(paths)
    assert ([r["refused"] for r in report["run_refusals"]], report["status"]) == ([word], "refused")


@pytest.mark.parametrize(("bench", "word"), [
    ({"row_id": "pg-t2-train-999"}, "row_unknown"),
    ({"cell": "ga_s"}, "row_unknown"),
    ({"settled_state_sha256": "5" * 64}, "frozen_row"),
    ({"axis_scale": {"x": 1.0, "y": 1.0, "z": 1.0}}, "frozen_row"),
    ({"scoring_config_hash": "1" * 64}, "scoring_config"),
])
def test_a_record_that_is_not_its_frozen_rows_is_refused(tmp_path, bench, word):
    report, _ = score_part([write_rollout(tmp_path, put_down(), block(), frozen_rows()[0], bench=bench)])
    assert (refused_words(report), report["episodes"]["scored"], report["status"]) == ([word], 0, "incomplete")


def test_a_demonstration_is_not_an_evaluation_row(tmp_path):
    report, _ = score_part([write_rollout(tmp_path, put_down(), block(source="generation"), frozen_rows()[0])])
    assert (refused_words(report), report["cells"]) == (["source"], {})


def test_a_record_the_validator_refuses_is_not_counted(tmp_path):
    path = write_rollout(tmp_path, put_down(), block(), frozen_rows()[0])
    written_anyway(path, lambda m: m["benchmark"].update(checkpoint_sha256="not a hash"))
    report, _ = score_part([path])
    assert refused_words(report) == ["record_check"]
    assert "checkpoint_sha256" in report["episodes"]["refused_episodes"][0]["detail"]


def test_a_rollout_cut_short_is_refused_and_one_that_blew_up_is_a_failure(tmp_path):
    a, b = frozen_rows()[:2]
    paths = [write_rollout(tmp_path, put_down(truncate=500), block(), a),
             write_rollout(tmp_path, put_down(blowup_at=500), block(), b)]
    report, _ = score_part(paths)
    assert (refused_words(report), headline(report)) == (["cut_short"], (1, 0.0))
    assert report["episodes"]["refused_episodes"][0]["detail"] == "the record has 500 of the route's 870 rows"


def test_each_grade_of_a_cell_has_its_own_table(tmp_path):
    rows = frozen_rows("PG-T2", "ga_p")
    first = {g: next(r for r in rows if r["grade"] == g) for g in ("G1", "G2")}
    paths = [write_rollout(tmp_path, put_down(), block(), first["G1"]),
             write_rollout(tmp_path, put_down(open_at=None), block(), first["G2"])]
    report, _ = score_part(paths)
    tables = report["cells"]["ga_p"]["by_grade"]
    assert {g: (t["n"], t["B"]["placed"]["true"]) for g, t in tables.items()} == {"G1": (1, 1), "G2": (1, 0)}


@pytest.mark.parametrize(("k", "m", "expected"), [
    (60, 60, [0.93982814785791, 0.9999999999999998]),
    (0, 60, [0.0, 0.06017185214208986]),
    (9, 16, [0.331785563988119, 0.7690134759450765]),
    (900, 1000, [0.8798480368046516, 0.9170905564069044]),
    (10, 100, [0.0552291370606751, 0.17436566150491345]),
    (16, 16, [0.8063923194655637, 1.0]),
    (0, 21, [0.0, 0.154639018924847]),
])
def test_the_wilson_interval_matches_the_vectors_of_pg_t1_v1(k, m, expected):
    assert wilson_interval(k, m) == expected


def test_no_trial_has_no_interval():
    assert wilson_interval(0, 0) is None
