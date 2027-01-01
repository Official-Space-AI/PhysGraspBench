"""PG-T1 scorer pgb-t1-v1: lifted, held and placed of one record, under criteria B and C.

pgb-t1-v1 is the published pg-t1-v1 (OpenPhysGraspGen 719c209: src/openphysgraspgen/benchmark/pg_t1.py, rules in
docs/benchmark/pg-t1.md) with four changes (1 to 4), what this benchmark's records need
(5 to 7), and no other change of rule or number:

1. It reads format 2.1 records (record_format.py, files read with record_check.read_record); pg-t1-v1 reads 2.0.
2. Its tasks are the two routes of tasks.JUDGE_CARRY_10CM, judged with that judge block's values; pg-t1-v1's tasks
   are the eight of the PhysGraspGen generator, and a name outside the table is refused as `task_block` in both.
3. It has no centre criterion: judge.place_error_tol_m is null or absent, and `off_target` reads the place square
   alone.
4. A record with a row whose `finite` is false fails under B and C: its class is `non_finite` and its `placed` is
   false, so it stays in every denominator, and the report counts it under `non_finite_rows`. pg-t1-v1 leaves it
   undecided.
5. A runner's record (task block source `rollout`) is scored like a generator's (`generation`).
6. A record is refused when it does not have its route's rate and frames per waypoint, when it names a task that runs
   the other route, or when the object's state is not finite on a row whose `finite` is true. pg-t1-v1 takes the
   schedule from the record, so a wrong one could turn a failure into an undecidable record.
7. The jaws open by the command within their stroke (protocol.JAW_WIDTH_RANGE_M): a record holds the command as the
   policy gave it, and one that rises below 0 moves nothing.

The generator's put-back, retry and floor arm `no_vision_pick` belong to tasks that are not routes, so they are not
here, and neither is the exact check E3, which names one of those tasks.
`score_episode` scores a record from its columns and footer, `score_record` reads a record file, and
pgb_t1_report.score_records scores a run.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from . import protocol, record_format, scene, tasks

JUDGE = tasks.JUDGE_CARRY_10CM
SCORER_ID = JUDGE.scorer
CRITERION_ID = JUDGE.criterion_id
ROUTES = JUDGE.routes
TASK_LAYOUT = "pg-t1-task-1"
# PG-T1 re-scores the PG-T2 rollouts of the baselines and policies, so a runner's rollout counts like a generator's demonstration.
SOURCES = ("generation", "rollout")
FORMAT = protocol.RECORD_FORMAT
FORMAT_VERSION = protocol.RECORD_FORMAT_VERSION

# Criterion B is the headline: the judge block's rise, held for its seconds from the crossing.
B_RISE_M = JUDGE.lift_success_m
B_HOLD_S = JUDGE.hold_seconds
C_ID = "agreement-v1"
C_RISE_M = 0.05
C_UNDERSIDE_M = 0.005
C_HOLD_S = 2.0
# A rise this close to a threshold of C reaches it; B has no such tie.
TIE_M = 1.0e-9
SET_DOWN_ROWS = 3
TOUCHDOWN_BAND_M = 0.001
PUSH_FACTOR = 0.5

STOP_REASONS = (None, "dropped", "never_lifted")
FLOOR_ARMS = ("reflection",)
LABELS = record_format.LABELS
STAGES = ("lifted", "held", "placed")
CRITERIA = ("C", "B")
HEADLINE_CRITERION = "B"
CLASSES = ("success", "not_lifted", "dropped", "not_placed", "non_finite", "undecided", "not_decidable")
EXACT_CHECKS = ("E1", "E2", "E4", "E5")

# The trajectory columns the rules read; each is a column of format 2.1.
COLUMNS = (
    "sim_step",
    "finite",
    "object.centroid",
    "object.bbox_min",
    "object.bbox_max",
    "robot.ee_pose",
    "robot.gripper_width_cmd_m",
    "object.n_robot_contacts",
    "robot.phase",
    "robot.waypoint",
    "force.ground_force_mag",
)

PLACE_KEYS = ("place_tol_m", "place_rest_radius_m", "place_max_descent_factor", "place_release_drop_tol_m")
CARRY_KEYS = ("carry_slip_tol_m", "set_down_speed_max_m_s", "grip_force_open_deadband_m")
CARRY_COUNTS = ("open_ramp_frames", "opening_to_end_frames", "rest_window_frames")
JUDGE_KEYS = ("lift_success_m", "approach_height_m", *PLACE_KEYS, *CARRY_KEYS, *CARRY_COUNTS, "place_error_tol_m")

# The values a route's task block must carry: the judge block of tasks.py, under pg-t1-v1's key names.
JUDGE_VALUES = {
    "lift_success_m": JUDGE.lift_success_m,
    "place_tol_m": JUDGE.place_tol_m,
    "place_rest_radius_m": JUDGE.rest_radius_m,
    "place_max_descent_factor": JUDGE.descent_factor,
    "place_release_drop_tol_m": JUDGE.release_drop_m,
    "carry_slip_tol_m": JUDGE.carry_slip_tol_m,
    "set_down_speed_max_m_s": JUDGE.set_down_speed_m_s,
    "grip_force_open_deadband_m": JUDGE.grip_force_open_deadband_m,
    "open_ramp_frames": JUDGE.open_ramp_frames,
    "opening_to_end_frames": JUDGE.opening_to_end_frames,
    "rest_window_frames": JUDGE.rest_window_frames,
}

# The agreement record, as the generator writes it.
AGREEMENT_KEYS = (
    "verdict",
    "reason",
    "rest_z_m",
    "first_up_frame",
    "window_end_frame",
    "min_rise_in_window_m",
    "min_bottom_clearance_in_window_m",
    "peak_rise_m",
    "any_window",
    "rise_at_stop_m",
)
# The put-down record, as the generator writes it, without the two facts that need the object's particles.
PLACE_FACTS = (
    "opening_frame",
    "fully_open_frame",
    "first_touch_frame",
    "carry_realised_m",
    "carry_slip_max_m",
    "dragged_max_m",
    "lowest_point_drop_m",
    "release_tcp_z_m",
    "release_tcp_minus_close_tcp_z_m",
    "fall_after_open_m",
    "set_down_speed_m_s",
    "set_down_bench_force_peak_n",
    "came_down_excess_max_m",
    "push_after_release_m",
    "gripper_contacts_after_open",
    "rest_wander_m",
    "final_centroid_xy",
    "place_error_m",
    "on_target_centroid_20mm",
    "prior_error_m",
    "retreat_drag_m",
    "carried",
    "placed",
    "carried_fail_reasons",
    "fail_reasons",
)
NOT_COMPUTED = ("final_yaw_change_rad", "final_tilt_change_rad")

# Both routes fly the twelve waypoints of the scene's arm path; only the close length differs.
PUT_DOWN = tuple(w.phase for w in scene.WAYPOINTS)


@dataclass(frozen=True)
class Task:
    """What the scorer needs to know about a route."""

    phases: tuple
    hold_s: float
    criterion_id: str
    carry_m: float
    frames: tuple

    @property
    def stages(self) -> tuple:
        return STAGES


# The tasks that run rollouts, by route: PG-T1 only re-scores them.
_ROLLOUTS = {t.route: t for t in (tasks.PG_T2, tasks.PG_T3)}
TASKS = {route: Task(PUT_DOWN, JUDGE.hold_seconds, CRITERION_ID, scene.CARRY_M,
                     _ROLLOUTS[route].scene.arm_path.frames(_ROLLOUTS[route].close_frames)) for route in ROUTES}


class Refused(ValueError):
    """A record the scorer does not score: word names the rule, detail the problem."""

    def __init__(self, word: str, detail: str) -> None:
        super().__init__(f"{word}: {detail}")
        self.word = word
        self.detail = detail


# ----- The task block -----

_MISSING = object()


def _number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _positive(value) -> bool:
    return _number(value) and value > 0


def _count(value, low: int = 1) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= low


def _schedule(value, n_phases: int) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(_count(v) for v in value)
        and (len(value) == 1 or len(value) >= n_phases)
    )


def task_block_problems(block, recorded_fps=None) -> list:
    """Every missing or malformed key of a record's task block; empty when it is valid.

    recorded_fps is the record's rate; criterion.fps is compared with it only when it is given.
    """
    if not isinstance(block, Mapping):
        return ["task: missing, or not a mapping"]
    problems = []

    def get(where, prefix, key, ok, rule, required=True):
        if key not in where:
            if required:
                problems.append(f"{prefix}{key}: missing")
            return _MISSING
        if not ok(where[key]):
            problems.append(f"{prefix}{key}: {rule}, got {where[key]!r}")
            return _MISSING
        return where[key]

    def key(name, ok, rule, **kw):
        return get(block, "", name, ok, rule, **kw)

    key("layout", lambda v: v == TASK_LAYOUT, f"must be {TASK_LAYOUT!r}")
    key("source", lambda v: v in SOURCES, f"must be one of {', '.join(SOURCES)}")
    name = key("name", lambda v: isinstance(v, str) and v in TASKS, f"must be one of {', '.join(TASKS)}")
    task = TASKS.get(name) if isinstance(name, str) else None
    if task is None:
        key("phases", lambda v: isinstance(v, list), "must be a list")
        key("frames_per_waypoint", lambda v: _schedule(v, 1), "must be a list of ints >= 1")
        key("criterion_id", lambda v: v is None or isinstance(v, str), "must be a string or null")
    else:
        key("phases", lambda v: isinstance(v, list) and tuple(v) == task.phases,
            f"must be {list(task.phases)} under {name}")
        key("frames_per_waypoint", lambda v: _schedule(v, len(task.phases)) and tuple(v) == task.frames,
            f"must be {list(task.frames)} under {name}")
        key("criterion_id", lambda v: v == task.criterion_id, f"must be {task.criterion_id!r} under {name}")
    key("stop_reason", lambda v: v in STOP_REASONS, "must be null, 'dropped' or 'never_lifted'")
    arm = key("floor_arm", lambda v: v is None or v in FLOOR_ARMS, "must be null or 'reflection'")

    judge = key("judge", lambda v: isinstance(v, Mapping), "must be a mapping")
    if judge is not _MISSING:

        def typed(k, ok, rule, needed):
            # A key the task does not need may be absent or null, else it has its type.
            check = ok if needed else lambda v: v is None or ok(v)
            return get(judge, "judge.", k, check, rule, needed)

        def number(k, needed=True):
            return typed(k, _positive, "must be a finite number > 0", needed)

        def declared(k, ok):
            # A route is judged with the values of its judge block, so the task block must carry them.
            want = JUDGE_VALUES[k]
            return get(judge, "judge.", k, lambda v: ok(v) and v == want, f"must be {want!r} under {name}")

        lift = number("lift_success_m") if task is None else declared("lift_success_m", _positive)
        get(judge, "judge.", "approach_height_m", lambda v: _positive(v) and (lift is _MISSING or v > lift),
            "must be a finite number above lift_success_m")
        if task is None:
            for k in (*PLACE_KEYS, *CARRY_KEYS):
                number(k, False)
            for k in CARRY_COUNTS:
                typed(k, _count, "must be an int >= 1", False)
            number("place_error_tol_m", False)
        else:
            for k in (*PLACE_KEYS, *CARRY_KEYS):
                declared(k, _positive)
            for k in CARRY_COUNTS:
                declared(k, _count)
            # Change 3: a route has no centre criterion, so the block may not carry a bound for it.
            get(judge, "judge.", "place_error_tol_m", lambda v: v is None, f"must be null or absent under {name}",
                required=False)

    if task is not None:
        target = key("place_target", lambda v: isinstance(v, Mapping), "must be a mapping")
        if target is not _MISSING:
            for k in ("x_m", "y_m"):
                get(target, "place_target.", k, _number, "must be a finite number")
            get(target, "place_target.", "half_extent_m", _positive, "must be > 0")
            for k in ("centre_x_m", "centre_y_m"):
                get(target, "place_target.", k, _number, "must be a finite number", False)

    labels = key("keep_labels", lambda v: v is None or (isinstance(v, list) and bool(v) and all(x in LABELS for x in v)),
                 f"must be null or a list of labels out of {', '.join(LABELS)}")
    lift_kept = key("keep_requires_lift", lambda v: isinstance(v, bool), "must be true or false")
    # The generation run applies its lift condition only together with a label list.
    if lift_kept is True and labels is None:
        problems.append("keep_requires_lift: must be false when keep_labels is null, got True")
    key("stages", lambda v: v is None or (isinstance(v, Mapping) and all(x is None or isinstance(x, bool)
                                                                        for x in v.values())),
        "must be null or a mapping of stage to true, false or null")
    for k in ("agreement", "place"):
        key(k, lambda v: v is None or isinstance(v, Mapping), "must be null or a mapping")
    key("n_retries", lambda v: v is None or _count(v, 0), "must be an int >= 0", required=False)
    if task is not None:
        before_close = set(task.phases[: task.phases.index("close")])
        key("timing_scale", lambda v: v is None or (isinstance(v, Mapping) and all(
            p in before_close and _positive(f) for p, f in v.items())),
            "must be null or map phases before the close to factors > 0", required=False)
    criterion = key("criterion", lambda v: v is None or isinstance(v, Mapping), "must be null or a mapping",
                    required=False)
    if isinstance(criterion, Mapping) and task is not None:
        _criterion_problems(problems, criterion, block, task, judge, arm, recorded_fps)
    return problems


def _criterion_problems(problems, criterion, block, task, judge, arm, recorded_fps) -> None:
    def differs(key, value, against, what):
        if value is not None and value != against:
            problems.append(f"criterion.{key}: {value!r} differs from {what} {against!r}")

    differs("id", criterion.get("id"), block.get("criterion_id"), "criterion_id")
    differs("task", criterion.get("task"), block.get("name"), "name")
    if recorded_fps is not None:
        differs("fps", criterion.get("fps"), recorded_fps, "recorded_fps")
    internal = criterion.get("internal")
    if isinstance(internal, Mapping):
        differs("internal.hold_s", internal.get("hold_s"), task.hold_s, "the task's hold")
        differs("internal.carry_m", internal.get("carry_m"), task.carry_m, "the task's carry")
        if isinstance(judge, Mapping):
            for k, v in judge.items():
                differs(f"internal.{k}", internal.get(k), v, f"judge.{k}")
    placement = criterion.get("placement")
    if isinstance(placement, Mapping) and arm is not _MISSING and placement.get("floor_arm") != arm:
        problems.append(f"criterion.placement.floor_arm: {placement.get('floor_arm')!r} differs from floor_arm {arm!r}")


# ----- One record -----


def _vectors(values, n, order, width, finite=None) -> list:
    array = np.asarray(values, dtype=np.float64).reshape(n, width)[order]
    ok = np.isfinite(array).all(axis=1)
    if finite is not None:
        ok &= finite
    return [tuple(row) if good else None for row, good in zip(array.tolist(), ok.tolist())]


def _scalars(values, n, order) -> list:
    array = np.asarray(values, dtype=np.float64).reshape(n)[order]
    return [v if math.isfinite(v) else None for v in array.tolist()]


def _cell(meta) -> tuple:
    """The PG-T1 cell and row of a record, from its footer's benchmark block; None where it names none."""
    bench = meta.get("benchmark")
    if not isinstance(bench, Mapping):
        return None, None
    source = (bench.get("task_id"), bench.get("cell"))
    cell = next((c.name for c in tasks.PG_T1.cells if c.rows_from == source), None)
    row = bench.get("row_id")
    return cell, row if isinstance(row, str) else None


class Episode:
    """One record as the rules read it.

    Every per-row list has one entry per trajectory row in sim_step order, None where the value is missing or not
    finite; the object's values are None on a row whose finite is false. Build one with read_episode.
    """

    def __init__(self, meta, columns, order) -> None:
        block = meta["task"]
        judge = block["judge"]
        self.uid = meta.get("episode_uid")
        self.object_type = meta.get("object_type")
        self.label = meta.get("label")
        self.cell, self.row_id = _cell(meta)
        self.fps = int(meta["recorded_fps"])
        self.name = block["name"]
        self.task = TASKS[self.name]
        self.phases = self.task.phases
        self.schedule = list(block["frames_per_waypoint"])
        self.stop = block["stop_reason"]
        self.floor_arm = block["floor_arm"]
        self.keep_labels = block["keep_labels"]
        self.keep_requires_lift = block["keep_requires_lift"]
        self.timing_scale = block.get("timing_scale")
        self.n_retries = block.get("n_retries")
        self.stored = {k: block[k] for k in ("stages", "agreement", "place")}
        self.judge = {
            k: (v if k in CARRY_COUNTS else float(v))
            for k, v in judge.items()
            if k in JUDGE_KEYS and v is not None
        }
        target = block["place_target"]
        self.target = {k: float(v) for k, v in target.items() if _number(v)}
        self.n = n = len(order)
        finite = np.asarray(columns["finite"], dtype=bool).reshape(n)[order]
        bad = np.flatnonzero(~finite)
        # Change 4: the first row whose state is not finite makes the record a failure.
        self.non_finite_row = int(bad[0]) if bad.size else None
        self.c = _vectors(columns["object.centroid"], n, order, 3, finite)
        self.bmin = _vectors(columns["object.bbox_min"], n, order, 3, finite)
        self.bmax = _vectors(columns["object.bbox_max"], n, order, 3, finite)
        pose = np.asarray(columns["robot.ee_pose"], dtype=np.float64).reshape(n, 7)
        self.p = _vectors(pose[:, :3], n, order, 3)
        self.q = _vectors(pose[:, 3:], n, order, 4)
        closed, wide = protocol.JAW_WIDTH_RANGE_M
        self.w = [None if w is None else min(max(w, closed), wide)
                  for w in _scalars(columns["robot.gripper_width_cmd_m"], n, order)]
        self.g = _scalars(columns["force.ground_force_mag"], n, order)
        self.k = [int(v) for v in np.asarray(columns["object.n_robot_contacts"]).reshape(n)[order].tolist()]
        self.phase = [str(v) for v in np.asarray(columns["robot.phase"], dtype=object).reshape(n)[order].tolist()]
        self.waypoint = [int(v) for v in np.asarray(columns["robot.waypoint"]).reshape(n)[order].tolist()]
        self.usable = [i for i, c in enumerate(self.c) if c is not None]
        self.n_b = round(B_HOLD_S * self.fps)
        self.h_c = round(C_HOLD_S * self.fps)
        self.h_t = round(self.task.hold_s * self.fps)
        self._complete = {}

    def count(self, waypoint: int) -> int:
        return self.schedule[min(waypoint, len(self.schedule) - 1)]

    def complete(self, phase: str) -> bool:
        """Whether the record holds every row the schedule plans for phase, each with a centroid."""
        if phase not in self._complete:
            rows = [i for i in range(self.n) if self.phase[i] == phase]
            expected = sum(self.count(w) for w, p in enumerate(self.phases) if p == phase)
            usable = sum(1 for i in rows if self.c[i] is not None)
            self._complete[phase] = bool(rows) and usable >= expected
        return self._complete[phase]


def read_episode(columns, meta, listing=None) -> Episode:
    """Check one record against the scorer's acceptance rules and read it.

    columns are its trajectory columns as arrays of shape (rows, ...), meta its footer and listing its entry in the
    run's listing, when it has one. Raises Refused.
    """
    if meta.get("format") != FORMAT or meta.get("format_version") != FORMAT_VERSION:
        raise Refused("format", f"the record is {meta.get('format')!r} {meta.get('format_version')!r}, "
                                f"not {FORMAT!r} {FORMAT_VERSION!r}")
    if listing is not None and (meta.get("episode_uid") != listing.get("episode_uid")
                                or meta.get("object_type") != listing.get("object_type")):
        raise Refused("listing", f"the file holds episode {meta.get('episode_uid')!r} of {meta.get('object_type')!r}, "
                                 f"the listing names {listing.get('episode_uid')!r} of {listing.get('object_type')!r}")
    label = meta.get("label")
    if not (isinstance(label, str) and label in LABELS):
        raise Refused("label", f"label must be one of {', '.join(LABELS)}, got {label!r}")
    fps = meta.get("recorded_fps")
    if not _count(fps) or fps != protocol.SIM_FPS:
        raise Refused("recorded_fps", f"recorded_fps must be {protocol.SIM_FPS}, got {fps!r}")
    missing = [c for c in COLUMNS if c not in columns]
    if missing:
        raise Refused("columns", f"the trajectory lacks {', '.join(missing)}")
    steps = np.asarray(columns["sim_step"]).reshape(-1)
    n = len(steps)
    order = np.argsort(steps, kind="stable")
    if n == 0 or not np.array_equal(steps[order], np.arange(1, n + 1)):
        raise Refused("rows", "the trajectory rows must be sim_step 1, 2, ..., n")
    listed = None if listing is None else listing.get("n_steps")
    if meta.get("n_steps") != n or (listing is not None and listed != n):
        raise Refused("n_steps", f"the trajectory has {n} rows, its footer says {meta.get('n_steps')!r}"
                                 + ("" if listing is None else f" and the listing {listed!r}"))
    if meta.get("source_n_frames") != n:
        raise Refused("trajectory_cut", f"the trajectory has {n} rows, the runner recorded "
                                        f"{meta.get('source_n_frames')!r}")
    problems = task_block_problems(meta.get("task"), fps)
    if problems:
        raise Refused("task_block", "; ".join(problems))
    route, bench = meta["task"]["name"], meta.get("benchmark")
    task_id = bench.get("task_id") if isinstance(bench, Mapping) else None
    if task_id is not None and task_id != _ROLLOUTS[route].id:
        raise Refused("task", f"the record names task {task_id!r}, and {route} is the route of {_ROLLOUTS[route].id}")
    try:
        episode = Episode(meta, columns, order)
    except (TypeError, ValueError) as exc:
        raise Refused("columns", str(exc)) from exc
    finite = np.asarray(columns["finite"], dtype=bool).reshape(n)
    for name in ("object.centroid", "object.bbox_min", "object.bbox_max"):
        lost = np.flatnonzero(finite & ~np.isfinite(np.asarray(columns[name], dtype=np.float64).reshape(n, 3)).all(axis=1))
        if lost.size:
            raise Refused("values", f"{name} is not finite on {lost.size} rows whose `finite` is true, the first at "
                                    f"sim_step {int(steps[lost[0]])}")
    for i, (w, p) in enumerate(zip(episode.waypoint, episode.phase)):
        if not (0 <= w < len(episode.phases) and episode.phases[w] == p):
            raise Refused("phase_row", f"row {i} flies waypoint {w} in phase {p!r}, the plan does not")
    return episode


# ----- Criterion B -----


def held_from_crossing(episode, threshold_m, hold_rows) -> tuple:
    """(held, crossing): every finite row from the first crossing c to c + hold_rows."""
    rows = [(i, episode.c[i][2]) for i in episode.usable]
    if not rows:
        return None, None
    rest = rows[0][1]
    crossing = next((i for i, z in rows if z - rest >= threshold_m), None)
    if crossing is None:
        return None, None
    end = crossing + hold_rows
    if rows[-1][0] < end:
        return (False if episode.stop == "dropped" else None), crossing
    return all(z - rest >= threshold_m for i, z in rows if crossing <= i <= end), crossing


# ----- Criterion C, an auxiliary column -----


def agreement(episode) -> dict:
    """The C verdict with its reason and facts, as the generator records them."""
    record = dict.fromkeys(AGREEMENT_KEYS)
    record["any_window"] = False
    rows = [(i, c[2], b[2]) for i, (c, b) in enumerate(zip(episode.c, episode.bmin)) if c is not None and b is not None]
    if not rows:
        record["reason"] = "incomplete"
        return record
    rest_z, rest_bottom = rows[0][1], rows[0][2]
    record["rest_z_m"] = rest_z

    def rises(z):
        return (z - rest_z) + TIE_M >= C_RISE_M

    def clears(bottom):
        return (bottom - rest_bottom) + TIE_M >= C_UNDERSIDE_M

    record["peak_rise_m"] = max(z - rest_z for _, z, _ in rows)
    hold = episode.h_c
    run, previous = 0, None
    for i, z, bottom in rows:
        up = rises(z) and clears(bottom)
        run = (run + 1 if previous is not None and i == previous + 1 else 1) if up else 0
        previous = i if up else None
        if run >= hold:
            record["any_window"] = True
            break
    k = next((i for i, z, bottom in rows if rises(z) and clears(bottom)), None)
    if k is None:
        if episode.stop == "never_lifted":
            record.update(verdict=False, reason="stopped_never_lifted")
        elif episode.stop == "dropped":
            record.update(verdict=False, reason="stopped_dropped")
        elif episode.complete("lift"):
            record.update(verdict=False, reason="never_crossed")
        else:
            record["reason"] = "incomplete"
        return record
    end = k + hold - 1
    inside = [(z, bottom) for i, z, bottom in rows if k <= i <= end]
    record.update(
        first_up_frame=k,
        window_end_frame=end,
        min_rise_in_window_m=min(z - rest_z for z, _ in inside),
        min_bottom_clearance_in_window_m=min(b - rest_bottom for _, b in inside),
    )
    if any(not rises(z) for z, _ in inside):
        record.update(verdict=False, reason="dipped_in_window")
    elif any(not clears(b) for _, b in inside):
        record.update(verdict=False, reason="still_supported")
    elif rows[-1][0] >= end:
        record["verdict"] = True
    elif episode.stop == "dropped":
        record.update(verdict=False, reason="stopped_dropped_in_window", rise_at_stop_m=rows[-1][1] - rest_z)
    else:
        record["reason"] = "window_truncated"
    return record


# ----- Placed -----


def opening(episode, crossing, hold_rows):
    """The first row of the first run of open_ramp_frames rows whose commanded width is above the widest of the
    held window plus the deadband."""
    held = [w for w in episode.w[crossing: crossing + hold_rows + 1] if w is not None]
    if not held:
        return None
    line = max(held) + episode.judge["grip_force_open_deadband_m"]
    ramp = episode.judge["open_ramp_frames"]
    run = 0
    for i in range(crossing + 1, episode.n):
        w = episode.w[i]
        run = run + 1 if w is not None and w > line else 0
        if run >= ramp:
            return i - ramp + 1
    return None


def _in_the_jaws(quat, offset) -> tuple:
    """An offset from the tool point, read in the reached tool frame as its component along the jaw axis (the
    tool's y) and its distance from that axis."""
    vx, vy, vz = offset
    if quat is not None:
        x, y, z, w = quat
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if math.isfinite(norm) and norm != 0.0:
            x, y, z, w = -x / norm, -y / norm, -z / norm, w / norm
            tx = 2.0 * (y * vz - z * vy)
            ty = 2.0 * (z * vx - x * vz)
            tz = 2.0 * (x * vy - y * vx)
            vx, vy, vz = (
                vx + w * tx + (y * tz - z * ty),
                vy + w * ty + (z * tx - x * tz),
                vz + w * tz + (x * ty - y * tx),
            )
    return vy, math.hypot(vx, vz)


def put_down(episode) -> dict:
    """The put-down of a route: carried, placed, why either is None, and the facts of the generator's put-down
    record."""
    ep, judge = episode, episode.judge
    facts = dict.fromkeys(PLACE_FACTS)
    facts["carried_fail_reasons"], facts["fail_reasons"] = [], []
    out = {"carried": None, "placed": None, "why": None, "facts": facts}
    hold = ep.h_t
    held, crossing = held_from_crossing(ep, judge["lift_success_m"], hold)
    if held is not True or crossing is None:
        out["why"] = (
            "internal_lift_not_met"
            if crossing is None
            else "internal_hold_truncated"
            if held is None
            else "internal_hold_not_met"
        )
        return out
    first = ep.usable[0]
    rest = ep.c[first]
    rest_bottom = None if ep.bmin[first] is None else ep.bmin[first][2]
    target = ep.target
    o = opening(ep, crossing, hold)
    ramp = judge["open_ramp_frames"]
    facts["opening_frame"] = o
    facts["fully_open_frame"] = None if o is None else o + ramp
    tx, ty = target["x_m"], target["y_m"]
    facts["carry_realised_m"] = math.hypot(tx - rest[0], ty - rest[1])
    if "centre_x_m" in target and "centre_y_m" in target:
        gx = 2.0 * target["centre_x_m"] - rest[0]
        gy = 2.0 * target["centre_y_m"] - rest[1]
        facts["prior_error_m"] = math.hypot(tx - gx, ty - gy)

    def clearance(i):
        bottom = ep.bmin[i] if 0 <= i < ep.n else None
        return None if bottom is None or rest_bottom is None else bottom[2] - rest_bottom

    def c(i):
        return ep.c[i] if 0 <= i < ep.n else None

    def p(i):
        return ep.p[i] if 0 <= i < ep.n else None

    dropped = ep.stop == "dropped"
    window = [i for i in range(crossing, ep.n if o is None else o) if ep.c[i] is not None]
    judgeable = dropped or (ep.complete("carry") and (o is not None or ep.complete("place")))
    offsets = [
        (i, _in_the_jaws(ep.q[i], (ep.c[i][0] - t[0], ep.c[i][1] - t[1], ep.c[i][2] - t[2])))
        for i in window
        if (t := ep.p[i]) is not None
    ]
    if not judgeable or not offsets:
        out["why"] = "carry_not_judgeable"
        return out
    reasons = []
    if dropped and o is None:
        reasons.append("dropped_in_carry")
    ref = offsets[0][1]
    facts["carry_slip_max_m"] = max(math.dist(v, ref) for _, v in offsets)
    if facts["carry_slip_max_m"] > judge["carry_slip_tol_m"]:
        reasons.append("slipped_in_jaws")
    anchor = ep.c[o] if o is not None else ep.c[window[-1]]
    if anchor is not None:
        low = [i for i in window if (h := clearance(i)) is not None and h < judge["place_release_drop_tol_m"]]
        facts["dragged_max_m"] = max(
            (math.hypot(ep.c[i][0] - anchor[0], ep.c[i][1] - anchor[1]) for i in low), default=0.0
        )
        if facts["dragged_max_m"] > judge["place_tol_m"]:
            reasons.append("dragged")
    facts["carried_fail_reasons"] = reasons
    carried = not reasons
    facts["carried"] = out["carried"] = carried

    def tcp_over_bottom(i):
        return None if ep.p[i] is None or ep.bmin[i] is None else ep.p[i][2] - ep.bmin[i][2]

    close = [i for i, phase in enumerate(ep.phase) if phase == "close"]
    carry = [i for i, phase in enumerate(ep.phase) if phase == "carry"]
    if close and carry:
        a, b = tcp_over_bottom(close[-1]), tcp_over_bottom(carry[-1])
        if a is not None and b is not None:
            facts["lowest_point_drop_m"] = b - a
    if o is not None and close and ep.p[o] is not None and ep.p[close[-1]] is not None:
        facts["release_tcp_minus_close_tcp_z_m"] = ep.p[o][2] - ep.p[close[-1]][2]
    if o is not None and ep.p[o] is not None:
        facts["release_tcp_z_m"] = ep.p[o][2]
    if not carried:
        return out
    if not (ep.complete("place") and ep.complete("retreat")):
        out["why"] = "put_down_incomplete"
        return out
    # The judged span runs opening_to_end_frames rows from the opening and is cut at the record's end.
    span_end = None if o is None else min(o + judge["opening_to_end_frames"], ep.n)
    last = ep.n if span_end is None else span_end
    rest_rows = range(0) if span_end is None else range(max(0, span_end - judge["rest_window_frames"]), last)
    final_index = next(
        (i for i in range(last - 1, -1, -1)
         if ep.c[i] is not None and ep.bmin[i] is not None and ep.bmax[i] is not None),
        None,
    )
    if final_index is None:
        out["why"] = "no_final_frame"
        return out
    final = ep.c[final_index]
    half = target["half_extent_m"]
    facts["final_centroid_xy"] = [final[0], final[1]]
    # The distance from the square's centre is a recorded fact only: pgb-t1-v1 has no centre criterion (change 3).
    facts["place_error_m"] = math.hypot(final[0] - tx, final[1] - ty)
    facts["on_target_centroid_20mm"] = bool(facts["place_error_m"] <= judge["place_tol_m"])
    if o is None:
        facts["fail_reasons"] = ["never_opened"]
        facts["placed"] = out["placed"] = False
        return out
    failed = []
    lo, hi = ep.bmin[final_index], ep.bmax[final_index]
    on_mat = lo[0] >= tx - half and hi[0] <= tx + half and lo[1] >= ty - half and hi[1] <= ty + half
    if not on_mat:
        failed.append("off_target")
    fully = o + ramp
    excess = None
    for i in range(crossing, fully - SET_DOWN_ROWS + 1):
        j = i + SET_DOWN_ROWS
        ci, cj, pi, pj = c(i), c(j), p(i), p(j)
        if ci is None or cj is None or pi is None or pj is None:
            continue
        e = (ci[2] - cj[2]) - judge["place_max_descent_factor"] * max(pi[2] - pj[2], 0.0)
        excess = e if excess is None else max(excess, e)
    facts["came_down_excess_max_m"] = excess
    if excess is not None and excess > judge["place_release_drop_tol_m"]:
        failed.append("came_down_fast")
    touch = next(
        (i for i in range(crossing + 1, ep.n)
         if (h := clearance(i)) is not None and h <= TOUCHDOWN_BAND_M and ep.c[i] is not None),
        None,
    )
    facts["first_touch_frame"] = touch
    if touch is not None and c(touch - SET_DOWN_ROWS) is not None:
        speed = (c(touch - SET_DOWN_ROWS)[2] - ep.c[touch][2]) / (SET_DOWN_ROWS / ep.fps)
        facts["set_down_speed_m_s"] = speed
        if speed > judge["set_down_speed_max_m_s"]:
            failed.append("set_down_too_fast")
    at_open = ep.c[o]
    if at_open is None:
        out["why"] = "no_centroid_at_opening"
        return out
    facts["fall_after_open_m"] = at_open[2] - final[2]
    if facts["fall_after_open_m"] > judge["place_release_drop_tol_m"]:
        failed.append("fell_on_release")
    facts["push_after_release_m"] = math.hypot(final[0] - at_open[0], final[1] - at_open[1])
    if facts["push_after_release_m"] > PUSH_FACTOR * judge["place_tol_m"]:
        failed.append("pushed_after_release")
    if (at_full := c(fully)) is not None:
        facts["retreat_drag_m"] = math.hypot(final[0] - at_full[0], final[1] - at_full[1])
    after = range(fully + 1, last)
    facts["gripper_contacts_after_open"] = sum(1 for i in after if ep.k[i] > 0)
    if len(after) == 0 or facts["gripper_contacts_after_open"] > 0:
        failed.append("still_touching")
    rested = [ep.c[i] for i in rest_rows if ep.c[i] is not None]
    if not rested:
        out["why"] = "empty_rest_window"
        return out
    facts["rest_wander_m"] = max(math.dist(x, rested[-1]) for x in rested)
    if facts["rest_wander_m"] > judge["place_rest_radius_m"]:
        failed.append("not_at_rest")
    peaks = [g for g in ep.g[crossing: fully + 1] if g is not None]
    facts["set_down_bench_force_peak_n"] = max(peaks) if peaks else None
    facts["fail_reasons"] = failed
    facts["placed"] = out["placed"] = not failed
    return out


def placed_task(episode) -> dict:
    """The route's own placement verdict."""
    down = put_down(episode)
    facts = down["facts"]
    if down["carried"] is False:
        verdict, reasons = False, facts["carried_fail_reasons"]
    elif down["carried"] is True:
        verdict, reasons = down["placed"], facts["fail_reasons"]
    else:
        verdict, reasons = None, []
    return {
        "rule": "put-down",
        "verdict": verdict,
        "reasons": list(reasons),
        "why": down["why"],
        "carried": down["carried"],
        "placed": down["placed"],
        "facts": facts,
    }


# ----- One record's outcome -----


def decidable(episode) -> dict:
    """Whether each criterion's held window, opened at the end of the lift, ends inside the planned recording."""
    phases = episode.phases
    before = sum(episode.count(w) for w in range(phases.index("hold")))
    total = sum(episode.count(w) for w in range(len(phases)))
    return {"C": before + episode.h_c - 1 <= total, "B": before + episode.n_b <= total}


def failure_class(stages, verdicts, stop, is_decidable) -> str:
    lifted = verdicts["lifted"]
    if "held" in stages and is_decidable is False:
        if lifted is False:
            return "not_lifted"
        return "undecided" if lifted is None else "not_decidable"
    if all(verdicts[s] is True for s in stages):
        return "success"
    if lifted is False:
        return "not_lifted"
    held, last = verdicts.get("held"), verdicts[stages[-1]]
    if lifted is True and (held is False or (stop == "dropped" and last is not True)):
        return "dropped"
    if "placed" in stages and held is True and verdicts["placed"] is False:
        return "not_placed"
    return "undecided"


def _reasons(kind, criterion, verdicts, stop, agreement_reason, placed) -> list:
    on_c = criterion == "C"
    if kind == "not_lifted":
        return [agreement_reason if on_c else "no_crossing"]
    if kind == "dropped":
        if stop == "dropped":
            return ["stopped_dropped"]
        return [agreement_reason if on_c else "below_threshold_in_window"]
    if kind == "not_placed":
        return list(dict.fromkeys(placed["reasons"]))
    if kind == "not_decidable":
        return ["window_longer_than_recording"]
    if kind == "undecided":
        if verdicts["lifted"] is None:
            return [agreement_reason if on_c else "no_usable_rows"]
        if verdicts.get("held") is None:
            return [agreement_reason if on_c else "window_truncated"]
        return [placed["why"]]
    return []


def judge_episode(episode) -> dict:
    """Every verdict, class and fact the scorer records for one record."""
    ep, task = episode, episode.task
    stages = task.stages
    record_c = agreement(ep)
    up = record_c["first_up_frame"] is not None
    held_b, crossing = held_from_crossing(ep, B_RISE_M, ep.n_b)
    raw = {
        "C": (True if up else record_c["verdict"], record_c["verdict"] if up else None),
        "B": (None if not ep.usable else crossing is not None, held_b if crossing is not None else None),
    }
    placed = placed_task(ep)
    windows = decidable(ep)
    out = {
        "episode_uid": ep.uid,
        "object_type": ep.object_type,
        "cell": ep.cell,
        "row_id": ep.row_id,
        "task": ep.name,
        "label": ep.label,
        "n_steps": ep.n,
        "stop_reason": ep.stop,
        "non_finite_row": ep.non_finite_row,
        "floor_arm": ep.floor_arm,
        "keep_labels": ep.keep_labels,
        "keep_requires_lift": ep.keep_requires_lift,
        "timing_scale": ep.timing_scale,
        "n_retries": ep.n_retries,
        "stages": list(stages),
        "decidable": windows,
    }
    for x in CRITERIA:
        lifted, held = raw[x]
        verdicts = {"lifted": lifted, "held": held, "placed": placed["verdict"] if held is True else None}
        if ep.non_finite_row is not None:
            # Change 4: a record that went non-finite fails and stays in the denominator; pg-t1-v1 left it undecided.
            verdicts["placed"] = False
            kind, reasons = "non_finite", ["non_finite_state"]
        else:
            kind = failure_class(stages, verdicts, ep.stop, windows[x])
            reasons = _reasons(kind, x, verdicts, ep.stop, record_c["reason"], placed)
        cell = dict(verdicts)
        cell["class"] = kind
        cell["reasons"] = reasons
        if x == "C":
            cell["agreement"] = record_c
        else:
            cell["crossing"] = crossing
            cell["window_end"] = None if crossing is None else crossing + ep.n_b
        out[x] = cell
    out["placed_task"] = placed
    out["check"] = check_episode(ep, record_c, raw["B"][0], raw["B"][1], crossing, placed)
    return out


def score_episode(columns, meta, listing=None) -> dict:
    """The scorer's record of one record (raises Refused); see read_episode."""
    return judge_episode(read_episode(columns, meta, listing))


def record_columns(table) -> dict:
    """The columns the rules read from a format 2.1 table, as arrays of shape (rows, ...)."""
    import pyarrow as pa

    out = {}
    n = len(table)
    for name in COLUMNS:
        if name not in table.schema.names:
            continue
        col = table.column(name).combine_chunks()
        if pa.types.is_fixed_size_list(col.type):
            out[name] = np.asarray(col.flatten().to_numpy(zero_copy_only=False)).reshape(n, -1)
        elif pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            out[name] = np.array(col.to_pylist(), dtype=object)
        else:
            out[name] = np.asarray(col.to_numpy(zero_copy_only=False))
    return out


def score_record(path, listing=None) -> dict:
    """Read a format 2.1 record file with record_check.read_record and score it (raises Refused)."""
    from . import record_check

    try:
        table, footer = record_check.read_record(path)
    except ValueError as exc:
        raise Refused("unreadable", f"{path}: {exc}") from exc
    return score_episode(record_columns(table), footer, listing)


# ----- The check against the verdicts the record's task block carries -----


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _record_differences(name, stored, scored, skip: Sequence = ()) -> list:
    out = [f"{name}.{k}: missing" for k in scored if k not in stored and k not in skip]
    for k, v in stored.items():
        if k in skip:
            continue
        if k not in scored:
            out.append(f"{name}.{k}: not a key of the record")
        elif not _same(v, scored[k]):
            out.append(f"{name}.{k}: stored {v!r}, scored {scored[k]!r}")
    return out


def _explain(episode, stage, stored, scored, crossing):
    """The one reason a stored stage verdict may differ from the scorer's, or None."""
    if stage == "lifted":
        if stored is None:
            return "lift_not_reached"
        if stored is False and scored is True:
            lift = [i for i in range(episode.n) if episode.phase[i] == "lift"]
            if lift and crossing > lift[-1]:
                return "crossing_after_lift_phase"
            return "below_threshold_at_lift_end"
        return None
    if stage == "held":
        return "held_not_judged_by_generator" if stored is None else None
    return "generator_gate" if stored is None else None


def check_episode(episode, agreement_record, lifted_b, held_b, crossing, placed) -> dict:
    """Compare the scorer's verdicts with the ones the record's task block carries.

    exact holds the exact checks that apply, explained the stored stage verdicts that differ for a known reason, and
    failures what an exact check or an unexplained difference found.
    """
    ep = episode
    stages, record, place = (ep.stored[k] for k in ("stages", "agreement", "place"))
    out = {"exact": {}, "matched": [], "explained": {}, "unavailable": [], "failures": []}
    if stages is None:
        out["unavailable"].append("stages")
    if record is None:
        out["unavailable"].append("agreement")
    if place is None:
        out["unavailable"].append("place")
    stages = stages or {}

    def exact(check, problems):
        out["exact"][check] = not problems
        out["failures"] += [f"{check} {p}" for p in problems]

    if record is not None or "agreement" in stages:
        problems = []
        if record is not None:
            problems += _record_differences("agreement", record, agreement_record)
        if "agreement" in stages and not _same(stages["agreement"], agreement_record["verdict"]):
            problems.append(f"stages.agreement: stored {stages['agreement']!r}, scored {agreement_record['verdict']!r}")
        exact("E1", problems)
    if stages.get("lifted") is True:
        exact("E2", [] if lifted_b is True else [f"stages.lifted: stored True, B {lifted_b!r}"])
    if place is not None:
        scored = placed["facts"] if placed["facts"] is not None else {}
        exact("E4", _record_differences("place", place, scored, (*NOT_COMPUTED, "carried", "placed")))
    e5 = stages.get("held") is True
    if e5:
        problems = [
            f"stages.{k}: stored {stages.get(k)!r}, scored {placed[k]!r}"
            for k in ("carried", "placed")
            if not _same(stages.get(k), placed[k])
        ]
        exact("E5", problems)

    compared = []
    if "lifted" in stages and stages["lifted"] is not True:
        compared.append(("lifted", stages["lifted"], lifted_b))
    if "held" in stages:
        compared.append(("held", stages["held"], held_b))
    if not e5:
        compared += [(k, stages[k], placed[k]) for k in ("carried", "placed") if k in stages]
    for stage, stored, scored in compared:
        if stored is scored:
            out["matched"].append(stage)
            continue
        code = _explain(ep, stage, stored, scored, crossing)
        if code is None:
            out["failures"].append(f"stages.{stage}: stored {stored!r}, scored {scored!r}, "
                                   "a difference no rule explains")
        else:
            out["explained"][stage] = code
    return out
