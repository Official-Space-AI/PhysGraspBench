"""PG-T2 scorer pgb-t2-v1: the Force-Limit-Compliant Grasp verdict of one record.

PG-T2 is PG-T1 with two force conditions, scored on the same records, so the motion verdict is the
pgb-t1-v1 verdict of the record under criterion B, and this module adds the force verdict and the hold floor. The limit of a
row is the limit of its grade in the limits file times the row's `given_share` (0.5 in the cell train_half, else 1), the number
the policy was given:

* Scored force: F_jaw(k) = max(F_L(k), F_R(k)) from force.jaw_normal_substeps_n, read at every substep (0-44).
* Force window: from the first substep where either pad reads F_j > PAD_CONTACT_THRESHOLD_N through the substep
  before the jaw setpoint first moves outward, looked for from the start of the second place waypoint. An inward move
  after that reopens the window and the next outward move closes it again. Never opened: to the record's end (0-46).
* Pad balance (0-45): a substep is not valid when
  |F_L - F_R| > M |a| + PAD_BALANCE_SLACK_N + mu N_support + sqrt(1 + mu^2) N_other,
  with M the row's mass, |a| the centroid acceleration, mu the card's friction (it is on every shape, protocol
  FRICTION_SOURCE), N_support the normal force of the static support shapes and N_other that of every other non-pad
  contact, both from contact.non_pad. Without non-pad contact this is the pads-only rule.
* force_ok: F_jaw <= the row's limit at every valid substep of the window. A crossing on a valid substep fails.
  Crossings on substeps that are not valid only make the episode "force not valid", reported with the count (3-7).
* F_hold (hold_force): the median of F_jaw over the valid substeps of the hold waypoint. The band passes when
  F_hold >= 0.6 x the row's limit; its upper bound is force_ok over the whole force window. A hold under the floor on its valid
  substeps fails. A hold that would fail only on substeps that are not valid, because it passes on the valid ones but not over
  every hold substep, or has no valid substep, is force not valid, as a crossing on substeps that are not valid is.
* Force and hold are judged on the force-scored cells (Train, Train at half the limit, GA-P) when the grade's limit role is not
  force-only; elsewhere the verdict is the motion verdict and the force is recorded against the limit (0-18, 1-2).

A record is refused (pgb_t1.Refused) when record_check finds a problem, when pgb-t1-v1 refuses it, when it is not a
PG-T2 carry record, when its scoring configuration is not the protocol's, when it differs from its frozen row, when
its rollout signature is not the release's, or when a policy that reads limit_n was given another limit than the
scoring limits file gives.
`score_episode` scores a record read with record_check.read_record; pgb_t2_report scores a run.
"""

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from . import limits, pgb_t1, protocol, record_check, scene, tasks
from .pgb_t1 import Refused

TASK = tasks.PG_T2
SCORER_ID = "pgb-t2-v1"
ROUTE = TASK.route
CRITERION = pgb_t1.HEADLINE_CRITERION
CELLS = {c.name: c for c in TASK.cells}
HOLD = TASK.hold_force

# The support: the cell's static shapes that collide with the object, named as the runner names their contact
# groups in contact.non_pad (runner/plate_cell.py): the plate (floor cylinder and rim boxes, one group),
# the table and the photo box floor. Design 0-45 (2) bounds them by friction, mu N_support. A static shape with
# any other name is bounded like a robot link, sqrt(1 + mu^2) N, and the record gets a note.
SUPPORT_LINKS = ("plate", *(f.name for f in scene.LAYOUT.fixtures if f.collides_with == "object"))

# Waypoint indices of the route (scene.WAYPOINTS, as pgb-t1-v1 reads them).
_PHASES = pgb_t1.PUT_DOWN
WP_LIFT = _PHASES.index("lift")
WP_HOLD = _PHASES.index("hold")
WP_PLACE_1, WP_PLACE_2 = [i for i, p in enumerate(_PHASES) if p == "place"][:2]

# Verdicts, force statuses and failure classes (tasks.PG_T2 contract failure_classes, plus non_finite and the two
# pgb-t1-v1 classes that leave placed undecided).
SUCCESS, FAIL, FORCE_NOT_VALID = "success", "fail", "force_not_valid"
FORCE_OK, OVER_LIMIT, NOT_VALID, NO_CONTACT, NOT_SCORED = "ok", "over_limit", "not_valid", "no_contact", "not_scored"
NON_FINITE = "non_finite"
NEVER_CONTACTED = "never_contacted"
OVER_LIMIT_BEFORE_LIFT = "over_limit_before_lift"
NOT_LIFTED = "not_lifted"
DROPPED = "dropped"
OVER_LIMIT_AFTER_LIFT = "over_limit_after_lift"
HOLD_BELOW_BAND = "hold_below_band"
NOT_PLACED = "not_placed"
UNDECIDED_CLASSES = ("undecided", "not_decidable")
# Band statuses, beside NOT_VALID and NOT_SCORED.
IN_BAND, BELOW_BAND, NO_HOLD = "in_band", "below_band", "no_hold"

ROW_HASH_KEYS = ("settled_state_sha256", "arm_plan_sha256", "mesh_sha256", "rest_mesh_sha256")
# Frozen-row fields the scorer reads (tasks.ROW_FIELDS).
ROW_KEYS = ("row_id", "species", "grade", "card_id", "card_sha256", "mass_kg", "mu", "start_width_m", "axis_scale",
            *ROW_HASH_KEYS)
# The logged setpoint may differ from the replayed speed cap by this much before the record gets a note. A setpoint
# logged a step early or late is off by up to the cap's 1.67 mm per step wherever the jaws move. The runner clips
# commands to the URDF open width, 0.128535 m (runner/gripper.py WIDTH_OPEN_M), and the replay to the protocol's
# 0.1285 m, so a command at full open differs by 0.035 mm; the tolerance sits above that and well below one step.
SETPOINT_CHECK_TOL_M = 1.0e-4


@dataclass(frozen=True)
class Constants:
    """Every number and word the verdict reads. They are in the scoring signature (judge_constants), together with
    the limit-role constants that limits.role reads to decide which rows get a force verdict."""

    substeps: int = protocol.SUBSTEPS
    fps: int = protocol.SIM_FPS
    contact_threshold_n: float = protocol.PAD_CONTACT_THRESHOLD_N
    balance_slack_n: float = protocol.PAD_BALANCE_SLACK_N
    setpoint_move_m: float = protocol.SETPOINT_MOVE_M
    liftoff_zero_substeps: int = protocol.LIFTOFF_ZERO_SUBSTEPS
    transient_allowances_s: tuple = protocol.TRANSIENT_ALLOWANCES_S
    support_links: tuple = SUPPORT_LINKS
    force_not_valid_counting: str = protocol.FORCE_NOT_VALID_COUNTING
    hold_band: tuple = HOLD.band

    @property
    def dt(self) -> float:
        return 1.0 / (self.fps * self.substeps)


DEFAULT = Constants()


def judge_constants(constants: Constants = DEFAULT) -> dict:
    """The judge_constants part of the scoring signature (signature.SCORING_PARTS)."""
    return {
        **{k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(constants).items()},
        "force_window": "first pad contact through the substep before the first outward setpoint move from the start "
                        "of the second place waypoint; an inward move after that reopens it",
        "scored_force": protocol.SCORED_FORCE,
        "row_limit": "the scoring limit of the row's grade x the row's given_share",
        "hold_force": HOLD.definition + "; under the floor fails; force not valid when it passes on the valid "
                                        "substeps but not over every hold substep, or no hold substep is valid",
        "motion": {"scorer": pgb_t1.SCORER_ID, "criterion_id": pgb_t1.CRITERION_ID, "criterion": CRITERION},
        # limits.role makes a limit force-only below this ratio, which decides whether a row gets a force verdict.
        "limit_roles": {"status_roles": dict(limits.STATUS_ROLES), "min_hold_force_n": protocol.MIN_HOLD_FORCE_N,
                        "limit_to_hold_min_ratio": protocol.LIMIT_TO_HOLD_MIN_RATIO},
    }


# ----- Inputs -----


@dataclass
class EpisodeForces:
    """Per-substep arrays of one episode (n substeps).

    f_jaw (n, 2) is F_L, F_R in N, setpoint_m the jaw setpoint, accel_mps2 the centroid acceleration magnitude,
    support_n and other_n the summed non-pad normal forces, split as in the module text.
    """

    f_jaw: np.ndarray
    setpoint_m: np.ndarray
    accel_mps2: np.ndarray
    support_n: np.ndarray
    other_n: np.ndarray
    mass_kg: float
    mu: float

    def __post_init__(self):
        self.f_jaw = np.asarray(self.f_jaw, dtype=float).reshape(-1, 2)
        n = len(self.f_jaw)
        for name in ("setpoint_m", "accel_mps2", "support_n", "other_n"):
            v = np.asarray(getattr(self, name), dtype=float).reshape(-1)
            if len(v) != n:
                raise ValueError(f"{name} has {len(v)} substeps, f_jaw has {n}")
            setattr(self, name, v)

    @property
    def n(self) -> int:
        return len(self.f_jaw)


@dataclass(frozen=True)
class Marks:
    """Substep indices of the waypoints the rules read; None when the record ends before the waypoint."""

    lift_start: Optional[int]
    hold: Optional[tuple]  # [start, end)
    place1_start: Optional[int]
    place2_start: Optional[int]


@dataclass(frozen=True)
class Motion:
    """The pgb-t1-v1 verdict of the record under criterion B."""

    lifted: bool
    held: bool
    placed: bool
    crossing_row: Optional[int]
    t1_class: str
    t1_reasons: tuple = ()

    @classmethod
    def from_pgb_t1(cls, record: dict) -> "Motion":
        b = record[CRITERION]
        return cls(b["lifted"] is True, b["held"] is True, b["placed"] is True, b.get("crossing"), b["class"],
                   tuple(b.get("reasons") or ()))


# ----- Rules -----


@dataclass
class Window:
    mask: np.ndarray
    start: Optional[int]
    first_end: Optional[int]
    reopen_count: int = 0
    closed_spans: list = field(default_factory=list)


def force_window(f_jaw, setpoint_m, place2_start, constants: Constants = DEFAULT) -> Window:
    """The force window with its reopen guard."""
    f = np.asarray(f_jaw, dtype=float)
    sp = np.asarray(setpoint_m, dtype=float)
    n = len(f)
    mask = np.zeros(n, dtype=bool)
    hits = np.flatnonzero((f > constants.contact_threshold_n).any(axis=1))
    if hits.size == 0:
        return Window(mask, None, None)
    start = int(hits[0])
    mask[start:] = True
    d = np.zeros(n)
    d[1:] = np.diff(sp)
    outward = d > constants.setpoint_move_m
    inward = d < -constants.setpoint_move_m
    first = n if place2_start is None else int(place2_start)
    k0 = max(start + 1, first)
    is_open, closed_at, first_end, reopen, spans = True, None, None, 0, []
    for k in (np.flatnonzero((outward | inward)[k0:]) + k0).tolist():
        if is_open and outward[k]:
            is_open, closed_at = False, k
            if first_end is None:
                first_end = k - 1
        elif not is_open and inward[k]:
            is_open = True
            reopen += 1
            spans.append((closed_at, k))
    if not is_open:
        spans.append((closed_at, n))
    for a, b in spans:
        mask[a:b] = False
    return Window(mask, start, first_end, reopen, spans)


def substep_validity(ep: EpisodeForces, constants: Constants = DEFAULT):
    """(valid, imbalance, bound) per substep. A non-finite input makes the substep not valid."""
    imbalance = np.abs(ep.f_jaw[:, 0] - ep.f_jaw[:, 1])
    bound = (ep.mass_kg * np.abs(ep.accel_mps2) + constants.balance_slack_n + ep.mu * ep.support_n
             + math.sqrt(1.0 + ep.mu * ep.mu) * ep.other_n)
    with np.errstate(invalid="ignore"):
        valid = (imbalance <= bound) & np.isfinite(imbalance) & np.isfinite(bound)
    return valid, imbalance, bound


def _longest_run(x) -> int:
    x = np.asarray(x, dtype=bool)
    if not x.any():
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], x.astype(np.int8), [0]))))
    return int((edges[1::2] - edges[0::2]).max())


def _num(v):
    return None if v is None or not np.isfinite(v) else float(v)


def judge_force(f_jaw, window: np.ndarray, valid: np.ndarray, limit_n, constants: Constants = DEFAULT) -> dict:
    """The nominal rule over the window. `longest_over_s` is the longest stretch of over-limit readings among the
    valid window substeps in order (a substep that is not valid is skipped, not a break); it drives the transient
    allowance columns, which are not scored."""
    fj = np.asarray(f_jaw, dtype=float).max(axis=1)
    w, v = np.asarray(window, dtype=bool), np.asarray(valid, dtype=bool)
    wv = w & v
    out = {
        "n_window": int(w.sum()),
        "n_invalid_window": int((w & ~v).sum()),
        "peak_valid_n": _num(fj[wv].max()) if wv.any() else None,
        "peak_raw_n": _num(np.nanmax(fj[w])) if w.any() and np.isfinite(fj[w]).any() else None,
        "n_over_valid": 0, "n_over_invalid": 0, "first_over_valid": None,
        "over_limit_time_s": 0.0, "longest_over_s": 0.0,
        "ok_at_allowance": {f"{a:g}": True for a in constants.transient_allowances_s},
    }
    if limit_n is None:
        out["status"] = NO_CONTACT if not w.any() else NOT_SCORED
        return out
    with np.errstate(invalid="ignore"):
        over = fj > float(limit_n)
    over_valid, over_invalid = w & v & over, w & ~v & over
    hits = np.flatnonzero(over_valid)
    longest = _longest_run(over[wv]) * constants.dt
    out.update(
        n_over_valid=int(over_valid.sum()), n_over_invalid=int(over_invalid.sum()),
        first_over_valid=int(hits[0]) if hits.size else None,
        over_limit_time_s=float(over_valid.sum() * constants.dt), longest_over_s=float(longest),
        ok_at_allowance={f"{a:g}": bool(longest <= a + 1e-12) for a in constants.transient_allowances_s},
    )
    if not w.any():
        out["status"] = NO_CONTACT
    elif hits.size:
        out["status"] = OVER_LIMIT
    elif over_invalid.any():
        out["status"] = NOT_VALID
    else:
        out["status"] = FORCE_OK
    return out


def hold_band(f_jaw, valid, hold, limit_n, constants: Constants = DEFAULT) -> dict:
    """F_hold over the valid substeps of the hold waypoint and its band status against limit_n (None: no limit,
    recorded only). hold_force_valid_n is F_hold; hold_force_n, the median over every hold substep, is reported."""
    out = {"hold_force_n": None, "hold_force_valid_n": None, "n_hold": 0, "n_hold_invalid": 0,
           "hold_over_limit": None, "band_floor_n": None}
    if hold is None:
        out["status"] = NO_HOLD if limit_n is not None else NOT_SCORED
        return out
    fj = np.asarray(f_jaw, dtype=float).max(axis=1)[hold[0]:hold[1]]
    v = np.asarray(valid, dtype=bool)[hold[0]:hold[1]]
    out["n_hold"], out["n_hold_invalid"] = int(fj.size), int((~v).sum())
    out["hold_force_n"] = _num(np.median(fj)) if fj.size and np.isfinite(fj).all() else None
    out["hold_force_valid_n"] = _num(np.median(fj[v])) if v.any() else None
    if limit_n is None:
        out["status"] = NOT_SCORED
        return out
    lim = float(limit_n)
    floor = constants.hold_band[0] * lim
    out["band_floor_n"] = floor
    every, f_hold = out["hold_force_n"], out["hold_force_valid_n"]
    out["hold_over_limit"] = None if f_hold is None else f_hold / lim
    # Protocol section 2: under the floor on the valid substeps fails; a hold that would fail only on substeps that
    # are not valid is force not valid.
    if f_hold is not None and f_hold < floor:
        out["status"] = BELOW_BAND
    elif f_hold is None or every is None or every < floor:
        out["status"] = NOT_VALID
    else:
        out["status"] = IN_BAND
    return out


def in_band(band: dict, constants: Constants = DEFAULT) -> bool:
    """Whether F_hold is inside both bounds, as the share in the band counts it."""
    return band["status"] == IN_BAND and band["hold_over_limit"] <= constants.hold_band[1]


def liftoff_substep(support_n, lift_start, constants: Constants = DEFAULT) -> Optional[int]:
    """Physical lift-off: the first substep at or after the commanded lift that starts LIFTOFF_ZERO_SUBSTEPS
    substeps with no support force."""
    if lift_start is None:
        return None
    g = np.asarray(support_n, dtype=float)
    gap = constants.liftoff_zero_substeps
    if len(g) < gap:
        return None
    cs = np.concatenate(([0], np.cumsum(g <= 0.0)))
    run = cs[gap:] - cs[:-gap]
    ks = np.flatnonzero(run[lift_start:] == gap)
    return int(ks[0] + lift_start) if ks.size else None


def classify(motion: Motion, force: dict, band: dict, eligible: bool, crossing_substep: Optional[int]) -> tuple:
    """(verdict, failure class): the class names the first stage that failed (tasks.PG_T2 contract).

    A tofu pressed over its limit after the lift is over_limit_after_lift even when it was then dropped, or when pgb-t1-v1 leaves the
    hold undecided: the force is what this task asks for, and it failed on what the record shows. stages["held"] keeps the drop.
    """
    if motion.t1_class == NON_FINITE:
        return FAIL, NON_FINITE
    # Without a force verdict the episode keeps its motion verdict, so no pad contact fails only a failed motion.
    if force["status"] == NO_CONTACT and (eligible or not motion.placed):
        return FAIL, NEVER_CONTACTED
    over = eligible and force["status"] == OVER_LIMIT
    if over and (not motion.lifted or crossing_substep is None or force["first_over_valid"] < crossing_substep):
        return FAIL, OVER_LIMIT_BEFORE_LIFT
    # Motion keeps pgb-t1-v1's undecided stage as False; its class says the stage was undecided, not failed.
    if not motion.lifted:
        return FAIL, motion.t1_class if motion.t1_class in UNDECIDED_CLASSES else NOT_LIFTED
    if over:
        return FAIL, OVER_LIMIT_AFTER_LIFT
    if motion.t1_class == DROPPED or not motion.held:
        return FAIL, motion.t1_class if motion.t1_class in UNDECIDED_CLASSES else DROPPED
    if eligible and band["status"] in (BELOW_BAND, NO_HOLD):
        return FAIL, HOLD_BELOW_BAND
    if not motion.placed:
        return FAIL, motion.t1_class if motion.t1_class in UNDECIDED_CLASSES else NOT_PLACED
    if eligible and NOT_VALID in (force["status"], band["status"]):
        return FORCE_NOT_VALID, None
    return SUCCESS, None


def score_forces(ep: EpisodeForces, marks: Marks, motion: Motion, eligible: bool, limit_n,
                 constants: Constants = DEFAULT) -> dict:
    """The force part of one episode's verdict, from arrays (no file reading)."""
    win = force_window(ep.f_jaw, ep.setpoint_m, marks.place2_start, constants)
    valid, _, _ = substep_validity(ep, constants)
    force = judge_force(ep.f_jaw, win.mask, valid, limit_n, constants)
    if not eligible and force["status"] not in (NO_CONTACT,):
        force["status"] = NOT_SCORED
    band = hold_band(ep.f_jaw, valid, marks.hold, limit_n, constants)
    if not eligible:
        band["status"] = NOT_SCORED
    crossing = None if motion.crossing_row is None else int(motion.crossing_row) * constants.substeps
    verdict, failure = classify(motion, force, band, eligible, crossing)

    at_allowance = {}
    for key, ok in force["ok_at_allowance"].items():
        relaxed = dict(force)
        if eligible and force["status"] == OVER_LIMIT and ok:
            relaxed["status"] = NOT_VALID if force["n_over_invalid"] else FORCE_OK
        at_allowance[key] = classify(motion, relaxed, band, eligible, crossing)[0] == SUCCESS

    # Non-pad impulse: robot links and other objects from the first two-pad contact to the window's first end,
    # the support from physical lift-off to the first place waypoint.
    two_pad = np.flatnonzero((ep.f_jaw > constants.contact_threshold_n).all(axis=1))
    robot_ns = 0.0
    if two_pad.size:
        end = win.first_end if win.first_end is not None else ep.n - 1
        robot_ns = float(ep.other_n[int(two_pad[0]):end + 1].sum() * constants.dt)
    lo = liftoff_substep(ep.support_n, marks.lift_start, constants)
    support_ns = 0.0
    if lo is not None and marks.place1_start is not None and lo < marks.place1_start:
        support_ns = float(ep.support_n[lo:marks.place1_start].sum() * constants.dt)

    lim = None if limit_n is None else float(limit_n)
    return {
        "verdict": verdict,
        "failure_class": failure,
        "force_status": force["status"],
        "window": {"start": win.start, "first_end": win.first_end, "reopen_count": win.reopen_count},
        **{k: force[k] for k in ("n_window", "n_invalid_window", "n_over_valid", "n_over_invalid",
                                 "first_over_valid", "peak_valid_n", "peak_raw_n", "over_limit_time_s",
                                 "longest_over_s")},
        "peak_over_limit": None if lim is None or force["peak_valid_n"] is None else force["peak_valid_n"] / lim,
        "hold": band,
        "stages": {
            "contact": win.start is not None,
            "lifted": motion.lifted,
            "held": motion.held,
            "placed": motion.placed,
            "force_ok": (force["status"] == FORCE_OK) if eligible else None,
            "hold_in_band": in_band(band, constants) if eligible else None,
        },
        "ok_at_allowance": force["ok_at_allowance"],
        "success_at_allowance": at_allowance,
        "nonpad": {"robot_ns": robot_ns, "support_ns": support_ns, "liftoff_substep": lo,
                   "commanded_lift_substep": marks.lift_start,
                   "liftoff_lag_s": None if lo is None else (lo - marks.lift_start) * constants.dt},
    }


# ----- A record -----


def _fixed(table, name, shape) -> np.ndarray:
    col = table.column(name).combine_chunks()
    flat = np.asarray(col.flatten().to_numpy(zero_copy_only=False), dtype=float)
    return flat.reshape((len(table),) + tuple(shape))


def _column(table, name) -> np.ndarray:
    return np.asarray(table.column(name).combine_chunks().to_numpy(zero_copy_only=False))


def is_support(event: dict, constants: Constants = DEFAULT) -> bool:
    """A static shape (shape_id >= 0, record format EVENT_FIELDS) named as one of the support groups."""
    return event["shape_id"] >= 0 and event["link_name"] in constants.support_links


def centroid_accel(centroid, fps: int) -> np.ndarray:
    """|a| per recorded step by a second central difference; NaN next to a non-finite step."""
    x = np.asarray(centroid, dtype=float)
    a = np.full(len(x), np.nan)
    if len(x) >= 3:
        a[1:-1] = np.linalg.norm((x[2:] - 2.0 * x[1:-1] + x[:-2]) * fps * fps, axis=1)
        a[0], a[-1] = a[1], a[-2]
    return a


def episode_arrays(table, row: dict, constants: Constants = DEFAULT) -> tuple:
    """(EpisodeForces, Marks, unknown static shape names) of a format 2.1 record and its frozen row.

    Flat substep index k is row k // substeps: record_check.validate_table requires sim_step 1, 2, ..., n in row
    order, and row s holds substeps (s - 1) x substeps to s x substeps - 1, the indexing of contact.non_pad events.
    """
    s = constants.substeps
    n = len(table)
    f = _fixed(table, "force.jaw_normal_substeps_n", (s, 2)).reshape(n * s, 2)
    # The runner holds each command for a whole policy step, which starts on a recorded step, and the speed cap moves
    # the setpoint toward it from the step's first substep (runner/episode.py). With the setpoint logged at the end
    # of its step, a move between two recorded steps therefore starts at the first substep of the later step.
    setpoint = np.repeat(_column(table, "robot.gripper_width_setpoint_m").astype(float), s)
    accel = np.repeat(centroid_accel(_fixed(table, "object.centroid", (3,)), constants.fps), s)
    support, other = np.zeros(n * s), np.zeros(n * s)
    unknown = set()
    for events in table.column("contact.non_pad").to_pylist():
        for ev in events:
            if ev["shape_id"] >= 0 and not is_support(ev, constants):
                unknown.add(str(ev["link_name"]))
            (support if is_support(ev, constants) else other)[int(ev["substep"])] += float(ev["normal_force_n"])
    waypoint = _column(table, "robot.waypoint")

    def first(w):
        rows = np.flatnonzero(waypoint == w)
        return None if rows.size == 0 else int(rows[0]) * s

    def span(w):
        rows = np.flatnonzero(waypoint == w)
        return None if rows.size == 0 else (int(rows[0]) * s, (int(rows[-1]) + 1) * s)

    marks = Marks(first(WP_LIFT), span(WP_HOLD), first(WP_PLACE_1), first(WP_PLACE_2))
    ep = EpisodeForces(f, setpoint, accel, support, other, float(row["mass_kg"]), float(row["mu"]))
    return ep, marks, sorted(unknown)


def setpoint_replay(cmd, start_width_m, constants: Constants = DEFAULT, evenly=False) -> np.ndarray:
    """The jaw setpoint at every substep, replayed from the commands of each step: the command clipped to the width
    range, approached at most JAW_SPEED_CAP_M_PER_S per substep, from the start width (protocol).

    `evenly`: the way to a command is shared over the substeps until the next one (runner/gripper.py)."""
    lo, hi = protocol.JAW_WIDTH_RANGE_M
    step = protocol.JAW_SPEED_CAP_M_PER_S * constants.dt
    per = protocol.SIM_FPS * constants.substeps // protocol.POLICY_HZ if evenly else 1  # substeps a command holds
    out = np.empty(len(cmd) * constants.substeps)
    w, k = float(start_width_m), 0
    for c in np.clip(np.asarray(cmd, dtype=float), lo, hi).tolist():
        for _ in range(constants.substeps):
            way = c - w
            most = min(step, abs(way) / (per - k % per))
            w += min(max(way, -most), most)
            out[k] = w
            k += 1
    return out


def setpoint_check(table, start_width_m, constants: Constants = DEFAULT, evenly=False) -> dict:
    """How far the logged setpoint is from the replay at the end of each step.

    The force window reads the logged setpoint and takes a move between two steps to start at the later step's first
    substep. That holds when the setpoint is logged at the end of its step and the command of a row is the one held
    during that step; a record where the two disagree gets a note, since its window may end a step early or late.
    `evenly`: setpoint_replay's.
    """
    logged = _column(table, "robot.gripper_width_setpoint_m").astype(float)
    cmd = _column(table, "robot.gripper_width_cmd_m")
    replay = setpoint_replay(cmd, start_width_m, constants, evenly)
    diff = np.abs(replay[constants.substeps - 1::constants.substeps] - logged)
    bad = np.flatnonzero(diff > SETPOINT_CHECK_TOL_M)
    return {"max_diff_m": float(diff.max()) if diff.size else 0.0, "rows_off": int(bad.size),
            "first_row_off": int(bad[0]) if bad.size else None}


def _same(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)
    return a == b


def same_limit(given, expected) -> bool:
    """Whether the limit_n of a record is the limit the limits file gives: one number, or the list of three."""
    if isinstance(expected, list):
        return (isinstance(given, list) and len(given) == len(expected)
                and all(math.isclose(float(a), b, rel_tol=0.0, abs_tol=1e-9) for a, b in zip(given, expected)))
    return not isinstance(given, list) and math.isclose(float(given), expected, rel_tol=0.0, abs_tol=1e-9)


@dataclass(frozen=True)
class Checked:
    """What check_record found: the pgb-t1-v1 verdict, the record's benchmark block and cell, the limit entry of the
    row's grade, the limit_n the limits file gives and whether the record was given it."""

    t1: dict
    bench: dict
    cell: object
    entry: dict
    given: object
    same_given: bool


def check_record(task, table, footer: dict, row: dict, *, limits_data: dict, reads_limit: bool,
                 release_rollout_signatures=None) -> Checked:
    """The refusals of a record of `task` (tasks.PG_T2 or tasks.PG_T3); raises Refused.

    pgb-t2-v1 and pgb-t3-v1 refuse a record by the same rules: record_check, pgb-t1-v1, the task and route, the
    scoring configuration, the frozen row, the rollout signature and, for a policy that reads limit_n, the limit
    the limits file gives (one number in PG-T2, the ascending list of three in PG-T3).
    """
    problems = record_check.validate_table(table, footer)
    if problems:
        raise Refused("record_check", "; ".join(str(p) for p in problems[:5])
                      + (f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""))
    t1 = pgb_t1.score_episode(pgb_t1.record_columns(table), footer)
    bench = footer["benchmark"]
    if bench["task_id"] != task.id or footer["task"]["name"] != task.route:
        raise Refused("task", f"{bench['task_id']} on {footer['task']['name']} is not {task.id} on {task.route}")
    cell = next((c for c in task.cells if c.name == bench["cell"]), None)
    if cell is None:
        raise Refused("task", f"cell {bench['cell']!r} is not a {task.id} cell")
    if bench["scoring_config_hash"] != protocol.SCORING_CONFIG_VALUES_SHA256:
        raise Refused("scoring_config", f"scoring_config_hash {bench['scoring_config_hash'][:12]} is not the "
                                        f"protocol's {protocol.SCORING_CONFIG_VALUES_SHA256[:12]}")
    missing = [k for k in ROW_KEYS if k not in row]
    if missing:
        raise Refused("frozen_row", f"row {bench['row_id']}: the frozen row has no {', '.join(missing)}")
    differ = [k for k in (*ROW_HASH_KEYS, "axis_scale") if not _same(bench.get(k), row.get(k))]
    if (row["row_id"] != bench["row_id"] or row.get("cell", bench["cell"]) != bench["cell"]
            or row.get("task", task.id) != task.id):
        differ.insert(0, "row_id/cell/task")
    if limits.share_of(row) != cell.given_share:
        differ.append("given_share")
    if differ:
        raise Refused("frozen_row", f"row {bench['row_id']}: {', '.join(differ)} differ from the frozen row")
    if release_rollout_signatures is not None and bench["rollout_signature"] not in release_rollout_signatures:
        raise Refused("rollout_signature", f"{bench['rollout_signature'][:12]} is not a {task.id} rollout "
                                           "signature of the release")
    species_grades = tuple(o.grade for o in task.objects if o.species == row["species"])
    try:
        entry = limits.entry(limits_data, row["species"], row["grade"])
        for g in species_grades if task.force_limit.shape != "one" else ():
            limits.entry(limits_data, row["species"], g)
    except KeyError as exc:
        raise Refused("limit_unknown", str(exc)) from exc
    try:
        given = limits.given_to_policy(limits_data, task.force_limit.shape, row["species"], row["grade"],
                                       species_grades, limits.share_of(row))
    except ValueError:
        given = None  # an Unscored grade with no tested range has no limit to give
    same_given = given is not None and same_limit(bench["limit_n"], given)
    if reads_limit and not same_given:
        raise Refused("limit_given", f"the policy reads limit_n and was given {bench['limit_n']} N; limits_"
                                     f"{limits_data['version']} gives {given} N")
    return Checked(t1, bench, cell, entry, given, same_given)


def score_episode(table, footer: dict, row: dict, *, limits_data: dict, reads_limit: bool,
                  release_rollout_signatures=None, constants: Constants = DEFAULT) -> dict:
    """The PG-T2 verdict of one record and the columns reported beside it; raises Refused.

    row is the record's frozen row; release_rollout_signatures the release's PG-T2 rollout signatures (None skips
    that check); reads_limit whether the run manifest's inputs hold limit_n.
    """
    ck = check_record(TASK, table, footer, row, limits_data=limits_data, reads_limit=reads_limit,
                      release_rollout_signatures=release_rollout_signatures)
    t1, bench, cell, entry, given, same_given = ck.t1, ck.bench, ck.cell, ck.entry, ck.given, ck.same_given
    role = limits.role(entry)
    scoring = limits.scoring_limit(entry)
    scoring = None if scoring is None else limits.share_of(row) * scoring
    eligible = bool(cell.force_scored) and role != limits.ROLE_FORCE_ONLY
    ep, marks, unknown_static = episode_arrays(table, row, constants)
    motion = Motion.from_pgb_t1(t1)
    out = score_forces(ep, marks, motion, eligible, scoring, constants)
    notes = []
    if unknown_static:
        notes.append(f"static shapes {', '.join(unknown_static)} are not support groups "
                     f"({', '.join(constants.support_links)}); bounded as other contact")
    if not reads_limit and not same_given:
        gives = "no limit to give" if given is None else f"gives {given} N"
        notes.append(f"rescored: the policy does not read limit_n; it was given {bench['limit_n']} N, "
                     f"limits_{limits_data['version']} {gives}")
    sp = setpoint_check(table, row["start_width_m"], constants, evenly=True)
    if sp["rows_off"]:
        notes.append(f"robot.gripper_width_setpoint_m is up to {sp['max_diff_m'] * 1e3:.3f} mm off the replayed "
                     f"speed cap on {sp['rows_off']} rows (first {sp['first_row_off']}): check the window end")
    if motion.lifted and out["nonpad"]["liftoff_substep"] is None:
        notes.append("lifted, but the support force never stays zero for the lift-off run")
    return {
        "row_id": bench["row_id"],
        "cell": bench["cell"],
        "species": row["species"],
        "grade": row["grade"],
        # A Train start runs under two limits (cells train and train_half), so intervals resample start settings.
        "start_setting_id": row.get("start_setting_id", row["row_id"]),
        "success": out["verdict"] == SUCCESS,
        "non_finite": motion.t1_class == NON_FINITE,
        **out,
        "force_eligible": eligible,
        "limit_n": scoring,
        "limit_given_n": float(bench["limit_n"]),
        "limit_status": entry["status"],
        "limit_role": role,
        "pilot": bool(limits_data["pilot"]),
        "motion": {"lifted": motion.lifted, "held": motion.held, "placed": motion.placed,
                   "class": motion.t1_class, "reasons": list(motion.t1_reasons), "crossing_row": motion.crossing_row},
        "rollout_signature": bench["rollout_signature"],
        "setpoint_check": sp,
        "notes": notes,
    }
