"""PG-T3 scorer pgb-t3-v1: the Touch-First Grasp verdict of one record and its three levels.

PG-T3 is the PG-T2 carry on the touch route, scored on the same kind of record. The motion verdict is pgb-t1-v1's
under criterion B, and the force rules are pgb-t2-v1's (force window, pad balance, nominal rule, hold floor), judged against
the true grade's limit. This module adds the touch rule of tasks.PG_T3 and the three levels:

* Contact events (touch_rule): U(k) = either pad F_j(k) > PAD_CONTACT_THRESHOLD_N. A contact ends when U stays false
  for CONTACT_BREAK_SUBSTEPS substeps or more; a shorter gap joins two runs into one contact, and a grip held until
  the lift is one contact. Contact starts count from the record's first substep to the substep before the lift
  waypoint; at most MAX_CONTACT_STARTS. A direct grasp (one contact) is allowed; contact time, dt x the substeps
  with U, is reported before the lift and over the record and is not scored.
* Level 3, the verdict: `placed` and force_ok and F_hold in the band and at most 3 contact starts. Force and band are
  judged on the force-scored cell (Train) when the true grade's limit has a scoring role; elsewhere (GA-S, a
  force-only grade) they are recorded and the verdict is `placed` and at most 3 contact starts.
* Level 1, the estimate: the record's grade_guess, a list index of the given limits (0 = the lowest). It is correct
  when it points at the true grade's limit or at that of a grade that feels like it: no touch tells G2 from G3, so the
  level asks for soft or firm. Without a guess, Levels 1 and 2 fail.
* Level 2, the predicted window: the target F* that the reference controller C3 takes for the guess is inside the true band
  [0.6 L, L]. F* is the middle, in decades, of the window that passes in every grade that feels like the guessed one, from
  0.6 x the highest of their limits to the lowest: 2.26 N for G2 and G3, and L x sqrt(0.6) for a grade with a feel of its
  own. e_lim = log10(F*(guess) / F*(true)). This is the Design Recommendation's Level 2 (section 2.3) in v1.0, where the
  limits are given and the band's floor is a fraction of the limit, so e_mu = 0 and only e_lim remains.
Levels 1 and 2 are reported beside the verdict and never change it: an inaccurate estimate never overturns a
closed-loop pass (Design Recommendation 2.3).

A record is refused by the rules of pgb-t2-v1 (pgb_t2.check_record): record_check, pgb-t1-v1, not a PG-T3 touch carry
record, another scoring configuration, a record that differs from its frozen row, a rollout signature that is not the
release's, and a policy that reads limit_n given another list than the limits file gives.
`score_episode` scores a record read with record_check.read_record; pgb_t3_report scores a run.
"""

import math
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from . import limits, pgb_t1, pgb_t2, tasks
from .pgb_t2 import (BELOW_BAND, DROPPED, FAIL, FORCE_NOT_VALID, FORCE_OK, HOLD_BELOW_BAND, NEVER_CONTACTED, NO_CONTACT, NO_HOLD,
                     NON_FINITE, NOT_LIFTED, NOT_PLACED, NOT_SCORED, NOT_VALID, OVER_LIMIT, OVER_LIMIT_AFTER_LIFT,
                     OVER_LIMIT_BEFORE_LIFT, SUCCESS, UNDECIDED_CLASSES, Motion, in_band)

TASK = tasks.PG_T3
SCORER_ID = "pgb-t3-v1"
ROUTE = TASK.route
CRITERION = pgb_t1.HEADLINE_CRITERION
CELLS = {c.name: c for c in TASK.cells}
TOUCH = TASK.touch_rule

# Failure classes: tasks.PG_T3 contract failure_classes (PG-T2's with the fourth contact start added), plus non_finite and
# pgb-t1-v1's two undecided classes, as in pgb-t2-v1. classify gives one class in a fixed priority; the stages keep the rest.
TOO_MANY_CONTACTS = "too_many_contacts"
FAILURE_CLASSES = (NON_FINITE, *TASK.contract.failure_classes, *UNDECIDED_CLASSES)


@dataclass(frozen=True)
class Constants(pgb_t2.Constants):
    """pgb-t2-v1's constants, the touch rule of tasks.PG_T3 and the grades that feel alike; all are in the scoring signature."""

    break_substeps: int = TOUCH.break_substeps
    max_contact_starts: int = TOUCH.max_contact_starts
    alike_grades: tuple = tasks.alike_grades(TASK.id)      # places in the given list


DEFAULT = Constants()


def feels_like(place: int, constants: Constants = DEFAULT) -> tuple:
    """The places in the given list of the grades that no touch tells from the one at `place`, its own among them."""
    return next((g for g in constants.alike_grades if place in g), (place,))


def target_n(given_list, place: int, constants: Constants = DEFAULT) -> float:
    """F* of C3 for a guess: the middle, in decades, of the window that passes in every grade that feels like the guessed one."""
    lo, hi = constants.hold_band
    of = [given_list[i] for i in feels_like(place, constants)]
    return math.sqrt(lo * max(of) * hi * min(of))


def judge_constants(constants: Constants = DEFAULT) -> dict:
    """The judge_constants part of the scoring signature (signature.SCORING_PARTS)."""
    base = pgb_t2.judge_constants(constants)
    return {
        **base,
        "contact_event": "either pad F_j > contact_threshold_n; ends after break_substeps or more substeps without",
        "contact_count_window": TOUCH.count_window,
        "direct_grasp_allowed": TOUCH.direct_grasp_allowed,
        "contact_time_cap_s": TOUCH.contact_time_cap_s,
        "failure_classes": list(FAILURE_CLASSES),
        "levels": {
            "1": "grade_guess points at the given limit of the true grade or of one that feels like it (alike_grades)",
            "2": "F*(guess) is inside the true band; F* = sqrt(hold_band[0] x highest limit x hold_band[1] x lowest limit) over the "
                 "grades that feel like the guessed one; e_lim = log10(F*(guess) / F*(true))",
            "3": "the verdict",
            "missing_guess": "fails Levels 1 and 2",
        },
    }


# ----- Rules -----


def contact_events(f_jaw, lift_start, constants: Constants = DEFAULT) -> dict:
    """The contact events of the touch rule, with their starts and the contact time."""
    f = np.asarray(f_jaw, dtype=float)
    with np.errstate(invalid="ignore"):
        u = (f > constants.contact_threshold_n).any(axis=1)
    on = np.flatnonzero(u)
    events = []
    for k in on.tolist():
        # A gap of break_substeps or more false substeps between two runs ends the first contact.
        if events and k - events[-1][1] - 1 < constants.break_substeps:
            events[-1][1] = k
        else:
            events.append([k, k])
    end = len(f) if lift_start is None else int(lift_start)
    starts = [s for s, _ in events if s < end]
    return {
        "starts": len(starts),
        "start_substeps": starts,
        "events": [tuple(e) for e in events],
        "contact_time_to_lift_s": float(u[:end].sum() * constants.dt),
        "contact_time_s": float(u.sum() * constants.dt),
        "touched": bool(starts),
    }


def levels(grade_guess, given_list, true_limit, constants: Constants = DEFAULT) -> dict:
    """Levels 1 and 2 of one episode from its guess, the given list and the true grade's given limit."""
    true_index = [i for i, v in enumerate(given_list) if math.isclose(v, true_limit, rel_tol=0.0, abs_tol=1e-12)]
    right = {j for i in true_index for j in feels_like(i, constants)}
    # The class prior always guesses the middle of the list (pgb_t3_report.level_table).
    out = {"grade_guess": grade_guess, "true_index": true_index[0] if len(true_index) == 1 else true_index,
           "guess_given": grade_guess is not None, "level1": False, "level2": False, "e_lim": None, "target_n": None,
           "level2_margin": None, "prior_level1": len(given_list) // 2 in right}
    if grade_guess is None:
        return out
    target, true_target = target_n(given_list, grade_guess, constants), target_n(given_list, true_index[0], constants)
    lo, hi = (b * true_limit for b in constants.hold_band)
    margin = min(math.log10(target / lo), math.log10(hi / target))      # to the nearer end of the true band, in decades
    out.update(level1=grade_guess in right, e_lim=math.log10(target / true_target), target_n=target,
               level2=margin >= -1e-12, level2_margin=margin)
    return out


def classify(motion: Motion, force: dict, band: dict, touch: dict, eligible: bool, crossing_substep: Optional[int],
             constants: Constants = DEFAULT) -> tuple:
    """(verdict, failure class): one class in a fixed priority, the order of FAILURE_CLASSES, except that the over-limit
    crossing before the lift and the fourth contact start go by which comes first; pgb-t1-v1's undecided classes take
    the place of not_lifted, dropped and not_placed. Going over the limit after the lift comes before a drop, as in
    pgb-t2-v1. The stages keep the rest."""
    if motion.t1_class == NON_FINITE:
        return FAIL, NON_FINITE
    if force["status"] == NO_CONTACT and (eligible or not motion.placed):
        return FAIL, NEVER_CONTACTED
    over = eligible and force["status"] == OVER_LIMIT
    over_before = over and (not motion.lifted or crossing_substep is None
                            or force["first_over_valid"] < crossing_substep)
    many = touch["starts"] > constants.max_contact_starts
    if over_before and many:
        extra = touch["start_substeps"][constants.max_contact_starts]
        return FAIL, OVER_LIMIT_BEFORE_LIFT if force["first_over_valid"] <= extra else TOO_MANY_CONTACTS
    if over_before:
        return FAIL, OVER_LIMIT_BEFORE_LIFT
    if many:
        return FAIL, TOO_MANY_CONTACTS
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


def score_forces(ep: pgb_t2.EpisodeForces, marks: pgb_t2.Marks, motion: Motion, eligible: bool, limit_n,
                 constants: Constants = DEFAULT) -> dict:
    """The force, touch and band part of one episode's verdict, from arrays (no file reading).

    pgb-t2-v1's score_forces gives the window, the force verdict and the reported force columns; its verdict is
    replaced by this task's.
    """
    t2 = pgb_t2.score_forces(ep, marks, motion, eligible, limit_n, constants)
    band = t2["hold"]
    win = pgb_t2.force_window(ep.f_jaw, ep.setpoint_m, marks.place2_start, constants)
    valid, _, _ = pgb_t2.substep_validity(ep, constants)
    force = pgb_t2.judge_force(ep.f_jaw, win.mask, valid, limit_n, constants)
    if not eligible and force["status"] != NO_CONTACT:
        force["status"] = NOT_SCORED
    touch = contact_events(ep.f_jaw, marks.lift_start, constants)
    crossing = None if motion.crossing_row is None else int(motion.crossing_row) * constants.substeps
    verdict, failure = classify(motion, force, band, touch, eligible, crossing, constants)

    at_allowance = {}
    for key, ok in force["ok_at_allowance"].items():
        relaxed = dict(force)
        if eligible and force["status"] == OVER_LIMIT and ok:
            relaxed["status"] = NOT_VALID if force["n_over_invalid"] else FORCE_OK
        at_allowance[key] = classify(motion, relaxed, band, touch, eligible, crossing, constants)[0] == SUCCESS
    stages = {
        "touched": touch["touched"],
        "lifted": motion.lifted,
        "held": motion.held,
        "placed": motion.placed,
        "force_ok": (force["status"] == FORCE_OK) if eligible else None,
        "hold_in_band": in_band(band, constants) if eligible else None,
        "touch_ok": touch["starts"] <= constants.max_contact_starts,
    }
    return {
        **{k: v for k, v in t2.items() if k not in ("verdict", "failure_class", "force_status", "success_at_allowance", "stages")},
        "verdict": verdict,
        "failure_class": failure,
        "force_status": force["status"],
        "success_at_allowance": at_allowance,
        "stages": stages,
        "touch": touch,
    }


# ----- A record -----


def score_episode(table, footer: dict, row: dict, *, limits_data: dict, reads_limit: bool,
                  release_rollout_signatures=None, constants: Constants = DEFAULT) -> dict:
    """The PG-T3 verdict and levels of one record and the columns reported beside them; raises Refused.

    row is the record's frozen row; release_rollout_signatures the release's PG-T3 rollout signatures (None skips
    that check); reads_limit whether the run manifest's inputs hold limit_n.
    """
    ck = pgb_t2.check_record(TASK, table, footer, row, limits_data=limits_data, reads_limit=reads_limit,
                             release_rollout_signatures=release_rollout_signatures)
    bench, entry = ck.bench, ck.entry
    if "start_setting_id" not in row:
        raise pgb_t1.Refused("frozen_row", f"row {bench['row_id']}: the frozen row has no start_setting_id")
    role = limits.role(entry)
    scoring = limits.scoring_limit(entry)
    eligible = bool(ck.cell.force_scored) and role != limits.ROLE_FORCE_ONLY
    ep, marks, unknown_static = pgb_t2.episode_arrays(table, row, constants)
    motion = Motion.from_pgb_t1(ck.t1)
    out = score_forces(ep, marks, motion, eligible, scoring, constants)
    out["stages"]["grade_committed"] = bench.get("grade_guess") is not None
    # The levels compare given limits: the guess points into the list the policy got, the truth is its grade's entry.
    lv = (levels(bench.get("grade_guess"), list(ck.given), limits.limit_given(entry), constants)
          if ck.given is not None else None)
    notes = []
    if unknown_static:
        notes.append(f"static shapes {', '.join(unknown_static)} are not support groups "
                     f"({', '.join(constants.support_links)}); bounded as other contact")
    if not reads_limit and not ck.same_given:
        notes.append(f"rescored: the policy does not read limit_n; it was given {bench['limit_n']} N, "
                     f"limits_{limits_data['version']} gives {ck.given} N")
    sp = pgb_t2.setpoint_check(table, row["start_width_m"], constants, evenly=True)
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
        # The three grades of a Train start setting move together; intervals resample start settings.
        "start_setting_id": row["start_setting_id"],
        "success": out["verdict"] == SUCCESS,
        "non_finite": motion.t1_class == NON_FINITE,
        **out,
        "levels": lv,
        "force_eligible": eligible,
        "limit_n": scoring,
        "limit_given_n": bench["limit_n"],
        "limits_given_by_file": ck.given,
        "limit_status": entry["status"],
        "limit_role": role,
        "pilot": bool(limits_data["pilot"]),
        "motion": {"lifted": motion.lifted, "held": motion.held, "placed": motion.placed,
                   "class": motion.t1_class, "reasons": list(motion.t1_reasons), "crossing_row": motion.crossing_row},
        "rollout_signature": bench["rollout_signature"],
        "setpoint_check": sp,
        "notes": notes,
    }


def constants_record(constants: Constants = DEFAULT) -> dict:
    """The constants as JSON values (asdict with tuples as lists)."""
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(constants).items()}
