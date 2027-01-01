"""The two-speed baselines (n21-fixed-width, n21-touch-threshold) and offline scoring of run folders.

The command reads run.json and fields.npz without starting Newton. Its placement flag is for development;
pgb_t1.py gives the placement verdict of a release score.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import limits, protocol, signature
from ..policy import TwoSpeedClose, TwoSpeedFixedWidth
from ..tasks import HOLD_FORCE, PG_T3
from . import n21_rows

PLANS = {"pgt2_full": "PG-T2", "pgt3_full": "PG-T3"}
GRADES = ("G1", "G2", "G3")
BASELINES = ("n21-fixed-width", "n21-touch-threshold")
PUBLIC_WIDTH_M = 0.0184  # tofu's public nominal width in the pad band, same for every row
SLOW_M_S = 0.005
WINDOW = "first_contact_to_before_outward_release_setpoint_v1"


def tofu_grade(name):
    for grade in GRADES:
        if name.lower() == f"tofu_{grade.lower()}":
            return grade
    raise ValueError(f"no tofu grade mapping for card {name!r}")


def load_limits(path):
    data, digest = limits.load(path)
    if data["scoring_rule"] != "nominal":
        raise ValueError("N21 uses the nominal scoring rule")
    return data, digest


def touch_target(data, task, grade, share=1.0):
    """The touch target of the touch-threshold baseline: on PG-T3 it gets the same public list for all three grades.
    `share` is the row's (limits.share_of)."""
    given = [limits.limit_given(limits.entry(data, "tofu", g)) for g in (GRADES if task == "PG-T3" else (grade,))]
    return protocol.BASELINE_TOUCH_FRACTION * (share * min(given))


def make_baseline(baseline, task, card_name, limit_file=None, share=1.0):
    if task not in PLANS.values() or baseline not in BASELINES:
        raise ValueError(f"unknown N21 task or baseline: {task}, {baseline}")
    grade = tofu_grade(card_name)
    metadata = {"task": task, "baseline": baseline, "v_slow_m_s": SLOW_M_S,
                "public_width_m": PUBLIC_WIDTH_M, "fast_margin_m": protocol.BASELINE_FAST_MARGIN_M}
    motion = dict(public_width_m=PUBLIC_WIDTH_M, v_slow_m_s=SLOW_M_S, policy_hz=protocol.POLICY_HZ,
                  margin_m=protocol.BASELINE_FAST_MARGIN_M, open_phase="release")
    if limit_file is not None:
        data, digest = load_limits(limit_file)
        limits.entry(data, "tofu", grade)
    if baseline == "n21-fixed-width":
        metadata["width_factor"] = protocol.BASELINE_FIXED_WIDTH_FACTOR
        return TwoSpeedFixedWidth(width_factor=protocol.BASELINE_FIXED_WIDTH_FACTOR, **motion), metadata
    if limit_file is None:
        raise ValueError("touch-threshold needs the public limits from --n21-limits")
    target = touch_target(data, task, grade, share)
    metadata.update(target_n=target, limits_version=data["version"], limits_sha256=digest)
    policy = TwoSpeedClose(target_n=target, **motion)
    policy.reads_limit = True  # its touch target is a fraction of the given limit
    policy.rule = {**motion, "target_of_limit": protocol.BASELINE_TOUCH_FRACTION}  # the target is another number on every grade
    return policy, metadata


def measurements(phase, setpoint, jaw_forces, limit_n=None):
    """Read the true substep forces. The release step that starts opening is excluded."""
    phase = np.asarray(phase)
    setpoint = np.asarray(setpoint)
    force = np.asarray(jaw_forces)
    n = phase.size
    if phase.ndim != 1 or not n or setpoint.shape != (n,) or force.shape != (n, 2):
        raise ValueError("expected one phase, one setpoint and two jaw forces per substep")
    if not (np.isfinite(setpoint).all() and np.isfinite(force).all() and (force >= 0).all()):
        raise ValueError("non-finite setpoint or invalid jaw force")
    order = phase[np.r_[True, phase[1:] != phase[:-1]]].tolist()
    if order[-8:] != ["close", "lift", "hold", "carry", "place", "release", "retreat", "rest"]:
        raise ValueError("expected a complete close, lift, hold, carry, place, release, retreat and rest route")
    peak_per_step = force.max(axis=1)
    contact = peak_per_step > protocol.PAD_CONTACT_THRESHOLD_N
    opening = np.flatnonzero((phase[1:] == "release") & (np.diff(setpoint) > 0)) + 1
    end = int(opening[0]) if opening.size else n
    hits = np.flatnonzero(contact[:end])
    first = int(hits[0]) if hits.size else None
    peak = first + int(peak_per_step[first:end].argmax()) if first is not None else None

    lift = int(np.flatnonzero(phase == "lift")[0])
    pre_lift = np.flatnonzero(contact[:lift])
    starts = 0 if not pre_lift.size else 1 + int(np.count_nonzero(np.diff(pre_lift) > protocol.CONTACT_BREAK_SUBSTEPS))
    over = np.empty(0, dtype=int)
    if first is not None and limit_n is not None:
        over = first + np.flatnonzero(peak_per_step[first:end] > limit_n)
    first_over = int(over[0]) if over.size else None
    return {
        "first_over_limit_substep": first_over,
        "first_over_limit_phase": str(phase[first_over]) if first_over is not None else None,
        "over_limit_substeps": int(over.size) if limit_n is not None else None,
        "window_first_substep": first, "window_end_exclusive": end,
        "peak_substep": peak, "peak_phase": str(phase[peak]) if peak is not None else None,
        "peak_n": float(peak_per_step[peak]) if peak is not None else None,
        "hold_median_n": float(np.median(peak_per_step[phase == "hold"])), "contact_starts": starts,
    }


def verdict(task, metrics, limit_n, placed):
    """Dry-run row checks. A missing limit cannot result in a pass or a fail."""
    if task not in PLANS.values():
        raise ValueError(f"unknown N21 task {task}")
    if limit_n is not None and (not np.isfinite(limit_n) or limit_n <= 0):
        raise ValueError("invalid force limit")
    peak = metrics["peak_n"]
    checks = {"placed": placed, "contact": peak is not None,
              "force_ok": None if limit_n is None else peak is not None and peak <= limit_n}
    lo, hi = HOLD_FORCE.band
    checks["hold_in_band"] = None if limit_n is None else lo * limit_n <= metrics["hold_median_n"] <= hi * limit_n
    if task == "PG-T3":
        checks["touch_ok"] = metrics["contact_starts"] <= PG_T3.touch_rule.max_contact_starts
    return checks


def score_run(directory, limits_file=None):
    directory = Path(directory)
    run = json.loads((directory / "run.json").read_text())
    settings = run["settings"]
    if run["status"] != "finished" or "placed" not in run["result"]:
        raise ValueError(f"{directory.name}: missing a completed carry and placement record")
    meta = settings.get("n21")
    historical = {"touch_first_carry_10cm": "PG-T3", "full_path_pgt3_carry_10cm": "PG-T3",
                  "full_path_pgt2_carry_10cm": "PG-T2"}
    task = historical.get(run["prototype"]["arm_plan"]["name"])
    if task is None or (meta is not None and meta["task"] != task):
        raise ValueError(f"{directory.name}: unsupported or inconsistent recorded arm plan")
    grade = tofu_grade(settings["object"]["card"])
    limit_n = version = digest = role = None
    share = limits.share_of((settings.get("frozen_start") or {}).get("row") or {})
    if limits_file is not None:
        data, digest = load_limits(limits_file)
        if meta and "target_n" in meta and meta["target_n"] != touch_target(data, task, grade, share):
            raise ValueError("touch baseline ran with different public limits; rerun before scoring")
        entry = limits.entry(data, "tofu", grade)
        version, role, limit_n = data["version"], limits.role(entry), limits.scoring_limit(entry)
        limit_n = None if limit_n is None else share * limit_n
    with np.load(directory / "fields.npz", allow_pickle=False) as fields:
        names, indices = fields["phase_names"], fields["phase_index"]
        if np.any(indices < 0) or np.any(indices >= len(names)):
            raise ValueError("invalid phase index")
        phase = names[indices]
        expected = sum(s["duration_s"] for s in run["prototype"]["arm_plan"]["segments"])
        hz = settings["solver"]["fps"] * settings["solver"]["substeps"]
        if hz != protocol.SUBSTEP_HZ or len(phase) != round(expected * hz):
            raise ValueError(f"{directory.name}: partial episode or unsupported substep frequency")
        metrics = measurements(phase, fields["width_planned_m"], fields["force.jaw_normal_substeps_n"], limit_n)
    placed = run["result"]["placed"]
    if type(placed) is not bool:
        raise ValueError("invalid placement flag")
    checks = verdict(task, metrics, limit_n, placed)
    # The force conditions require peak <= L <= median_hold / 0.6 even before a limit is there.
    metrics["max_limit_from_hold_n"] = metrics["hold_median_n"] / HOLD_FORCE.band[0]
    metrics["compatible_positive_limit"] = metrics["peak_n"] is not None and metrics["peak_n"] <= metrics["max_limit_from_hold_n"]
    if meta is None:
        status = "historical_diagnostic"
    elif limits_file is None:
        status = "pending_limits"
    elif limit_n is None:
        status = "force_only"
    else:
        status = "dry_run_pass" if all(checks.values()) else "dry_run_fail"
    start = settings.get("n21_start")
    row_id = run["start_state"]["row"]
    if start and (start["row"]["row_id"] != row_id or
                  signature.signature(start["row"]) != settings["object"].get("row_sha256")):
        raise ValueError("inconsistent N21 start-condition record")
    return {"run": directory.name, "row": row_id,
            "set_sha256": start["set_sha256"] if start else None,
            "row_sha256": settings["object"].get("row_sha256"), "task": task, "grade": grade,
            "baseline": meta["baseline"] if meta else None, "status": status, "placement_source": "c1_prototype",
            "start_key": run["start_state"]["key_sha256"], "plan_hash": settings["arm_plan_hash"],
            "card_status": run["prototype"]["card_status"],
            "window": WINDOW, "limits_version": version, "limits_sha256": digest, "limit_n": limit_n,
            "limit_role": role, **metrics, "checks": checks}


def summarize(rows):
    """Count distinct paired development rows; historical diagnostics are never part of the matrix."""
    groups = {(task, grade, b): {} for task in PLANS.values() for grade in GRADES for b in BASELINES}
    shared, set_hash = n21_rows.load()
    paired_settings = {}
    for row in rows:
        if row["status"] == "historical_diagnostic" or row.get("set_sha256") is None:
            continue
        key = (row["task"], row["grade"], row["baseline"])
        bucket = groups[key]
        row_id = row["row"]
        if (row["set_sha256"] != set_hash or row_id not in shared or
                row["row_sha256"] != signature.signature(shared[row_id])):
            raise ValueError(f"unknown N21 start condition for {row_id}")
        if row_id in bucket:
            raise ValueError(f"repeated row {row_id!r} for {key}")
        pair_key = (row["task"], row["grade"], row_id)
        settings = (row["start_key"], row["plan_hash"])
        if paired_settings.setdefault(pair_key, settings) != settings:
            raise ValueError(f"unmatched initial state or arm plan for {pair_key}")
        bucket[row_id] = row["status"]
    result = []
    for (task, grade, baseline), bucket in groups.items():
        other = BASELINES[1] if baseline == BASELINES[0] else BASELINES[0]
        paired = bucket.keys() & groups[task, grade, other].keys()
        result.append({"task": task, "grade": grade, "baseline": baseline, "planned_rows": len(shared),
                       "observed_rows": len(bucket), "paired_rows": len(paired),
                       "pass": sum(s == "dry_run_pass" for s in bucket.values()),
                       "fail": sum(s == "dry_run_fail" for s in bucket.values()),
                       "pending_limits": sum(s == "pending_limits" for s in bucket.values()),
                       "force_only": sum(s == "force_only" for s in bucket.values())})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*", help="completed run folders")
    parser.add_argument("--limits", type=Path, help="limits JSON; omit for force diagnostics")
    parser.add_argument("--summary", action="store_true", help="show planned, observed and paired rows by task and grade")
    args = parser.parse_args(argv)
    if not args.runs and not args.summary:
        parser.error("supply run directories or use --summary for the planned matrix")
    reports = [score_run(run, args.limits) for run in args.runs]
    for row in summarize(reports) if args.summary else reports:
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
