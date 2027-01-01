"""E4, the solver robustness check: which rows, which replays, and how their verdicts compare.

Each E4 row's record is replayed open-loop, its recorded jaw commands from the same frozen start state
(runner/replay.py), four times: unchanged as the control, contact stiffness ke x 0.5 and x 2 (on the model and every
shape) and solver iterations doubled. A verdict change is counted against the control of the same row, not against the
record, so device and replay error do not read as solver sensitivity.

    python -m spaceai_benchmark.e4 rows FROZEN_DIR [--policies ...]
    python -m spaceai_benchmark.e4 jobs FROZEN_DIR --policies ... --sources ... --out-root OUT [--shard K/N]
    python -m spaceai_benchmark.e4 compare FROZEN_DIR --policies ... --sources ... --out-root OUT --limits L
    python -m spaceai_benchmark.e4 judge RECORD CONTROL [VARIANT ...] --limits L

`--policies` is `TASK:POLICY,...` or a mode: `v1.0` (protocol.ROBUST_POLICIES_V1_0) or `dp` (protocol.ROBUST_DP_POLICIES). `--sources` is
`TASK:POLICY=ROOT,...` (or `TASK=ROOT` for every policy of a task): the evaluation root whose
`<policy>-s0/runs/<row_id>/` holds the records. A replay goes to
`OUT/<policy>-s0/<variant>/runs/<row_id>/`.

The verdicts here apply the rules of eval protocol section 2 to the run folders: the force window with its reopen
guard, valid substeps by pad balance (0-45) and the runner's placement, as runner/n21.py does until the
scorers are in; the arithmetic follows pgb-t2-v1. The same judge reads the control and the perturbed replays.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import freeze, frozen, limits, protocol, stats, tasks

CONTROL = "control"
PERTURBATIONS = tuple(f"ke_x{f:g}" for f in protocol.ROBUST_CONTACT_KE_FACTORS) + (
    f"iter_x{protocol.ROBUST_ITERATION_FACTOR:g}",)
VARIANTS = (CONTROL, *PERTURBATIONS)
MODES = {"v1.0": protocol.ROBUST_POLICIES_V1_0, "dp": protocol.ROBUST_DP_POLICIES}
DP_PAIR = ("dp-vision", "dp-touch")
# Pad balance slack and the smallest setpoint move, as pgb-t2-v1 declares them.
BALANCE_SLACK_N = 0.1
SETPOINT_MOVE_M = 1.0e-7
# The same-device repeat spread of the force (two runs of one row on one H200); the control replay is
# expected inside it, and each control is reported against it.
REPEAT_SPREAD_N = 1.0e-6
SUCCESS, FAIL, FORCE_NOT_VALID = "success", "fail", "force_not_valid"
MANIFEST = "e4_manifest.json"


# ----- Variants -----


def variant_values(name):
    """(contact ke [N/m], solver iterations) of a variant, from the protocol's nominal values."""
    if name == CONTROL:
        return protocol.CONTACT_KE_N_PER_M, protocol.SOLVER_ITERATIONS
    for f in protocol.ROBUST_CONTACT_KE_FACTORS:
        if name == f"ke_x{f:g}":
            return protocol.CONTACT_KE_N_PER_M * f, protocol.SOLVER_ITERATIONS
    if name == f"iter_x{protocol.ROBUST_ITERATION_FACTOR:g}":
        return protocol.CONTACT_KE_N_PER_M, int(round(protocol.SOLVER_ITERATIONS * protocol.ROBUST_ITERATION_FACTOR))
    raise ValueError(f"unknown E4 variant {name!r}; one of {', '.join(VARIANTS)}")


# ----- Rows -----


def _cell(task_id, cell_name):
    t = tasks.task(task_id)
    return next(c for c in t.cells if c.name == cell_name)


def _setting(row):
    return row.get("start_setting_id") if row.get("start_setting_id") is not None else row["seed"]


def pick(cell_rows, cell, n):
    """The E4 rows of one cell: the first rows in frozen order, as many of each object, whole start settings.

    A cell with object_rule "each" (PG-T3) gives every start setting one row per object, so it takes the first
    n / objects start settings whole; a "cycle" cell (GA-P) takes the first n / objects rows of each object.
    """
    objs = list(cell.objects)
    if n % len(objs):
        raise ValueError(f"{cell.name}: {n} rows do not split evenly over {len(objs)} objects")
    per = n // len(objs)
    if cell.object_rule == "each":
        order = []
        for r in cell_rows:
            if _setting(r) not in order:
                order.append(_setting(r))
        keep = set(order[:per])
        out = [r for r in cell_rows if _setting(r) in keep]
    else:
        out, taken = [], {o: 0 for o in objs}
        for r in cell_rows:
            if taken.get(r["card_id"], per) < per:
                taken[r["card_id"]] += 1
                out.append(r)
    got = {o: sum(r["card_id"] == o for r in out) for o in objs}
    if len(out) != n or any(v != per for v in got.values()):
        raise ValueError(f"{cell.name}: the frozen rows give {got}, E4 needs {per} of each")
    return out


def select_rows(frozen_dir, task_ids=None):
    """The E4 rows (protocol.ROBUST_ROWS, protocol.ROBUST_ROW_RULE) after checking each row file; (rows, set sha)."""
    frozen_dir = Path(frozen_dir)
    man = json.loads((frozen_dir / "manifest.json").read_text(encoding="utf-8"))
    if man.get("schema") != freeze.FROZEN_SET_SCHEMA:
        raise ValueError(f"{frozen_dir}: not a frozen set")
    out = []
    for task_id, cell_name, n in protocol.ROBUST_ROWS:
        if task_ids is not None and task_id not in task_ids:
            continue
        entry = next((c for c in man["cells"] if (c["task"], c["cell"]) == (task_id, cell_name)), None)
        if entry is None:
            raise KeyError(f"the frozen set has no {task_id} {cell_name}")
        cell_rows = frozen.read_rows(frozen_dir / task_id.lower() / entry["rows_file"]["file"], entry["rows_file"])
        for r in pick(cell_rows, _cell(task_id, cell_name), n):
            out.append({"task": task_id, "cell": cell_name, "row_id": r["row_id"], "card_id": r["card_id"],
                        "grade": r["grade"], "start_setting": _setting(r)})
    return out, man["frozen_set_sha256"]


# ----- Policies, sources, jobs -----


def parse_policies(text):
    """((task, policy), ...) from a mode name or `TASK:POLICY,...`."""
    if text in MODES:
        return tuple(MODES[text])
    out = []
    for item in text.split(","):
        task_id, sep, policy = item.strip().partition(":")
        if not sep or task_id not in protocol.TASK_IDS or not policy:
            raise ValueError(f"policy {item!r} is not TASK:POLICY (or a mode: {', '.join(MODES)})")
        out.append((task_id, policy))
    if len(set(out)) != len(out):
        raise ValueError(f"policies listed twice: {text}")
    return tuple(out)


def parse_sources(text, policies):
    """{(task, policy): evaluation root} from `TASK:POLICY=ROOT` or `TASK=ROOT` items; every policy needs one."""
    given = {}
    for item in filter(None, (s.strip() for s in (text or "").split(","))):
        key, sep, root = item.partition("=")
        if not sep or not root:
            raise ValueError(f"source {item!r} is not TASK:POLICY=ROOT or TASK=ROOT")
        given[key] = root
    out = {}
    for task_id, policy in policies:
        root = given.get(f"{task_id}:{policy}", given.get(task_id))
        if root is None:
            raise ValueError(f"no source root for {task_id}:{policy}")
        out[(task_id, policy)] = root
    return out


def source_run(root, policy, row_id):
    return Path(root) / f"{policy}-s0" / "runs" / row_id


def replay_run(out_root, policy, variant, row_id):
    return Path(out_root) / f"{policy}-s0" / variant / "runs" / row_id


def entries(rows, policies, sources, out_root):
    """Every replay: policy by policy, row by row in E4 order, the four variants of a row together. The variants turn
    by one place per row, so that shards taking every N-th entry each get a share of the dearer doubled-iteration
    replays."""
    out = []
    for task_id, policy in policies:
        for r in rows:
            if r["task"] != task_id:
                continue
            turn = (len(out) // len(VARIANTS)) % len(VARIANTS)
            for v in VARIANTS[turn:] + VARIANTS[:turn]:
                out.append({**r, "policy": policy, "variant": v,
                            "source": str(source_run(sources[(task_id, policy)], policy, r["row_id"])),
                            "out": str(replay_run(out_root, policy, v, r["row_id"]))})
    return out


def shard(items, k, n):
    if not 0 <= k < n:
        raise ValueError(f"shard {k}/{n}: need 0 <= K < N")
    return [e for i, e in enumerate(items) if i % n == k]


def plan(frozen_dir, policies, sources, out_root):
    """The E4 manifest: rows, policies, sources and variants with their settings (written once per output root)."""
    tasks_used = {t for t, _ in policies}
    rows, set_sha = select_rows(frozen_dir, tasks_used)
    return {
        "schema": "spaceai-e4-manifest-v1",
        "frozen_set_sha256": set_sha,
        "row_rule": protocol.ROBUST_ROW_RULE,
        "rows": [r["row_id"] for r in rows],
        "policies": [f"{t}:{p}" for t, p in policies],
        "sources": {f"{t}:{p}": str(sources[(t, p)]) for t, p in policies},
        "variants": {v: dict(zip(("contact_ke_n_per_m", "iterations"), variant_values(v))) for v in VARIANTS},
        "replay": "open-loop: the record's jaw command at every policy step, from its frozen start state",
        "device": protocol.ROBUST_DEVICE,
        "replays": len(entries(rows, policies, sources, out_root)),
    }


# ----- The verdict of one run folder -----


class NotJudged(ValueError):
    """A run folder that has no finished run to judge."""


def finished(run_dir):
    p = Path(run_dir) / "run.json"
    return p.exists() and json.loads(p.read_text()).get("status") == "finished"


def force_window(f_jaw, setpoint_m, place2_start):
    """The force window: first pad contact through the substep before the first outward setpoint move
    from the second place waypoint on; an inward move after that reopens it. Returns (mask, start)."""
    f = np.asarray(f_jaw, dtype=float)
    sp = np.asarray(setpoint_m, dtype=float)
    n = len(f)
    mask = np.zeros(n, dtype=bool)
    hits = np.flatnonzero((f > protocol.PAD_CONTACT_THRESHOLD_N).any(axis=1))
    if not hits.size:
        return mask, None
    start = int(hits[0])
    mask[start:] = True
    d = np.zeros(n)
    d[1:] = np.diff(sp)
    outward, inward = d > SETPOINT_MOVE_M, d < -SETPOINT_MOVE_M
    k0 = max(start + 1, n if place2_start is None else int(place2_start))
    is_open, closed_at = True, None
    for k in (np.flatnonzero((outward | inward)[k0:]) + k0).tolist():
        if is_open and outward[k]:
            is_open, closed_at = False, k
        elif not is_open and inward[k]:
            is_open = True
            mask[closed_at:k] = False
    if not is_open:
        mask[closed_at:] = False
    return mask, start


def centroid_accel(centroid, fps):
    """|a| per frame by a second central difference of the frame-end centroid, as the record gives it."""
    x = np.asarray(centroid, dtype=float)
    a = np.full(len(x), np.nan)
    if len(x) >= 3:
        a[1:-1] = np.linalg.norm((x[2:] - 2.0 * x[1:-1] + x[:-2]) * fps * fps, axis=1)
        a[0], a[-1] = a[1], a[-2]
    return a


def substep_validity(f_jaw, accel, support_n, other_n, mass_kg, mu):
    """Pad balance: |F_L - F_R| <= M|a| + 0.1 N + mu N_support + sqrt(1 + mu^2) N_other."""
    f = np.asarray(f_jaw, dtype=float)
    imbalance = np.abs(f[:, 0] - f[:, 1])
    bound = (mass_kg * np.abs(accel) + BALANCE_SLACK_N + mu * np.asarray(support_n)
             + math.sqrt(1.0 + mu * mu) * np.asarray(other_n))
    with np.errstate(invalid="ignore"):
        return (imbalance <= bound) & np.isfinite(imbalance) & np.isfinite(bound)


def contact_starts(f_jaw_max, phase):
    """Pad contact starts before the lift waypoint (runner/n21.py)."""
    lift = np.flatnonzero(np.asarray(phase) == "lift")
    end = int(lift[0]) if lift.size else len(phase)
    on = np.flatnonzero(np.asarray(f_jaw_max)[:end] > protocol.PAD_CONTACT_THRESHOLD_N)
    return 0 if not on.size else 1 + int(np.count_nonzero(np.diff(on) > protocol.CONTACT_BREAK_SUBSTEPS))


def verdict(task_id, *, finite, placed, eligible, limit_n, peak_valid, over_valid, over_invalid, window_any,
            hold_n=None, starts=None):
    """(verdict, failure class) of PG-T2 or PG-T3 from the force numbers and the placement (eval protocol 2)."""
    if not finite:
        return FAIL, "non_finite"
    if not window_any:
        return FAIL, "never_contacted"
    if eligible and over_valid:
        return FAIL, "over_limit"
    if not placed:
        return FAIL, "not_placed"
    t = tasks.task(task_id)
    if t.hold_force is not None and eligible:
        lo, _ = t.hold_force.band
        if hold_n is None or hold_n < lo * limit_n:
            return FAIL, "hold_below_band"
    if t.touch_rule is not None and eligible and starts > t.touch_rule.max_contact_starts:
        return FAIL, "contact_starts"
    if eligible and over_invalid:
        return FORCE_NOT_VALID, None
    return SUCCESS, None


def judge(run_dir, limits_data, partial_ok=False):
    """The verdict and force numbers of one finished frozen-row run folder (an evaluation run or a replay)."""
    run_dir = Path(run_dir)
    if not finished(run_dir):
        raise NotJudged(f"{run_dir}: no finished run")
    run = json.loads((run_dir / "run.json").read_text())
    st = run["settings"]
    fs = st.get("frozen_start")
    if fs is None:
        raise NotJudged(f"{run_dir}: not a frozen-row run")
    row = fs["row"]
    task_id, cell = row["task"], _cell(row["task"], row["cell"])
    sub, fps = int(st["solver"]["substeps"]), int(st["solver"]["fps"])
    with np.load(run_dir / "fields.npz", allow_pickle=False) as f:
        F = np.asarray(f["force.jaw_normal_substeps_n"], dtype=float)
        phase = np.asarray(f["phase_names"])[f["phase_index"]]
        setpoint = np.asarray(f["width_planned_m"], dtype=float)
        kind = np.asarray(f["slot_kind"])
        normal = np.asarray(f["diag.slot_normal_sum_n"], dtype=float)
        com = np.asarray(f["diag.object_com_m"], dtype=float)
    n = len(F)
    expected = round(sum(s["duration_s"] for s in run["prototype"]["arm_plan"]["segments"]) * fps * sub)
    partial = n != expected
    if partial and not partial_ok:
        raise NotJudged(f"{run_dir}: {n} substeps, the route has {expected}")
    support = normal[:, kind == "support"].sum(axis=1)
    other = normal[:, kind == "link"].sum(axis=1)
    accel = np.repeat(centroid_accel(com[sub - 1::sub], fps), sub)[:n]
    if len(accel) < n:
        accel = np.concatenate([accel, np.full(n - len(accel), np.nan)])
    finite = bool(np.isfinite(F).all() and np.isfinite(com).all())
    entry = limits.entry(limits_data, row["species"], row["grade"])
    role, limit_n = limits.role(entry), limits.scoring_limit(entry)
    if limit_n is not None:
        limit_n *= limits.share_of(row)  # the limit the row gave the policy, which it is scored on
    eligible = bool(cell.force_scored) and role != limits.ROLE_FORCE_ONLY
    place2 = np.flatnonzero(phase == "release")
    win, _ = force_window(F, setpoint, int(place2[0]) if place2.size else None)
    valid = substep_validity(F, accel, support, other, float(row["mass_kg"]), float(row["mu"]))
    fj = F.max(axis=1)
    wv = win & valid
    with np.errstate(invalid="ignore"):
        over = fj > (limit_n if limit_n is not None else np.inf)
    hold = (phase == "hold") & wv
    out = {
        "run": str(run_dir), "task": task_id, "cell": row["cell"], "row_id": row["row_id"], "grade": row["grade"],
        "policy": run["manifest"]["policy"], "replay": (run.get("replay") or {}).get("variant"),
        "device_gpu": run["device"]["gpu"], "partial": partial, "finite": finite,
        "placed": run["result"].get("placed") is True, "eligible": eligible, "limit_n": limit_n, "limit_role": role,
        "peak_valid_n": float(fj[wv].max()) if wv.any() and np.isfinite(fj[wv]).any() else None,
        "peak_raw_n": float(np.nanmax(fj[win])) if win.any() and np.isfinite(fj[win]).any() else None,
        "n_window": int(win.sum()), "n_invalid_window": int((win & ~valid).sum()),
        "n_over_valid": int((wv & over).sum()), "n_over_invalid": int((win & ~valid & over).sum()),
        "hold_force_n": float(np.median(fj[hold])) if hold.any() else None,
        "contact_starts": contact_starts(fj, phase),
    }
    if partial:
        out.update(verdict=None, failure=None)
        return out
    out["verdict"], out["failure"] = verdict(
        task_id, finite=finite, placed=out["placed"], eligible=eligible, limit_n=limit_n,
        peak_valid=out["peak_valid_n"], over_valid=out["n_over_valid"] > 0, over_invalid=out["n_over_invalid"] > 0,
        window_any=bool(win.any()), hold_n=out["hold_force_n"], starts=out["contact_starts"])
    return out


def force_difference(run_a, run_b):
    """Largest |F_jaw| difference between two runs over the substeps both have (the replay error of a control)."""
    with np.load(Path(run_a) / "fields.npz") as a, np.load(Path(run_b) / "fields.npz") as b:
        fa, fb = a["force.jaw_normal_substeps_n"], b["force.jaw_normal_substeps_n"]
        k = min(len(fa), len(fb))
        return float(np.abs(fa[:k] - fb[:k]).max()) if k else None


# ----- Comparison -----


def _failed(run_dir):
    return (Path(run_dir) / "FAILED").exists()


def delta(control, perturbed):
    """The peak deviation of one row and policy: max over the perturbations of |log10(peak / control peak)|, or a flag:
    a failed perturbed run, a force window with no valid substep, or a zero peak."""
    if control is None or any(perturbed.get(v) is None for v in PERTURBATIONS):
        return None, "missing"
    if any(p == "failed" or not p["finite"] for p in perturbed.values()):
        return None, "failed_perturbed_run"
    peaks = [control["peak_valid_n"]] + [perturbed[v]["peak_valid_n"] for v in PERTURBATIONS]
    if any(p is None for p in peaks):
        return None, "no_valid_peak"
    if any(p <= 0.0 for p in peaks):
        return None, "zero_peak"
    return max(abs(math.log10(p / peaks[0])) for p in peaks[1:]), None


def compare_pair(original, replays, original_dir=None, control_dir=None):
    """One row and policy: flips against the control, the peak deviation, and the control against the record."""
    control = replays.get(CONTROL)
    control = None if control == "failed" else control
    flips = {}
    for v in PERTURBATIONS:
        r = replays.get(v)
        if control is None or r is None:
            flips[v] = None
        elif r == "failed":
            flips[v] = control["verdict"] != FAIL
        else:
            flips[v] = r["verdict"] != control["verdict"]
    d, flag = delta(control, {v: replays.get(v) for v in PERTURBATIONS})
    err = None
    if original is not None and control is not None:
        po, pc = original["peak_valid_n"], control["peak_valid_n"]
        err = {"same_verdict": original["verdict"] == control["verdict"],
               "peak_diff_n": None if po is None or pc is None else abs(po - pc),
               "max_force_diff_n": (force_difference(original_dir, control_dir)
                                    if original_dir and control_dir else None)}
    return {"flips": flips, "delta": d, "delta_flag": flag, "replay_error": err}


def _share(k, n):
    return None if not n else k / n


def flip_summary(pairs):
    """Verdict changes against the control, overall and per grade, against 2 % and 5 %."""
    tot = {"n": 0, "flips": 0, "missing": 0}
    grades, by_variant, by_policy = {}, {v: {"n": 0, "flips": 0} for v in PERTURBATIONS}, {}
    for p in pairs:
        g = grades.setdefault(p["grade"], {"n": 0, "flips": 0})
        a = by_policy.setdefault(f"{p['task']}:{p['policy']}", {"n": 0, "flips": 0, "controls": {}})
        control = p["replays"].get(CONTROL)
        if control is not None:
            said = FAIL if control == "failed" else control["verdict"]
            a["controls"][said] = a["controls"].get(said, 0) + 1
        for v, flip in p["flips"].items():
            if flip is None:
                tot["missing"] += 1
                continue
            for bucket in (tot, g, by_variant[v], a):
                bucket["n"] += 1
                bucket["flips"] += int(flip)
    for b in (tot, *grades.values(), *by_variant.values(), *by_policy.values()):
        b["share"] = _share(b["flips"], b["n"])
    over_all = tot["share"] is not None and tot["share"] > protocol.ROBUST_FLIP_LIMIT_ALL
    over_grades = sorted(g for g, b in grades.items()
                         if b["share"] is not None and b["share"] > protocol.ROBUST_FLIP_LIMIT_PER_GRADE)
    status = "fail" if over_all or over_grades else ("incomplete" if tot["missing"] or not tot["n"] else "pass")
    return {"overall": tot, "per_grade": grades, "per_variant": by_variant, "per_policy": by_policy,
            "limits": {"overall": protocol.ROBUST_FLIP_LIMIT_ALL, "per_grade": protocol.ROBUST_FLIP_LIMIT_PER_GRADE},
            "over_overall": over_all, "over_grades": over_grades, "status": status,
            "consequences": consequences(over_all, over_grades, {p["task"] for p in pairs})}


def consequences(over_all, over_grades, task_ids):
    """What happens to the cells when E4 goes over its limits."""
    out = []
    if over_all:
        out.append("E4 over 2 % overall: every PG-T2 force score (Train, Train at half the limit, GA-P) and PG-T3 Train go "
                   "non-headline, marked \"robustness check failed\"; the motion stays as the PG-T1 score")
    for g in over_grades:
        if g == "G3":
            out.append("G3 over 5 %: PG-T2 Train, whole and half limit, gives motion (PG-T1) and force records only; PG-T2 is scored from "
                       "GA-P alone, partial")
        else:
            out.append(f"{g} over 5 %: its 30 GA-P rows give motion and force records only; GA-P is scored on the other "
                       "grade's 30 rows with n stated (both grades: GA-P non-headline)")
        if "PG-T3" in task_ids:
            out.append(f"{g} over 5 %: PG-T3 Train goes non-headline, per-grade results as a reference column")
    return out


def delta_summary(pairs):
    """The peak deviation per grade and per cell: count, median, p90, max, and the flagged pairs."""
    out = {}
    for key in ("grade", "cell"):
        groups = {}
        for p in pairs:
            groups.setdefault(p[key] if key == "grade" else f"{p['task']} {p['cell']}", []).append(p)
        out[key] = {}
        for name, ps in sorted(groups.items()):
            d = np.array([p["delta"] for p in ps if p["delta"] is not None])
            out[key][name] = {"n": int(d.size), "flagged": sum(p["delta_flag"] not in (None, "missing") for p in ps),
                              "missing": sum(p["delta_flag"] == "missing" for p in ps),
                              "median": float(np.median(d)) if d.size else None,
                              "p90": float(np.percentile(d, 90)) if d.size else None,
                              "max": float(d.max()) if d.size else None}
    return out


def replay_error_summary(pairs):
    errs = [p["replay_error"] for p in pairs if p["replay_error"] is not None]
    peak = [e["peak_diff_n"] for e in errs if e["peak_diff_n"] is not None]
    force = [e["max_force_diff_n"] for e in errs if e["max_force_diff_n"] is not None]
    return {"pairs": len(errs), "verdict_differs": sum(not e["same_verdict"] for e in errs),
            "peak_diff_max_n": max(peak) if peak else None,
            "max_force_diff_max_n": max(force) if force else None,
            "over_repeat_spread": sum(v > REPEAT_SPREAD_N for v in force), "repeat_spread_n": REPEAT_SPREAD_N}


def paired_touch_vs_vision(vision, touch, units):
    """Touch minus vision success rate on the same rows, its paired bootstrap interval by start setting and the exact
    McNemar p (protocol section 10): (difference, lower, upper, p)."""
    if not len(units) or len(vision) != len(units) or len(touch) != len(units):
        raise ValueError("need one vision, one touch and one start setting per row")
    strata = {"e4": {}}
    for v, t, u in zip(vision, touch, units):
        strata["e4"].setdefault(u, []).append((int(bool(t)), int(bool(v))))
    out = stats.paired_compare(strata)
    lo, hi = out["bootstrap"]["interval"]
    return out["bootstrap"]["diff"], lo, hi, out["mcnemar_p"]


def dp_comparison(pairs):
    """dp-touch against dp-vision on the E4 rows under the record, the control and each perturbation: the success
    difference with its paired bootstrap interval by start setting and McNemar p. It holds when every
    perturbation keeps the control's sign and significance."""
    by = {}
    for p in pairs:
        by.setdefault(p["row_id"], {})[p["policy"]] = p
    out = {}
    for setting in ("original", CONTROL, *PERTURBATIONS):
        a, b, units = [], [], []
        for row_id, pol in by.items():
            if not all(k in pol for k in DP_PAIR):
                continue
            vs = [pol[k]["original"] if setting == "original" else pol[k]["replays"].get(setting) for k in DP_PAIR]
            if any(v is None or v == "failed" for v in vs):
                continue
            a.append(vs[0]["verdict"] == SUCCESS)
            b.append(vs[1]["verdict"] == SUCCESS)
            units.append(pol[DP_PAIR[0]]["start_setting"])
        if not a:
            out[setting] = None
            continue
        diff, lo, hi, p = paired_touch_vs_vision(a, b, units)
        out[setting] = {"n": len(a), "vision": int(sum(a)), "touch": int(sum(b)), "diff": diff, "ci95": [lo, hi],
                        "significant": bool(lo > 0 or hi < 0), "sign": int(np.sign(diff)), "mcnemar_p": p}
    ref = out.get(CONTROL)
    keeps = None
    if ref is not None and all(out.get(v) is not None for v in PERTURBATIONS):
        keeps = all(out[v]["sign"] == ref["sign"] and out[v]["significant"] == ref["significant"] for v in PERTURBATIONS)
    return {"settings": out, "reference": CONTROL, "keeps_sign_and_significance": keeps}


def collect(frozen_dir, policies, sources, out_root, limits_path, allow_other_device=False):
    """Judge every record and replay of the E4 plan and compare them; returns the report."""
    rows, set_sha = select_rows(frozen_dir, {t for t, _ in policies})
    data, digest = limits.load(limits_path)
    pairs, devices, other_device = [], set(), []
    for task_id, policy in policies:
        for r in rows:
            if r["task"] != task_id:
                continue
            src = source_run(sources[(task_id, policy)], policy, r["row_id"])
            original = judge(src, data) if finished(src) else None
            replays, dirs = {}, {}
            for v in VARIANTS:
                d = replay_run(out_root, policy, v, r["row_id"])
                dirs[v] = d
                if finished(d):
                    j = judge(d, data)
                    rep = json.loads((d / "run.json").read_text())["replay"]
                    if not rep["same_device_type"]:
                        other_device.append(str(d))
                        if not allow_other_device:
                            raise ValueError(f"{d}: replayed on {rep['gpu']}, the record ran on {rep['source_gpu']}")
                    devices.add(j["device_gpu"])
                    replays[v] = j
                elif _failed(d):
                    replays[v] = "failed"
            if original is not None:
                devices.add(original["device_gpu"])
            pairs.append({**r, "policy": policy, "original": original, "replays": replays,
                          **compare_pair(original, replays, src if original else None,
                                         dirs[CONTROL] if isinstance(replays.get(CONTROL), dict) else None)})
    report = {
        "schema": "spaceai-e4-report-v1", "frozen_set_sha256": set_sha, "limits_version": data["version"],
        "limits_sha256": digest, "policies": [f"{t}:{p}" for t, p in policies], "variants": list(VARIANTS),
        "devices": sorted(devices), "other_device_runs": other_device,
        "judge": "eval protocol 2 on run folders (window guard 0-46, pad balance 0-45, runner placement)",
        "flips": flip_summary(pairs), "delta": delta_summary(pairs), "replay_error": replay_error_summary(pairs),
        "pairs": pairs,
    }
    if len(devices) > 1:
        report["flips"]["status"] = "mixed_devices"
    if any(p in policies for p in protocol.ROBUST_DP_POLICIES):
        report["dp_comparison"] = dp_comparison(pairs)
    return report


# ----- Command line -----


def judge_runs(paths, limits_path):
    """The judgement of each run folder, and for each one after the first the peak deviation against the first: the smoke
    check of a control and a variant against their record."""
    data, _ = limits.load(limits_path)
    out = [judge(p, data, partial_ok=True) for p in paths]
    base = out[0]
    for j, p in zip(out[1:], paths[1:]):
        a, b = base["peak_valid_n"], j["peak_valid_n"]
        j["log10_peak_ratio_to_first"] = None if not a or not b else math.log10(b / a)
        j["same_verdict_as_first"] = j["verdict"] == base["verdict"]
        j["max_force_diff_to_first_n"] = force_difference(paths[0], p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    plans = {}
    for name in ("rows", "jobs", "plan", "compare"):
        p = sub.add_parser(name)
        p.add_argument("frozen_dir")
        p.add_argument("--policies", default="v1.0", help=f"a mode ({', '.join(MODES)}) or TASK:POLICY,...")
        plans[name] = p
    for name in ("jobs", "plan", "compare"):
        plans[name].add_argument("--sources", default="", help="TASK:POLICY=ROOT or TASK=ROOT, comma separated")
        plans[name].add_argument("--out-root", required=True,
                                 help="where the replays go: OUT/<policy>-s0/<variant>/runs/<row_id>/")
    plans["jobs"].add_argument("--shard", default="0/1", help="K/N, the entries whose place is K mod N")
    plans["compare"].add_argument("--limits", required=True, help="the limits file to score with")
    plans["compare"].add_argument("--report", help="write the report JSON here")
    plans["compare"].add_argument("--allow-other-device", action="store_true",
                                  help="accept replays on another GPU type than their record (probes; never headline)")
    j = sub.add_parser("judge", help="judge run folders; the later ones are compared with the first")
    j.add_argument("runs", nargs="+")
    j.add_argument("--limits", required=True)
    j.add_argument("--expect-same", action="store_true",
                   help="exit 1 unless every later run has the first's verdict and its force within the repeat spread "
                        f"({REPEAT_SPREAD_N:g} N): a control against its record")
    a = ap.parse_args(argv)
    try:
        if a.command == "judge":
            out = judge_runs(a.runs, a.limits)
            for r in out:
                print("JUDGE", json.dumps(r, default=float))
            if a.expect_same:
                if len(out) < 2:
                    print("NOTHING TO COMPARE")
                    return 1
                bad = [r["run"] for r in out[1:] if not r["same_verdict_as_first"]
                       or r["max_force_diff_to_first_n"] is None or r["max_force_diff_to_first_n"] > REPEAT_SPREAD_N]
                print("SAME" if not bad else f"DIFFERS {' '.join(bad)}")
                return 1 if bad else 0
            return 0
        policies = parse_policies(a.policies)
        if a.command == "rows":
            rows, set_sha = select_rows(a.frozen_dir, {t for t, _ in policies})
            for r in rows:
                print(r["task"], r["cell"], r["row_id"], r["card_id"], r["grade"])
            print(json.dumps({"frozen_set_sha256": set_sha, "rows": len(rows)}), file=sys.stderr)
            return 0
        sources = parse_sources(a.sources, policies)
        if a.command == "plan":
            print(json.dumps(plan(a.frozen_dir, policies, sources, a.out_root), indent=1, sort_keys=True))
            return 0
        if a.command == "jobs":
            k, _, n = a.shard.partition("/")
            rows, set_sha = select_rows(a.frozen_dir, {t for t, _ in policies})
            mine = shard(entries(rows, policies, sources, a.out_root), int(k), int(n))
            for e in mine:
                print(e["policy"], e["variant"], f"{e['task']}/{e['cell']}", e["row_id"], e["card_id"], e["source"],
                      e["out"])
            print(json.dumps({"frozen_set_sha256": set_sha, "rows": len(rows), "shard": a.shard,
                              "entries": len(mine)}), file=sys.stderr)
            return 0
        report = collect(a.frozen_dir, policies, sources, a.out_root, a.limits, a.allow_other_device)
    except (KeyError, ValueError, OSError, frozen.FrozenSetChanged) as exc:
        print(f"[e4] {exc}", file=sys.stderr)
        return 2
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1, default=float) + "\n")
    f = report["flips"]
    print("E4", json.dumps({"status": f["status"], "overall": f["overall"], "per_grade": f["per_grade"],
                            "per_policy": f["per_policy"], "consequences": f["consequences"], "replay_error": report["replay_error"],
                            "devices": report["devices"]}, default=float))
    print("peak deviation", json.dumps(report["delta"]["grade"], default=float))
    if "dp_comparison" in report:
        dp = report["dp_comparison"]
        print("DP", json.dumps({"keeps": dp["keeps_sign_and_significance"],
                                **{k: v and {"diff": v["diff"], "ci95": v["ci95"], "n": v["n"]}
                                   for k, v in dp["settings"].items()}}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
