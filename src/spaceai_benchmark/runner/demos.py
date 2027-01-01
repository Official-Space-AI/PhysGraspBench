"""PG-T2 and PG-T3 demonstrations: which runs count, and the kept set.

A PG-T2 demonstration counts when it ran the full PG-T2 path at the protocol settings, was placed, its true F_jaw
never went over the limit it was given in the force window of N21 (first contact to the release step that starts
opening), and it held at least the floor of the task (tasks.py, hold_force) times that limit. A PG-T3 demonstration
counts when it passes the PG-T3 checks of n21.verdict (placed, force, hold band, at most three contact starts) under the
scaled limit of its own grade, and made at least two contacts before the lift: the touch and the grip. G2 and G3 feel the same, so
one of them counts only when it passes under the limits of both: else the choice would teach two answers to one touch.
Neither counts when it was made with another force card than those of this version.
The kept set is the first counted demonstrations in seed order, read only over the seeds from the first one up to the
first seed that has not finished, so the set does not depend on which GPU ran what: on PG-T2 the same number from each
band of protocol.DEMO_LIMIT_BANDS_PG_T2, protocol.DEMO_COUNT_PG_T2 in all, or protocol.DEMO_COUNT_PG_T3_PER_GRADE of
each PG-T3 grade. A band is read over its own seeds, and a grade over its own with a factor in
protocol.DEMO_LIMIT_FRACTION_PG_T3.

    python -m spaceai_benchmark.runner.demos RUN_DIR [RUN_DIR ...] [--kept kept.json] [--task PG-T3] [--need SEED]
                                              [--solver 60x16]

Exit code 0 when the kept set is complete, 1 when it is not yet. --need asks about one seed instead: 0 when
the kept set still needs it, 3 when its band or grade is complete without it.
"""

import argparse
import functools
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .. import protocol, tasks
from . import gripper, n21, n21_rows

# The touch and the grip; a direct grasp is allowed to a policy but is not a touch-first demonstration.
MIN_CONTACT_STARTS_PG_T3 = 2
# The protocol's solver: solver steps a frame x iterations.
PROTOCOL_SOLVER = f"{protocol.SOLVER_STEPS_PER_FRAME}x{protocol.SOLVER_ITERATIONS}"
SPECIES_CARD = Path(__file__).resolve().parents[1] / "data" / "cards" / "tofu.toml"
OTHER_CARD = "not made with a force card of this version"


@functools.cache
def card_hashes() -> dict:
    """{card id: sha256} of the grade cards, written from the species card as those of the frozen set are (freeze.grade_cards)."""
    from .. import freeze

    with tempfile.TemporaryDirectory() as d:
        return {card: sha for card, (_, sha) in freeze.grade_cards(SPECIES_CARD, d).items()}


def limits_to_pass(limit) -> tuple:
    """(lowest, highest) of the limits a run has to pass under, from the `limit` of its settings: the one it was given and, on PG-T3,
    those of the grades that feel the same."""
    if limit.get("task_id") != "PG-T3":
        return limit["limit_n"], limit["limit_n"]
    i = limit["limit_n"].index(limit["grade_limit_n"])
    of = [limit["limit_n"][j] for g in tasks.alike_grades("PG-T3") if i in g for j in g] or [limit["grade_limit_n"]]
    return min(of), max(of)


def solver_of(settings) -> str:
    """The solver a run was stepped with, "60x16" for 60 solver steps a frame of 16 iterations each."""
    s = settings["solver"]
    return f"{s.get('solver_steps_per_frame', s.get('substeps', protocol.SUBSTEPS))}x{s['iterations']}"


def hold_too_weak(task_id, hold_n, limit_n):
    """Why a hold turns a demonstration down, None when it is firm enough: the floor of the task, on the given limit."""
    floor = tasks.task(task_id).hold_force.band[0]
    return f"hold at {hold_n / limit_n:.2f} of the given limit" if hold_n < floor * limit_n else None


def accept(run_dir, solver=PROTOCOL_SOLVER) -> dict:
    """The verdict of one demonstration run folder, of a set made with `solver`."""
    d = Path(run_dir)
    run = json.loads((d / "run.json").read_text())
    st = run["settings"]
    demo = st.get("demo_start")
    out = {"run": d.name, "seed": demo["seed"] if demo else None, "accepted": False, "why": None,
           "solver": solver_of(st), "jaw_motion": st.get("control", {}).get("hold")}
    if demo is None:
        return {**out, "why": "not a demonstration run"}
    if (run.get("manifest") or {}).get("track", "privileged") != "privileged":
        # A DP check on a demonstration row starts like one but is not made by the servo.
        return {**out, "why": "not made by the demonstration servo"}
    if run.get("status") != "finished":
        return {**out, "why": f"status {run.get('status')!r}"}
    if (out["solver"], st["contact"]["kd"]) != (solver, protocol.CONTACT_KD):
        return {**out, "why": "not the protocol's solver and contact settings"}
    if out["jaw_motion"] != gripper.JAW_MOTION:
        return {**out, "why": "not made with jaws that move evenly"}
    if st["object"]["card_sha256"] != card_hashes().get(st["object"]["card"]):
        return {**out, "why": OTHER_CARD}
    limit = st["run"]["limit"]
    t3 = limit.get("task_id") == "PG-T3"
    limit_n = limit["grade_limit_n"] if t3 else limit["limit_n"]
    out.update(given_limit_n=limit_n, true_limit_n=limit["true_limit_n"],
               drawn_fraction=limit["drawn_fraction"], placed=run["result"].get("placed"))
    if t3:
        out.update(grade=n21_rows.demo_grade(demo["seed"]), given_limits_n=limit["limit_n"])
        if st["contact"]["ke_n_per_m"] != protocol.CONTACT_KE_N_PER_M:
            return {**out, "why": "not the protocol's solver and contact settings"}
        if st["object"]["card"] != out["grade"]:
            return {**out, "why": f"ran {st['object']['card']}, the seed's grade is {out['grade']}"}
    low, high = limits_to_pass(limit)
    with np.load(d / "fields.npz", allow_pickle=False) as f:
        phase = f["phase_names"][f["phase_index"]]
        try:
            m = n21.measurements(phase, f["width_planned_m"], f["force.jaw_normal_substeps_n"], low)
        except ValueError as exc:
            return {**out, "why": str(exc)}
    out.update(peak_n=m["peak_n"], over_limit_substeps=m["over_limit_substeps"], hold_median_n=m["hold_median_n"])
    if t3:
        out.update(contact_starts=m["contact_starts"], peak_phase=m["peak_phase"])
        checks = n21.verdict("PG-T3", m, low, out["placed"])
    weak = hold_too_weak("PG-T3" if t3 else "PG-T2", m["hold_median_n"], high)
    if out["placed"] is not True:
        out["why"] = "not placed"
    elif m["peak_n"] is None:
        out["why"] = "never touched"
    elif m["over_limit_substeps"]:
        out["why"] = f"over the given limit at {m['over_limit_substeps']} substeps"
    elif weak:
        out["why"] = weak
    elif t3 and not (checks["touch_ok"] and m["contact_starts"] >= MIN_CONTACT_STARTS_PG_T3):
        out["why"] = f"{m['contact_starts']} contact starts before the lift"
    else:
        out["accepted"] = True
    return out


def turned_down_since(v, settings):
    """Why an accepted verdict of an earlier version does not hold under the rules of this one, None when it does. The peak and the hold
    are in the verdict."""
    if settings["object"]["card_sha256"] != card_hashes().get(settings["object"]["card"]):
        return OTHER_CARD
    low, high = limits_to_pass(settings["run"]["limit"])
    if v["peak_n"] > low:
        return f"peak of {v['peak_n']:.2f} N over a limit it has to pass under, {low:.2f} N"
    return hold_too_weak("PG-T3" if "grade" in v else "PG-T2", v["hold_median_n"], high)


def accept_cached(run_dir, solver=PROTOCOL_SOLVER) -> dict:
    """accept, kept in the run folder as demo_verdict.json once the run has finished. The file is written for the solver
    the run used, so a set of another solver turns the run down without touching it."""
    path = Path(run_dir) / "demo_verdict.json"
    if path.exists():
        v = json.loads(path.read_text())
        # Older files do not name the solver (10 steps a frame of 800 iterations) or the jaw motion (not the even one).
        same = (v.get("solver", "10x800"), v.get("jaw_motion")) == (solver, gripper.JAW_MOTION)
        if not same:
            return accept(run_dir, solver)
        why = v["accepted"] and turned_down_since(v, json.loads((path.parent / "run.json").read_text())["settings"])
        return {**v, "accepted": False, "why": why} if why else v
    v = accept(run_dir, solver)
    ours = (v["solver"], v["jaw_motion"]) == (solver, gripper.JAW_MOTION)
    if ours and (v["why"] is None or not v["why"].startswith("status")):
        tmp = path.with_name(f".{path.name}.{os.getpid()}")
        tmp.write_text(json.dumps(v) + "\n")
        tmp.replace(path)  # other launchers may be reading it
    return v


def kept(verdicts, count=protocol.DEMO_COUNT_PG_T2, first=None, step=1, used=lambda seed: True) -> dict:
    """The kept demonstrations: counted ones in seed order, up to the first missing seed of first, first + step, ...

    Seeds that `used` turns down are passed over, whether they have a run or not.
    """
    by_seed = {v["seed"]: v for v in verdicts if v["seed"] is not None and used(v["seed"])}
    if first is None:
        first = min(by_seed, default=protocol.DEMO_SEEDS[0][1])
    out, seed = [], first
    while len(out) < count and (seed in by_seed or not used(seed)):
        if seed in by_seed and by_seed[seed]["accepted"]:
            out.append(by_seed[seed]["run"])
        seed += step
    return {"kept": out, "complete": len(out) == count, "seeds_read": [first, seed - step],
            "counted": sum(v["accepted"] for v in by_seed.values()), "runs": len(by_seed)}


def kept_by_limit(verdicts, count=protocol.DEMO_COUNT_PG_T2) -> dict:
    """The PG-T2 kept set: the first counted demonstrations of each band of given limits, `count` in all, in seed order.

    A band is read over its own seeds, so one that is complete does not wait for the others.
    """
    edges = protocol.DEMO_LIMIT_BANDS_PG_T2
    lo, _ = protocol.demo_seed_band("PG-T2")
    each, per = count // (len(edges) - 1), {}
    for i, name in enumerate(f"{a:.2f}-{b:.2f}" for a, b in zip(edges, edges[1:])):
        mine = [v for v in verdicts if v["seed"] is not None and n21_rows.demo_limit_band(v["seed"]) == i]
        per[name] = kept(mine, each, first=lo, used=lambda seed, i=i: n21_rows.demo_limit_band(seed) == i)
    return {"task": "PG-T2", "kept": sorted(r for k in per.values() for r in k["kept"]),
            "complete": all(k["complete"] for k in per.values()), "count_per_band": each, "bands": per,
            "counted": sum(k["counted"] for k in per.values()), "runs": sum(k["runs"] for k in per.values())}


def kept_by_grade(verdicts, count=protocol.DEMO_COUNT_PG_T3_PER_GRADE) -> dict:
    """The PG-T3 kept set: the first `count` counted demonstrations of each grade, listed in seed order.

    A grade's seeds are read from the start of the band, so a grade that is complete does not wait for the others and
    seeds nobody needed any more are not missing.
    Only seeds whose factor on the limits is in protocol.DEMO_LIMIT_FRACTION_PG_T3 are read; runs of other seeds are
    counted as `outside_range`.
    """
    lo, _ = protocol.demo_seed_band("PG-T3")
    grades = [n21_rows.demo_grade(lo + i) for i in range(len(n21_rows.PG_T3_GRADES))]
    per = {}
    for i, g in enumerate(grades):
        mine = [v for v in verdicts if v["seed"] is not None and n21_rows.demo_grade(v["seed"]) == g]
        per[g] = kept(mine, count, first=lo + i, step=len(grades), used=n21_rows.demo_seed_used)
        per[g]["outside_range"] = len(mine) - per[g]["runs"]
    return {"task": "PG-T3", "kept": sorted(r for k in per.values() for r in k["kept"]),
            "complete": all(k["complete"] for k in per.values()), "count_per_grade": count, "grades": per,
            "counted": sum(k["counted"] for k in per.values()), "runs": sum(k["runs"] for k in per.values())}


def read_verdicts(runs, solver=PROTOCOL_SOLVER) -> list:
    out = []
    for r in map(Path, runs):
        if (r / "run.json").exists():
            out.append(accept_cached(r, solver))
        elif (r / "FAILED").exists():
            # The launcher marks a run that stopped with an error, so the seed counts as tried, not as missing.
            out.append({"run": r.name, "seed": int(r.name.rsplit("-", 1)[1]), "accepted": False,
                        "why": "the run failed"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--kept", type=Path, help="write the kept set and every verdict here")
    ap.add_argument("--task", choices=("PG-T2", "PG-T3"), default="PG-T2")
    ap.add_argument("--solver", default=PROTOCOL_SOLVER, help="the solver the set is made with, e.g. 60x16; runs of "
                                                               "another one do not count (default: the protocol's)")
    ap.add_argument("--need", type=int, help="exit 3 when this seed's band of limits (PG-T3: its grade) is complete")
    a = ap.parse_args(argv)
    verdicts = read_verdicts(a.runs, a.solver)
    if a.task == "PG-T2":
        k = kept_by_limit(verdicts)
        if a.need is not None:
            return 3 if list(k["bands"].values())[n21_rows.demo_limit_band(a.need)]["complete"] else 0
        for name, x in k["bands"].items():
            print(f"limit {name}: {x['counted']} of {x['runs']} runs count; kept {len(x['kept'])} of "
                  f"{k['count_per_band']} over seeds {x['seeds_read']}")
        print(f"{k['counted']} of {k['runs']} runs count; kept {len(k['kept'])}"
              f"{'' if k['complete'] else ' (not complete)'}")
    else:
        k = kept_by_grade(verdicts)
        if a.need is not None:
            return 3 if k["grades"][n21_rows.demo_grade(a.need)]["complete"] else 0
        for g, x in k["grades"].items():
            why = {}
            for v in verdicts:
                if n21_rows.demo_grade(v["seed"]) == g and n21_rows.demo_seed_used(v["seed"]) and not v["accepted"]:
                    key = v["why"].split(" at ")[0]
                    why[key] = why.get(key, 0) + 1
            print(f"{g}: {x['counted']} of {x['runs']} runs count; kept {len(x['kept'])} of {k['count_per_grade']} over "
                  f"seeds {x['seeds_read']}; rejected {why}; {x['outside_range']} more runs outside the factor range")
        print(f"{k['counted']} of {k['runs']} runs count; kept {len(k['kept'])}{'' if k['complete'] else ' (not complete)'}")
    if a.kept:
        a.kept.write_text(json.dumps({**k, "solver": a.solver, "verdicts": verdicts}, indent=1) + "\n")
    return 0 if k["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
