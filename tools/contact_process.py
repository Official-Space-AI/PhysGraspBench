#!/usr/bin/env python3
"""How hard a policy pressed: contact process metrics of PG-T2 and PG-T3 episodes, one line an episode (docs/contact_process.md).

    python tools/contact_process.py FOLDER [FOLDER ...] --limits limits/limits_20261224_press.json [--json OUT.json] [--markdown OUT.md]

A FOLDER is the --out folder of run_benchmark.py, a folder of format 2.1 records (*.parquet), or a runner folder with run.json and
fields.npz. The table goes to the standard output. The force, its window, the limit and the verdict are those of the scorers
(pgb_t2.py, pgb_t3.py, limits.py). The metrics are simulated, and they are no official score.
Exit codes: 0 every episode was measured; 2 at least one could not be, and the message says which and why; 1 the command could not run.
"""

import argparse
import functools
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spaceai_benchmark import aggregate, freeze, limits, pgb_t1, pgb_t2, pgb_t3, protocol, record_check, record_format, tasks  # noqa: E402
from spaceai_benchmark.runner import arm_plan, n21  # noqa: E402

EXIT_OK, EXIT_ERROR, EXIT_PROBLEM = 0, 1, 2
SCORERS = {"PG-T2": pgb_t2, "PG-T3": pgb_t3}
FORCE = "force.jaw_normal_substeps_n"
# The columns the metrics read, and those the verdict on the motion reads.
NEEDED = ("sim_step", "finite", "robot.waypoint", "robot.phase", "robot.gripper_width_setpoint_m", "object.centroid", FORCE,
          "contact.non_pad")
VERDICT = tuple(c for c in pgb_t1.COLUMNS if c not in NEEDED)
STRUCTURE = ("columns", "types", "shape", "nulls")  # record_check's codes for a column that is missing or not of the format
# The footer keys that say whether the rows are the whole episode, at the rate the metrics count in.
WHOLE = ("n_steps", "recorded_fps")
FLOATS = {"robot.gripper_width_setpoint_m": (), "object.centroid": (3,), FORCE: (protocol.SUBSTEPS, 2)}
RUN_ARRAYS = ("phase_names", "phase_index", "width_planned_m", FORCE)
METRICS = ("peak_force_n", "peak_over_limit", "over_limit_share", "over_limit_time_s", "hold_force_median_n",
           "peak_force_valid_n", "peak_over_limit_valid", "over_limit_share_valid", "hold_force_median_valid_n",
           "window_substeps", "not_valid_substeps")
NOTICE = ("Simulated values. The limits are set by the benchmark and are not measured damage thresholds. "
          "This table is not an official score.")


class Unmeasured(ValueError):
    """An episode whose metrics cannot be computed; the message says what is missing or broken."""


# ----- Finding the episodes -----


def failed_rows(records: Path, frozen_dir) -> list:
    """(row id, what is known of the row or None, exit code) of the runs beside `records` that left no record.

    The exit code is None for a run without a FAILED file: run_benchmark.py was stopped, or the export of the record failed.
    """
    out, known, codes = [], {}, {}
    for run in sorted(p for p in (records.parent / aggregate.RUNS).glob("*") if p.is_dir()):
        if not (records / f"{run.name}.parquet").exists():
            codes[run.name] = (run / "FAILED").read_text(encoding="utf-8").strip() if (run / "FAILED").is_file() else None
    if str(aggregate.POLICY_FAILED) in codes.values():
        for task in SCORERS:
            try:
                cells = aggregate.failed_by_policy(records.parent / aggregate.RUNS, task, frozen_dir)
            except (OSError, ValueError):  # not the rows of this task
                continue
            known = {v["row_id"]: {**v, "task": task, "cell": cell} for cell, rows in cells.items() for v in rows}
    for row_id, code in codes.items():
        out.append((row_id, known.get(row_id) if code == str(aggregate.POLICY_FAILED) else None, code))
    return out


def sources(folder: Path, frozen_dir) -> list:
    """("record" | "run" | "failed", path, detail) of every episode of a folder."""
    if not folder.is_dir():
        raise Unmeasured("not a folder")
    records = folder / aggregate.RECORDS if (folder / aggregate.RECORDS).is_dir() else folder
    found = [("record", p, None) for p in sorted(records.glob("*.parquet"))]
    if records.name == aggregate.RECORDS:
        found += [("failed", records.parent / aggregate.RUNS / row_id, (known, code))
                  for row_id, known, code in failed_rows(records, frozen_dir)]
    if not found:
        found = [("run", p, None) for p in (folder, folder / "run") if (p / "run.json").is_file() or (p / "fields.npz").is_file()][:1]
    if not found:
        raise Unmeasured("no *.parquet record and no run.json with fields.npz")
    return found


# ----- One episode -----


@functools.lru_cache(maxsize=None)
def frozen_rows(frozen_dir, task_id, cell) -> dict:
    """{row_id: row} of a cell, checked against the frozen set's manifest; empty when the frozen set has no such cell."""
    entry = next((c for c in json.loads((Path(frozen_dir) / "manifest.json").read_text(encoding="utf-8"))["cells"]
                  if (c["task"], c["cell"]) == (task_id, cell)), None)
    if entry is None:
        return {}
    rows = freeze.frozen.read_rows(Path(frozen_dir) / task_id.lower() / entry["rows_file"]["file"], entry["rows_file"])
    return {r["row_id"]: r for r in rows}


def given_by(data, task_id, species, grade, share):
    """The limit_n the runner gives the policy by this limits file: a number, for PG-T3 the list of three. None when it gives none."""
    task = tasks.task(task_id)
    try:
        return limits.given_to_policy(data, task.force_limit.shape, species, grade,
                                      tuple(o.grade for o in task.objects if o.species == species), share)
    except (KeyError, ValueError):
        return None


def newtons(limit) -> str:
    return ", ".join(f"{v:g}" for v in (limit if isinstance(limit, list) else [limit])) + " N"


def limit_of(data, species, grade, share):
    """The scoring limit of the grade x the row's share, None for a grade without one."""
    try:
        limit = limits.scoring_limit(limits.entry(data, species, grade))
    except KeyError as exc:
        raise Unmeasured(f"limit: {exc.args[0]}") from exc
    return None if limit is None else share * limit


def metrics_of(f_jaw, window, valid, hold, limit_n) -> dict:
    """The metrics from the rules of pgb_t2. `valid` is None when the pad balance cannot be checked. What has no value stays None."""
    some = np.zeros(len(f_jaw), dtype=bool) if valid is None else valid
    force = pgb_t2.judge_force(f_jaw, window, some, limit_n)
    held = pgb_t2.hold_band(f_jaw, some, hold, limit_n)
    n, bad = force["n_window"], force["n_invalid_window"]
    over = force["n_over_valid"] + force["n_over_invalid"]
    peak, peak_valid = force["peak_raw_n"], force["peak_valid_n"]
    judged = limit_n is not None

    def ratio(a, b):
        return None if a is None or not b else a / b

    return {
        "peak_force_n": peak, "peak_over_limit": ratio(peak, limit_n),
        "over_limit_share": ratio(over, n) if judged else None,
        "over_limit_time_s": over * pgb_t2.DEFAULT.dt if judged and n else None,
        "hold_force_median_n": held["hold_force_n"],
        "peak_force_valid_n": peak_valid, "peak_over_limit_valid": ratio(peak_valid, limit_n),
        "over_limit_share_valid": ratio(force["n_over_valid"], n - bad) if judged and valid is not None else None,
        "hold_force_median_valid_n": held["hold_force_valid_n"],
        "window_substeps": n, "not_valid_substeps": None if valid is None else bad,
    }


def absences(episode, metrics, hold) -> list:
    """Why a metric of a measured episode has no value."""
    notes = []
    if not metrics["window_substeps"]:
        notes.append("no pad touched the object, so there is no force window")
    if hold is None:
        notes.append("the episode ended before the hold")
    elif metrics["not_valid_substeps"] is not None and metrics["hold_force_median_valid_n"] is None:
        notes.append("no substep of the hold passes the pad balance, so there is no valid hold force")
    if episode["limit_n"] is None:
        notes.append("the grade has no scoring limit")
    return notes


def dry_run_verdict(run_dir, limits_path) -> dict:
    """The checks of runner.n21 on a runner folder, for an episode the scorer cannot take."""
    said = n21.score_run(run_dir, limits_path)
    check_run_phases(run_dir)
    success = None if None in said["checks"].values() else all(said["checks"].values())
    return {"success": success, "verdict": None if success is None else "success" if success else "fail",
            "failure_class": None, "placed": said["checks"]["placed"], "verdict_source": "runner.n21 dry run"}


def reads_limit(folder) -> bool:
    path = folder / "run_manifest.json"
    try:
        m = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except ValueError as exc:
        raise Unmeasured(f"{path.name} is not JSON: {exc}") from exc
    return m.get("reads_limit") is True or protocol.OBS_LIMIT_KEY in (m.get("inputs") or ())


def official_verdict(task_id, table, footer, row, data, folder) -> dict:
    said = SCORERS[task_id].score_episode(table, footer, row, limits_data=data, reads_limit=reads_limit(folder))
    return {"success": said["success"], "verdict": said["verdict"], "failure_class": said["failure_class"],
            "placed": said["motion"]["placed"], "verdict_source": SCORERS[task_id].SCORER_ID}


def plan_problems(task_id, table, footer) -> list:
    """Where the rows leave the arm plan. The arm flies a fixed plan to its end, so every row has one waypoint and one phase.

    The plans are the route of the task and, for PG-T3, the runner's first route, whose wait before the close has no fixed length.
    """
    waypoint, phase = pgb_t2._column(table, "robot.waypoint"), np.asarray(table.column("robot.phase").to_pylist(), dtype=object)
    n = len(table)
    route = pgb_t1.TASKS[tasks.task(task_id).route]
    plans = [(route.phases, route.frames)]
    if task_id == "PG-T3":
        after_wait = arm_plan.TOUCH_FIRST_FRAMES
        plans.append((("wait", *after_wait), (max(1, n - sum(after_wait.values())), *after_wait.values())))
    found = []
    for phases, frames in plans:
        planned = np.repeat(np.arange(len(frames)), frames)
        m = min(n, len(planned))
        off = np.flatnonzero((waypoint[:m] != planned[:m]) | (phase[:m] != np.array(phases, dtype=object)[planned[:m]]))
        out = []
        if off.size:
            i = int(off[0])
            out.append(f"robot.waypoint and robot.phase: {off.size} rows are not those of the arm plan (first: row {i} has waypoint "
                       f"{waypoint[i]} in phase {phase[i]!r}, the plan has waypoint {planned[i]} in phase {phases[planned[i]]!r})")
        stopped = isinstance(footer.get("task"), dict) and footer["task"].get("stop_reason") is not None
        if n > len(planned) or (n < len(planned) and not stopped):
            out.append(f"robot.waypoint: the trajectory has {n} rows, the arm plan has {len(planned)}")
        found.append((off.size, len(out), out))
    return min(found, key=lambda f: f[:2])[2]


def record_problems(task_id, table, footer, frozen) -> list:
    """Why a record cannot be measured: a column of the format is missing or broken, one that the metrics or the verdict read has a
    wrong value, the rows are not the whole episode, or they leave the arm plan.

    The faults are those of record_check and pgb_t1.read_episode. A record that is not of a frozen set (`frozen` false) may have a
    verdict column without any value: the runner's first records have no box of the object, and their verdict is the dry run's.
    """
    names = table.schema.names
    out = [f"channel {c.name} is missing" for c in record_format.columns_of(record_format.task_record(task_id)) if c.name not in names]
    faults = record_check.validate_table(table, footer)
    ill_formed = {p.where for p in faults if p.code in STRUCTURE}
    values = {} if frozen else pgb_t1.record_columns(table.select([c for c in VERDICT if c in names and c not in ill_formed]))
    empty = {c for c, v in values.items() if v.dtype.kind == "f" and np.isnan(v).all()}
    where = {*NEEDED, *VERDICT, *WHOLE, "benchmark", "substeps_per_step"} - empty
    out += [str(p) for p in faults if p.code in STRUCTURE or p.where in where or p.where.endswith("substeps_per_step")]
    if footer.get("source_n_frames") != len(table):
        out.append(f"source_n_frames: the runner recorded {footer.get('source_n_frames')} but the trajectory has {len(table)} rows")
    if footer.get("source_cut_at_row") != -1:
        out.append(f"source_cut_at_row: {footer.get('source_cut_at_row')}, the export stopped before the end of the episode")
    broken = {c for c in NEEDED if any(c in text for text in out)}
    if all(c in names and c not in ill_formed for c in ("robot.waypoint", "robot.phase")):
        out += plan_problems(task_id, table, footer)
    for name, shape in FLOATS.items():
        if name in broken:
            continue
        values = pgb_t2._fixed(table, name, shape) if shape else pgb_t2._column(table, name)
        bad = ~np.isfinite(values.reshape(len(table), -1)).all(axis=1)
        if bad.any():
            out.append(f"channel {name} is NaN or infinite in {int(bad.sum())} rows (first: {int(np.flatnonzero(bad)[0])})")
    if not len(table):
        out.append("no rows")
    return out


def check_run_phases(folder):
    """Raises ValueError when the phases of a runner folder are not those of the arm plan in its run.json."""
    segments = json.loads((folder / "run.json").read_text(encoding="utf-8"))["prototype"]["arm_plan"]["segments"]
    planned = np.repeat([s["phase"] for s in segments], [round(s["duration_s"] * protocol.SUBSTEP_HZ) for s in segments])
    with np.load(folder / "fields.npz", allow_pickle=False) as fields:
        phase = fields["phase_names"][fields["phase_index"]]
    if len(phase) != len(planned):
        raise ValueError(f"phase_index: {len(phase)} substeps, the arm plan has {len(planned)}")
    off = np.flatnonzero(phase != planned)
    if off.size:
        i = int(off[0])
        raise ValueError(f"phase_index: {off.size} substeps are not in the phase of the arm plan (first: substep {i} is in "
                         f"{str(phase[i])!r}, the plan in {str(planned[i])!r})")


def named_marks(phase, substeps=1) -> tuple:
    """(hold [start, end), start of the release) in substeps, for the runner's own phase names."""
    hold, release = np.flatnonzero(phase == "hold"), np.flatnonzero(phase == "release")
    return ((int(hold[0]) * substeps, (int(hold[-1]) + 1) * substeps) if hold.size else None,
            int(release[0]) * substeps if release.size else None)


def measure_record(path, episode, data, limits_path, frozen_dir):
    """Fill `episode` from a format 2.1 record; raises Unmeasured."""
    try:
        table, footer = record_check.read_record(path)
    except ValueError as exc:
        raise Unmeasured(str(exc)) from exc
    bench = footer.get("benchmark") if isinstance(footer.get("benchmark"), dict) else {}
    task_id, cell_name = bench.get("task_id"), bench.get("cell")
    if task_id not in SCORERS:
        raise Unmeasured(f"task {task_id!r} is not PG-T2 or PG-T3")
    material = ((footer.get("facts") or {}).get("material") or {})
    episode.update(task=task_id, cell=cell_name, row_id=bench.get("row_id"), species=footer.get("object_type"),
                   grade=material.get("grade"))
    row = frozen_rows(str(frozen_dir), task_id, cell_name).get(bench.get("row_id"))
    if row is not None:
        episode.update(species=row["species"], grade=row["grade"])
    refused = f"no frozen row {bench.get('row_id')!r} in cell {cell_name!r}"
    if row is not None:
        try:
            episode.update(official_verdict(task_id, table, footer, row, data, path.parent))
            refused = None
        except pgb_t1.Refused as exc:
            refused = str(exc)
    problems = record_problems(task_id, table, footer, row is not None)
    if problems:
        raise Unmeasured("; ".join(problems))

    cell = next((c for c in tasks.task(task_id).cells if c.name == cell_name), None)
    share = limits.share_of(row) if row is not None else cell.given_share if cell is not None else 1.0
    limit_n = episode["limit_n"] = limit_of(data, episode["species"], episode["grade"], share)
    given, says = bench.get("limit_n"), given_by(data, task_id, episode["species"], episode["grade"], share)
    if given is not None and says is not None and not pgb_t2.same_limit(given, says):
        episode["notes"].append(f"the policy was given {newtons(given)}, this limits file says {newtons(says)}")

    run_dir = path.parent / "run"
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8")) if (run_dir / "run.json").is_file() else None
    body = row or (None if run is None else
                   {"mass_kg": run["prototype"]["object_mass_kg"], "mu": run["settings"]["contact"]["mu"]})
    ep, marks, _ = pgb_t2.episode_arrays(table, body or {"mass_kg": np.nan, "mu": np.nan})
    # The runner's first route numbers its waypoints otherwise and calls the opening `release`, so its marks go by the names.
    phase = np.asarray(table.column("robot.phase").to_pylist())
    hold, opens = named_marks(phase, protocol.SUBSTEPS) if "wait" in phase else (marks.hold, marks.place2_start)
    window = pgb_t2.force_window(ep.f_jaw, ep.setpoint_m, opens).mask
    valid = None if body is None else pgb_t2.substep_validity(ep)[0]
    episode["metrics"] = metrics_of(ep.f_jaw, window, valid, hold, limit_n)
    episode["notes"] += absences(episode, episode["metrics"], hold)
    if body is None:
        episode["notes"].append("no mass and friction (no frozen row, no run/run.json), so no substep can be checked for pad balance")
    if refused is None:
        return
    # Without the scorer's verdict: that of the runner folder, if it holds this very episode.
    try:
        if run is None:
            raise ValueError("no run folder beside the record")
        with np.load(run_dir / "fields.npz", allow_pickle=False) as fields:
            if not np.array_equal(fields[FORCE], ep.f_jaw):
                raise ValueError("the forces of the run folder are not those of the record")
        episode.update(dry_run_verdict(run_dir, limits_path))
        episode["notes"].append(f"verdict of the runner's dry run; the scorer does not take the record: {refused}")
    except (KeyError, OSError, ValueError) as exc:
        episode["notes"].append(f"no verdict; the scorer does not take the record: {refused}; {exc}")


def measure_run(folder, episode, data, limits_path):
    """Fill `episode` from run.json and fields.npz of the runner; raises Unmeasured."""
    try:
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        with np.load(folder / "fields.npz", allow_pickle=False) as fields:
            missing = [k for k in RUN_ARRAYS if k not in fields.files]
            if missing:
                raise Unmeasured(f"fields.npz: channels {missing} are missing")
            names, index, setpoint, f_jaw = (fields[k] for k in RUN_ARRAYS)
    except Unmeasured:
        raise
    except Exception as exc:  # noqa: BLE001 - numpy and zipfile raise several types for a damaged file
        raise Unmeasured(f"not a readable runner folder: {exc}") from exc
    for name, values in (("width_planned_m", setpoint), (FORCE, f_jaw)):
        if not np.isfinite(values).all():
            raise Unmeasured(f"channel {name} is NaN or infinite in {int((~np.isfinite(values)).sum())} values")
    try:  # its checks of the folder hold here too: finished, whole, of a known route, with the right shapes
        said = n21.score_run(folder, limits_path)
        episode.update(task=said["task"], row_id=said["row"], species="tofu", grade=said["grade"], limit_n=said["limit_n"],
                       **dry_run_verdict(folder, limits_path))
    except (KeyError, ValueError) as exc:
        raise Unmeasured(f"runner folder: {exc}") from exc
    hold, opens = named_marks(names[index])
    window = pgb_t2.force_window(f_jaw, setpoint, opens).mask
    episode["metrics"] = metrics_of(f_jaw, window, None, hold, episode["limit_n"])
    episode["notes"] += [*absences(episode, episode["metrics"], hold),
                         "runner folder without a record: no pad balance, so no value over the valid substeps; verdict of the dry run"]


def blank(label, source) -> dict:
    return {"record": label, "source": source, "task": None, "cell": None, "row_id": None, "species": None, "grade": None,
            "limit_n": None, "success": None, "verdict": None, "failure_class": None, "placed": None, "verdict_source": None,
            "metrics": dict.fromkeys(METRICS), "notes": [], "error": None}


def measure(folders, limits_path, frozen_dir=ROOT / "frozen") -> dict:
    """The report of every episode of the folders. One that cannot be measured keeps its line, without values and with its `error`."""
    data, sha = limits.load(limits_path)
    folders = [Path(f).resolve() for f in folders]
    base = Path(os.path.commonpath([f.parent for f in folders]))
    episodes, seen = [], set()
    for folder in folders:
        try:
            found = sources(folder, frozen_dir)
        except Unmeasured as exc:
            episodes.append({**blank(folder.relative_to(base).as_posix(), None), "error": str(exc)})
            continue
        for source, path, detail in found:
            if path in seen:
                continue
            seen.add(path)
            episode = blank(path.relative_to(base).as_posix(), source)
            try:
                if source == "record":
                    measure_record(path, episode, data, limits_path, frozen_dir)
                elif source == "run":
                    measure_run(path, episode, data, limits_path)
                elif detail[1] is None:
                    raise Unmeasured("the run left neither a record nor a FAILED file: it was stopped, or its record was not exported")
                elif detail[0] is None:
                    raise Unmeasured(f"the run stopped with code {detail[1]} and left no record")
                else:
                    known = detail[0]
                    episode.update({k: known[k] for k in ("task", "cell", "row_id", "species", "grade")}, success=False, verdict="fail",
                                   failure_class="policy_error", verdict_source="FAILED of the run")
                    episode["notes"].append("the policy failed and left no record, so there is no force to read")
            except Unmeasured as exc:
                episode["error"] = str(exc)
            except (KeyError, OSError, TypeError, ValueError) as exc:  # a footer or run.json without what the metrics need
                episode["error"] = f"broken: {type(exc).__name__}: {exc}"
            if episode["error"]:
                episode["metrics"] = dict.fromkeys(METRICS)
            episodes.append(episode)
    return {"notice": NOTICE, "official_score": False,
            "limits": {"file": Path(limits_path).name, "version": data["version"], "sha256": sha, "pilot": data["pilot"]},
            "episodes": episodes, "problems": [{"record": e["record"], "problem": e["error"]} for e in episodes if e["error"]]}


# ----- The table -----


def markdown(report) -> str:
    def num(v, digits=3, scale=1.0, unit=""):
        return "n/a" if v is None else f"{scale * v:.{digits}f}{unit}"

    def text(v):
        return "n/a" if v is None else str(v).replace("|", "\\|").replace("\n", " ")

    head = ("Episode", "Task", "Grade", "Success", "Verdict", "Placed", "Limit (N)", "Peak force (N)", "Peak / limit", "Time over limit (%)",
            "Time over limit (s)", "Median hold force (N)", "Peak force, valid (N)", "Peak / limit, valid", "Time over limit, valid (%)",
            "Median hold force, valid (N)")
    lines = ["# Contact process metrics", "", report["notice"], "",
             f"Limits: `{report['limits']['file']}`, version {report['limits']['version']}"
             + (" (pilot)." if report["limits"]["pilot"] else "."), "",
             "| " + " | ".join(head) + " |", "|" + "---|" * 6 + "---:|" * (len(head) - 6)]
    yes = {True: "yes", False: "no", None: "n/a"}
    for e in report["episodes"]:
        m = e["metrics"]
        verdict = "not measured" if e["error"] and e["verdict"] is None else text(e["verdict"])
        cells = (text(e["record"]), text(e["task"]), text(e["grade"]), yes[e["success"]],
                 verdict + (f" ({e['failure_class']})" if e["failure_class"] else ""), yes[e["placed"]], num(e["limit_n"]),
                 num(m["peak_force_n"]), num(m["peak_over_limit"]), num(m["over_limit_share"], 2, 100), num(m["over_limit_time_s"]),
                 num(m["hold_force_median_n"]), num(m["peak_force_valid_n"]), num(m["peak_over_limit_valid"]),
                 num(m["over_limit_share_valid"], 2, 100), num(m["hold_force_median_valid_n"]))
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "`n/a`: there is no value; it is not zero. \"Valid\" columns leave out the substeps that fail the scorer's pad balance."]
    notes = [f"- {text(e['record'])}: {text(n)}" for e in report["episodes"] for n in e["notes"]]
    if notes:
        lines += ["", "Notes:", "", *notes]
    if report["problems"]:
        lines += ["", "Not measured:", "", *(f"- {text(p['record'])}: {text(p['problem'])}" for p in report["problems"])]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python tools/contact_process.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+", metavar="FOLDER", help="folder of PG-T2 or PG-T3 evaluation records")
    ap.add_argument("--limits", required=True, help="the limits file the rows ran with")
    ap.add_argument("--frozen", default=ROOT / "frozen", help="the frozen set the rows ran from (default: that of the repository)")
    ap.add_argument("--json", help="write the metrics as JSON to this file")
    ap.add_argument("--markdown", help="write the table to this file too")
    args = ap.parse_args(argv)
    try:
        report = measure(args.folders, args.limits, args.frozen)
        table = markdown(report)
        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.markdown:
            Path(args.markdown).write_text(table, encoding="utf-8")
    except (ImportError, OSError, ValueError, freeze.frozen.FrozenSetChanged) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(table, end="")
    for p in report["problems"]:
        print(f"error: {p['record']}: {p['problem']}", file=sys.stderr)
    return EXIT_PROBLEM if report["problems"] else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
