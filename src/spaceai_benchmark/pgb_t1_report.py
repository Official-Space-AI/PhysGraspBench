"""The PG-T1 report of a run under pgb-t1-v1: rates per cell, failures, non-finite rows and the check.

The tables are those of pg-t1-v1 (OpenPhysGraspGen 719c209 pg_t1_report.py, docs/benchmark/pg-t1.md "The report"):
per criterion and stage the rates over attempted and over all with their Wilson 95 % intervals, the headline (the
last stage over all), the failure classes with their words, the population and the check.
What differs follows from the four changes of pgb_t1.py: a scope is a PG-T1 cell (the footer's benchmark task and
cell, as tasks.PG_T1 maps them) instead of a generator task, and each table counts its `non_finite_rows`.
A run is one checkpoint on the frozen rows, and it is checked before it is counted: record_check finds nothing in a
record, no two records hold one row, each is a policy's whole rollout of its frozen row under the protocol's scoring
configuration, all name one checkpoint and one track, and every cell has all of its rows (allow_partial leaves the last
one out; each cell says how many rows it should have). A row whose policy failed has no record; it is counted among all, reached no
stage, and its class is `policy_error`.
Criterion B is the headline and C an auxiliary column. Cells are combined into a task
score in results.py.
"""

from collections import Counter

from . import __version__, protocol, record_check, results, stats, tasks
from .pgb_t1 import (
    B_HOLD_S,
    B_RISE_M,
    C_HOLD_S,
    C_ID,
    C_RISE_M,
    C_UNDERSIDE_M,
    CLASSES,
    CRITERIA,
    CRITERION_ID,
    EXACT_CHECKS,
    FLOOR_ARMS,
    FORMAT,
    FORMAT_VERSION,
    HEADLINE_CRITERION,
    LABELS,
    SCORER_ID,
    STAGES,
    TIE_M,
    Refused,
    record_columns,
    score_episode,
)

# A record whose footer names no PG-T1 cell is reported under this key.
NO_CELL = "none"
# What a record says of its row that must be the frozen row's. The arm plan is left out: the rollout signature covers
# it, and runner_to_record.py writes the hash of the plan record where the frozen row has that of the plan file.
ROW_KEYS = ("settled_state_sha256", "mesh_sha256", "rest_mesh_sha256", "axis_scale")


def wilson_interval(k: int, m: int):
    """The Wilson score interval of k successes out of m, or None when m is 0."""
    if m <= 0:
        return None
    return list(stats.wilson(k, m))


def _is_decidable(record, criterion) -> bool:
    return record["decidable"][criterion]


def _stage(records, criterion, stage, lost=0) -> dict:
    pop = [r for r in records if stage == "lifted" or _is_decidable(r, criterion)]
    values = [r[criterion][stage] for r in pop]
    true = sum(v is True for v in values)
    false = sum(v is False for v in values)
    attempted, every = true + false, len(pop) + lost
    return {
        "planned": len(records) + lost,
        "undecidable": len(records) - len(pop),
        "true": true,
        "false": false,
        "not_reached": every - attempted,
        "of_attempted": true / attempted if attempted else None,
        "of_attempted_wilson95": wilson_interval(true, attempted),
        "of_all": true / every if every else None,
        "of_all_wilson95": wilson_interval(true, every),
    }


def _cells(records, criterion, lost=0) -> dict:
    # No per-cell "task score": pg-t1-v1's mean of stage rates is not the task score of results.py.
    cells = {s: _stage(records, criterion, s, lost) for s in STAGES}
    last = cells[STAGES[-1]]
    cells["headline"] = (
        None
        if last["of_all"] is None
        else {"stage": STAGES[-1], "of_all": last["of_all"], "of_all_wilson95": last["of_all_wilson95"]}
    )
    counts, n = Counter(r[criterion]["class"] for r in records), len(records) + lost
    counts[results.POLICY_ERROR] = lost
    classes = (*CLASSES, *([results.POLICY_ERROR] if lost else []))
    reasons = {}
    for r in records:
        reasons.setdefault(r[criterion]["class"], Counter()).update(r[criterion]["reasons"])
    cells["failures"] = {
        "counts": {k: counts[k] for k in classes},
        "of_all": {k: counts[k] / n if n else None for k in classes},
        "reasons": {
            k: dict(sorted(reasons[k].items(), key=lambda kv: (-kv[1], kv[0])))
            for k in CLASSES
            if reasons.get(k)
        },
    }
    return cells


def _table(records, lost=0) -> dict:
    # Change 4: records that went non-finite are counted apart, beside the rates they fail in. `lost` rows have no record.
    return {
        "n": len(records) + lost,
        "non_finite_rows": sum(r["non_finite_row"] is not None for r in records),
        **{x: _cells(records, x, lost) for x in CRITERIA},
    }


def _common(values):
    first = values[0] if values else None
    return first if all(v == first for v in values) else "mixed"


def _kept(labels):
    """The labels a run kept, in the order LABELS lists them."""
    return None if labels is None else [x for x in LABELS if x in labels]


def _cell_entry(name, records, failed=()) -> dict:
    types, grades = {r["species"]: [] for r in failed}, {r["grade"]: [] for r in failed}
    lost_types, lost_grades = (Counter(r[k] for r in failed) for k in ("species", "grade"))
    for r in records:
        types.setdefault(r["object_type"], []).append(r)
        grades.setdefault(r["grade"], []).append(r)
    labels = Counter(r["label"] for r in records)
    declared = next((c for c in tasks.PG_T1.cells if c.name == name), None)
    return {
        "route": _common([r["task"] for r in records]),
        "headline_cell": None if declared is None else declared.headline,
        "rows_from": None if declared is None else list(declared.rows_from),
        "criterion_id": CRITERION_ID,
        "placed_rule": "put-down",
        "rows_declared": None if declared is None else declared.rows,
        "n_object_types": len(types),
        "population": {
            "keep_labels": _common([_kept(r["keep_labels"]) for r in records]),
            "keep_requires_lift": _common([r["keep_requires_lift"] for r in records]),
            "labels": dict(sorted(labels.items(), key=lambda kv: (-kv[1], str(kv[0])))),
        },
        "overall": _table(records, len(failed)),
        "by_object_type": {t: _table(rs, lost_types[t]) for t, rs in sorted(types.items(), key=lambda kv: str(kv[0]))},
        "by_grade": {g: _table(rs, lost_grades[g]) for g, rs in sorted(grades.items())},
    }


def _cells_of(records, failed=()) -> dict:
    order = [c.name for c in tasks.PG_T1.cells] + [NO_CELL]
    groups, lost = {}, {}
    for r in records:
        groups.setdefault(r["cell"] or NO_CELL, []).append(r)
    for r in failed:
        lost.setdefault(r["cell"], []).append(r)
    return {name: _cell_entry(name, groups.get(name, []), lost.get(name, [])) for name in order if name in groups or name in lost}


def _check_summary(records) -> dict:
    exact = {e: {"applied": 0, "failed": 0} for e in EXACT_CHECKS}
    explained = Counter()
    unavailable = Counter()
    matched = 0
    failures = []
    for r in records:
        check = r["check"]
        for e, ok in check["exact"].items():
            exact[e]["applied"] += 1
            exact[e]["failed"] += int(not ok)
        explained.update(check["explained"].values())
        unavailable.update(check["unavailable"])
        matched += len(check["matched"])
        if check["failures"]:
            failures.append({"episode_uid": r["episode_uid"], "failures": check["failures"]})
    compared = matched + sum(explained.values()) + sum(e["applied"] for e in exact.values())
    return {
        "result": "failed" if failures else "passed" if compared else "unavailable",
        "exact": exact,
        "matched": matched,
        "explained": dict(sorted(explained.items())),
        "unavailable": dict(sorted(unavailable.items())),
        "failures": failures,
    }


def _text(value):
    """A name as the report holds it: a string, or null."""
    return value if value is None or isinstance(value, str) else str(value)


def _frozen_row(frozen_dir, bench) -> dict:
    # freeze is imported here, not at the top, so reading this module never imports the freezing tools.
    from . import freeze

    where = f"{bench['task_id']} {bench['cell']}"
    try:
        return freeze.load_frozen_row(frozen_dir, bench["task_id"], bench["cell"], bench["row_id"])[0]
    except Exception as exc:  # noqa: BLE001 - any failure to find the frozen row refuses the record
        raise Refused("row_unknown", f"no frozen row {bench['row_id']!r} in {where}: {exc}") from exc


def _check_rollout(footer, row, record) -> None:
    """Refuse a record that is not a policy's whole rollout of its frozen row under the protocol's configuration."""
    bench, source = footer["benchmark"], footer["task"]["source"]
    if source != "rollout":
        raise Refused("source", f"a record of source {source!r} is a demonstration, not a policy's rollout")
    if bench["scoring_config_hash"] != protocol.SCORING_CONFIG_VALUES_SHA256:
        raise Refused("scoring_config", f"scoring_config_hash {bench['scoring_config_hash'][:12]} is not the "
                                        f"protocol's {protocol.SCORING_CONFIG_VALUES_SHA256[:12]}")
    # The runner flies the plan to its end whatever happens, so a shorter record is a run that was cut.
    rows = sum(footer["task"]["frames_per_waypoint"])
    if footer["n_steps"] != rows and footer["task"]["stop_reason"] is None and record["non_finite_row"] is None:
        raise Refused("cut_short", f"the record has {footer['n_steps']} of the route's {rows} rows")
    differ = [k for k in ROW_KEYS if bench[k] != row.get(k)]
    if differ:
        raise Refused("frozen_row", f"row {bench['row_id']}: {', '.join(differ)} differ from the frozen row")


def run_refusals(benches, named, allow_partial=False) -> list:
    """Why a run cannot be counted: more than one checkpoint or track, or a cell without all of its rows.

    benches are the benchmark blocks of its scored records, named the (task, cell, row) of every record that could be
    read. The cells that must be whole are the PG-T1 cells that re-score a task the records name.
    """
    out = []
    for key, word in (("checkpoint_sha256", "checkpoint"), ("track", "track")):
        values = sorted({b[key] for b in benches})
        if len(values) > 1:
            out.append({"refused": word, "detail": f"the records name {len(values)}: {', '.join(v[:12] for v in values)}"})
    if not named:
        out.append({"refused": "rows_missing", "detail": "no record names a row"})
    for c in tasks.PG_T1.cells:
        if c.rows_from[0] not in {task_id for task_id, _, _ in named}:
            continue
        n = len({row_id for *cell, row_id in named if tuple(cell) == tuple(c.rows_from)})
        if n > c.rows:
            out.append({"refused": "rows_extra", "detail": f"{c.name}: {n} rows, the cell has {c.rows}"})
        elif n < c.rows and not allow_partial:
            out.append({"refused": "rows_missing", "detail": f"{c.name}: {n} of {c.rows} rows"})
    return out


def failed_rows(task_id, failed) -> list:
    """pgb_t2_report.failed_rows of a task, each under the PG-T1 cell that re-scores its row; the rows no PG-T1 cell reads are left out."""
    cells = {tuple(c.rows_from): c.name for c in tasks.PG_T1.cells}
    return [{**r, "cell": cells[task_id, r["cell"]], "rows_from": [task_id, r["cell"]]} for r in failed if (task_id, r["cell"]) in cells]


def score_records(paths, listing=None, frozen_dir="frozen", allow_partial=False, failed=()):
    """Score the records of a run: (the report, one record per episode).

    paths are the format 2.1 record files of one checkpoint and frozen_dir the frozen set its rows come from. listing,
    when given, holds one entry per path (episode_uid, object_type and n_steps), as pg-t1-v1 reads metadata.yaml; each
    record must then be the episode its entry names. The report's status is `refused` when run_refusals finds anything,
    `check_failed` when a stored verdict differs, `incomplete` when a record is refused, else `ok`. allow_partial scores
    a run that lacks some of its rows. `failed` are the failed_rows of the run: they have no record and count as failures.
    """
    paths = [str(p) for p in paths]
    if listing is not None and len(listing) != len(paths):
        raise ValueError(f"the listing has {len(listing)} entries for {len(paths)} records")
    records, refused, episodes = [], [], []
    seen, claimed, named, benches = set(), {}, {}, {}
    for i, path in enumerate(paths):
        entry = None if listing is None else listing[i]
        uid = None if entry is None else entry.get("episode_uid")
        object_type = None if entry is None else entry.get("object_type")
        row_id = None
        try:
            if entry is not None and not (isinstance(uid, str) and isinstance(object_type, str)):
                raise Refused("listing", f"the listing names episode_uid {uid!r} and object_type {object_type!r}; "
                                         "both must be strings")
            try:
                table, footer = record_check.read_record(path)
            except ValueError as exc:
                raise Refused("unreadable", f"{path}: {exc}") from exc
            bench = footer.get("benchmark") if isinstance(footer.get("benchmark"), dict) else {}
            block = footer.get("task") if isinstance(footer.get("task"), dict) else {}
            # A floor arm flies the rows of its policy again, so its rows are counted apart.
            arm = block.get("floor_arm") if block.get("floor_arm") in FLOOR_ARMS else None
            row = tuple(bench.get(k) for k in ("task_id", "cell", "row_id"))
            if all(isinstance(v, str) for v in row):
                row_id = row[2]
                named.setdefault(arm, set()).add(row)
            problems = record_check.validate_table(table, footer)
            if problems:
                raise Refused("record_check", "; ".join(str(p) for p in problems[:5])
                              + (f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""))
            record = score_episode(record_columns(table), footer, entry)
            uid, object_type = record["episode_uid"], record["object_type"]
            if (object_type, uid) in seen:
                raise Refused("listing", f"episode {uid!r} of {object_type!r} is held by an earlier record")
            if (arm, *row) in claimed:
                raise Refused("row_twice", f"row {row_id} is also in {claimed[(arm, *row)]}")
            frozen_row = _frozen_row(frozen_dir, bench)
            _check_rollout(footer, frozen_row, record)
            seen.add((object_type, uid))
            claimed[(arm, *row)] = path
            benches.setdefault(arm, []).append(bench)
            record["grade"] = frozen_row["grade"]
            records.append(record)
        except Refused as exc:
            record = {"episode_uid": _text(uid), "object_type": _text(object_type), "row_id": row_id, "path": path,
                      "refused": exc.word, "detail": exc.detail}
            refused.append(record)
        episodes.append(record)
    for r in failed:
        row = (*r["rows_from"], r["row_id"])
        if row in named.setdefault(None, set()):
            raise ValueError(f"{r['row_id']} has a record, and its policy failed")
        named[None].add(row)
    against = [] if named else run_refusals([], set())
    for arm in named:
        against += [r if arm is None else {**r, "floor_arm": arm}
                    for r in run_refusals(benches.get(arm, []), named[arm], allow_partial)]
    episodes.sort(key=lambda r: (str(r["object_type"]), str(r["episode_uid"])))
    check = _check_summary(records)
    policies = [r for r in records if r["floor_arm"] is None]
    arms = {arm: _cells_of([r for r in records if r["floor_arm"] == arm])
            for arm in FLOOR_ARMS if any(r["floor_arm"] == arm for r in records)}
    if against:
        status = "refused"
    elif check["result"] == "failed":
        status = "check_failed"
    elif refused:
        status = "incomplete"
    else:
        status = "ok"
    report = {
        "benchmark": "PG-T1",
        "scorer": {"id": SCORER_ID, "version": __version__},
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "criterion_id": CRITERION_ID,
        "headline_criterion": HEADLINE_CRITERION,
        "criteria": {
            "C": {
                "id": C_ID,
                "rise_m": C_RISE_M,
                "underside_clearance_m": C_UNDERSIDE_M,
                "tie_m": TIE_M,
                "hold_s": C_HOLD_S,
                "window": "rows k to k + round(2.0 * recorded_fps) - 1, k the first row up",
            },
            "B": {
                "rise_m": B_RISE_M,
                "tie_m": 0.0,
                "hold_s": B_HOLD_S,
                "window": "rows c to c + round(4.0 * recorded_fps), c the first crossing",
            },
        },
        "episodes": {
            "listed": len(paths),
            "scored": len(records),
            "refused": len(refused),
            "non_finite": sum(r["non_finite_row"] is not None for r in records),
            "refusals": dict(sorted(Counter(r["refused"] for r in refused).items())),
            "refused_episodes": refused,
        },
        "policy_failed": list(failed),
        "run_refusals": against,
        "partial": bool(allow_partial),
        "cells": _cells_of(policies, failed),
        "floor_arms": arms,
        "check": check,
        "status": status,
    }
    return report, episodes
