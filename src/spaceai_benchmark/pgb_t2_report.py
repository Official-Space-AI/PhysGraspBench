"""Score a PG-T2 run with pgb-t2-v1: every record of a run folder, its refusals and one table per cell.

    python -m spaceai_benchmark.pgb_t2_report RUN_DIR --limits limits/limits_<version>.json \
        [--frozen frozen] [--release RELEASE.json] [--records "*.parquet"] [--allow-partial] [--out OUT_DIR]

The run folder holds run_manifest.json (runner/manifest.py) and the run's format 2.1 records, the files matching
--records. A file that fails record_check is refused without taking its row, so a stray file (such as a frames file)
cannot push the row's record out. The release file is the release block of results_v1.json (results.RELEASE_KEYS),
or a whole results file; without it the rollout signatures, the frozen set and the limits version are not checked
against a release. Writes pgb_t2_report.json and pgb_t2_episodes.jsonl.
Exit codes: 0 scored with nothing refused; 2 something was refused (the report names each refusal); 1 it could not run.
The report's `verdicts` hold, per cell, the entries results.cell_result takes.
"""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import __version__, limits, pgb_t2, protocol, record_check, record_format, results, signature, stats
from .pgb_t1 import Refused
from .runner import cards as object_cards
from .runner import manifest as run_manifest

MANIFEST_FILE = run_manifest.FILE_NAME
REPORT_FILE = "pgb_t2_report.json"
EPISODES_FILE = "pgb_t2_episodes.jsonl"
EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 2
CARDS_DIR = "cards"
RECORDS_GLOB = "*.parquet"
# results.cell_result counts every scored row in the denominator, force not valid included.
COUNTING_RESULTS_USE = "in_denominator"


def load_row(frozen_dir, cell, row_id) -> tuple:
    """(row, frozen_set_sha256) of a PG-T2 row from the frozen set (freeze.load_frozen_row).
    freeze is imported here, not at the top, so scoring never imports the freezing tools."""
    from . import freeze

    return freeze.load_frozen_row(frozen_dir, pgb_t2.TASK.id, cell, row_id)


def force_cards(frozen_dir, task=pgb_t2.TASK) -> dict:
    """{card_id: the sha256 that names frozen/cards/<card_id>.toml (runner/cards.py)} for every card of a cell of the task; None where the
    file is missing. The scoring signature hashes these, so it is the same for every run scored with the same cards."""
    ids = sorted({card for c in task.cells for card in c.objects})
    out = {}
    for card in ids:
        p = Path(frozen_dir) / CARDS_DIR / f"{card}.toml"
        out[card] = object_cards.load_card(p)["sha256"] if p.exists() else None
    return out


def _quantile(values, q):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    return float(np.quantile(v, q)) if v.size else None


def _rate(k, n):
    return k / n if n else None


def hold_columns(episodes, band=pgb_t2.DEFAULT.hold_band) -> dict:
    """F_hold / the row's limit (median, p10, p90, share in the band), over episodes with a valid hold and a limit."""
    r = [e["hold"]["hold_over_limit"] for e in episodes if e["hold"]["hold_over_limit"] is not None]
    inside = sum(band[0] <= x <= band[1] for x in r)
    return {"hold_over_limit_median": _quantile(r, 0.5), "hold_over_limit_p10": _quantile(r, 0.1),
            "hold_over_limit_p90": _quantile(r, 0.9), "in_band": [inside, len(r)],
            "share_in_band": _rate(inside, len(r))}


def failed_rows(failed) -> list:
    """A line for every row whose policy failed, which has no record: what `failed` ({cell: verdicts}, aggregate.failed_by_policy)
    says of it, and that it is a failure."""
    return [{**{k: v[k] for k in ("row_id", "start_setting_id", "species", "grade")}, "cell": cell, "success": False, "non_finite": False,
             "failure_class": results.POLICY_ERROR} for cell, verdicts in sorted((failed or {}).items()) for v in verdicts]


def starts_passed(task, episodes) -> dict:
    """The start settings of the headline Train cells that pass in every row they have: under both limits in PG-T2, in every
    grade in PG-T3. The task score counts this share: it is the score of PG-T3 and one half of that of PG-T2 (results.task_scores)."""
    cells = [c for c in task.cells if c.headline and "train" in (c.name, c.starts_from)]
    names = {c.name for c in cells}
    return stats.starts_passed([(e["start_setting_id"], e["success"]) for e in episodes if e["cell"] in names],
                               sum(c.rows // c.start_settings for c in cells))


def cell_table(task_cell, episodes, refused, limits_data, constants, failed=()) -> dict:
    """One cell's rate, interval, counts and reported columns. The rows of `failed` (failed_rows) count as
    failures; the columns of the force have nothing of them."""
    n = len(episodes) + len(failed)
    k = sum(e["verdict"] == pgb_t2.SUCCESS for e in episodes)
    fnv = sum(e["verdict"] == pgb_t2.FORCE_NOT_VALID for e in episodes)
    n_rate = n if constants.force_not_valid_counting == "in_denominator" else n - fnv
    status = results.limit_status(limits_data, pgb_t2.TASK.id, task_cell.name)
    eligible = [e for e in episodes if e["force_eligible"]]
    judged = [e for e in eligible if e["force_status"] in (pgb_t2.FORCE_OK, pgb_t2.OVER_LIMIT)]
    placed = [e for e in eligible if e["motion"]["placed"]]
    classes = {}
    for e in (*episodes, *failed):
        if e["failure_class"]:
            classes[e["failure_class"]] = classes.get(e["failure_class"], 0) + 1
    return {
        "rows_frozen": task_cell.rows,
        "rows_scored": n,
        "refused": len(refused),
        "successes": k,
        "force_not_valid": fnv,
        "fails": n - k - fnv,
        "force_not_valid_counting": constants.force_not_valid_counting,
        "rate": _rate(k, n_rate),
        "interval": list(stats.wilson(k, n_rate)) if n_rate else None,
        "rate_force_not_valid_excluded": _rate(k, n - fnv),
        "non_finite_rows": sum(e["non_finite"] for e in episodes),
        "failure_classes": classes,
        "limit_status": status,
        "headline_cell": results.headline_cell(pgb_t2.TASK.id, task_cell.name, status),
        "force_scored": bool(task_cell.force_scored),
        # Reported beside the rate, not scored.
        "force_compliance": [sum(e["force_status"] == pgb_t2.FORCE_OK for e in judged), len(judged)],
        "success_and_compliant": [k, n],
        "violations_among_placed": [sum(e["force_status"] == pgb_t2.OVER_LIMIT for e in placed), len(placed)],
        "peak_over_limit_median": _quantile([e["peak_over_limit"] for e in eligible], 0.5),
        "peak_over_limit_p90": _quantile([e["peak_over_limit"] for e in eligible], 0.9),
        **hold_columns(eligible, constants.hold_band),
        "over_limit_time_s_median": _quantile([e["over_limit_time_s"] for e in eligible], 0.5),
        "nonpad_robot_ns_median": _quantile([e["nonpad"]["robot_ns"] for e in episodes], 0.5),
        "nonpad_support_ns_median": _quantile([e["nonpad"]["support_ns"] for e in episodes], 0.5),
        "invalid_substeps": int(sum(e["n_invalid_window"] for e in episodes)),
        "successes_at_allowance": {key: sum(e["success_at_allowance"][key] for e in episodes)
                                   for key in (f"{a:g}" for a in constants.transient_allowances_s)},
    }


@dataclass
class Scan:
    """A run folder read and checked (scan_run): its manifest, limits, cards, refusals and scored episodes."""

    manifest: Optional[dict]
    reads_limit: bool
    limits_data: dict
    limits_sha256: str
    cards: dict
    run_refusals: list
    refused: list
    episodes: list
    frozen_sets: set


def scan_run(task, run_dir, limits_path, score_record, row_loader, frozen_dir="frozen", release=None,
             allow_partial=False, records=RECORDS_GLOB, failed=()) -> Scan:
    """Read every record of a run folder of `task` and score each with
    score_record(table, footer, row, limits_data=..., reads_limit=..., release_rollout_signatures=...),
    which raises Refused; row_loader(cell, row_id) returns (row, frozen_set_sha256). The run's own refusals
    (manifest, cards, release, frozen set, row counts) are collected beside the records'. The rows of `failed`
    (failed_rows) ran and have no record. pgb_t2_report and pgb_t3_report score a run this way."""
    run_dir = Path(run_dir)
    run_refusals, refused, episodes, claimed, named, frozen_sets = [], [], [], {}, set(), set()

    def refuse_run(rule, word, detail):
        run_refusals.append({"rule": rule, "refused": word, "detail": detail})

    mpath = run_dir / MANIFEST_FILE
    m = None
    if not mpath.exists():
        refuse_run("2", "manifest", f"{MANIFEST_FILE} not found")
    else:
        try:
            m = json.loads(mpath.read_text(encoding="utf-8"))
            found = list(run_manifest.problems(m))
        except Exception as exc:  # noqa: BLE001 - an unreadable or malformed manifest refuses the run
            m, found = None, [f"{MANIFEST_FILE}: {exc}"]
        for p in found:
            refuse_run("2", "manifest", str(p))
        if not isinstance(m, dict):
            m = None
    # Whether the policy reads limit_n; either the flag or the inputs saying so is enough.
    inputs = (m or {}).get("inputs")
    reads_limit = m is not None and (m.get("reads_limit") is True
                                     or (isinstance(inputs, list) and protocol.OBS_LIMIT_KEY in inputs))

    limits_data, limits_sha = limits.load(limits_path)
    cards = force_cards(frozen_dir, task)
    for card, sha in cards.items():
        if sha is None:
            refuse_run("6", "force_cards", f"{Path(frozen_dir) / CARDS_DIR / (card + '.toml')} not found")
    allowed = None
    if release is not None:
        if release.get("scoring_config_hash") != protocol.SCORING_CONFIG_VALUES_SHA256:
            refuse_run("6", "scoring_config", "the release's scoring_config_hash is not the protocol's")
        allowed = set(((release.get("rollout_signatures") or {}).get(task.id) or {}).values())
        if not allowed:
            refuse_run("6", "rollout_signature", f"the release lists no {task.id} rollout signature")
        rel_limits = release.get("limits") or {}
        if rel_limits.get("version") != limits_data["version"]:
            refuse_run("6", "limits", f"the release names limits {rel_limits.get('version')!r}, the run is scored "
                                      f"with {limits_data['version']!r}")
        elif rel_limits.get("sha256") not in (None, limits_sha):
            refuse_run("6", "limits", "the release's limits sha256 is not the limits file's")
    for path in sorted(run_dir.glob(records)):
        raw = path.read_bytes()
        try:
            table, footer = record_check.read_record(path)
        except ValueError as exc:
            refused.append({"record": path.name, "row_id": None, "cell": None, "refused": "unreadable",
                            "detail": str(exc)})
            continue
        bench = footer.get("benchmark") if isinstance(footer.get("benchmark"), dict) else {}
        row_id, cell = bench.get("row_id"), bench.get("cell")
        where = {"record": path.name, "row_id": row_id, "cell": cell}
        if isinstance(row_id, str) and isinstance(cell, str):  # anything else is refused by record_check below
            named.add((cell, row_id))
        problems = record_check.validate_table(table, footer)
        if problems:  # refused before it takes its row (see the module text)
            refused.append({**where, "refused": "record_check",
                            "detail": "; ".join(str(p) for p in problems[:5])
                                      + (f" (and {len(problems) - 5} more)" if len(problems) > 5 else "")})
            continue
        if (cell, row_id) in claimed:
            refused.append({**where, "refused": "row_twice", "detail": f"also in {claimed[(cell, row_id)]}"})
            continue
        claimed[(cell, row_id)] = path.name
        try:
            if m is not None and bench.get("checkpoint_sha256") != m.get("checkpoint_sha256"):
                raise Refused("checkpoint", "the record's checkpoint is not the run manifest's")
            if m is not None and bench.get("track") != m.get("track"):
                raise Refused("track", f"the record ran in the {bench.get('track')} track, the manifest says "
                                       f"{m.get('track')}")
            try:
                row, frozen_set = row_loader(cell, row_id)
            except Exception as exc:  # noqa: BLE001 - any failure to find the frozen row refuses the record
                raise Refused("row_unknown", f"no frozen row {row_id!r} in cell {cell!r}: {exc}") from exc
            if not isinstance(row, dict):
                raise Refused("frozen_row", f"row {row_id}: the frozen row is not a mapping")
            frozen_sets.add(frozen_set)
            card_sha = cards.get(row.get("card_id"))
            if card_sha is not None and row.get("card_sha256") != card_sha:
                raise Refused("frozen_row", f"row {row_id}: card_sha256 is not the sha256 that names "
                                            f"{CARDS_DIR}/{row.get('card_id')}.toml")
            ep = score_record(table, footer, row, limits_data=limits_data, reads_limit=reads_limit,
                              release_rollout_signatures=allowed)
        except Refused as r:
            refused.append({**where, "refused": r.word, "detail": r.detail})
            continue
        ep["record"], ep["gpu"] = path.name, record_format.gpu_of(footer)
        ep["record_sha256"] = hashlib.sha256(raw).hexdigest()
        episodes.append(ep)

    for r in failed:
        if (r["cell"], r["row_id"]) in named:
            raise ValueError(f"{task.id} {r['cell']}: {r['row_id']} has a record, and its policy failed")
        named.add((r["cell"], r["row_id"]))
    if len(frozen_sets) > 1:
        refuse_run("6", "frozen_set", f"the rows come from {len(frozen_sets)} frozen sets")
    elif release is not None and frozen_sets and frozen_sets != {(release.get("frozen_sets") or {}).get(task.id)}:
        refuse_run("6", "frozen_set", f"the rows' frozen set is not the one the release names for {task.id}")

    for c in task.cells:
        ids = {rid for (cell, rid) in named if cell == c.name}
        if len(ids) > c.rows:
            refuse_run("3", "rows_extra", f"{c.name}: {len(ids)} rows, the cell has {c.rows}")
        elif len(ids) < c.rows and not allow_partial:
            refuse_run("3", "rows_missing", f"{c.name}: {len(ids)} of {c.rows} rows")
    return Scan(m, reads_limit, limits_data, limits_sha, cards, run_refusals, refused, episodes, frozen_sets)


def cell_verdicts(episodes, refused, failed=()) -> list:
    """The entries results.cell_result takes for one cell: each row once, a scored record with its verdict,
    otherwise the row's first refusal, or that its policy failed."""
    listed = {e["row_id"] for e in episodes}
    entries = [{"row_id": e["row_id"], "start_setting_id": e["start_setting_id"], "success": e["success"],
                "non_finite": e["non_finite"], "failure": e["failure_class"], "force_not_valid": e["verdict"] == pgb_t2.FORCE_NOT_VALID,
                "rollout_signature": e["rollout_signature"], "record_sha256": e["record_sha256"], "gpu": e["gpu"]} for e in episodes]
    for r in refused:
        if isinstance(r["row_id"], str) and r["row_id"] not in listed:
            listed.add(r["row_id"])
            entries.append({"row_id": r["row_id"], "refused": r["refused"]})
    return entries + [{**{k: r[k] for k in ("row_id", "start_setting_id", "grade")}, "policy_failed": True} for r in failed]


def scoring_parts(limits_data, cards) -> dict:
    """What the scoring signature of pgb-t2-v1 covers; `cards` are the force_cards of the frozen set."""
    return {
        "scorer": {"id": pgb_t2.SCORER_ID, "version": __version__},  # as pgb_t1_report reports pgb-t1-v1
        "judge_constants": pgb_t2.judge_constants(pgb_t2.DEFAULT),
        "scoring_limits_sha256": limits.scoring_sha256(limits_data, ((o.species, o.grade) for o in pgb_t2.TASK.objects)),
        "force_cards_sha256": signature.signature({"force_cards": cards}),
    }


def score_run(run_dir, limits_path, frozen_dir="frozen", release=None, allow_partial=False, row_loader=None,
              constants=None, records=RECORDS_GLOB, failed=None):
    """(report, episodes) of a run folder. row_loader(cell, row_id) returns (row, frozen_set_sha256).

    A force-not-valid episode stays in its cell's n as a non-success (protocol.FORCE_NOT_VALID_COUNTING), and the rate
    without these episodes is reported beside the rate, as results.cell_result does. `failed` gives the rows whose policy failed
    ({cell: verdicts}, aggregate.failed_by_policy). They have no record and count as failures; `episodes` holds the rows with one.
    """
    constants = pgb_t2.DEFAULT if constants is None else constants
    if constants.force_not_valid_counting != COUNTING_RESULTS_USE:
        raise ValueError(f"force_not_valid_counting {constants.force_not_valid_counting!r}: results.cell_result "
                         f"counts {COUNTING_RESULTS_USE}, so another counting needs a change there first")

    def score_record(table, footer, row, **kw):
        return pgb_t2.score_episode(table, footer, row, constants=constants, **kw)

    if row_loader is None:
        def row_loader(cell, row_id):
            return load_row(frozen_dir, cell, row_id)

    lost = failed_rows(failed)
    scan = scan_run(pgb_t2.TASK, run_dir, limits_path, score_record, row_loader, frozen_dir, release, allow_partial,
                    records, lost)
    m, reads_limit, limits_data, limits_sha, cards = (scan.manifest, scan.reads_limit, scan.limits_data,
                                                      scan.limits_sha256, scan.cards)
    run_refusals, refused, episodes, frozen_sets = scan.run_refusals, scan.refused, scan.episodes, scan.frozen_sets

    parts = {**scoring_parts(limits_data, cards), "judge_constants": pgb_t2.judge_constants(constants)}
    scoring_signature = signature.scoring_signature(parts)

    cells, verdicts = {}, {}
    for c in pgb_t2.TASK.cells:
        mine = [e for e in episodes if e["cell"] == c.name]
        theirs = [r for r in refused if r["cell"] == c.name]
        none = [r for r in lost if r["cell"] == c.name]
        if not mine and not theirs and not none:
            continue
        cells[c.name] = cell_table(c, mine, theirs, limits_data, constants, none)
        verdicts[c.name] = cell_verdicts(mine, theirs, none)

    report = {
        "scorer": parts["scorer"],
        "task": pgb_t2.TASK.id,
        "criterion": pgb_t2.CRITERION,
        "status": "refused" if run_refusals or refused else "ok",
        "partial": bool(allow_partial),
        "run": {k: (m or {}).get(k) for k in ("policy", "checkpoint_sha256", "track", "inputs", "reads_limit")},
        "frozen_set_sha256": sorted(frozen_sets),
        "reads_limit": reads_limit,
        "limits": {"version": limits_data["version"], "sha256": limits_sha, "pilot": bool(limits_data["pilot"])},
        "scoring_signature": scoring_signature,
        "scoring_parts": parts,
        "run_refusals": run_refusals,
        "refused_records": refused,
        "policy_failed": lost,
        "episodes": {"scored": len(episodes), "refused": len(refused)},
        "cells": cells,
        "starts_passed": starts_passed(pgb_t2.TASK, [*episodes, *lost]),
        "verdicts": verdicts,
    }
    return report, episodes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spaceai_benchmark.pgb_t2_report",
                                 description="Score a PG-T2 run with pgb-t2-v1.")
    ap.add_argument("run_dir")
    ap.add_argument("--limits", required=True, help="the limits file to score with")
    ap.add_argument("--frozen", default="frozen", help="the frozen set folder (freeze.load_frozen_row)")
    ap.add_argument("--release", help="the release block of results_v1.json, or a whole results file")
    ap.add_argument("--records", default=RECORDS_GLOB, help="pattern of the record files in the run folder")
    ap.add_argument("--allow-partial", action="store_true",
                    help="score a run that lacks some frozen rows; its rates are of the rows with a record, so a row whose policy failed is "
                         "not in them (run_benchmark.py and spaceai_benchmark.aggregate count it)")
    ap.add_argument("--out", help="output folder (default: the run folder)")
    args = ap.parse_args(argv)
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        print("error: reading records needs pyarrow (pip install -e '.[records]')", file=sys.stderr)
        return EXIT_ERROR
    try:
        release = None
        if args.release:
            release = json.loads(Path(args.release).read_text(encoding="utf-8"))
            release = release.get("release", release)
        report, episodes = score_run(args.run_dir, args.limits, args.frozen, release, args.allow_partial,
                                     records=args.records)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    out = Path(args.out or args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with open(out / EPISODES_FILE, "w", encoding="utf-8") as fh:
        for e in episodes:
            fh.write(json.dumps(e, sort_keys=True) + "\n")
    lim = report["limits"]
    print(f"{pgb_t2.SCORER_ID}: {report['episodes']['scored']} scored, {report['episodes']['refused']} refused, "
          f"status {report['status']}; limits {lim['version']}{' (pilot)' if lim['pilot'] else ''}")
    for name, c in report["cells"].items():
        grades = ", ".join(f"{card} {s['status']}{' pilot' if s['pilot'] else ''}"
                           for card, s in c["limit_status"].items())
        print(f"  {name}: {c['successes']}/{c['rows_scored']} (force not valid {c['force_not_valid']}), "
              f"headline {c['headline_cell']}; limits: {grades}")
    both = report["starts_passed"]
    print(f"  Train starts passed under both limits, half of the PG-T2 score of a whole run: {both['passed']}/{both['starts']}")
    for r in report["run_refusals"] + report["refused_records"]:
        print(f"  refused [{r['refused']}] {r.get('record') or ''} {r['detail']}")
    return EXIT_OK if report["status"] == "ok" else EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
