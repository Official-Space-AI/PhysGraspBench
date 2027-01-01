"""Score a PG-T3 run with pgb-t3-v1: every record of a run folder, its refusals, one table per cell and grade, and
Levels 1 and 2 beside the verdict.

    python -m spaceai_benchmark.pgb_t3_report RUN_DIR --limits limits/limits_<version>.json \
        [--frozen frozen] [--release RELEASE.json] [--records "*.parquet"] \
        [--grade-blind EPISODES.jsonl ...] [--allow-partial] [--out OUT_DIR]

The run folder, the release file, the refusals and the exit codes are those of pgb_t2_report (both read a run with
pgb_t2_report.scan_run). --grade-blind takes the pgb_t3_episodes.jsonl of runs of the grade-blind floors
(fixed-width, touch-threshold): a row any of them passes is marked "solved without adjustment", and every table gives
the rate on the rows none of them passes as well (tasks.PG_T3 notes). Writes pgb_t3_report.json and
pgb_t3_episodes.jsonl. The report's `verdicts` hold, per cell, the entries results.cell_result takes; they carry the
Level 3 verdict and the row's grade.

`starts_passed` counts the Train start settings that pass in every grade, with a Wilson interval over start settings: the score of
PG-T3 (eval_protocol section 10). The rates of a cell and of its grades stand beside it. Their Wilson intervals and those of Levels 1
and 2 treat rows as independent, although the grades of a start setting move together (150 rows, 50 start settings); every line of
pgb_t3_episodes.jsonl carries its row's start_setting_id.
"""

import argparse
import json
import sys
from pathlib import Path

from . import __version__, limits, pgb_t3, protocol, results, signature, stats
from .pgb_t2_report import (COUNTING_RESULTS_USE, EXIT_ERROR, EXIT_OK, EXIT_REFUSED, RECORDS_GLOB, _quantile, _rate,
                            cell_verdicts, failed_rows, hold_columns, scan_run, starts_passed)

REPORT_FILE = "pgb_t3_report.json"
EPISODES_FILE = "pgb_t3_episodes.jsonl"


def load_row(frozen_dir, cell, row_id) -> tuple:
    """(row, frozen_set_sha256) of a PG-T3 row from the frozen set (freeze.load_frozen_row)."""
    from . import freeze

    return freeze.load_frozen_row(frozen_dir, pgb_t3.TASK.id, cell, row_id)


def _wilson(k, n):
    return list(stats.wilson(k, n)) if n else None


def grade_blind_rows(paths) -> dict:
    """{(cell, row_id): [episode file names that pass it]} from pgb_t3_episodes.jsonl files of grade-blind runs."""
    out = {}
    for p in paths or ():
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("success") is True:
                out.setdefault((e["cell"], e["row_id"]), []).append(Path(p).name)
    return out


def level_table(episodes, n_classes=3) -> dict:
    """Levels 1 and 2 of a set of episodes (pgb_t3.levels per episode); a row without a guess fails both.

    Grades that feel alike count as one (pgb_t3.levels), so the levels ask for soft or firm; the confusion table keeps the places as
    they were guessed. The class prior always guesses the middle of the list, a firm grade (Design Recommendation 2.3: skill against
    the class prior): (acc - prior) / (1 - prior). A skill by |e_lim| has no value here, since the prior's median error is 0 where two
    rows of three are firm. A policy that never guesses has no skill, which is not a poor one.
    """
    lv = [e["levels"] for e in episodes if e.get("levels") is not None]
    n = len(lv)
    given = [x for x in lv if x["guess_given"]]
    k1 = sum(x["level1"] for x in lv)
    k2 = sum(x["level2"] for x in lv)
    confusion = {}
    for x in lv:
        t = x["true_index"] if isinstance(x["true_index"], int) else "tied"
        g = "none" if x["grade_guess"] is None else x["grade_guess"]
        confusion.setdefault(str(t), {}).setdefault(str(g), 0)
        confusion[str(t)][str(g)] += 1
    prior = n_classes // 2
    prior_right = sum(x["prior_level1"] for x in lv)
    abs_e = [abs(x["e_lim"]) for x in given]
    acc, acc_prior = _rate(k1, n), _rate(prior_right, n)
    return {
        "rows": n,
        "guesses_given": [len(given), n],
        "level1_correct": [k1, n],
        "level1_rate": acc,
        "level1_interval": _wilson(k1, n),
        "level1_accuracy_among_given": _rate(sum(x["level1"] for x in given), len(given)),
        "confusion_true_by_guess": confusion,
        "median_abs_e_lim": _quantile(abs_e, 0.5),
        "prior": {"guess": prior, "level1_rate": acc_prior},
        "skill_accuracy": (None if not given or acc is None or acc_prior is None or acc_prior >= 1.0
                           else (acc - acc_prior) / (1.0 - acc_prior)),
        "level2_pass": [k2, n],
        "level2_rate": _rate(k2, n),
        "level2_interval": _wilson(k2, n),
        "level2_margin_median": _quantile([x["level2_margin"] for x in given], 0.5),
        "not_applicable": "90 % interval coverage, interval width and interval score: a v1.0 guess is one list index, "
                          "not an interval",
    }


def force_columns(episodes) -> dict:
    """The PG-T2 metrics of tasks.PG_T3 `reported`, over the episodes with a force verdict."""
    eligible = [e for e in episodes if e["force_eligible"]]
    judged = [e for e in eligible if e["force_status"] in (pgb_t3.FORCE_OK, pgb_t3.OVER_LIMIT)]
    placed = [e for e in eligible if e["motion"]["placed"]]
    return {
        "force_compliance": [sum(e["force_status"] == pgb_t3.FORCE_OK for e in judged), len(judged)],
        "violations_among_placed": [sum(e["force_status"] == pgb_t3.OVER_LIMIT for e in placed), len(placed)],
        "peak_over_limit_median": _quantile([e["peak_over_limit"] for e in eligible], 0.5),
        "peak_over_limit_p90": _quantile([e["peak_over_limit"] for e in eligible], 0.9),
        "over_limit_time_s_median": _quantile([e["over_limit_time_s"] for e in eligible], 0.5),
        "nonpad_robot_ns_median": _quantile([e["nonpad"]["robot_ns"] for e in episodes], 0.5),
        "nonpad_support_ns_median": _quantile([e["nonpad"]["support_ns"] for e in episodes], 0.5),
    }


def touch_columns(episodes) -> dict:
    starts = {}
    for e in episodes:
        starts[str(e["touch"]["starts"])] = starts.get(str(e["touch"]["starts"]), 0) + 1
    return {
        "contact_starts": dict(sorted(starts.items(), key=lambda kv: int(kv[0]))),
        "touch_ok": [sum(e["stages"]["touch_ok"] for e in episodes), len(episodes)],
        "contact_time_to_lift_s_median": _quantile([e["touch"]["contact_time_to_lift_s"] for e in episodes], 0.5),
        "contact_time_s_median": _quantile([e["touch"]["contact_time_s"] for e in episodes], 0.5),
    }


def verdict_columns(episodes, constants, failed=()) -> dict:
    """The counts and rates of the episodes and of the rows of `failed` (pgb_t2_report.failed_rows), which are failures."""
    n = len(episodes) + len(failed)
    k = sum(e["verdict"] == pgb_t3.SUCCESS for e in episodes)
    fnv = sum(e["verdict"] == pgb_t3.FORCE_NOT_VALID for e in episodes)
    n_rate = n if constants.force_not_valid_counting == COUNTING_RESULTS_USE else n - fnv
    classes = {}
    for e in (*episodes, *failed):
        if e["failure_class"]:
            classes[e["failure_class"]] = classes.get(e["failure_class"], 0) + 1
    return {"rows_scored": n, "successes": k, "force_not_valid": fnv, "fails": n - k - fnv,
            "rate": _rate(k, n_rate), "interval": _wilson(k, n_rate),
            "rate_force_not_valid_excluded": _rate(k, n - fnv),
            "non_finite_rows": sum(e["non_finite"] for e in episodes), "failure_classes": classes}


def solved_columns(episodes, solved, constants, failed=()) -> dict:
    """The rows the grade-blind floors already pass, and the verdict on the others."""
    if solved is None:
        return None
    rest, lost = ([e for e in some if (e["cell"], e["row_id"]) not in solved] for some in (episodes, failed))
    return {"rows_solved_without_adjustment": len(episodes) + len(failed) - len(rest) - len(lost),
            "verdict_on_the_other_rows": verdict_columns(rest, constants, lost)}


def cell_table(task_cell, episodes, refused, limits_data, constants, solved=None, failed=()) -> dict:
    """One cell's Level 3 rate and its reported columns, overall and per grade (tasks.PG_T3 reported). The rows of `failed`
    (pgb_t2_report.failed_rows) count as failures of Level 3; the other columns are of the rows with a record."""
    status = results.limit_status(limits_data, pgb_t3.TASK.id, task_cell.name)
    out = {
        "rows_frozen": task_cell.rows,
        "refused": len(refused),
        **verdict_columns(episodes, constants, failed),
        "force_not_valid_counting": constants.force_not_valid_counting,
        "limit_status": status,
        "headline_cell": results.headline_cell(pgb_t3.TASK.id, task_cell.name, status),
        "force_scored": bool(task_cell.force_scored),
        **force_columns(episodes),
        **hold_columns(episodes, constants.hold_band),
        **touch_columns(episodes),
        "levels": level_table(episodes),
        "solved_without_adjustment": solved_columns(episodes, solved, constants, failed),
        "successes_at_allowance": {key: sum(e["success_at_allowance"][key] for e in episodes)
                                   for key in (f"{a:g}" for a in constants.transient_allowances_s)},
        "grades": {},
    }
    for card, rows in task_cell.per_object:
        grade = card.partition("_")[2].upper()
        mine, none = ([e for e in some if e["grade"] == grade] for some in (episodes, failed))
        out["grades"][grade] = {"rows_frozen": rows, **verdict_columns(mine, constants, none), **force_columns(mine),
                                **hold_columns(mine, constants.hold_band), **touch_columns(mine),
                                "levels": level_table(mine),
                                "solved_without_adjustment": solved_columns(mine, solved, constants, none)}
    return out


def grade_blind_window(limits_data) -> dict:
    """Experiment 3, from the limits alone: one fixed force F passes the band of every grade when
    max(0.6 L) <= F <= min(L), which needs 0.6 c <= a for limits a <= b <= c (tasks.PG_T3 notes). Recorded only; whether
    the simulated grade-blind rule passes is protocol.PG_T3_GRADE_BLIND_RULE_PASSES."""
    lo_frac = pgb_t3.DEFAULT.hold_band[0]
    scoring = []
    for o in pgb_t3.TASK.objects:
        e = limits.entry(limits_data, o.species, o.grade)
        scoring.append(limits.scoring_limit(e))
    if any(v is None for v in scoring):
        return {"limits_n": scoring, "exists": None, "why": "a grade has no scoring limit"}
    lo, hi = max(lo_frac * v for v in scoring), min(scoring)
    return {"limits_n": sorted(scoring), "window_n": [lo, hi], "exists": lo <= hi,
            "simulated": protocol.PG_T3_GRADE_BLIND_RULE_PASSES}


def scoring_parts(limits_data, cards) -> dict:
    """What the scoring signature of pgb-t3-v1 covers; `cards` are the pgb_t2_report.force_cards of the frozen set."""
    return {
        "scorer": {"id": pgb_t3.SCORER_ID, "version": __version__},
        "judge_constants": pgb_t3.judge_constants(pgb_t3.DEFAULT),
        "scoring_limits_sha256": limits.scoring_sha256(limits_data, ((o.species, o.grade) for o in pgb_t3.TASK.objects)),
        "force_cards_sha256": signature.signature({"force_cards": cards}),
    }


def score_run(run_dir, limits_path, frozen_dir="frozen", release=None, allow_partial=False, row_loader=None,
              constants=None, records=RECORDS_GLOB, grade_blind=(), failed=None):
    """(report, episodes) of a PG-T3 run folder; as pgb_t2_report.score_run."""
    constants = pgb_t3.DEFAULT if constants is None else constants
    if constants.force_not_valid_counting != COUNTING_RESULTS_USE:
        raise ValueError(f"force_not_valid_counting {constants.force_not_valid_counting!r}: results.cell_result "
                         f"counts {COUNTING_RESULTS_USE}, so another counting needs a change there first")

    def score_record(table, footer, row, **kw):
        return pgb_t3.score_episode(table, footer, row, constants=constants, **kw)

    if row_loader is None:
        def row_loader(cell, row_id):
            return load_row(frozen_dir, cell, row_id)

    lost = failed_rows(failed)
    scan = scan_run(pgb_t3.TASK, run_dir, limits_path, score_record, row_loader, frozen_dir, release, allow_partial,
                    records, lost)
    episodes = scan.episodes
    solved = grade_blind_rows(grade_blind) if grade_blind else None
    if solved is not None:
        for e in episodes:
            e["solved_without_adjustment"] = (e["cell"], e["row_id"]) in solved

    parts = {**scoring_parts(scan.limits_data, scan.cards), "judge_constants": pgb_t3.judge_constants(constants)}
    scoring_signature = signature.scoring_signature(parts)

    cells, verdicts = {}, {}
    for c in pgb_t3.TASK.cells:
        mine = [e for e in episodes if e["cell"] == c.name]
        theirs = [r for r in scan.refused if r["cell"] == c.name]
        none = [r for r in lost if r["cell"] == c.name]
        if not mine and not theirs and not none:
            continue
        cells[c.name] = cell_table(c, mine, theirs, scan.limits_data, constants, solved, none)
        grade_of = {e["row_id"]: e["grade"] for e in (*mine, *none)}
        verdicts[c.name] = [v if v.get("refused") else {**v, "grade": grade_of[v["row_id"]]} for v in cell_verdicts(mine, theirs, none)]

    m = scan.manifest
    report = {
        "scorer": parts["scorer"],
        "task": pgb_t3.TASK.id,
        "criterion": pgb_t3.CRITERION,
        "status": "refused" if scan.run_refusals or scan.refused else "ok",
        "partial": bool(allow_partial),
        "run": {k: (m or {}).get(k) for k in ("policy", "checkpoint_sha256", "track", "inputs", "reads_limit")},
        "frozen_set_sha256": sorted(scan.frozen_sets),
        "reads_limit": scan.reads_limit,
        "limits": {"version": scan.limits_data["version"], "sha256": scan.limits_sha256,
                   "pilot": bool(scan.limits_data["pilot"])},
        "scoring_signature": scoring_signature,
        "scoring_parts": parts,
        "grade_blind_runs": [Path(p).name for p in grade_blind or ()],
        "experiment_3": grade_blind_window(scan.limits_data),
        "run_refusals": scan.run_refusals,
        "refused_records": scan.refused,
        "policy_failed": lost,
        "episodes": {"scored": len(episodes), "refused": len(scan.refused)},
        "cells": cells,
        "starts_passed": starts_passed(pgb_t3.TASK, [*episodes, *lost]),
        "verdicts": verdicts,
    }
    return report, episodes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spaceai_benchmark.pgb_t3_report",
                                 description="Score a PG-T3 run with pgb-t3-v1.")
    ap.add_argument("run_dir")
    ap.add_argument("--limits", required=True, help="the limits file to score with")
    ap.add_argument("--frozen", default="frozen", help="the frozen set folder (freeze.load_frozen_row)")
    ap.add_argument("--release", help="the release block of results_v1.json, or a whole results file")
    ap.add_argument("--records", default=RECORDS_GLOB, help="pattern of the record files in the run folder")
    ap.add_argument("--grade-blind", nargs="*", default=(), metavar="EPISODES.jsonl",
                    help="pgb_t3_episodes.jsonl of grade-blind runs: mark the rows they pass")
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
                                     records=args.records, grade_blind=args.grade_blind)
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
    print(f"{pgb_t3.SCORER_ID}: {report['episodes']['scored']} scored, {report['episodes']['refused']} refused, "
          f"status {report['status']}; limits {lim['version']}{' (pilot)' if lim['pilot'] else ''}")
    for name, c in report["cells"].items():
        lv = c["levels"]
        per = "; ".join(f"{g} {t['successes']}/{t['rows_scored']}" for g, t in c["grades"].items())
        print(f"  {name}: Level 3 {c['successes']}/{c['rows_scored']} (force not valid {c['force_not_valid']}), "
              f"headline {c['headline_cell']}; {per}; Level 1 {lv['level1_correct'][0]}/{lv['rows']}, "
              f"Level 2 {lv['level2_pass'][0]}/{lv['rows']}")
    every = report["starts_passed"]
    print(f"  Train starts passed in every grade, the PG-T3 score of a whole run: {every['passed']}/{every['starts']}")
    for r in report["run_refusals"] + report["refused_records"]:
        print(f"  refused [{r['refused']}] {r.get('record') or ''} {r['detail']}")
    return EXIT_OK if report["status"] == "ok" else EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
