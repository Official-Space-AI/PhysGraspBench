"""Build the results file of a policy on PG-T2 or PG-T3, with the PG-T1 cells that re-score the same rows.

    python -m spaceai_benchmark.aggregate --task PG-T2 --runs runs/pg-t2 --cards runs/pg-t2/mine.json \\
        --limits limits/LIMITS.json --out results_pg-t2.json

The records of a checkpoint are in `<runs>/<card name>/seed-<seed>/records/`, one a row, with the run manifest beside them, and the runs
in `runs/` next to that. A row whose policy failed has no record and counts as a failure (`policy_error`). Any other row without a
record is missing from the results, and a record that the scorer refuses is listed with the reason, so a file of an unfinished run says
that it is partial.
"""

import argparse
import json
from pathlib import Path

from . import __version__, compare, frozen, limits, pgb_t1, pgb_t2_report, pgb_t3_report, protocol, results, rollout, signature, tasks
from .runner.manifest import POLICY_FAILED

REPORTS = {"PG-T2": pgb_t2_report, "PG-T3": pgb_t3_report}
RECORDS, RUNS = "records", "runs"
T1_CONSTANTS = {"judge": pgb_t1.JUDGE_VALUES, "criterion_id": pgb_t1.CRITERION_ID, "headline_criterion": pgb_t1.HEADLINE_CRITERION,
                "b_rise_m": pgb_t1.B_RISE_M, "b_hold_s": pgb_t1.B_HOLD_S}


def release_block(task_id, frozen_dir, limits_path) -> dict:
    """What the records of a task must have been made with: frozen set, scoring configuration, limits and rollout signatures."""
    limits_data, limits_sha = limits.load(limits_path)
    man = json.loads((Path(frozen_dir) / "manifest.json").read_text(encoding="utf-8"))
    return {"frozen_sets": {task_id: man["frozen_set_sha256"]}, "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256,
            "limits": {"version": limits_data["version"], "sha256": limits_sha, "pilot": limits_data["pilot"]},
            "rollout_signatures": rollout.release_signatures(frozen_dir, limits_path, task_ids=(task_id,))}


def t1_scoring_parts(parts) -> dict:
    """What the scoring signature of pgb-t1-v1 covers, from the scoring_parts of the task whose rows it scores again."""
    return {"scorer": {"id": pgb_t1.SCORER_ID, "version": __version__}, "judge_constants": T1_CONSTANTS,
            **{k: parts[k] for k in ("scoring_limits_sha256", "force_cards_sha256")}}


def motion_verdicts(folder, episodes, others) -> list:
    """pgb-t1-v1 on the records a task's scorer took. The verdicts `others` stay: a record it refused, a row whose policy failed."""
    out = []
    for e in episodes:
        said = {k: e[k] for k in ("row_id", "start_setting_id", "rollout_signature", "record_sha256", "gpu")}
        try:
            s = pgb_t1.score_record(Path(folder) / e["record"])
        except pgb_t1.Refused as r:
            out.append({"row_id": e["row_id"], "refused": r.word})
            continue
        b = s[pgb_t1.HEADLINE_CRITERION]
        out.append({**said, "success": b["placed"] is True, "non_finite": s["non_finite_row"] is not None, "failure": b["class"]})
    return out + others


def failed_by_policy(folder, task_id, frozen_dir) -> dict:
    """{cell: verdicts} of the rows whose run ended with the policy's own failure: the FAILED of the run holds POLICY_FAILED."""
    ids = {f.parent.name for f in Path(folder).glob("*/FAILED") if f.read_text(encoding="utf-8").strip() == str(POLICY_FAILED)}
    out = {}
    for c in json.loads((Path(frozen_dir) / "manifest.json").read_text(encoding="utf-8"))["cells"] if ids else ():
        if c["task"] == task_id:
            rows = frozen.read_rows(Path(frozen_dir) / task_id.lower() / c["rows_file"]["file"], c["rows_file"])
            out[c["cell"]] = [{**{k: r[k] for k in ("row_id", "start_setting_id", "species", "grade")}, "policy_failed": True}
                              for r in rows if r["row_id"] in ids]
    if unknown := ids - {v["row_id"] for some in out.values() for v in some}:
        raise ValueError(f"{folder}: {', '.join(sorted(unknown))} are not rows of {task_id}")
    return out


def entries_of(task_id, folder, card, seed, frozen_dir, limits_path, release) -> list:
    """The result entries of one checkpoint's records: the task's cells, then the PG-T1 cells of the same rows. The runs are beside them."""
    folder = Path(folder)
    limits_data, _ = limits.load(limits_path)
    failed = failed_by_policy(folder.parent / RUNS, task_id, frozen_dir)
    report, episodes = REPORTS[task_id].score_run(folder, limits_path, frozen_dir, release, allow_partial=True, failed=failed)
    if report["run_refusals"]:
        raise ValueError(f"{folder}: " + "; ".join(r["detail"] for r in report["run_refusals"]))
    # A refused record stands in the file as its row. One beside a record that counts, or of no known row, would leave no trace there.
    shown = {(cell, v["row_id"]) for cell, some in report["verdicts"].items() for v in some if v.get("refused")}
    hidden = [r for r in report["refused_records"] if r["refused"] == "row_twice" or (r["cell"], r["row_id"]) not in shown]
    if hidden:
        raise ValueError(f"{folder}: a row has one record, and every record is one of a row: "
                         + "; ".join(f"{r['record']} [{r['refused']}] {r['detail']}" for r in hidden))
    wrong = results.card_vs_manifest(card, json.loads((folder / "run_manifest.json").read_text(encoding="utf-8")))
    if wrong:
        raise ValueError(f"{folder}: " + "; ".join(wrong))
    out, t1 = [], t1_scoring_parts(report["scoring_parts"])
    for cell in (c.name for c in tasks.task(task_id).cells):
        verdicts = report["verdicts"].get(cell, [])
        if not verdicts:
            continue
        out.append(results.cell_result(card, seed, task_id, cell, report["scorer"], verdicts, limits_data, report["scoring_signature"]))
        motion = motion_verdicts(folder, [e for e in episodes if e["cell"] == cell],
                                 [v for v in verdicts if v.get("refused") or v.get("policy_failed")])
        out += [results.cell_result(card, seed, "PG-T1", c.name, t1["scorer"], motion, limits_data, signature.scoring_signature(t1))
                for c in tasks.PG_T1.cells if c.rows_from == (task_id, cell)]
    return out


def build(task_id, runs, cards, frozen_dir, limits_path, benchmark_version=__version__) -> dict:
    """The results file of every seed of the cards."""
    seeds = [(Path(runs) / card["name"] / f"seed-{s['seed']}", card, s["seed"]) for card in cards for s in card["seeds"]]
    release = release_block(task_id, frozen_dir, limits_path)
    entries = [e for folder, card, seed in seeds
               for e in entries_of(task_id, folder / RECORDS, card, seed, frozen_dir, limits_path, release)]
    body = results.build(release, cards, entries, benchmark_version)
    wrong = results.problems(body, limits.load(limits_path)[0])
    if wrong:
        raise ValueError("\n".join(wrong))
    return body


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m spaceai_benchmark.aggregate", description=__doc__.split("\n\n")[0])
    p.add_argument("--task", required=True, choices=tuple(REPORTS))
    p.add_argument("--runs", required=True, help="folder that holds <card name>/seed-<seed>/ of every card")
    p.add_argument("--cards", required=True, nargs="+", help="model cards (JSON)")
    p.add_argument("--frozen", default="frozen", help="the frozen set the rows ran from (default: frozen)")
    p.add_argument("--limits", required=True, help="the limits file the rows ran with")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        body = build(a.task, a.runs, [results.read_card(c) for c in a.cards], a.frozen, a.limits)
    except ValueError as wrong:
        p.exit(2, f"{p.prog}: {wrong}\n")
    Path(a.out).write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for e in body["results"]:
        grades = "".join(f" {g} {b['successes']}/{b['rows_scored']}," for g, b in e.get("grades", {}).items())
        print(f"{e['model']}, seed {e['seed']}, {e['task']} {e['cell']}: {e['successes']}/{e['rows_scored']} of {e['rows_frozen']} rows,"
              + grades, e["status"])
    for s in body["task_score"]:
        print(f"{s['model']}, {s['task']} score:", "none, rows are missing" if s["score"] is None else
              "{:.1f} % [{:.1f}, {:.1f}]".format(*(100 * v for v in (s["score"], *s["interval"]))), f"({s['status']})")
        for p in s["starts_passed"] or ():
            print(f"{s['model']}, seed {p['seed']}, {s['task']}: {p['passed']} of {p['starts']} starts pass in all of their",
                  f"{p['rows_per_start']} rows")
    for line in (*results.gpu_notes(body), *compare.lines([body])):
        print(line)
    if missing := results.left_out(body):
        print("Rows without a result, and a submission has one of every row:", *missing, sep="\n  ")
        print(f"A row whose policy failed counts as a failure by the file {RUNS}/<row>/FAILED of its run. Is that folder beside {RECORDS}/?")


if __name__ == "__main__":
    main()
