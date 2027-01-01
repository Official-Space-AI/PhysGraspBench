#!/usr/bin/env python3
"""The primary comparison of two models on PG-T2: the difference of their task scores, paired by start (docs/eval_protocol.md, section 10).

    python tools/compare_models.py rows A_NAME=A_DIR B_NAME=B_DIR -o rows.csv    one line a frozen row: which seed of which model passed it
    python tools/compare_models.py compare rows.csv                              A minus B, with the differences for each cell and seed beside it

A_DIR holds seed-<k>/pgb_t2_episodes.jsonl, the scorer's verdicts of every seed that ran. Both models need the same seeds.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spaceai_benchmark import results, stats  # noqa: E402

TASK_ID, EPISODES = "PG-T2", "pgb_t2_episodes.jsonl"
FIXED = ("row_id", "cell", "grade", "start_setting_id")


def read_verdicts(named) -> list:
    """One dict a row: its FIXED columns and `<model>-s<seed>`, 1 for a row that passed. A seed that lacks a row is refused."""
    rows, columns = {}, []
    for item in named:
        name, _, folder = item.partition("=")
        seeds = sorted(Path(folder).glob(f"seed-*/{EPISODES}"))
        if not seeds:
            raise ValueError(f"{folder}: no seed-<k>/{EPISODES}")
        for path in seeds:
            columns.append(f"{name}-s{path.parent.name.removeprefix('seed-')}")
            for e in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
                rows.setdefault(e["row_id"], {k: e[k] for k in FIXED})[columns[-1]] = int(e["success"] and not e["non_finite"])
    missing = [r["row_id"] for r in rows.values() if any(c not in r for c in columns)]
    if missing:
        raise ValueError(f"{len(missing)} rows lack a verdict of a seed, the first is {missing[0]}")
    return [rows[k] for k in sorted(rows)]


def models_of(rows) -> dict:
    """{model: {seed: its column}} in the order of the columns."""
    out = {}
    for c in rows[0]:
        if c not in FIXED:
            name, _, seed = c.rpartition("-s")
            out.setdefault(name, {})[int(seed)] = c
    if len(out) != 2 or len({tuple(sorted(s)) for s in out.values()}) != 1:
        raise ValueError(f"need two models with the same seeds, the rows have {', '.join(f'{m} {sorted(s)}' for m, s in out.items())}")
    return out


def starts(rows, column, cell) -> dict:
    out = {}
    for r in rows:
        if r["cell"] == cell:
            at = out.setdefault(r["start_setting_id"], [0, 0])
            at[0] += int(r[column])
            at[1] += 1
    return out


def compare(rows) -> dict:
    (a, seeds_a), (b, seeds_b) = models_of(rows).items()
    cells = results.headline_cells(TASK_ID)
    of = lambda columns, seeds: {s: {c: starts(rows, columns[s], c) for c in cells} for s in seeds}  # noqa: E731
    line = lambda seeds: dict(zip(("difference", "interval"), results.score_difference(TASK_ID, of(seeds_a, seeds), of(seeds_b, seeds))))  # noqa: E731
    out = {"task": TASK_ID, "a": a, "b": b, "seeds": sorted(seeds_a), "primary": line(sorted(seeds_a)),
           "per_seed": {s: line([s]) for s in sorted(seeds_a)}, "per_cell": {}}
    for cell in dict.fromkeys(r["cell"] for r in rows):
        mine = [r for r in rows if r["cell"] == cell]

        def paired(seeds):
            units = {}
            for r in mine:
                units.setdefault(r["start_setting_id"], []).extend((int(r[seeds_a[s]]), int(r[seeds_b[s]])) for s in seeds)
            return stats.paired_compare({cell: units})

        pooled = paired(sorted(seeds_a))
        del pooled["mcnemar_p"]     # never on rows pooled over seeds (section 10)
        out["per_cell"][cell] = {"headline": cell in cells, "all_seeds": pooled, "per_seed": {s: paired([s]) for s in sorted(seeds_a)}}
    return out


def show(out) -> str:
    points = lambda d, i: f"{100 * d:+.1f} points [{100 * i[0]:+.1f}, {100 * i[1]:+.1f}]"  # noqa: E731
    lines = [f"{out['task']} score, {out['a']} minus {out['b']}, seeds {out['seeds']}: {points(*out['primary'].values())}"]
    lines += [f"  seed {s}: {points(*d.values())}" for s, d in out["per_seed"].items()]
    for cell, c in out["per_cell"].items():
        for name, q in (("all seeds", c["all_seeds"]), *((f"seed {s}", q) for s, q in c["per_seed"].items())):
            p = f", McNemar p {q['mcnemar_p']:.2g}" if "mcnemar_p" in q else ""
            lines.append(f"{cell}{'' if c['headline'] else ' (not in the score)'}, {name}: {q['k_a']} and {q['k_b']} of {q['pairs']}, "
                         f"{points(q['bootstrap']['diff'], q['bootstrap']['interval'])}{p}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("rows")
    p.add_argument("models", nargs=2, metavar="NAME=DIR")
    p.add_argument("-o", "--out", type=Path, required=True)
    p = sub.add_parser("compare")
    p.add_argument("rows", type=Path)
    p.add_argument("--json", type=Path, help="write every number here, too")
    a = ap.parse_args(argv)
    if a.command == "rows":
        rows = read_verdicts(a.models)
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} rows, {len(rows[0]) - len(FIXED)} runs")
        return 0
    with open(a.rows, newline="", encoding="utf-8") as f:
        out = compare(list(csv.DictReader(f)))
    print(show(out))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
