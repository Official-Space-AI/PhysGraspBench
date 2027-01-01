"""Which policies can be told apart by their scores: on every task, each policy against the one whose score is next above it.

    python -m spaceai_benchmark.compare results_mine.json results_theirs.json

This compares the checkpoints that ran, and not two ways of training: where the seeds of one recipe do well and badly, two equal recipes can
be told apart by the seeds they happened to get.

Two policies ran the same frozen starts, so one run of each is compared start by start, a start with the weight it has in the score. If the
two were equally good, each start on which they differ could as well have fallen to the other side; the p is how often the whole then lies as
far apart as here (`stats.paired_sign_p`, McNemar's exact test where every start weighs the same). Up to 0.05 they are told apart.

A policy with several training seeds has several runs. Every run of the one is then held against every run of the other, and the p is twice
the middle one of all these: where it is up to 0.05, half of the pairs have a p up to 0.025, and for equally good policies that happens in at
most 0.05 of the cases, however much the pairs have in common. Tests on the mean of the seeds do not keep to 0.05 near a score of 1
(docs/scope.md).

Another type of GPU rounds differently and a few rows can end another way, so each type has a list of its own.

This is a reading aid. It changes no score, and the comparison the protocol declares for PG-T2 (section 10) stays the one it is. It gives no
places: of three policies the first and the last can be told apart where neither can be from the one between them.
"""

import argparse
import math
from collections import Counter
from itertools import product
from statistics import median

from . import results

groups_of = results._start_groups       # the cells that make the score of a task
LEVEL = 0.05
CHECKPOINTS_ONLY = ("This compares the checkpoints that ran. It does not say that one way of training is better than another: other seeds of it can "
                    "score otherwise.")


def runs_of(bodies: list) -> dict:
    """{task: {policy: its score, its entries and the starts each run passed}} of the policies that ran the cells of the score whole, and
    [(task, policy)] of those that ran a part of them."""
    out, short = {}, []
    for body in bodies:
        cards = {c["name"]: c for c in body["models"]}
        for said in body["task_score"]:
            task_id, name = said["task"], said["model"]
            cells = [c for group in groups_of(task_id) for c, _ in group]
            seeds = {s["seed"]: {e["cell"]: e for e in body["results"] if (e["model"], e["seed"], e["task"]) == (name, s["seed"], task_id)}
                     for s in cards[name]["seeds"]}
            if any(c not in at or at[c]["rows_scored"] != at[c]["rows_frozen"] for at in seeds.values() for c in cells):
                if any(c in at for at in seeds.values() for c in cells):       # a file of PG-T3 names PG-T1 for its other cells alone
                    short.append((task_id, name))
                continue
            passed = [[results._passed_starts([at[c]["starts"] for c, _ in group]) for group in groups_of(task_id)] for at in seeds.values()]
            ran = out.setdefault(task_id, {})
            again = 1 + sum(n == name or n.startswith(f"{name}, file ") for n in ran)     # the same policy in another file, as after a second run
            ran[name if again == 1 else f"{name}, file {again}"] = {
                "score": sum(sum(p.values()) / len(p) for run in passed for p in run) / len(passed) / len(passed[0]),
                "seeds": seeds, "cells": cells, "passed": passed, "told": cards[name]["track"] == "privileged",
                "rows": set(body["release"]["frozen_sets"].values()),
                "ways": {c: [set(at[c]["rollout_signatures"]) for at in seeds.values()] for c in cells}}
    return out, short


def why_not(a: dict, b: dict) -> str | None:
    """Why the runs of two policies cannot be compared; None when they can."""
    if a["rows"] != b["rows"] or [set(p) for p in a["passed"][0]] != [set(p) for p in b["passed"][0]]:
        return "other starts"
    ran = lambda x, c: set().union(*x["ways"][c])
    scored = lambda x, c: {at[c]["scoring_signature"] for at in x["seeds"].values()}
    if any(scored(a, c) != scored(b, c) or ran(a, c) and ran(b, c) and ran(a, c) != ran(b, c) for c in a["cells"]):
        return "run or scored by other rules"
    return None


def gpu_of(policy: dict) -> str:
    """The type of GPU the runs of a policy were made on; nothing when it failed by itself in every row and left no record."""
    return " and ".join(sorted({at[c]["gpu"] for at in policy["seeds"].values() for c in policy["cells"] if at[c]["gpu"]}))


def run_p(a: list, b: list) -> float:
    """The p of one run against another, each {start setting: passed} for every group of cells of the score."""
    whole = math.lcm(*(len(p) for p in a))
    return results.stats.paired_sign_p([(whole // len(p)) * (p[s] - q[s]) for p, q in zip(a, b) for s in p])


def pair(a: dict, b: dict) -> dict:
    """How many pairs of runs two policies have, and the p of the two."""
    ps = [run_p(x, y) for x, y in product(a["passed"], b["passed"])]
    return {"runs": len(ps), "p": ps[0] if len(ps) == 1 else min(1.0, 2 * median(ps))}


def table(policies: dict) -> list:
    """The policies of a task from the highest score down, as (name, score, against the one above): None for the first, else their `pair`, or
    the reason why they are not compared."""
    names = sorted(policies, key=lambda n: (-policies[n]["score"], n))
    above = [None, *names]
    return [(n, policies[n]["score"], None if a is None else why_not(policies[a], policies[n]) or pair(policies[a], policies[n]))
            for a, n in zip(above, names)]


def lines(bodies: list) -> list:
    """What to print below a table of results, nothing when no task has two policies. Policies that are told the way of the arm stand apart,
    and so does each type of GPU."""
    out = []
    whole, short = runs_of(bodies)
    left = [(task_id, name, "rows are missing") for task_id, name in short]
    left += [(task_id, name, "the policy itself failed in every row") for task_id, some in whole.items() for name, x in some.items() if not gpu_of(x)]
    held = Counter([task_id for task_id, _ in short] + [task_id for task_id, some in whole.items() for _ in some])
    for task_id, policies in sorted(whole.items()):
        for told in (False, True):
            some = {n: x for n, x in policies.items() if x["told"] == told and gpu_of(x)}
            if len(some) < 2:
                continue
            gpus = sorted({gpu_of(x) for x in some.values()})
            for gpu in gpus:
                rows = table({n: x for n, x in some.items() if gpu_of(x) == gpu})
                said = [task_id, *["told the way of the arm"] * told, *[f"on {gpu}"] * (len(gpus) > 1)]
                out.append(f"{', '.join(said)}, from the highest score down:")
                for name, score, against in rows:
                    if against is None:
                        said = "" if len(rows) > 1 else ": NOT COMPARED, the only one on this type of GPU"
                    elif isinstance(against, str):
                        said = f": NOT COMPARED with the one above, {against}"
                    else:
                        said = (f": {'told apart' if against['p'] <= LEVEL else 'CANNOT be told apart'} from the one above, p {against['p']:.2g}"
                                + (f" from {against['runs']} pairs of runs" if against["runs"] > 1 else ""))
                    out.append(f"  {score:.3f} {name}{said}")
    out += [f"{task_id}, {name}: left out, {why}" for task_id, name, why in left if held[task_id] > 1]
    return out + [CHECKPOINTS_ONLY if any(line.startswith("  ") for line in out) else "No two policies are left to compare."] if out else []


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m spaceai_benchmark.compare", description=__doc__.split("\n\n")[0])
    p.add_argument("files", nargs="+", help="results files; the same policy may be in two, after a second run")
    print("\n".join(lines([results.load(f) for f in p.parse_args(argv).files]) or ["no task has two policies in these files"]))


if __name__ == "__main__":
    main()
