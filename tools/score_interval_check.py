#!/usr/bin/env python3
"""How often the 95 % interval of a task score holds the true score, for policies whose true rates are known (docs/eval_protocol.md, section 10).

    python tools/score_interval_check.py [--runs 1500]

Each line is one kind of policy on a task with these start settings. Its runs are drawn at random, and two intervals are made of each: the
bootstrap alone, and results._score's, which gives a part without spread its Wilson interval. The first two rates are over the runs in
which some part has no spread, the last two over all runs.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spaceai_benchmark import results  # noqa: E402

# (start settings of each part of the score, true rate of each part): PG-T3; PG-T2; PG-T1.
CASES = (((50,), (0.99,)), ((50,), (0.97,)), ((50,), (0.02,)), ((120, 60), (0.99, 0.98)), ((120, 60), (0.6, 0.99)),
         ((120, 60), (0.01, 0.3)), ((120, 60, 60), (0.99, 0.99, 0.98)))
RESAMPLES = 1000


def bootstrap(groups) -> list:
    return results._percentiles(np.mean(results._draws([results._share_of_seeds(g) for g in groups], RESAMPLES, 0), axis=0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=1500)
    runs, rng = ap.parse_args(argv).runs, np.random.default_rng(0)
    print("| Starts | True rates | Runs with a part without spread | Bootstrap alone | With Wilson | All runs, bootstrap alone | All runs, with Wilson |")
    print("|---|---|---|---|---|---|---|")
    for starts, rates in CASES:
        true, held, flat = np.mean(rates), [], []
        for _ in range(runs):
            groups = [[dict(enumerate((rng.random(n) < p).tolist()))] for n, p in zip(starts, rates)]
            flat.append(any(len(set(seed.values())) == 1 for seed, in groups))
            held.append([lo - 1e-12 <= true <= hi + 1e-12 for lo, hi in (bootstrap(groups), results._score(groups, resamples=RESAMPLES)[1])])
        held, flat = np.array(held), np.array(flat)
        some = held[flat].mean(axis=0) if flat.any() else (float("nan"),) * 2
        print(f"| {', '.join(map(str, starts))} | {', '.join(map(str, rates))} | {flat.mean():.2f} | "
              + " | ".join(f"{x:.3f}" for x in (*some, *held.mean(axis=0))) + " |", flush=True)


if __name__ == "__main__":
    main()
