"""Interval of a success rate k/n, and the paired comparison of two policies on the same rows (protocol section 10)."""

import math

import numpy as np

from . import protocol

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95):
    """Wilson score interval (lower, upper) of k successes in n trials."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def starts_passed(rows, per_start: int) -> dict:
    """How many start settings pass in all of their `per_start` rows, with the Wilson interval over start settings.

    `rows` is [(start setting, passed)]. A start setting with a row that is not scored is left out and counted apart.
    """
    by = {}
    for start, passed in rows:
        by.setdefault(start, []).append(bool(passed))
    if any(len(v) > per_start for v in by.values()):
        raise ValueError(f"a start setting has more than {per_start} rows")
    whole = [all(v) for v in by.values() if len(v) == per_start]
    k, n = sum(whole), len(whole)
    return {"rows_per_start": per_start, "starts": n, "passed": k, "rate": k / n if n else None,
            "interval": list(wilson(k, n)) if n else None, "starts_not_complete": len(by) - n}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from the discordant counts b (A only) and c (B only): a binomial test at 1/2."""
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be >= 0, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def paired_sign_p(differences) -> float:
    """Two-sided exact p of whole-number differences between two policies, one for each start setting: how often their sum lies as far from 0 as
    here, or further, when each keeps its size and falls to either side with probability 1/2. Where all sizes
    are 1 this is `mcnemar_exact`; it also takes starts of unlike weight."""
    sizes = [abs(int(d)) for d in differences if d]
    seen, reach = abs(sum(int(d) for d in differences)), sum(sizes)
    chance = np.zeros(2 * reach + 1)
    chance[reach] = 1.0
    for d in sizes:
        chance = 0.5 * (np.roll(chance, d) + np.roll(chance, -d))       # what is rolled over the end is 0: the sum never passes `reach`
    return min(1.0, float(chance[np.abs(np.arange(-reach, reach + 1)) >= seen].sum()))


def paired_bootstrap(strata, resamples: int = protocol.BOOTSTRAP_RESAMPLES, seed: int = protocol.BOOTSTRAP_SEED,
                     level: float = protocol.INTERVAL_LEVEL) -> dict:
    """Difference of success rates A - B over paired outcomes, with a percentile bootstrap interval by start setting.

    `strata` is {stratum: {start setting: [(a, b), ...]}}, a and b 0 or 1, one pair per row and training seed. Each
    draw takes as many settings as the stratum has, with replacement, and every pair of a drawn setting; a stratum
    (a cell) keeps its size, so pooling cells does not change their mix.
    """
    rng = np.random.default_rng(seed)
    sum_a = np.zeros(resamples)
    sum_b = np.zeros(resamples)
    count = np.zeros(resamples)
    tot_a = tot_b = tot_n = 0
    for name in sorted(strata):
        units = [strata[name][u] for u in sorted(strata[name])]
        if not units:
            continue
        a = np.array([sum(int(x) for x, _ in pairs) for pairs in units], dtype=float)
        b = np.array([sum(int(y) for _, y in pairs) for pairs in units], dtype=float)
        m = np.array([len(pairs) for pairs in units], dtype=float)
        if (m == 0).any():
            raise ValueError(f"stratum {name}: a start setting without pairs")
        tot_a, tot_b, tot_n = tot_a + a.sum(), tot_b + b.sum(), tot_n + m.sum()
        draw = rng.integers(0, len(units), size=(resamples, len(units)))
        sum_a += a[draw].sum(axis=1)
        sum_b += b[draw].sum(axis=1)
        count += m[draw].sum(axis=1)
    if tot_n == 0:
        raise ValueError("no pairs to compare")
    diffs = (sum_a - sum_b) / count
    lo, hi = np.quantile(diffs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"diff": float((tot_a - tot_b) / tot_n), "interval": [float(lo), float(hi)], "pairs": int(tot_n),
            "resamples": int(resamples), "seed": int(seed), "level": float(level)}


def paired_compare(strata, **kw) -> dict:
    """Rates of A and B on their paired rows, the bootstrap difference and the exact McNemar p beside it."""
    pairs = [p for units in strata.values() for ps in units.values() for p in ps]
    k_a = sum(int(a) for a, _ in pairs)
    k_b = sum(int(b) for _, b in pairs)
    b_only = sum(1 for a, b in pairs if a and not b)
    c_only = sum(1 for a, b in pairs if b and not a)
    out = {"pairs": len(pairs), "k_a": k_a, "k_b": k_b,
           "rate_a": k_a / len(pairs) if pairs else None, "rate_b": k_b / len(pairs) if pairs else None,
           "a_only": b_only, "b_only": c_only, "mcnemar_p": mcnemar_exact(b_only, c_only)}
    out["bootstrap"] = paired_bootstrap(strata, **kw) if pairs else None
    return out
