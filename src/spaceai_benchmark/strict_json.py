"""Strict JSON, read the same way for a record's footer and a limits file.

The rules are format 2.0's (OpenPhysGraspGen docs/dataset/format.md @a063f2a): no key repeated in an object, floats
that are finite, integers that fit int64, and objects and arrays nested at most 32 levels deep.
"""

import itertools
import json
import math
import re

MAX_NESTING = 32


def _object(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"key {k!r} is repeated")
        d[k] = v
    return d


def _constant(name):
    raise ValueError(f"{name} is not a JSON number")


def _float(text):
    v = float(text)
    if not math.isfinite(v):  # a literal such as 1e999 parses to infinity
        raise ValueError(f"number {text[:40]} does not fit float64")
    return v


def _int(text):
    v = int(text) if len(text) <= 20 else None  # int64 takes at most 19 digits and a sign
    if v is None or not -2**63 <= v < 2**63:
        raise ValueError(f"integer {text[:40]} does not fit int64")
    return v


def nesting(text: str) -> int:
    """How many levels the objects and arrays of a JSON text nest."""
    bare = re.sub(r'"[^"]*"', "", re.sub(r"\\.", "", text, flags=re.DOTALL))
    return max(itertools.accumulate(1 if c in "[{" else -1 for c in re.findall(r"[\[\]{}]", bare)), default=0)


def loads(text: str):
    """The value of a strict JSON text; raises ValueError with the reason."""
    # Counted before parsing: how deep the parser itself can go depends on the Python.
    if nesting(text) > MAX_NESTING:
        raise ValueError(f"nested deeper than {MAX_NESTING} levels")
    return json.loads(text, object_pairs_hook=_object, parse_constant=_constant, parse_float=_float, parse_int=_int)
