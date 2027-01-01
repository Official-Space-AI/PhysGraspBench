"""The frozen tofu starts made with new cards, against the set before: the same draw, and every settle sound (CPU).

    PYTHONPATH=src python tools/check_tofu_starts.py NEW_FROZEN OLD_FROZEN LIMITS_FILE

The cards change what the tofu does while it settles, not how a start is drawn, so a row may differ from the row of the same id
only in the card and in what comes out of its settle. The last line is `VERDICT ok` or how many problems there are.
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

from spaceai_benchmark import freeze, frozen, rollout
from spaceai_benchmark.signature import signature

OF_THE_CARD = {"card_sha256", "settled_pose", "settled_centre_xy_m", "settled_state_sha256", "arm_plan_sha256", "gates", "nominal_pose"}
HALF = {"row_id", "cell", "given_share"}


def rows_of(folder, cell, which="rows_file"):
    return frozen.read_rows(folder / cell["task"].lower() / cell[which]["file"], cell[which])


def main(new, old, limits_file):
    bad = 0

    def check(ok, *words):
        nonlocal bad
        bad += not ok
        print("ok  " if ok else "BAD ", *words)

    man, was = (json.loads((d / "manifest.json").read_text()) for d in (new, old))
    now, before = ({(c["task"], c["cell"]): c for c in m["cells"]} for m in (man, was))
    check(man["complete"] and set(now) == set(before), "complete, the cells", sorted(now), man["frozen_set_sha256"])
    changed, shift, n = collections.Counter(), [], 0
    for k in sorted(now):
        a, b = rows_of(new, now[k]), rows_of(old, before[k])
        check([r["row_id"] for r in a] == [r["row_id"] for r in b], k, len(a), "rows with the ids of before, in that order")
        turned = [[r["seed"] for r in rows_of(d, c[k], "rejected_file")] for d, c in ((new, now), (old, before)) if "rejected_file" in c[k]]
        check(len(turned) != 1 and turned[:1] == turned[1:], k, "candidates turned down", *turned)
        for x, y in zip(a, b):
            changed.update(f for f in set(x) | set(y) if x.get(f) != y.get(f))
            shift.append(1e3 * float(np.hypot(*np.subtract(x["settled_centre_xy_m"], y["settled_centre_xy_m"]))))
            for f, h in (("arm_plan_file", "arm_plan_sha256"), ("settled_state_file", "settled_state_sha256")):
                bad += frozen.file_sha256(new / x[f]) != x[h]
            row, sha = freeze.load_frozen_row(new, *k, x["row_id"])
            n += row == x and sha == man["frozen_set_sha256"]
    check(n == sum(c["rows_file"]["rows"] for c in man["cells"]), n, "rows load one by one")
    check(not set(changed) - OF_THE_CARD, "fields that differ and in how many rows", dict(changed))
    print("     settled centre moved, mm: median %.4f, largest %.4f" % (np.median(shift), max(shift)))
    half, train = (rows_of(new, now["PG-T2", c]) for c in ("train_half", "train"))
    differ = collections.Counter(f for x, y in zip(half, train) for f in set(x) | set(y) if x.get(f) != y.get(f))
    check(dict(differ) == dict.fromkeys(HALF, len(train)) and len(half) == len(train), "train_half is train but for", dict(differ))
    settings, support, speed, failed = set(), collections.defaultdict(list), [], []
    for d in sorted((new / freeze.SETTLE_DIR).iterdir()):
        if not d.is_dir():
            continue
        r = freeze.settle_result(new, d.name)
        if r is None:
            failed.append(d.name)
            continue
        with np.load(new / freeze.STATE_DIR / r["state_file"], allow_pickle=False) as state:
            key = json.loads(str(state["__header__"]))["key"]
            bad += not all(np.isfinite(state[f]).all() for f in state.files if f != "__header__" and state[f].dtype.kind == "f")
        settings.add(signature({"solver": key["solver"], "contact": key["contact"], "engine": key["engine"]}))
        support[r["job"]["card_id"]].append(r["measurements"]["plate_over_weight_last_0p1s"])
        speed.append(r["measurements"]["com_speed_last_0p1s_mm_s"])
        if not r["passed"]:
            failed.append(d.name)
    check(not failed, len(speed), "settles pass their gate, not:", failed)
    check(len(settings) == 1, "one solver, contact and engine for all settles")
    for card, v in sorted(support.items()):
        print("     %s: plate force over weight %.5f to %.5f, median %.5f, %d settles" % (card, min(v), max(v), np.median(v), len(v)))
    print("     fastest centre of mass at the end of a settle: %.5f mm/s" % max(speed))
    print("     release signatures", json.dumps(rollout.release_signatures(new, limits_file)))
    print("VERDICT", "ok" if not bad else f"{bad} problems")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main(*map(Path, sys.argv[1:4])))
