"""The rows of the DP evaluation: dp-vision and dp-touch over every PG-T2 frozen row.

The full list is policy, then cell in declaration order, then row in its row file's order. Job k of n takes the
entries whose place in that list is k mod n, as freeze.pending_jobs shares the settle jobs, so no two Jobs run the same
row and a Job started again gets the same rows. With `--together 30`, for rows that run side by side in one model, it takes
every nth bundle of 30 entries. `--task PG-T3` lists the PG-T3 frozen rows instead, for the scripted baselines there.

    python -m spaceai_benchmark.dp.eval_rows FROZEN_DIR [--task PG-T2] [--shard K/N] [--together 30] [--policies dp-vision,...]

prints one line per entry, `policy task/cell row_id card_id`, and the frozen set hash and counts on stderr.
"""

import argparse
import json
import sys
from pathlib import Path

from .. import freeze, frozen

POLICIES = ("dp-vision", "dp-touch")
BASELINES = ("n21-touch-threshold", "n21-fixed-width")  # may share the shards with the DP runs, listed after them
TASK = "PG-T2"
TASKS = ("PG-T2", "PG-T3")  # the tasks with frozen rows (freeze.cells_with_rows)


def expected_rows(cell) -> int:
    """Rows a cell's declaration gives (freeze.build_cell): its start settings, times its objects when each is run."""
    return cell.start_settings * (len(cell.objects) if cell.object_rule == "each" else 1)


def rows(frozen_dir, task_id=TASK):
    """Every frozen row of the task, cell by cell in declaration order, after checking each row file against the
    manifest and the declared row count; returns (rows, frozen_set_sha256)."""
    frozen_dir = Path(frozen_dir)
    man = json.loads((frozen_dir / "manifest.json").read_text(encoding="utf-8"))
    if man.get("schema") != freeze.FROZEN_SET_SCHEMA:
        raise ValueError(f"{frozen_dir}: not a frozen set")
    out = []
    for t, c in freeze.cells_with_rows():
        if t.id != task_id:
            continue
        entry = next((e for e in man["cells"] if (e["task"], e["cell"]) == (t.id, c.name)), None)
        if entry is None:
            raise KeyError(f"the frozen set has no {t.id} {c.name}")
        got = frozen.read_rows(frozen_dir / t.id.lower() / entry["rows_file"]["file"], entry["rows_file"])
        if len(got) != expected_rows(c):
            raise ValueError(f"{t.id} {c.name}: {len(got)} frozen rows, the declaration gives {expected_rows(c)}")
        out += [{"task": t.id, "cell": c.name, "row_id": r["row_id"], "card_id": r["card_id"]} for r in got]
    if not out:
        raise KeyError(f"no {task_id} cell is declared with rows")
    return out, man["frozen_set_sha256"]


def entries(frozen_rows, policies=POLICIES):
    unknown = [p for p in policies if p not in POLICIES + BASELINES]
    if unknown or len(set(policies)) != len(policies):
        raise ValueError(f"policies must be distinct names from {POLICIES + BASELINES}, got {list(policies)}")
    return [{"policy": p, **r} for p in policies for r in frozen_rows]


def shard(items, k: int, n: int, together: int = 1):
    """Entries k mod n, or, for a run that puts `together` rows in one model, every nth bundle of the list."""
    if not 0 <= k < n:
        raise ValueError(f"shard {k}/{n}: need 0 <= K < N")
    return [e for i, e in enumerate(items) if i // together % n == k]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frozen_dir")
    ap.add_argument("--task", default=TASK, choices=TASKS,
                    help=f"the task whose frozen rows are listed (default {TASK})")
    ap.add_argument("--shard", default="0/1", help="K/N: the entries whose place is K mod N (default 0/1, all)")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--together", type=int, default=1, help="rows run side by side in one model: a shard gets whole bundles")
    a = ap.parse_args(argv)
    k, _, n = a.shard.partition("/")
    try:
        frozen_rows, set_sha = rows(a.frozen_dir, a.task)
        mine = shard(entries(frozen_rows, a.policies.split(",")), int(k), int(n), a.together)
    except (KeyError, ValueError, OSError, frozen.FrozenSetChanged) as exc:
        print(f"[eval-rows] {exc}", file=sys.stderr)
        return 2
    for e in mine:
        print(e["policy"], f"{e['task']}/{e['cell']}", e["row_id"], e["card_id"])
    print(json.dumps({"frozen_set_sha256": set_sha, "task": a.task, "rows": len(frozen_rows), "shard": a.shard,
                      "entries": len(mine)}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
