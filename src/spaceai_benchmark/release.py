"""Whether a results file belongs to this version of the benchmark.

`results.problems` finds what does not agree within a file. A file can agree with itself and still have been made with other frozen rows,
other limits, another way to simulate or another scorer. `problems` finds that too: it holds the file against what the code, the limits
file and the frozen set of this version give, by the functions that build a results file. No hash is written down here.
"""

import functools
from pathlib import Path

from . import __version__, aggregate, limits, pgb_t2_report, results, rollout, signature, tasks

LIMITS_FILE = "limits/limits_20261224_press.json"
TASKS = tuple(aggregate.REPORTS)      # those with a results file; the cells of PG-T1 are in the same files


def rows_from(task_id, cell) -> str:
    """The task whose frozen rows a cell scores: PG-T1 scores those of PG-T2 and PG-T3 again."""
    return next((c.rows_from[0] for c in tasks.PG_T1.cells if task_id == tasks.PG_T1.id and c.name == cell), task_id)


@functools.lru_cache(maxsize=None)
def of(task_id, root=".", version=__version__) -> dict:
    """What a results file of a task holds in this version: its `release`, the data of the `limits` file, and for every (task, cell) of the
    file the `scorers`, each with its signature, and the frozen `rows`, {row id: start setting}. With another `version`, what a file held
    that this code would have made under that number: the scorers carry it, so it is in their signatures."""
    root = Path(root)
    numbered = lambda parts: {**parts, "scorer": {**parts["scorer"], "version": version}}
    path = root / LIMITS_FILE
    data, scorers, rows = limits.load(path)[0], {}, {}
    folder, task = root / "frozen", tasks.task(task_id)
    block = aggregate.release_block(task_id, folder, path)
    parts = aggregate.REPORTS[task_id].scoring_parts(data, pgb_t2_report.force_cards(folder, task))
    by_cell = {}
    for r in rollout.task_rows(folder, task_id).values():
        by_cell.setdefault(r["cell"], []).append(r)
    cells = {(task_id, c.name): (c.name, parts) for c in task.cells}
    cells |= {(tasks.PG_T1.id, c.name): (c.rows_from[1], aggregate.t1_scoring_parts(parts))
              for c in tasks.PG_T1.cells if c.rows_from[0] == task_id}
    for key, (cell, said) in cells.items():
        said = numbered(said)
        rows[key], scorers[key] = by_cell[cell], (said["scorer"], signature.scoring_signature(said))
    return {"release": block, "limits": data, "scorers": scorers,
            "rows": {key: {r["row_id"]: r["start_setting_id"] for r in some} for key, some in rows.items()}}


def problems(body, root=".", version=__version__) -> list:
    """Everything wrong with the results file of one task: first what does not agree within it (`results.problems`), and in a file that
    agrees with itself what is not of this version, or of these rules under another `version`. `root` is the folder with `limits/` and
    `frozen/`."""
    inside = results.problems(body)
    if inside:
        return inside
    if not body["results"]:
        return ["the file holds no results"]
    named = sorted({rows_from(e["task"], e["cell"]) for e in body["results"]} | set(body["release"]["frozen_sets"]))
    if len(named) != 1 or named[0] not in TASKS:
        return [f"a results file is of one task of {', '.join(TASKS)}; this one names {', '.join(named)}"]
    ours = of(named[0], str(root), version)
    out = [] if body["benchmark_version"] == version else [f"benchmark_version is {body['benchmark_version']}, not {version}"]
    out += [f"release.{k} is not the one of this version" for k, v in ours["release"].items() if body["release"][k] != v]
    for e in body["results"]:
        out += [f"{e['model']} seed {e['seed']} {e['task']} {e['cell']}: {p}" for p in _entry_problems(e, ours)]
    return out + results.problems(body, ours["limits"])


def _entry_problems(e, ours) -> list:
    rows, (scorer, signed) = (ours[k][e["task"], e["cell"]] for k in ("rows", "scorers"))
    out = [] if e["scorer"] == scorer else [f"scored by {e['scorer']}, this version has {scorer}"]
    out += [] if e["scoring_signature"] == signed else ["scoring_signature is not the one of this version"]
    held = {}
    for start in rows.values():
        held[start] = held.get(start, 0) + 1
    other = [s for s, (_, n) in e["starts"].items() if n > held.get(s, 0)]
    out += [f"{len(other)} starts are not those of the frozen rows, such as {other[0]}"] if other else []
    said = [r["row_id"] for r in e["refused"]]
    other = sorted({r for r in said if r not in rows or said.count(r) > 1})
    return out + ([f"{len(other)} rows are not frozen rows or are there twice, such as {other[0]}"] if other else [])
