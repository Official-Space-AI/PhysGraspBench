"""Cell files generated from the task declarations.

`python -m spaceai_benchmark.cells` checks the three declarations of tasks.py and, only when they are valid, writes one
YAML file per cell and a manifest into `cells/`.
A cell file holds the cell (rows, objects, grasp settings, seed rule) and the task's whole declaration.
The manifest lists every cell with its rows, seed rule, declaration hash and file hash.
The files are generated: edit the declaration, not the files, and generate again.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import yaml

from . import protocol
from .spec import DeclarationError, check, declaration, declaration_hash, plain
from .tasks import TASKS

GENERATOR = "python -m spaceai_benchmark.cells"
HEADER = (
    "# Generated, edit the declaration, not this file.\n"
    "# Source: src/spaceai_benchmark/tasks.py and scene.py; regenerate with `{gen} --out cells`.\n"
).format(gen=GENERATOR)
MANIFEST = "manifest.yaml"


def cell_path(task, cell) -> str:
    """Path of a cell file relative to the output folder."""
    return f"{task.slug}/{cell.name}.yaml"


def seed_rule(task, cell) -> str:
    """How the rows of a cell are drawn from seeds, in words."""
    if cell.rows_from is not None:
        src_task, src_cell = cell.rows_from
        return f"no rows of its own: the {src_task} {src_cell} rows and records are re-scored, no new rollouts"
    if cell.starts_from is not None:
        return (f"no draws of its own: start setting k is start setting k of the {task.id} {cell.starts_from} cell with the same "
                f"values and the same settled state; the policy is given {cell.given_share:g} x the grade's limit and is judged on it")
    last = cell.seed_base + protocol.CELL_SEED_BAND - 1
    parts = [
        f"candidate i (i = 0, 1, ...) draws its start setting from seed {cell.seed_base} + i",
        "candidates are tried in seed order; a rejected candidate is listed with its reason next to the row file",
        f"the first {cell.start_settings} valid start settings are kept, numbered k = 0, 1, ... after acceptance",
    ]
    if cell.object_rule == "each":
        parts.append(f"each start setting gives one row per object ({', '.join(cell.objects)}) with the same drawn "
                     "values; a start setting invalid for any object is dropped for all")
    elif len(cell.objects) > 1:
        parts.append(f"start setting k is a row of object k mod {len(cell.objects)} in the order "
                     f"({', '.join(cell.objects)}), and a candidate is checked as that object")
    if cell.grasp == "ga_s":
        n = len(task.ga_s_settings())
        parts.append(f"start setting k takes GA-S setting k mod {n}, and a candidate is checked under that setting")
    parts.append(f"seeds end at {last}; the build stops if it runs out")
    return "; ".join(parts)


def grasp_block(task, cell) -> dict:
    """The grasp geometry of a cell's rows: the central ranges, or the GA-S settings with their row counts."""
    if cell.grasp == "central":
        return {"kind": "central",
                **{r.name: {"unit": r.unit, "uniform": list(r.train)} for r in task.grasp_factors}}
    settings = task.ga_s_settings()
    rows = cell.rows_per_setting(len(settings))
    return {
        "kind": "ga_s",
        "rule": f"accepted start setting k takes setting k mod {len(settings)}",
        "settings": [{"index": s.index, **plain(s.values), "rows": n} for s, n in zip(settings, rows)],
    }


def cell_block(task, cell) -> dict:
    """The cell part of a cell file."""
    d = {
        "name": cell.name,
        "meaning": cell.meaning,
        "headline": cell.headline,
        "force_scored": cell.force_scored,
        "why": cell.why,
        "rows": cell.rows,
        "per_object": plain(cell.per_object),
    }
    if cell.rows_from is not None:
        src_task, src_cell = cell.rows_from
        d["rows_from"] = {"task": src_task, "cell": src_cell, "new_rollouts": 0}
    else:
        d["start_settings"] = cell.start_settings
        d["objects"] = list(cell.objects)
        d["object_rule"] = cell.object_rule
        d["grasp"] = grasp_block(task, cell)
        d["per_row_physics"] = plain(task.per_row_physics)
        if cell.starts_from is None:
            d["seed_base"] = cell.seed_base
        else:
            d["starts_from"] = cell.starts_from
            d["given_share"] = cell.given_share
        d["rows_file"] = f"frozen/{task.slug}/{cell.name}.jsonl"
        d["build_command"] = task.build_command.replace("<cell>", cell.name)
    d["seed_rule"] = seed_rule(task, cell)
    return d


def cell_document(task, cell) -> dict:
    """Everything one cell file holds."""
    return {
        "generated": {"by": GENERATOR, "declaration_sha256": declaration_hash(task),
                      "spec_version": task.spec_version},
        "task": task.id,
        "task_name": task.name,
        "cell": cell_block(task, cell),
        "declaration": declaration(task),
    }


def dump(doc) -> str:
    """YAML text of a document, with the generated header."""
    body = yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, allow_unicode=True, width=120)
    return HEADER + body


def generate(tasks=TASKS) -> dict:
    """All generated files as {relative path: text}; refuses invalid declarations before producing anything."""
    check(tasks)
    files = {}
    entries = []
    for t in tasks:
        for c in t.cells:
            path = cell_path(t, c)
            text = dump(cell_document(t, c))
            files[path] = text
            entries.append({
                "task": t.id,
                "cell": c.name,
                "file": path,
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "rows": c.rows,
                "per_object": plain(c.per_object),
                "start_settings": c.start_settings if c.rows_from is None else None,
                "seed_base": c.seed_base,
                "seed_rule": seed_rule(t, c),
                "headline": c.headline,
                "force_scored": c.force_scored,
                "rows_from": None if c.rows_from is None else "/".join(c.rows_from),
                "declaration_sha256": declaration_hash(t),
            })
    manifest = {
        "generated": {"by": GENERATOR},
        "tasks": [{"task": t.id, "name": t.name, "spec_version": t.spec_version, "route": t.route,
                   "time_cap_frames": t.episode_frames, "declaration_sha256": declaration_hash(t)} for t in tasks],
        "rows_of_their_own": sum(c.rows for t in tasks for c in t.cells if c.rows_from is None),
        "cells": entries,
    }
    files[MANIFEST] = dump(manifest)
    return files


def _stale(out: Path, files: dict) -> list:
    """Generated YAML files in `out` that the declarations no longer produce."""
    found = []
    for p in sorted(out.rglob("*.yaml")):
        rel = p.relative_to(out).as_posix()
        if rel not in files and p.read_text(encoding="utf-8").startswith(HEADER.splitlines()[0]):
            found.append(rel)
    return found


def write(out, tasks=TASKS) -> list:
    """Generate and write every cell file and the manifest; returns the paths written."""
    out = Path(out)
    files = generate(tasks)
    for rel in _stale(out, files):
        (out / rel).unlink()
    for rel, text in files.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    return sorted(files)


def differences(out, tasks=TASKS) -> list:
    """Generated files that are missing, changed or stale in `out`."""
    out = Path(out)
    files = generate(tasks)
    diffs = []
    for rel, text in files.items():
        p = out / rel
        if not p.exists():
            diffs.append(f"missing: {rel}")
        elif p.read_text(encoding="utf-8") != text:
            diffs.append(f"changed: {rel}")
    diffs.extend(f"stale: {rel}" for rel in _stale(out, files))
    return diffs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog=GENERATOR, description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="cells", help="output folder (default: cells)")
    ap.add_argument("--check", action="store_true", help="only compare the folder with what would be generated")
    ap.add_argument("--task", help="print the cell file of one task and cell instead of writing (needs --cell)")
    ap.add_argument("--cell", help="cell name, with --task")
    args = ap.parse_args(argv)
    try:
        if args.task or args.cell:
            if not (args.task and args.cell):
                print("error: --task and --cell go together", file=sys.stderr)
                return 2
            check(TASKS)
            t = next((t for t in TASKS if args.task in (t.id, t.slug)), None)
            if t is None:
                print(f"error: no task {args.task!r}; tasks are {[x.id for x in TASKS]}", file=sys.stderr)
                return 2
            c = next((c for c in t.cells if c.name == args.cell), None)
            if c is None:
                print(f"error: {t.id} has no cell {args.cell!r}; its cells are {[x.name for x in t.cells]}",
                      file=sys.stderr)
                return 2
            sys.stdout.write(dump(cell_document(t, c)))
            return 0
        if args.check:
            diffs = differences(args.out)
            for d in diffs:
                print(d)
            print("cells are up to date" if not diffs else f"{len(diffs)} differences; regenerate the cells")
            return 1 if diffs else 0
        written = write(args.out)
        print(f"wrote {len(written)} files to {args.out}")
        return 0
    except DeclarationError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
