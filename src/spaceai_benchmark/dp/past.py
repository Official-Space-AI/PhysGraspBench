"""A tofu dataset of dp/convert.py again, its state with the past of the episode (`frames.with_past`).

    python -m spaceai_benchmark.dp.past SET OUT_DIR

writes OUT_DIR/<name of SET>_past. The images, the actions and the order of the episodes are those of SET; only the state columns,
their statistics and the side file change, so a model trained on it differs from one trained on SET in its inputs alone.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import convert, frames, side
from .policy import STATE_KEY


def states(tables):
    """The state rows and the episode of each row, over the data files in order."""
    rows = np.concatenate([np.stack(t[STATE_KEY].to_numpy(zero_copy_only=False)) for t in tables]).astype(np.float32)
    return rows, np.concatenate([t["episode_index"].to_numpy() for t in tables])


def widen(rows, episode, touch):
    """Every episode's rows with their past, and where each episode ends."""
    ends = [*(np.flatnonzero(np.diff(episode)) + 1).tolist(), len(rows)]
    starts = [0, *ends[:-1]]
    if len({int(episode[a]) for a in starts}) != len(starts):
        raise ValueError("the rows of an episode do not follow each other")
    return np.concatenate([frames.with_past(rows[a:b], touch) for a, b in zip(starts, ends)]), ends


def build(source, out_dir):
    """Write the set; returns its side file. A set that is not finished keeps the name <name>.partial."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats

    source = Path(source)
    src = json.loads(side.path_in(source).read_text())
    touch, task = src["variant"] == "touch", src["task"]
    if src["schema"] != side.JAWS or tuple(src["state_names"]) != frames.state_names(task, touch):
        raise ValueError(f"{source}: not a set of dp.convert without a past")
    names = list(frames.state_names(task, touch, past=True))
    root = Path(out_dir) / f"{src['dataset']}_past"
    part = root.with_name(root.name + ".partial")
    if root.exists() or part.exists():
        raise FileExistsError(f"refusing to overwrite {root}")
    shutil.copytree(source, part, ignore=shutil.ignore_patterns("data"))
    files = sorted((source / "data").glob("*/*.parquet"))
    wide, ends = widen(*states([pq.read_table(f, columns=[STATE_KEY, "episode_index"]) for f in files]), touch)
    at = 0
    for f in files:
        table = pq.read_table(f)
        rows = wide[at:at + len(table)]
        at += len(table)
        column = pa.FixedSizeListArray.from_arrays(pa.array(rows.ravel(), pa.float32()), len(names))
        table = table.set_column(table.column_names.index(STATE_KEY), STATE_KEY, column)
        about = json.loads(table.schema.metadata[b"huggingface"])
        about["info"]["features"][STATE_KEY]["length"] = len(names)
        out = part / f.relative_to(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.replace_schema_metadata({**table.schema.metadata, b"huggingface": json.dumps(about).encode()}), out,
                       compression="snappy")

    info = json.loads((part / "meta/info.json").read_text())
    info["features"][STATE_KEY].update(shape=[len(names)], names=names)
    (part / "meta/info.json").write_text(json.dumps(info, indent=4) + "\n")
    column = {STATE_KEY: {"dtype": "float32", "shape": (len(names),), "names": names}}
    per_episode = [compute_episode_stats({STATE_KEY: wide[a:b]}, column) for a, b in zip([0, *ends[:-1]], ends)]
    stats = json.loads((part / "meta/stats.json").read_text())
    stats[STATE_KEY] = {k: np.asarray(v).tolist() for k, v in aggregate_stats(per_episode)[STATE_KEY].items()}
    (part / "meta/stats.json").write_text(json.dumps(stats, indent=4) + "\n")
    at = 0
    for f in sorted((part / "meta/episodes").glob("*/*.parquet")):
        table = pq.read_table(f)
        mine = per_episode[at:at + len(table)]
        at += len(table)
        for name in [n for n in table.column_names if n.startswith(f"stats/{STATE_KEY}/")]:
            values = [np.asarray(s[STATE_KEY][name.rpartition("/")[2]]).tolist() for s in mine]
            i = table.column_names.index(name)
            table = table.set_column(i, name, pa.array(values, table.schema.field(name).type))
        pq.write_table(table, f)

    src.update(dataset=root.name, state_names=names, past={"steps": list(frames.PAST_STEPS), "before_the_first_step": "the first step"},
               made_from=frames.file_sha256(side.path_in(source)), past_commit=convert.code_commit())
    side.path_in(part).write_text(json.dumps(src, indent=1) + "\n")
    part.rename(root)
    return src


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args(argv)
    try:
        s = build(a.set, a.out_dir)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        sys.exit(f"[past] {exc}")
    print(f"[past] {s['dataset']}: {len(s['episodes'])} episodes, state of {len(s['state_names'])}")


if __name__ == "__main__":
    main()
