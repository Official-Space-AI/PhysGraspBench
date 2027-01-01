"""The two LeRobot datasets dp-vision and dp-touch train on, from the released set of a tofu task or from the
demonstration runs.

    python -m spaceai_benchmark.dp.convert --source $DATA/pgt3_demos_touch --out $DATA [--inputs vision,touch] [--workers N]
    python -m spaceai_benchmark.dp.convert --kept $DEMOS/kept.json --runs $DEMOS/runs --out $DATA
        [--allow-incomplete] [--image-source npy|video] [--workers N] [--sheet $DATA/sheet.png]
        [--size 96|320] [--inputs vision,touch]

The first line takes the released set, which has every column and the images as the cameras gave them, and writes
$DATA/pgt3_demos_vision_96 and $DATA/pgt3_demos_touch_96: the same episodes and rows, the images resized once with
`frames.resize_area`, the function the policy uses at run time. Both ways, from the released set and from the runs, give the same numbers and images, and so the same two hashes in the side file.

The second writes $DATA/pgt2_b6_vision and $DATA/pgt2_b6_touch, each with meta/spaceai_source.json; a PG-T3 kept set gives
pgt3_demos_vision and pgt3_demos_touch, whose state holds the three given limits. One episode per kept run, in kept
order, with one frame per policy step from the policy's first call.
Both datasets come from one read of each run and differ only in the state's two touch columns; `shared_columns_sha256`, the
same in both side files, hashes the columns they share, and `touch_columns_sha256` the two touch columns (null in the vision
dataset's side file). Images come from the lossless per-step images by default; the AV1 videos are a fallback. They are stored
at 96 x 96, what the Diffusion Policy reads, or with `--size 320` as the cameras gave them. LeRobot is imported here and
in dp/policy.py only.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import outside, protocol, signature
from ..runner import n21_rows
from . import frames, released, side
from .policy import ACTION_KEY, IMAGE_KEYS, STATE_KEY

SCHEMA = side.JAWS
VARIANTS = ("vision", "touch")
DATASET_PREFIX = {"PG-T2": "pgt2_b6", "PG-T3": "pgt3_demos"}
FROM_RELEASED = {"PG-T2": "pgt2_demos", "PG-T3": "pgt3_demos"}     # the released sets are called <this>_touch, those made from them <this>_<kind>_96
RESIZE = "integer box filter, spaceai_benchmark.dp.frames.resize_area"
SHEET_STEPS = (90, 150, 210, 300, 434)
SHEET_EPISODES = 4


def dataset_name(variant, task="PG-T2"):
    return f"{DATASET_PREFIX[task]}_{variant}"


def features(variant, task="PG-T2", image_hw=frames.IMAGE_HW):
    """The dataset columns: two images stored losslessly (image dtype, not video), the state and the action."""
    names = frames.state_names(task, touch=variant == "touch")
    out = {IMAGE_KEYS[c]: {"dtype": "image", "shape": (*image_hw, 3), "names": ["height", "width", "channels"]}
           for c in frames.CAMERAS}
    out[STATE_KEY] = {"dtype": "float32", "shape": (len(names),), "names": list(names)}
    out[ACTION_KEY] = {"dtype": "float32", "shape": (len(frames.ACTION_NAMES),), "names": list(frames.ACTION_NAMES)}
    return out


def prepare(run_dir, image_source="npy", verify=True, image_hw=frames.IMAGE_HW):
    """read_run with the images in the stored size, in a worker process; the callables are dropped."""
    r = frames.read_run(run_dir, image_source=image_source, verify=verify)
    images = r.pop("images")
    r["stored"] = {c: np.asarray(images[c]()) if image_hw == frames.SOURCE_HW else
                   frames.resize_all(images[c](), out_hw=image_hw) for c in frames.CAMERAS}
    n = len(r["steps"])
    for c, arr in r["stored"].items():
        if arr.shape != (n, *image_hw, 3) or arr.dtype != np.uint8:
            raise frames.RunNotUsable(f"{r['run']}: {c} gave {arr.shape}, expected {n} images")
    return r


def update_shared(h, r):
    """Hash the columns both datasets hold: action, the state without touch, then each camera's bytes."""
    h.update(np.ascontiguousarray(r["action"], dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(r["state_touch"][:, :-len(frames.TOUCH_NAMES)], dtype="<f4").tobytes())
    for c in frames.CAMERAS:
        h.update(np.ascontiguousarray(r["stored"][c]).tobytes())


def update_touch(h, r):
    """Hash the two state columns only the touch dataset holds."""
    h.update(np.ascontiguousarray(r["state_touch"][:, -len(frames.TOUCH_NAMES):], dtype="<f4").tobytes())


def ordered(fn, items, workers):
    """fn over items in order, at most 2 x workers ahead, so finished runs do not pile up in memory.

    Workers are spawned, not forked: LeRobot's image writer threads are already running in this process.
    """
    if workers <= 1:
        for it in items:
            yield fn(it)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = deque()
        items = iter(items)
        for it in items:
            pending.append(pool.submit(fn, it))
            if len(pending) >= 2 * workers:
                break
        while pending:
            yield pending.popleft().result()
            nxt = next(items, None)
            if nxt is not None:
                pending.append(pool.submit(fn, nxt))


class Released:
    """Picklable reader of one episode of a released set: of what `prepare` gives of its run, what a dataset is made of."""

    def __init__(self, image_hw):
        self.episode = released.Episode(image_hw[0])

    def __call__(self, where):
        state, action, images = self.episode(where)
        return {"state_touch": state, "action": action, "stored": {c: images[IMAGE_KEYS[c]] for c in frames.CAMERAS}}


class _Prepare:
    """Picklable prepare with fixed arguments for the worker pool."""

    def __init__(self, image_source, verify, image_hw):
        self.image_source, self.verify, self.image_hw = image_source, verify, image_hw

    def __call__(self, run_dir):
        return prepare(run_dir, self.image_source, self.verify, self.image_hw)


def episode_record(index, r):
    grade = {"grade": n21_rows.demo_grade(r["seed"])} if r["task"] == "PG-T3" else {}
    return {"episode_index": index, "run": r["run"], "seed": r["seed"], **grade, "limit_n": r["limit_n"],
            "true_limit_n": r["true_limit_n"], "drawn_fraction": r["drawn_fraction"],
            "first_policy_step": r["first_step"], "frames": len(r["steps"]), "touch_source": r["touch_source"],
            "evaluation_signature": r["evaluation_signature"], "images_sha256": r["image_sha256"]}


def same_for_all(episodes_meta, key, what):
    values = {m[key] for m in episodes_meta}
    if len(values) != 1:
        raise frames.RunNotUsable(f"the kept runs disagree on {what}: {sorted(map(str, values))[:4]}")
    return values.pop()


def code_commit():
    return os.environ.get("SPACEAI_BENCH_COMMIT") or "unknown"


def convert(kept_json, runs_dir, out_dir, image_source="npy", allow_incomplete=False, workers=4, sheet=None,
            verify=True, log=print, image_hw=frames.IMAGE_HW, variants=tuple(VARIANTS), writer_threads=4):
    """Write the datasets of `variants` from the runs of a kept set; returns their side-file dicts {variant: source}."""
    if image_source not in frames.IMAGE_SOURCES:
        raise ValueError(f"image_source must be one of {frames.IMAGE_SOURCES}")
    kept = json.loads(Path(kept_json).read_text())
    task = kept.get("task", "PG-T2")
    places = free_places(out_dir, {v: dataset_name(v, task) for v in checked(variants)})
    runs = frames.read_kept(kept_json, runs_dir, allow_incomplete=allow_incomplete)
    decoder = frames.decoder_record() if image_source == "video" else None
    episodes, firsts, sheet_rows, meta = [], [], [], []

    def read():
        for i, r in enumerate(ordered(_Prepare(image_source, verify, image_hw), runs, workers)):
            if r["task"] != task:
                raise frames.RunNotUsable(f"{r['run']} is a {r['task']} run in a {task} kept set")
            # A PG-T3 set may take each grade from its own generator, never mix two within a grade; the side file names them all.
            grade = n21_rows.demo_grade(r["seed"]) if task == "PG-T3" else None
            meta.append({"grade": grade, "generator": r["generator_sha256"], "commit": r["code_commit"],
                         "limits": r["limits_sha256"], "solver": r.get("solver")})
            mine = [m for m in meta if m["grade"] == grade]
            same_for_all(mine, "generator", "the generator (manifest checkpoint_sha256)")
            same_for_all(mine, "commit", "the generator's code commit")
            same_for_all(meta, "limits", "the limits file")
            same_for_all(meta, "solver", "the solver")
            yield r
            episodes.append(episode_record(i, r))
            firsts.append(r["first_step"])
            if sheet and len(sheet_rows) < SHEET_EPISODES:
                sheet_rows.append(sheet_row(r))
            if log and (i + 1) % 10 == 0:
                log(f"[convert] {i + 1} of {len(runs)} runs")

    hashes, ends = write_sets(read(), task, places, image_hw, writer_threads)
    if not episodes:
        raise frames.RunNotUsable(f"{kept_json}: no kept runs")

    generators = {m["grade"]: {"sha256": m["generator"], "code_commit": m["commit"]} for m in meta}
    shas, commits = ({g[k] for g in generators.values()} for k in ("sha256", "code_commit"))
    touch_sources = sorted({e["touch_source"] for e in episodes})
    common = {
        "schema": SCHEMA, "task": task, "instruction": outside.INSTRUCTIONS[task],
        "action_names": list(frames.ACTION_NAMES), "policy_hz": protocol.POLICY_HZ,
        "first_policy_step": firsts[0] if len(set(firsts)) == 1 else firsts,
        "frames_per_episode": sorted({e["frames"] for e in episodes}),
        "image": {"source": image_source, "source_hw": list(frames.SOURCE_HW), "stored_hw": list(image_hw),
                  "stored_as": "png in parquet (LeRobot image dtype)",
                  "resize": None if image_hw == frames.SOURCE_HW else RESIZE, "decoder": decoder},
        "touch_source": touch_sources[0] if len(touch_sources) == 1 else "mixed",
        "kept_sha256": frames.file_sha256(kept_json), "kept_complete": bool(kept.get("complete")),
        "seed_band": list(protocol.demo_seed_band(task)),
        # More than one generator: one hash over the grades and their generators, listed beside it.
        "generator_sha256": shas.pop() if len(shas) == 1 else signature.signature({"generators": generators}),
        "generator_code_commit": commits.pop() if len(commits) == 1 else "+".join(sorted(commits)),
        **({"generators": generators} if task == "PG-T3" else {}),
        "limits_sha256": meta[0]["limits"], "solver": meta[0]["solver"],
        "episodes": episodes,
    }
    sources = finish(places, common, hashes, ends)
    if sheet:
        write_sheet(sheet, sheet_rows)
    return sources


def from_released(source, out_dir, variants=tuple(VARIANTS), image_hw=frames.IMAGE_HW, workers=4, writer_threads=4, episodes=None,
                  log=print):
    """Write the datasets of `variants` from the released set of a tofu task; returns their side-file dicts {variant: source}.
    `episodes` keeps only the first few (a trial)."""
    source = Path(source)
    if not side.path_in(source).exists():
        raise FileNotFoundError(f"{source}: no meta/{side.SIDE_FILE}; python -m spaceai_benchmark.download installs the released sets")
    src = json.loads(side.path_in(source).read_text())
    if src.get("schema") != SCHEMA or src["variant"] != "touch" or "past" in src or src["image"]["stored_hw"] != list(frames.SOURCE_HW):
        raise ValueError(f"{source} is not the released set of PG-T2 or PG-T3")
    if tuple(image_hw) == frames.SOURCE_HW:
        raise ValueError(f"{source} has images of {image_hw[0]} x {image_hw[1]} already")
    task = src["task"]
    places = free_places(out_dir, {v: f"{FROM_RELEASED[task]}_{v}_{image_hw[0]}" for v in checked(variants)})
    where = released.files_of(source)
    if len(where) != len(src["episodes"]):
        raise ValueError(f"{source} has {len(where)} episodes, its side file names {len(src['episodes'])}")
    where, said = where[:episodes], src["episodes"][:episodes]

    def read():
        for i, r in enumerate(ordered(Released(image_hw), where, workers)):
            if len(r["action"]) != said[i]["frames"]:
                raise ValueError(f"{source}: episode {i} has {len(r['action'])} rows, its side file says {said[i]['frames']}")
            yield r
            if log and (i + 1) % 50 == 0:
                log(f"[convert] {i + 1} of {len(where)} episodes")

    (shared, touch), ends = write_sets(read(), task, places, image_hw, writer_threads)
    named = src.get("touch_columns_sha256")         # not in every released set
    if named and len(said) == len(src["episodes"]) and touch != named:
        raise ValueError(f"{source}: its touch columns are not those its side file names")
    common = {**src, "image": {**src["image"], "stored_hw": list(image_hw), "resize": RESIZE}, "episodes": said,
              "kept_complete": src["kept_complete"] and len(said) == len(src["episodes"]),
              "source": source.name, "source_side_file_sha256": frames.file_sha256(side.path_in(source))}
    return finish(places, common, (shared, touch), ends)


def checked(variants):
    if not variants or not set(variants) <= set(VARIANTS):
        raise ValueError(f"variants {variants}: some of {VARIANTS}")
    return variants


def free_places(out_dir, names):
    """{variant: (the dataset's folder, the one it is written in)}. A dataset is written as <name>.partial and renamed when it is complete,
    so a failed conversion leaves none that looks finished; a leftover .partial is refused like an existing dataset."""
    places = {v: (Path(out_dir) / name, Path(out_dir) / f"{name}.partial") for v, name in names.items()}
    taken = [str(p) for two in places.values() for p in two if p.exists()]
    if taken:
        raise FileExistsError(f"refusing to overwrite {taken}")
    return places


def write_sets(read, task, places, image_hw, writer_threads):
    """Write the episodes of `read`, dictionaries with state_touch, action and stored, into the datasets of `places`. Returns the hashes of
    the shared and of the touch columns, and each episode's first and last images."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    sentence = outside.INSTRUCTIONS[task]  # what a policy of the evaluation is told, for models that read text
    sets = {v: LeRobotDataset.create(repo_id=f"local/{root.name}", fps=protocol.POLICY_HZ, features=features(v, task, image_hw),
                                     root=partial, use_videos=False, image_writer_threads=writer_threads)
            for v, (root, partial) in places.items()}
    shared, touch, ends = hashlib.sha256(), hashlib.sha256(), []
    n_vision = len(frames.state_names(task, touch=False))
    for r in read:
        update_shared(shared, r)
        update_touch(touch, r)
        for k in range(len(r["action"])):
            img = {IMAGE_KEYS[c]: r["stored"][c][k] for c in frames.CAMERAS}
            for v, ds in sets.items():
                state = r["state_touch"][k] if v == "touch" else r["state_touch"][k, :n_vision]
                ds.add_frame({**img, STATE_KEY: np.array(state, dtype=np.float32),
                              ACTION_KEY: np.array(r["action"][k], dtype=np.float32), "task": sentence})
        for ds in sets.values():
            ds.save_episode()
        ends.append({c: (r["stored"][c][0].copy(), r["stored"][c][-1].copy()) for c in frames.CAMERAS})
    for ds in sets.values():
        ds.finalize()
    return (shared.hexdigest(), touch.hexdigest()), ends


def finish(places, common, hashes, ends):
    """Write the side files, read the datasets back and give them their names; returns the side files {variant: source}."""
    from importlib.metadata import version

    sources, task = {}, common["task"]
    for v, (root, partial) in places.items():
        sources[v] = {**common, "converter_commit": code_commit(), "lerobot_version": version("lerobot"), "shared_columns_sha256": hashes[0],
                      "variant": v, "dataset": root.name, "state_names": list(frames.state_names(task, touch=v == "touch")),
                      "touch_columns_sha256": hashes[1] if v == "touch" else None}
        side.path_in(partial).write_text(json.dumps(sources[v], indent=1) + "\n")
    check_written({v: partial for v, (_, partial) in places.items()}, common["episodes"], ends, task)
    for root, partial in places.values():
        partial.rename(root)
    return sources


def check_written(roots, episodes, ends, task="PG-T2"):
    """Open each dataset again and compare its size and every episode's first and last images with what was read.

    LeRobot logs a failed image write instead of raising, so a short or wrong dataset must be caught here.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    total = sum(e["frames"] for e in episodes)
    for v, root in roots.items():
        ds = LeRobotDataset(f"local/{dataset_name(v, task)}", root=root)
        if ds.num_episodes != len(episodes) or ds.num_frames != total:
            raise RuntimeError(f"{root}: {ds.num_episodes} episodes, {ds.num_frames} frames; wrote "
                               f"{len(episodes)} and {total}")
        if tuple(ds.meta.features[STATE_KEY]["shape"]) != (len(frames.state_names(task, touch=v == "touch")),):
            raise RuntimeError(f"{root}: state shape {ds.meta.features[STATE_KEY]['shape']}")
        start = 0
        for e, pair in zip(episodes, ends):
            for k, idx in enumerate((start, start + e["frames"] - 1)):
                item = ds[idx]
                for c in frames.CAMERAS:
                    got = np.rint(item[IMAGE_KEYS[c]].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    if not np.array_equal(got, pair[c][k]):
                        raise RuntimeError(f"{root}: episode {e['episode_index']} {c} frame {idx} differs")
            start += e["frames"]


def sheet_row(r):
    """The images of one run at SHEET_STEPS (those it has), front above wrist."""
    steps = list(r["steps"])
    cols = [steps.index(p) for p in SHEET_STEPS if p in steps] or [0, len(steps) - 1]
    return np.concatenate([np.concatenate([r["stored"][c][k] for k in cols], axis=1) for c in frames.CAMERAS])


def write_sheet(path, rows):
    from PIL import Image

    width = max(row.shape[1] for row in rows)
    rows = [np.pad(row, ((0, 0), (0, width - row.shape[1]), (0, 0))) for row in rows]
    Image.fromarray(np.concatenate(rows)).save(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="the released set of PG-T2 or PG-T3; or, in its place, the next two")
    ap.add_argument("--kept", help="kept.json written by runner/demos.py")
    ap.add_argument("--runs", help="the folder of the demo-NNNNN run folders")
    ap.add_argument("--out", required=True, help="the folder that gets the two datasets")
    ap.add_argument("--image-source", choices=frames.IMAGE_SOURCES, default="npy",
                    help="npy: images/*.npy, lossless (the default, decision 5); video: the AV1 videos (fallback)")
    ap.add_argument("--allow-incomplete", action="store_true", help="convert a kept set that is not complete (a trial)")
    ap.add_argument("--workers", type=int, default=4, help="processes that read and resize runs")
    ap.add_argument("--size", "--image-size", type=int, choices=(frames.IMAGE_HW[0], frames.SOURCE_HW[0]), default=frames.IMAGE_HW[0],
                    help="side of the stored images: what the Diffusion Policy reads, or the size the cameras give")
    ap.add_argument("--inputs", "--variants", default=",".join(VARIANTS), help="which datasets to write; touch holds every column")
    ap.add_argument("--episodes", type=int, help="only the first few of the released set (a trial)")
    ap.add_argument("--writer-threads", type=int, default=4, help="threads that write images, per dataset")
    ap.add_argument("--sheet", help="PNG of a few episodes' images at steps 90, 150, 210, 300 and 434")
    ap.add_argument("--no-verify", action="store_true", help="skip the image files' sha256 check (tests only)")
    a = ap.parse_args(argv)
    if bool(a.source) == bool(a.kept or a.runs) or bool(a.kept) != bool(a.runs):
        ap.error("give --source, or --kept and --runs")
    chosen = {"image_hw": (a.size, a.size), "variants": tuple(a.inputs.split(",")), "workers": a.workers, "writer_threads": a.writer_threads}
    try:
        sources = from_released(a.source, a.out, episodes=a.episodes, **chosen) if a.source else convert(
            a.kept, a.runs, a.out, image_source=a.image_source, allow_incomplete=a.allow_incomplete, sheet=a.sheet,
            verify=not a.no_verify, **chosen)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        sys.exit(f"[convert] {exc}")
    for s in sources.values():
        print(f"[convert] {s['dataset']}: {len(s['episodes'])} episodes, {sum(e['frames'] for e in s['episodes'])} rows, images {a.size} x "
              f"{a.size}; shared columns {s['shared_columns_sha256']}; touch columns {s['touch_columns_sha256'] or 'none'}")


if __name__ == "__main__":
    main()
