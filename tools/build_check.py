#!/usr/bin/env python3
"""One frozen row of PG-T2 and one of PG-T3 with the cameras on, through the commands of the README: after every merge and before a release.

    python tools/build_check.py --limits limits/limits_20261224_press.json --out runs/build-check

It needs a CUDA GPU and the settled states of the frozen sets. The policy looks at every image it is shown (both cameras, their size,
that they show something and change) and moves little: the check is that a policy from outside goes the whole way to a scored record,
not that it succeeds. A new task gets a line in `CHECKS` when it comes in.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CAMERAS = ("rgb.front", "rgb.wrist")
SHAPE = (320, 320, 3)


class Seen:
    """What the images were; a wrong one stops the row."""

    def __init__(self):
        self.shown, self.kinds = 0, {c: set() for c in CAMERAS}

    def look(self, images):
        if set(images) != set(CAMERAS):
            raise ValueError(f"the images are {sorted(images)}, not {CAMERAS}")
        for name, image in images.items():
            image = np.asarray(image)
            if image.shape != SHAPE or image.dtype != np.uint8 or image.std() < 3.0:
                raise ValueError(f"{name}: {image.dtype} {image.shape}, spread {image.std():.1f}")
            self.kinds[name].add(hashlib.sha256(image.tobytes()).hexdigest())
        self.shown += 1

    def record(self):
        return {"images_shown": self.shown, "images_different": {c: len(k) for c, k in self.kinds.items()}}


class Squeeze:
    """Closes slowly until the jaws feel a third of the smallest limit, then holds."""

    uses_cameras = uses_touch = reads_limit = True

    def describe(self):
        return {"name": "build-check"}

    def reset(self):
        self.seen, self.width = Seen(), None

    def act(self, obs):
        self.seen.look(obs.images)
        if self.width is None or np.mean(obs.touch) < np.min(obs.limit_n) / 3:
            self.width = max(obs.jaw_width_m - 2e-4, 0.0)
        return self.width

    def record(self):
        return self.seen.record()


def grasp(episode):
    return Squeeze()


def grasp_row(task, row):
    def command(a, out):
        return [ROOT / "run_benchmark.py", "--task", task, "--rows", row, "--policy", "build_check:grasp", "--limits", a.limits,
                "--frozen", a.frozen, "--out", out, "--commit", a.commit]
    return command


CHECKS = {"PG-T2": grasp_row("PG-T2", "pg-t2-train-004"), "PG-T3": grasp_row("PG-T3", "pg-t3-train-000-g1")}


def seen_in(out) -> dict:
    """What the policy says of the images, from the run's own file."""
    for path in sorted(out.rglob("run.json")):
        todo = [json.loads(path.read_text())]
        while todo:
            v = todo.pop()
            if isinstance(v, dict) and "images_shown" in v:
                return v
            todo += v.values() if isinstance(v, dict) else v if isinstance(v, list) else []
    return {}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--limits", type=Path, required=True)
    p.add_argument("--frozen", type=Path, default=ROOT / "frozen")
    p.add_argument("--out", type=Path, required=True, help="a new folder")
    p.add_argument("--tasks", default=",".join(CHECKS), help="some of them, comma separated")
    p.add_argument("--commit", help="the commit of this code, when it is not a git checkout")
    a = p.parse_args()
    for name in ("limits", "frozen", "out"):
        setattr(a, name, getattr(a, name).resolve())
    a.commit = a.commit or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    a.out.mkdir(parents=True)
    env = {**os.environ, "SPACEAI_BENCH_COMMIT": a.commit,
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "tools"), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    bad = 0
    for task in a.tasks.split(","):
        out, began = a.out / task.lower(), time.perf_counter()
        with open(a.out / f"{task.lower()}.log", "w") as log:
            code = subprocess.run([sys.executable, *map(str, CHECKS[task](a, out))], stdout=log, stderr=log, env=env, cwd=ROOT).returncode
        seen, records = seen_in(out), len(list(out.rglob("*.parquet")))
        moved = min(seen.get("images_different", {"": 0}).values())
        good = code == 0 and records == 1 and moved > 10
        bad += not good
        print(f"{task}: {'good' if good else 'BAD, see ' + log.name}; exit {code}, {records} record, {seen.get('images_shown', 0)} times "
              f"two images, {moved} different; {time.perf_counter() - began:.0f} s", flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
