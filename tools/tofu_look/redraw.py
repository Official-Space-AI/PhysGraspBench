"""Draws the pictures of whole PG-T1 to PG-T3 episodes again from their saved motion, without a simulation. GPU.

    python tools/tofu_look/redraw.py OUT_FOLDER RUN_FOLDER [RUN_FOLDER ...] --device cuda:0

A run folder holds render.npz and run.json, as `run_episode --cameras --save-render` leaves them. Writes OUT_FOLDER/<run>/images/front.npy
and wrist.npy, uint8 [steps, 320, 320, 3], what `--save-images` writes during a run, and redraw.json beside `images`: the look, how it was
drawn and the files' hashes. With --check the pictures are compared with the run's own images/ instead, and nothing is written.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from spaceai_benchmark import frozen, scene
from spaceai_benchmark.runner import tofu_cameras, tofu_look
from spaceai_benchmark.runner.video import IMAGES_DIR


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--check", action="store_true", help="compare with the run's own images")
    a = ap.parse_args()
    differ = 0
    for folder in a.runs:
        t0 = time.perf_counter()
        run = tofu_cameras.SavedRun(folder)
        rig = tofu_cameras.TofuCameras(tofu_cameras.DrawnCell(run.rest, run.faces, run.arm, a.device), (0.0, 0.0), scene.CARRY_M, row=run.row)
        got = {spec["name"].split(".")[1]: np.empty((run.steps, spec["height"], spec["width"], 3), np.uint8) for spec in rig.specs}
        for step in range(run.steps):
            for name, image in rig.draw(run.vertices[step], run.poses[step], run.tool0[step], step).items():
                got[name.split(".")[1]][step] = image
        if a.check:
            for name, images in got.items():
                was = np.load(folder / IMAGES_DIR / f"{name}.npy", mmap_mode="r")
                d = np.abs(images.astype(np.int16) - was) if was.shape == images.shape else None
                differ += d is None or bool(d.any())
                print(f"{run.name} {name}: " + (f"shape {images.shape}, the run's {was.shape}" if d is None else
                                               f"{run.steps} pictures, {int(d.any(axis=(1, 2, 3)).sum())} differ, largest difference {int(d.max())}"))
        else:
            out = a.out / run.name / IMAGES_DIR
            out.mkdir(parents=True)
            for name, images in got.items():
                np.save(out / f"{name}.npy", images)
            (out.parent / "redraw.json").write_text(json.dumps({
                "source": {"run": run.name, "render_sha256": frozen.file_sha256(folder / "render.npz")}, "look": tofu_look.declared(),
                "steps": run.steps, "cameras": rig.record(), "sha256": {n: frozen.file_sha256(out / f"{n}.npy") for n in got}}, indent=1))
        print(f"{run.name}: {run.steps} steps, {time.perf_counter() - t0:.1f} s", flush=True)
    return int(differ > 0)


if __name__ == "__main__":
    sys.exit(main())
