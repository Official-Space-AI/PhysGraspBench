"""Small fake demonstration run folders for the DP tests: the files runner/episode.py writes, at a few policy steps."""

import csv
import hashlib
import json
import shutil
import subprocess

import numpy as np

from spaceai_benchmark import protocol
from spaceai_benchmark.dp import frames

SUB = protocol.SUBSTEPS_PER_POLICY_STEP
TOUCH_SEED = 7


def touch_record(seed=TOUCH_SEED):
    return frames.default_touch_record(seed)


def make_run(root, seed, n_policy=24, first=4, hw=(32, 32), limit=1.5, true_limit=2.9, touch="recorded",
             video=False, generator="g" * 64, commit="c" * 40):
    """A finished demonstration run folder; touch "recorded" writes touch_obs_n, "nan" leaves it NaN.

    A list of three limits makes it a PG-T3 run, whose true limit is the entry of the seed's grade.
    """
    t3 = np.ndim(limit) == 1
    given = limit[(seed - protocol.demo_seed_band("PG-T3")[0]) % 3] if t3 else limit
    d = root / f"demo-{seed:05d}"
    (d / "images").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    n_sub = n_policy * SUB
    planned = 0.05 - 1e-5 * np.arange(n_sub)
    cmd = planned - 2e-4
    force = np.clip(rng.normal(0.5, 0.4, (n_sub, 2)), 0.0, None)
    rec = touch_record()
    touch_obs = np.full((n_policy, 2), np.nan)
    if touch == "recorded":
        touch_obs = frames.replay_touch(force, rec, first, n_policy)
    np.savez_compressed(d / "fields.npz", width_planned_m=planned, width_cmd_m=cmd, touch_obs_n=touch_obs,
                        **{"force.jaw_normal_substeps_n": force})
    with open(d / "steps.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["step", "policy_action_saturated"])
        w.writeheader()
        w.writerows({"step": p, "policy_action_saturated": p == first + 2} for p in range(n_policy))
    files = {}
    imgs = {}
    for name, short in frames.CAMERAS.items():
        imgs[name] = rng.integers(0, 256, (n_policy, *hw, 3), dtype=np.uint8)
        path = d / "images" / f"{short}.npy"
        np.save(path, imgs[name])
        files[name] = {"path": f"images/{short}.npy", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    cameras = {"images": {"files": files}}
    if video:
        cameras["video"] = write_videos(d, imgs, hw)
    run = {
        "status": "finished", "evaluation_signature": "e" * 64,
        "settings": {"demo_start": {"seed": seed, "row": {"touch_seed": TOUCH_SEED}},
                     "run": {"limit": {"task_id": "PG-T3" if t3 else "PG-T2",
                                       "limit_n": limit, "true_limit_n": true_limit,
                                       "drawn_fraction": given / true_limit,
                                       "limits_version": "fake", "limits_sha256": "l" * 64}},
                     "control": {"policy_hz": protocol.POLICY_HZ, "touch": rec if touch == "recorded" else None},
                     "solver": {"substeps": protocol.SUBSTEPS, "iterations": protocol.SOLVER_ITERATIONS,
                                "solver_steps_per_frame": protocol.SOLVER_STEPS_PER_FRAME}},
        "manifest": {"checkpoint_sha256": generator, "code_commit": commit},
        "chunks": {"execute": 1, "asked_at_steps": n_policy - first, "first_steps": list(range(first, first + 4))},
        "prototype": {"policy_steps": n_policy, "substeps": n_sub},
        "cameras": cameras,
    }
    (d / "run.json").write_text(json.dumps(run))
    return d


def write_videos(d, imgs, hw):
    """Lossless stand-ins for the AV1 videos: frame i is the image of step i + 1, sim_step 2 (i + 1), as the runner
    writes them (step 0 has no frame, the end state is one more frame)."""
    ffmpeg = shutil.which("ffmpeg")
    (d / "videos").mkdir()
    files = {}
    n = len(next(iter(imgs.values())))
    for name, short in frames.CAMERAS.items():
        path = d / "videos" / f"{short}.mkv"
        stack = np.concatenate([imgs[name][1:], imgs[name][-1:]])  # the end state repeats the last image here
        subprocess.run([ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{hw[1]}x{hw[0]}",
                        "-r", "30", "-i", "pipe:0", "-c:v", "ffv1", "-pix_fmt", "bgr0", "-y", str(path)],
                       input=stack.tobytes(), check=True)
        files[name] = {"path": f"videos/{short}.mkv", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    steps = [2 * (i + 1) for i in range(n)]
    (d / "videos" / "cameras.json").write_text(json.dumps({"sim_step": steps}))
    return {"files": files, "cameras_file": {"path": "videos/cameras.json"},
            "image_size": {"height": hw[0], "width": hw[1]}}


def write_kept(root, runs, complete=True, **more):
    path = root / "kept.json"
    path.write_text(json.dumps({**more, "kept": [r.name for r in runs], "complete": complete,
                                "seeds_read": [0, len(runs) - 1], "verdicts": []}))
    return path
