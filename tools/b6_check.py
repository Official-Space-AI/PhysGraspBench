"""Check PG-T2 or PG-T3 demonstration runs before scaling up: each run holds what dp-vision and dp-touch train on.

    PYTHONPATH=src python tools/b6_check.py RUN_DIR [RUN_DIR ...] [--json OUT.json]

Per run: the verdict (runner/demos.py); the images (images/*.npy, uint8, one row per policy step); the videos (one
frame per policy step from step 1, and video frame p - 1 matching the image of step p where the scene moves); the touch
signal (NaN before the policy starts, finite after, and equal to the one rebuilt from the recorded jaw forces with the
row's touch seed); the state and action columns; timing and size. A short probe (--max-sim-s, other iterations) is
checked the same way but never counts. Exit 0 when every finished run passes its checks, 1 otherwise.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from spaceai_benchmark.runner import demos
from spaceai_benchmark.runner.touch import TouchSensor

CAMERAS = {"rgb.front": "front", "rgb.wrist": "wrist"}
# Phases where the arm moves, so neighbouring frames differ and the frame alignment can be read.
MOVING = ("descend", "lift", "carry", "retreat")
# A step is judged only when its image is closer to one of the three nearest video frames than to the next by at least
# this many grey levels (mean absolute error); otherwise the arm is still there (the AV1 error alone is about 1.5).
ALIGN_GAP = 0.1


def decode(path, height, width):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.uint8).reshape(-1, height, width, 3)


def rebuilt_touch(force, sub, n_policy, first_step, record):
    """The touch signal a touch-track policy reads, rebuilt from the per-substep jaw forces (episode.py order)."""
    sensor = TouchSensor(record["sigma_n"], record["quantum_n"], record["delay_steps"], record["seed"],
                         record.get("statistic", "mean"))
    out = np.full((n_policy, 2), np.nan)
    for p in range(first_step, n_policy):
        while len(sensor.windows) < sensor.windows_needed(p):
            i = len(sensor.windows)
            sensor.push(force[i * sub:(i + 1) * sub])
        out[p] = sensor.observe(p)
    return out


def check(d):
    d = Path(d)
    out = {"run": d.name, "problems": []}
    bad = out["problems"].append
    if not (d / "run.json").exists():
        out["status"] = "FAILED" if (d / "FAILED").exists() else "unfinished"
        return out
    run = json.loads((d / "run.json").read_text())
    st, proto = run["settings"], run["prototype"]
    out["status"] = run.get("status")
    out["verdict"] = demos.accept(d, demos.solver_of(st))
    n_policy, n_sub = proto["policy_steps"], proto["substeps"]
    sub = n_sub // n_policy
    first = run["chunks"]["first_steps"][0] if run["chunks"]["first_steps"] else n_policy
    out.update(policy_steps=n_policy, policy_start_step=first, gpu=run["device"]["gpu"],
               limit=st["run"]["limit"], timing={k: run["timing"].get(k) for k in
                                                ("settle_wall_s", "loop_wall_s", "total_wall_s", "wall_s_per_sim_s")})
    with open(d / "steps.csv", newline="") as fh:
        steps = list(csv.DictReader(fh))
    f = np.load(d / "fields.npz", allow_pickle=False)
    if len(steps) != n_policy:
        bad(f"steps.csv has {len(steps)} rows for {n_policy} policy steps")
    # Action: the absolute width command of each step; state: phase, the given limit, the width the policy saw.
    cmd = np.array([float(r["width_cmd_m"]) for r in steps])
    if not np.isfinite(cmd).all():
        bad("width_cmd_m is not finite")
    if not np.array_equal(cmd, f["width_cmd_m"][::sub]):
        bad("steps.csv width_cmd_m differs from fields.npz width_cmd_m at the step starts")
    obs_width = np.concatenate([[st["gripper"]["initial_width_m"]], f["width_planned_m"][sub - 1:-1:sub]])
    measured = np.array([float(r["width_actual_m"]) for r in steps[:-1]])
    out["obs_width_vs_width_actual_max_abs_m"] = float(np.abs(obs_width[1:] - measured).max())
    lim = st["run"]["limit"]
    given, true = np.atleast_1d(lim["limit_n"]), np.atleast_1d(lim.get("true_limits_n", lim["true_limit_n"]))
    if not (np.isfinite(given).all() and np.abs(given - lim["drawn_fraction"] * true).max() < 1e-12):
        bad("the given limit is not the drawn fraction of the true limit")
    # Touch.
    rec = st["control"]["touch"]
    touch = f["touch_obs_n"]
    if rec is None:
        bad("no touch sensor in the run (settings.control.touch is null)")
    else:
        if not np.isnan(touch[:first]).all() or not np.isfinite(touch[first:]).all():
            bad("touch_obs_n is not NaN before the policy start and finite after")
        again = rebuilt_touch(f["force.jaw_normal_substeps_n"], sub, n_policy, first, rec)
        same = np.array_equal(np.nan_to_num(again, nan=-1.0), np.nan_to_num(touch, nan=-1.0))
        out["touch_rebuilt_equal"] = bool(same)
        if not same:
            bad("touch_obs_n differs from the signal rebuilt from the jaw forces")
        out["touch_max_n"] = float(np.nanmax(touch)) if np.isfinite(touch).any() else None
    # Images and videos.
    cam = run.get("cameras") or {}
    imgs = {}
    for name, short in CAMERAS.items():
        p = d / "images" / f"{short}.npy"
        if not p.exists():
            bad(f"no {p.relative_to(d)}")
            continue
        a = np.load(p, mmap_mode="r")
        imgs[name] = a
        if a.dtype != np.uint8 or a.shape[0] != n_policy or a.shape[3] != 3:
            bad(f"{p.name}: {a.dtype} {a.shape}, expected uint8 ({n_policy}, H, W, 3)")
        if not a[first:].any(axis=(1, 2, 3)).all():
            bad(f"{p.name}: an image after the policy start is all black")
    out["images"] = {n: list(a.shape) for n, a in imgs.items()}
    vid = cam.get("video")
    if vid is None:
        bad("no videos")
    elif shutil.which("ffmpeg") is None:
        out["video_alignment"] = "not checked: no ffmpeg"
    else:
        phase = [r["phase"] for r in steps]
        moving = [p for p in range(2, n_policy - 1) if phase[p] in MOVING]
        picks = [moving[i] for i in np.linspace(0, len(moving) - 1, min(6, len(moving))).astype(int)] if moving else []
        align = {}
        for name, short in CAMERAS.items():
            h, w = vid["image_size"]["height"], vid["image_size"]["width"]
            frames = decode(d / "videos" / f"{short}.mp4", h, w)
            if len(frames) != n_policy:
                bad(f"{short}.mp4 has {len(frames)} frames for {n_policy} policy steps")
            if name not in imgs:
                continue
            rows = []
            for p in picks:
                err = {q: float(np.abs(frames[q].astype(np.int16) - imgs[name][p].astype(np.int16)).mean())
                       for q in (p - 2, p - 1, p) if 0 <= q < len(frames)}
                best, second = sorted(err.values())[:2]
                judged = second - best >= ALIGN_GAP
                rows.append({"step": p, "mae": err, "judged": judged})
                if judged and min(err, key=err.get) != p - 1:
                    bad(f"{short}: the image of step {p} matches video frame {min(err, key=err.get)}, not {p - 1}")
            if picks and not any(r["judged"] for r in rows):
                bad(f"{short}: no moving step to check the frame alignment on")
            align[short] = rows
        out["video_alignment"] = align
    out["bytes"] = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    results = [check(r) for r in a.runs]
    for r in results:
        v = r.get("verdict") or {}
        print(f"{r['run']}: {r['status']}, {'counts' if v.get('accepted') else 'does not count'}"
              f"{'' if v.get('accepted') else ' (' + str(v.get('why')) + ')'}, "
              f"{len(r['problems'])} problems{': ' + '; '.join(r['problems']) if r['problems'] else ''}")
    done = [r for r in results if r["status"] == "finished"]
    if done:
        tot = [r["timing"]["total_wall_s"] for r in done]
        print(f"{len(done)} finished, {sum(r['verdict']['accepted'] for r in done)} count; total wall s per run "
              f"median {np.median(tot):.0f}, max {max(tot):.0f}; bytes per run median {np.median([r['bytes'] for r in done]):.3g}")
    if a.json:
        a.json.write_text(json.dumps(results, indent=1, default=float) + "\n")
    return 0 if done and all(not r["problems"] for r in done) else 1


if __name__ == "__main__":
    sys.exit(main())
