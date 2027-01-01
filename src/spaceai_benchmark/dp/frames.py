"""What the DP baselines see, built by one set of functions for the dataset converter and the policy.

A dataset frame and a run-time observation go through the same `resize_area` and `state_vector`, so training and
evaluation cannot build their inputs two ways. numpy only: the tests run without torch or LeRobot.

A demonstration run folder (runner/episode.py) gives, per policy step p from the policy's first call:
    jaw width   width_planned_m[20 p - 1], the limiter's width at the end of the previous step (= obs.jaw_width_m)
    time        p x 20 substeps x dt, computed as the runner computes obs.t_s
    limit       settings.run.limit.limit_n, the limit the policy was given (not the true limit); on PG-T3 the three
                given limits, ascending, and nothing says which one is the object's
    touch       touch_obs_n[p] when recorded, else rebuilt from the jaw forces with the run's sensor and seed
    action      width_cmd_m[20 p], the command the runner applied at that step
    images      images/<camera>.npy row p (lossless), or the AV1 video frame whose sim_step is 2 p
"""

import csv
import functools
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .. import protocol
from ..runner import demos
from ..runner.touch import TouchSensor

CAMERAS = {"rgb.front": "front", "rgb.wrist": "wrist"}
STATE_NAMES_VISION = ("jaw_width_m", "sim_time_s", "limit_n")
TOUCH_NAMES = ("touch_L_n", "touch_R_n")
STATE_NAMES_TOUCH = STATE_NAMES_VISION + TOUCH_NAMES
LIMIT_NAMES_PG_T3 = ("limit_1_n", "limit_2_n", "limit_3_n")
ACTION_NAMES = ("jaw_width_cmd_m",)
PAST_STEPS = (2, 4, 8, 16, 32, 64)      # how many policy steps ago a model with a past reads its jaw width and touch again
SOURCE_HW = (protocol.IMAGE_HEIGHT, protocol.IMAGE_WIDTH)
IMAGE_HW = protocol.DP_IMAGE_HW
SUB = protocol.SUBSTEPS_PER_POLICY_STEP
IMAGE_SOURCES = ("npy", "video")


def state_names(task="PG-T2", touch=True, past=False):
    """The state columns of a task's dataset; the touch readings are the last two, so the vision state is the rest. A set with
    the past has the columns of `with_past` after them."""
    limit = LIMIT_NAMES_PG_T3 if task == "PG-T3" else STATE_NAMES_VISION[2:]
    return STATE_NAMES_VISION[:2] + limit + (TOUCH_NAMES if touch else ()) + (past_names(touch) if past else ())


def past_names(touch):
    seen = STATE_NAMES_VISION[:1] + (TOUCH_NAMES if touch else ())
    return ("first_jaw_width_m", *(f"{name}_{k}_ago" for k in PAST_STEPS for name in seen))


def with_past(rows, touch, at=None):
    """State rows of an episode, `rows` from the policy's first call on, each followed by the first jaw width and by the jaw width,
    and with `touch` the two readings, of PAST_STEPS steps before. Before the first call stands the first call. `at` picks rows.

    A policy gets the width and the touch at every step, so the past is only what it was given earlier in the same episode."""
    rows = np.asarray(rows, dtype=np.float32)
    at = np.arange(len(rows)) if at is None else np.asarray(at)
    seen = rows[:, [0, -2, -1] if touch else [0]]
    return np.concatenate([rows[at], np.repeat(rows[:1, :1], len(at), axis=0),
                           *(seen[np.maximum(at - k, 0)] for k in PAST_STEPS)], axis=1)


class RunNotUsable(ValueError):
    """A run folder that cannot become training data, with the reason."""


# ----- Images -----


def box_weights(n_in, n_out):
    """Integer area weights: output pixel i covers input [i n_in / n_out, (i + 1) n_in / n_out).

    Each row sums to n_in.
    """
    w = np.zeros((n_out, n_in), dtype=np.int64)
    for i in range(n_out):
        lo, hi = i * n_in, (i + 1) * n_in
        for j in range(lo // n_out, (hi - 1) // n_out + 1):
            w[i, j] = min(hi, (j + 1) * n_out) - max(lo, j * n_out)
    return w


@functools.lru_cache(maxsize=None)
def box_taps(n_in, n_out):
    """The nonzero entries of box_weights as (index, weight), both [taps, n_out]: output pixel i is the sum over k of
    weight[k, i] times input pixel index[k, i]."""
    w = box_weights(n_in, n_out)
    taps = int((w > 0).sum(axis=1).max())
    first = np.minimum((w > 0).argmax(axis=1), n_in - taps)
    index = first + np.arange(taps)[:, None]
    return index, np.take_along_axis(w, index.T, axis=1).T


def resize_area(img, out_hw=IMAGE_HW):
    """Box-filter uint8 images [..., H, W, 3] to [..., h, w, 3], rounding half up.

    The weighted sums are integers, so every machine gives the same bytes. Only the few input pixels under each output
    pixel are summed, without BLAS: the policy calls this at every step, and BLAS threads stall on a machine whose
    cores are shared.
    """
    img = np.asarray(img)
    if img.dtype != np.uint8 or img.ndim < 3 or img.shape[-1] != 3:
        raise ValueError(f"expected uint8 [..., H, W, 3] images, got {img.dtype} {img.shape}")
    h_in, w_in = img.shape[-3:-1]
    h, w = out_hw
    index, weight = box_taps(h_in, h)
    x = sum(img[..., i, :, :] * k[:, None, None] for i, k in zip(index, weight))    # [..., h, W, 3], int64
    index, weight = box_taps(w_in, w)
    x = sum(x[..., i, :] * k[:, None] for i, k in zip(index, weight))               # [..., h, w, 3]
    d = h_in * w_in
    return ((x + d // 2) // d).astype(np.uint8)


def resize_all(images, out_hw=IMAGE_HW, block=32):
    """resize_area over a long stack [n, H, W, 3] in blocks, so a run's images never sit in memory as float64."""
    out = np.empty((len(images), *out_hw, 3), dtype=np.uint8)
    for a in range(0, len(images), block):
        out[a:a + block] = resize_area(np.asarray(images[a:a + block]), out_hw)
    return out


def find_ffmpeg():
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("decoding the AV1 videos needs ffmpeg on the PATH")
    return path


def decode_command(ffmpeg, path):
    return [ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]


def decode_video(path, hw=SOURCE_HW):
    """All frames of a video as uint8 [n, H, W, 3], decoded by the ffmpeg on the PATH."""
    data = subprocess.run(decode_command(find_ffmpeg(), path), capture_output=True, check=True).stdout
    frame = hw[0] * hw[1] * 3
    if len(data) % frame:
        raise RunNotUsable(f"{path}: {len(data)} bytes is not a whole number of {hw} frames")
    return np.frombuffer(data, dtype=np.uint8).reshape(-1, *hw, 3)


def decoder_record():
    ffmpeg = find_ffmpeg()
    out = subprocess.run([ffmpeg, "-hide_banner", "-version"], capture_output=True, text=True, check=True).stdout
    return {"ffmpeg_version": out.splitlines()[0].strip() if out else "unknown",
            "command": " ".join(decode_command("ffmpeg", "<video>"))}


# ----- State -----


def step_time_s(p):
    """obs.t_s of policy step p, computed as the runner does (substep index times dt), so the float is the same."""
    return (int(p) * SUB) * (1.0 / protocol.SUBSTEP_HZ)


def state_vector(jaw_width_m, t_s, limit_n, touch=None):
    """The state input: float32 [jaw width, time, given limit or PG-T3's three], then the two touch readings if any."""
    if limit_n is None or np.ndim(limit_n) > 1:
        raise ValueError(f"the DP baselines take one given limit (PG-T2) or three (PG-T3), got {limit_n!r}")
    limits = np.atleast_1d(np.asarray(limit_n, dtype=np.float64))
    if len(limits) not in (1, len(LIMIT_NAMES_PG_T3)) or (np.diff(limits) <= 0).any():
        raise ValueError(f"the DP baselines take one given limit (PG-T2) or three ascending (PG-T3), got {limit_n!r}")
    vals = [float(jaw_width_m), float(t_s), *map(float, limits)]
    if touch is not None:
        t = np.asarray(touch, dtype=np.float64).ravel()
        if t.shape != (2,):
            raise ValueError(f"touch must hold two readings, got {t.shape}")
        vals += [float(t[0]), float(t[1])]
    out = np.asarray(vals, dtype=np.float32)
    if not np.isfinite(out).all():
        raise ValueError(f"the state is not finite: {out}")
    return out


def replay_touch(force_substeps_n, record, first_step, n_policy):
    """The touch signal a touch-track policy reads, rebuilt from the per-substep jaw forces in the runner's order.

    `record` is the run's settings.control.touch (sigma, quantum, delay, seed, statistic); NaN before `first_step`.
    """
    sensor = TouchSensor(record["sigma_n"], record["quantum_n"], record["delay_steps"], record["seed"],
                         record.get("statistic", "mean"))
    force = np.asarray(force_substeps_n, dtype=np.float64)
    out = np.full((n_policy, 2), np.nan)
    for p in range(first_step, n_policy):
        while len(sensor.windows) < sensor.windows_needed(p):
            i = len(sensor.windows)
            sensor.push(force[i * SUB:(i + 1) * SUB])
        out[p] = sensor.observe(p)
    return out


def default_touch_record(seed):
    """The protocol's sensor with a row's touch seed, for demonstrations made before they recorded touch."""
    return {"sigma_n": protocol.TOUCH_NOISE_SIGMA_N, "quantum_n": protocol.TOUCH_QUANTUM_N,
            "delay_steps": protocol.TOUCH_DELAY_POLICY_STEPS, "seed": int(seed), "statistic": protocol.TOUCH_STATISTIC}


# ----- Run folders -----


def file_sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_run(run_dir, image_source="npy", verify=True):
    """The training frames of one demonstration run (its policy steps from the first call to the end).

    Returns {"run", "task", "seed", "limit_n", "first_step", "steps", "state_touch" [n, 5] float32 ([n, 7] on PG-T3),
    "action" [n, 1] float32, "touch_source", "image_source", "images": {camera: callable returning uint8 [n, H, W, 3]},
    "generator_sha256", "code_commit", "evaluation_signature", "image_sha256", "saturated_steps"}. The vision state is
    state_touch[:, :-2].
    """
    if image_source not in IMAGE_SOURCES:
        raise ValueError(f"image_source must be one of {IMAGE_SOURCES}")
    d = Path(run_dir)
    if not (d / "run.json").exists():
        raise RunNotUsable(f"{d.name}: no run.json ({'FAILED' if (d / 'FAILED').exists() else 'unfinished'})")
    run = json.loads((d / "run.json").read_text())
    if run.get("status") != "finished":
        raise RunNotUsable(f"{d.name}: status {run.get('status')!r}")
    st, proto = run["settings"], run["prototype"]
    n_policy, n_sub = int(proto["policy_steps"]), int(proto["substeps"])
    if n_sub != n_policy * SUB:
        raise RunNotUsable(f"{d.name}: {n_sub} substeps for {n_policy} policy steps, expected {SUB} per step")
    if run["chunks"]["execute"] != 1 or not run["chunks"]["first_steps"]:
        raise RunNotUsable(f"{d.name}: the policy must be asked every step from its first call")
    first = int(run["chunks"]["first_steps"][0])
    if run["chunks"]["asked_at_steps"] != n_policy - first or first < 1:
        raise RunNotUsable(f"{d.name}: asked at {run['chunks']['asked_at_steps']} steps, expected {n_policy - first}")
    limit = st["run"]["limit"]
    task = (limit or {}).get("task_id", "PG-T2")
    n_limits = len(state_names(task, touch=False)) - 2
    if limit is None or np.size(limit["limit_n"]) != n_limits:
        raise RunNotUsable(f"{d.name}: the run gave no {task} limit, {n_limits} expected")
    steps = np.arange(first, n_policy)

    with np.load(d / "fields.npz", allow_pickle=False) as f:
        planned, cmd = f["width_planned_m"], f["width_cmd_m"]
        recorded = f["touch_obs_n"] if "touch_obs_n" in f.files else np.full((n_policy, 2), np.nan)
        force = f["force.jaw_normal_substeps_n"]
    if len(planned) != n_sub or len(cmd) != n_sub:
        raise RunNotUsable(f"{d.name}: fields.npz holds {len(planned)} substeps, run.json says {n_sub}")
    if np.isfinite(recorded[first:]).all():
        touch, touch_source = recorded, "recorded"
    else:
        rec = st["control"].get("touch") or default_touch_record(st["demo_start"]["row"]["touch_seed"])
        touch, touch_source = replay_touch(force, rec, first, n_policy), "replayed"

    state = np.stack([state_vector(planned[p * SUB - 1], step_time_s(p), limit["limit_n"], touch[p]) for p in steps])
    action = cmd[steps * SUB].astype(np.float32)[:, None]
    if not np.isfinite(action).all():
        raise RunNotUsable(f"{d.name}: a width command is not finite")
    with open(d / "steps.csv", newline="") as fh:
        saturated = [int(r["step"]) for r in csv.DictReader(fh) if r["policy_action_saturated"] == "True"]

    cam = run.get("cameras") or {}
    images, image_sha = {}, {}
    for name, short in CAMERAS.items():
        if image_source == "npy":
            rec = (cam.get("images") or {}).get("files", {}).get(name)
            path = d / "images" / f"{short}.npy"
            if rec is None or not path.exists():
                raise RunNotUsable(f"{d.name}: no lossless images of {name} (run with --save-images)")
            if verify and file_sha256(path) != rec["sha256"]:
                raise RunNotUsable(f"{d.name}: {path.name} does not match its sha256 in run.json")
            arr = np.load(path, mmap_mode="r")
            if arr.dtype != np.uint8 or arr.shape[0] != n_policy or arr.shape[3] != 3:
                raise RunNotUsable(f"{d.name}: {path.name} is {arr.dtype} {arr.shape}, expected ({n_policy}, H, W, 3)")
            images[name] = (lambda a=arr: np.asarray(a[first:]))
            image_sha[name] = rec["sha256"]
        else:
            vid = cam.get("video")
            if not vid:
                raise RunNotUsable(f"{d.name}: no videos (run with --record-video)")
            rec = vid["files"][name]
            path = d / rec["path"]
            if verify and file_sha256(path) != rec["sha256"]:
                raise RunNotUsable(f"{d.name}: {path.name} does not match its sha256 in run.json")
            sim_step = json.loads((d / vid["cameras_file"]["path"]).read_text())["sim_step"]
            # The runner writes the frame of step p with sim_step = 20 p // substeps per frame (2 p at 60 fps x 10).
            per_frame = SUB // int(st["solver"]["substeps"])
            where = {int(s): i for i, s in enumerate(sim_step)}
            missing = [int(p) for p in steps if p * per_frame not in where]
            if missing:
                raise RunNotUsable(f"{d.name}: no video frame for policy step {missing[0]}")
            index = np.array([where[p * per_frame] for p in steps])
            hw = (vid["image_size"]["height"], vid["image_size"]["width"])
            images[name] = (lambda p=path, i=index, hw=hw: decode_video(p, hw)[i])
            image_sha[name] = rec["sha256"]

    demo = st.get("demo_start") or {}
    return {
        "run": d.name, "dir": str(d), "task": task, "seed": demo.get("seed"),
        "limit_n": float(limit["limit_n"]) if n_limits == 1 else [float(v) for v in limit["limit_n"]],
        "true_limit_n": limit.get("true_limit_n"), "drawn_fraction": limit.get("drawn_fraction"),
        "limits_sha256": limit.get("limits_sha256"), "limits_version": limit.get("limits_version"),
        "first_step": first, "n_policy": n_policy, "steps": steps, "state_touch": state, "action": action,
        "touch_source": touch_source, "image_source": image_source, "images": images, "image_sha256": image_sha,
        "generator_sha256": run["manifest"]["checkpoint_sha256"], "code_commit": run["manifest"]["code_commit"],
        "solver": demos.solver_of(st),
        "evaluation_signature": run["evaluation_signature"], "saturated_steps": saturated,
    }


def kept_count(task):
    """Episodes of a task's complete kept set."""
    return {"PG-T2": protocol.DEMO_COUNT_PG_T2,
            "PG-T3": protocol.DEMO_COUNT_PG_T3_PER_GRADE * len(LIMIT_NAMES_PG_T3)}[task]


def read_kept(kept_json, runs_dir, allow_incomplete=False):
    """The run folders of the kept set, in kept (seed) order; refuses an incomplete set unless asked not to."""
    k = json.loads(Path(kept_json).read_text())
    count = kept_count(k.get("task", "PG-T2"))
    if not allow_incomplete and (not k.get("complete") or len(k["kept"]) != count):
        raise RunNotUsable(f"{kept_json}: the kept set is not complete ({len(k['kept'])} of {count}); "
                           f"--allow-incomplete for a trial")
    out = [Path(runs_dir) / name for name in k["kept"]]
    missing = [p.name for p in out if not p.is_dir()]
    if missing:
        raise RunNotUsable(f"kept runs missing under {runs_dir}: {missing[:5]}")
    return out


# ----- Run time -----


def policy_inputs(images, jaw_width_m, t_s, limit_n, touch=None):
    """The inputs of one run-time observation, as the dataset stores them: {camera: uint8 [h, w, 3]} and the state."""
    missing = [c for c in CAMERAS if c not in (images or {})]
    if missing:
        raise ValueError(f"the DP baselines read {list(CAMERAS)}; missing {missing} (run with --cameras)")
    return {c: resize_area(images[c]) for c in CAMERAS}, state_vector(jaw_width_m, t_s, limit_n, touch)
