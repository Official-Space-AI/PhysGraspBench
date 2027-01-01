"""The checks after training and before the evaluation, on demonstrations only.

2. input path: a training demonstration's frames as LeRobot reads them from the dataset, with the two-step history,
   against the inputs the policy builds from the run folder; any difference is a bug and stops the evaluation.
3. one step: on each holdout demonstration, the command the policy predicts from the demonstration's own observation
   history at every policy step, against the demonstration's command. |e| per phase (median, 95 %); from the first
   pad contact to the release, the closing-side error times the demonstration's force slope k must stay below the
   servo's margin, (1 - DEMO_SERVO_FRACTION) x the limit given (pass rule). Optimistic: errors do not add up here.
4. spread: at a few contact steps, the standard deviation of 16 draws from one observation, as a force (k x std),
   against the same margin.

The exit code says what did not pass, added up: 1 item 2, 4 item 3, 8 item 4. An item passes when it was measured on at least
one holdout demonstration with a slope and every such demonstration passes, so without a holdout run 3 and 4 do not. 4 and
8 are reported and do not stop the evaluation (docs/eval_protocol.md section 12). 2 means that the inputs do not belong
together.

Predictions go through the checkpoint's own processors in batches, history pairs (p - 1, p) with the first step
doubled as LeRobot does after reset(), and torch seeded as the runner seeds it.

    python -m spaceai_benchmark.dp.offline_check --checkpoint CKPT --dataset DATASET --demos DEMOS [--out OUT.json]

DEMOS is the output folder of the demonstrations (kept.json, runs/); holdout runs are its accepted runs that are not among the dataset's own
episodes, by run and by seed, in seed order (or --holdout RUN ..., held to the same). kept.json may have changed since the
conversion, so it does not say what the policy trained on. Where training left its record beside the checkpoint, the dataset
must be the one of the record. The force slope k [N/mm] of a demonstration is the least-squares slope of the peak jaw force
against the jaw width from the first pad contact until the force first reaches the servo target.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .. import protocol
from ..policy import Observation
from . import frames, side, train
from .policy import ACTION_KEY, IMAGE_KEYS, STATE_KEY, DiffusionJawPolicy, raw_batch

SUB = protocol.SUBSTEPS_PER_POLICY_STEP
MARGIN_FRACTION = 1.0 - protocol.DEMO_SERVO_FRACTION
SLOPE_MIN_POINTS = 10       # substeps in the slope fit; fewer gives no k
SPREAD_STEPS = 5            # contact steps where the 16-draw spread is measured
DRAWS = 16
BATCH = 64


class CheckError(ValueError):
    """The inputs of the check are not usable, with the reason."""


# ----- Run folder -----


def run_arrays(run_dir):
    """What the checks read of a demonstration: per-substep width, command, peak jaw force, phase; per-step touch."""
    d = Path(run_dir)
    run = json.loads((d / "run.json").read_text())
    with np.load(d / "fields.npz", allow_pickle=False) as f:
        out = {k: f[k] for k in ("width_planned_m", "width_cmd_m", "phase_index", "phase_names")}
        out["force_n"] = f["force.jaw_normal_substeps_n"].max(axis=1)
        out["touch_obs_n"] = f["touch_obs_n"] if "touch_obs_n" in f.files else None
    out["limit_n"] = float(run["settings"]["run"]["limit"]["limit_n"])
    out["first_step"] = int(run["chunks"]["first_steps"][0])
    out["n_policy"] = int(run["prototype"]["policy_steps"])
    return out


def step_phases(a):
    names = [str(n) for n in a["phase_names"]]
    return [names[int(a["phase_index"][p * SUB])] for p in range(a["n_policy"])]


def force_slope(a):
    """k [N/mm] of the slow close: peak jaw force against jaw width, from the first substep above the pad contact
    threshold until the force first reaches the servo target; None when that stretch is too short."""
    force, width = a["force_n"], a["width_planned_m"]
    target = protocol.DEMO_SERVO_FRACTION * a["limit_n"]
    on = np.flatnonzero(force > protocol.PAD_CONTACT_THRESHOLD_N)
    if not on.size:
        return None
    reach = np.flatnonzero(force[on[0]:] >= target)
    end = on[0] + (reach[0] if reach.size else len(force) - on[0])
    w, f = width[on[0]:end + 1], force[on[0]:end + 1]
    if len(w) < SLOPE_MIN_POINTS or np.ptp(w) <= 0:
        return None
    slope = np.polyfit(w * 1e3, f, 1)[0]
    return float(-slope) if slope < 0 else None


def contact_window(a, phases):
    """Policy steps from the first one with pad contact in any of its substeps to the last one before the release."""
    force = a["force_n"]
    steps = range(a["first_step"], a["n_policy"])
    first = next((p for p in steps if force[p * SUB:(p + 1) * SUB].max() > protocol.PAD_CONTACT_THRESHOLD_N), None)
    release = next((p for p in steps if phases[p] == "release"), a["n_policy"])
    return [] if first is None else list(range(first, release))


# ----- Inputs and predictions -----


def observations(policy, run_dir, a):
    """The 96 x 96 images and states the policy builds at every policy step from the run folder, as the runner would
    hand them over: the stored camera images, the limiter's width at the end of the previous step, the step time,
    the limit given and the recorded touch signal."""
    d = Path(run_dir)
    raw = {c: np.load(d / "images" / f"{s}.npy", mmap_mode="r") for c, s in frames.CAMERAS.items()}
    touch = a["touch_obs_n"]
    if policy.uses_touch and (touch is None or not np.isfinite(touch[a["first_step"]:]).all()):
        raise CheckError(f"{d.name}: no recorded touch signal for dp-touch")
    imgs = {c: [] for c in frames.CAMERAS}
    states = []
    policy.reset()          # a model that reads the past keeps the steps it has seen
    for p in range(a["first_step"], a["n_policy"]):
        obs = Observation(t_s=frames.step_time_s(p), jaw_width_m=float(a["width_planned_m"][p * SUB - 1]),
                          images={c: np.asarray(raw[c][p]) for c in frames.CAMERAS},
                          touch=None if touch is None else touch[p], limit_n=a["limit_n"])
        im, st = policy.seen(obs)
        for c in frames.CAMERAS:
            imgs[c].append(im[c])
        states.append(st)
    return {c: np.stack(v) for c, v in imgs.items()}, np.stack(states).astype(np.float32)


def history_pairs(n):
    """(p - 1, p) for frames 0..n-1 of an episode, the first frame doubled."""
    i = np.arange(n)
    return np.stack([np.maximum(i - 1, 0), i], axis=1)


def raw_history_batch(images96, states, pairs):
    """The unnormalized batch of history pairs: images [b, 2, 3, h, w] float in [0, 1], state [b, 2, d]."""
    import torch

    out = {}
    for c in frames.CAMERAS:
        x = torch.from_numpy(np.ascontiguousarray(images96[c][pairs])).permute(0, 1, 4, 2, 3)
        out[IMAGE_KEYS[c]] = x.contiguous().to(torch.float32).div(255)
    out[STATE_KEY] = torch.from_numpy(np.ascontiguousarray(states[pairs]))
    return out


def predict(policy, images96, states, pairs, batch=BATCH):
    """The first command [m] the policy samples for each history pair, in batches; torch seeded as in reset()."""
    import torch

    loaded = policy._loaded
    loaded.policy.reset()   # empty queues: predict_action_chunk reads the batch as given
    torch.manual_seed(policy.SAMPLE_SEED)
    out = []
    with torch.inference_mode():
        for a in range(0, len(pairs), batch):
            pre = loaded.pre(raw_history_batch(images96, states, pairs[a:a + batch]))
            act = loaded.post(loaded.policy.predict_action_chunk(pre))
            out.append(act.reshape(len(pairs[a:a + batch]), -1)[:, 0].float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# ----- The three checks -----


def input_path(policy, dataset_dir, run_dir, episode):
    """Item 2: every frame of one episode, read by LeRobot with the history the policy keeps, against the inputs the
    policy builds from the run folder; exact equality."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dt = 1.0 / protocol.POLICY_HZ
    hist = [-dt * (policy.n_obs_steps - 1 - i) for i in range(policy.n_obs_steps)]
    ds = LeRobotDataset(f"local/{Path(dataset_dir).name}", root=dataset_dir,
                        delta_timestamps={**{k: hist for k in IMAGE_KEYS.values()}, STATE_KEY: hist})
    a = run_arrays(run_dir)
    images96, states = observations(policy, run_dir, a)
    pairs = history_pairs(len(states))
    want = raw_history_batch(images96, states, pairs)
    start = int(ds.meta.episodes["dataset_from_index"][episode])
    n = int(ds.meta.episodes["length"][episode])
    bad = {"frames": [], "state_max_abs": 0.0, "action_max_abs": 0.0, "image_frames": 0}
    if n != len(states):
        raise CheckError(f"episode {episode} has {n} frames, {Path(run_dir).name} has {len(states)} policy steps")
    for i in range(n):
        item = ds[start + i]
        if int(item["episode_index"]) != episode or int(item["frame_index"]) != i:
            raise CheckError(f"dataset row {start + i} is not frame {i} of episode {episode}")
        img_ok = all(torch.equal(item[k], want[k][i]) for k in IMAGE_KEYS.values())
        ds_ = (item[STATE_KEY] - want[STATE_KEY][i]).abs().max().item()
        cmd = np.float32(a["width_cmd_m"][(a["first_step"] + i) * SUB])   # stored as float32
        da = abs(float(item[ACTION_KEY].reshape(-1)[0]) - float(cmd))
        bad["state_max_abs"] = max(bad["state_max_abs"], ds_)
        bad["action_max_abs"] = max(bad["action_max_abs"], da)
        bad["image_frames"] += not img_ok
        if not img_ok or ds_ or da > 0.0:
            bad["frames"].append(i)
    return {"run": Path(run_dir).name, "episode": episode, "frames": n, "frames_differing": len(bad["frames"]),
            "first_differing": bad["frames"][:5], "image_frames_differing": bad["image_frames"],
            "state_max_abs_diff": bad["state_max_abs"], "action_max_abs_diff_m": bad["action_max_abs"],
            "ok": not bad["frames"]}


def one_step(policy, run_dir):
    """Items 3 and 4 on one holdout demonstration."""
    a = run_arrays(run_dir)
    phases = step_phases(a)
    images96, states = observations(policy, run_dir, a)
    steps = np.arange(a["first_step"], a["n_policy"])
    pred = predict(policy, images96, states, history_pairs(len(steps)))
    demo = a["width_cmd_m"][steps * SUB]
    e_mm = (pred - demo) * 1e3
    by_phase = {}
    for ph in dict.fromkeys(phases[p] for p in steps):
        v = np.abs(e_mm[[phases[p] == ph for p in steps]])
        by_phase[ph] = {"steps": int(v.size), "median_mm": float(np.median(v)), "p95_mm": float(np.percentile(v, 95))}
    k = force_slope(a)
    margin = MARGIN_FRACTION * a["limit_n"]
    window = contact_window(a, phases)
    out = {"run": Path(run_dir).name, "limit_n": a["limit_n"], "margin_n": margin, "k_n_per_mm": k,
           "by_phase": by_phase, "contact_steps": [window[0], window[-1]] if window else None,
           "closing_e_max_mm": None, "closing_force_max_n": None, "pass": None, "spread": []}
    if window:
        idx = np.asarray(window) - a["first_step"]
        closing = np.maximum(-e_mm[idx], 0.0)  # a narrower command than the demonstration's squeezes harder
        out["closing_e_max_mm"] = float(closing.max())
        if k is not None:
            out["closing_force_max_n"] = float(k * closing.max())
            out["pass"] = out["closing_force_max_n"] < margin
        for p in np.unique(np.linspace(window[0], window[-1], SPREAD_STEPS).round().astype(int)):
            i = int(p - a["first_step"])
            pair = history_pairs(len(steps))[i]
            draws = predict(policy, images96, states, np.repeat(pair[None], DRAWS, axis=0))
            sd = float(np.std(draws * 1e3, ddof=1))
            out["spread"].append({"step": int(p), "phase": phases[p], "std_mm": sd,
                                  "force_n": None if k is None else k * sd,
                                  "of_margin": None if k is None else k * sd / margin})
    return out


def check_dataset(checkpoint, dataset_dir):
    """Refuse a dataset that is not the one the checkpoint's training record names; False when there is no record."""
    path = train.record_path(Path(checkpoint).resolve().parent.parent.parent)
    if not path.is_file():
        return False
    if json.loads(path.read_text())["dataset_source_sha256"] != frames.file_sha256(side.path_in(dataset_dir)):
        raise CheckError(f"{path.name}: the checkpoint trained on another dataset than {dataset_dir}")
    return True


def trained_on(src, run, seed):
    """Whether a demonstration is one of the dataset's episodes; one made again under another name has the same seed."""
    return any(run == e["run"] or (seed is not None and seed == e["seed"]) for e in src["episodes"])


def holdout_runs(demos_dir, src, limit=None):
    """Accepted demonstrations that are no episode of the dataset (`src`, its side file), in seed order."""
    verdicts = json.loads((Path(demos_dir) / "kept.json").read_text()).get("verdicts", [])
    out = sorted((v for v in verdicts if v.get("accepted") and not trained_on(src, v["run"], v["seed"])),
                 key=lambda v: v["seed"])
    return [Path(demos_dir) / "runs" / v["run"] for v in out][:limit]


def check_holdout(runs, src):
    """Refuse a given holdout run that the policy trained on."""
    for d in map(Path, runs):
        seed = (json.loads((d / "run.json").read_text())["settings"].get("demo_start") or {}).get("seed")
        if trained_on(src, d.name, seed):
            raise CheckError(f"{d.name} (seed {seed}) is an episode of the dataset, not a holdout run")
    return list(runs)


def summary(results):
    rated = [r for r in results if r["pass"] is not None]
    spread = [s["of_margin"] for r in results for s in r["spread"] if s["of_margin"] is not None]
    return {"holdout_runs": len(results), "rated": len(rated), "passed": sum(r["pass"] for r in rated),
            "one_step_ok": bool(rated) and all(r["pass"] for r in rated),
            "spread_ok": bool(spread) and max(spread) < 1.0,
            "pass_rate": None if not rated else sum(r["pass"] for r in rated) / len(rated),
            "no_slope": [r["run"] for r in results if r["k_n_per_mm"] is None],
            "spread_of_margin_max": max(spread) if spread else None}


def exit_code(report) -> int:
    """0 when the three items pass; else 1, 4 and 8 for items 2, 3 and 4, added up."""
    s = report["summary"]
    return (not report["input_path"]["ok"]) + 4 * (not s["one_step_ok"]) + 8 * (not s["spread_ok"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="the pretrained_model folder")
    ap.add_argument("--dataset", required=True, help="the dataset the checkpoint trained on (item 2)")
    ap.add_argument("--demos", required=True, type=Path, help="the output folder of the demonstrations: kept.json and runs/")
    ap.add_argument("--train-episode", type=int, default=0, help="the episode of item 2 (default 0)")
    ap.add_argument("--holdout", nargs="*", type=Path,
                    help="holdout run folders (default: the accepted runs of --demos that are not in the dataset)")
    ap.add_argument("--max-holdout", type=int, default=40)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    try:
        return check(a)
    except CheckError as exc:
        print(f"[offline] {exc}", file=sys.stderr)
        return 2


def check(a) -> int:
    """The three items for the parsed arguments; prints and writes the report and returns the exit code."""
    src = json.loads(side.path_in(a.dataset).read_text())
    recorded = check_dataset(a.checkpoint, a.dataset)
    held = check_holdout(a.holdout, src) if a.holdout else holdout_runs(a.demos, src, a.max_holdout)
    policy = DiffusionJawPolicy(a.checkpoint, device=a.device, warm_up=False)
    if src["variant"] != ("touch" if policy.uses_touch else "vision"):
        raise CheckError(f"{policy.name} did not train on the {src['variant']} dataset")
    run = Path(a.demos) / "runs" / src["episodes"][a.train_episode]["run"]
    report = {"policy": policy.name, "checkpoint_sha256": policy.checkpoint_sha256, "device": policy._loaded.device,
              "dataset_source_sha256": frames.file_sha256(side.path_in(a.dataset)),
              "dataset_of_training_record": recorded,
              "input_path": input_path(policy, a.dataset, run, a.train_episode)}
    report["holdout"] = [one_step(policy, r) for r in held]
    report["summary"] = summary(report["holdout"])
    text = json.dumps(report, indent=1, allow_nan=False)
    if a.out:
        a.out.write_text(text + "\n")
    ip, s = report["input_path"], report["summary"]
    print(f"[offline] {policy.name}: input path {'same' if ip['ok'] else 'DIFFERENT'} over {ip['frames']} frames; "
          f"holdout {s['passed']}/{s['rated']} pass (of {s['holdout_runs']}); spread max "
          f"{s['spread_of_margin_max']} of the margin; exit {exit_code(report)}", file=sys.stderr)
    for r in report["holdout"]:
        print(f"  {r['run']}: k {r['k_n_per_mm']}, closing max {r['closing_force_max_n']} N vs margin "
              f"{r['margin_n']:.3f} N, " + ", ".join(f"{ph} {v['median_mm']:.3f}/{v['p95_mm']:.3f} mm"
                                                    for ph, v in r["by_phase"].items()), file=sys.stderr)
    return exit_code(report)


if __name__ == "__main__":
    sys.exit(main())
