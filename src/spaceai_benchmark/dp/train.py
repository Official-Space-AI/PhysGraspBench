"""The lerobot-train command of dp-vision and dp-touch, its launch record, and the step count from a
measured step time (5.5).

    python -m spaceai_benchmark.dp.train run {vision,touch} --data DIR --out DIR [--seed 0] [--steps N] [--batch 64]
        [--dry-run] [--resume]
    python -m spaceai_benchmark.dp.train speed LOG [LOG ...] [--log-freq 100] [--skip 100]

`run` refuses an existing output folder, writes <out>.train.json (command, dataset side file hash, GPU, start), runs
LeRobot's training script from the same venv through dp/lerobot_train.py (the stock script plus the one-number
action fix), then adds the end time and exit code. The two policies differ only in the dataset
and the names. `--resume` goes on from the last checkpoint of a run that was stopped.
Nothing leaves the machine: no Hub push, no tracker, HF_HUB_OFFLINE=1. No torch or LeRobot import here.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .. import protocol, signature
from . import convert, frames, side

KINDS = {"vision": "dp-vision", "touch": "dp-touch"}
SAVE_FREQ = 20_000
LOG_FREQ = 200


def job_name(kind, seed, batch):
    """dp-touch-s0 for the main batch, dp-touch-s0-b256 for another."""
    return f"{KINDS[kind]}-s{seed}" + ("" if batch == protocol.DP_BATCH else f"-b{batch}")


ENTRY = "spaceai_benchmark.dp.lerobot_train"


def command(kind, seed, steps, batch, data_root, out_dir, device="cuda", log_freq=LOG_FREQ, save_freq=SAVE_FREQ,
            num_workers=protocol.DP_NUM_WORKERS, dataset=None):
    """The lerobot-train flags; everything not listed is the LeRobot 0.7.0 diffusion default. `dataset` is its name,
    PG-T2's when none is given."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {list(KINDS)}")
    if protocol.DP_PRETRAINED_BACKBONE is not False:
        raise ValueError("the DP recipe trains the vision backbone from scratch (protocol.DP_PRETRAINED_BACKBONE)")
    return [
        f"--dataset.repo_id=local/{dataset or convert.dataset_name(kind)}", f"--dataset.root={data_root}",
        # Statistics come from the dataset only; LeRobot 0.7.0 would otherwise put ImageNet's in for images.
        "--dataset.use_imagenet_stats=false", "--dataset.image_transforms.enable=false",
        "--policy.type=diffusion", f"--policy.device={device}", "--policy.push_to_hub=false",
        f"--policy.n_obs_steps={protocol.DP_N_OBS_STEPS}", f"--policy.horizon={protocol.DP_HORIZON}",
        f"--policy.n_action_steps={protocol.CHUNK_EXECUTE}",
        "--policy.pretrained_backbone_weights=null",
        f"--policy.use_group_norm={str(protocol.DP_USE_GROUP_NORM).lower()}",
        f"--batch_size={batch}", f"--steps={steps}", f"--seed={seed}", f"--save_freq={save_freq}",
        f"--log_freq={log_freq}", "--env_eval_freq=0", f"--num_workers={num_workers}", "--trackio.enable=false",
        f"--output_dir={out_dir}", f"--job_name={job_name(kind, seed, batch)}",
    ]


def check_dataset(kind, data_root):
    """The dataset's side file, after checking it is the converter's dataset of this kind."""
    path = side.path_in(data_root)
    if not path.exists():
        raise FileNotFoundError(f"{data_root}: no meta/{side.SIDE_FILE} (not written by dp.convert)")
    src = json.loads(path.read_text())
    if src.get("schema") != convert.SCHEMA or src.get("variant") != kind:
        raise ValueError(f"{data_root} is a {src.get('variant')} dataset of schema {src.get('schema')}, not {kind}")
    stored = (src.get("image") or {}).get("stored_hw")
    # A model trained on images of another size does not load for the evaluation: say so before the training, not after it.
    if stored != list(frames.IMAGE_HW):
        has, reads = (" x ".join(map(str, hw)) for hw in (stored or ["of an unknown size"], frames.IMAGE_HW))
        raise ValueError(f"{data_root}: its images are {has}, as in the released sets, and dp-{kind} reads {reads}: make such a set of it "
                         f"with python -m spaceai_benchmark.dp.convert --source {data_root} --out FOLDER --inputs {kind}")
    if kind == "touch" and not signature.is_hex64(src.get("touch_columns_sha256")):
        raise ValueError(f"{data_root}: its side file has no hash of the touch columns; convert the demonstrations again")
    return src, frames.file_sha256(path)


def gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30)
        names = [n.strip() for n in out.stdout.splitlines() if n.strip()]
        return names[0] if names else None
    except (OSError, subprocess.SubprocessError):
        return None


def record_path(out_dir):
    out_dir = Path(out_dir)
    return out_dir.with_name(out_dir.name + ".train.json")


def run(kind, data_root, out_dir, seed=0, steps=protocol.DP_MAX_STEPS, batch=protocol.DP_BATCH, device="cuda",
        dry_run=False, log_freq=LOG_FREQ, save_freq=SAVE_FREQ, num_workers=protocol.DP_NUM_WORKERS, resume=False):
    """Train on a dataset of dp.convert, into `out_dir`. `resume` goes on from the last checkpoint of a run that was stopped."""
    out_dir = Path(out_dir)
    if not (dry_run or resume) and (out_dir.exists() or record_path(out_dir).exists()):
        raise FileExistsError(f"refusing to overwrite {out_dir} or its .train.json")
    src, src_sha = (check_dataset(kind, data_root) if not dry_run or side.path_in(data_root).exists() else ({}, None))
    cmd = [sys.executable, "-m", ENTRY,
           *command(kind, seed, steps, batch, data_root, out_dir, device, log_freq, save_freq, num_workers, src.get("dataset"))]
    if dry_run:
        print(" ".join(cmd))
        return 0
    if resume:
        return _resume(out_dir, src_sha, steps)
    rec = {"policy": KINDS[kind], "seed": seed, "steps": steps, "batch": batch, "command": cmd,
           "dataset": str(data_root), "dataset_source_sha256": src_sha,
           "shared_columns_sha256": src["shared_columns_sha256"],
           "touch_columns_sha256": src.get("touch_columns_sha256"), "episodes": len(src["episodes"]),
           "code_commit": os.environ.get("SPACEAI_BENCH_COMMIT", "unknown"), "gpu": gpu_name(),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "start_unix": time.time()}
    return _launch(cmd, rec, out_dir)


def _resume(out_dir, src_sha, steps):
    """LeRobot's own resume; the record keeps every part's start, end and last step, and the hours of all of them."""
    rec, config = json.loads(record_path(out_dir).read_text()), out_dir / "checkpoints/last/pretrained_model/train_config.json"
    if not config.exists():
        raise FileNotFoundError(f"{out_dir}: no checkpoint to go on from")
    if rec["dataset_source_sha256"] != src_sha or rec["steps"] != steps:
        raise ValueError(f"{out_dir} was trained on another dataset or for {rec['steps']} steps")
    done = _last_step(out_dir)
    if done >= steps:
        raise ValueError(f"{out_dir} is finished")
    keep = ("start_unix", "end_unix", "returncode", "last_checkpoint_step", "wall_hours", "gpu", "code_commit")
    parts = [*rec.pop("parts", []), {**{k: rec.get(k) for k in keep}, "last_checkpoint_step": done}]
    rec.update(parts=parts, start_unix=time.time(), gpu=gpu_name(), code_commit=os.environ.get("SPACEAI_BENCH_COMMIT", "unknown"))
    return _launch([sys.executable, "-m", ENTRY, f"--config_path={config}", "--resume=true"], rec, out_dir)


def _last_step(out_dir):
    last = Path(out_dir) / "checkpoints" / "last"
    return int(last.resolve().name) if last.exists() else None


def _launch(cmd, rec, out_dir):
    """Run the training command with its record beside the output folder, first without and then with its end."""
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    record_path(out_dir).write_text(json.dumps(rec, indent=1) + "\n")
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    rc = subprocess.run(cmd, env=env).returncode
    rec.update(end_unix=time.time(), returncode=rc, last_checkpoint_step=_last_step(out_dir))
    before = sum(p["wall_hours"] or 0.0 for p in rec.get("parts", [])[-1:])       # a part's hours hold those before it
    rec["wall_hours"] = (rec["end_unix"] - rec["start_unix"]) / 3600.0 + before
    record_path(out_dir).write_text(json.dumps(rec, indent=1) + "\n")
    return rc


# ----- Step time -----

_LINE = re.compile(r"\bstep:\S+ .*?\bupdt_s:")


def step_times(log_text, log_freq=100, skip=100):
    """Mean step, update, data and preprocessing seconds over the training log's windows after the first `skip`
    steps, and the peak GPU memory. Windows are counted in order: LeRobot prints the step as 1K, 2K, ... ."""
    windows = []
    for line in log_text.splitlines():
        if not _LINE.search(line):
            continue
        vals = dict(re.findall(r"\b(step_s|updt_s|data_s|prep_s|mem_gb):([0-9.]+)", line))
        windows.append({k: float(v) for k, v in vals.items()})
    kept = [w for j, w in enumerate(windows) if (j + 1) * log_freq > skip]
    if not kept:
        raise ValueError(f"no log window after step {skip} ({len(windows)} windows)")
    mean = {k: sum(w[k] for w in kept) / len(kept) for k in ("step_s", "updt_s", "data_s", "prep_s") if k in kept[0]}
    mean["mem_gb_max"] = max((w.get("mem_gb", 0.0) for w in kept), default=None)
    mean["windows"] = len(kept)
    return mean


def steps_for(step_s, budget_h=protocol.DP_TRAIN_BUDGET_H, max_steps=protocol.DP_MAX_STEPS):
    """DP_MAX_STEPS when they fit the budget, else the budget's steps rounded down to a thousand."""
    fit = int(budget_h * 3600.0 / step_s) // 1000 * 1000
    return min(max_steps, fit)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="train one policy")
    r.add_argument("kind", choices=list(KINDS))
    r.add_argument("--data", required=True, help="a dataset written by dp.convert, of PG-T2 or PG-T3")
    where = r.add_mutually_exclusive_group(required=True)
    where.add_argument("--out", help="the output folder; must not exist")
    where.add_argument("--train-root", help="put the output in TRAIN_ROOT/<job name>, e.g. dp-touch-s0-b256")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--steps", type=int, default=protocol.DP_MAX_STEPS)
    r.add_argument("--batch", type=int, default=protocol.DP_BATCH)
    r.add_argument("--device", default="cuda", help="cuda; cpu only for a smoke run")
    r.add_argument("--log-freq", type=int, default=LOG_FREQ)
    r.add_argument("--save-freq", type=int, default=SAVE_FREQ)
    r.add_argument("--num-workers", type=int, default=protocol.DP_NUM_WORKERS)
    r.add_argument("--dry-run", action="store_true", help="print the command only")
    r.add_argument("--resume", action="store_true", help="go on from the last checkpoint of a run that was stopped")
    s = sub.add_parser("speed", help="step time from training logs, and the step count it allows")
    s.add_argument("logs", nargs="+")
    s.add_argument("--log-freq", type=int, default=100)
    s.add_argument("--skip", type=int, default=100)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        out = a.out or Path(a.train_root) / job_name(a.kind, a.seed, a.batch)
        try:
            sys.exit(run(a.kind, a.data, out, a.seed, a.steps, a.batch, a.device, a.dry_run, a.log_freq,
                         a.save_freq, a.num_workers, a.resume))
        except (FileExistsError, FileNotFoundError, ValueError) as exc:
            sys.exit(f"[dp-train] {exc}")
    per_log = {p: step_times(Path(p).read_text(errors="replace"), a.log_freq, a.skip) for p in a.logs}
    slowest = max(v["step_s"] for v in per_log.values())
    print(json.dumps({"logs": per_log, "slowest_step_s": slowest, "steps": steps_for(slowest),
                      "hours_at_those_steps": steps_for(slowest) * slowest / 3600.0}, indent=1))


if __name__ == "__main__":
    main()
