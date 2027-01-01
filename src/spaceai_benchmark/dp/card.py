"""The model card of dp-vision or dp-touch, from its training folder, its evaluation runs and the
dataset it trained on.

    python -m spaceai_benchmark.dp.card <dp-vision|dp-touch> <train dir> <eval dir> [--also <train dir> <eval dir>]...
        --dataset <dataset dir> --seeds-trained <n> [--alone <run dir>...] [--converted-again <dataset dir>] [--out card.json]

<train dir> is lerobot-train's output folder (checkpoints/last/pretrained_model inside, <train dir>.train.json beside
it); <eval dir> holds the run folders. --also names the same two of another training seed, and one card is made for all of them:
the seeds may differ in nothing but the seed, the weights, the hours, which it gives as a mean, and the GPU of the training. The card must pass
results.card_problems(), and every run's manifest must pass results.card_vs_manifest() against it. The latency is the median and 95 %
value of every call in every run. --alone adds a second one, of runs of these weights made one row at a time with nothing else on the GPU.
A training run started before the converter wrote touch_columns_sha256 has no record of its touch columns. --converted-again
names the same runs converted once more, or the released set of them converted. The card is made only if the data files
the run trained on give both hashes, and its `base` says that the touch hash was computed after the training.
No torch or LeRobot import: the checkpoint's files are read as JSON.
"""

import argparse
import functools
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

from .. import protocol, results, signature, tasks
from . import frames, side, train
from .policy import checkpoint_sha256, running_sha256, sampled_sha256

REPO = "Official-Space-AI/spaceai-benchmark"
NAMES = ("dp-vision", "dp-touch")
CARD_STATE = ["robot.gripper_width_m", "sim_time_s"]   # the limit is inputs.limit, touch is inputs.touch
CHECKPOINT_SELECTION = "last checkpoint, fixed before the evaluation"   # checkpoint_dir() reads checkpoints/last only
# The one change to stock lerobot-train (dp/lerobot_train.py), which a reader of the card must know.
TRAINED_WITH = (f"; trained with {train.ENTRY}, the stock lerobot-train plus one fix: LeRobot stores the one-number "
                "action as a scalar, so the training batch's action (batch, horizon) gets its last axis back, "
                "(batch, horizon, 1), before LeRobot's batch preprocessing")
WARM_UP = 3     # the first calls of a run of --alone, which are slower and are left out


class CardError(ValueError):
    """The folders do not make a valid card, with the reason."""


def checkpoint_dir(train_dir):
    d = Path(train_dir) / "checkpoints" / "last" / "pretrained_model"
    if not (d / "config.json").exists():
        raise CardError(f"{train_dir}: no checkpoints/last/pretrained_model/config.json")
    return d


def base_text(cfg, lerobot_version, image_hw=frames.IMAGE_HW, crop=None):
    """What the model is, from the checkpoint's own configuration; refuses one that is not the DP recipe."""
    want = {"type": "diffusion", "vision_backbone": "resnet18", "use_group_norm": True,
            "pretrained_backbone_weights": None, "use_separate_rgb_encoder_per_camera": True,
            "resize_shape": None, "crop_shape": list(crop) if crop else None}
    off = {k: cfg.get(k) for k, v in want.items() if cfg.get(k, "missing") != v}
    if off:
        raise CardError(f"the checkpoint is not the DP recipe: {off}")
    text = (f"LeRobot {lerobot_version} Diffusion Policy, ResNet18 per camera, GroupNorm, no pretrained weights, "
            f"{frames.SOURCE_HW[0]} x {frames.SOURCE_HW[1]} resized to {image_hw[0]} x {image_hw[1]} "
            f"(integer box filter), "
            + (f"crops of {crop[0]} x {crop[1]}, at random places in training and from the middle in an evaluation, " if crop else "")
            + f"{cfg['n_obs_steps']} observation steps, horizon {cfg['horizon']}")
    steps = cfg.get("num_inference_steps")
    if steps is not None:
        text += f", {steps} {cfg.get('noise_scheduler_type', '')} inference steps"
    return text


def eval_runs(eval_dir, name, weights_sha, cfg):
    """(run.json, run_manifest.json) of every finished run under eval_dir, all of this checkpoint and one sampler."""
    out, ckpt_sha = [], None
    for p in sorted(Path(eval_dir).glob("*/run.json")):
        run = json.loads(p.read_text())
        if run.get("status") != "finished":
            continue
        m = json.loads((p.parent / "run_manifest.json").read_text())
        if ckpt_sha is None:
            ckpt_sha = running_sha256(sampled_sha256(weights_sha, cfg, *sampler(run)), per_prediction(run))
        if per_prediction(run) != per_prediction((out or [(run, m)])[0][0]):
            raise CardError(f"{p.parent.name} answered {per_prediction(run)} steps from one prediction, the runs before it did not")
        if m["policy"] != name or m["checkpoint_sha256"] != ckpt_sha:
            raise CardError(f"{p.parent.name} ran {m['policy']} {m['checkpoint_sha256'][:12]}, not {name} "
                            f"{ckpt_sha[:12]}")
        out.append((run, m))
    if not out:
        raise CardError(f"{eval_dir}: no finished runs")
    return out


def sampler(run):
    """How a run's policy sampled: (scheduler, steps)."""
    p = run["prototype"]["policy_args"]
    return p["noise_scheduler"], int(p["num_inference_steps"])


def per_prediction(run) -> int:
    """How many steps a run's policy answered from one prediction."""
    return int(run["prototype"]["policy_args"].get("runs", 1))


def worlds(run) -> int:
    """How many rows ran in one model with this one; a policy is asked for all of them in one call."""
    return int(run.get("timing", {}).get("worlds", 1))


def shared_gpu(models) -> str:
    """What `gpu` says of the other models that ran on it during the evaluation; the records do not say it."""
    return f", up to {models} models on the GPU at once" if models and models > 1 else ""


def latency(runs, alone=False, models=None):
    """Median and 95 % of every policy call that predicts in every run [ms], the GPU and how many rows a call was for at most."""
    skip = WARM_UP if alone else 0
    lat = np.concatenate([np.asarray(r["prototype"]["policy_args"]["latency_ms"][::per_prediction(r)][skip:], dtype=np.float64)
                          for r, _ in runs])
    gpus, most = sorted({str(r["device"].get("gpu")) for r, _ in runs}), max(worlds(r) for r, _ in runs)
    if not lat.size:
        raise CardError("the runs recorded no policy calls")
    if alone and most > 1:
        raise CardError(f"--alone takes runs of one row at a time, in these {most} ran together")
    return {"median_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)),
            "gpu": ", ".join(gpus) + (", 1 row a call, nothing else on the GPU" if alone else
                                      f", {f'up to {most} rows' if most > 1 else '1 row'} a call{shared_gpu(models)}")}


def without_past(src):
    """The side file of a set of dp.past as the set it was made from has it."""
    if "past" not in src:
        return src
    names = frames.state_names(src["task"], src["variant"] == "touch")
    return {**{k: v for k, v in src.items() if k not in ("past", "made_from", "past_commit")},
            "dataset": src["dataset"].removesuffix("_past"), "state_names": list(names)}


def unnamed(src):
    """A side file without what names the set and the file it was made from."""
    kept = {k: v for k, v in src.items() if k not in ("dataset", "source", "source_side_file_sha256")}
    if "redrawn" in kept:
        kept["redrawn"] = {k: v for k, v in kept["redrawn"].items() if k != "before"}
    return kept


def answers_text(answers) -> str:
    """What the card says of a policy that does not predict at every step."""
    return (f"; it is asked at every step and answers {answers} steps from one prediction, and the latency is that of the calls that "
            "predict") if answers > 1 else ""


def selection_text(answers, src) -> str:
    """How the checkpoint was chosen. The recipe with the past and several steps from one prediction came after a first evaluation, which
    the card has to say."""
    return CHECKPOINT_SELECTION + (
        "; the recipe was changed once after a first evaluation on the rows of the benchmark (the past in the state, several steps from one "
        "prediction), and the change was chosen on other starts (docs/tofu_models.md)") if "past" in src and answers > 1 else CHECKPOINT_SELECTION


def past_text(src) -> str:
    """What the card says of the columns dp.past adds."""
    seen = "the jaw width and the two touch readings" if src["variant"] == "touch" else "the jaw width"
    return (f"; its state also holds the first jaw width of the episode and {seen} of {', '.join(map(str, src['past']['steps']))} steps "
            "before, which it was given at those steps") if "past" in src else ""


def data_hashes(dataset_dir):
    """(shared, touch) sha256 of a touch dataset's data files, over the bytes dp.convert hashes while it writes them. The columns of
    dp.past are not among them and must follow from the others."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from .policy import ACTION_KEY, IMAGE_KEYS, STATE_KEY

    src = json.loads(side.path_in(dataset_dir).read_text())
    shared, touch, n = hashlib.sha256(), hashlib.sha256(), len(frames.TOUCH_NAMES)
    for path in sorted(Path(dataset_dir).glob("data/chunk-*/file-*.parquet")):
        table = pq.read_table(path, columns=["episode_index", STATE_KEY, ACTION_KEY, *IMAGE_KEYS.values()])
        episode = table["episode_index"].to_numpy()
        for e in np.unique(episode):
            rows = table.filter(pa.array(episode == e))
            state, action = (np.array(rows[k].to_pylist(), dtype="<f4").reshape(len(rows), -1)
                             for k in (STATE_KEY, ACTION_KEY))
            if "past" in src:
                known = state[:, :len(frames.state_names(src["task"], True))]
                if not np.array_equal(state, frames.with_past(known, True)):
                    raise CardError(f"{dataset_dir}: the past of episode {e} does not follow from its other columns")
                state = known
            shared.update(action.tobytes())
            shared.update(state[:, :-n].tobytes())
            for c in frames.CAMERAS:
                for cell in rows[IMAGE_KEYS[c]].to_pylist():
                    shared.update(np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB")).tobytes())
            touch.update(state[:, -n:].tobytes())
    return shared.hexdigest(), touch.hexdigest()


def touch_after_training(dataset_dir, src, launch, again_dir, hashes):
    """What the card says of touch columns the training run left no hash of, once the data files are shown to be the
    ones it read: they give the recorded hash of the other columns, and the touch hash of a second conversion."""
    if src["variant"] != "touch" or launch.get("touch_columns_sha256") is not None:
        raise CardError("--converted-again is only for a dp-touch training run that recorded no hash of its touch columns")
    again = json.loads(side.path_in(again_dir).read_text())
    if not signature.is_hex64(again.get("touch_columns_sha256")):
        raise CardError("the side file of --converted-again has no hash of the touch columns")
    mine = without_past(src)
    released = None if "source" in mine else again.get("source")
    if released:      # the released set of the same runs has its own names, and the same columns and images by their hash
        if not signature.is_hex64(again.get("shared_columns_sha256")):
            raise CardError("the side file of --converted-again has no hash of the other columns")
        mine, again = unnamed(mine), unnamed(again)
    differ = sorted(k for k in {*mine, *again} - {"converter_commit", "touch_columns_sha256"} if mine.get(k) != again.get(k))
    if differ:
        raise CardError(f"--converted-again is not the conversion of --dataset made again: {differ} differ")
    shared, touch = hashes(dataset_dir)
    if shared != launch["shared_columns_sha256"]:
        raise CardError("the data files of --dataset are not those the training run read")
    if touch != again["touch_columns_sha256"]:
        raise CardError("the touch columns in the data files of --dataset are not those of --converted-again")
    return (f"; touch columns sha256 {touch}, computed from the training's data files after the training, which "
            "recorded none" + (f", and equal in the released set {released}" if released else ""))


def build(name, train_dir, eval_dir, dataset_dir, repo=REPO, seeds_trained=1, converted_again=None, also=(), alone=(), models=None):
    """The card and how many runs were checked against it; `also`: (train dir, eval dir) of each further training seed."""
    hashes = functools.cache(data_hashes)       # the seeds share the dataset, whose files take minutes to read
    made = [one_seed(name, t, e, dataset_dir, repo, seeds_trained, converted_again, hashes) for t, e in ((train_dir, eval_dir), *also)]
    made.sort(key=lambda m: m[0]["seeds"][0]["seed"])
    card, runs = join([c for c, _ in made]), [r for _, seed_runs in made for r in seed_runs]
    card["inference_latency_ms"] = latency(runs, models=models)
    if alone:
        card["inference_latency_ms"][results.LATENCY_ALONE] = latency([r for d in alone for r in alone_runs(d, card)], alone=True)
    problems = results.card_problems(card)
    if problems:
        raise CardError("; ".join(problems))
    return card, len(runs)


def join(cards):
    """One card of the cards of several training seeds, which may differ in the seed, its weights, the hours, the latency and the GPU they
    were trained on. The card names every GPU with its seeds."""
    def same(c):
        return {**{k: v for k, v in c.items() if k not in ("seeds", "inference_latency_ms")},
                "recipe": {**c["recipe"], "wall_hours": None, "gpu": None}}

    differ = sorted(k for k, v in same(cards[0]).items() if any(same(c)[k] != v for c in cards))
    if differ:
        raise CardError(f"the training seeds differ in {differ}")
    hours = round(float(np.mean([c["recipe"]["wall_hours"] for c in cards])), 2)
    on = {}
    for c in cards:
        on.setdefault(c["recipe"]["gpu"], []).extend(str(s["seed"]) for s in c["seeds"])
    gpu = next(iter(on)) if len(on) == 1 else ", ".join(f"{g} ({'seeds' if len(seeds) > 1 else 'seed'} {' and '.join(seeds)})" for g, seeds in on.items())
    return {**cards[0], "recipe": {**cards[0]["recipe"], "wall_hours": hours, "gpu": gpu}, "seeds": [s for c in cards for s in c["seeds"]]}


def alone_runs(run_dir, card):
    """The finished runs under a folder of --alone, all of the card's own weights."""
    out = [(run, json.loads((p.parent / "run_manifest.json").read_text())) for p in sorted(Path(run_dir).glob("*/run.json"))
           if (run := json.loads(p.read_text())).get("status") == "finished"]
    other = sorted({m["checkpoint_sha256"][:12] for _, m in out} - {s["checkpoint_sha256"][:12] for s in card["seeds"]})
    if other or not out:
        raise CardError(f"{run_dir}: " + (f"ran {other}, which are not the card's" if other else "no finished runs"))
    return out


def one_seed(name, train_dir, eval_dir, dataset_dir, repo, seeds_trained, converted_again, hashes):
    """The card of one training seed and its runs."""
    if name not in NAMES:
        raise CardError(f"name must be one of {NAMES}")
    ckpt = checkpoint_dir(train_dir)
    cfg = json.loads((ckpt / "config.json").read_text())
    tcfg = json.loads((ckpt / "train_config.json").read_text())
    launch_path = Path(str(Path(train_dir)) + ".train.json")
    if not launch_path.exists():
        raise CardError(f"no {launch_path.name} beside {train_dir} (written by dp.train)")
    launch = json.loads(launch_path.read_text())
    if launch.get("returncode") != 0:
        raise CardError(f"{launch_path.name}: training ended with {launch.get('returncode')}")
    if train.ENTRY not in launch.get("command", []):
        raise CardError(f"{launch_path.name}: not trained with {train.ENTRY}, the recipe's training script")
    src = json.loads(side.path_in(dataset_dir).read_text())
    touch = name == "dp-touch"
    if src["variant"] != ("touch" if touch else "vision"):
        raise CardError(f"{name} does not train on the {src['variant']} dataset")
    if src["shared_columns_sha256"] != launch["shared_columns_sha256"]:
        raise CardError("the training run read another dataset than --dataset")
    if touch and converted_again is None and not signature.is_hex64(src.get("touch_columns_sha256")):
        raise CardError("the dataset's side file has no hash of the touch columns")
    if src.get("touch_columns_sha256") != launch.get("touch_columns_sha256"):
        raise CardError("the training run read other touch columns than those of --dataset")
    if frames.file_sha256(side.path_in(dataset_dir)) != launch["dataset_source_sha256"]:
        raise CardError("the side file of --dataset is not the one the training run read")
    touch_note = "" if converted_again is None else touch_after_training(dataset_dir, src, launch, converted_again, hashes)
    state_dim = cfg["input_features"]["observation.state"]["shape"][0]
    if state_dim != len(frames.state_names(src.get("task", "PG-T2"), touch, "past" in src)):
        raise CardError(f"the checkpoint reads a state of {state_dim}, not {name}'s")

    weights = checkpoint_sha256(ckpt)
    runs = eval_runs(eval_dir, name, weights, cfg)
    sha, (scheduler, steps), answers = runs[0][1]["checkpoint_sha256"], sampler(runs[0][0]), per_prediction(runs[0][0])
    sampled = "" if sha == running_sha256(weights, answers) else (f"; trained with {cfg['num_train_timesteps']} {cfg['noise_scheduler_type']} steps, "
                                         f"sampled in {steps} of {scheduler}")
    commits = sorted({m["code_commit"] for _, m in runs})
    if len(commits) != 1:
        raise CardError(f"the runs come from several commits {commits}")
    lr = (tcfg.get("optimizer") or {}).get("lr", cfg.get("optimizer_lr"))
    card = {
        "name": name,
        "baseline": True,           # NAMES are baselines of ours
        "base": base_text(cfg, launch_version(runs)) + TRAINED_WITH + sampled + answers_text(answers) + past_text(src),
        "pretrained_weights": [],   # base_text() refuses a checkpoint with pretrained weights
        "code": {"repo": repo, "commit": commits[0]},
        "inputs": {"cameras": list(frames.CAMERAS), "image_hw": list(frames.SOURCE_HW), "state": list(CARD_STATE),
                   "touch": touch, "limit": True},
        "actions": results.ACTIONS,
        "chunk": {"predict": int(cfg["horizon"]), "execute": int(cfg["n_action_steps"]), **({"per_prediction": answers} if answers > 1 else {})},
        "recipe": {"lr": float(lr), "batch": int(tcfg["batch_size"]), "steps": int(tcfg["steps"]),
                   "gpu": launch.get("gpu") or "unknown", "wall_hours": round(float(launch["wall_hours"]), 2)},
        # The dataset's side file describes one task's demonstrations, so the card lists one set.
        "demos": {"sets": [{"task": src["task"], "count": len(src["episodes"]), "generator_sha256": src["generator_sha256"],
                            "seed_band": list(src["seed_band"])}], "additional_data": []},
        "seeds": [{"seed": int(tcfg["seed"]), "checkpoint_sha256": sha}],
        "seeds_trained": seeds_trained,
        "checkpoint_selection": selection_text(answers, src),
        "track": "touch" if touch else "standard",
        "eval_image_digest": None,
        "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256,
        "inference_latency_ms": latency(runs),
    }
    card["base"] += touch_note
    problems = results.card_problems(card)
    for run, m in runs:
        problems += [f"{m['policy']} run: {p}" for p in results.card_vs_manifest(card, m)]
    if problems:
        raise CardError("; ".join(sorted(set(problems))))
    return card, runs


def launch_version(runs):
    versions = sorted({str(r["prototype"]["policy_args"].get("lerobot")) for r, _ in runs})
    if versions != [protocol.DP_LEROBOT_VERSION]:
        raise CardError(f"the runs used LeRobot {versions}, the protocol fixes {protocol.DP_LEROBOT_VERSION}")
    return versions[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=NAMES)
    ap.add_argument("train_dir")
    ap.add_argument("eval_dir")
    ap.add_argument("--also", nargs=2, action="append", default=[], metavar=("TRAIN_DIR", "EVAL_DIR"),
                    help="another training seed of the same policy; may be given again")
    ap.add_argument("--dataset", required=True, help="the dataset the policy trained on, the folder that was --data of dp.train")
    ap.add_argument("--alone", nargs="+", default=[], metavar="RUN_DIR",
                    help="folders of runs of these weights, one row at a time with nothing else on the GPU, for a second latency")
    ap.add_argument("--seeds-trained", type=int, required=True,
                    help="how many training seeds of this policy were trained, those without results included")
    ap.add_argument("--models-on-gpu", type=int, help="how many models ran on one GPU at the same time during the evaluation")
    ap.add_argument("--converted-again",
                    help="the same runs, or their released set, converted again, for a training run that recorded no hash of its touch columns")
    ap.add_argument("--out", help="write the card here (default: print it)")
    a = ap.parse_args(argv)
    try:
        card, n = build(a.name, a.train_dir, a.eval_dir, a.dataset, seeds_trained=a.seeds_trained,
                        converted_again=a.converted_again, also=a.also, alone=a.alone, models=a.models_on_gpu)
    except (CardError, FileNotFoundError, KeyError) as exc:
        sys.exit(f"[dp-card] {exc}")
    text = json.dumps(card, indent=1) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    else:
        sys.stdout.write(text)
    why = results.card_non_headline(card)
    print(f"[dp-card] {a.name}: valid, {n} runs checked against it; non-headline on every task: {why or 'no'}", file=sys.stderr)
    for t in tasks.TASKS:
        for reason in results.demos_non_headline(card, t.id):
            print(f"[dp-card] {a.name}: non-headline on {t.id}: {reason}", file=sys.stderr)


if __name__ == "__main__":
    main()
