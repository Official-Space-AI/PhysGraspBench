"""The model card of a LeRobot checkpoint that was evaluated, for `--cards` of the results builders.

    python -m spaceai_benchmark.lerobot_card --runs runs/pg-t2/smolvla/seed-0 --train outputs/smolvla --data data/pgt2_demos_touch \\
        --weights lerobot/smolvla_base https://huggingface.co/lerobot/smolvla_base --repo https://github.com/you/your-code \\
        --commit YOUR_COMMIT --hours 1.5 --seeds-trained 1 --out runs/pg-t2/smolvla.json

What can be read is read: the checkpoint and its recipe from the training's folder, the demonstrations from the dataset, and the
task, the GPU and the time of a prediction from the runs. What cannot is asked for: where your code is and the commit of it, where the
weights the training started from come from, its hours, how many seeds were trained and how the checkpoint was chosen. The benchmark's
own commit stands in the records. The card is named after the folder that holds `seed-<seed>`. No torch or LeRobot import.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import outside, protocol, results
from .dp import frames
from .dp.policy import checkpoint_sha256

SELECTION = "last checkpoint of a training whose length was fixed before the evaluation"


class CardError(ValueError):
    pass


def one(folder, said) -> tuple:
    if len(said) != 1:
        raise CardError(f"{folder}: the records of {len(said)} different runs, not of one")
    return next(iter(said))


def chunk_of(man) -> tuple:
    """The steps of a run manifest that the runner runs before it asks again, and those the policy answers from one prediction."""
    return man["chunk"]["execute"], man["chunk"].get("per_prediction", 1)


def ran(folder, weights) -> dict:
    """What the records of a run of run_benchmark.py say, as the fields of the card, and the times of its predictions [ms]."""
    said, times = set(), []
    for path in sorted((folder / "runs").glob("*/run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("status") != "finished":
            continue
        p, m = run["prototype"]["policy_args"], run["manifest"]
        if p["describe"].get("checkpoint_sha256") != weights:
            raise CardError(f"{path.parent}: ran other weights than the training's last checkpoint")
        said.add((m["checkpoint_sha256"], chunk_of(m), m["code_commit"], run["device"]["gpu"], m["track"], m["reads_limit"]))
        times += p["latency_ms"]
    checkpoint, (execute, answers), commit, gpu, track, limit = one(folder, said)
    return {"checkpoint": checkpoint, "execute": execute, "per_prediction": answers, "commit": commit, "gpu": gpu,
            "track": track, "ms": times, "hz": outside.Episode.policy_hz, "state": ["robot.gripper_width_m", "sim_time_s"],
            "touch": track == "touch", "limit": limit, "actions": results.ACTIONS, "config": protocol.SCORING_CONFIG_VALUES_SHA256}


def build(runs, train, data, weights, repo, commit, hours, seeds_trained=1, gpu=None, selection=SELECTION) -> dict:
    runs, ckpt = Path(runs), Path(train) / "checkpoints" / "last" / "pretrained_model"
    if not runs.name.startswith("seed-"):
        raise CardError(f"{runs}: put the rows of a checkpoint into <model name>/seed-<training seed>/")
    config, recipe = (json.loads((ckpt / f).read_text(encoding="utf-8")) for f in ("config.json", "train_config.json"))
    source = json.loads((Path(data) / "meta" / "spaceai_source.json").read_text(encoding="utf-8"))
    r = ran(runs, checkpoint_sha256(ckpt))
    if not r["commit"]:
        raise CardError(f"{runs}: the records name no code commit; set SPACEAI_BENCH_COMMIT when you run the rows")
    seed = int(runs.name.removeprefix("seed-"))
    if recipe["seed"] != seed:
        raise CardError(f"{runs}: the training's seed is {recipe['seed']}")
    card = {
        "name": runs.parent.name,
        "baseline": False,
        "base": f"{config['type']} of LeRobot, fine-tuned; {r['hz']} Hz; its own processor resizes the images",
        "pretrained_weights": [{"name": n, "source": s} for n, s in weights],
        "code": {"repo": repo, "commit": commit},
        "inputs": {"cameras": list(frames.CAMERAS), "image_hw": list(frames.SOURCE_HW), "state": r["state"], "touch": r["touch"],
                   "limit": r["limit"]},
        "actions": r["actions"],
        "chunk": {"predict": int(config.get("chunk_size") or config.get("horizon")), "execute": int(r["execute"]),
                  **({"per_prediction": r["per_prediction"]} if r.get("per_prediction", 1) > 1 else {})},
        "recipe": {"lr": float((recipe.get("optimizer") or {}).get("lr") or config["optimizer_lr"]), "batch": recipe["batch_size"],
                   "steps": recipe["steps"], "gpu": gpu or r["gpu"], "wall_hours": float(hours)},
        "demos": {"sets": [{"task": results.band_task(list(source["seed_band"])), "count": len(source["episodes"]),
                            "generator_sha256": source.get("generator_sha256") or source["generator"]["sha256"],
                            "seed_band": list(source["seed_band"])}], "additional_data": []},
        "seeds": [{"seed": seed, "checkpoint_sha256": r["checkpoint"]}],
        "seeds_trained": seeds_trained,
        "checkpoint_selection": selection,
        "track": r["track"],
        "eval_image_digest": None,
        "scoring_config_hash": r["config"],
        "inference_latency_ms": {"median_ms": float(np.median(r["ms"])), "p95_ms": float(np.percentile(r["ms"], 95)),
                                 "gpu": r["gpu"]} if r["ms"] else None,
    }
    wrong = results.card_problems(card)
    if wrong:
        raise CardError("; ".join(wrong))
    return card


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m spaceai_benchmark.lerobot_card", description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", required=True, help="the rows of one checkpoint: <model name>/seed-<training seed>")
    p.add_argument("--train", required=True, help="output folder of lerobot-train")
    p.add_argument("--data", required=True, help="the dataset it was trained on")
    p.add_argument("--weights", nargs=2, action="append", default=[], metavar=("NAME", "SOURCE"),
                   help="weights the training started from and where they come from, with their version; again for each")
    p.add_argument("--repo", required=True, help="where your code is")
    p.add_argument("--commit", required=True, help="the commit of that code which trained the model, not the benchmark's")
    p.add_argument("--hours", required=True, type=float, help="how long the training took")
    p.add_argument("--seeds-trained", required=True, type=int,
                   help="how many training seeds of this model you trained, those without results included")
    p.add_argument("--train-gpu", help="GPU of the training, when it was another than the evaluation's")
    p.add_argument("--selection", default=SELECTION, help="how the checkpoint was chosen")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        card = build(a.runs, a.train, a.data, a.weights, a.repo, a.commit, a.hours, a.seeds_trained, a.train_gpu, a.selection)
    except (CardError, FileNotFoundError, KeyError) as exc:
        sys.exit(f"[card] {type(exc).__name__}: {exc}")
    Path(a.out).write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
    why = results.card_non_headline(card)
    print(f"[card] {card['name']}: valid; outside the headline because of: {why or 'nothing'}")


if __name__ == "__main__":
    main()
