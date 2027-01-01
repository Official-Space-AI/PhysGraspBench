"""The DP model card from fake training, evaluation and dataset folders."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spaceai_benchmark import protocol, results
from spaceai_benchmark.dp import card as dp_card, frames
from spaceai_benchmark.dp.policy import checkpoint_sha256, running_sha256, sampled_sha256
from spaceai_benchmark.runner import manifest

RECIPE_CFG = {"type": "diffusion", "vision_backbone": "resnet18", "use_group_norm": True,
              "pretrained_backbone_weights": None, "use_separate_rgb_encoder_per_camera": True, "resize_shape": None,
              "crop_shape": None, "n_obs_steps": 2, "horizon": 16, "n_action_steps": 1, "num_inference_steps": None,
              "noise_scheduler_type": "DDPM", "num_train_timesteps": 100, "optimizer_lr": 1e-4}
SHARED = "s" * 64


def source(variant, episodes=400, **change):
    """The text of a dataset's side file."""
    return json.dumps({"task": "PG-T2", "variant": variant, "shared_columns_sha256": SHARED,
                       "touch_columns_sha256": "7" * 64 if variant == "touch" else None, "generator_sha256": "a" * 64,
                       "seed_band": [0, 4999], "episodes": [{"episode_index": i} for i in range(episodes)], **change})


def write_training(root, name, state_dim, cfg=None, entry="spaceai_benchmark.dp.lerobot_train", seed=0, hours=7.25, **data):
    train = root / "train" / f"{name}-s{seed}"
    ckpt = train / "checkpoints" / "last" / "pretrained_model"
    ckpt.mkdir(parents=True)
    c = {**RECIPE_CFG, **(cfg or {}), "input_features": {"observation.state": {"type": "STATE", "shape": [state_dim]}}}
    (ckpt / "config.json").write_text(json.dumps(c))
    (ckpt / "train_config.json").write_text(json.dumps({"seed": seed, "batch_size": 64, "steps": 100000,
                                                         "optimizer": {"lr": 1e-4}}))
    (ckpt / "model.safetensors").write_bytes(b"weights" + bytes([seed]))
    src = source(name.removeprefix("dp-"), **data)
    (root / "train" / f"{name}-s{seed}.train.json").write_text(json.dumps({
        "returncode": 0, "gpu": "NVIDIA H200", "wall_hours": hours, "shared_columns_sha256": SHARED,
        "touch_columns_sha256": json.loads(src)["touch_columns_sha256"],
        "dataset_source_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "command": ["python", "-m", entry, "--policy.type=diffusion"]}))
    return train, checkpoint_sha256(ckpt)


def write_dataset(root, variant, **change):
    d = root / "data" / f"pgt2_b6_{variant}"
    (d / "meta").mkdir(parents=True)
    (d / "meta" / "spaceai_source.json").write_text(source(variant, **change))
    return d


def write_eval(root, name, sha, latencies, commit="b" * 40, lerobot="0.7.0", sampler=("DDPM", 100), seed=0, worlds=1, runs=1):
    touch = name == "dp-touch"
    pol = SimpleNamespace(name=name, uses_touch=touch, privileged=False, train_seed=seed, horizon=16,
                          checkpoint_sha256=sha, runs=runs, normalization={"stats": "dataset statistics stored in the checkpoint"})
    m = manifest.learned(pol, code_commit=commit)
    out = root / "eval" / name
    for i, lat in enumerate(latencies):
        d = out / f"pg-t2-train-{i:03d}"
        d.mkdir(parents=True)
        (d / "run_manifest.json").write_text(json.dumps(m))
        (d / "run.json").write_text(json.dumps({
            "status": "finished", "device": {"gpu": "NVIDIA H200"}, "timing": {"worlds": worlds},
            "prototype": {"policy_args": {"latency_ms": lat, "lerobot": lerobot, "noise_scheduler": sampler[0],
                                          "num_inference_steps": sampler[1], "runs": runs}}}))
    return out


@pytest.mark.parametrize("name,variant,dim", [("dp-touch", "touch", 5), ("dp-vision", "vision", 3)])
def test_the_card_is_valid_matches_every_run_and_is_marked_one_seed(tmp_path, name, variant, dim):
    train, sha = write_training(tmp_path, name, dim)
    lats = [[100.0, 110.0, 120.0], [130.0, 400.0]]
    ev = write_eval(tmp_path, name, sha, lats)
    card, n = dp_card.build(name, train, ev, write_dataset(tmp_path, variant), seeds_trained=3)
    assert n == 2 and results.card_problems(card) == []
    assert card["baseline"] is True and card["seeds_trained"] == 3
    assert card["inputs"] == {"cameras": ["rgb.front", "rgb.wrist"], "image_hw": [320, 320],
                              "state": ["robot.gripper_width_m", "sim_time_s"], "touch": variant == "touch",
                              "limit": True}
    assert card["chunk"] == {"predict": 16, "execute": protocol.CHUNK_EXECUTE}
    assert card["recipe"] == {"lr": 1e-4, "batch": 64, "steps": 100000, "gpu": "NVIDIA H200", "wall_hours": 7.25}
    assert card["demos"] == {"sets": [{"task": "PG-T2", "count": 400, "generator_sha256": "a" * 64, "seed_band": [0, 4999]}],
                             "additional_data": []}
    assert card["pretrained_weights"] == [] and card["checkpoint_selection"] == dp_card.CHECKPOINT_SELECTION
    assert card["seeds"] == [{"seed": 0, "checkpoint_sha256": sha}] and card["eval_image_digest"] is None
    flat = np.array([v for lat in lats for v in lat])
    assert card["inference_latency_ms"] == {"median_ms": float(np.median(flat)),
                                            "p95_ms": float(np.percentile(flat, 95)),
                                            "gpu": "NVIDIA H200, 1 row a call"}
    assert card["base"].startswith("LeRobot 0.7.0 Diffusion Policy, ResNet18 per camera, GroupNorm, no pretrained")
    assert "320 x 320 resized to 96 x 96" in card["base"]
    assert "horizon 16; trained with spaceai_benchmark.dp.lerobot_train" in card["base"]
    assert card["base"].endswith("gets its last axis back, (batch, horizon, 1), before LeRobot's batch preprocessing")
    assert results.card_non_headline(card) == ["training seeds [0], the protocol trains [0, 1, 2]"]


def test_the_card_of_a_pg_t3_model_names_its_set_and_the_tasks_it_closes(tmp_path, capsys):
    t3 = {"task": "PG-T3", "seed_band": [5000, 9999], "episodes": 360}
    train, sha = write_training(tmp_path, "dp-touch", len(frames.state_names("PG-T3", True)), **t3)
    ev = write_eval(tmp_path, "dp-touch", sha, [[1.0]])
    out = tmp_path / "card.json"
    dp_card.main(["dp-touch", str(train), str(ev), "--dataset", str(write_dataset(tmp_path, "touch", **t3)), "--seeds-trained", "1",
                  "--out", str(out)])
    card = json.loads(out.read_text())
    assert card["demos"]["sets"] == [{"task": "PG-T3", "count": 360, "generator_sha256": "a" * 64, "seed_band": [5000, 9999]}]
    said = capsys.readouterr().err
    assert "non-headline on PG-T1: trained on the PG-T3" in said and "non-headline on PG-T2: trained on the" in said
    assert "non-headline on PG-T3" not in said


def three_seeds(root, **last):
    """Trainings and runs of three seeds, the last one with a change of its configuration."""
    out = []
    for s in (0, 1, 2):
        train, sha = write_training(root, "dp-touch", 5, seed=s, hours=7.0 + s, cfg=last if s == 2 else None)
        out.append((train, write_eval(root / f"s{s}", "dp-touch", sha, [[100.0 + s, 200.0]], seed=s, worlds=30), sha))
    return out, write_dataset(root, "touch")


def test_one_card_for_three_training_seeds(tmp_path, capsys):
    made, data = three_seeds(tmp_path)
    alone = [write_eval(tmp_path / f"alone{s}", "dp-touch", sha, [[900.0, 800.0, 700.0, 40.0 + s]], seed=s) for s, (_, _, sha) in enumerate(made)]
    (t0, e0, _), *more = reversed(made)
    also = [x for t, e, _ in more for x in ("--also", str(t), str(e))]
    dp_card.main(["dp-touch", str(t0), str(e0), *also, "--dataset", str(data), "--seeds-trained", "3", "--models-on-gpu", "3",
                  "--alone", *map(str, alone)])
    card = json.loads(capsys.readouterr().out)
    assert results.card_problems(card) == [] and results.card_non_headline(card) == []
    assert card["seeds"] == [{"seed": s, "checkpoint_sha256": sha} for s, (_, _, sha) in enumerate(made)]
    assert card["recipe"]["wall_hours"] == 8.0
    said = card["inference_latency_ms"]
    assert said["median_ms"] == 151.0 and said["gpu"] == "NVIDIA H200, up to 30 rows a call, up to 3 models on the GPU at once"
    assert said["one_at_a_time"] == {"median_ms": 41.0, "p95_ms": pytest.approx(41.9), "gpu": "NVIDIA H200, 1 row a call, nothing else on the GPU"}


def test_training_seeds_of_another_recipe_and_runs_of_other_weights_make_no_card(tmp_path):
    made, data = three_seeds(tmp_path, n_obs_steps=3)
    (t0, e0, _), (t1, e1, _), (t2, e2, sha) = made
    with pytest.raises(dp_card.CardError, match=r"the training seeds differ in \['base'\]"):
        dp_card.build("dp-touch", t0, e0, data, also=[(t1, e1), (t2, e2)])
    with pytest.raises(dp_card.CardError, match="not dp-touch"):
        dp_card.build("dp-touch", t0, e0, data, also=[(t1, e2)])
    with pytest.raises(dp_card.CardError, match="appears once"):
        dp_card.build("dp-touch", t0, e0, data, also=[(t0, e0)])
    with pytest.raises(dp_card.CardError, match="which are not the card's"):
        dp_card.build("dp-touch", t0, e0, data, alone=[write_eval(tmp_path / "x", "dp-touch", sha, [[1.0] * 5], seed=2)])
    with pytest.raises(dp_card.CardError, match="30 ran together"):
        dp_card.build("dp-touch", t0, e0, data, alone=[write_eval(tmp_path / "y", "dp-touch", made[0][2], [[1.0] * 5], worlds=30)])


def test_the_card_refuses_what_is_not_the_recipe_or_not_its_runs(tmp_path):
    train, sha = write_training(tmp_path / "a", "dp-touch", 5, cfg={"pretrained_backbone_weights": "ResNet18_W"})
    ev = write_eval(tmp_path / "a", "dp-touch", sha, [[1.0]])
    with pytest.raises(dp_card.CardError, match="not the DP recipe"):
        dp_card.build("dp-touch", train, ev, write_dataset(tmp_path / "a", "touch"))
    train, sha = write_training(tmp_path / "b", "dp-touch", 5)
    ev = write_eval(tmp_path / "b", "dp-touch", "c" * 64, [[1.0]])
    with pytest.raises(dp_card.CardError, match="not dp-touch"):
        dp_card.build("dp-touch", train, ev, write_dataset(tmp_path / "b", "touch"))
    ev = write_eval(tmp_path / "c", "dp-touch", sha, [[1.0]])
    with pytest.raises(dp_card.CardError, match="vision dataset"):
        dp_card.build("dp-touch", train, ev, write_dataset(tmp_path / "c", "vision"))
    ev = write_eval(tmp_path / "d", "dp-touch", sha, [[1.0]], lerobot="0.6.1")
    with pytest.raises(dp_card.CardError, match="LeRobot"):
        dp_card.build("dp-touch", train, ev, write_dataset(tmp_path / "d", "touch"))
    ev = write_eval(tmp_path / "f", "dp-touch", sha, [[1.0], [1.0]])
    second = ev / "pg-t2-train-001/run_manifest.json"
    second.write_text(second.read_text().replace("b" * 40, "a" * 40))
    with pytest.raises(dp_card.CardError, match="the runs come from several commits"):
        dp_card.build("dp-touch", train, ev, write_dataset(tmp_path / "f", "touch"))
    train, sha = write_training(tmp_path / "e", "dp-touch", 5, entry="lerobot.scripts.lerobot_train")
    ev = write_eval(tmp_path / "e", "dp-touch", sha, [[1.0]])
    with pytest.raises(dp_card.CardError, match="not trained with spaceai_benchmark.dp.lerobot_train"):
        dp_card.build("dp-touch", train, ev, write_dataset(tmp_path / "e", "touch"))


def test_the_card_refuses_a_dataset_whose_touch_input_or_episodes_are_not_those_trained_on(tmp_path):
    train, sha = write_training(tmp_path, "dp-touch", 5)
    ev = write_eval(tmp_path, "dp-touch", sha, [[1.0]])
    for i, (change, word) in enumerate((({"touch_columns_sha256": "8" * 64}, "other touch columns"),
                                        ({"touch_columns_sha256": None}, "no hash of the touch columns"),
                                        ({"episodes": 399}, "not the one the training run read"))):
        with pytest.raises(dp_card.CardError, match=word):
            dp_card.build("dp-touch", train, ev, write_dataset(tmp_path / str(i), "touch", **change))


def write_data_files(dataset, touch_change=0.0, image_change=0):
    """Two episodes of three rows as LeRobot stores them; the changes go to one touch reading or one pixel."""
    from spaceai_benchmark.dp.policy import ACTION_KEY, IMAGE_KEYS, STATE_KEY

    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    image = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(0)
    state, action = rng.random((6, 5), dtype=np.float32), rng.random(6, dtype=np.float32)
    state[4, 3] += touch_change
    pictures = rng.integers(0, 200, (2, 6, 4, 4, 3), dtype=np.uint8)
    pictures[1, 5, 3, 3, 2] += image_change

    def cell(picture):
        out = io.BytesIO()
        image.fromarray(picture).save(out, format="PNG")
        return {"bytes": out.getvalue(), "path": None}

    path = dataset / "data" / "chunk-000" / "file-000.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"episode_index": [0, 0, 0, 1, 1, 1], ACTION_KEY: pa.array(action),
                             STATE_KEY: pa.array(state.tolist(), pa.list_(pa.float32())),
                             **{k: [cell(p) for p in pictures[i]] for i, k in enumerate(IMAGE_KEYS.values())}}), path)


def unhashed_training(root):
    """A dp-touch training run from before the touch hash, with its dataset, and the same runs converted again."""
    train, sha = write_training(root, "dp-touch", 5)
    data = write_dataset(root, "touch")
    write_data_files(data)
    shared, touch = dp_card.data_hashes(data)
    old = json.loads(source("touch", shared_columns_sha256=shared, converter_commit="old"))
    del old["touch_columns_sha256"]
    (data / "meta" / "spaceai_source.json").write_text(json.dumps(old))
    change_record(train, touch_columns_sha256=..., shared_columns_sha256=shared,
                  dataset_source_sha256=hashlib.sha256(json.dumps(old).encode()).hexdigest())
    again = {"shared_columns_sha256": shared, "touch_columns_sha256": touch, "converter_commit": "new"}
    return train, write_eval(root, "dp-touch", sha, [[1.0]]), data, again


def change_record(train, **change):
    """Change the training record; an entry given as ... is taken out."""
    path = train.with_name(train.name + ".train.json")
    launch = {**json.loads(path.read_text()), **change}
    path.write_text(json.dumps({k: v for k, v in launch.items() if v is not ...}))


def test_a_training_without_a_touch_hash_gets_a_card_that_says_the_hash_came_after_it(tmp_path, capsys):
    train, ev, data, again = unhashed_training(tmp_path)
    with pytest.raises(dp_card.CardError, match="no hash of the touch columns"):
        dp_card.build("dp-touch", train, ev, data)
    second = write_dataset(tmp_path / "again", "touch", **again)
    dp_card.main(["dp-touch", str(train), str(ev), "--dataset", str(data), "--converted-again", str(second),
                  "--seeds-trained", "3"])
    card = json.loads(capsys.readouterr().out)
    assert results.card_problems(card) == []
    assert card["base"].endswith(f"; touch columns sha256 {again['touch_columns_sha256']}, computed from the training's "
                                 "data files after the training, which recorded none")

def widened(data, change=0.0):
    """The columns of dp.past after those that write_data_files left in the set; the change goes to one of them."""
    from spaceai_benchmark.dp import past
    from spaceai_benchmark.dp.policy import STATE_KEY

    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    path = data / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(path)
    rows, episode = past.states([table])
    wide, _ = past.widen(rows[:, :5], episode, True)
    wide[5, 9] += change
    pq.write_table(table.set_column(table.column_names.index(STATE_KEY), STATE_KEY, pa.array(wide.tolist(), pa.list_(pa.float32()))), path)


def test_a_model_that_reads_the_past_gets_a_card_that_says_so(tmp_path):
    _, _, data, again = unhashed_training(tmp_path / "a")
    known = {"task": "PG-T2", "dataset": "pgt2_b6_touch", "state_names": list(frames.state_names("PG-T2", True))}
    second = write_dataset(tmp_path / "again", "touch", **again, **known)
    widened(data)
    path = data / "meta" / "spaceai_source.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **known, "dataset": "pgt2_b6_touch_past", "made_from": "1" * 64,
                                "state_names": list(frames.state_names("PG-T2", True, past=True)), "past_commit": "c" * 40,
                                "past": {"steps": list(frames.PAST_STEPS)}}))
    train, sha = write_training(tmp_path / "b", "dp-touch", 24)
    change_record(train, touch_columns_sha256=..., shared_columns_sha256=again["shared_columns_sha256"],
                  dataset_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    ev = write_eval(tmp_path / "b", "dp-touch", sha, [[1.0]])
    card, _ = dp_card.build("dp-touch", train, ev, data, converted_again=second)
    assert results.card_problems(card) == []
    assert "; its state also holds the first jaw width of the episode and the jaw width and the two touch readings of 2, 4, 8, 16, 32, 64 steps before" in card["base"]
    widened(data, change=0.25)
    with pytest.raises(dp_card.CardError, match="the past of episode 1 does not follow"):
        dp_card.build("dp-touch", train, ev, data, converted_again=second)
    with pytest.raises(dp_card.CardError, match="a state of 5, not dp-touch's"):
        five, sha = write_training(tmp_path / "c", "dp-touch", 5)
        change_record(five, touch_columns_sha256=..., shared_columns_sha256=again["shared_columns_sha256"],
                      dataset_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        widened(data)
        dp_card.build("dp-touch", five, write_eval(tmp_path / "c", "dp-touch", sha, [[1.0]]), data, converted_again=second)


def test_a_touch_hash_after_the_training_needs_the_very_data_it_read(tmp_path):
    train, ev, data, again = unhashed_training(tmp_path)
    second = write_dataset(tmp_path / "again", "touch", **again)

    def refused(word, dataset=data, converted=second):
        with pytest.raises(dp_card.CardError, match=word):
            dp_card.build("dp-touch", train, ev, dataset, converted_again=converted)

    write_data_files(data, touch_change=1e-6)
    refused("the touch columns in the data files of --dataset are not those")
    write_data_files(data, image_change=1)
    refused("the data files of --dataset are not those the training run read")
    write_data_files(data)
    for i, (change, word) in enumerate((({"episodes": 399}, r"\['episodes'\] differ"),
                                        ({"touch_columns_sha256": None}, "--converted-again has no hash"),
                                        ({"touch_columns_sha256": "8" * 64}, "are not those of --converted-again"))):
        refused(word, converted=write_dataset(tmp_path / f"again{i}", "touch", **{**again, **change}))
    other = write_dataset(tmp_path / "other", "touch", **again)     # the same columns, not the folder that was read
    write_data_files(other)
    refused("other touch columns", dataset=other)
    refused("another dataset", dataset=write_dataset(tmp_path / "third", "touch"))
    dp_card.build("dp-touch", train, ev, data, converted_again=second)


def test_the_released_set_converted_shows_the_touch_columns_too(tmp_path):
    train, ev, data, again = unhashed_training(tmp_path)
    named = {"dataset": "pgt2_demos_touch_96", "source": "pgt2_demos_touch", "source_side_file_sha256": "a" * 64}
    card, _ = dp_card.build("dp-touch", train, ev, data, converted_again=write_dataset(tmp_path / "released", "touch", **again, **named))
    assert results.card_problems(card) == []
    assert "which recorded none, and equal in the released set pgt2_demos_touch" in card["base"]
    for i, (change, word) in enumerate((({"shared_columns_sha256": "7" * 64}, r"\['shared_columns_sha256'\] differ"),
                                        ({"shared_columns_sha256": None}, "no hash of the other columns"),
                                        ({"episodes": 399}, r"\['episodes'\] differ"),
                                        ({"touch_columns_sha256": "8" * 64}, "are not those of --converted-again"))):
        with pytest.raises(dp_card.CardError, match=word):
            dp_card.build("dp-touch", train, ev, data,
                          converted_again=write_dataset(tmp_path / f"released{i}", "touch", **{**again, **named, **change}))


def test_a_training_that_recorded_a_touch_hash_cannot_take_the_way_around_it(tmp_path):
    train, ev, data, again = unhashed_training(tmp_path)
    second = write_dataset(tmp_path / "again", "touch", **again)
    for recorded in ("8" * 64, again["touch_columns_sha256"]):
        change_record(train, touch_columns_sha256=recorded)
        with pytest.raises(dp_card.CardError, match="other touch columns"):
            dp_card.build("dp-touch", train, ev, data, converted_again=second)
    source_sha = hashlib.sha256((second / "meta" / "spaceai_source.json").read_bytes()).hexdigest()
    change_record(train, dataset_source_sha256=source_sha)
    dp_card.build("dp-touch", train, ev, second)
    with pytest.raises(dp_card.CardError, match="only for a dp-touch training run that recorded no hash"):
        dp_card.build("dp-touch", train, ev, second, converted_again=second)
    for missing in ("dataset_source_sha256", "shared_columns_sha256"):
        train, ev, data, again = unhashed_training(tmp_path / missing)
        change_record(train, **{missing: ...})
        with pytest.raises(KeyError, match=missing):
            dp_card.build("dp-touch", train, ev, data, converted_again=second)
    vision, sha = write_training(tmp_path / "v", "dp-vision", 3)
    with pytest.raises(dp_card.CardError, match="only for a dp-touch training run"):
        dp_card.build("dp-vision", vision, write_eval(tmp_path / "v", "dp-vision", sha, [[1.0]]),
                      write_dataset(tmp_path / "v", "vision"), converted_again=second)


@pytest.mark.skipif(not all(importlib.util.find_spec(m) for m in ("lerobot", "torch")), reason="needs lerobot")
def test_the_data_files_give_the_hashes_the_converter_wrote(tmp_path):
    from dp_fakes import make_run, write_kept
    from spaceai_benchmark.dp import convert

    runs = [make_run(tmp_path / "runs", seed) for seed in (0, 1)]
    src = convert.convert(write_kept(tmp_path, runs, complete=False), tmp_path / "runs", tmp_path / "data",
                          allow_incomplete=True, workers=1, log=None)["touch"]
    assert dp_card.data_hashes(tmp_path / "data" / convert.dataset_name("touch")) == (
        src["shared_columns_sha256"], src["touch_columns_sha256"])


@pytest.mark.skipif(not all(importlib.util.find_spec(m) for m in ("lerobot", "torch")), reason="needs lerobot")
def test_a_saved_lerobot_config_reads_as_the_recipe(tmp_path):
    from dp_tiny import make_checkpoint

    ckpt = make_checkpoint(tmp_path / "ckpt", state_dim=5)
    cfg = json.loads((ckpt / "config.json").read_text())
    assert dp_card.base_text(cfg, "0.7.0").endswith("2 observation steps, horizon 16")
    assert cfg["input_features"]["observation.state"]["shape"] == [5]


def test_a_card_names_another_sampler_and_refuses_runs_that_sampled_in_two_ways(tmp_path):
    train, weights = write_training(tmp_path, "dp-touch", 5)
    data = write_dataset(tmp_path, "touch")
    sha = sampled_sha256(weights, RECIPE_CFG, "DDIM", 10)
    assert sha != weights and sampled_sha256(weights, RECIPE_CFG, "DDPM", 100) == weights
    ev = write_eval(tmp_path, "dp-touch", sha, [[40.0], [41.0]], sampler=("DDIM", 10))
    card, _ = dp_card.build("dp-touch", train, ev, data)
    assert card["base"].endswith("; trained with 100 DDPM steps, sampled in 10 of DDIM")
    assert card["seeds"] == [{"seed": 0, "checkpoint_sha256": sha}]
    write_eval(tmp_path / "b", "dp-touch", weights, [[400.0]])
    (tmp_path / "b" / "eval" / "dp-touch" / "pg-t2-train-000").rename(ev / "pg-t2-train-009")
    with pytest.raises(dp_card.CardError, match="pg-t2-train-009 ran"):
        dp_card.build("dp-touch", train, ev, data)


def test_only_the_card_of_the_changed_recipe_says_that_it_was_changed_after_an_evaluation():
    text = dp_card.selection_text(8, {"past": {}})
    assert text.startswith(dp_card.CHECKPOINT_SELECTION) and "changed once after a first evaluation" in text and "docs/tofu_models.md" in text
    assert dp_card.selection_text(1, {"past": {}}) == dp_card.selection_text(8, {}) == dp_card.CHECKPOINT_SELECTION


def test_a_card_of_a_policy_that_answers_several_steps_from_one_prediction(tmp_path):
    train, weights = write_training(tmp_path, "dp-touch", 5)
    data, sha = write_dataset(tmp_path, "touch"), running_sha256(weights, 3)
    ev = write_eval(tmp_path, "dp-touch", sha, [[40.0, 1.0, 1.0, 42.0, 1.0], [44.0, 1.0]], runs=3)
    card, _ = dp_card.build("dp-touch", train, ev, data, seeds_trained=3)
    assert card["chunk"] == {"predict": 16, "execute": 1, "per_prediction": 3} and card["seeds"][0]["checkpoint_sha256"] == sha != weights
    assert "answers 3 steps from one prediction" in card["base"] and "sampled in" not in card["base"]
    assert card["inference_latency_ms"]["median_ms"] == 42.0        # of the calls that predict
    other = write_eval(tmp_path / "b", "dp-touch", running_sha256(weights, 4), [[40.0]], runs=4) / "pg-t2-train-000"
    other.rename(ev / "pg-t2-train-009")
    with pytest.raises(dp_card.CardError, match="4 steps"):
        dp_card.build("dp-touch", train, ev, data)


def test_the_card_names_every_gpu_the_seeds_were_trained_on(tmp_path):
    made, data = three_seeds(tmp_path)
    (t0, e0, _), *more = made
    launch = Path(f"{t0}.train.json")
    launch.write_text(json.dumps({**json.loads(launch.read_text()), "gpu": "NVIDIA GeForce RTX 5090"}))
    card, _ = dp_card.build("dp-touch", t0, e0, data, also=[(t, e) for t, e, _ in more], seeds_trained=3)
    assert results.card_problems(card) == []
    assert card["recipe"]["gpu"] == "NVIDIA GeForce RTX 5090 (seed 0), NVIDIA H200 (seeds 1 and 2)" and card["recipe"]["wall_hours"] == 8.0
