"""The DP dataset converter on small fake demonstration runs: both datasets, their side files, and that a dataset frame
reaches the model exactly as the policy builds the same observation at run time."""

import hashlib
import importlib.util
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from spaceai_benchmark import outside, protocol
from spaceai_benchmark.dp import convert, frames
from spaceai_benchmark.dp.policy import ACTION_KEY, IMAGE_KEYS, STATE_KEY

from dp_fakes import SUB, make_run, write_kept


def test_the_two_datasets_differ_only_in_the_touch_columns():
    v, t = convert.features("vision"), convert.features("touch")
    assert v[STATE_KEY]["shape"] == (3,) and t[STATE_KEY]["shape"] == (5,)
    assert t[STATE_KEY]["names"][:3] == v[STATE_KEY]["names"] == list(frames.STATE_NAMES_VISION)
    assert {k: f for k, f in v.items() if k != STATE_KEY} == {k: f for k, f in t.items() if k != STATE_KEY}
    assert v[IMAGE_KEYS["rgb.front"]] == {"dtype": "image", "shape": (96, 96, 3),
                                          "names": ["height", "width", "channels"]}
    v3, t3 = convert.features("vision", "PG-T3"), convert.features("touch", "PG-T3")
    assert v3[STATE_KEY]["shape"] == (5,) and t3[STATE_KEY]["shape"] == (7,)
    assert t3[STATE_KEY]["names"][:5] == v3[STATE_KEY]["names"]
    assert {k: f for k, f in t3.items() if k != STATE_KEY} == {k: f for k, f in t.items() if k != STATE_KEY}


needs_lerobot = pytest.mark.skipif(not all(importlib.util.find_spec(m) for m in ("lerobot", "torch")),
                                   reason="needs lerobot and torch (the dp extra)")


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    root = tmp_path_factory.mktemp("conv")
    runs = [make_run(root / "runs", 0, touch="recorded"), make_run(root / "runs", 1, touch="nan", limit=2.1)]
    kept = write_kept(root, runs, complete=False)
    sources = convert.convert(kept, root / "runs", root / "data", allow_incomplete=True, workers=2,
                              sheet=root / "sheet.png", log=None)
    return root, runs, sources


def open_set(root, variant, delta_timestamps=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    name = convert.dataset_name(variant)
    return LeRobotDataset(f"local/{name}", root=root / "data" / name, delta_timestamps=delta_timestamps)


@needs_lerobot
def test_one_read_writes_both_datasets_with_the_same_shared_columns(converted):
    import torch

    root, runs, sources = converted
    v, t = sources["vision"], sources["touch"]
    assert v["shared_columns_sha256"] == t["shared_columns_sha256"]
    assert v["touch_columns_sha256"] is None and len(t["touch_columns_sha256"]) == 64
    assert (v["state_names"], t["state_names"]) == (list(frames.STATE_NAMES_VISION), list(frames.STATE_NAMES_TOUCH))
    assert [e["run"] for e in t["episodes"]] == ["demo-00000", "demo-00001"]
    assert [e["frames"] for e in t["episodes"]] == [20, 20] and t["first_policy_step"] == 4
    assert t["touch_source"] == "mixed" and t["image"]["source"] == "npy" and t["image"]["decoder"] is None
    assert t["task"] == "PG-T2" and t["seed_band"] == [0, 4999] and "grade" not in t["episodes"][0]
    assert t["kept_complete"] is False and t["generator_sha256"] == "g" * 64 and t["limits_sha256"] == "l" * 64
    on_disk = json.loads((root / "data" / "pgt2_b6_touch" / "meta" / "spaceai_source.json").read_text())
    assert on_disk == t
    assert t["instruction"] == outside.INSTRUCTIONS["PG-T2"]
    dv, dt = open_set(root, "vision"), open_set(root, "touch")
    assert dv[0]["task"] == dt[39]["task"] == outside.INSTRUCTIONS["PG-T2"]
    assert (dv.num_episodes, dv.num_frames, dt.num_frames) == (2, 40, 40)
    for i in (0, 19, 20, 39):
        a, b = dv[i], dt[i]
        assert torch.equal(a[STATE_KEY], b[STATE_KEY][:3]) and torch.equal(a[ACTION_KEY], b[ACTION_KEY])
        assert all(torch.equal(a[k], b[k]) for k in IMAGE_KEYS.values())
    assert (root / "sheet.png").stat().st_size > 0


@needs_lerobot
def test_a_pg_t3_kept_set_gives_its_own_two_datasets(tmp_path):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    limits = {5000: [0.4, 0.8, 1.45], 5001: [0.8, 1.6, 2.9]}
    runs = [make_run(tmp_path / "runs", s, limit=v, true_limit=t) for (s, v), t in zip(limits.items(), (0.8, 1.6))]
    kept = write_kept(tmp_path, runs, complete=False, task="PG-T3")
    src = convert.convert(kept, tmp_path / "runs", tmp_path / "data", allow_incomplete=True, workers=1, log=None)
    v, t = src["vision"], src["touch"]
    assert v["shared_columns_sha256"] == t["shared_columns_sha256"] and t["seed_band"] == [5000, 9999]
    assert (v["dataset"], t["dataset"], t["task"]) == ("pgt3_demos_vision", "pgt3_demos_touch", "PG-T3")
    assert t["state_names"] == list(frames.state_names("PG-T3")) and v["state_names"] == t["state_names"][:-2]
    assert [(e["grade"], e["limit_n"]) for e in t["episodes"]] == [("tofu_g1", limits[5000]), ("tofu_g2", limits[5001])]
    dv, dt = (LeRobotDataset(f"local/{s['dataset']}", root=tmp_path / "data" / s["dataset"]) for s in (v, t))
    for i, seed in ((0, 5000), (25, 5001)):
        a, b = dv[i], dt[i]
        assert a[STATE_KEY].shape == (5,) and torch.equal(a[STATE_KEY], b[STATE_KEY][:5])
        assert np.array_equal(b[STATE_KEY][2:5].numpy(), np.float32(limits[seed]))
        assert a["task"] == b["task"] == outside.INSTRUCTIONS["PG-T3"]
    assert t["generator_sha256"] == "g" * 64 and set(t["generators"]) == {"tofu_g1", "tofu_g2"}
    # Each grade may have its own generator, but two within a grade are refused.
    runs += [make_run(tmp_path / "two", 5003, limit=limits[5000], true_limit=0.8, generator="h" * 64),
             make_run(tmp_path / "two", 5004, limit=limits[5001], true_limit=1.6, commit="d" * 40),
             make_run(tmp_path / "two", 5007, limit=limits[5001], true_limit=1.6)]
    two = write_kept(tmp_path, runs[2:4], complete=False, task="PG-T3")
    src2 = convert.convert(two, tmp_path / "two", tmp_path / "c", allow_incomplete=True, workers=1, log=None)["vision"]
    assert src2["generators"]["tofu_g1"]["sha256"] == "h" * 64 and src2["generator_sha256"] not in ("g" * 64, "h" * 64)
    assert src2["generator_code_commit"] == "+".join(("c" * 40, "d" * 40))
    within = write_kept(tmp_path, runs[3:], complete=False, task="PG-T3")
    with pytest.raises(frames.RunNotUsable, match="code commit"):
        convert.convert(within, tmp_path / "two", tmp_path / "d", allow_incomplete=True, workers=1, log=None)
    runs = runs[:2]
    # A PG-T2 kept set must not take PG-T3 runs in.
    mixed = write_kept(tmp_path, runs, complete=False)
    with pytest.raises(frames.RunNotUsable, match="PG-T3 run in a PG-T2 kept set"):
        convert.convert(mixed, tmp_path / "runs", tmp_path / "b", allow_incomplete=True, workers=1, log=None)


@needs_lerobot
def test_a_dataset_frame_holds_the_runs_values_at_that_policy_step(converted):
    root, runs, _ = converted
    dt = open_set(root, "touch")
    r = frames.read_run(runs[1])
    with np.load(runs[1] / "fields.npz") as f:
        planned, cmd = f["width_planned_m"], f["width_cmd_m"]
    raw = np.load(runs[1] / "images" / "front.npy")
    for k, p in ((0, 4), (7, 11), (19, 23)):
        item = dt[20 + k]
        assert int(item["frame_index"]) == k and int(item["episode_index"]) == 1
        want = frames.state_vector(planned[p * SUB - 1], frames.step_time_s(p), 2.1, r["state_touch"][k, 3:])
        assert np.array_equal(item[STATE_KEY].numpy(), want)
        # LeRobot reads a (1,) column back as a number.
        assert item[ACTION_KEY].numpy().reshape(()) == np.float32(cmd[p * SUB])
        img = np.rint(item[IMAGE_KEYS["rgb.front"]].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        assert np.array_equal(img, frames.resize_area(raw[p]))


@needs_lerobot
def test_the_training_batch_and_the_run_time_observation_reach_the_model_alike(converted, tmp_path):
    """Dataset frame -> LeRobot's training preprocessing, and the same step's raw run images and state -> the
    policy's inputs; both through the checkpoint's preprocessor give the same tensors, history padding included."""
    import torch
    from lerobot.datasets.factory import resolve_delta_timestamps
    from spaceai_benchmark.dp.lerobot_train import preprocess_dataset_batch

    from dp_tiny import make_checkpoint
    from spaceai_benchmark.dp import policy as dp

    root, runs, _ = converted
    ckpt = make_checkpoint(tmp_path / "ckpt", state_dim=5)
    pol = dp.DiffusionJawPolicy(ckpt, "cpu")
    plain = open_set(root, "touch")
    deltas = resolve_delta_timestamps(pol._loaded.config, plain.meta)
    ds = open_set(root, "touch", deltas)
    r = frames.read_run(runs[0])
    raw = {c: np.load(runs[0] / "images" / f"{short}.npy") for c, short in frames.CAMERAS.items()}
    with np.load(runs[0] / "fields.npz") as f:
        planned = f["width_planned_m"]

    def run_time(k):
        p = int(r["steps"][k])
        images96, state = frames.policy_inputs({c: raw[c][p] for c in frames.CAMERAS}, planned[p * SUB - 1],
                                               frames.step_time_s(p), r["limit_n"], r["state_touch"][k, 3:])
        return pol._loaded.pre(dp.raw_batch(images96, state))

    for k in (0, 5):
        item = ds[k]
        batch = {key: v.unsqueeze(0) if torch.is_tensor(v) else [v] for key, v in item.items()}
        train = preprocess_dataset_batch(batch, ds.meta.camera_keys, {}, pol._loaded.pre)
        assert train[ACTION_KEY].shape == (1, protocol.DP_HORIZON, 1)
        # The history is (k - 1, k); at an episode's first frame LeRobot copies it, as the policy fills its queue.
        hist = [run_time(max(k - 1, 0)), run_time(k)]
        for key in (STATE_KEY, *IMAGE_KEYS.values()):
            assert train[key].shape[1] == protocol.DP_N_OBS_STEPS
            for j in range(protocol.DP_N_OBS_STEPS):
                assert torch.equal(train[key][0, j], hist[j][key][0]), (k, key, j)
        assert bool(item[f"{STATE_KEY}_is_pad"][0]) == (k == 0)


@needs_lerobot
def test_the_converter_refuses_mixed_generators_and_an_existing_output(tmp_path):
    runs = [make_run(tmp_path / "runs", 0), make_run(tmp_path / "runs", 1, generator="h" * 64)]
    kept = write_kept(tmp_path, runs, complete=False)
    with pytest.raises(frames.RunNotUsable, match="disagree on the generator"):
        convert.convert(kept, tmp_path / "runs", tmp_path / "a", allow_incomplete=True, workers=1, log=None)
    (tmp_path / "b" / "pgt2_b6_touch").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        convert.convert(kept, tmp_path / "runs", tmp_path / "b", allow_incomplete=True, workers=1, log=None)
    with pytest.raises(frames.RunNotUsable, match="not complete"):
        convert.convert(kept, tmp_path / "runs", tmp_path / "c", workers=1, log=None)


def test_runs_that_differ_only_in_their_touch_signal_differ_in_the_touch_hash_alone(tmp_path):
    a, b = make_run(tmp_path / "a", 0), make_run(tmp_path / "b", 0)
    with np.load(b / "fields.npz") as f:
        fields = dict(f)
    fields["touch_obs_n"][10] += 0.08
    np.savez_compressed(b / "fields.npz", **fields)
    got = []
    for run in (a, b):
        shared, touch, r = hashlib.sha256(), hashlib.sha256(), convert.prepare(run)
        convert.update_shared(shared, r)
        convert.update_touch(touch, r)
        got.append((shared.hexdigest(), touch.hexdigest()))
    assert got[0][0] == got[1][0] and got[0][1] != got[1][1]


@needs_lerobot
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_the_video_fallback_gives_the_same_frames_from_lossless_stand_in_videos(tmp_path):
    runs = [make_run(tmp_path / "runs", 0, video=True)]
    kept = write_kept(tmp_path, runs, complete=False)
    a = convert.convert(kept, tmp_path / "runs", tmp_path / "npy", allow_incomplete=True, workers=1, log=None)
    b = convert.convert(kept, tmp_path / "runs", tmp_path / "vid", image_source="video", allow_incomplete=True,
                        workers=1, log=None)
    assert a["touch"]["shared_columns_sha256"] == b["touch"]["shared_columns_sha256"]
    assert b["touch"]["image"]["decoder"]["command"].startswith("ffmpeg")


@needs_lerobot
def test_a_training_batch_from_the_dataset_runs_through_the_diffusion_model(converted):
    """The batch the training loop builds (DataLoader, delta timestamps, the action axis fix) gives a finite loss."""
    import torch
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    from dp_tiny import config
    from spaceai_benchmark.dp.lerobot_train import preprocess_dataset_batch

    root, _, _ = converted
    plain = open_set(root, "touch")
    cfg = config(5)
    ds = open_set(root, "touch", resolve_delta_timestamps(cfg, plain.meta))
    assert tuple(np.asarray(ds.meta.stats[ACTION_KEY]["min"]).shape) == (1,)
    pre, _ = make_pre_post_processors(cfg, dataset_stats=ds.meta.stats)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)))
    assert batch[ACTION_KEY].shape == (4, protocol.DP_HORIZON)
    batch = preprocess_dataset_batch(batch, ds.meta.camera_keys, {}, pre)
    torch.manual_seed(0)
    loss, _ = DiffusionPolicy(cfg).forward(batch)
    assert torch.isfinite(loss)


@needs_lerobot
def test_the_standard_track_trains_on_the_touch_set_as_on_the_set_without_touch(converted):
    import torch
    from spaceai_benchmark.dp import lerobot_train_standard as standard

    root, _, _ = converted
    vision, touch = open_set(root, "vision"), standard.drop_touch(open_set(root, "touch"))
    assert touch.meta.features[STATE_KEY] == vision.meta.features[STATE_KEY]
    for name, value in vision.meta.stats[STATE_KEY].items():
        assert np.array_equal(touch.meta.stats[STATE_KEY][name], value), name
    batches = [next(iter(torch.utils.data.DataLoader(d, batch_size=4))) for d in (vision, touch)]
    assert batches[1][STATE_KEY].shape == (4, 5)
    alone = standard.preprocess_dataset_batch(batches[1], touch.meta.camera_keys, {}, dict)
    assert torch.equal(alone[STATE_KEY], batches[0][STATE_KEY])
    with pytest.raises(ValueError, match="has no touch_L_n, touch_R_n"):
        standard.drop_touch(vision)


@needs_lerobot
def test_the_standard_track_leaves_the_pose_that_comes_after_the_touch_on_pg_t4():
    import torch
    from spaceai_benchmark.dp import lerobot_train_standard as standard

    names = ["jaw_width_m", "sim_time_s", "limit_n", "touch_L_n", "touch_R_n", "tool0_x_m", "tool0_y_m", "tool0_z_m", "tool0_yaw_rad"]
    meta = SimpleNamespace(features={STATE_KEY: {"dtype": "float32", "shape": (9,), "names": names}},
                           stats={STATE_KEY: {"mean": np.arange(9.0), "count": np.array([4])}})
    standard.drop_touch(SimpleNamespace(repo_id="pack", meta=meta))
    assert meta.features[STATE_KEY] == {"dtype": "float32", "shape": (7,), "names": names[:3] + names[5:]}
    assert meta.stats[STATE_KEY]["mean"].tolist() == [0, 1, 2, 5, 6, 7, 8] and meta.stats[STATE_KEY]["count"].tolist() == [4]
    batch = {STATE_KEY: torch.arange(18.0).reshape(2, 9), ACTION_KEY: torch.zeros(2, 16, 5)}
    alone = standard.preprocess_dataset_batch(batch, [], {}, dict)
    assert alone[STATE_KEY].tolist() == [[0, 1, 2, 5, 6, 7, 8], [9, 10, 11, 14, 15, 16, 17]] and alone[ACTION_KEY].shape == (2, 16, 5)


@needs_lerobot
def test_runs_of_two_solvers_never_meet_in_a_dataset(tmp_path):
    runs = [make_run(tmp_path / "runs", 0), make_run(tmp_path / "runs", 1)]
    path = runs[1] / "run.json"
    run = json.loads(path.read_text())
    run["settings"]["solver"].update(solver_steps_per_frame=60, iterations=20)
    path.write_text(json.dumps(run))
    kept = write_kept(tmp_path, runs, complete=False)
    with pytest.raises(frames.RunNotUsable, match="disagree on the solver"):
        convert.convert(kept, tmp_path / "runs", tmp_path / "out", allow_incomplete=True, workers=1, log=None)


@needs_lerobot
def test_the_camera_size_gives_the_same_set_with_the_images_as_they_were_taken(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    kept = write_kept(tmp_path, [make_run(tmp_path / "runs", i, hw=frames.SOURCE_HW, n_policy=8) for i in range(2)], complete=False)
    small = convert.convert(kept, tmp_path / "runs", tmp_path / "small", allow_incomplete=True, workers=1, log=None)["touch"]
    made = convert.convert(kept, tmp_path / "runs", tmp_path / "large", allow_incomplete=True, workers=1, log=None,
                           image_hw=frames.SOURCE_HW, variants=("touch",))
    large, name = made["touch"], convert.dataset_name("touch")
    assert list(made) == ["touch"] and [p.name for p in (tmp_path / "large").iterdir()] == [name]
    assert {k for k in small if small[k] != large[k]} == {"image", "shared_columns_sha256"}
    assert large["image"]["stored_hw"] == [320, 320] and large["image"]["resize"] is None
    a, b = (LeRobotDataset(f"local/{name}", root=tmp_path / size / name) for size in ("small", "large"))
    first = large["first_policy_step"]
    n = 8 - first
    assert len(a) == len(b) == 2 * n
    for i in range(2 * n):
        assert all(np.array_equal(a[i][k], b[i][k]) for k in (STATE_KEY, ACTION_KEY))
        for c, key in IMAGE_KEYS.items():
            taken = np.load(tmp_path / "runs" / f"demo-{i // n:05d}" / "images" / f"{frames.CAMERAS[c]}.npy")[first + i % n]
            assert np.array_equal(np.rint(b[i][key].numpy().transpose(1, 2, 0) * 255).astype(np.uint8), taken)
            assert np.array_equal(np.rint(a[i][key].numpy().transpose(1, 2, 0) * 255).astype(np.uint8), frames.resize_area(taken))
    with pytest.raises(ValueError, match="variants"):
        convert.convert(kept, tmp_path / "runs", tmp_path / "other", allow_incomplete=True, variants=("tuch",))


@needs_lerobot
def test_the_released_set_gives_the_sets_that_its_runs_give(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from spaceai_benchmark.dp import side, train

    kept = write_kept(tmp_path, [make_run(tmp_path / "runs", i, hw=frames.SOURCE_HW, n_policy=8) for i in range(2)], complete=False)
    of_runs = convert.convert(kept, tmp_path / "runs", tmp_path / "runs-96", allow_incomplete=True, workers=1, log=None)
    convert.convert(kept, tmp_path / "runs", tmp_path / "made", allow_incomplete=True, workers=1, log=None, image_hw=frames.SOURCE_HW,
                    variants=("touch",))
    released = tmp_path / "data" / "pgt2_demos_touch"           # the name it is installed under
    released.parent.mkdir()
    (tmp_path / "made" / convert.dataset_name("touch")).rename(released)
    path = side.path_in(released)
    said = json.loads(path.read_text())
    touch = said.pop("touch_columns_sha256")
    path.write_text(json.dumps(said))                           # the sets of Dec 25, 2026 do not say it
    with pytest.raises(ValueError, match=r"are 320 x 320, .*dp\.convert --source"):
        train.check_dataset("touch", released)

    convert.main(["--source", str(released), "--out", str(tmp_path / "data"), "--inputs", "vision,touch", "--workers", "1"])
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["pgt2_demos_touch", "pgt2_demos_touch_96", "pgt2_demos_vision_96"]
    for kind, was in of_runs.items():
        root = tmp_path / "data" / f"pgt2_demos_{kind}_96"
        src, _ = train.check_dataset(kind, root)
        assert {k for k in {*src, *was} if src.get(k) != was.get(k)} == {"dataset", "source", "source_side_file_sha256"}
        assert src["source_side_file_sha256"] == frames.file_sha256(path)
        assert src["touch_columns_sha256"] == (touch if kind == "touch" else None)
        a = LeRobotDataset("local/a", root=tmp_path / "runs-96" / convert.dataset_name(kind))
        b = LeRobotDataset("local/b", root=root)
        assert len(a) == len(b) and a.meta.stats.keys() == b.meta.stats.keys()
        assert all(np.array_equal(v, b.meta.stats[k][s]) for k, some in a.meta.stats.items() for s, v in some.items())
        assert all(np.array_equal(a[i][k], b[i][k]) for i in range(len(a)) for k in (STATE_KEY, ACTION_KEY, *IMAGE_KEYS.values()))

    one = convert.from_released(released, tmp_path / "trial", variants=("touch",), workers=1, episodes=1, log=None)["touch"]
    assert len(one["episodes"]) == 1 and one["kept_complete"] is False
    with pytest.raises(ValueError, match="is not the released set"):
        convert.from_released(tmp_path / "data" / "pgt2_demos_touch_96", tmp_path / "x")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        convert.from_released(released, tmp_path / "data")
    path.write_text(json.dumps({**said, "touch_columns_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="touch columns are not those"):
        convert.from_released(released, tmp_path / "x", workers=1, log=None)
    assert not (tmp_path / "x" / "pgt2_demos_touch_96").exists()
    path.write_text(json.dumps({**said, "touch_columns_sha256": touch}))
    assert convert.from_released(released, tmp_path / "y", variants=("touch",), workers=1, log=None)["touch"]["touch_columns_sha256"] == touch


def test_the_command_takes_one_kind_of_source(tmp_path, capsys):
    for args in ([], ["--source", "a", "--kept", "b", "--runs", "c"], ["--kept", "b"]):
        with pytest.raises(SystemExit):
            convert.main([*args, "--out", str(tmp_path)])
        assert "give --source, or --kept and --runs" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="spaceai_benchmark.download"):
        convert.main(["--source", str(tmp_path / "none"), "--out", str(tmp_path)])


@needs_lerobot
@pytest.mark.parametrize("variant", ("vision", "touch"))
def test_a_set_with_the_past_differs_only_in_its_state(converted, tmp_path, variant):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from spaceai_benchmark.dp import past, side

    root, _, sources = converted
    old = open_set(root, variant)
    src = past.build(old.root, tmp_path)
    new = LeRobotDataset(f"local/{src['dataset']}", root=tmp_path / src["dataset"])
    touch, names = variant == "touch", list(frames.state_names("PG-T2", variant == "touch", past=True))
    assert len(new) == len(old) and new.meta.features[STATE_KEY]["names"] == names == src["state_names"]
    a, b = [old[i] for i in range(len(old))], [new[i] for i in range(len(old))]
    for x, y in zip(a, b):
        assert all(np.array_equal(x[k], y[k]) for k in (*IMAGE_KEYS.values(), ACTION_KEY, "episode_index", "timestamp"))
    want = [frames.with_past(np.stack([x[STATE_KEY].numpy() for x in a if x["episode_index"] == e]), touch) for e in (0, 1)]
    got = np.stack([y[STATE_KEY].numpy() for y in b])
    assert np.array_equal(got, np.concatenate(want))
    assert np.allclose(new.meta.stats[STATE_KEY]["min"], got.min(0)) and np.allclose(new.meta.stats[STATE_KEY]["max"], got.max(0))
    assert all(np.array_equal(new.meta.stats[k]["max"], old.meta.stats[k]["max"]) for k in (ACTION_KEY, IMAGE_KEYS["rgb.front"]))
    assert src["made_from"] == frames.file_sha256(side.path_in(old.root)) and src["shared_columns_sha256"] == sources[variant]["shared_columns_sha256"]
    with pytest.raises(FileExistsError):
        past.build(old.root, tmp_path)
