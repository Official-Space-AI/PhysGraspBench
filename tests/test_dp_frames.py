"""DP inputs from demonstration run folders and at run time (numpy only): images, state, touch, kept set."""

import json
import shutil

import numpy as np
import pytest

from spaceai_benchmark import protocol
from spaceai_benchmark.dp import frames
from spaceai_benchmark.runner.touch import TouchSensor

from dp_fakes import SUB, TOUCH_SEED, make_run, touch_record, write_kept


def test_box_weights_cover_each_output_pixel_with_n_in_units():
    w = frames.box_weights(10, 3)
    rows = w.tolist()
    assert rows[0][:4] == [3, 3, 3, 1] and rows[1][3:7] == [2, 3, 3, 2] and rows[2][6:] == [1, 3, 3, 3]
    assert (frames.box_weights(320, 96).sum(axis=1) == 320).all()
    assert (frames.box_weights(320, 96).sum(axis=0) == 96).all()


def test_resize_area_matches_hand_values_and_keeps_a_flat_colour():
    ramp = np.tile((np.arange(10, dtype=np.uint8) * 10)[None, :, None], (10, 1, 3))
    out = frames.resize_area(ramp, (3, 3))
    assert out.dtype == np.uint8 and out.shape == (3, 3, 3)
    assert out[0, :, 0].tolist() == [12, 45, 78] and (out == out[:1]).all()
    flat = np.full((320, 320, 3), (17, 200, 255), dtype=np.uint8)
    assert (frames.resize_area(flat) == np.array([17, 200, 255], dtype=np.uint8)).all()
    assert frames.resize_area(flat).shape == (*protocol.DP_IMAGE_HW, 3)
    with pytest.raises(ValueError):
        frames.resize_area(flat.astype(np.float32))


def test_resize_rounds_half_up_and_batches_like_single_images():
    two = np.zeros((2, 2, 3), dtype=np.uint8)
    two[0, 0] = 1  # one 1 in four averages 0.25 -> 0; two average 0.5 -> 1 (half up)
    assert frames.resize_area(two, (1, 1))[0, 0, 0] == 0
    two[0, 1] = 1
    assert frames.resize_area(two, (1, 1))[0, 0, 0] == 1
    rng = np.random.default_rng(0)
    stack = rng.integers(0, 256, (5, 40, 40, 3), dtype=np.uint8)
    each = np.stack([frames.resize_area(x, (12, 12)) for x in stack])
    assert np.array_equal(frames.resize_all(stack, (12, 12), block=2), each)
    # Against a plain float mean over exact 2 x 2 blocks.
    assert np.array_equal(frames.resize_area(stack[0], (20, 20)),
                          np.floor(stack[0].reshape(20, 2, 20, 2, 3).mean(axis=(1, 3)) + 0.5).astype(np.uint8))


def _resize_by_matrices(img, out_hw):
    """resize_area as it was until Dec 22, one matrix product per axis: the bytes every dataset and run so far has."""
    wh, ww = (frames.box_weights(a, b).astype(np.float64) for a, b in zip(img.shape[-3:-1], out_hw))
    x = wh @ np.moveaxis(img, -1, -3).astype(np.float64) @ ww.T
    d = img.shape[-3] * img.shape[-2]
    return np.moveaxis((x.astype(np.int64) + d // 2) // d, -3, -1).astype(np.uint8)


@pytest.mark.parametrize("n_in,n_out", [(320, 96), (320, 160), (320, 224), (10, 3), (7, 7), (5, 1)])
def test_box_taps_are_the_box_weights(n_in, n_out):
    index, weight = frames.box_taps(n_in, n_out)
    w = np.zeros((n_out, n_in), dtype=np.int64)
    np.add.at(w, (np.arange(n_out), index), weight)
    assert np.array_equal(w, frames.box_weights(n_in, n_out))


def test_resize_area_gives_the_same_bytes_as_before():
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:320, 0:320]
    smooth = np.stack([(x + y) * 255 // 638, x * 255 // 319, 255 - y * 255 // 319], axis=-1).astype(np.uint8)
    images = [rng.integers(0, 256, (320, 320, 3), dtype=np.uint8) for _ in range(20)]
    images += [smooth, smooth[::-1], np.zeros_like(smooth), np.full_like(smooth, 255), np.asfortranarray(images[0])]
    images += [((x // k + y // k) % 2 * 255)[..., None].repeat(3, axis=-1).astype(np.uint8) for k in (1, 2, 3, 7)]
    for img in images:
        assert np.array_equal(frames.resize_area(img), _resize_by_matrices(img, protocol.DP_IMAGE_HW))
    seen = dict(zip(frames.CAMERAS, images))   # the two cameras of one policy step
    got, _ = frames.policy_inputs(seen, 0.03, 3.0, 1.2)
    assert all(np.array_equal(got[c], _resize_by_matrices(seen[c], protocol.DP_IMAGE_HW)) for c in frames.CAMERAS)
    stack = rng.integers(0, 256, (2, 3, 48, 64, 3), dtype=np.uint8)
    assert np.array_equal(frames.resize_area(stack, (20, 24)), _resize_by_matrices(stack, (20, 24)))


def test_state_vector_order_and_refusals():
    s = frames.state_vector(0.02, 3.0, 1.5)
    assert s.dtype == np.float32 and s.tolist() == pytest.approx([0.02, 3.0, 1.5])
    t = frames.state_vector(0.02, 3.0, 1.5, np.array([0.08, -0.16]))
    assert t.shape == (5,) and t[3:].tolist() == pytest.approx([0.08, -0.16])
    three = frames.state_vector(0.02, 3.0, [0.8, 1.6, 2.9], [0.08, 0.0])
    assert three.tolist() == pytest.approx([0.02, 3.0, 0.8, 1.6, 2.9, 0.08, 0.0])
    for limits in ([0.8, 1.6], [2.9, 1.6, 0.8]):
        with pytest.raises(ValueError, match="three ascending"):
            frames.state_vector(0.02, 3.0, limits)
    with pytest.raises(ValueError, match="one given limit"):
        frames.state_vector(0.02, 3.0, None)
    with pytest.raises(ValueError, match="not finite"):
        frames.state_vector(np.nan, 3.0, 1.5)


def test_step_time_is_the_runners_float():
    dt = 1.0 / (protocol.SIM_FPS * protocol.SUBSTEPS)
    assert all(frames.step_time_s(p) == (p * SUB) * dt for p in range(435))


def test_read_run_takes_the_policy_steps_and_the_values_the_policy_saw(tmp_path):
    d = make_run(tmp_path, 3, n_policy=24, first=4)
    r = frames.read_run(d)
    with np.load(d / "fields.npz") as f:
        planned, cmd, touch = f["width_planned_m"], f["width_cmd_m"], f["touch_obs_n"]
    assert r["steps"].tolist() == list(range(4, 24)) and r["state_touch"].shape == (20, 5)
    p = r["steps"]
    assert np.array_equal(r["state_touch"][:, 0], planned[p * SUB - 1].astype(np.float32))
    assert np.array_equal(r["state_touch"][:, 1], np.array([frames.step_time_s(q) for q in p], dtype=np.float32))
    assert (r["state_touch"][:, 2] == np.float32(1.5)).all() and r["true_limit_n"] == 2.9
    assert np.array_equal(r["state_touch"][:, 3:], touch[p].astype(np.float32)) and r["touch_source"] == "recorded"
    assert np.array_equal(r["action"][:, 0], cmd[p * SUB].astype(np.float32)) and r["action"].shape == (20, 1)
    assert r["saturated_steps"] == [6] and r["seed"] == 3 and r["generator_sha256"] == "g" * 64
    imgs = np.load(d / "images" / "front.npy")
    assert np.array_equal(r["images"]["rgb.front"](), imgs[4:])


def test_a_pg_t3_run_gives_its_three_limits_and_not_which_one_is_true(tmp_path):
    limits = [0.4, 0.8, 1.45]
    r = frames.read_run(make_run(tmp_path, 5001, limit=limits, true_limit=1.6))
    names = frames.state_names("PG-T3")
    assert names == ("jaw_width_m", "sim_time_s", "limit_1_n", "limit_2_n", "limit_3_n", "touch_L_n", "touch_R_n")
    assert frames.state_names("PG-T3", touch=False) == names[:-2]
    assert frames.state_names("PG-T2") == frames.STATE_NAMES_TOUCH
    assert r["task"] == "PG-T3" and r["limit_n"] == limits and r["state_touch"].shape == (20, len(names))
    assert (r["state_touch"][:, 2:5] == np.array(limits, dtype=np.float32)).all()
    with np.load(tmp_path / "demo-05001" / "fields.npz") as f:
        assert np.array_equal(r["state_touch"][:, 5:], f["touch_obs_n"][4:].astype(np.float32))
    run = json.loads((tmp_path / "demo-05001" / "run.json").read_text())
    run["settings"]["run"]["limit"]["limit_n"] = 0.8
    (tmp_path / "demo-05001" / "run.json").write_text(json.dumps(run))
    with pytest.raises(frames.RunNotUsable, match="PG-T3 limit, 3 expected"):
        frames.read_run(tmp_path / "demo-05001")


def test_touch_is_rebuilt_in_the_runners_order_when_not_recorded(tmp_path):
    rec_run = frames.read_run(make_run(tmp_path / "a", 5, touch="recorded"))
    nan_run = frames.read_run(make_run(tmp_path / "b", 5, touch="nan"))
    assert nan_run["touch_source"] == "replayed"
    assert np.array_equal(nan_run["state_touch"], rec_run["state_touch"])
    # The runner's loop, written out: push the finished intervals the delayed signal needs, then observe, step by step.
    with np.load(tmp_path / "b" / "demo-00005" / "fields.npz") as f:
        force = f["force.jaw_normal_substeps_n"]
    sensor = TouchSensor(seed=TOUCH_SEED, statistic=protocol.TOUCH_STATISTIC)
    seen = []
    for p in range(4, 24):
        while len(sensor.windows) < sensor.windows_needed(p):
            a = len(sensor.windows) * SUB
            sensor.push(force[a:a + SUB])
        seen.append(sensor.observe(p))
    assert np.array_equal(nan_run["state_touch"][:, 3:], np.array(seen, dtype=np.float32))
    assert np.array_equal(frames.replay_touch(force, touch_record(), 4, 24)[4:], np.array(seen))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_video_path_reads_the_frame_whose_sim_step_is_twice_the_policy_step(tmp_path):
    d = make_run(tmp_path, 1, video=True)
    r = frames.read_run(d, image_source="video")
    imgs = np.load(d / "images" / "wrist.npy")
    assert np.array_equal(r["images"]["rgb.wrist"](), imgs[4:])
    cams = json.loads((d / "videos" / "cameras.json").read_text())
    cams["sim_step"] = [s for s in cams["sim_step"] if s != 10]  # drop the frame of step 5
    (d / "videos" / "cameras.json").write_text(json.dumps(cams))
    with pytest.raises(frames.RunNotUsable, match="policy step 5"):
        frames.read_run(d, image_source="video")


def test_runs_that_cannot_train_are_refused_with_the_reason(tmp_path):
    d = make_run(tmp_path, 2)
    run = json.loads((d / "run.json").read_text())
    (d / "run.json").write_text(json.dumps({**run, "status": "running"}))
    with pytest.raises(frames.RunNotUsable, match="status"):
        frames.read_run(d)
    (d / "run.json").write_text(json.dumps(run))
    (d / "images" / "wrist.npy").write_bytes(b"x")
    with pytest.raises(frames.RunNotUsable, match="sha256"):
        frames.read_run(d)
    (d / "run.json").write_text(json.dumps({**run, "cameras": None}))
    with pytest.raises(frames.RunNotUsable, match="--save-images"):
        frames.read_run(d)
    with pytest.raises(frames.RunNotUsable, match="--record-video"):
        frames.read_run(d, image_source="video")
    (d / "run.json").unlink()
    (d / "FAILED").touch()
    with pytest.raises(frames.RunNotUsable, match="FAILED"):
        frames.read_run(d)


def test_the_kept_set_is_read_in_its_order_and_must_be_complete(tmp_path):
    runs = [make_run(tmp_path, s) for s in (4, 0, 2)]
    kept = write_kept(tmp_path, runs, complete=False)
    with pytest.raises(frames.RunNotUsable, match="not complete"):
        frames.read_kept(kept, tmp_path)
    assert [p.name for p in frames.read_kept(kept, tmp_path, allow_incomplete=True)] == [r.name for r in runs]
    shutil.rmtree(runs[1])
    with pytest.raises(frames.RunNotUsable, match="missing"):
        frames.read_kept(kept, tmp_path, allow_incomplete=True)


def test_a_complete_pg_t3_set_has_the_same_number_of_each_grade(tmp_path):
    assert frames.kept_count("PG-T2") == 400 and frames.kept_count("PG-T3") == 360
    kept = write_kept(tmp_path, [make_run(tmp_path, 5000, limit=[0.8, 1.6, 2.9])], task="PG-T3")
    with pytest.raises(frames.RunNotUsable, match="1 of 360"):
        frames.read_kept(kept, tmp_path)


def test_run_time_inputs_are_the_datasets():
    rng = np.random.default_rng(3)
    images = {c: rng.integers(0, 256, (320, 320, 3), dtype=np.uint8) for c in frames.CAMERAS}
    imgs, state = frames.policy_inputs(images, 0.03, frames.step_time_s(95), 1.2, np.array([0.0, 0.08]))
    assert all(np.array_equal(imgs[c], frames.resize_area(images[c])) for c in frames.CAMERAS)
    assert np.array_equal(state, frames.state_vector(0.03, frames.step_time_s(95), 1.2, [0.0, 0.08]))
    with pytest.raises(ValueError, match="--cameras"):
        frames.policy_inputs({"rgb.front": images["rgb.front"]}, 0.03, 3.0, 1.2)


def test_the_past_of_a_state_row_and_the_steps_before_there_is_one():
    rows = np.arange(70 * 5, dtype=np.float32).reshape(70, 5)
    out = frames.with_past(rows, touch=True)
    names = frames.state_names("PG-T2", touch=True, past=True)
    assert out.shape == (70, len(names)) and np.array_equal(out[:, :5], rows) and (out[:, 5] == rows[0, 0]).all()
    at = {n: i for i, n in enumerate(names)}
    for k in frames.PAST_STEPS:
        for p in (0, 1, k - 1, k, 69):
            assert out[p, at[f"jaw_width_m_{k}_ago"]] == rows[max(p - k, 0), 0]
            assert out[p, at[f"touch_R_n_{k}_ago"]] == rows[max(p - k, 0), 4]
    assert np.array_equal(frames.with_past(rows[:10], True, at=[9]), out[9:10])     # nothing of a later step is in it
    alone = frames.with_past(rows[:, :3], touch=False)
    assert alone.shape == (70, len(frames.state_names("PG-T2", touch=False, past=True))) == (70, 10)
    assert not any("touch" in n for n in frames.state_names("PG-T3", touch=False, past=True))
