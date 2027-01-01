"""The DP policy wrapper on the CPU with a tiny random checkpoint: inputs, determinism, record and manifest."""

import copy
import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")

from spaceai_benchmark import protocol  # noqa: E402
from spaceai_benchmark.dp import frames, side  # noqa: E402
from spaceai_benchmark.dp import policy as dp  # noqa: E402
from spaceai_benchmark.policy import Observation, together  # noqa: E402
from spaceai_benchmark.runner import manifest  # noqa: E402
from spaceai_benchmark.runner.episode import chunk_commands, policy_args  # noqa: E402

from dp_tiny import STATE_HI, STATE_LO, make_checkpoint, stats  # noqa: E402


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    root = tmp_path_factory.mktemp("ckpt")
    return {"touch": make_checkpoint(root / "touch", state_dim=5),
            "vision": make_checkpoint(root / "vision", state_dim=3)}


def observations(n=4, touch=True, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        p = 90 + i
        imgs = {c: rng.integers(0, 256, (*frames.SOURCE_HW, 3), dtype=np.uint8) for c in frames.CAMERAS}
        out.append(Observation(t_s=frames.step_time_s(p), jaw_width_m=0.048 - 1e-3 * i, images=imgs,
                               touch=np.array([0.08 * i, 0.0]) if touch else None, limit_n=1.7))
    return out


def test_the_state_size_says_which_baseline_and_track(ckpts):
    t, v = dp.DiffusionJawPolicy(ckpts["touch"], "cpu"), dp.DiffusionJawPolicy(ckpts["vision"], "cpu")
    assert (t.name, t.uses_touch, manifest.track_of(t)) == ("dp-touch", True, "touch")
    assert (v.name, v.uses_touch, manifest.track_of(v)) == ("dp-vision", False, "standard")
    assert (t.horizon, t.n_obs_steps, t.n_action_steps) == (16, 2, protocol.CHUNK_EXECUTE)


GRADES = [0.8, 1.6, 2.9]


def of_task(root, task, touch, past=False):
    names = frames.state_names(task, touch, past)
    return make_checkpoint(root / f"{task}-{touch}-{past}", state_dim=len(names), inputs={"schema": side.JAWS, "state_names": names})


@pytest.mark.parametrize("touch", (False, True))
def test_a_checkpoint_of_pg_t3_reads_its_three_limits(tmp_path, touch):
    p = dp.DiffusionJawPolicy(of_task(tmp_path, "PG-T3", touch), "cpu")
    assert (p.task, p.name, p.uses_touch) == ("PG-T3", "dp-touch" if touch else "dp-vision", touch)
    obs = observations(1)[0]
    three = Observation(obs.t_s, obs.jaw_width_m, obs.images, obs.touch, GRADES)
    assert p.inputs(three)[1].tolist() == pytest.approx([obs.jaw_width_m, obs.t_s, *GRADES, *(obs.touch if touch else ())])
    assert 0.0 <= p.act(three).jaw_width_m <= 0.06
    with pytest.raises(ValueError, match="three given limits"):
        p.act(obs)


def test_five_state_columns_are_two_policies_and_the_side_file_says_which(ckpts, tmp_path):
    t2, t3 = of_task(tmp_path, "PG-T2", True), of_task(tmp_path, "PG-T3", False)
    assert [dp.reads(d, 5) for d in (ckpts["touch"], t2, t3)] == [("PG-T2", True, False), ("PG-T2", True, False), ("PG-T3", False, False)]
    assert dp.reads(ckpts["vision"], 3) == ("PG-T2", False, False) and dp.reads(tmp_path, 7) == ("PG-T3", True, False)
    for folder, size in ((ckpts["touch"], 4), (t3, 7)):
        with pytest.raises(ValueError, match="neither"):
            dp.reads(folder, size)


def test_the_inputs_are_the_datasets_and_the_preprocessor_applies_the_saved_statistics(ckpts):
    p = dp.DiffusionJawPolicy(ckpts["touch"], "cpu")
    obs = observations(1)[0]
    images96, state = p.inputs(obs)
    want_imgs, want_state = frames.policy_inputs(obs.images, obs.jaw_width_m, obs.t_s, obs.limit_n, obs.touch)
    assert all(np.array_equal(images96[c], want_imgs[c]) for c in frames.CAMERAS)
    assert np.array_equal(state, want_state)
    out = p._loaded.pre(dp.raw_batch(images96, state))
    s = stats(5)
    key = dp.IMAGE_KEYS["rgb.front"]
    img = torch.from_numpy(want_imgs["rgb.front"]).permute(2, 0, 1).float() / 255.0
    expect = (img - torch.from_numpy(s[key]["mean"])) / torch.from_numpy(s[key]["std"])
    assert torch.allclose(out[key][0], expect, atol=1e-6)
    lo, hi = torch.from_numpy(STATE_LO[:5]), torch.from_numpy(STATE_HI[:5])
    assert torch.allclose(out[dp.STATE_KEY][0], (torch.from_numpy(state) - lo) / (hi - lo) * 2 - 1, atol=1e-6)


def test_act_gives_one_finite_width_and_asks_for_a_new_sample_every_call(ckpts, monkeypatch):
    p = dp.DiffusionJawPolicy(ckpts["touch"], "cpu")
    calls = []
    inner = p._loaded.policy.diffusion.conditional_sample
    monkeypatch.setattr(p._loaded.policy.diffusion, "conditional_sample",
                        lambda *a, **k: calls.append(1) or inner(*a, **k))
    p.reset()
    widths = [p.act(o).jaw_width_m for o in observations(4)]
    assert all(isinstance(w, float) and np.isfinite(w) for w in widths)
    assert len(calls) == 4 and p.samples == 4 and len(p.latency_ms) == 4
    assert chunk_commands(widths[0], protocol.CHUNK_EXECUTE) == [widths[0]]


def test_the_same_observations_after_reset_give_the_same_widths(ckpts):
    p = dp.DiffusionJawPolicy(ckpts["touch"], "cpu")
    obs = observations(4)
    p.reset()
    a = [p.act(o).jaw_width_m for o in obs]
    p.reset()
    b = [p.act(o).jaw_width_m for o in obs]
    assert a == b


def test_the_first_call_fills_the_history_with_the_first_observation(ckpts):
    p = dp.DiffusionJawPolicy(ckpts["vision"], "cpu", warm_up=False)
    obs = observations(1, touch=False)[0]
    p.act(obs)
    q = [state for state, _ in p._seen]
    assert len(q) == protocol.DP_N_OBS_STEPS and torch.equal(q[0], q[1])


def test_record_is_plain_json_and_goes_into_run_json(ckpts):
    p = dp.DiffusionJawPolicy(ckpts["vision"], "cpu")
    p.reset()
    for o in observations(2, touch=False):
        p.act(o)
    rec = json.loads(json.dumps(policy_args(p)))
    assert rec["name"] == "dp-vision" and rec["checkpoint_sha256"] == p.checkpoint_sha256 and rec["train_seed"] == 0
    assert len(rec["latency_ms"]) == 2 and rec["samples"] == 2 and rec["num_inference_steps"] == 5
    assert rec["sample_seed"] == protocol.DP_SAMPLE_SEED and rec["cudnn_deterministic"] is True


def test_a_sampler_is_another_policy_with_the_same_weights(ckpts):
    trained, fast = (dp.DiffusionJawPolicy(ckpts["touch"], "cpu", sampler=s) for s in (None, "DDIM-2"))
    a, b = (json.loads(json.dumps(policy_args(p))) for p in (trained, fast))
    differs = {k for k in a if a[k] != b[k] and not k.startswith("latency")}
    assert differs == {"checkpoint_sha256", "noise_scheduler", "num_inference_steps"}
    assert (b["noise_scheduler"], b["num_inference_steps"], a["num_inference_steps"]) == ("DDIM", 2, 5)
    obs = observations(3)
    widths = [[p.act(o).jaw_width_m for o in obs] for p in (trained, fast)]
    assert np.isfinite(widths[1]).all() and widths[0] != widths[1]
    # The sampler it was trained with, named, is the checkpoint itself.
    assert dp.DiffusionJawPolicy(ckpts["touch"], "cpu", warm_up=False, sampler="DDPM-5").checkpoint_sha256 == \
        trained.checkpoint_sha256 == dp.checkpoint_sha256(ckpts["touch"]) == dp.policy_sha256(ckpts["touch"], "DDPM-5")
    assert dp.policy_sha256(ckpts["touch"], "DDIM-2") == fast.checkpoint_sha256
    for text in ("DDIM", "DDIM-0", "DDIM-6", "Euler-2"):
        with pytest.raises(ValueError, match="sampler"):
            dp.DiffusionJawPolicy(ckpts["touch"], "cpu", warm_up=False, sampler=text)


@pytest.mark.parametrize("sampler", [None, "DDIM-2"])
def test_the_widths_are_the_ones_lerobots_own_loop_gives(ckpts, sampler):
    p = dp.DiffusionJawPolicy(ckpts["touch"], "cpu", sampler=sampler)
    obs, lerobot = observations(4), p._loaded.policy
    lerobot.reset()
    torch.manual_seed(p.SAMPLE_SEED)
    with torch.inference_mode():
        want = [float(p._loaded.post(lerobot.select_action(p._loaded.pre(dp.raw_batch(*p.inputs(o)))))) for o in obs]
    p.reset()
    # LeRobot asks for one row at a time, which rounds differently.
    assert np.allclose([p.act(o).jaw_width_m for o in obs], want, rtol=0, atol=1e-7)


@pytest.mark.parametrize("sampler", [None, "DDIM-2"])
def test_episodes_side_by_side_get_the_actions_each_gets_alone(ckpts, sampler, monkeypatch):
    monkeypatch.setattr(dp.DiffusionJawPolicy, "BATCH", 4)
    one = dp.DiffusionJawPolicy(ckpts["touch"], "cpu", sampler=sampler)
    seen = [observations(4, seed=s) for s in range(5)]
    alone = []
    for r, obs in enumerate(seen):
        one.reset()
        one.place = r % 4
        alone.append([one.act(o).jaw_width_m for o in obs])

    def beside(rows, first=(0, 0, 0, 0, 0)):
        """The widths of `rows` asked together; row r is asked from its call `first[r]` on."""
        policies = {r: copy.copy(one) for r in rows}
        for r, p in policies.items():
            p.reset()
            p.place = r % 4
        out = {r: [] for r in rows}
        for i in range(4):
            live = [r for r in rows if i >= first[r]]
            together([policies[r] for r in live], [seen[r][i - first[r]] for r in live])
            for r in live:
                out[r].append(policies[r].act(seen[r][i - first[r]]).jaw_width_m)
        return out, policies

    # To the bit, in any company and order. Rows 0 and 4 share a place, so they go in two batches.
    out, policies = beside([0, 1, 2], first=(0, 0, 1, 0, 0))
    assert [out[0], out[1], out[2]] == [alone[0], alone[1], alone[2][:3]]
    assert [policies[r].samples for r in range(3)] == [4, 4, 3] and policies[2].record()["batch"] == 4
    assert beside([4, 2, 0, 3, 1])[0] == dict(enumerate(alone)) and beside([3])[0][3] == alone[3]


def test_an_action_prepared_for_another_time_is_refused(ckpts):
    p = dp.DiffusionJawPolicy(ckpts["touch"], "cpu", warm_up=False)
    a, b = observations(2)
    together([p], [a])
    with pytest.raises(RuntimeError, match="was asked at"):
        p.act(b)
    other = dp.DiffusionJawPolicy(ckpts["touch"], "cpu", warm_up=False)
    with pytest.raises(ValueError, match="one checkpoint"):
        together([p, other], [a, a])


def test_the_learned_manifest_is_valid_and_only_dp_touch_reads_touch(ckpts):
    for kind, track in (("touch", "touch"), ("vision", "standard")):
        p = dp.DiffusionJawPolicy(ckpts[kind], "cpu", warm_up=False)
        m = manifest.check(manifest.learned(p, code_commit="c" * 40))
        assert m["track"] == track and m["reads_limit"] is True and m["seed"] == 0
        assert m["chunk"] == {"predict": 16, "execute": protocol.CHUNK_EXECUTE}
        assert (manifest.TOUCH_INPUT in m["inputs"]) == (kind == "touch")
        assert {"rgb.front", "rgb.wrist", "limit_n", "sim_time_s", "robot.gripper_width_m"} <= set(m["inputs"])
        assert m["checkpoint_sha256"] == p.checkpoint_sha256 and m["normalization"]["visual"] == "mean_std"


def test_the_checkpoint_hash_sees_every_byte_and_not_the_folder(ckpts, tmp_path):
    src = ckpts["vision"]
    h = dp.checkpoint_sha256(src)
    copy = tmp_path / "copy"
    copy.mkdir()
    for f in sorted(src.iterdir(), reverse=True):  # written in another order, under another name
        shutil.copy(f, copy / f.name)
    assert dp.checkpoint_sha256(copy) == h
    cfg = copy / "train_config.json"
    cfg.write_bytes(cfg.read_bytes()[:-1] + b" ")
    assert dp.checkpoint_sha256(copy) != h


def test_observations_it_cannot_read_are_refused_with_the_reason(ckpts):
    p = dp.DiffusionJawPolicy(ckpts["touch"], "cpu", warm_up=False)
    obs = observations(1)[0]
    with pytest.raises(ValueError, match="touch track"):
        p.act(Observation(obs.t_s, obs.jaw_width_m, obs.images, None, obs.limit_n))
    with pytest.raises(ValueError, match="--cameras"):
        p.act(Observation(obs.t_s, obs.jaw_width_m, {}, obs.touch, obs.limit_n))
    with pytest.raises(ValueError, match="one given limit"):
        p.act(Observation(obs.t_s, obs.jaw_width_m, obs.images, obs.touch, [0.8, 1.6, 2.9]))


@pytest.mark.parametrize("touch", (False, True))
def test_a_model_with_the_past_reads_what_it_was_given_earlier_in_the_episode(tmp_path, touch):
    p = dp.DiffusionJawPolicy(of_task(tmp_path, "PG-T2", touch, past=True), "cpu")
    obs = observations(12, touch=touch)
    rows = np.stack([p.inputs(o)[1] for o in obs])
    want = frames.with_past(rows, touch)
    for _ in range(2):      # the second episode knows nothing of the first
        p.reset()
        assert np.array_equal(np.stack([p.seen(o)[1] for o in obs]), want)
    two = [copy.copy(p) for _ in range(2)]
    for q in two:
        q.reset()
    assert all(np.array_equal(q.seen(o)[1], w) for o, w in zip(obs, want) for q in two)
    assert policy_args(p)["past_steps"] == list(frames.PAST_STEPS)


def test_a_policy_may_run_several_steps_of_a_prediction_and_still_sees_every_step(ckpts):
    obs = observations(9)
    one, four = (dp.DiffusionJawPolicy(ckpts["touch"], "cpu", runs=n) for n in (1, 4))
    a, b = [one.act(o).jaw_width_m for o in obs], [four.act(o).jaw_width_m for o in obs]
    assert a[0] == b[0] and a[1:] != b[1:] and (one.samples, four.samples) == (9, 3) and len(four._rows) == 9
    assert one.checkpoint_sha256 != four.checkpoint_sha256 == dp.policy_sha256(ckpts["touch"], runs=4) and policy_args(four)["runs"] == 4
    said = [manifest.check(manifest.learned(p, code_commit="c" * 40))["chunk"] for p in (one, four)]
    assert said == [{"predict": 16, "execute": 1}, {"predict": 16, "execute": 1, "per_prediction": 4}]
    late = dp.DiffusionJawPolicy(ckpts["touch"], "cpu", runs=4)
    for o in obs[:4]:
        late.act(o)
    fresh = [state for state, _ in late._seen]
    assert torch.equal(fresh[0], late._loaded.pre(dp.raw_batch(*late.inputs(obs[2])))[dp.STATE_KEY][0])
    for n in (0, 16):
        with pytest.raises(ValueError, match="cannot run"):
            dp.DiffusionJawPolicy(ckpts["touch"], "cpu", runs=n)
