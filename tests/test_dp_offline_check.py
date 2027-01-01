"""The checks before the DP evaluation (offline_check.py) on fake demonstrations: the slope fit, the pass rule, the
spread, the history pairs against the runtime history, and the input path against a converted dataset."""

import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest

from spaceai_benchmark import protocol
from spaceai_benchmark.dp import frames
from spaceai_benchmark.dp import offline_check as oc

from dp_fakes import make_run

SUB = protocol.SUBSTEPS_PER_POLICY_STEP
K_TRUE = 2.0                      # N/mm
CONTACT_SUB = 200                 # force starts rising here
PHASES = ("descend", "close", "lift", "release")
STEP_PHASE = [0] * 4 + [1] * 11 + [2] * 5 + [3] * 4   # 24 policy steps, the policy from step 4

needs_lerobot = pytest.mark.skipif(not all(importlib.util.find_spec(m) for m in ("lerobot", "torch")),
                                   reason="needs lerobot and torch (the dp extra)")


def demo(root, seed, k=K_TRUE):
    """A fake run (24 steps, policy from step 4, limit 1.5 N) with phases and a jaw force linear in the width."""
    d = make_run(root, seed)
    with np.load(d / "fields.npz") as f:
        fields = dict(f)
    w = fields["width_planned_m"]
    force = np.zeros((len(w), 2))
    force[CONTACT_SUB:, 0] = k * (w[CONTACT_SUB] - w[CONTACT_SUB:]) * 1e3
    force[:, 1] = 0.5 * force[:, 0]
    fields.update({"force.jaw_normal_substeps_n": force, "phase_names": np.array(PHASES),
                   "phase_index": np.repeat(np.array(STEP_PHASE, np.int8), SUB)})
    np.savez_compressed(d / "fields.npz", **fields)
    return d


def test_the_slope_is_the_loading_of_the_slow_close_and_the_window_ends_before_the_release(tmp_path):
    a = oc.run_arrays(demo(tmp_path, 0))
    assert oc.force_slope(a) == pytest.approx(K_TRUE, rel=1e-9)
    # 0.1 N is passed 0.05 mm (5 substeps) after substep 200, in step 10; the release starts at step 20.
    assert oc.contact_window(a, oc.step_phases(a)) == list(range(10, 20))
    a["force_n"][:] = 0.0
    assert oc.force_slope(a) is None and oc.contact_window(a, oc.step_phases(a)) == []


def test_the_pass_rule_and_the_spread_are_in_force_against_the_servo_margin(tmp_path, monkeypatch):
    d = demo(tmp_path, 0)
    cmd = oc.run_arrays(d)["width_cmd_m"]
    offset = {"mm": 0.0}

    def fake_predict(policy, images96, states, pairs, batch=oc.BATCH):
        steps = pairs[:, 1] + 4
        if len(pairs) == oc.DRAWS and (pairs == pairs[0]).all():
            return cmd[steps * SUB] + np.linspace(-1, 1, oc.DRAWS) * 1e-4
        return cmd[steps * SUB] - offset["mm"] * 1e-3

    monkeypatch.setattr(oc, "predict", fake_predict)
    monkeypatch.setattr(oc, "observations", lambda policy, run_dir, a: (None, np.zeros((a["n_policy"] - 4, 5))))
    margin = 0.3 * 1.5
    offset["mm"] = 0.1                  # 0.2 N of extra squeeze < 0.45 N
    r = oc.one_step(None, d)
    assert r["k_n_per_mm"] == pytest.approx(K_TRUE) and r["margin_n"] == pytest.approx(margin)
    assert r["closing_force_max_n"] == pytest.approx(0.2) and r["pass"] is True
    assert r["by_phase"]["close"] == {"steps": 11, "median_mm": pytest.approx(0.1), "p95_mm": pytest.approx(0.1)}
    sd = float(np.std(np.linspace(-1, 1, oc.DRAWS) * 0.1, ddof=1))
    assert [s["step"] for s in r["spread"]] == [10, 12, 14, 17, 19]
    assert r["spread"][0]["std_mm"] == pytest.approx(sd) and r["spread"][0]["of_margin"] == pytest.approx(
        K_TRUE * sd / margin)
    offset["mm"] = 0.3                  # 0.6 N > 0.45 N
    assert oc.one_step(None, d)["pass"] is False
    offset["mm"] = -0.5                 # wider than the demonstration: no extra squeeze
    r = oc.one_step(None, d)
    assert r["closing_force_max_n"] == 0.0 and r["pass"] is True
    s = oc.summary([r, {**r, "pass": False}, {**r, "pass": None, "k_n_per_mm": None, "run": "x"}])
    assert (s["holdout_runs"], s["rated"], s["passed"], s["pass_rate"], s["no_slope"]) == (3, 2, 1, 0.5, ["x"])


def side(*runs):
    """A dataset's side file with these (run, seed) episodes."""
    return {"episodes": [{"run": r, "seed": s} for r, s in runs]}


def test_holdout_runs_are_the_accepted_runs_the_dataset_does_not_hold_whatever_kept_json_says_now(tmp_path):
    verdicts = [{"run": f"demo-{s:05d}", "seed": s, "accepted": s % 3 != 0} for s in range(12)]
    verdicts.append({"run": "demo-00004-again", "seed": 4, "accepted": True})
    (tmp_path / "kept.json").write_text(json.dumps({"kept": ["demo-00001"], "verdicts": verdicts[::-1]}))
    src = side(("demo-00001", 1), ("demo-00002", 2), ("demo-00004", 4))   # 2 and 4 are not kept any more
    assert [p.name for p in oc.holdout_runs(tmp_path, src)] == ["demo-00005", "demo-00007", "demo-00008",
                                                                 "demo-00010", "demo-00011"]
    assert [p.name for p in oc.holdout_runs(tmp_path, src, 2)] == ["demo-00005", "demo-00007"]


def test_a_given_holdout_run_the_policy_trained_on_is_refused(tmp_path):
    a, b = make_run(tmp_path, 1), make_run(tmp_path, 2)
    assert oc.check_holdout([b], side(("demo-00001", 1))) == [b]
    for src in (side(("demo-00002", 2)), side(("made-before", 2)), side(("demo-00002", None))):
        with pytest.raises(oc.CheckError, match="demo-00002"):
            oc.check_holdout([a, b], src)


def test_the_dataset_must_be_the_one_of_the_training_record(tmp_path):
    ckpt = tmp_path / "train" / "dp-touch-s0" / "checkpoints" / "100000" / "pretrained_model"
    ckpt.mkdir(parents=True)
    for name in ("a", "b"):
        (tmp_path / name / "meta").mkdir(parents=True)
        (tmp_path / name / "meta" / "spaceai_source.json").write_text(name)
    (ckpt.parents[1] / "last").symlink_to(ckpt.parent)
    last = ckpt.parents[1] / "last" / "pretrained_model"
    assert oc.check_dataset(last, tmp_path / "a") is False   # no record
    (tmp_path / "train" / "dp-touch-s0.train.json").write_text(json.dumps({
        "dataset_source_sha256": frames.file_sha256(tmp_path / "a" / "meta" / "spaceai_source.json")}))
    assert oc.check_dataset(last, tmp_path / "a") is True
    with pytest.raises(oc.CheckError, match="another dataset"):
        oc.check_dataset(last, tmp_path / "b")


def test_every_item_that_does_not_pass_shows_in_the_exit_code():
    def run(ok, *of_margin):
        return {"run": "r", "pass": ok, "k_n_per_mm": 1.0, "spread": [{"of_margin": v} for v in of_margin]}

    def code(path_ok, *results):
        return oc.exit_code({"input_path": {"ok": path_ok}, "summary": oc.summary(list(results))})

    assert code(True, run(True, 0.2, 0.9)) == 0
    assert code(False, run(True, 0.2)) == 1
    assert code(True, run(True, 0.2), run(False, 0.2)) == 4
    assert code(True, run(True, 0.2), run(True, 0.2, 1.0)) == 8
    assert code(False, run(False, 3.0)) == 13
    assert code(True) == 12 and code(True, {**run(None), "k_n_per_mm": None}) == 12   # nothing was measured


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("lerobot")
    from dp_tiny import make_checkpoint

    from spaceai_benchmark.dp import convert

    root = tmp_path_factory.mktemp("offline")
    runs = [demo(root / "demos" / "runs", s) for s in range(3)]
    verdicts = [{"run": r.name, "seed": s, "accepted": True} for s, r in enumerate(runs)]
    (root / "demos" / "kept.json").write_text(json.dumps({"kept": [runs[0].name, runs[1].name], "complete": False,
                                                          "seeds_read": [0, 1], "verdicts": verdicts}))
    convert.convert(root / "demos" / "kept.json", root / "demos" / "runs", root / "data", allow_incomplete=True,
                    workers=1, log=None)
    return {"root": root, "runs": runs, "touch": make_checkpoint(root / "ckpt-touch", state_dim=5),
            "vision": make_checkpoint(root / "ckpt-vision", state_dim=3)}


@needs_lerobot
def test_history_pairs_are_the_history_the_policy_keeps_at_run_time(tiny, monkeypatch):
    import torch

    from spaceai_benchmark.dp import policy as dp

    p = dp.DiffusionJawPolicy(tiny["touch"], "cpu", warm_up=False)
    a = oc.run_arrays(tiny["runs"][0])
    images96, states = oc.observations(p, tiny["runs"][0], a)
    pre = p._loaded.pre(oc.raw_history_batch(images96, states, oc.history_pairs(3)))
    monkeypatch.setattr(p, "inputs", lambda obs: ({c: images96[c][obs.t_s] for c in images96}, states[obs.t_s]))
    for i in range(3):
        p.act(SimpleNamespace(t_s=i))
        state, cams = (torch.stack(list(x)) for x in zip(*p._seen))
        assert torch.equal(state, pre[dp.STATE_KEY][i])
        assert torch.equal(cams, torch.stack([pre[k][i] for k in p._loaded.config.image_features], dim=-4))
    w = oc.predict(p, images96, states, oc.history_pairs(len(states)), batch=7)
    assert w.shape == (20,) and np.isfinite(w).all()
    assert np.array_equal(w, oc.predict(p, images96, states, oc.history_pairs(len(states)), batch=7))


@needs_lerobot
@pytest.mark.parametrize("kind", ["touch", "vision"])
def test_the_input_path_matches_the_dataset_and_refuses_a_run_of_another_length(tiny, kind):
    from spaceai_benchmark.dp import policy as dp

    p = dp.DiffusionJawPolicy(tiny[kind], "cpu", warm_up=False)
    ds = tiny["root"] / "data" / f"pgt2_b6_{kind}"
    r = oc.input_path(p, ds, tiny["runs"][1], 1)
    assert r["ok"] and (r["frames"], r["frames_differing"]) == (20, 0)
    with pytest.raises(oc.CheckError, match="20 frames"):
        oc.input_path(p, ds, _shorter(tiny["runs"][1]), 1)


def _shorter(run):
    """A copy of a run that claims one policy step less."""
    import shutil

    d = run.parent / (run.name + "-short")
    if not d.exists():
        shutil.copytree(run, d)
        j = json.loads((d / "run.json").read_text())
        j["prototype"]["policy_steps"] -= 1
        (d / "run.json").write_text(json.dumps(j))
    return d


@needs_lerobot
def test_a_changed_run_after_the_conversion_differs_on_the_input_path(tiny, tmp_path):
    import shutil

    from spaceai_benchmark.dp import policy as dp

    run = tmp_path / tiny["runs"][0].name
    shutil.copytree(tiny["runs"][0], run)
    with np.load(run / "fields.npz") as f:
        fields = dict(f)
    fields["width_planned_m"][7 * SUB - 1] += 1e-4   # the width the policy sees at step 7 (frame 3)
    np.savez_compressed(run / "fields.npz", **fields)
    r = oc.input_path(dp.DiffusionJawPolicy(tiny["touch"], "cpu", warm_up=False),
                      tiny["root"] / "data" / "pgt2_b6_touch", run, 0)
    assert not r["ok"] and r["first_differing"] == [3, 4] and r["image_frames_differing"] == 0


@needs_lerobot
def test_main_writes_the_report_of_both_items_for_the_holdout_run(tiny, tmp_path):
    out = tmp_path / "touch.json"
    rc = oc.main(["--checkpoint", str(tiny["touch"]), "--dataset", str(tiny["root"] / "data" / "pgt2_b6_touch"),
                  "--demos", str(tiny["root"] / "demos"), "--device", "cpu", "--out", str(out)])
    rep = json.loads(out.read_text())
    assert rc == oc.exit_code(rep) and not rc & 1 and rep["policy"] == "dp-touch" and rep["input_path"]["ok"]
    assert [r["run"] for r in rep["holdout"]] == ["demo-00002"]
    assert rep["holdout"][0]["k_n_per_mm"] == pytest.approx(K_TRUE) and len(rep["holdout"][0]["spread"]) == 5
    kept = tiny["root"] / "demos" / "kept.json"
    was = kept.read_text()
    kept.write_text(json.dumps({**json.loads(was), "kept": [tiny["runs"][0].name]}))   # one kept run less, same dataset
    ask = ["--checkpoint", str(tiny["touch"]), "--dataset", str(tiny["root"] / "data" / "pgt2_b6_touch"), "--demos",
           str(tiny["root"] / "demos"), "--device", "cpu", "--out", str(out)]
    oc.main(ask)
    kept.write_text(was)
    assert [r["run"] for r in json.loads(out.read_text())["holdout"]] == ["demo-00002"]
    assert oc.main([*ask, "--holdout", str(tiny["runs"][1])]) == 2
    assert oc.main(["--checkpoint", str(tiny["vision"]), "--dataset", str(tiny["root"] / "data" / "pgt2_b6_touch"),
                    "--demos", str(tiny["root"] / "demos"), "--device", "cpu"]) == 2
