"""A policy from outside in the tofu tasks: what it is told, what it is shown, how its answers and its name reach the records,
and the slot's LeRobot policy with a stand-in for the network. No Newton, torch or LeRobot."""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spaceai_benchmark import lerobot_card, outside, protocol, signature, tasks
from spaceai_benchmark import policy as P
from spaceai_benchmark.runner import lerobot_policy, manifest, run_episode

SLOT = "test_outside:make"
IMAGES = {c: np.full((320, 320, 3), i, dtype=np.uint8) for i, c in enumerate(protocol.OBS_CAMERAS)}


def seen(t_s=3.0, limit_n=1.6, width_m=0.05):
    return P.Observation(t_s=t_s, jaw_width_m=width_m, images=IMAGES, touch=np.array([0.1, 0.2]), limit_n=limit_n)


class Mine:
    """Closes 1 mm a step; what it declares and answers is set by the test."""

    def __init__(self, episode, answer=None, **declares):
        self.episode, self.answer, self.shown = episode, answer, []
        vars(self).update(declares)

    def describe(self):
        return {"name": "mine", "weights_sha256": "a" * 64}

    def reset(self):
        self.shown = []

    def act(self, obs):
        self.shown.append(obs)
        return obs.jaw_width_m - 0.001 if self.answer is None else self.answer


class Batched(Mine):
    """The same, answering all episodes of a step in one batch: it is shown their observations there too."""

    @staticmethod
    def together(policies, observations):
        for p, obs in zip(policies, observations):
            p.batch = obs


def make(episode):
    return Mine(episode)


def slot(**more):
    return outside.OutsidePolicy(SLOT, Mine(None, **more))


def test_the_function_is_told_the_task_and_its_text():
    policy = outside.make(SLOT, "PG-T2")
    assert policy.inner.episode.task == "PG-T2" and policy.inner.episode.instruction.startswith("Pick up the tofu")
    assert policy.inner.episode.policy_hz == 30 and policy.name == "mine"
    assert set(outside.INSTRUCTIONS) == {"PG-T2", "PG-T3"}
    with pytest.raises(ValueError, match="module:function"):
        outside.make("test_outside:", "PG-T2")


def test_the_text_is_the_task_s_own_without_the_numbers():
    """The task declares its sentence with a place for the limits; a policy from outside reads them in its observation."""
    without = {"PG-T2": (("{object}", "tofu"), ("{limit} N", "the given limit")), "PG-T3": ((": {a}, {b} or {c} N", ""),)}
    for t in (tasks.PG_T2, tasks.PG_T3):
        said = t.contract.instruction
        for number, words in without[t.id]:
            assert said.count(number) == 1
            said = said.replace(number, words)
        assert outside.INSTRUCTIONS[t.id] == said
        assert f"at least {100 * t.hold_force.band[0]:.0f} % of that limit" in said


DECLARED = pytest.mark.parametrize("declares, sees", [
    ({}, {"images"}), ({"uses_cameras": False}, set()), ({"uses_touch": True, "reads_limit": True}, {"images", "touch", "limit"})])


@DECLARED
def test_it_is_shown_what_it_declares(declares, sees):
    policy = slot(**declares)
    policy.reset()
    assert policy.act(seen()).jaw_width_m == pytest.approx(0.049)
    obs = policy.inner.shown[0]
    assert (bool(obs.images), obs.touch is not None, obs.limit_n is not None) == ("images" in sees, "touch" in sees, "limit" in sees)
    assert obs.privileged is None and (obs.t_s, obs.jaw_width_m) == (3.0, 0.05)
    m = policy.manifest(code_commit="c" * 40)
    assert manifest.problems(m) == [] and m["track"] == ("touch" if "touch" in sees else "standard")
    assert m["reads_limit"] is ("limit" in sees) and ("rgb.front" in m["inputs"]) is ("images" in sees)


@DECLARED
def test_a_batch_is_shown_what_each_policy_declares_too(declares, sees):
    policies = [outside.OutsidePolicy(SLOT, Batched(None, **declares)) for _ in range(3)]
    P.together(policies, [dataclasses.replace(seen(width_m=0.05 + 0.001 * i), privileged={"mass_kg": 0.1}) for i in range(3)])
    for i, obs in enumerate(p.inner.batch for p in policies):
        assert (bool(obs.images), obs.touch is not None, obs.limit_n is not None) == ("images" in sees, "touch" in sees, "limit" in sees)
        assert obs.privileged is None and obs.jaw_width_m == 0.05 + 0.001 * i


def test_an_answer_is_one_width_or_a_chunk():
    assert slot(answer=P.Action(0.03)).act(seen()).jaw_width_m == 0.03
    assert slot(answer=[0.03, 0.02], horizon=2).act(seen()).jaw_width_m == [0.03, 0.02]
    for bad in (float("nan"), [[0.03]], "wide"):
        with pytest.raises((ValueError, TypeError)):
            slot(answer=bad).act(seen())


def test_its_checkpoint_hash_is_the_hash_of_what_it_says_of_itself():
    policy = slot(horizon=16)
    said = policy.inner.describe()
    assert policy.checkpoint_sha256 == signature.signature({"policy": said}) == policy.manifest(code_commit="c")["checkpoint_sha256"]
    assert policy.record() == {"outside": SLOT, "name": "mine", "checkpoint_sha256": policy.checkpoint_sha256, "describe": said}
    assert policy.manifest(code_commit="c")["chunk"] == {"predict": 16, "execute": 1}
    assert slot(horizon=16, runs=4).manifest(code_commit="c")["chunk"] == {"predict": 16, "execute": 1, "per_prediction": 4}
    with pytest.raises(ValueError, match="at most 16"):
        slot(horizon=17)


@pytest.mark.parametrize("said", [None, {}, {"name": "a b"}, {"name": "../up"}])
def test_it_needs_a_name(said):
    inner = Mine(None)
    inner.describe = lambda: said
    with pytest.raises(ValueError, match="name"):
        outside.OutsidePolicy(SLOT, inner)


@pytest.mark.parametrize("extra, word", [
    ((), "--frozen-row"), (("--policy", "nothing"), "neither one of")])
def test_the_runner_takes_it_on_frozen_rows_only(tmp_path, capsys, extra, word):
    with pytest.raises(SystemExit):
        run_episode.main(["--card", "c.toml", "--mesh", "m.npz", "--out", str(tmp_path / "o"), "--policy", SLOT, "--limits", "l.json",
                          "--cameras", *extra])
    assert word in capsys.readouterr().err and not (tmp_path / "o").exists()


def test_the_document_gives_the_range_and_the_sentence_of_every_task():
    text = (Path(__file__).resolve().parents[1] / "docs" / "your_policy.md").read_text(encoding="utf-8")
    lo, hi = protocol.JAW_WIDTH_RANGE_M
    assert f"{lo:g} to {hi:g}, at most {protocol.JAW_SPEED_CAP_M_PER_S:g} m/s" in text
    for task, said in outside.INSTRUCTIONS.items():
        assert f"| {task} | {said} |" in text


class Network:
    """Predicts 16 widths, each 1 mm under the one before."""

    sha256, train_seed, horizon, batch = "b" * 64, 0, 16, 30

    def __init__(self, state_size, n_action_steps=8):
        self.state_size, self.asked, self.config = state_size, [], SimpleNamespace(type="smolvla", n_action_steps=n_action_steps)

    def predict(self, asks):
        self.asked.append(asks)
        return [ask.state[0] - 1e-3 * np.arange(1, 17)[:, None] for ask in asks]


def episode(task):
    return outside.Episode(task, outside.INSTRUCTIONS[task])


@pytest.mark.parametrize("task, columns, touch", [("PG-T2", 3, False), ("PG-T2", 5, True), ("PG-T3", 5, False), ("PG-T3", 7, True)])
def test_a_checkpoint_gets_the_state_columns_it_was_trained_on(task, columns, touch):
    network = Network(columns)
    policy = outside.OutsidePolicy("m:f", lerobot_policy.LeRobotPolicy(network, episode(task), "tuned"))
    limits = [1.0, 2.5, 3.4] if task == "PG-T3" else 2.5
    policy.reset()
    widths = policy.act(seen(limit_n=limits)).jaw_width_m
    assert len(widths) == 8 and widths[0] == pytest.approx(0.049)
    ask = network.asked[0][0]
    want = [0.05, 3.0, *np.atleast_1d(limits), *([0.1, 0.2] if touch else [])]
    assert ask.state.tolist() == np.asarray(want, dtype=np.float32).tolist() and ask.images is IMAGES
    m = policy.manifest(code_commit="c")
    assert manifest.problems(m) == [] and m["track"] == ("touch" if touch else "standard")
    assert m["chunk"] == {"predict": 16, "execute": 1, "per_prediction": 8}
    assert policy.record()["latency_ms"] and policy.record()["describe"]["checkpoint_sha256"] == "b" * 64


def test_a_checkpoint_of_another_task_is_refused():
    with pytest.raises(ValueError, match="takes 19 state columns; PG-T2 has 3, and 5 with touch"):
        lerobot_policy.LeRobotPolicy(Network(19), episode("PG-T2"))


@pytest.mark.parametrize("runs, predicts", [(1, 20), (8, 3), (16, 2)])
def test_a_checkpoint_answers_its_n_action_steps_from_one_prediction(runs, predicts):
    network = Network(5, runs)
    policy = outside.OutsidePolicy("m:f", lerobot_policy.LeRobotPolicy(network, episode("PG-T2")))
    policy.reset()
    first = [policy.act(seen(t_s=3.0 + step / 30, limit_n=2.5)).jaw_width_m[0] for step in range(20)]
    assert first == pytest.approx([0.049 - 1e-3 * (step % runs) for step in range(20)])
    assert len(network.asked) == len(policy.record()["latency_ms"]) == predicts and policy.record()["describe"]["n_action_steps"] == runs
    assert policy.manifest(code_commit="c")["chunk"] == {"predict": 16, "execute": 1, **({"per_prediction": runs} if runs > 1 else {})}


def test_a_new_episode_starts_with_a_new_prediction():
    network = Network(5)
    policy = lerobot_policy.LeRobotPolicy(network, episode("PG-T2"))
    policy.act(seen(limit_n=2.5))
    policy.reset()
    assert policy.act(seen(limit_n=2.5))[0] == pytest.approx(0.049) and len(network.asked) == 2


@pytest.mark.parametrize("runs", [0, 17])
def test_a_checkpoint_that_runs_more_than_it_predicts_is_refused(runs):
    with pytest.raises(ValueError, match=f"runs {runs} steps of a prediction of 16"):
        lerobot_policy.LeRobotPolicy(Network(5, runs), episode("PG-T2"))


def test_episodes_at_the_same_step_are_asked_in_one_batch():
    network = Network(5, 1)
    policies = [outside.OutsidePolicy("m:f", lerobot_policy.LeRobotPolicy(network, episode("PG-T2"))) for _ in range(3)]
    for step in range(2):
        observations = [seen(t_s=3.0 + step / 30, width_m=0.05 + 0.001 * i) for i in range(3)]
        P.together(policies, observations)
        said = [p.act(obs).jaw_width_m[0] for p, obs in zip(policies, observations)]
        assert said == pytest.approx([0.049, 0.050, 0.051])
    assert [len(asks) for asks in network.asked] == [3, 3]
    assert {ask.seed for asks in network.asked for ask in asks} == {protocol.DP_SAMPLE_SEED}


@pytest.mark.parametrize("chunk, answers", [({"predict": 16, "execute": 1}, 1), ({"predict": 16, "execute": 1, "per_prediction": 8}, 8)])
def test_the_model_card_reads_from_the_runs_how_many_steps_a_prediction_answers(tmp_path, chunk, answers):
    m = {"checkpoint_sha256": "c" * 64, "chunk": chunk, "code_commit": "d" * 40, "track": "touch", "reads_limit": True}
    run = {"status": "finished", "manifest": m, "device": {"gpu": "a GPU"},
           "prototype": {"policy_args": {"describe": {"checkpoint_sha256": "b" * 64}, "latency_ms": [90.0]}}}
    (tmp_path / "runs/pg-t2-train-000").mkdir(parents=True)
    (tmp_path / "runs/pg-t2-train-000/run.json").write_text(json.dumps(run), encoding="utf-8")
    ran = lerobot_card.ran(tmp_path, "b" * 64)
    assert (ran["execute"], ran["per_prediction"]) == (1, answers)
