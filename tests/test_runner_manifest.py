"""CPU tests of the run manifest, the limit given to the policy and the chunk rule."""

import copy
import json

import numpy as np
import pytest

from spaceai_benchmark import limits, protocol
from spaceai_benchmark.policy import Action, FixedWidth, Observation, Policy, TwoSpeedClose
from spaceai_benchmark.runner import manifest, n21
from spaceai_benchmark.runner.episode import PolicyError, chunk_commands, next_commands
from spaceai_benchmark.runner.run_episode import given_limit
from test_limits import b3, write


class _Oracle(Policy):
    privileged = True
    reads_limit = True


def _valid():
    return manifest.builtin(FixedWidth(0.015), code_commit="abc123")


def test_builtin_manifests_declare_track_inputs_and_limit_reading():
    m = _valid()
    assert manifest.problems(m) == []
    assert (m["track"], m["reads_limit"], m["chunk"]) == ("standard", False, {"predict": 1, "execute": 1})
    assert protocol.OBS_LIMIT_KEY not in m["inputs"]
    t = TwoSpeedClose(0.0184, 0.4, 0.005, 30)
    t.reads_limit = True
    mt = manifest.builtin(t, code_commit="abc123")
    assert (mt["track"], mt["reads_limit"]) == ("touch", True)
    assert {"touch.jaw_force_n", "limit_n"} <= set(mt["inputs"]) and manifest.problems(mt) == []
    mp = manifest.builtin(_Oracle(), code_commit="abc123")
    assert mp["track"] == "privileged" and "force.jaw_normal_n" in mp["inputs"] and manifest.problems(mp) == []
    # The scripted policy's checkpoint is its class and parameters, so another width is another checkpoint.
    assert manifest.builtin(FixedWidth(0.016), code_commit="abc123")["checkpoint_sha256"] != m["checkpoint_sha256"]


@pytest.mark.parametrize(("change", "word"), [
    (lambda m: m.pop("reads_limit"), "missing reads_limit"),
    (lambda m: m.update(extra=1), "unknown key extra"),
    (lambda m: m.update(track="oracle"), "track must be one of"),
    (lambda m: m["inputs"].append("force.jaw_normal_n"), "not allowed in the standard track"),
    (lambda m: m["inputs"].append("touch.jaw_force_n"), "not allowed in the standard track"),
    (lambda m: m["inputs"].append("limit_n"), "reads_limit must say"),
    (lambda m: m.update(chunk={"predict": 16, "execute": 17}), "execute <= predict"),
    (lambda m: m.update(chunk={"predict": 17, "execute": 8}), "predict <= 16"),
    (lambda m: m.update(chunk={"predict": 16, "execute": 1, "per_prediction": 1}), "per_prediction is 2 to predict"),
    (lambda m: m.update(chunk={"predict": 16, "execute": 8, "per_prediction": 8}), "with execute 1"),
    (lambda m: m.update(chunk={"predict": 16, "execute": 1, "per_prediction": 17}), "per_prediction is 2 to predict"),
    (lambda m: m.update(chunk={"predict": 16, "execute": 1, "again": 2}), "chunk must be"),
    (lambda m: m.update(checkpoint_sha256="x"), "64 hex"),
    (lambda m: m.update(code_commit=""), "code_commit"),
])
def test_a_wrong_manifest_is_refused_with_its_reason(change, word):
    m = copy.deepcopy(_valid())
    change(m)
    with pytest.raises(ValueError, match="run manifest") as err:
        manifest.check(m)
    assert word in str(err.value)


def test_the_manifest_file_round_trips(tmp_path):
    m = _valid()
    sig = manifest.write(tmp_path, m)
    assert manifest.load(tmp_path / manifest.FILE_NAME) == m
    assert len(sig) == 64
    assert json.loads((tmp_path / manifest.FILE_NAME).read_text())["track"] == "standard"


def test_pg_t2_gives_the_row_grade_and_pg_t3_the_ascending_list(tmp_path):
    data = b3()
    data["entries"] = [data["entries"][2], data["entries"][0], data["entries"][1]]  # file order is not limit order
    p = write(tmp_path, data)
    sha = limits.load(p)[1]
    g2 = given_limit(p, "pgt2_full", "tofu_g2")
    assert (g2["task_id"], g2["limit_n"], g2["limits_version"], g2["limits_sha256"]) == ("PG-T2", 1.6, "20261208_b3", sha)
    lists = [given_limit(p, "pgt3_full", f"tofu_g{i}")["limit_n"] for i in (1, 2, 3)]
    assert lists == [[0.8, 1.6, 2.9]] * 3  # the same list whatever the row's grade, no labels


def test_a_limit_needs_a_task_route_and_a_task_object(tmp_path):
    p = write(tmp_path, b3())
    with pytest.raises(ValueError, match="no task route"):
        given_limit(p, "touch_first", "tofu_g2")
    with pytest.raises(ValueError, match="not an object of PG-T2"):
        given_limit(p, "pgt2_full", "rice_cake")


def test_the_n21_touch_baseline_reads_the_limit_and_the_fixed_one_does_not(tmp_path):
    p = write(tmp_path, b3())
    touch, _ = n21.make_baseline("n21-touch-threshold", "PG-T2", "tofu_g2", p)
    fixed, _ = n21.make_baseline("n21-fixed-width", "PG-T2", "tofu_g2", p)
    assert manifest.builtin(touch, code_commit="c")["reads_limit"] is True
    assert manifest.builtin(fixed, code_commit="c")["reads_limit"] is False
    firm, _ = n21.make_baseline("n21-touch-threshold", "PG-T2", "tofu_g3", p)      # another target, the same policy
    assert firm.target_n != touch.target_n and manifest.builtin(firm, code_commit="c") == manifest.builtin(touch, code_commit="c")


def test_a_force_only_grade_gives_its_tested_range_top(tmp_path):
    data = b3()
    data["entries"][0].update(status="Insufficient onset range", flim_n=None, tested_range_n=[0.0, 0.7])
    p = write(tmp_path, data)
    assert given_limit(p, "pgt3_full", "tofu_g2")["limit_n"] == [0.7, 1.6, 2.9]


def test_chunk_runs_its_first_commands_and_a_single_command_runs_once():
    assert chunk_commands(0.02, 1) == [0.02]
    assert chunk_commands(np.float32(0.02), 8) == [pytest.approx(0.02)]
    assert chunk_commands(list(np.linspace(0.03, 0.015, 16)), 8) == pytest.approx(list(np.linspace(0.03, 0.015, 16))[:8])
    with pytest.raises(ValueError, match="1 to 16"):
        chunk_commands([0.02] * 17, 8)
    with pytest.raises(ValueError, match="runs 8 commands"):
        chunk_commands([0.02] * 4, 8)


def test_the_last_command_holds_once_the_touch_signal_is_not_finite_and_a_failing_policy_is_told_from_the_machine():
    class Stand:
        def __init__(self, answer):
            self.answer, self.asked = answer, 0

        def act(self, obs):
            self.asked += 1
            if isinstance(self.answer, BaseException):
                raise self.answer
            return Action(self.answer)

    def obs(touch):
        return Observation(t_s=3.0, jaw_width_m=0.05, images={}, touch=touch, limit_n=1.0)

    def answer(policy, seen):
        """What the runner does with the policy's question: its answer, or the exception it raised, goes back."""
        steps = next_commands(policy, seen, 0.04, 1)
        try:
            ask = next(steps)
            try:
                said = ask.do(*ask.args)
            except Exception as exc:
                steps.throw(exc)
            steps.send(said)
        except StopIteration as end:
            return end.value

    ok = Stand(0.02)
    assert answer(ok, obs(np.array([0.1, 0.2]))) == ([0.02], True)
    assert answer(ok, obs(np.array([0.1, np.nan]))) == ([0.04], False) and ok.asked == 1
    assert answer(ok, obs(None)) == ([0.02], True)
    for bad in (ValueError("no"), float("nan"), [0.02] * 17):
        with pytest.raises(PolicyError, match="Stand"):
            answer(Stand(bad), obs(None))
    for machine in (MemoryError(), type("OutOfMemoryError", (RuntimeError,), {})(), KeyboardInterrupt()):
        with pytest.raises(type(machine)):
            answer(Stand(machine), obs(None))


def test_a_frozen_row_runs_the_protocol_chunk_execute_count(tmp_path, capsys):
    from spaceai_benchmark.runner import run_episode

    argv = ["--card", "c.toml", "--mesh", "m.npz", "--out", str(tmp_path / "o"), "--frozen-row", "PG-T2/train#x",
            "--start-state", "restore", "--chunk-execute", "8"]
    with pytest.raises(SystemExit):
        run_episode.main(argv)
    assert f"--chunk-execute {protocol.CHUNK_EXECUTE}" in capsys.readouterr().err


def test_run_json_keeps_a_policys_record_and_not_its_model():
    from spaceai_benchmark.runner.episode import policy_args

    class Learned(Policy):
        def __init__(self):
            self.model = object()  # stands in for a torch module, which json cannot write
            self.name = "dp-x"

        def record(self):
            return {"name": self.name, "latency_ms": [1.5, 2.0]}

    assert json.loads(json.dumps(policy_args(Learned()), default=float)) == {"name": "dp-x", "latency_ms": [1.5, 2.0]}
    with pytest.raises(TypeError):
        json.dumps(vars(Learned()), default=float)
    # A scripted policy keeps its attributes, as before.
    assert policy_args(FixedWidth(0.02)) == {"width_m": 0.02}
