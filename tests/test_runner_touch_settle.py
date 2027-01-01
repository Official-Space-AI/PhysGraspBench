"""CPU tests of the touch signal, the touch controllers, the touch-first arm plan and the settled-state key."""

import json

import numpy as np
import pytest

from spaceai_benchmark.policy import Observation, TouchThreshold, TwoSpeedClose
from spaceai_benchmark.runner import arm_plan, gripper, settled
from spaceai_benchmark.runner.touch import TouchSensor


def test_touch_is_interval_mean_one_step_late_noisy_and_quantized():
    t = TouchSensor(sigma_n=0.0, quantum_n=0.08, delay_steps=1)
    assert t.windows_needed(0) == 0 and t.windows_needed(1) == 0 and t.windows_needed(3) == 2
    t.push(np.array([[1.0, 0.1], [1.2, 0.5]]))      # interval 0: means 1.1 and 0.3
    t.push(np.array([[3.0, 3.0], [3.0, 3.0]]))      # interval 1
    # At step 2 the freshest finished interval is 1; one step late gives interval 0.
    assert np.allclose(t.observe(2), [1.12, 0.32])
    assert np.allclose(t.observe(1), [0.0, 0.0])
    noisy = TouchSensor(seed=3)
    vals = np.array([noisy.observe(0) for _ in range(2000)])
    assert np.allclose(vals / 0.08, np.round(vals / 0.08))
    assert 0.03 < vals.std() < 0.07


def _obs(t, w, touch):
    return Observation(t_s=t, jaw_width_m=w, images={}, touch=np.asarray(touch, float), limit_n=None)


def test_two_speed_close_switches_ramps_and_holds():
    p = TwoSpeedClose(public_width_m=0.0184, target_n=1.0, v_slow_m_s=0.006, policy_hz=30)
    p.reset()
    assert p.act(_obs(0.0, 0.0484, [0, 0])).jaw_width_m == pytest.approx(0.0234)
    w = p.act(_obs(0.3, 0.0234, [0, 0])).jaw_width_m
    assert p.mode == "slow" and w == pytest.approx(0.0234 - 0.0002)
    assert p.act(_obs(0.333, w, [0.96, 0.0])).jaw_width_m == pytest.approx(0.0234 - 0.0004)
    held = p.act(_obs(0.367, 0.0230, [0.4, 1.04]))
    assert p.mode == "hold" and held.jaw_width_m == pytest.approx(0.0230) and p.stop_touch_n == pytest.approx(1.04)
    assert p.act(_obs(0.4, 0.0230, [0.0, 0.0])).jaw_width_m == pytest.approx(0.0230)
    p.open_at_s, p.open_width_m = 1.0, 0.0484
    assert p.act(_obs(1.0, 0.0230, [2.0, 2.0])).jaw_width_m == pytest.approx(0.0484)


def test_touch_threshold_closes_fully_until_target():
    p = TouchThreshold(target_n=1.0)
    p.reset()
    assert p.act(_obs(0.0, 0.03, [0.0, 0.0])).jaw_width_m == 0.0
    assert p.act(_obs(0.1, 0.017, [1.04, 0.0])).jaw_width_m == pytest.approx(0.017)


def test_touch_first_plan_frames_carry_and_set_down():
    q = (1.0, 0.0, 0.0, 0.0)
    plan = arm_plan.touch_first_plan((0.0, 0.0, 0.25), q, 0.1, carry=True)
    f = arm_plan.TOUCH_FIRST_FRAMES
    assert plan.duration_s == pytest.approx(0.1 + sum(f.values()) / 60.0)
    assert plan.phase_start_s("close") == pytest.approx(0.1) and plan.policy_start_s == pytest.approx(0.1)
    assert plan.phase_start_s("lift") == pytest.approx(0.1 + 232 / 60.0)
    t_hold_end = plan.phase_start_s("carry")
    assert plan.tool0_at(t_hold_end)[0] == pytest.approx([0.0, 0.0, 0.42])
    assert plan.tool0_at(plan.phase_start_s("release"))[0] == pytest.approx([0.0, 0.10, 0.251])
    short = arm_plan.touch_first_plan((0.0, 0.0, 0.25), q, 0.1, carry=False)
    assert short.segments[-1].phase == "hold" and short.plan_hash() != plan.plan_hash()


def test_settled_key_names_the_row_and_changes_with_settings():
    settings = {"engine": {"newton": "1.8.0"}, "solver": {"iterations": 800}, "contact": {"kd": 0.2},
                "cell": {"pieces_sha256": "a"}, "object": {"E_pa": 9000.0},
                "gripper": {"model": "m", "constants_sha256": "c", "initial_width_m": 0.0484, "pad_clearance_m": 0.003}}
    k = settled.key_settings("tofu_g1", settings, 240, [0.0, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0])
    path = settled.path_for("/tmp/x", "tofu_g1", k)
    assert path.name.startswith("tofu_g1__") and path.suffix == ".npz"
    settings["solver"] = {"iterations": 3200}
    k2 = settled.key_settings("tofu_g1", settings, 240, [0.0, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0])
    assert settled.path_for("/tmp/x", "tofu_g1", k2) != path
    # A state settled on another support (the old infinite plane) is not restored on the plate cell.
    settings["cell"] = {"pieces_sha256": "b"}
    k3 = settled.key_settings("tofu_g1", settings, 240, [0.0, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0])
    assert len({settled.path_for("/tmp/x", "tofu_g1", kk) for kk in (k, k2, k3)}) == 3


def state_file(tmp_path):
    key = {"solver": {"iterations": 16, "fast_math": True}, "contact": {"kd": 0.0}, "settle": {"frames": 240},
           "object": {"rot_quat_xyzw": [0.0, 0.0, 0.019604324705077655, 0.9998078167592299], "E_pa": 60000.0,
                      "mesh_sha256": "b" * 64, "row_sha256": "d" * 64}}
    header = {"format": settled.FORMAT, "key": key, "key_sha256": settled.signature.signature(key), "arrays": ["state0.particle_q"]}
    np.savez(tmp_path / "s.npz", __header__=np.array(json.dumps(header)), state0__particle_q=np.zeros((2, 3)))
    assert settled.load(tmp_path / "s.npz", key)[0]["key"] == key
    return tmp_path / "s.npz", key


def changed(key, part, name, value):
    return {**key, part: {**key[part], name: value}}


def test_a_state_settled_on_another_cpu_is_restored(tmp_path):
    path, key = state_file(tmp_path)
    # The same row's quaternion on a desktop CPU, from the same code.
    here = changed(key, "object", "rot_quat_xyzw", (0.0, 0.0, 0.01960432470507766, 0.99980781675923))
    assert settled.signature.signature(here) != settled.signature.signature(key)
    assert settled.load(path, here)[0]["key_sha256"] == settled.signature.signature(key)


@pytest.mark.parametrize("part, name, value", [
    ("object", "E_pa", 60000.0 * 1.001), ("object", "E_pa", 60000.0 * (1 + 1e-9)),       # a number, by 0.1 % or far less
    ("object", "rot_quat_xyzw", [0.0, 0.0, 0.019604324705077655]), ("contact", "kd", None),
    ("solver", "iterations", 17), ("solver", "fast_math", False), ("settle", "frames", 241),       # integers and flags
    ("object", "mesh_sha256", "b" * 63 + "c"),        # another file
    ("object", "row_sha256", "e" * 64),        # the row of another frozen set
    ("solver", "solver_steps_per_frame", 60),       # a setting the state was made without
])
def test_a_state_of_other_settings_is_refused(tmp_path, part, name, value):
    path, key = state_file(tmp_path)
    with pytest.raises(ValueError, match="made under key"):
        settled.load(path, changed(key, part, name, value))
    del key[part]
    with pytest.raises(ValueError, match="made under key"):
        settled.load(path, key)


def test_contact_kd_is_zero_and_enters_the_signature_and_the_settled_key():
    from spaceai_benchmark import protocol, signature
    from spaceai_benchmark.runner.episode import evaluation_settings

    assert protocol.CONTACT_KD == 0.0
    s = {"iterations": 800, "fps": 60, "substeps": 10, "friction_epsilon_m_s": 1e-3, "fast_math": True,
         "contact_ke": 1e5, "contact_kd": protocol.CONTACT_KD, "soft_contact_gap_m": 0.01,
         "jaw_speed_cap_m_per_s": 0.1, "initial_width_m": 0.0484, "pad_clearance_m": 0.003, "policy_hz": 30,
         "settle_frames": 240, "yaw_deg": 0.0, "pad_threshold_n": 0.1}
    card = {"name": "tofu_g1", "sha256": "c", "E_pa": 9000.0, "nu": 0.3, "density_kg_m3": 1000.0, "k_damp": 0.0,
            "particle_radius_m": 0.001, "mu": 0.5}
    q = (1.0, 0.0, 0.0, 0.0)
    plan = arm_plan.touch_first_plan((0.0, 0.0, 0.25), q, 0.1, carry=False)
    paths, sigs = [], []
    for kd in (0.0, 0.2):
        settings = evaluation_settings({**s, "contact_kd": kd}, card, "m", plan, "1.8.0", "1.19.0", q, None, "r")
        assert settings["contact"]["kd"] == kd
        sigs.append(signature.signature(settings))
        paths.append(settled.path_for("/x", "tofu_g1", settled.key_settings("tofu_g1", settings, 240, [0, 0, 0.25], q)))
    assert sigs[0] != sigs[1] and paths[0] != paths[1]


def test_max_differences():
    a = {"x": np.array([1.0, 2.0], np.float32), "m": np.array([True, False])}
    b = {"x": np.array([1.0, 2.5], np.float32), "m": np.array([True, True])}
    d = settled.max_differences(a, b)
    assert d["x"] == pytest.approx(0.5) and d["m"] == 1.0


def test_dropped_needs_two_low_frames_in_the_window():
    from spaceai_benchmark.runner.episode import dropped_before

    z = np.full(100, 0.15)
    z[0] = 0.0
    z[49] = 0.05            # one low frame end (frame 5) is not a drop
    assert not dropped_before(z, 0, 99, 10)
    z[59] = 0.05            # two low frame ends in a row (frames 5 and 6) are
    assert dropped_before(z, 0, 99, 10)
    assert not dropped_before(z, 60, 99, 10)


def test_rest_mesh_hash_follows_the_vertices_and_enters_the_settled_key():
    from spaceai_benchmark.runner import cards

    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32) * 0.01
    t = np.array([0, 1, 2, 3], dtype=np.int32)
    h = cards.rest_mesh_sha256(v, t)
    assert h == cards.rest_mesh_sha256(v.astype(np.float64), t.reshape(1, 4))
    scaled = v * np.array([1.0, 1.02, 1.0], dtype=np.float32)
    assert cards.rest_mesh_sha256(scaled, t) != h
    base = {"engine": {}, "solver": {"iterations": 800}, "contact": {"kd": 0.2}, "cell": {},
            "gripper": {"model": "m", "constants_sha256": "c", "initial_width_m": 0.0484, "pad_clearance_m": 0.003}}
    k1 = settled.key_settings("r", {**base, "object": {"rest_mesh_sha256": h}}, 240, [0, 0, 0], [1, 0, 0, 0])
    k2 = settled.key_settings("r", {**base, "object": {"rest_mesh_sha256": cards.rest_mesh_sha256(scaled, t)}}, 240,
                              [0, 0, 0], [1, 0, 0, 0])
    assert settled.path_for("/x", "r", k1) != settled.path_for("/x", "r", k2)
