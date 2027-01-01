"""CPU tests of the runner parts that need no Newton: gripper kinematics, arm plan, cards, force fields."""

import math

import numpy as np
import pytest

from spaceai_benchmark.runner import arm_plan, cards, episode, fields, gripper


def test_pads_match_the_urdf_fk_measured_in_physgraspgen():
    # PhysGraspGen measured the open pads at (0, +-0.068, 0.177) in tool0 by Newton FK (configs/robots/ur7.toml, tcp_offset_m).
    p_l, r_l, p_r, r_r = gripper.pad_poses_local(0.0)
    assert np.allclose(p_l, [0.0, -0.068, 0.177], atol=1e-3)
    assert np.allclose(p_r, [0.0, 0.068, 0.177], atol=1e-3)
    # The pad far end below the TCP (tool0 + 0.177 m) was measured as 35.5, 50.0 and 56.3 mm at open, 85 mm and 44 mm.
    for width, below_tcp in ((gripper.WIDTH_OPEN_M, 0.0355), (0.085, 0.0500), (0.044, 0.0563)):
        assert abs(gripper.pad_reach_below_tool0(width) - 0.177 - below_tcp) < 1.5e-3


def test_pads_stay_parallel_and_width_is_monotone():
    _, r0, _, _ = gripper.pad_poses_local(0.0)
    widths = []
    for th in np.linspace(0.0, 0.7, 15):
        _, r, _, rr = gripper.pad_poses_local(th)
        assert np.allclose(r, r0, atol=1e-12)
        assert np.allclose(rr, gripper.rot_z(math.pi) @ r0, atol=1e-12)
        widths.append(gripper.width_from_theta(th))
    assert all(a > b for a, b in zip(widths, widths[1:]))
    assert 0.128 < gripper.WIDTH_OPEN_M < 0.129
    assert abs(gripper.WIDTH_CLOSED_M) < 1e-3


def test_finger_links_carry_the_pads_and_mirror_left_to_right():
    for th in np.linspace(0.0, 0.7, 8):
        links = gripper.link_poses_local(th)
        assert tuple(links) == gripper.FINGER_LINKS
        pads = gripper.pad_poses_local(th)
        for side, (p_pad, r_pad) in (("left", pads[0:2]), ("right", pads[2:4])):
            p, r = links[f"{side}_inner_finger"]
            np.testing.assert_allclose(p + r @ np.asarray(gripper.PAD_XYZ), p_pad, atol=1e-12)
            np.testing.assert_allclose(r, r_pad, atol=1e-12)
        flip = gripper.rot_z(math.pi)
        for name in ("outer_knuckle", "outer_finger", "inner_knuckle", "inner_finger"):
            pl, rl = links[f"left_{name}"]
            pr, rr = links[f"right_{name}"]
            np.testing.assert_allclose(pr, flip @ pl, atol=1e-12)
            np.testing.assert_allclose(rr, flip @ rl, atol=1e-12)
    # Pads first, then the links: the runner's kinematic body order.
    poses = gripper.kinematic_world_poses([0.0, 0.0, 0.3], gripper.quat_from_matrix(gripper.rot_x(np.pi)), 0.05)
    assert len(poses) == 2 + len(gripper.FINGER_LINKS)
    assert "inner_knuckle_xyz" in gripper.constants_record() and "finger_links" in gripper.constants_record()


def test_finger_link_meshes_stay_out_of_the_space_between_the_pads():
    """contact.non_pad on a finger link means the object reached around a pad, not that the links sit in the grasp."""
    from spaceai_benchmark.runner import robot_meshes

    half = np.asarray(gripper.PAD_BOX_SIZE_M) / 2
    for width in np.linspace(gripper.WIDTH_OPEN_M, 0.002, 12):
        th = gripper.theta_from_width(width)
        p_l, r_l, p_r, r_r = gripper.pad_poses_local(th)
        y_lo = (p_l + r_l @ np.asarray(gripper.FACE_OFFSET_LOCAL))[1]
        y_hi = (p_r + r_r @ np.asarray(gripper.FACE_OFFSET_LOCAL))[1]
        for name, (p, r) in gripper.link_poses_local(th).items():
            v, _ = robot_meshes.load(name.split("_", 1)[1] if name.startswith(("left_", "right_")) else name)
            w = v @ r.T + p
            between = ((w[:, 1] > y_lo) & (w[:, 1] < y_hi) & (np.abs(w[:, 0]) < half[0])
                       & (np.abs(w[:, 2] - p_l[2]) < half[1]))
            assert not between.any(), (width, name)


def test_a_path_of_poses_is_the_poses_one_by_one():
    rng = np.random.default_rng(0)
    n = 300
    widths = np.concatenate([rng.uniform(-0.01, 0.16, n - 2), [gripper.WIDTH_OPEN_M, gripper.WIDTH_CLOSED_M]])
    p = rng.uniform(-0.3, 0.3, (n, 3))
    q = [gripper.quat_from_matrix(gripper.rot_z(a) @ gripper.rot_x(np.pi + b)) for a, b in rng.uniform(-0.6, 0.6, (n, 2))]
    q[:100] = [gripper.quat_from_matrix(gripper.rot_x(np.pi))] * 100       # straight down, as the arm plans hold it
    path = gripper.kinematic_path(p, q, widths)
    one = np.array([[np.concatenate(pose) for pose in gripper.kinematic_world_poses(*v)] for v in zip(p, q, widths)])
    assert path.shape == one.shape == (n, 2 + len(gripper.FINGER_LINKS), 7)
    assert np.abs(path[..., :3] - one[..., :3]).max() < 1e-14
    assert np.abs(1.0 - np.abs((path[..., 3:] * one[..., 3:]).sum(axis=-1))).max() < 1e-14       # the same rotation
    steady = gripper.kinematic_path(np.zeros((50, 3)), q[:50], np.linspace(0.05, 0.02, 50))[..., 3:]
    assert (np.sum(steady[1:] * steady[:-1], axis=-1) > 0.99).all()      # and no change of sign on the way


def test_theta_from_width_round_trip_and_world_faces():
    for w in (0.12, 0.06, 0.0184, 0.005):
        assert abs(gripper.width_from_theta(gripper.theta_from_width(w)) - w) < 1e-9
    q_down = gripper.quat_from_matrix(gripper.rot_x(math.pi))
    poses = gripper.pad_world_poses([0.1, 0.2, 0.3], q_down, 0.0184)
    faces = [p + gripper.matrix_from_quat(q) @ np.asarray(gripper.FACE_OFFSET_LOCAL) for p, q in poses]
    assert abs(np.linalg.norm(faces[1] - faces[0]) - 0.0184) < 1e-9
    assert np.allclose(faces[0][[0, 2]], faces[1][[0, 2]])
    # With the approach axis down, the pads are below tool0.
    assert poses[0][0][2] < 0.3


def test_rate_limiter_and_clip():
    lim = gripper.JawRateLimiter(0.030, 0.1, 1.0 / 600.0)
    w, limited = lim.step(0.015)
    assert limited and abs(w - (0.030 - 0.1 / 600.0)) < 1e-15
    for _ in range(100):
        w, limited = lim.step(0.015)
    assert w == pytest.approx(0.015) and not limited
    assert gripper.clip_command(0.2) == (gripper.WIDTH_OPEN_M, True)
    assert gripper.clip_command(-0.01) == (0.0, True)
    assert gripper.clip_command(0.02) == (0.02, False)


def test_jaws_move_evenly_until_the_next_command():
    cap, dt = 0.1, 1.0 / 600.0
    lim = gripper.JawRateLimiter(0.040, cap, dt)
    # A slow close: 5 mm/s is one move at the cap every 20 substeps, or 20 moves of a twentieth.
    w = [0.040] + [lim.step(0.040 - 0.005 / 30, 20 - i)[0] for i in range(20)]
    assert np.allclose(np.diff(w), -0.005 / 600, rtol=1e-9) and w[-1] == pytest.approx(0.040 - 0.005 / 30, abs=1e-15)
    # Farther than the cap allows: at the cap all the way, as without `left`.
    a, b = gripper.JawRateLimiter(0.040, cap, dt), gripper.JawRateLimiter(0.040, cap, dt)
    assert [a.step(0.02, 20 - i) for i in range(20)] == [b.step(0.02) for _ in range(20)]
    # Opening stops at `stop_m`, reached evenly; jaws that a wall comes nearer to go back at once.
    lim = gripper.JawRateLimiter(0.040, cap, dt)
    w = [lim.step(0.085, 20 - i, 0.041)[0] for i in range(20)]
    assert max(w) == w[-1] == pytest.approx(0.041) and w[9] == pytest.approx(0.0405)
    assert lim.step(0.085, 20, 0.0409)[0] == pytest.approx(0.0409)


def test_the_jaw_motion_has_one_name_everywhere():
    from spaceai_benchmark import protocol, rollout, scoring_config

    assert protocol.JAW_MOTION == gripper.JAW_MOTION == rollout.HOLD_RULE == scoring_config.load()["jaw"]["motion"]
    assert gripper.JAW_MOTIONS == {"even": protocol.JAW_MOTION, "cap": "last command until the next policy step"}


def test_the_runner_and_the_replay_move_the_jaw_the_same_way():
    # The rule spelled out: a change of the runner's function, or of the replay that checks the records, shows here.
    from spaceai_benchmark.runner import replay

    def reference(commands, stops, w, step, per):
        out = []
        for c, stop in zip(commands, stops):
            for i in range(per):
                way = min(c, stop) - w
                most = min(step, max(abs(way) / (per - i), w - stop))
                w += max(-most, min(most, way))
                out.append(w)
        return out

    rng, dt, per = np.random.default_rng(46), 1.0 / 600.0, 20
    for walls in (False, True):
        cmds = np.clip(0.05 + np.cumsum(rng.choice([-0.005 / 30, 1e-5, 5e-3, -4e-3, 0.0], 400)), 0.0, 0.12).tolist()
        stops = (np.where(rng.random(400) < 0.3, rng.uniform(0.03, 0.08, 400), math.inf) if walls
                 else np.full(400, math.inf)).tolist()
        lim = gripper.JawRateLimiter(0.0484, 0.1, dt)
        want = [lim.step(c, per - i, stop)[0] for c, stop in zip(cmds, stops) for i in range(per)]
        assert want == reference(cmds, stops, 0.0484, 0.1 * dt, per)
        if not walls:
            assert np.array_equal(replay.replay_limiter(cmds, 0.0484, 0.1, dt, per), want)


def test_arm_plan_phases_profile_and_hash():
    q = (1.0, 0.0, 0.0, 0.0)
    plan = arm_plan.prototype_plan((0.0, 0.0, 0.25), q, 0.3, 0.5, 1.0, 0.8, 0.03)
    assert plan.duration_s == pytest.approx(2.6)
    assert plan.policy_start_s == pytest.approx(0.3)
    assert plan.phase_at(0.0) == "wait" and plan.phase_at(0.31) == "close" and plan.phase_at(2.59) == "hold"
    assert plan.tool0_at(0.8)[0][2] == pytest.approx(0.25)
    assert plan.tool0_at(1.3)[0][2] == pytest.approx(0.265)
    assert plan.tool0_at(1.8)[0][2] == pytest.approx(0.28)
    assert plan.tool0_at(2.5)[0][2] == pytest.approx(0.28)
    other = arm_plan.prototype_plan((0.0, 0.0, 0.25), q, 0.3, 0.5, 1.0, 0.8, 0.031)
    assert plan.plan_hash() == arm_plan.prototype_plan((0.0, 0.0, 0.25), q, 0.3, 0.5, 1.0, 0.8, 0.03).plan_hash()
    assert plan.plan_hash() != other.plan_hash()


def _pads_on_y(n, half_gap=0.01):
    """Pad poses for n substeps: left pad at -y, right at +y, both turned so local -z points inward (as in the 2F-140)."""
    q_down = gripper.quat_from_matrix(gripper.rot_x(math.pi))
    (pl, ql), (pr, qr) = gripper.pad_world_poses([0.0, 0.0, 0.3], q_down, 2 * half_gap)
    pose = np.zeros((n, 2, 7))
    pose[:, 0, :3], pose[:, 0, 3:], pose[:, 1, :3], pose[:, 1, 3:] = pl, ql, pr, qr
    return pose


def test_jaw_fields_sign_projection_and_clamp():
    pose = _pads_on_y(3)
    # Tool0 points down, so left pad is at +y in the world (tool0 y flips) and the closing axis of the left jaw is -y.
    a, _ = fields.closing_axes(pose, gripper.FACE_OFFSET_LOCAL, gripper.FACE_NORMAL_LOCAL)
    g = np.zeros((3, 2, 3))
    # Substep 0: the object pushes each pad outward by 5 N and up by 1 N (the force is on the pad).
    g[0, 0] = -5.0 * a[0, 0] + [0.0, 0.0, 1.0]
    g[0, 1] = -5.0 * a[0, 1] + [0.0, 0.0, 1.0]
    # Substep 1: a pull on the left pad reads as zero, not as a negative force.
    g[1, 0] = 2.0 * a[1, 0]
    out = fields.jaw_fields(g, pose, gripper.FACE_OFFSET_LOCAL, gripper.FACE_NORMAL_LOCAL, gripper.APPROACH_AXIS_LOCAL,
                            gripper.WIDTH_AXIS_LOCAL)
    Fn = out["force.jaw_normal_substeps_n"]
    assert np.allclose(Fn[0], [5.0, 5.0]) and Fn[1, 0] == 0.0 and np.all(Fn[2] == 0.0)
    assert out["contact.pad_in_contact"][0].all() and not out["contact.pad_in_contact"][1:].any()
    T = out["force.jaw_tangential_substeps_n"]
    # The upward part lies along the approach axis, which points down in the world, so t1 reads -1 N; t2 reads 0.
    assert np.allclose(T[0, :, 0], [-1.0, -1.0]) and np.allclose(T[0, :, 1], 0.0)


def test_closing_axis_is_each_pads_inner_face_normal():
    # D1: the axis of jaw j is pad j's inner face normal, not the line between the two face centres.
    pose = _pads_on_y(3, half_gap=0.01)
    pose[1, 1, 2] += 0.005      # the right pad 5 mm higher: the face-centre line tilts by about 14 deg
    pose[2] = _pads_on_y(1, half_gap=0.0002)[0]
    a, sep = fields.closing_axes(pose, gripper.FACE_OFFSET_LOCAL, gripper.FACE_NORMAL_LOCAL)
    for k in range(3):
        for j in range(2):
            r = gripper.matrix_from_quat(pose[k, j, 3:7])
            assert np.allclose(a[k, j], r @ np.asarray(gripper.FACE_NORMAL_LOCAL), atol=1e-12)
        # Each axis points from its pad toward the other pad.
        assert np.dot(a[k, 0], pose[k, 1, :3] - pose[k, 0, :3]) > 0.0
        assert np.dot(a[k, 1], pose[k, 0, :3] - pose[k, 1, :3]) > 0.0
    assert np.allclose(a[1], a[0]) and np.allclose(a[2], a[0])
    assert sep[1] > sep[0] and sep[2] < 1e-3


def test_non_pad_events_merge_shapes_of_one_body():
    normal = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 2.0]])
    keys = [-1 - 7, 4, 4]          # a static plate (shape 7) and two shapes of body 4
    names = ["plate", "left_inner_finger", "left_inner_finger"]
    ev = fields.non_pad_events(normal, keys, names, ["close", "lift"], 1.0 / 600.0)
    assert len(ev) == 2
    by = {e["link_name"]: e for e in ev}
    assert by["plate"]["shape_id"] == 7 and by["plate"]["body_id"] == -1
    assert by["left_inner_finger"]["normal_force_n"] == pytest.approx(2.5)
    assert by["left_inner_finger"]["impulse_ns"] == pytest.approx(2.5 / 600.0)
    assert all(e["phase"] == "lift" and e["substep"] == 1 for e in ev)


CARD = """
name = "cube"
[material]
E = 27000.0
nu = 0.45
density = 1140.0
k_damp = 2.0
regime = "test"
[contact]
particle_radius = 0.0005
[grasp]
soft_contact_ke = 1000.0
soft_contact_mu = 0.5
[geometry]
kind = "tet_mesh"
rot_quat = [0.0, 0.0, 0.0, 1.0]
[provisional]
status = "literature-provisional"
mesh_sha256 = "{sha}"
"""


def test_card_and_mesh_hash(tmp_path):
    mesh = tmp_path / "m.npz"
    np.savez(mesh, vertices=np.eye(4, 3, dtype=np.float32), tet_indices=np.arange(4, dtype=np.int32))
    sha = cards.file_sha256(mesh)
    (tmp_path / "c.toml").write_text(CARD.format(sha=sha))
    card = cards.load_card(tmp_path / "c.toml")
    assert card["E_pa"] == 27000.0 and card["mu"] == 0.5 and card["mesh_sha256"] == sha
    verts, tets, got = cards.load_mesh(mesh, card["mesh_sha256"])
    assert verts.shape == (4, 3) and tets.shape == (4,) and got == sha
    with pytest.raises(cards.MeshMismatch):
        cards.load_mesh(mesh, "0" * 64)
    k_mu, k_lambda = cards.lame(41100.0, 0.45)
    assert abs(k_mu - 14172.414) < 1e-3 and abs(k_lambda - 127551.724) < 1e-3


def test_the_stage_clock_gives_every_second_to_one_stage(monkeypatch):
    now = iter([10.0, 11.0, 14.0, 14.5])
    monkeypatch.setattr(episode.time, "perf_counter", lambda: next(now))
    clock = episode.StageClock()
    for stage in ("physics", "policy", "physics"):
        clock.mark(stage)
    assert clock.seconds == {"physics": 1.5, "policy": 3.0}
