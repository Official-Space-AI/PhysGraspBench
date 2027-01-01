"""The UR7e chain, its closed-form IK, the robot meshes and the frozen N21 arm plans."""

import math

import numpy as np
import pytest

from spaceai_benchmark.runner import arm_ik, episode, gripper, n21_rows, robot_meshes


def random_q(rng):
    return np.array([rng.uniform(lo / 2, hi / 2) for lo, hi in arm_ik.JOINT_LIMITS_RAD])


def test_urdf_chain_is_the_dh_chain():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = random_q(rng)
        np.testing.assert_allclose(arm_ik.fk(q)["tool0"], arm_ik._L @ arm_ik.fk_dh(q) @ arm_ik._R, atol=1e-8)


def test_every_ik_solution_reaches_the_pose_and_one_is_the_source():
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = random_q(rng)
        target = arm_ik.fk(q)["tool0"]
        solutions = arm_ik.ik(target)
        assert len(solutions) >= 1
        for s in solutions:
            pos, rot = arm_ik.pose_error(s, target)
            assert pos < 1e-9 and rot < 1e-6
        wrapped = np.array([arm_ik._wrap(v) for v in q])
        assert min(np.abs([arm_ik._wrap(d) for d in s - wrapped]).max() for s in solutions) < 1e-7


def test_runner_and_base_frames_are_inverse():
    p, r = np.array([0.1, -0.2, 0.3]), gripper.rot_z(0.4) @ gripper.rot_x(math.pi)
    pb, rb = arm_ik.base_from_runner(p, r)
    t = arm_ik.runner_from_base_transform()
    np.testing.assert_allclose(t[:3, :3] @ pb + t[:3, 3], p, atol=1e-12)
    np.testing.assert_allclose(t[:3, :3] @ rb, r, atol=1e-12)
    # The runner origin is the nominal pick point on the plate floor.
    np.testing.assert_allclose(arm_ik.base_from_runner(np.zeros(3), np.eye(3))[0], arm_ik.RUNNER_ORIGIN_IN_BASE_M)


def test_robot_meshes_load_with_their_hashes():
    for link in robot_meshes.LINK_MESHES:
        v, f = robot_meshes.load(link)
        assert v.shape[1] == 3 and f.shape[1] == 3 and f.max() < len(v)
        # Metres, not millimetres: the longest link, the upper arm with both joint housings, is 0.545 m.
        assert 0.02 < np.ptp(v, axis=0).max() < 0.6
    assert set(robot_meshes.MESH_SHA256) == {e[0] for e in robot_meshes.LINK_MESHES.values()}


def test_frozen_arm_plans_follow_their_rows_and_pass_the_gates():
    rows, _ = n21_rows.load()
    for row_id, row in rows.items():
        assert row["start_pose"]["pan_sign"] == 1
        for task in n21_rows.ARM_TASKS:
            rec = n21_rows.load_arm_plan(row_id, task)
            plan = n21_rows.row_plan(row, task)
            assert rec["arm_plan_hash"] == plan.plan_hash()
            assert rec["urdf_sha256"] == arm_ik.URDF_SHA256
            assert rec["mesh_sha256"] == dict(sorted(robot_meshes.MESH_SHA256.items()))
            g = rec["gates"]
            assert g["elbow_up_margin_min_m"] > 0.0 and g["clearance_min_m"] >= arm_ik.CLEARANCE_M
            assert g["max_joint_speed_rad_s"] <= arm_ik.MAX_JOINT_SPEED_RAD_S
            q = np.array(rec["q_rad"])
            assert len(q) == round(plan.duration_s * rec["fps"]) + 1
            for k in (0, len(q) // 3, len(q) - 1):
                p, quat = plan.tool0_at(min(k / rec["fps"], plan.duration_s))
                pb, rb = arm_ik.base_from_runner(p, gripper.matrix_from_quat(quat))
                got = arm_ik.fk(q[k])["tool0"]
                np.testing.assert_allclose(got[:3, 3], pb, atol=1e-7)
                np.testing.assert_allclose(got[:3, :3], rb, atol=1e-7)


def test_start_on_the_minus_y_side_crosses_the_back_panel():
    """Why the start pan is +y only: the -y start of row n21-02 drove the forearm through the photo box's back panel."""
    rows, _ = n21_rows.load()
    row = {**rows["n21-02"], "start_pose": {**rows["n21-02"]["start_pose"], "pan_sign": -1}}
    with pytest.raises(arm_ik.PlanNotSolvable, match="search"):
        n21_rows.solve_arm(n21_rows.row_plan(row, "PG-T2"), "n21-02", "PG-T2")


def test_episode_reads_the_frozen_plan_and_refuses_another_path():
    rows, _ = n21_rows.load()
    row = rows["n21-03"]
    s = {"plan": "pgt3_full", "fps": 60, "n21_row": row}
    plan = n21_rows.row_plan(row, "PG-T3")
    joints, source = episode.arm_joints(s, row, plan)
    assert source == "frozen" and joints["task"] == "PG-T3"
    assert episode.arm_joints({"plan": "proto"}, None, plan) == (None, None)
    with pytest.raises(ValueError, match="not this run's plan"):
        episode.arm_joints({**s, "plan": "pgt2_full"}, row, plan)


def test_drawn_arm_meets_the_planned_tool0_in_the_runner_frame():
    rows, _ = n21_rows.load()
    rec = n21_rows.load_arm_plan("n21-05", "PG-T2")
    plan = n21_rows.row_plan(rows["n21-05"], "PG-T2")
    for k in (0, 300, len(rec["q_rad"]) - 1):
        q = rec["q_rad"][k]
        poses = arm_ik.runner_link_poses(q, links=("wrist_2_link", "wrist_3_link", "tool0"))
        p, quat = plan.tool0_at(min(k / rec["fps"], plan.duration_s))
        np.testing.assert_allclose(poses[2, :3], p, atol=1e-7)
        np.testing.assert_allclose(gripper.matrix_from_quat(poses[2, 3:]), gripper.matrix_from_quat(quat), atol=1e-7)
        # UR convention: the wrist 3 frame is at the flange, on tool0, and 0.0996 m from the wrist 2 frame.
        np.testing.assert_allclose(poses[1, :3], poses[2, :3], atol=1e-9)
        assert np.linalg.norm(poses[2, :3] - poses[0, :3]) == pytest.approx(0.0996, abs=1e-6)
    assert arm_ik.runner_link_poses(rec["q_rad"][0]).shape == (len(arm_ik.DRAWN_LINKS), 7)
