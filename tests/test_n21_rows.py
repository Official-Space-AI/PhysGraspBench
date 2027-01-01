"""Frozen N21 development geometry and its normal runner entry point."""

import math

import numpy as np
import pytest

from spaceai_benchmark import frozen, meshes, protocol, scene, tasks
from spaceai_benchmark.runner import episode, gripper, n21, n21_rows, run_episode
from test_limits import b3, write


def test_rows_reproduce_bytes_and_manifest(tmp_path):
    n21_rows.write(tmp_path)
    for name in (n21_rows.FILENAME, n21_rows.ARM_FILENAME, "manifest.json"):
        assert (tmp_path / name).read_bytes() == (n21_rows.DIRECTORY / name).read_bytes()
    path = tmp_path / n21_rows.FILENAME
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(frozen.FrozenSetChanged):
        n21_rows.load(tmp_path)


def test_all_rows_have_valid_geometry_and_distinct_reproducible_starts():
    rows, _ = n21_rows.load()
    assert len(rows) == len({r["rest_mesh_sha256"] for r in rows.values()}) == 10
    asset = meshes.load("tofu_piece")
    assert [r["seed"] for r in rows.values()] == list(range(21000, 21010))
    for row in rows.values():
        assert row["seed"] < protocol.EVAL_SEED_MIN and not any(lo <= row["seed"] <= hi for _, lo, hi in protocol.DEMO_SEEDS)
        assert {"grade", "card_id", "E_pa", "limit_n", "baseline"}.isdisjoint(row)
        scale = row["axis_scale"]
        v = meshes.rest_mesh(asset, scale)
        meshes.check_rest_mesh(asset, v, scale)
        assert row["mesh_sha256"] == asset.sha256
        assert row["rest_mesh_sha256"] == meshes.rest_mesh_sha256(v, asset.tets)
        assert row["width_across_m"] == meshes.width_across_m(asset, scale)
        assert row["start_width_m"] == min(gripper.WIDTH_OPEN_M, row["width_across_m"] + 0.030)
        xy = row["pick_xy_jitter_m"]
        values = [*(scale[axis] for axis in meshes.AXES), row["E_scale"], row["yaw_jitter_deg"], *xy]
        for draw, value in zip(tasks.PER_ROW_PHYSICS, values):
            assert draw.low <= value <= draw.high
        for factor in tasks.GRASP_FACTORS:
            assert factor.train[0] <= row[factor.name] <= factor.train[1]
        # Conservative footprint of the piece, valid at any yaw, at both pick and place.
        half_diagonal = np.linalg.norm(meshes.extent(v)[:2]) / 2
        for carry in (0.0, scene.CARRY_M):
            centre = np.array(scene.PICK_XY_M) + xy + [carry, 0.0]
            assert np.linalg.norm(centre - scene.PLATE.centre_xy_m) + half_diagonal < scene.PLATE.inner_radius_m
        pose = row["start_pose"]
        p = n21_rows.start_tool0_m(pose)
        assert np.linalg.norm(p[:2] - [-xy[1], xy[0]]) >= scene.ARM_PATH.min_object_clearance_m
        assert p[2] + scene.PLATE.floor_top_z_m == pytest.approx(pose["height_m"])
        for key, draws in (("start_pose", scene.START_POSE_DRAWS), ("front_camera", scene.CAMERAS[0].swing),
                           ("light", scene.LIGHTING.direction_draws)):
            for d in draws:
                assert d.low <= row[key][d.field.split(".")[1]] <= d.high


def test_both_baselines_bind_real_row_through_cli(tmp_path, monkeypatch):
    rows, set_hash = n21_rows.load()
    lim = write(tmp_path, b3())
    bound = []
    monkeypatch.setattr(run_episode.cards, "load_card", lambda p: {"name": p})

    def capture(settings, policy, out):
        bound.append(settings)
        return {"evaluation_signature": "test", "start_state": {"mode": "test"}, "result": {}, "timing": {"sim_s": settings["max_sim_s"]},
                "settings": {"control": {"policy_hz": settings["policy_hz"]}}, "prototype": {"arm_plan": {"segments": [{"duration_s": 14.5}]}}}

    monkeypatch.setattr(run_episode, "run_episode", capture)
    for plan in n21.PLANS:
        for grade in n21.GRADES:
            for row_id, row in rows.items():
                for baseline in n21.BASELINES:
                    out = tmp_path / f"{plan}-{grade}-{row_id}-{baseline}"
                    run_episode.main(["--card", "tofu_" + grade.lower(), "--mesh", "unused", "--plan", plan,
                                      "--policy", baseline, "--n21-limits", str(lim), "--start-row", row_id,
                                      "--max-sim-s", ".034", "--out", str(out)])
                fixed, touch = bound[-2:]
                assert fixed["n21_row"] == touch["n21_row"] == row
                assert fixed["n21_set_sha256"] == touch["n21_set_sha256"] == set_hash
                assert fixed["initial_width_m"] == touch["initial_width_m"] == row["start_width_m"]
                assert fixed["touch_seed"] == touch["touch_seed"] == row["touch_seed"]
                assert fixed["yaw_deg"] == touch["yaw_deg"] == row["yaw_jitter_deg"]
                assert fixed["pad_clearance_m"] == touch["pad_clearance_m"] == row["pad_clearance_m"]
                assert fixed["n21"]["public_width_m"] == touch["n21"]["public_width_m"] == n21.PUBLIC_WIDTH_M
                x, y = row["pick_xy_jitter_m"]
                g = np.array([-y - row["lateral_offset_m"], x, 0.2])
                q = gripper.quat_from_matrix(gripper.rot_x(math.pi))
                a, b = (episode.build_plan(s, g, q) for s in (fixed, touch))
                assert a.plan_hash() == b.plan_hash()
                p0, q0 = a.tool0_at(0)
                np.testing.assert_allclose(p0, n21_rows.start_tool0_m(row["start_pose"]))
                np.testing.assert_allclose(gripper.matrix_from_quat(q0),
                                           gripper.rot_z(row["start_pose"]["yaw_offset_rad"]) @ gripper.matrix_from_quat(q),
                                           atol=1e-14)
                p1, q1 = a.tool0_at(a.phase_start_s("close"))
                np.testing.assert_allclose(p1, g)
                np.testing.assert_allclose(q1, q)
    assert len(bound) == 120
    run_episode.main(["--card", "tofu_g1", "--mesh", "unused", "--plan", "pgt3_full", "--policy", n21.BASELINES[0],
                      "--start-row", "legacy-probe", "--max-sim-s", ".034", "--out", str(tmp_path / "legacy")])
    assert "n21_row" not in bound[-1]


@pytest.mark.parametrize("args", [[], ["--start-row", "n21-11"], ["--start-row", "n21-01", "--yaw-deg", "0"]])
def test_unbound_or_overridden_n21_row_rejected(tmp_path, args):
    dest = tmp_path / "new-run"
    with pytest.raises(SystemExit):
        run_episode.main(["--card", "unused", "--mesh", "unused", "--out", str(dest),
                          "--plan", "pgt3_full", "--policy", n21.BASELINES[0], *args])
    assert not dest.exists()
