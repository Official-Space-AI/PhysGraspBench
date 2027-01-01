"""The render state of a run: the object's surface, the per-step snapshots and the self-contained scene file."""

import json

import numpy as np
import pytest

from spaceai_benchmark import meshes
from spaceai_benchmark.runner import gripper, plate_cell, render_file


def test_the_surface_of_the_tofu_is_closed_and_faces_out():
    asset = meshes.load("tofu_piece")
    v = np.asarray(asset.vertices, dtype=np.float64)
    faces = render_file.surface_triangles(v, asset.tets)
    a, b, c = (v[faces[:, i]] for i in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    p = v[np.asarray(asset.tets).reshape(-1, 4)]
    tets = np.abs(np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))).sum() / 6.0
    assert volume == pytest.approx(tets, rel=1e-9)      # outward faces only give the tets' volume with its sign
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()


def test_the_scene_file_holds_what_a_renderer_needs(tmp_path):
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    snaps = render_file.Snapshots(rest, [[0, 1, 2, 3]])
    body = [(np.array([0.0, 0.0, 0.1 * i]), np.array([0.0, 0.0, 0.0, 1.0])) for i in range(len(snaps.names))]
    n, sub = 3, 4
    for k in range(n + 1):
        snaps.add(k / 30, rest + k, body, None, 0.05 - 0.01 * k)
    with pytest.raises(ValueError, match="body poses"):
        snaps.add(1.0, rest, body[:-1], None, 0.0)
    run = tmp_path / "demo-05000"
    run.mkdir()
    assert snaps.write(run)["frames"] == n + 1
    force = np.arange(n * sub * 2, dtype=float).reshape(-1, 2)
    np.savez(run / "fields.npz", phase_names=np.array(["close", "search"]), phase_index=np.repeat([1, 0, 0], sub),
             t_s=np.arange(n * sub) / 120, width_planned_m=np.full(n * sub, 0.05), touch_obs_n=np.zeros((n, 2)),
             **{"force.jaw_normal_substeps_n": force})
    (run / "run.json").write_text(json.dumps({
        "settings": {"run": {"limit": {"limit_n": [0.8, 1.6, 2.9]}}, "demo_start": {"seed": 5000},
                     "object": {"card": "tofu_g1"}, "engine": {}, "control": {"policy_hz": 30}},
        "result": {"placed": True}, "device": {"gpu": "x"}, "manifest": {"code_commit": "abc"}}))
    info = render_file.scene_file(run, tmp_path / "scene.npz")
    assert info == {"frames": n + 1, "vertices": 4, "seed": 5000, "object": "tofu_g1"}
    with np.load(tmp_path / "scene.npz", allow_pickle=False) as z:
        assert z["object_vertices_m"].shape == (n + 1, 4, 3) and z["object_faces"].shape == (4, 3)
        assert np.array_equal(z["force_jaw_n"], np.vstack([[0, 0], force[[3, 7, 11]]]))
        assert z["phase"].tolist() == ["search", "search", "close", "close"]
        for name in z["body_names"].tolist():
            if name not in render_file.PADS:
                assert z[f"mesh/{name}/vertices_m"].shape[1] == 3
        assert z["pad_box_size_m"].tolist() == list(gripper.PAD_BOX_SIZE_M)
        assert len(z["cell_names"]) == len(plate_cell.pieces())
        assert json.loads(str(z["info_json"]))["seed"] == 5000


def test_a_snapshot_keeps_the_state_of_its_own_moment():
    live = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    snaps = render_file.Snapshots(live.copy(), [[0, 1, 2, 3]])
    body = [(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))] * len(snaps.names)
    snaps.add(0.0, live, body, None, 0.05)
    then = live.copy()
    live += 1.0                 # what a CPU run does to the array behind `scene.particles()`
    snaps.add(1 / 30, live, body, None, 0.05)
    assert np.array_equal(snaps.vertices[0], then) and np.array_equal(snaps.vertices[1], then + 1.0)
