import itertools
import json
import shutil

import numpy as np
import pytest

from spaceai_benchmark import meshes

# Corners and the centre of the axis-scale box of the start-state rows, and two draws inside it.
SCALES = [s for s in itertools.product((0.95, 1.05), repeat=3)] + [(1.0, 1.0, 1.0), (0.97, 1.03, 1.01), (1.049, 0.951, 1.0)]


@pytest.fixture(scope="module")
def tofu():
    return meshes.load("tofu_piece")


def test_tofu_is_registered_as_measured(tofu):
    assert "tofu_piece" in meshes.registered()
    assert tofu.sha256 == "b3cfafbc3faed039adef22344214c62f3a07c818fe6a4e1c262e1acc4f3eb5fb"
    assert tofu.vertices.shape == (1046, 3) and tofu.tets.shape == (4947, 4)
    assert np.allclose(tofu.extent_m * 1e3, [24.11, 18.40, 26.30], atol=0.01)
    assert abs(tofu.volume_m3 * 1e6 - 11.655) < 0.001
    assert tofu.closing_axis == "y"
    # At the tofu cards' density the mesh weighs 13.29 g, the nominal mass of the object rows.
    assert abs(meshes.mass_kg(tofu, (1, 1, 1), 1140.0) * 1e3 - 13.287) < 0.001
    assert abs(meshes.width_across_m(tofu, (1, 1, 1)) - 0.0184) < 1e-5


@pytest.mark.parametrize("s", SCALES)
def test_rest_mesh_keeps_tets_and_follows_the_scale(tofu, s):
    v = meshes.rest_mesh(tofu, s)
    report = meshes.check_rest_mesh(tofu, v, s)
    assert v.dtype == np.float32 and v.shape == tofu.vertices.shape
    assert abs(report["volume_rel_error"]) <= meshes.REL_TOL
    assert report["extent_rel_error_max"] <= meshes.REL_TOL
    # Every tet, not only the total, scales by the product: computed in float64 so only the scaling itself is tested.
    v64 = tofu.vertices.astype(np.float64)
    centre = 0.5 * (v64.min(axis=0) + v64.max(axis=0))
    ratio = meshes.tet_volumes(centre + (v64 - centre) * np.array(s), tofu.tets) / meshes.tet_volumes(v64, tofu.tets)
    assert np.allclose(ratio, np.prod(s), rtol=1e-12, atol=0.0)
    # The float32 rest mesh is that float64 mesh rounded, so the runner gets the same numbers on every machine.
    assert np.array_equal(v, (centre + (v64 - centre) * np.array(s)).astype(np.float32))
    assert meshes.mass_kg(tofu, s, 1140.0) == pytest.approx(1140.0 * tofu.volume_m3 * np.prod(s), rel=1e-15)
    assert meshes.width_across_m(tofu, s) == pytest.approx(tofu.extent_m[1] * s[1], rel=1e-15)


def test_rest_mesh_keeps_the_box_centre(tofu):
    v = meshes.rest_mesh(tofu, (1.05, 0.95, 1.02)).astype(np.float64)
    v0 = tofu.vertices.astype(np.float64)
    assert np.allclose(0.5 * (v.min(0) + v.max(0)), 0.5 * (v0.min(0) + v0.max(0)), atol=1e-9)


def test_axis_scale_forms_and_refusals(tofu):
    a = meshes.rest_mesh(tofu, {"x": 1.02, "y": 0.98, "z": 1.0})
    b = meshes.rest_mesh(tofu, [1.02, 0.98, 1.0])
    assert np.array_equal(a, b)
    for bad in ([1.0, 1.0], [1.0, 0.0, 1.0], [1.0, -1.0, 1.0], [1.0, float("nan"), 1.0], {"x": 1.0, "y": 1.0}):
        with pytest.raises(ValueError):
            meshes.rest_mesh(tofu, bad)


def test_rest_mesh_digest(tofu):
    one = meshes.rest_mesh(tofu, (1.0, 1.0, 1.0))
    assert np.array_equal(one, tofu.vertices)
    d1 = meshes.rest_mesh_sha256(one, tofu.tets)
    assert d1 == meshes.rest_mesh_sha256(tofu.vertices.copy(), tofu.tets.copy())
    assert d1 != meshes.rest_mesh_sha256(meshes.rest_mesh(tofu, (1.0, 1.0 + 1e-6, 1.0)), tofu.tets)


def test_check_refuses_a_wrong_rest_mesh(tofu):
    s = (1.0, 1.02, 1.0)
    v = meshes.rest_mesh(tofu, s)
    with pytest.raises(meshes.RestMeshError):
        meshes.check_rest_mesh(tofu, v, (1.0, 1.0, 1.0))  # scale on record does not match the mesh
    with pytest.raises(meshes.RestMeshError):
        meshes.check_rest_mesh(tofu, v[:-1], s)  # a vertex missing
    flipped = meshes.rest_mesh(tofu, s).copy()
    flipped[:, 0] *= -1.0  # a mirror inverts every tet, though volume and extent stay the same
    with pytest.raises(meshes.RestMeshError):
        meshes.check_rest_mesh(tofu, flipped, s)


def test_load_refuses_a_changed_file_or_manifest(tmp_path):
    for name in ("tofu_piece.npz", "tofu_piece.json"):
        shutil.copy(meshes.DATA_DIR / name, tmp_path / name)
    meshes.load("tofu_piece", tmp_path)
    data = bytearray((tmp_path / "tofu_piece.npz").read_bytes())
    data[-100] ^= 0xFF
    (tmp_path / "tofu_piece.npz").write_bytes(bytes(data))
    with pytest.raises(meshes.MeshChanged):
        meshes.load("tofu_piece", tmp_path)
    shutil.copy(meshes.DATA_DIR / "tofu_piece.npz", tmp_path / "tofu_piece.npz")
    manifest = json.loads((tmp_path / "tofu_piece.json").read_text())
    manifest["volume_m3"] *= 1.001
    (tmp_path / "tofu_piece.json").write_text(json.dumps(manifest))
    with pytest.raises(meshes.MeshChanged):
        meshes.load("tofu_piece", tmp_path)
