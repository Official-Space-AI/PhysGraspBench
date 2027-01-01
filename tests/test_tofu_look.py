"""The look of PG-T1 to PG-T3's pictures: what is drawn, and its part of the signatures."""

import hashlib
import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import rollout, scene, tasks
from spaceai_benchmark.runner import gripper, look, plate_cell, tofu_look

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

from spaceai_benchmark.runner import cards, tofu_cameras  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = plate_cell.to_runner(0.0, 0.0, scene.PLATE.bottom_z_m)[2]
BLOCK = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * [0.018, 0.018, 0.028]
BLOCK_FACES = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])


def cell(**kw):
    return tofu_cameras.DrawnCell(BLOCK, BLOCK_FACES, device="cpu", **kw)


def shapes(drawn):
    """{label: [(vertices in the runner frame, triangles)]} of the still shapes of a drawn cell."""
    m, out = drawn.model, {}
    for i, name in enumerate(m.shape_label):
        if m.shape_body.numpy()[i] < 0:
            x = m.shape_transform.numpy()[i]
            v = np.asarray(m.shape_source[i].vertices) @ gripper.matrix_from_quat(x[3:]).T + x[:3]
            out.setdefault(name, []).append((v, np.asarray(m.shape_source[i].indices).reshape(-1, 3)))
    return out


def test_the_look_is_in_the_signature_and_follows_what_is_drawn(monkeypatch):
    """The demonstrations' pictures and every run name this hash (redraw.json, run.json): with another they are other pictures."""
    was = tofu_look.declared()
    assert was == {"name": "kitchen", "sha256": "cf8f7f95eb288fbf8933be0d8c98c334a0239f13d93fa2de430b1182be0a3c3f"}
    assert rollout.sensors_part(was)["look"] == was
    seen = {was["sha256"]}
    for target, name, value in ((tofu_look, "BOARD_AT", (0.3, 0.2)), (look, "KEY_RGB", (0.5, 0.5, 0.5)),
                                (look, "MATERIALS", {**look.MATERIALS, "arm": look.Material((1.0, 0.0, 0.0))})):
        with monkeypatch.context() as m:
            m.setattr(target, name, value)
            seen.add(tofu_look.declared()["sha256"])
    assert len(seen) == 4 and tofu_look.declared() == was


def test_the_shapes_are_those_the_look_declares():
    """Another hash means another picture: raise tofu_look.SHAPES, so that the signatures change with it."""
    h = hashlib.sha256()
    for name, parts in sorted(shapes(cell()).items()):
        for v, f in parts:
            h.update(name.encode() + np.floor(v * 1.0e4 + 0.3137).astype(np.int32).tobytes() + f.astype(np.int32).tobytes())
    assert (tofu_look.SHAPES, h.hexdigest()[:16]) == (1, "201fe507b070195a")


def test_the_grades_look_the_same():
    """They have one mesh, and nothing else of an object reaches the drawing: the same surface in the same state is the same picture."""
    ids = {o.id for t in tasks.TASKS for o in t.objects}
    assert ids == {"tofu_g1", "tofu_g2", "tofu_g3"}
    paths = [ROOT / "frozen" / "cards" / f"{i}.toml" for i in sorted(ids)]
    assert len({cards.load_card(p)["mesh_sha256"] for p in paths}) == 1
    asked = {name for f in (tofu_cameras.DrawnCell.__init__, tofu_cameras.TofuCameras.__init__, tofu_cameras.episode_cameras)
             for name in inspect.signature(f).parameters}
    assert not asked & {"card", "grade", "s", "settings", "object_id", "limit"}


def test_the_print_moves_with_the_surface():
    """Every drawn vertex is one of the surface's and keeps its place on the texture, whatever the state."""
    surface, drawn = tofu_cameras.ObjectLook(BLOCK, BLOCK_FACES), cell()
    assert (surface.parent[surface.faces] == BLOCK_FACES).all()
    assert (surface.uv >= 0).all() and (surface.uv <= 1).all()
    squeezed = BLOCK * [0.8, 1.1, 1.0] + [0.01, 0.0, 0.1]
    drawn.pose(squeezed, np.tile([0, 0, 0, 0, 0, 0, 1.0], (len(drawn._body), 1)))
    assert np.allclose(drawn.state.particle_q.numpy(), squeezed, atol=1e-6)


def test_what_is_simulated_is_drawn_where_it_is():
    p, got = scene.PLATE, shapes(cell())
    cx, cy, _ = plate_cell.to_runner(*p.centre_xy_m, 0.0)
    floor, rim = got["plate_floor"][0][0], got["plate_rim"][0][0]
    r = np.hypot(floor[:, 0] - cx, floor[:, 1] - cy)
    assert floor[:, 2] == pytest.approx(0.0) and r.max() == pytest.approx(p.radius_m)
    r = np.hypot(rim[:, 0] - cx, rim[:, 1] - cy)
    corner = 1.0 / math.cos(math.pi / plate_cell.RIM_SEGMENTS)
    assert (r.min(), r.max()) == (pytest.approx(p.inner_radius_m * corner), pytest.approx(p.radius_m * corner))
    assert (rim[:, 2].min(), rim[:, 2].max()) == (pytest.approx(0.0, abs=1e-7), pytest.approx(p.rim_top_z_m - p.floor_top_z_m))
    assert got["plate_side"][0][0][:, 2].min() == pytest.approx(BENCH)
    assert got["counter"][0][0][:, 2].max() == pytest.approx(BENCH)


def test_board_and_knife_stand_beside_the_plate_on_the_counter():
    p, got = scene.PLATE, shapes(cell())
    cx, cy, _ = plate_cell.to_runner(*p.centre_xy_m, 0.0)
    board, knife = got["board"][0][0], np.concatenate([got[k][0][0] for k in ("blade", "handle", "rivets")])
    assert board[:, 2].min() == pytest.approx(BENCH)
    assert knife[:, 2].min() == pytest.approx(BENCH + tofu_look.BOARD_SIZE_M[2], abs=5e-4)
    assert np.hypot(board[:, 0] - cx, board[:, 1] - cy).min() > p.radius_m + 0.03
    c, s = math.cos(tofu_look.BOARD_YAW), math.sin(tofu_look.BOARD_YAW)
    on = (knife[:, :2] - tofu_look.BOARD_AT) @ np.array([[c, -s], [s, c]])
    assert (np.abs(on) < np.array(tofu_look.BOARD_SIZE_M[:2]) / 2).all()
    assert not [f for f in scene.FIXTURES if f.name in ("board", "knife")]
