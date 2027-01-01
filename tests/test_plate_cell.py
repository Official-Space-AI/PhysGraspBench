"""plate_cell_v1 in the runner frame (Newton-free)."""

import math

import numpy as np
import pytest

from spaceai_benchmark import scene
from spaceai_benchmark.runner import arm_ik, n21_rows, plate_cell
from spaceai_benchmark.runner.cameras import design_to_runner


def by_name():
    return {p.name: p for p in plate_cell.pieces()}


def test_plate_floor_top_is_the_runner_origin_plane():
    floor = by_name()["plate_floor"]
    assert floor.kind == "cylinder" and floor.group == "plate"
    assert floor.centre[2] + floor.half[2] == pytest.approx(0.0, abs=1e-12)
    assert floor.centre[2] - floor.half[2] == pytest.approx(scene.PLATE.bottom_z_m - scene.PLATE.floor_top_z_m)
    assert floor.half[0] == scene.PLATE.radius_m
    # The plate centre is 0.05 m from the pick point on the carry axis (runner +y).
    np.testing.assert_allclose(floor.centre[:2], [0.0, 0.05], atol=1e-12)


def _inside(piece, point, tol=1e-12):
    c, h = np.asarray(piece.centre), np.asarray(piece.half)
    ca, sa = math.cos(piece.yaw_rad), math.sin(piece.yaw_rad)
    d = np.asarray(point) - c
    local = np.array([ca * d[0] + sa * d[1], -sa * d[0] + ca * d[1], d[2]])
    return bool(np.all(np.abs(local) <= h + tol))


def test_rim_is_a_closed_ring_from_the_inner_radius_to_the_edge():
    pieces = by_name()
    rims = [p for n, p in pieces.items() if n.startswith("rim_")]
    assert len(rims) == plate_cell.RIM_SEGMENTS == 32
    cx, cy = pieces["plate_floor"].centre[:2]
    rim_h = scene.PLATE.rim_top_z_m - scene.PLATE.floor_top_z_m
    for r in rims:
        assert r.group == "plate"
        assert r.centre[2] - r.half[2] == pytest.approx(0.0, abs=1e-12)
        assert r.centre[2] + r.half[2] == pytest.approx(rim_h)
    # The inner faces are flat, a 32-gon whose faces touch the inner radius: no gap from its corners to the edge.
    corner = scene.PLATE.inner_radius_m / math.cos(math.pi / 32)
    for a in np.linspace(0.0, 2 * math.pi, 721):
        for rad in (corner + 1e-6, 0.1225, scene.PLATE.radius_m - 1e-6):
            pt = (cx + rad * math.cos(a), cy + rad * math.sin(a), 0.5 * rim_h)
            assert any(_inside(r, pt) for r in rims), (a, rad)
        # and nothing of the rim inside the inner radius.
        r = scene.PLATE.inner_radius_m - 1e-6
        assert not any(_inside(rim, (cx + r * math.cos(a), cy + r * math.sin(a), 0.5 * rim_h)) for rim in rims)


def test_groups_and_scenery():
    pieces = by_name()
    colliding = {n for n, p in pieces.items() if p.group}
    assert {p.group for p in pieces.values() if p.group} == set(plate_cell.GROUPS)
    assert colliding == {"plate_floor", "table", "photo_box_floor"} | {f"rim_{k:02d}" for k in range(32)}
    for n in ("mount_plate", "panel_back", "panel_side"):
        assert pieces[n].group is None


def test_cell_boxes_match_the_arm_gate_and_the_plate_sits_on_the_box_floor():
    pieces = by_name()
    t = arm_ik.runner_from_base_transform()
    for name, (lo, hi) in arm_ik.cell_boxes().items():
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        r = corners @ t[:3, :3].T + t[:3, 3]
        p = pieces[name]
        np.testing.assert_allclose(r.min(axis=0), np.subtract(p.centre, p.half), atol=1e-12)
        np.testing.assert_allclose(r.max(axis=0), np.add(p.centre, p.half), atol=1e-12)
    floor, box = pieces["plate_floor"], pieces["photo_box_floor"]
    assert box.centre[2] + box.half[2] == pytest.approx(floor.centre[2] - floor.half[2])
    # The table top stands 0.055 m above the plate floor, beside the photo box.
    table = pieces["table"]
    assert table.centre[2] + table.half[2] == pytest.approx(-0.016 + 0.071)


def test_every_n21_pick_and_place_is_on_the_plate_floor():
    floor = by_name()["plate_floor"]
    rows, _ = n21_rows.load()
    for row in rows.values():
        xy = design_to_runner((*row["pick_xy_jitter_m"], 0.0))[:2]
        for carry in (0.0, scene.CARRY_M):
            d = np.linalg.norm(xy + [0.0, carry] - np.asarray(floor.centre[:2]))
            assert d < scene.PLATE.inner_radius_m - 0.02


def test_record_is_stable_and_follows_the_geometry(monkeypatch):
    a = plate_cell.record()
    assert a == plate_cell.record() and a["name"] == "plate_cell_v1"
    monkeypatch.setattr(plate_cell, "RIM_SEGMENTS", 24)
    assert plate_cell.record()["pieces_sha256"] != a["pieces_sha256"]
