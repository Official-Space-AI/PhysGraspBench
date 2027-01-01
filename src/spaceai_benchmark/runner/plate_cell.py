"""plate_cell_v1 in the runner frame: the plate, the table, the photo box, Newton-free.

The pieces follow PhysGraspGen's `plate_cell_layout` (main 8cec21ed): the plate floor is a cylinder whose top is the
inner floor, the rim is a ring of 32 short boxes, and the table and the photo box floor are boxes. Those collide with
the object only (the pads never collide with static shapes). The mounting plate and the two panels of the photo box collide
with nothing; the panels are not in the pictures (tofu_look.py), but the arm paths keep clear of them. Every colliding shape
uses the object card's contact setting (scene.LAYOUT.surface_friction).

Runner frame: the robot base frame turned +90 deg about z, origin at the nominal pick point on the plate floor, so
the plate floor's top is z = 0.
"""

import math
from dataclasses import dataclass

from .. import scene, signature

RIM_SEGMENTS = 32
# Contact groups: every shape of a group is one record slot and one contact.non_pad body.
GROUPS = ("plate", "table", "photo_box_floor")


@dataclass(frozen=True)
class Piece:
    name: str
    kind: str          # "box" or "cylinder" (half = (radius, radius, half height))
    centre: tuple      # runner frame [m]
    half: tuple        # half extents [m]
    yaw_rad: float = 0.0
    group: str = None  # contact group, None for scenery that collides with nothing


def to_runner(x, y, z):
    """A design base-frame point in the runner frame."""
    ox, oy = scene.PICK_XY_M
    return (-(y - oy), x - ox, z - scene.PLATE.floor_top_z_m)


def _box(name, lo, hi, group):
    """An axis-aligned base-frame box; the quarter turn keeps it axis-aligned and swaps x and y."""
    a, b = to_runner(*lo), to_runner(*hi)
    lo_r = [min(u, v) for u, v in zip(a, b)]
    hi_r = [max(u, v) for u, v in zip(a, b)]
    return Piece(name, "box", tuple(0.5 * (u + v) for u, v in zip(lo_r, hi_r)),
                 tuple(0.5 * (v - u) for u, v in zip(lo_r, hi_r)), group=group)


def pieces():
    out = []
    for f in scene.FIXTURES:
        d = dict(f.bounds_m)
        z = (d["top_z"] - 0.80, d["top_z"]) if "top_z" in d else d["z"]
        out.append(_box(f.name, (d["x"][0], d["y"][0], z[0]), (d["x"][1], d["y"][1], z[1]),
                        f.name if f.collides_with == "object" else None))
    p = scene.PLATE
    cx, cy, _ = to_runner(*p.centre_xy_m, 0.0)
    out.append(Piece("plate_floor", "cylinder", (cx, cy, 0.5 * (p.bottom_z_m + p.floor_top_z_m) - p.floor_top_z_m),
                     (p.radius_m, p.radius_m, 0.5 * (p.floor_top_z_m - p.bottom_z_m)), group="plate"))
    rim_w = p.radius_m - p.inner_radius_m
    mid_r = p.radius_m - 0.5 * rim_w
    # Each segment spans its arc's chord at the mid radius, lengthened to close the gap at the inner edge.
    seg_half = (mid_r + 0.5 * rim_w) * math.tan(math.pi / RIM_SEGMENTS)
    z = 0.5 * (p.rim_top_z_m - p.floor_top_z_m)
    for k in range(RIM_SEGMENTS):
        a = 2.0 * math.pi * k / RIM_SEGMENTS
        out.append(Piece(f"rim_{k:02d}", "box", (cx + mid_r * math.cos(a), cy + mid_r * math.sin(a), z),
                         (0.5 * rim_w, seg_half, z), yaw_rad=a, group="plate"))
    return out


def record():
    """The cell as the evaluation signature and the settled-state key see it."""
    rows = [{"name": c.name, "kind": c.kind, "centre_m": [round(v, 9) for v in c.centre],
             "half_m": [round(v, 9) for v in c.half], "yaw_rad": round(c.yaw_rad, 12), "group": c.group}
            for c in pieces()]
    return {"name": "plate_cell_v1", "pieces_sha256": signature.signature(rows), "colliding_groups": list(GROUPS),
            "rim_segments": RIM_SEGMENTS}
