"""The plate cell of PG-T1 to PG-T3 on a bright kitchen counter, drawn for rgb.front and rgb.wrist with the values of tofu_look.py.

What the cameras see is a Newton model of its own without a solver: the object's surface triangles, the
simulated cell in its simulated shape and place, the gripper, the arm, and the counter, wall, board and knife, which nothing collides
with. The state of an episode is copied into it before each picture, so drawing cannot change the physics, and a saved motion gives the
pictures of the run itself.

The object's look knows nothing of its grade: `ObjectLook` takes the rest surface alone, and every object has the same texture. The
texture lies on the rest surface and moves with its triangles.
"""

import functools
import json
import math
from pathlib import Path

import numpy as np
import warp as wp

from .. import scene as scene_spec
from . import arm_plan, gripper, look, plate_cell, render_file, robot_meshes, sim
from .cameras import FRONT, CameraRig
from .tofu_look import (BENCH_SPAN_M, BLADE_M, BOARD_AT, BOARD_CORNER_M, BOARD_HOLE, BOARD_SIZE_M, BOARD_YAW, COUNTER_THICK_M, COUNTER_X, COUNTER_Y,
                        HANDLE_M, HANDLE_SRGB, KNIFE_AT, KNIFE_YAW, LOOK_FILE, PLATE_SPAN_M, STEEL_SRGB, TILE_MARGIN, TILES, WALL_SPAN_M, WALL_TOP_Z,
                        WALL_Y, drawn)


@functools.lru_cache(maxsize=None)
def picture(name):
    """uint8 [n, m, 3], made by tools/tofu_look/textures.py."""
    with np.load(LOOK_FILE) as z:
        return z[name]


class ObjectLook:
    """Drawn vertices of the object's surface: one for every surface vertex and side of the block it shows on, with its texture place."""

    def __init__(self, rest, faces):
        v, f = np.asarray(rest, dtype=np.float64), np.asarray(faces, dtype=np.int64)
        lo, hi = v.min(axis=0), v.max(axis=0)
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        axis = np.abs(n).argmax(axis=1)
        side = 2 * axis + (n[np.arange(len(f)), axis] < 0)
        pairs, index = np.unique(np.stack([f.ravel(), np.repeat(side, 3)], axis=1), axis=0, return_inverse=True)
        self.parent, s = pairs[:, 0], pairs[:, 1]
        self.faces = index.reshape(-1, 3)
        at = (v[self.parent] - lo) / (hi - lo)
        across, up = np.array([[1, 2], [0, 2], [0, 1]])[s // 2].T
        uv = np.stack([at[np.arange(len(s)), across], at[np.arange(len(s)), up]], axis=1)
        uv = TILE_MARGIN + (1 - 2 * TILE_MARGIN) * uv
        self.uv = (uv + np.stack([s % TILES[0], s // TILES[0]], axis=1)) / TILES


def lathe(profile, sides=96):
    """Vertices, triangles and normals of a profile [(radius, z), ...] turned about z; the profile runs so that its left side is outside."""
    p = np.asarray(profile, dtype=np.float64)
    a = np.linspace(0.0, 2.0 * math.pi, sides + 1)
    v = np.stack([np.outer(np.cos(a), p[:, 0]), np.outer(np.sin(a), p[:, 0]), np.tile(p[:, 1], (sides + 1, 1))], axis=-1)
    d = np.gradient(p, axis=0)
    n = np.stack([d[:, 1], -d[:, 0]], axis=1) / np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    nn = np.stack([np.outer(np.cos(a), n[:, 0]), np.outer(np.sin(a), n[:, 0]), np.tile(n[:, 1], (sides + 1, 1))], axis=-1)
    m = len(p)
    i, j = np.meshgrid(np.arange(sides), np.arange(m - 1), indexing="ij")
    q = (i * m + j).ravel()
    f = np.concatenate([np.stack([q, q + m, q + m + 1], axis=1), np.stack([q, q + m + 1, q + 1], axis=1)])
    return v.reshape(-1, 3), f, nn.reshape(-1, 3)


def ring(inner, outer, z0, z1, sides):
    """The rim: what the `sides` boxes of plate_cell cover together, a ring between two polygons whose flats are `inner` and `outer` away."""
    a = 2.0 * math.pi * (np.arange(sides + 1) + 0.5) / sides
    u = np.stack([np.cos(a), np.sin(a)], axis=1) / math.cos(math.pi / sides)
    v, f = [], []
    for k in range(sides):
        (a0, a1), (b0, b1) = (inner * u[k:k + 2]), (outer * u[k:k + 2])
        for quad in (((a0, z1), (b0, z1), (b1, z1), (a1, z1)), ((b0, z0), (b1, z0), (b1, z1), (b0, z1)), ((a1, z0), (a0, z0), (a0, z1), (a1, z1))):
            n = len(v)
            v += [(*xy, z) for xy, z in quad]
            f += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    return np.array(v), np.array(f)


def slab(half):
    """A box with 24 vertices, one side after the other, and the place of each vertex on its own side [m]."""
    v, f, uv = [], [], []
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        for sign in (1, -1):
            n = len(v)
            for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[axis], p[a], p[b] = sign * half[axis], s * half[a], t * half[b]
                v.append(p)
                uv.append((p[a], p[b]))
            flip = (sign > 0) != (axis != 1)
            quad = [(0, 1, 2), (0, 2, 3)]
            f += [tuple(n + i for i in (t[::-1] if flip else t)) for t in quad]
    return np.array(v), np.array(f), np.array(uv)


def board():
    """The cutting board, its lower side at z = 0: a round-cornered slab with a hole. Vertices, triangles and texture places."""
    lx, ly, lz = BOARD_SIZE_M
    r, bevel, (c, r_hole) = BOARD_CORNER_M, 0.0015, BOARD_HOLE
    corners = np.array([(0.5 * lx - r, 0.5 * ly - r), (r - 0.5 * lx, 0.5 * ly - r), (r - 0.5 * lx, r - 0.5 * ly), (0.5 * lx - r, r - 0.5 * ly)])
    out, normal = [], []
    for k in range(4):
        a = np.linspace(0.5 * math.pi * k, 0.5 * math.pi * (k + 1), 13)
        d = np.stack([np.cos(a), np.sin(a)], axis=1)
        arc = corners[k] + r * d
        nxt = corners[(k + 1) % 4] + r * d[-1]
        t = np.linspace(0.0, 1.0, 26)[1:-1, None]
        out += [arc, (1 - t) * arc[-1] + t * nxt]
        normal += [d, np.tile(d[-1], (len(t), 1))]
    out, normal = np.concatenate(out), np.concatenate(normal)
    to_hole = (out - c) / np.linalg.norm(out - c, axis=1, keepdims=True)
    rings = [(c + r_hole * to_hole, 0.0), (c + r_hole * to_hole, lz), (out - bevel * normal, lz), (out, lz - bevel), (out, 0.0)]
    n = len(out)
    v = np.concatenate([np.column_stack([xy, np.full(n, z)]) for xy, z in rings])
    k = np.arange(n)
    q = [(j * n + k, (j + 1) * n + k, (j + 1) * n + (k + 1) % n, j * n + (k + 1) % n) for j in range(len(rings) - 1)]
    f = np.concatenate([np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)]) for a, b, c, d in q])
    return v, f, v[:, :2] / np.array([lx, ly]) + 0.5


def blade():
    """The knife's blade, its heel at x = 0, its back at y = 0, its edge towards +y, lying with the point on z = 0."""
    length, height, thick = BLADE_M
    u = np.linspace(0.0, 1.0, 25)
    back = 0.10 * height * u**3
    edge = back + (height - back) * np.where(u < 1.0, (1.0 - u**3.2) ** 0.8, 0.0)
    bevel = back + 0.80 * (edge - back)
    mid = 0.0055 - 0.0045 * u
    v, uv = [], []
    for y, half in ((back, 0.5 * thick), (bevel, 0.4 * thick), (edge, 0.0)):
        for sign in (1, -1):
            v.append(np.stack([length * u, y, mid + sign * half], axis=1))
            uv.append(np.stack([u, 1.0 - y / height], axis=1))
    n, k = len(u), np.arange(len(u) - 1)
    f = []
    for a, b in ((0, 2), (2, 4), (5, 3), (3, 1), (1, 0)):
        i, j = a * n + k, b * n + k
        f += [np.stack([i, i + 1, j + 1], axis=1), np.stack([i, j + 1, j], axis=1)]
    return np.concatenate(v), np.concatenate(f), np.concatenate(uv)


def handle(n=28):
    """The knife's handle from the heel of the blade towards -x, on z = 0. Vertices, triangles and the three rivets on its upper side."""
    t = np.array([0.0, 0.0, 0.10, 0.25, 0.45, 0.65, 0.82, 0.93, 0.98, 1.0, 1.0])
    wide = np.interp(t, [0.0, 0.25, 0.55, 0.85, 0.95, 1.0], [0.0105, 0.0125, 0.0115, 0.0135, 0.0125, 0.0085])
    high = np.interp(t, [0.0, 0.2, 0.9, 1.0], [0.0055, 0.0080, 0.0090, 0.0070])
    middle = 0.0125 + 0.003 * t**2
    scale = np.ones(len(t))
    scale[[0, -1]] = 1.0e-3         # closed ends
    a = 2.0 * math.pi * np.arange(n) / n
    y, z = (np.sign(g) * np.abs(g) ** (2.0 / 2.8) for g in (np.cos(a), np.sin(a)))
    v = np.stack([np.repeat(-HANDLE_M * t[:, None], n, axis=1), middle[:, None] + np.outer(scale * wide, y), high[:, None] + np.outer(scale * high, z)],
                 axis=-1).reshape(-1, 3)
    j, k = (g.ravel() for g in np.meshgrid(np.arange(len(t) - 1), np.arange(n), indexing="ij"))
    i0, i1, i2, i3 = j * n + k, (j + 1) * n + k, (j + 1) * n + (k + 1) % n, j * n + (k + 1) % n
    f = np.concatenate([np.stack([i0, i1, i2], axis=1), np.stack([i0, i2, i3], axis=1)])
    dots, tris = [], []
    for at in (0.20, 0.50, 0.80):
        ring = 0.0033 * np.stack([np.cos(a), np.sin(a), 0 * a], axis=1)
        centre = np.array([-HANDLE_M * at, np.interp(at, t, middle), 2.0 * np.interp(at, t, high) + 0.0004])
        m = len(dots) * (n + 1)
        dots.append(np.concatenate([[centre], centre + ring]))
        tris += [(m, m + 1 + q, m + 1 + (q + 1) % n) for q in range(n)]
    return v, f, np.concatenate(dots), np.array(tris)


def props(bench):
    """[(name, vertices in the runner frame, triangles, colour, texture places, texture)] of the board and the knife."""

    def turned(v, yaw, at, z):
        c, s = math.cos(yaw), math.sin(yaw)
        return np.stack([c * v[:, 0] - s * v[:, 1] + at[0], s * v[:, 0] + c * v[:, 1] + at[1], v[:, 2] + z], axis=1)

    def on_board(v):
        middle = np.array([0.5 * (BLADE_M[0] - HANDLE_M), 0.5 * BLADE_M[1], 0.0])
        return turned(turned(v - middle, KNIFE_YAW, KNIFE_AT, BOARD_SIZE_M[2]), BOARD_YAW, BOARD_AT, bench)

    white = (1.0, 1.0, 1.0)
    v, f, uv = board()
    v_blade, f_blade, uv_blade = blade()
    v_handle, f_handle, v_rivet, f_rivet = handle()
    return [("board", turned(v, BOARD_YAW, BOARD_AT, bench), f, white, uv, "board"),
            ("blade", on_board(v_blade), f_blade, white, uv_blade, "steel"),
            ("handle", on_board(v_handle), f_handle, HANDLE_SRGB, None, None),
            ("rivets", on_board(v_rivet), f_rivet, STEEL_SRGB, None, None)]


class DrawnCell:
    """What the cameras of a plate cell episode see. Each episode has its own: where a ray meets two surfaces at one distance, the colour depends
    on what else is in the model, and one level in one pixel is enough for the commands of a learned policy to part."""

    def __init__(self, rest, faces, arm=True, device=None, source=None):
        """`source`: the runner's scene this one follows (`follow`); without one it is posed by hand (`pose`)."""
        import newton

        b = newton.ModelBuilder()
        surface = ObjectLook(rest, faces)
        n = len(rest)
        b.add_particles(pos=np.asarray(rest, dtype=float).tolist(), vel=[(0.0, 0.0, 0.0)] * n, mass=[1.0] * n, radius=[0.0] * n)
        b.add_deformable_visual_mesh(np.asarray(rest)[surface.parent], surface.faces.reshape(-1), kind="particle", parent=surface.parent,
                                     uvs=surface.uv.astype(np.float32), texture=picture("tofu"), label="object")
        self.colors = {}
        seen = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False)

        def add(name, verts, tris, color=(1.0, 1.0, 1.0), uv=None, texture=None, normals=None, at=(0.0, 0.0, 0.0), yaw=0.0):
            mesh = newton.Mesh(np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int32).reshape(-1), compute_inertia=False,
                               normals=normals, uvs=None if uv is None else np.asarray(uv, dtype=np.float32), texture=texture)
            xform = wp.transform(wp.vec3(*at), wp.quat(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)))
            s = b.add_shape_mesh(-1, xform=xform, mesh=mesh, cfg=seen, label=name)
            self.colors[s] = color
            return s

        self._cell(add)
        self.pad_shape, self.link_shape, self.arm_shape = [], [], []
        self.pad_body, self.link_body, self.arm_body = [], [], []
        for name in sim.PAD_NAMES:
            self.pad_body.append(b.add_body(mass=0.0, is_kinematic=True, label=name))
            hx, hy, hz = (0.5 * v for v in gripper.PAD_BOX_SIZE_M)
            self.pad_shape.append(b.add_shape_box(self.pad_body[-1], hx=hx, hy=hy, hz=hz, cfg=seen, label=name))
        for name in gripper.FINGER_LINKS:
            self.link_body.append(b.add_body(mass=0.0, is_kinematic=True, label=name))
            v, f = robot_meshes.load(name.split("_", 1)[1] if name.startswith(("left_", "right_")) else name)
            self.link_shape.append(b.add_shape_mesh(self.link_body[-1], mesh=look.mesh(v, f), cfg=seen, label=name))
        for name in sim.ARM_LINKS if arm else ():
            self.arm_body.append(b.add_body(mass=0.0, is_kinematic=True, label=name))
            self.arm_shape.append(b.add_shape_mesh(self.arm_body[-1], mesh=look.mesh(*robot_meshes.load(name)), cfg=seen, label=name))
        self.source = source
        self.model = b.finalize(device=device)
        self.state = self.model.state()
        self._body = wp.array(self.pad_body + self.link_body + self.arm_body, dtype=wp.int32, device=self.model.device)
        self._pose = wp.zeros(len(self._body), dtype=wp.transform, device=self.model.device)

    def _cell(self, add):
        p = scene_spec.PLATE
        cx, cy, bottom = plate_cell.to_runner(*p.centre_xy_m, p.bottom_z_m)
        r, inner, top = p.radius_m, p.inner_radius_m, p.rim_top_z_m - p.floor_top_z_m
        wood = picture("plate")

        def flat(v):        # the place of a point of the plate on its texture, seen from above
            return np.asarray(v)[:, :2] / PLATE_SPAN_M + 0.5

        a = np.linspace(0.0, 2.0 * math.pi, 193)[:-1]
        v = np.concatenate([[(0.0, 0.0, 0.0)], np.stack([r * np.cos(a), r * np.sin(a), 0 * a], axis=1)])
        k = np.arange(192)
        add("plate_floor", v, np.stack([0 * k, 1 + k, 1 + (k + 1) % 192], axis=1), uv=flat(v), texture=wood, at=(cx, cy, 0.0))
        v, f, normals = lathe([(r, bottom), (r, 0.0)], 192)
        add("plate_side", v, f, uv=np.stack([np.arctan2(v[:, 1], v[:, 0]) / 2.0, 0.02 + 0 * v[:, 2]], axis=1) * 0.3 + 0.5 - 0.15,
            texture=wood, normals=normals, at=(cx, cy, 0.0))
        v, f = ring(inner, r, 0.0, top, plate_cell.RIM_SEGMENTS)
        add("plate_rim", v, f, uv=flat(v), texture=wood, at=(cx, cy, 0.0))
        bench = plate_cell.to_runner(0.0, 0.0, scene_spec.PLATE.bottom_z_m)[2]

        def block(name, lo, hi, texture, span):
            lo, hi = np.array(lo), np.array(hi)
            v, f, uv = slab(0.5 * (hi - lo))
            add(name, v, f, uv=uv / span + 0.5, texture=picture(texture), at=0.5 * (lo + hi))

        block("counter", (COUNTER_X[0], COUNTER_Y[0], bench - COUNTER_THICK_M), (COUNTER_X[1], COUNTER_Y[1], bench), "bench", BENCH_SPAN_M)
        block("wall", (COUNTER_X[1], WALL_Y[0], bench - COUNTER_THICK_M), (COUNTER_X[1] + 0.02, WALL_Y[1], WALL_TOP_Z), "tiles", WALL_SPAN_M)
        self.table = []
        for q in plate_cell.pieces():
            if q.name in ("table", "mount_plate"):
                v, f, _ = slab(q.half)
                self.table.append(add(q.name, v, f, at=q.centre))
        for name, v, f, color, uv, texture in props(bench):
            normals = None
            if uv is None:
                v, f, normals = look.split_corners(v, f)
            add(name, v, f, color, uv=uv, texture=None if texture is None else picture(texture), normals=normals)

    def pose(self, vertices, poses):
        """Put the object's vertices [n, 3] and the bodies [pads, finger links, arm links; 7] (runner frame) into the picture."""
        self.state.particle_q.assign(np.asarray(vertices, dtype=np.float32))
        self._pose.assign(np.asarray(poses, dtype=np.float32))
        wp.launch(sim.set_body_poses, dim=len(self._body), inputs=[self._pose, self._body], outputs=[self.state.body_q], device=self.model.device)

    def follow(self, state):
        """The state of the runner's model, of which `source` may be one world of several, in this one."""
        one = self.source
        for name, first in (("body_q", getattr(one, "body0", 0)), ("particle_q", one.world * len(self.state.particle_q))):
            mine = getattr(self.state, name)
            wp.copy(mine, getattr(state, name), src_offset=first, count=len(mine))
        self.model.bvh_refit_shapes(self.state)
        self.model.bvh_refit_particles(self.state)
        return self.state

    def set_arm(self, state, q):
        self.source.set_arm(state, q)


class TofuCameras(CameraRig):
    """rgb.front and rgb.wrist over a DrawnCell, with the light and camera draws and the noise of the episode's row."""

    background = look.BACKGROUND

    def __init__(self, cell, grasp_xy, carry_m, spp=9, shadows=True, row=None, front=FRONT, beside=None):
        super().__init__(cell, grasp_xy, carry_m, spp, shadows, row, True, front, beside)
        look.robot(self)
        look.dress(self, {"panel": cell.table})

    def paint(self):
        colors = self.model.shape_color.numpy()
        for s, c in self.scene.colors.items():
            colors[s] = c
        self.model.shape_color = wp.array(colors.astype(np.float32), dtype=wp.vec3, device=self.device)

    def set_light(self):
        look.light(self)

    def trace(self, state):
        look.trace(self, state)

    def record(self):
        return {**super().record(), "look": drawn(),
                "drawn": "counter, tiled wall, cutting board and knife (tofu_look.py); plate, object surface triangles, pads, 2F-140 links" + self.arm_drawn()}

    def render(self, state, tool0_p, tool0_q, *args, **kwargs):
        """`CameraRig.render` of the runner's `state`."""
        return super().render(self.scene.follow(state), tool0_p, tool0_q, *args, **kwargs)

    def draw(self, vertices, poses, tool0, step):
        """{camera: uint8 [320, 320, 3]} of a saved motion (`SavedRun`) as the policy saw it at policy step `step`."""
        self.scene.pose(vertices, poses)
        return CameraRig.render(self, self.scene.state, *tool0, step=step)


class SavedRun:
    """What the cameras saw in a run that kept render.npz: `vertices` [n, v, 3], `poses` [n, bodies, 7] and `tool0` [(p, q)] at the start of
    every policy step and at the end. The gripper's poses are made from the run's plan and jaw widths as the run made them: those in render.npz
    are the same to the last digits only, which is enough to change a level in a few pixels."""

    def __init__(self, folder):
        folder = Path(folder)
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        settings, plan = run["settings"], run["prototype"]["arm_plan"]
        self.name = folder.name
        self.row = next(settings[k]["row"] for k in ("demo_start", "frozen_start", "n21_start") if k in settings)
        with np.load(folder / render_file.FILE_NAME) as z:
            self.rest, self.faces, self.vertices = z["object_rest_vertices_m"], z["object_faces"], z["object_vertices_m"]
            self.poses, t, width = z["body_pose_xyz_xyzw"].copy(), z["t_s"], z["jaw_width_m"]
        self.steps = len(t) - 1
        n = len(sim.PAD_NAMES) + len(gripper.FINGER_LINKS)
        self.arm = self.poses.shape[1] > n
        plan = arm_plan.ArmPlan(plan["name"], plan["grasp_p_m"], plan["grasp_q_xyzw"], [
            arm_plan.Segment(s["phase"], s["duration_s"], tuple(s["end_offset_m"])) for s in plan["segments"]], plan["policy_start_phase"],
            tuple(plan.get("start_offset_m", (0.0, 0.0, 0.0))), plan.get("start_yaw_rad", 0.0))
        if plan.plan_hash() != settings["arm_plan_hash"]:
            raise ValueError(f"{folder}: the plan in run.json is not the one the run flew")
        self.tool0 = [plan.tool0_at(float(v)) for v in t]
        # The first state is the settled one, posed by itself; the others are ends of substeps.
        self.poses[1:, :n] = gripper.kinematic_path(*(np.array(v) for v in zip(*self.tool0[1:])), width[1:])


def episode_cameras(rest, tets, scene, *args, beside=None):
    """The cameras of an episode in the runner's `scene` of the object `rest`, `tets`; `args` as `TofuCameras` takes them."""
    cell = DrawnCell(rest, render_file.surface_triangles(rest, tets), bool(scene.arm_body), scene.model.device, scene)
    at = getattr(scene, "body0", 0)
    if [b + at for b in (*cell.pad_body, *cell.link_body, *cell.arm_body)] != [*scene.pad_body, *scene.link_body, *scene.arm_body]:
        raise ValueError("the bodies of the drawn cell are not in the order of the simulated one")
    return TofuCameras(cell, *args, beside=beside)
