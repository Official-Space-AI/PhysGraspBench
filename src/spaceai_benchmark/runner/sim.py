"""Newton 1.8.0 scene of one episode, and its substep loop.

The scene holds plate_cell_v1 (`plate_cell.py`: plate floor cylinder, 32 rim boxes, table, photo box floor, and the
non-colliding mounting plate and panels), the object (VBD tet mesh), two kinematic pad boxes and the other 2F-140
links (gripper base, knuckles, fingers) as kinematic collision meshes posed by the same chain (C-4).
Every substep the pads are moved to their planned pose, contacts are found, VBD steps, and the contact forces of the
pads and of each contact group of the cell are summed on the GPU into per-substep records, so the host never waits on
the GPU inside an episode.
`solver_steps` solver steps may make up one substep (protocol.SUBSTEPS of them a frame); the protocol has six. The
pads then move evenly over the steps, and records, windows and counts stay in substeps of 1/600 s: a pad's force is the
one of the step with the largest, since it is compared with a limit, and every other force is the mean over the steps.
On a CUDA device two substeps are captured into one CUDA graph, because the Python launch cost of VBD's
iteration loop would otherwise set the wall time.
"""

import math
import time

import numpy as np
import warp as wp

import newton

from . import arm_ik, cards, gripper, plate_cell, robot_meshes, settled

PAD_NAMES = ("left_inner_finger_pad", "right_inner_finger_pad")
# Arm links drawn for the cameras when the run has a joint plan; they collide with nothing.
ARM_LINKS = arm_ik.DRAWN_LINKS


@wp.kernel
def set_body_poses(
    poses: wp.array(dtype=wp.transform),
    body: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
):
    j = wp.tid()
    body_q[body[j]] = poses[j]


def arm_body_poses(q):
    return arm_ik.runner_link_poses(q)


@wp.kernel
def set_kinematic_poses(
    pose_buf: wp.array(dtype=wp.transform),
    k_ptr: wp.array(dtype=wp.int32),
    kin_body: wp.array(dtype=wp.int32),
    stride: int,
    body_q: wp.array(dtype=wp.transform),
):
    # The pose of substep k is the planned pose at the end of that substep.
    # VBD takes a kinematic body's motion over the step from its previous pose to this one.
    j = wp.tid()
    body_q[kin_body[j]] = pose_buf[k_ptr[0] * stride + j]


@wp.kernel
def approach_poses(
    pose_buf: wp.array(dtype=wp.transform),
    k_ptr: wp.array(dtype=wp.int32),
    kin_body: wp.array(dtype=wp.int32),
    stride: int,
    left: int,
    body_q: wp.array(dtype=wp.transform),
):
    # One of the `left` steps still to go to the pose planned for the end of substep k.
    j = wp.tid()
    a, b = body_q[kin_body[j]], pose_buf[k_ptr[0] * stride + j]
    if left == 1:
        body_q[kin_body[j]] = b
        return
    s = 1.0 / float(left)
    body_q[kin_body[j]] = wp.transform(
        wp.lerp(wp.transform_get_translation(a), wp.transform_get_translation(b), s),
        wp.quat_slerp(wp.transform_get_rotation(a), wp.transform_get_rotation(b), s))


@wp.func
def on_grid(x: float) -> wp.float64:
    """`x` rounded to 2^-40. Threads add in another order every run, and a sum of such numbers has the same bits in any order."""
    grid = wp.float64(1099511627776.0)
    return wp.round(wp.float64(x) * grid) / grid


@wp.func
def on_grid(v: wp.vec3) -> wp.vec3d:
    return wp.vec3d(on_grid(v[0]), on_grid(v[1]), on_grid(v[2]))


@wp.kernel
def accumulate_contacts(
    contact_f: wp.array(dtype=wp.spatial_vector),
    row0: int,
    count: wp.array(dtype=wp.int32),
    shape: wp.array(dtype=wp.int32),
    normal: wp.array(dtype=wp.vec3),
    particle: wp.array(dtype=wp.int32),
    particle_object: wp.array(dtype=wp.int32),
    shape_slot: wp.array(dtype=wp.int32),
    slot_jaw: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    pad_body: wp.array(dtype=wp.int32),
    face_normal: wp.vec3,
    k_ptr: wp.array(dtype=wp.int32),
    out_g: wp.array2d(dtype=wp.vec3d),
    out_n: wp.array2d(dtype=wp.float64),
    out_active: wp.array2d(dtype=wp.int32),
    out_clamped: wp.array2d(dtype=wp.float64),
    out_outward: wp.array2d(dtype=wp.int32),
    out_obj_g: wp.array3d(dtype=wp.vec3),
    out_obj_n: wp.array3d(dtype=float),
):
    # One thread per soft contact record; soft record c is CONTACT_F row rigid_contact_max + c.
    c = wp.tid()
    if c >= count[0]:
        return
    slot = shape_slot[shape[c]]
    if slot < 0:
        return
    k = k_ptr[0]
    # The row is the force on the shape's body (on the pad, not on the object), world frame.
    f = wp.spatial_top(contact_f[row0 + c])
    fn = wp.abs(wp.dot(f, normal[c]))
    wp.atomic_add(out_g, k, slot, on_grid(f))
    wp.atomic_add(out_n, k, slot, on_grid(fn))
    if particle_object.shape[0] > 0:
        # The same sums split by the soft object the contact's particle belongs to.
        o = particle_object[particle[c]]
        wp.atomic_add(out_obj_g, k, slot, o, f)
        wp.atomic_add(out_obj_n, k, slot, o, fn)
    if wp.length(f) > 0.0:
        wp.atomic_add(out_active, k, slot, 1)
    j = slot_jaw[slot]
    if j >= 0:
        # Per-record clamp and the count of records that pull, both on this jaw's closing axis.
        a = wp.normalize(wp.transform_vector(body_q[pad_body[j]], face_normal))
        p = wp.dot(f, a)
        wp.atomic_add(out_clamped, k, j, on_grid(wp.max(0.0, -p)))
        if p > 1.0e-12:
            wp.atomic_add(out_outward, k, j, 1)


@wp.func
def takes_over(new: wp.float64, kept: wp.float64) -> bool:
    """Whether a solver step's force replaces the one kept for its substep: a larger one does, and so does one that is not a number,
    which then stays, because no comparison with it is true. Such a step must not go unseen."""
    return new > kept or wp.isnan(new)


@wp.kernel
def fold_step(
    step_g: wp.array2d(dtype=wp.vec3d),
    step_n: wp.array2d(dtype=wp.float64),
    step_active: wp.array2d(dtype=wp.int32),
    step_clamped: wp.array2d(dtype=wp.float64),
    step_outward: wp.array2d(dtype=wp.int32),
    step_obj_g: wp.array3d(dtype=wp.vec3),
    step_obj_n: wp.array3d(dtype=float),
    slot_jaw: wp.array(dtype=wp.int32),
    k_ptr: wp.array(dtype=wp.int32),
    out_g: wp.array2d(dtype=wp.vec3d),
    out_n: wp.array2d(dtype=wp.float64),
    out_active: wp.array2d(dtype=wp.int32),
    out_clamped: wp.array2d(dtype=wp.float64),
    out_outward: wp.array2d(dtype=wp.int32),
    out_obj_g: wp.array3d(dtype=wp.vec3),
    out_obj_n: wp.array3d(dtype=float),
):
    # Put one solver step's sums into its substep: a pad keeps the step with the largest force, the others add up.
    s = wp.tid()
    k, j = k_ptr[0], slot_jaw[s]
    out_n[k, s] = out_n[k, s] + step_n[0, s]
    out_active[k, s] = out_active[k, s] + step_active[0, s]
    for o in range(step_obj_n.shape[2]):
        out_obj_n[k, s, o] = out_obj_n[k, s, o] + step_obj_n[0, s, o]
    if j < 0:
        out_g[k, s] = out_g[k, s] + step_g[0, s]
        for o in range(step_obj_g.shape[2]):
            out_obj_g[k, s, o] = out_obj_g[k, s, o] + step_obj_g[0, s, o]
    elif takes_over(wp.length(step_g[0, s]), wp.length(out_g[k, s])):
        out_g[k, s] = step_g[0, s]
        out_clamped[k, j] = step_clamped[0, j]
        out_outward[k, j] = step_outward[0, j]
        for o in range(step_obj_g.shape[2]):
            out_obj_g[k, s, o] = step_obj_g[0, s, o]


@wp.kernel
def object_stats(
    q: wp.array(dtype=wp.vec3),
    m: wp.array(dtype=float),
    inv_total_mass: float,
    k_ptr: wp.array(dtype=wp.int32),
    out_com: wp.array(dtype=wp.vec3d),
    out_min_z: wp.array(dtype=float),
    out_lo: wp.array2d(dtype=float),
    out_hi: wp.array2d(dtype=float),
):
    i = wp.tid()
    k = k_ptr[0]
    p = q[i]
    wp.atomic_add(out_com, k, on_grid(p * (m[i] * inv_total_mass)))
    wp.atomic_min(out_min_z, k, p[2])
    for c in range(3):
        wp.atomic_min(out_lo, k, c, p[c])
        wp.atomic_max(out_hi, k, c, p[c])


@wp.kernel
def record_misc(
    count: wp.array(dtype=wp.int32),
    rigid_count: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    pad_body: wp.array(dtype=wp.int32),
    k_ptr: wp.array(dtype=wp.int32),
    out_count: wp.array(dtype=wp.int32),
    out_rigid: wp.array(dtype=wp.int32),
    out_pad: wp.array(dtype=wp.transform),
):
    j = wp.tid()
    k = k_ptr[0]
    out_pad[k * pad_body.shape[0] + j] = body_q[pad_body[j]]
    if j == 0:
        out_count[k] = count[0]
        out_rigid[k] = rigid_count[0]


@wp.kernel
def advance(k_ptr: wp.array(dtype=wp.int32)):
    k_ptr[0] = k_ptr[0] + 1


def object_placement(verts, rot_xyzw, particle_radius, xy=(0.0, 0.0)):
    """Position that rests the mesh on the plate (lowest vertex one particle radius up) above `xy`."""
    r = gripper.matrix_from_quat(rot_xyzw)
    v = verts.astype(np.float64) @ r.T
    lo, hi = v.min(axis=0), v.max(axis=0)
    centre = 0.5 * (lo + hi)
    pos = np.array([xy[0] - centre[0], xy[1] - centre[1], particle_radius - lo[2]])
    return pos, hi - lo


class Scene:
    """Model, solver, collision pipeline and states of one episode."""

    world = 0           # its number in the model, which together.py gives several
    _arm_idx = None

    def __init__(self, s, card, verts, tets, initial_poses, rot_xyzw=None, arm_q0=None):
        """`initial_poses`: the gripper's kinematic bodies, the two pads then gripper.FINGER_LINKS (p, q xyzw).

        `arm_q0`: joint values that pose the drawn arm at the start; None leaves the arm out of the model.
        """
        t0 = time.perf_counter()
        builder = self.add(s, card, verts, tets, initial_poses, rot_xyzw, arm_q0)
        builder.color()
        self.finish(builder.finalize(), card["mu"])
        self.object_mass_kg = float(self.model.particle_mass.numpy().astype(np.float64).sum())
        self.build_s = time.perf_counter() - t0

    def add(self, s, card, verts, tets, initial_poses, rot_xyzw, arm_q0):
        """A builder with everything in the scene, not coloured yet."""
        self.settings = s
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        k_mu, k_lambda = cards.lame(card["E_pa"], card["nu"])
        # The placement rotation is the card's, or the card's turned about the vertical (placement yaw).
        rot = card["rot_quat_xyzw"] if rot_xyzw is None else [float(v) for v in rot_xyzw]
        self.object_rot = rot
        self.object_pos, self.object_extent = object_placement(verts, rot, card["particle_radius_m"],
                                                               xy=s.get("object_xy_m", (0.0, 0.0)))
        builder.add_soft_mesh(
            pos=wp.vec3(*self.object_pos), rot=wp.quat(*rot), scale=1.0, vel=wp.vec3(0.0, 0.0, 0.0),
            vertices=verts.tolist(), indices=tets.tolist(), density=card["density_kg_m3"],
            k_mu=k_mu, k_lambda=k_lambda, k_damp=card["k_damp"], particle_radius=card["particle_radius_m"],
            label="object",
        )

        # One contact setting on the model and on every shape, because the solver averages the two.
        def shape_cfg():
            c = newton.ModelBuilder.ShapeConfig()
            c.ke, c.kd, c.mu = s["contact_ke"], s["contact_kd"], card["mu"]
            return c

        # The cell: static shapes that touch the object only; scenery pieces are drawn and collide with nothing.
        self.cell_shapes = {}
        for piece in plate_cell.pieces():
            c = shape_cfg()
            c.has_shape_collision = False
            c.has_particle_collision = piece.group is not None
            half = 0.5 * piece.yaw_rad
            xform = wp.transform(wp.vec3(*piece.centre), wp.quat(0.0, 0.0, math.sin(half), math.cos(half)))
            if piece.kind == "cylinder":
                sh = builder.add_shape_cylinder(-1, xform=xform, radius=piece.half[0], half_height=piece.half[2],
                                                cfg=c, label=piece.name)
            else:
                sh = builder.add_shape_box(-1, xform=xform, hx=piece.half[0], hy=piece.half[1], hz=piece.half[2],
                                           cfg=c, label=piece.name)
            self.cell_shapes.setdefault(piece.group or piece.name, []).append(sh)
        self.pad_body, self.pad_shape = [], []
        hx, hy, hz = (0.5 * v for v in gripper.PAD_BOX_SIZE_M)
        if len(initial_poses) != len(PAD_NAMES) + len(gripper.FINGER_LINKS):
            raise ValueError("give the poses of both pads and every finger link")
        for name, (p, q) in zip(PAD_NAMES, initial_poses):
            b = builder.add_body(xform=wp.transform(wp.vec3(*p), wp.quat(*q)), mass=0.0, is_kinematic=True, label=name)
            c = shape_cfg()
            c.has_particle_collision = True
            c.has_shape_collision = False
            self.pad_shape.append(builder.add_shape_box(b, hx=hx, hy=hy, hz=hz, cfg=c, label=name + "_box"))
            self.pad_body.append(b)
        # The other gripper links touch the object only through contact.non_pad; same contact setting as the pads.
        self.link_body, self.link_shape = [], []
        for name, (p, q) in zip(gripper.FINGER_LINKS, initial_poses[len(PAD_NAMES):]):
            b = builder.add_body(xform=wp.transform(wp.vec3(*p), wp.quat(*q)), mass=0.0, is_kinematic=True, label=name)
            v, f = robot_meshes.load(name.split("_", 1)[1] if name.startswith(("left_", "right_")) else name)
            mesh = newton.Mesh(v.astype(np.float32), f.reshape(-1), compute_inertia=False)
            c = shape_cfg()
            c.has_particle_collision = True
            c.has_shape_collision = False
            self.link_shape.append(builder.add_shape_mesh(b, mesh=mesh, cfg=c, label=name + "_mesh"))
            self.link_body.append(b)
        self.kin_body = self.pad_body + self.link_body
        # The arm, for drawing only: kinematic bodies with no collision, posed before each render (`set_arm`).
        self.arm_body, self.arm_shape = [], []
        if arm_q0 is not None:
            for name, pose in zip(ARM_LINKS, arm_body_poses(arm_q0)):
                b = builder.add_body(xform=wp.transform(wp.vec3(*pose[:3]), wp.quat(*pose[3:])), mass=0.0,
                                     is_kinematic=True, label=name)
                v, f = robot_meshes.load(name)
                c = newton.ModelBuilder.ShapeConfig()
                c.has_particle_collision = False
                c.has_shape_collision = False
                mesh = newton.Mesh(v.astype(np.float32), f.reshape(-1), compute_inertia=False)
                self.arm_shape.append(builder.add_shape_mesh(b, mesh=mesh, cfg=c, label=name + "_mesh"))
                self.arm_body.append(b)
        return builder

    def finish(self, model, mu, worlds=1):
        """The collision pipeline, the solver and the states of `model`, which holds `worlds` scenes of one object."""
        s = self.settings
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = s["contact_ke"], s["contact_kd"], mu
        self.model = model

        # Records inside the contact gap: the two pads, the finger links behind and beside each pad (up to four per
        # jaw), and at the rim's inner edge the floor and two rim boxes.
        n_particle_shapes = 13
        self.pipeline = newton.CollisionPipeline(
            model, broad_phase="nxn", soft_contact_gap=s["soft_contact_gap_m"],
            soft_contact_max=model.particle_count * n_particle_shapes,
            enable_rigid_soft_full_surface_contact=False,
        )
        self.contacts = self.pipeline.contacts()
        self.soft_contact_max = int(self.contacts.soft_contact_max) // worlds
        self.solver = newton.solvers.SolverVBD(
            model, iterations=s["iterations"], friction_epsilon=s["friction_epsilon_m_s"],
            enable_fast_math=s["fast_math"], rigid_soft_contact_use_log_barrier=False, rigid_soft_enable_dat=False,
            rigid_compliant_alm=True, rigid_body_particle_contact_buffer_size=max(256, model.particle_count // worlds),
        )
        self.obs = self.solver.observables({self.solver.ObservableKind.CONTACT_F}, contacts=self.contacts)
        self.state0, self.state1 = model.state(), model.state()
        self.control = model.control()

    def restore(self, arrays):
        """Put a settled state (settled.py) back; returns the names of its arrays."""
        return settled.restore(self, arrays)

    def set_arm(self, state, q):
        """Pose the drawn arm in `state` at joint values `q` (queued on the device stream)."""
        if not self.arm_body:
            return
        if self._arm_idx is None:
            self._arm_idx = wp.array(self.arm_body, dtype=wp.int32, device=self.model.device)
            self._arm_pose = wp.zeros(len(self.arm_body), dtype=wp.transform, device=self.model.device)
        self._arm_pose.assign(arm_body_poses(q).astype(np.float32))
        wp.launch(set_body_poses, dim=len(self.arm_body), inputs=[self._arm_pose, self._arm_idx],
                  outputs=[state.body_q], device=self.model.device)

    def particles(self):
        """The particle positions now [n, 3], float32 (waits for the device)."""
        return self.state0.particle_q.numpy()

    def slots(self, body_labels=None, shape_body=None):
        """Shape slots summed by the GPU: the two pads, then one slot per contact group of the cell.

        Returns the slot of every shape (-1 for none), and per slot its name, key (body id, or -1 - the first shape
        id of a static group, so contact.non_pad reports the group as one static body), jaw (0, 1 or -1) and kind
        ("pad" or "support"). The labels and the body of every shape are the model's, or those given.
        """
        body_labels = list(self.model.body_label if body_labels is None else body_labels)
        shape_body = np.asarray(self.model.shape_body.numpy() if shape_body is None else shape_body)
        slot_of_shape = np.full(len(shape_body), -1, dtype=np.int32)
        names, keys, jaw, kind = [], [], [], []
        for i, sh in enumerate(self.pad_shape):
            slot_of_shape[sh] = i
            b = int(shape_body[sh])
            names.append(body_labels[b])
            keys.append(b)
            jaw.append(i)
            kind.append("pad")
        for group in plate_cell.GROUPS:
            shapes = self.cell_shapes[group]
            slot_of_shape[shapes] = len(names)
            names.append(group)
            keys.append(-1 - int(shapes[0]))
            jaw.append(-1)
            kind.append("support")
        for b, sh in zip(self.link_body, self.link_shape):
            slot_of_shape[sh] = len(names)
            names.append(body_labels[b])
            keys.append(b)
            jaw.append(-1)
            kind.append("link")
        return slot_of_shape, names, keys, jaw, kind


class Stepper:
    """Runs substeps and keeps per-substep records on the device."""

    def __init__(self, scene, n_substeps, use_graph):
        self.scene = scene
        self.n = int(n_substeps)
        self.steps = int(scene.settings.get("solver_steps", 1))   # solver steps in one substep
        self.dt = scene.settings["dt_s"] / self.steps
        self.device = scene.model.device
        m = scene.model
        slot_of_shape, self.slot_names, self.slot_keys, slot_jaw, self.slot_kind = scene.slots()
        nslot = len(self.slot_names)
        dev = self.device
        self.k_ptr = wp.zeros(1, dtype=wp.int32, device=dev)
        self.pad_body = wp.array(scene.pad_body, dtype=wp.int32, device=dev)
        self.nkin = len(scene.kin_body)
        self.kin_body = wp.array(scene.kin_body, dtype=wp.int32, device=dev)
        self.shape_slot = wp.array(slot_of_shape, dtype=wp.int32, device=dev)
        self.slot_jaw = wp.array(slot_jaw, dtype=wp.int32, device=dev)
        self.pose_dev = wp.zeros(self.n * self.nkin, dtype=wp.transform, device=dev)
        self.pose_host = (wp.zeros(self.n * self.nkin, dtype=wp.transform, device="cpu", pinned=True)
                          if dev.is_cuda else self.pose_dev)
        self.rec_g = wp.zeros((self.n, nslot), dtype=wp.vec3d, device=dev)
        self.rec_n = wp.zeros((self.n, nslot), dtype=wp.float64, device=dev)
        self.rec_active = wp.zeros((self.n, nslot), dtype=wp.int32, device=dev)
        self.n_pads = len(scene.pad_body)
        self.rec_clamped = wp.zeros((self.n, self.n_pads), dtype=wp.float64, device=dev)
        self.rec_outward = wp.zeros((self.n, self.n_pads), dtype=wp.int32, device=dev)
        # Soft object of each particle (scene.particle_object, in a scene with several) and each slot's contact sums per
        # object, so a pad touching another object can be told from the grasped one.
        owner = np.asarray(getattr(scene, "particle_object", ()), dtype=np.int32)
        if owner.size and (owner.shape != (m.particle_count,) or (owner < 0).any()):
            raise ValueError("particle_object needs one object index >= 0 per particle")
        self.n_objects = int(owner.max()) + 1 if owner.size else 0
        self.particle_object = wp.array(owner, dtype=wp.int32, device=dev)
        self.rec_obj_g = wp.zeros((self.n, nslot, self.n_objects), dtype=wp.vec3, device=dev)
        self.rec_obj_n = wp.zeros((self.n, nslot, self.n_objects), dtype=float, device=dev)
        if self.steps > 1:  # the sums of the step under way
            self.first = wp.zeros(1, dtype=wp.int32, device=dev)
            self.step_sums = [wp.zeros((1, *a.shape[1:]), dtype=a.dtype, device=dev) for a in self._sums()]
        self.make_state_records()
        self.rec_pad = wp.zeros(self.n * self.n_pads, dtype=wp.transform, device=dev)
        self.face_normal = wp.vec3(*gripper.FACE_NORMAL_LOCAL)
        self.k_host = 0
        self.graph = None
        self.graph_error = None
        self.capture_s = 0.0
        if use_graph and dev.is_cuda:
            t0 = time.perf_counter()
            try:
                with wp.ScopedCapture(device=dev) as cap:
                    self._two_substeps()
                self.graph = cap.graph
            except Exception as exc:  # recorded in run.json; the episode then runs eagerly
                self.graph_error = f"{type(exc).__name__}: {exc}"
            self.capture_s = time.perf_counter() - t0

    def make_state_records(self):
        """The records of the state at the end of every substep; `record_state` fills them."""
        dev = self.device
        self.inv_mass = 1.0 / self.scene.object_mass_kg
        self.rec_com = wp.zeros(self.n, dtype=wp.vec3d, device=dev)
        self.rec_min_z = wp.full(self.n, 1.0e9, dtype=float, device=dev)
        # Axis-aligned box of the particle centres (format 2.1 object.bbox_min, object.bbox_max).
        self.rec_lo = wp.full((self.n, 3), 1.0e9, dtype=float, device=dev)
        self.rec_hi = wp.full((self.n, 3), -1.0e9, dtype=float, device=dev)
        self.rec_count = wp.zeros(self.n, dtype=wp.int32, device=dev)
        # The pipeline's rigid contact count (format 2.0 object.n_rigid_contacts, as PhysGraspGen writes it).
        self.rec_rigid = wp.zeros(self.n, dtype=wp.int32, device=dev)

    def _sums(self):
        return [self.rec_g, self.rec_n, self.rec_active, self.rec_clamped, self.rec_outward, self.rec_obj_g, self.rec_obj_n]

    def _two_substeps(self):
        a, b = self.scene.state0, self.scene.state1
        for i in range(2 * self.steps):
            self._step(a, b, self.steps - i % self.steps)
            a, b = b, a

    def _step(self, s_in, s_out, left):
        """One solver step, with `left` steps to the end of the substep, itself included."""
        sc = self.scene
        if self.steps == 1:
            wp.launch(set_kinematic_poses, dim=self.nkin, inputs=[self.pose_dev, self.k_ptr, self.kin_body, self.nkin],
                      outputs=[s_in.body_q], device=self.device)
        else:
            wp.launch(approach_poses, dim=self.nkin,
                      inputs=[self.pose_dev, self.k_ptr, self.kin_body, self.nkin, left], outputs=[s_in.body_q],
                      device=self.device)
        s_in.clear_forces()
        sc.pipeline.collide(s_in, sc.contacts)
        sc.solver.step(s_in, s_out, sc.control, sc.contacts, self.dt, observables=sc.obs)
        c = sc.contacts
        sums, k = (self._sums(), self.k_ptr) if self.steps == 1 else (self.step_sums, self.first)
        if self.steps > 1:
            for a in sums:
                a.zero_()
        wp.launch(
            accumulate_contacts, dim=c.soft_contact_max,
            inputs=[sc.obs.contact_f, c.rigid_contact_max, c.soft_contact_count, c.soft_contact_shape,
                    c.soft_contact_normal, c.soft_contact_particle, self.particle_object, self.shape_slot,
                    self.slot_jaw, s_out.body_q, self.pad_body, self.face_normal, k],
            outputs=sums, device=self.device,
        )
        if self.steps > 1:
            wp.launch(fold_step, dim=self.rec_g.shape[1], inputs=[*sums, self.slot_jaw, self.k_ptr],
                      outputs=self._sums(), device=self.device)
        if left > 1:
            return
        self.record_state(s_out)
        wp.launch(advance, dim=1, inputs=[self.k_ptr], device=self.device)

    def record_state(self, state):
        model, c = self.scene.model, self.scene.contacts
        wp.launch(object_stats, dim=model.particle_count,
                  inputs=[state.particle_q, model.particle_mass, self.inv_mass, self.k_ptr],
                  outputs=[self.rec_com, self.rec_min_z, self.rec_lo, self.rec_hi], device=self.device)
        wp.launch(record_misc, dim=2,
                  inputs=[c.soft_contact_count, c.rigid_contact_count, state.body_q, self.pad_body, self.k_ptr],
                  outputs=[self.rec_count, self.rec_rigid, self.rec_pad], device=self.device)

    def set_counter(self, k):
        """Start the device substep counter at `k` (an episode restored after a settle it did not run)."""
        if k % 2:
            raise ValueError("substeps run in pairs")
        self.k_ptr.fill_(int(k))
        self.k_host = int(k)

    def window(self, a, b):
        """Summed pad forces [b - a, 2, 3] and pad poses [b - a, 2, 7] of substeps a .. b - 1 (waits for the GPU)."""
        g = self.rec_g[a:b].numpy()[:, 0:2, :].astype(np.float64)
        pose = self.rec_pad[2 * a:2 * b].numpy().reshape(b - a, 2, 7).astype(np.float64)
        return g, pose

    def upload(self, k0, poses):
        """Planned poses of the kinematic bodies [n, nkin, 7] (pads, then finger links) for substeps k0 .. k0 + n - 1."""
        n = len(poses)
        view = self.pose_host.numpy().reshape(self.n, self.nkin, 7)
        view[k0:k0 + n] = poses
        if self.pose_host is not self.pose_dev:
            m = self.nkin
            wp.copy(self.pose_dev, self.pose_host, dest_offset=m * k0, src_offset=m * k0, count=m * n)

    def run(self, n):
        """Advance `n` substeps (an even number)."""
        if n % 2:
            raise ValueError("substeps run in pairs, so the current state stays in state0")
        if self.graph is not None:
            for _ in range(n // 2):
                wp.capture_launch(self.graph)
        else:
            for _ in range(n // 2):
                self._two_substeps()
        self.k_host += n

    def slot_normal(self, a, b):
        """Normal force of every slot [b - a, slots] in substeps a .. b - 1 (waits for the GPU)."""
        return self.rec_n[a:b].numpy().astype(np.float64) / self.steps

    def raw_records(self):
        """The records as the device kept them."""
        wp.synchronize_device(self.device)
        rec = {"g": self.rec_g.numpy(), "normal_sum": self.rec_n.numpy(), "active": self.rec_active.numpy(),
               "clamped": self.rec_clamped.numpy(), "outward": self.rec_outward.numpy(), "com": self.rec_com.numpy(),
               "min_z": self.rec_min_z.numpy(), "bbox_min": self.rec_lo.numpy(), "bbox_max": self.rec_hi.numpy(),
               "count": self.rec_count.numpy(), "rigid_count": self.rec_rigid.numpy(),
               "pad_pose": self.rec_pad.numpy().reshape(self.n, 2, 7)}
        if self.n_objects:
            rec.update(obj_g=self.rec_obj_g.numpy(), obj_normal_sum=self.rec_obj_n.numpy())
        return rec

    def records(self):
        """Every substep's records: the pads' forces of the solver step with the largest, the other forces' mean over
        its steps, contact counts that mean rounded up, the rest the state at its end."""
        m, rec = self.steps, self.raw_records()
        rec = {k: v if v.dtype.kind == "i" else v.astype(np.float64) for k, v in rec.items()}
        for k in {"g", "obj_g"} & rec.keys():
            rec[k][:, 2:] /= m
        for k in {"normal_sum", "obj_normal_sum"} & rec.keys():
            rec[k] /= m
        rec["active"] = -(-rec["active"] // m)
        return rec
