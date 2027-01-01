"""Task declarations: their types, their checks and their hashes.

A declaration holds everything a task's page and its cell files state, in five layers:
(1) scene, (2) layout, (3) start-state rows, (4) cameras and lighting, (5) the contract a person reads.
scene.py holds what the three tasks share and tasks.py the three declarations; this module holds the types.
The cell files are generated from the declarations by cells.py and are not edited by hand.
"""

import dataclasses
import itertools
import math
from dataclasses import dataclass

from . import protocol
from .signature import signature

# ----- Values drawn per start setting -----


@dataclass(frozen=True)
class Draw:
    """One value drawn per start setting from its seed, uniform between low and high."""

    field: str
    unit: str
    low: float
    high: float
    why: str
    shown_to_policy: bool = True


@dataclass(frozen=True)
class Range:
    """One factor of the grasp geometry: its row field, unit, the Train range and the GA-S levels.

    `train` is (low, high) of the Train draw, with low == high when the factor is fixed in Train.
    `held_out` lists the levels the GA-S cell combines into its fixed settings.
    """

    name: str
    unit: str
    train: tuple
    held_out: tuple
    why: str


@dataclass(frozen=True)
class Setting:
    """One fixed grasp setting of a GA-S cell."""

    index: int
    values: tuple  # (row field, value) pairs, one per grasp factor


def fixed_settings(factors) -> tuple:
    """The GA-S settings: every combination of the factors' held-out levels, in a balanced order.

    The design fixes the 8 combinations and that accepted start setting k takes setting k mod 8,
    but not their numbering.
    Settings 0 to 3 get one row more than 4 to 7 when the count is not a multiple of 8, so 0 to 3 are chosen as
    a half fraction (the sign product of the factors is -1): then every level of every factor gets the same rows.
    """
    levels = [tuple(f.held_out) for f in factors]
    combos = list(itertools.product(*[range(len(v)) for v in levels]))
    if all(len(v) == 2 for v in levels):
        def sign_product(c):
            return math.prod(1 if i else -1 for i in c)
        combos = [c for c in combos if sign_product(c) < 0] + [c for c in combos if sign_product(c) > 0]
    return tuple(
        Setting(index=k, values=tuple((f.name, levels[j][c[j]]) for j, f in enumerate(factors)))
        for k, c in enumerate(combos)
    )


# ----- Objects -----


@dataclass(frozen=True)
class Card:
    """Material card of one object grade, as the runner installs it."""

    id: str
    E_pa: float
    E_status: str
    nu: float
    density_kg_m3: float
    k_damp: float
    mu: float
    particle_radius_m: float
    source: str


@dataclass(frozen=True)
class Mesh:
    """A registered tet mesh (`meshes.py` and `data/meshes/<id>.json`) that every row of an object scales.

    A row's rest mesh is this mesh scaled about its box centre along the mesh's own x, y and z by the row's
    `axis_scale` {"x", "y", "z"}, before the placement yaw; the tets do not change (meshes.rest_mesh).
    """

    id: str
    file: str
    manifest: str
    sha256: str
    nodes: int
    tets: int
    extent_m: tuple  # (x, y, z) in the mesh frame, as the manifest registers it
    volume_m3: float
    closing_axis: str  # mesh axis the pads close along at the nominal yaw


@dataclass(frozen=True)
class ObjectDecl:
    """One benchmark object: species, grade, card and mesh, and how a row places and sizes it."""

    id: str
    species: str
    grade: str
    grade_name: str
    card: Card
    mesh: Mesh
    yaw_on_plate_deg: float  # nominal yaw; a row adds its yaw jitter
    why_yaw: str

    @property
    def nominal_mass_kg(self) -> float:
        """Mass at scale 1; a row's mass is density x volume x sx sy sz (meshes.mass_kg)."""
        return self.card.density_kg_m3 * self.mesh.volume_m3

    def nominal_width_across_m(self) -> float:
        """Size along the closing axis at scale 1; a row's is meshes.width_across_m(asset, axis_scale)."""
        return self.mesh.extent_m["xyz".index(self.mesh.closing_axis)]

    def start_width_m(self, width_across_m: float) -> float:
        """Start width and first command: min(open width, width across + margin)."""
        return min(protocol.JAW_WIDTH_RANGE_M[1], width_across_m + protocol.START_WIDTH_MARGIN_M)

    def horizontal_half_diagonal_m(self, scale: float = 1.0) -> float:
        """Half the horizontal diagonal of the object's footprint at one scale on both horizontal axes."""
        x, y, _ = self.mesh.extent_m
        return 0.5 * math.hypot(x * scale, y * scale)


# ----- Scene (layers 1, 2 and 4) -----


@dataclass(frozen=True)
class Fixture:
    """A box fixture of the cell, with its bounds in the base frame."""

    name: str
    bounds_m: tuple  # (axis, (low, high)) pairs in the base frame; the table gives ("top_z", z)
    collides_with: str
    note: str = ""


@dataclass(frozen=True)
class Plate:
    """The plate the object rests on, picked from and set down on."""

    centre_xy_m: tuple
    radius_m: float
    inner_radius_m: float
    floor_top_z_m: float
    rim_top_z_m: float
    bottom_z_m: float
    collision: str
    collides_with: str
    look: str


@dataclass(frozen=True)
class Layout:
    """Layer 2: fixtures, plate, pick point, carry, place target, workspace and the drop rule."""

    fixtures: tuple
    plate: Plate
    room: str
    surface_friction: str
    pick_xy_m: tuple
    pick_jitter_m: float
    support_z_m: float
    carry_direction: str
    carry_m: float
    why_carry_direction: str
    place_target: str
    place_tol_m: float
    place_drawn: bool
    place_error_tol_m: object  # None: no 5 mm centre criterion
    workspace_xy: str
    workspace_z_m: tuple
    dropped: str


@dataclass(frozen=True)
class Waypoint:
    """One waypoint of the fixed arm path: phase, frames at 60 fps and the pose it ends at."""

    phase: str
    frames: object  # int, or None for the close waypoint whose length each task sets
    end: str


@dataclass(frozen=True)
class ArmPath:
    """The fixed arm path shared by the tasks; only the close waypoint's length differs."""

    tool0_orientation: str
    grasp_height_rule: str
    grasp_tcp_z_nominal_m: float
    retarget_after_settle: str
    ik: str
    profile: str
    waypoints: tuple
    start_pose_draws: tuple
    min_object_clearance_m: float
    stored_per_row: str

    def frames(self, close_frames: int) -> tuple:
        """Frames of every waypoint once the close waypoint has its length."""
        return tuple(close_frames if w.frames is None else w.frames for w in self.waypoints)


@dataclass(frozen=True)
class Settle:
    """Settling of each row when the set is frozen; evaluation restores the settled state instead."""

    frames: int
    when: str
    recorded: bool
    arm_during_settle: str
    gate_com_speed_mm_s_below: float
    gate_support_force_within_weight_frac: float
    stored_state: str


@dataclass(frozen=True)
class Camera:
    """One camera of the rig, with its per-row swing."""

    name: str
    sim_name: str
    width: int
    height: int
    fov_deg: float
    fx_px: float
    cx_px: float
    cy_px: float
    provenance: str
    mount: tuple  # (key, value) pairs
    swing: tuple  # Draws, empty when the camera does not swing
    clipping_m: tuple
    render: str
    channels: str
    noise_luma_sigma_levels: float


@dataclass(frozen=True)
class Lighting:
    """Layer 4 lighting: one directional light whose direction each row draws."""

    light: str
    direction_draws: tuple
    ambient: str
    render_settings: str
    object_look: str
    per_row_variation: str
    sensitivity_sweep: str
    unavailable: tuple  # (what, why) pairs


@dataclass(frozen=True)
class Scene:
    """Layers 1, 2 and 4, the arm path, physics and settling: what the three tasks share."""

    scene_id: str
    title: str
    source: str
    measured_by_hand: str
    estimated_from_photos: str
    frame: str
    station: tuple  # (key, value) pairs
    embodiment: tuple  # (key, value) pairs
    control: tuple  # (key, value) pairs, from protocol.py
    layout: Layout
    arm_path: ArmPath
    physics: tuple  # (key, value) pairs, from protocol.py
    settle: Settle
    cameras: tuple
    camera_rule: str
    lighting: Lighting


# ----- Tasks (layers 3 and 5) -----


@dataclass(frozen=True)
class Judge:
    """Carry judge shared by the routes of the three tasks."""

    scorer: str
    criterion_id: str
    routes: tuple
    lift_success_m: float
    hold_seconds: float
    held_rule: str
    place_error_tol_m: object
    grip_force_open_deadband_m: float
    open_ramp_frames: int
    opening_to_end_frames: int
    rest_window_frames: int
    place_tol_m: float
    rest_radius_m: float
    descent_factor: float
    release_drop_m: float
    carry_slip_tol_m: float
    set_down_speed_m_s: float
    drop_confirm_frames: int
    auxiliary_criterion_c: str


@dataclass(frozen=True)
class Cell:
    """One evaluation cell of a task.

    A cell with its own rows draws `start_settings` start settings from seeds `seed_base + i`.
    With `object_rule` "each" every start setting gives one row per object; with "cycle" the accepted start
    setting k gives one row of object k mod len(objects).
    A cell with `rows_from` re-scores another task's cell and has no rows of its own.
    A cell with `starts_from` has rows of its own on the start settings of another cell of its task, one row for each of its
    rows, with `given_share` of the force limit given to the policy.
    """

    name: str
    meaning: str
    headline: bool
    force_scored: bool
    why: str
    rows: int
    per_object: tuple  # (object id, rows) as declared; checked against the rule
    start_settings: int = 0
    objects: tuple = ()
    object_rule: str = "cycle"
    grasp: str = "central"  # "central" or "ga_s"
    seed_base: object = None
    rows_from: object = None  # (task id, cell name)
    starts_from: object = None  # cell name
    given_share: float = 1.0  # share of the limit of the limits file that the policy gets and the row is scored on

    def derived_rows(self) -> int:
        n = len(self.objects)
        return self.start_settings * n if self.object_rule == "each" else self.start_settings

    def derived_per_object(self) -> tuple:
        n = len(self.objects)
        if self.object_rule == "each":
            return tuple((o, self.start_settings) for o in self.objects)
        return tuple((o, len(range(i, self.start_settings, n))) for i, o in enumerate(self.objects))

    def rows_per_setting(self, n_settings: int) -> tuple:
        """Rows of each GA-S setting: accepted start setting k takes setting k mod n."""
        per_start = len(self.objects) if self.object_rule == "each" else 1
        return tuple(len(range(s, self.start_settings, n_settings)) * per_start for s in range(n_settings))


@dataclass(frozen=True)
class RowField:
    """One field of a start-state row."""

    name: str
    type: str
    unit: str
    meaning: str


@dataclass(frozen=True)
class ForceLimitGiven:
    """How the force limit reaches the policy: key, shape, source and wording."""

    key: str
    shape: str  # "one" or "ascending_list_of_3"
    source: str
    in_instruction: str
    not_scoring_grade: str
    why: str


@dataclass(frozen=True)
class HoldForce:
    """The holding force F_hold of PG-T2 and PG-T3 and its band, in multiples of the row's limit."""

    name: str
    waypoint: str
    definition: str
    band: tuple
    why: str


@dataclass(frozen=True)
class TouchRule:
    """PG-T3 contact events: what counts as a contact start and how many are allowed."""

    threshold_n: float
    break_substeps: int
    max_contact_starts: int
    count_window: str
    direct_grasp_allowed: bool
    contact_time_cap_s: object
    why: str


@dataclass(frozen=True)
class TouchWindow:
    """The close waypoint during which the arm stands and the policy may touch first (PG-T3)."""

    waypoint: str
    frames: int
    arm: str
    why: str


@dataclass(frozen=True)
class Contract:
    """Layer 5: the contract a person reads on the task page."""

    instruction: str
    objective: str
    success_rule: str
    time_cap_rule: str
    stages: tuple
    early_failure: tuple
    training_objects: tuple
    held_out_objects: tuple
    new_species: str
    training_data: str
    tracks: tuple
    reported: str
    frozen: str
    failure_classes: tuple = ()
    notes: tuple = ()  # (name, text) rows of this task's contract table


@dataclass(frozen=True)
class NotVaried:
    """A thing the task keeps fixed, its value and why."""

    what: str
    value_and_why: str


@dataclass(frozen=True)
class TaskSpec:
    """One task declaration: the shared scene plus this task's route, rows and contract."""

    id: str
    name: str
    spec_version: str
    scene: Scene
    route: str
    close_frames: int
    episode_frames: int
    touch_window: object  # TouchWindow or None
    judge: Judge
    objects: tuple
    per_row_physics: tuple
    grasp_factors: tuple
    cells: tuple
    row_fields: tuple
    invalid_starts: tuple
    force_limit: object  # ForceLimitGiven or None
    hold_force: object  # HoldForce or None
    touch_rule: object  # TouchRule or None
    grade_guess: object  # str or None
    contract: Contract
    not_varied: tuple
    frozen_file: object
    build_command: object

    @property
    def slug(self) -> str:
        return self.id.lower()

    @property
    def time_cap_s(self) -> float:
        """Time cap = the frames of the waypoints run / 60 fps."""
        return self.episode_frames / protocol.SIM_FPS

    def cell(self, name: str) -> Cell:
        for c in self.cells:
            if c.name == name:
                return c
        raise KeyError(f"{self.id} has no cell {name!r}; it has {[c.name for c in self.cells]}")

    def object(self, object_id: str) -> ObjectDecl:
        for o in self.objects:
            if o.id == object_id:
                return o
        raise KeyError(f"{self.id} has no object {object_id!r}")

    def ga_s_settings(self) -> tuple:
        return fixed_settings(self.grasp_factors)


# ----- Plain form and hashes -----


def plain(value):
    """A value as plain dicts, lists and scalars, in field order, for hashing and for the cell files."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], str) for p in value):
            # A tuple of (key, value) pairs is a mapping in the plain form.
            return {k: plain(v) for k, v in value}
        return [plain(v) for v in value]
    return value


def declaration(task: TaskSpec) -> dict:
    """The whole declaration of a task, in plain form, with its derived numbers."""
    d = plain(task)
    d["time_cap_s"] = task.time_cap_s
    d["ga_s_settings"] = plain(task.ga_s_settings())
    return d


def declaration_hash(task: TaskSpec) -> str:
    """SHA-256 of the whole declaration; the manifest and every cell file carry it."""
    return signature({"task_declaration": declaration(task)})


def rollout_declaration(task: TaskSpec) -> dict:
    """The part of a declaration the rollout signature covers."""
    return {
        "task": task.id,
        "spec_version": task.spec_version,
        "instruction": task.contract.instruction,
        "time_cap_frames": task.episode_frames,
        "route": task.route,
        "close_frames": task.close_frames,
        "stages": list(task.contract.stages),
        "early_failure": list(task.contract.early_failure),
    }


def rollout_declaration_hash(task: TaskSpec) -> str:
    """SHA-256 of `rollout_declaration`: item 1 of the rollout signature, and the frozen set's hash of the declaration."""
    return signature({"task_declaration": rollout_declaration(task)})


def judge_constants(task: TaskSpec) -> dict:
    """The judge constants of a task, for the scoring signature."""
    d = {
        "judge": plain(task.judge),
        "pad_contact_threshold_n": protocol.PAD_CONTACT_THRESHOLD_N,
        "transient_allowances_s": list(protocol.TRANSIENT_ALLOWANCES_S),
    }
    if task.touch_rule is not None:
        d["touch_rule"] = plain(task.touch_rule)
    if task.hold_force is not None:
        d["hold_force"] = plain(task.hold_force)
    return d


# ----- Checks -----


class DeclarationError(ValueError):
    """A declaration that cannot be generated into cells; it lists every problem found."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("invalid declaration:\n" + "\n".join(f"  - {p}" for p in self.problems))


def _check_draws(where, draws, problems):
    for d in draws:
        if not d.why:
            problems.append(f"{where}: draw {d.field} has no reason")
        if not d.low <= d.high:
            problems.append(f"{where}: draw {d.field} has low {d.low} above high {d.high}")


def _check_scene(scene: Scene, objects, problems):
    lay = scene.layout
    plate = lay.plate
    if not plate.inner_radius_m < plate.radius_m:
        problems.append("scene: the plate's inner radius is not inside its radius")
    # Pick and place points with the full jitter and the largest footprint stay inside the plate.
    largest = max((o.horizontal_half_diagonal_m(1.05) for o in objects), default=0.0)
    jitter = math.hypot(lay.pick_jitter_m, lay.pick_jitter_m)
    cx, cy = plate.centre_xy_m
    for name, (x, y) in (("pick", lay.pick_xy_m), ("place", (lay.pick_xy_m[0] + lay.carry_m, lay.pick_xy_m[1]))):
        reach = math.hypot(x - cx, y - cy) + jitter + largest
        if reach > plate.inner_radius_m:
            problems.append(f"scene: the {name} point reaches {reach:.4f} m from the plate centre, "
                            f"beyond the inner radius {plate.inner_radius_m} m")
    if not lay.workspace_z_m[0] <= lay.support_z_m < lay.workspace_z_m[1]:
        problems.append("scene: the support is outside the workspace height")
    for cam in scene.cameras:
        if (cam.width, cam.height) != (protocol.IMAGE_WIDTH, protocol.IMAGE_HEIGHT):
            problems.append(f"scene: camera {cam.name} is {cam.width}x{cam.height}, protocol says "
                            f"{protocol.IMAGE_WIDTH}x{protocol.IMAGE_HEIGHT}")
        fx = 0.5 * cam.width / math.tan(math.radians(0.5 * cam.fov_deg))
        if abs(fx - cam.fx_px) > 0.1 or cam.cx_px != 0.5 * cam.width or cam.cy_px != 0.5 * cam.height:
            problems.append(f"scene: camera {cam.name} intrinsics do not match its field of view ({fx:.2f} px)")
        _check_draws(f"camera {cam.name}", cam.swing, problems)
    if sorted(c.name for c in scene.cameras) != sorted(protocol.OBS_CAMERAS):
        problems.append("scene: the cameras are not the protocol's observation cameras")
    _check_draws("arm path start pose", scene.arm_path.start_pose_draws, problems)
    _check_draws("lighting", scene.lighting.direction_draws, problems)


def _check_task(task: TaskSpec, tasks, problems):
    where = task.id
    if task.id not in protocol.TASK_IDS or not task.name:
        problems.append(f"{where}: unknown task id or no name")
    frames = task.scene.arm_path.frames(task.close_frames)
    if sum(frames) != task.episode_frames:
        problems.append(f"{where}: waypoints add up to {sum(frames)} frames, the declaration says "
                        f"{task.episode_frames}")
    if task.touch_window is not None and task.touch_window.frames != task.close_frames:
        problems.append(f"{where}: the touch window is not the close waypoint")
    # Judge frames follow the arm path: the jaws should open at the second place waypoint.
    wps = task.scene.arm_path.waypoints
    place_idx = [i for i, w in enumerate(wps) if w.phase == "place"]
    if len(place_idx) != 2:
        problems.append(f"{where}: the arm path needs two place waypoints")
    else:
        to_end = sum(frames[place_idx[1]:])
        if task.judge.opening_to_end_frames != to_end:
            problems.append(f"{where}: judge opening_to_end_frames {task.judge.opening_to_end_frames} is not "
                            f"the {to_end} frames from the second place waypoint to the end")
    if task.judge.rest_window_frames != frames[-1]:
        problems.append(f"{where}: judge rest window is not the last waypoint")
    if task.route not in task.judge.routes:
        problems.append(f"{where}: route {task.route} is not one the judge accepts")

    ids = [o.id for o in task.objects]
    if len(set(ids)) != len(ids):
        problems.append(f"{where}: an object id is declared twice")
    for o in task.objects:
        if o.mesh.closing_axis not in ("x", "y", "z") or len(o.mesh.extent_m) != 3:
            problems.append(f"{where}: object {o.id} has no closing axis x, y or z on its mesh")
    con = task.contract
    if set(con.training_objects) & set(con.held_out_objects):
        problems.append(f"{where}: an object is both in training and held out")
    for o in (*con.training_objects, *con.held_out_objects):
        if o not in ids:
            problems.append(f"{where}: contract names object {o} that the task does not declare")
    _check_draws(where, task.per_row_physics, problems)
    for r in task.grasp_factors:
        if not r.why:
            problems.append(f"{where}: range {r.name} has no reason")
        if len(r.train) != 2 or r.train[0] > r.train[1]:
            problems.append(f"{where}: range {r.name} has no (low, high) training range")
    for s in task.ga_s_settings():
        outside = [n for (n, v), r in zip(s.values, task.grasp_factors) if not r.train[0] <= v <= r.train[1]]
        if not outside:
            problems.append(f"{where}: GA-S setting {s.index} lies inside the training range")
    for t in con.tracks:
        if t not in protocol.TRACKS:
            problems.append(f"{where}: unknown track {t}")

    names = [c.name for c in task.cells]
    if len(set(names)) != len(names):
        problems.append(f"{where}: a cell name is declared twice")
    if not any(c.headline for c in task.cells):
        problems.append(f"{where}: no headline cell")
    for c in task.cells:
        _check_cell(task, c, tasks, problems)

    fields_ = [f.name for f in task.row_fields]
    if len(set(fields_)) != len(fields_):
        problems.append(f"{where}: a row field is declared twice")
    for need in ("row_id", "task", "cell", "seed", "start_setting_id", "mesh_id", "mesh_sha256", "axis_scale",
                 "rest_mesh_sha256", "settled_state_sha256", "arm_plan_sha256"):
        if need not in fields_:
            problems.append(f"{where}: row field {need} is missing")
    if "limit_n" in fields_ or any("limit" in f for f in fields_):
        problems.append(f"{where}: a row holds a limit; limits live in the limits file")

    if task.force_limit is not None:
        if task.force_limit.shape == "ascending_list_of_3" and len(task.objects) != 3:
            problems.append(f"{where}: a list of three limits needs three graded objects")
        if task.force_limit.shape not in ("one", "ascending_list_of_3"):
            problems.append(f"{where}: unknown limit shape {task.force_limit.shape}")
    if task.hold_force is not None:
        lo, hi = task.hold_force.band
        if not 0.0 < lo < hi <= 1.0:
            problems.append(f"{where}: the hold band {task.hold_force.band} is not inside (0, 1]")
    for nv in task.not_varied:
        if not nv.value_and_why:
            problems.append(f"{where}: '{nv.what}' is kept fixed without a reason")


def _check_cell(task, c: Cell, tasks, problems):
    where = f"{task.id}/{c.name}"
    if c.rows_from is not None:
        src_task, src_cell = c.rows_from
        src = next((t for t in tasks if t.id == src_task), None)
        if src is None or src_cell not in [x.name for x in src.cells]:
            problems.append(f"{where}: rows come from {src_task}/{src_cell}, which is not declared")
            return
        s = src.cell(src_cell)
        if s.rows_from is not None:
            problems.append(f"{where}: rows come from a cell that has no rows of its own")
        if s.rows != c.rows or s.per_object != c.per_object:
            problems.append(f"{where}: rows {c.rows} {c.per_object} differ from {src_task}/{src_cell}")
        if c.headline and (src.route != task.route or src.episode_frames != task.episode_frames):
            problems.append(f"{where}: a headline cell re-scores rows of another route ({src.route})")
        if c.force_scored:
            problems.append(f"{where}: a re-scored cell cannot score force")
        return
    if not 0.0 < c.given_share <= 1.0:
        problems.append(f"{where}: the given share {c.given_share} is not inside (0, 1]")
    if c.starts_from is not None:
        src = next((x for x in task.cells if x.name == c.starts_from), None)
        if src is None or src.rows_from is not None or src.starts_from is not None:
            problems.append(f"{where}: start settings come from {c.starts_from}, which draws none")
            return
        same = ("rows", "per_object", "start_settings", "objects", "object_rule", "grasp", "force_scored", "headline")
        differ = [k for k in same if getattr(c, k) != getattr(src, k)]
        if differ or c.seed_base is not None:
            problems.append(f"{where}: {', '.join(differ) or 'seed_base'} differ from {c.starts_from}, whose start settings it uses")
        if c.given_share == src.given_share:
            problems.append(f"{where}: the same given share as {c.starts_from}")
        return
    if c.seed_base is None:
        problems.append(f"{where}: a cell with its own rows needs a seed base")
    if c.object_rule not in ("each", "cycle"):
        problems.append(f"{where}: unknown object rule {c.object_rule}")
    if c.grasp not in ("central", "ga_s"):
        problems.append(f"{where}: unknown grasp {c.grasp}")
    for o in c.objects:
        if o not in [x.id for x in task.objects]:
            problems.append(f"{where}: object {o} is not declared")
    if c.derived_rows() != c.rows:
        problems.append(f"{where}: {c.start_settings} start settings give {c.derived_rows()} rows, "
                        f"the declaration says {c.rows}")
    if c.derived_per_object() != c.per_object:
        problems.append(f"{where}: the object rule gives {c.derived_per_object()}, the declaration says "
                        f"{c.per_object}")
    if c.name != "train" and c.rows != protocol.ROWS_PER_CELL:
        problems.append(f"{where}: {c.rows} rows, the protocol gives {protocol.ROWS_PER_CELL} per cell")
    # Force is scored only on the central grasp, for which the limits are set.
    if c.force_scored and (c.grasp != "central" or not c.headline):
        problems.append(f"{where}: force is scored only on a headline cell of the central grasp")
    con = task.contract
    if c.name == "train" and not set(c.objects) <= set(con.training_objects):
        problems.append(f"{where}: the Train cell holds an object that is not a training object")
    if c.name == "ga_p" and not set(c.objects) <= set(con.held_out_objects):
        problems.append(f"{where}: the GA-P cell holds an object that is not held out")
    if c.grasp == "ga_s" and c.start_settings < len(task.ga_s_settings()):
        problems.append(f"{where}: fewer start settings than GA-S settings")


def _check_seed_bands(tasks, problems):
    bands = []
    for t in tasks:
        for c in t.cells:
            if c.rows_from is None and c.seed_base is not None:
                lo, hi = c.seed_base, c.seed_base + protocol.CELL_SEED_BAND - 1
                if lo < protocol.EVAL_SEED_MIN:
                    problems.append(f"{t.id}/{c.name}: seed base {lo} is below the evaluation seeds")
                for task_id, d_lo, d_hi in protocol.DEMO_SEEDS:
                    if lo <= d_hi and d_lo <= hi:
                        problems.append(f"{t.id}/{c.name}: seeds overlap the {task_id} demonstrations")
                for (other, o_lo, o_hi) in bands:
                    if lo <= o_hi and o_lo <= hi:
                        problems.append(f"{t.id}/{c.name}: seeds overlap {other}")
                bands.append((f"{t.id}/{c.name}", lo, hi))


def check(tasks) -> None:
    """Refuse declarations that cannot be generated into cells, listing every problem."""
    tasks = tuple(tasks)
    problems = []
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        problems.append("a task id is declared twice")
    for t in tasks:
        if t.scene is not tasks[0].scene:
            problems.append(f"{t.id}: does not use the shared scene")
        _check_task(t, tasks, problems)
    if tasks:
        _check_scene(tasks[0].scene, [o for t in tasks for o in t.objects], problems)
    _check_seed_bands(tasks, problems)
    own = sum(c.rows for t in tasks for c in t.cells if c.rows_from is None)
    if tasks and own != protocol.TOTAL_ROWS:
        problems.append(f"the tasks hold {own} rows of their own, the protocol says {protocol.TOTAL_ROWS}")
    if problems:
        raise DeclarationError(problems)
