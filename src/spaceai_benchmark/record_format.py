"""Record format 2.1: the episode record the runner writes and the scorers read.

A record is one trajectory Parquet file with the episode metadata in its footer (key `physgraspgen`).
It is format `physgraspgen-public` 2.0 (OpenPhysGraspGen docs/dataset/format.md @a063f2a) plus:
the four grasp force fields, two reserved fields,
and a `benchmark` footer block with the provenance every record carries.
Scorers read only this file; the frames file and the videos keep their 2.0 rules and the 2.0 check.
This module lists every column and footer key; record_check.py validates a file against it and writes one.
"""

import json
from dataclasses import dataclass

from . import protocol

FOOTER_KEY = "physgraspgen"

# ----- Trajectory columns -----


@dataclass(frozen=True)
class Column:
    """One column of the trajectory file: one row per recorded simulation step (60 per second)."""

    name: str
    type: str       # bool, int32, int64, float64, string, fixed_list, events
    unit: str
    shape: tuple    # shape of one row's value; "substeps" is the footer's benchmark.substeps_per_step
    nan_rule: str   # see NAN_RULES
    meaning: str
    since: str


# How a float column may hold NaN, keyed by the row's `finite` flag (format 2.0 "Values").
NAN_RULES = {
    "none": "not a float column",
    "finite": "finite in every row",
    "finite_or_nan": "finite or NaN in every row",
    "nan_exactly_where_not_finite": "NaN in every element exactly where `finite` is false, finite elsewhere",
    "finite_where_finite": "finite where `finite` is true; may be NaN where it is false",
}

COLUMNS = (
    # Format 2.0, trajectory file.
    Column("episode_uid", "string", "", (), "none", "the episode; equal in every row to the footer's", "2.0"),
    Column("sim_step", "int64", "", (), "none", "recorded step from the episode start, consecutive from 1", "2.0"),
    Column("sim_time_s", "float64", "s", (), "finite", "sim_step / recorded_fps", "2.0"),
    Column("finite", "bool", "", (), "none", "the object's state is finite at this step", "2.0"),
    Column("robot.waypoint", "int32", "", (), "none", "index of the waypoint being flown", "2.0"),
    Column("robot.phase", "string", "", (), "none", "the waypoint's phase, such as lift or hold; nonempty", "2.0"),
    Column("robot.ee_pose_cmd", "fixed_list", "m, quaternion xyzw", (7,), "finite",
           "end-effector pose commanded by the waypoint, world frame", "2.0"),
    Column("robot.ee_pose", "fixed_list", "m, quaternion xyzw", (7,), "finite_where_finite",
           "end-effector pose reached, world frame", "2.0"),
    Column("robot.arm_q_setpoint", "fixed_list", "rad", (6,), "finite", "arm joint setpoint of this step", "2.0"),
    Column("robot.arm_q", "fixed_list", "rad", (6,), "finite_where_finite", "arm joint positions reached", "2.0"),
    Column("robot.gripper_width_cmd_m", "float64", "m", (), "finite",
           "jaw opening the policy commanded (held between policy steps)", "2.0"),
    Column("robot.gripper_width_setpoint_m", "float64", "m", (), "finite",
           "jaw opening setpoint after the range clip and the speed cap", "2.0"),
    Column("robot.gripper_width_m", "float64", "m", (), "finite_where_finite", "jaw opening measured", "2.0"),
    Column("robot.grip_contact_width_m", "float64", "m", (), "finite_or_nan",
           "jaw opening at which the pads first carried force, NaN before", "2.0"),
    Column("object.centroid", "fixed_list", "m", (3,), "nan_exactly_where_not_finite",
           "centroid of the deformed object, world frame", "2.0"),
    Column("object.bbox_min", "fixed_list", "m", (3,), "nan_exactly_where_not_finite",
           "axis-aligned lower bound of the deformed object", "2.0"),
    Column("object.bbox_max", "fixed_list", "m", (3,), "nan_exactly_where_not_finite",
           "axis-aligned upper bound of the deformed object", "2.0"),
    Column("object.n_robot_contacts", "int32", "", (), "none", "robot contacts in the collision pipeline", "2.0"),
    Column("force.gripper_force_mag", "float64", "N", (), "finite_where_finite",
           "magnitude of the net force on the object from the gripper", "2.0"),
    Column("force.ground_force_mag", "float64", "N", (), "finite_where_finite",
           "magnitude of the net force on the object from the support", "2.0"),
    # Format 2.1: the four grasp force fields, every substep of the step.
    Column("force.jaw_normal_substeps_n", "fixed_list", "N", ("substeps", 2), "finite_where_finite",
           "F_j per substep and jaw (left, right): max(0, -a_j . g_j), g_j the pad's summed CONTACT_F rows, a_j the "
           "inner face normal (protocol.CLOSING_AXIS, COMPRESSION_CLAMP); never negative; the scored force is max over the jaws", "2.1"),
    Column("force.jaw_tangential_substeps_n", "fixed_list", "N", ("substeps", 2, 2), "finite_where_finite",
           "per substep and jaw, the pad's net force in the pad plane on the axes (t1, t2) of runner/fields.py", "2.1"),
    Column("contact.pad_in_contact", "fixed_list_bool", "", ("substeps", 2), "none",
           "per substep and jaw, F_j > 0.1 N (false where F_j is NaN); never shown to the policy", "2.1"),
    Column("contact.non_pad", "events", "", ("events",), "none",
           "non-pad contact events of the step's substeps, one per substep and per body or static shape with "
           "normal force: see EVENT_FIELDS", "2.1"),
)

# Fields of one contact.non_pad event (a list of structs per row; runner fields.non_pad_events).
EVENT_FIELDS = (
    ("substep", "int64", "", "substep index from the episode start; row s holds (s - 1) x substeps to s x substeps - 1"),
    ("body_id", "int32", "", "body that touched the object, -1 for a static shape"),
    ("shape_id", "int32", "", "static shape that touched the object, -1 for a body"),
    ("link_name", "string", "", "link or shape name, nonempty"),
    ("normal_force_n", "float64", "N", "sum of |f . n| over the contact records of that body or shape, positive"),
    ("impulse_ns", "float64", "N s", "normal_force_n x the substep length"),
    ("phase", "string", "", "the row's robot.phase"),
)


@dataclass(frozen=True)
class Reserved:
    """A format 2.1 field whose name is not known yet; it may not appear in a file until it is named."""

    slot: str
    status: str
    source: str


# Design 2: six new fields in 2.1, the four grasp force fields and two that are reserved.
# Naming one adds a column, so it must come with a new RECORD_FORMAT_VERSION: the 2.1 records written before it lack
# that column, and under the same version they would all fail the check.
RESERVED = (
    Reserved("design_recommendation_field_1", "name pending", "a design recommendation, not yet received"),
    Reserved("design_recommendation_field_2", "name pending", "a design recommendation, not yet received"),
)

# ----- Footer -----


@dataclass(frozen=True)
class FooterKey:
    """One key of the footer metadata (JSON under the Parquet footer key `physgraspgen`)."""

    name: str
    type: str
    meaning: str
    since: str


FOOTER_KEYS = (
    FooterKey("format", "string", f"`{protocol.RECORD_FORMAT}`", "2.0"),
    FooterKey("format_version", "string", f"`{protocol.RECORD_FORMAT_VERSION}`", "2.0"),
    FooterKey("dataset_name", "string", "the dataset the episode was written for, nonempty", "2.0"),
    FooterKey("dataset_version", "string", "its version, nonempty", "2.0"),
    FooterKey("license", "string", f"`{protocol.RECORD_LICENSE}` for benchmark records", "2.0"),
    FooterKey("episode_uid", "string", "the episode; [A-Za-z0-9][A-Za-z0-9._-]*, at most 100 characters", "2.0"),
    FooterKey("object_type", "string", "the object type, same rule as episode_uid", "2.0"),
    FooterKey("object_asset", "string", "the geometry asset, nonempty", "2.0"),
    FooterKey("label", "string", "success, fracture, fail or unknown", "2.0"),
    FooterKey("n_frames", "int", "rows of the frames file, at least 1", "2.0"),
    FooterKey("n_steps", "int", "rows of the trajectory file, at least 1", "2.0"),
    FooterKey("n_tets", "int", "tetrahedra of the object, at least 1", "2.0"),
    FooterKey("fps", "int", "published frame rate; divides recorded_fps", "2.0"),
    FooterKey("recorded_fps", "int", f"recorded rate, {protocol.SIM_FPS} for benchmark records", "2.0"),
    FooterKey("channels", "list", "ground-truth channels, in the order rgb, depth, force, stress, "
                                  "deformation_gradient, segmentation", "2.0"),
    FooterKey("cameras", "list", "cameras in the order front, wrist; empty exactly when no camera channel", "2.0"),
    FooterKey("image_size", "mapping", "per camera: height, width", "2.0"),
    FooterKey("segmentation_classes", "list or null", "the six mask classes, or null without segmentation", "2.0"),
    FooterKey("video", "mapping or null", "encoder settings, or null without rgb", "2.0"),
    FooterKey("ffmpeg_version", "string or null", "first line of `ffmpeg -version`, or null without rgb", "2.0"),
    FooterKey("video_sha256", "mapping or null", "per camera, the video's sha256, or null without rgb", "2.0"),
    FooterKey("facts", "mapping", "material, placement, lighting and camera, each a mapping with a value", "2.0"),
    FooterKey("task", "mapping or null", "the PG-T1 task block the carry scorer reads", "2.0"),
    FooterKey("header", "mapping or null", "the generator's episode header", "2.0"),
    FooterKey("generation_provenance", "mapping or null", "code and data that generated the episode", "2.0"),
    FooterKey("export_provenance", "mapping or null", "code and data that exported it", "2.0"),
    FooterKey("source_n_frames", "int or null", "generator's frame count, at least n_steps, or null", "2.0"),
    FooterKey("source_cut_at_row", "int", "row the export stopped at, -1 when it did not stop early", "2.0"),
    FooterKey("benchmark", "mapping", "benchmark provenance of the record: see BENCHMARK_KEYS", "2.1"),
)

# The `benchmark` block: what every record carries, and what scoring needs to refuse a record.
BENCHMARK_KEYS = (
    FooterKey("task_id", "string", "the task whose route the record ran, a key of TASK_RECORDS (PG-T1 re-scores "
                                   "PG-T2 and PG-T3 records)", "2.1"),
    FooterKey("cell", "string", "the cell of the row: train, ga_s or ga_p", "2.1"),
    FooterKey("row_id", "string", "the frozen start-state row", "2.1"),
    FooterKey("track", "string", "standard, touch or privileged", "2.1"),
    FooterKey("engine", "mapping", f"exactly newton {protocol.NEWTON_VERSION} and warp-lang {protocol.WARP_VERSION}",
              "2.1"),
    FooterKey("scoring_config_hash", "hex64", "values hash of the scoring configuration, protocol.SCORING_CONFIG_VALUES_SHA256", "2.1"),
    FooterKey("rollout_signature", "hex64", "signature.rollout_signature of the run", "2.1"),
    FooterKey("checkpoint_sha256", "hex64", "the policy checkpoint, or the canonical parameters of a scripted policy",
              "2.1"),
    FooterKey("arm_plan_sha256", "hex64", "the row's frozen arm plan", "2.1"),
    FooterKey("settled_state_sha256", "hex64", "the row's settled start state", "2.1"),
    FooterKey("mesh_id", "string", "the registered mesh of the object (meshes.py); equal to object_asset", "2.1"),
    FooterKey("mesh_sha256", "hex64", "sha256 of the registered mesh file", "2.1"),
    FooterKey("axis_scale", "mapping", "{x, y, z}: positive scales of the registered mesh along its own axes, about its "
                                       "box centre, before the placement yaw", "2.1"),
    FooterKey("rest_mesh_sha256", "hex64", "meshes.rest_mesh_sha256 of the rest mesh the engine got: float32 vertices, "
                                           "then int32 tets, little-endian", "2.1"),
    FooterKey("limit_n", "number or list", "the limit given to the policy: one positive number in PG-T2, three "
                                           "ascending ones in PG-T3", "2.1"),
    FooterKey("limits_version", "string", "the limits file the given limit came from: limits_<version>.json", "2.1"),
    FooterKey("limits_sha256", "hex64", "sha256 of that limits file", "2.1"),
    FooterKey("substeps_per_step", "int", f"substeps per recorded step, {protocol.SUBSTEPS}; the shape of the "
                                          "per-substep columns", "2.1"),
    FooterKey("policy_action_saturated", "int", "policy commands clipped to the width range", "2.1"),
    FooterKey("policy_action_rate_limited", "int", "substeps at which the speed cap clipped the width", "2.1"),
    FooterKey("grade_guess", "int or null", "PG-T3: the optional list index the policy gave (0 = lowest limit); null "
                                            "in PG-T2 or when the policy gives none", "2.1"),
)


@dataclass(frozen=True)
class SignatureField:
    """Where one of the two signatures lives and what it covers."""

    name: str
    lives_in: str
    covers: str


SIGNATURES = (
    SignatureField("rollout_signature", "every record: footer benchmark.rollout_signature",
                   "signature.ROLLOUT_PARTS: task declaration, solver and contact, scene and arm plans, frozen set, "
                   "gripper, policy interface, reset and termination, force cards, sensors, the given limit_n"),
    SignatureField("scoring_signature", "every scored result, beside the record's rollout_signature; not in the "
                                        "record, so new limits re-score without touching it",
                   "signature.SCORING_PARTS: scorer, judge constants, the numbers taken from the limits file, force cards sha256"),
)

# Footer values every benchmark record states the same way.
CHANNEL_ORDER = ("rgb", "depth", "force", "stress", "deformation_gradient", "segmentation")
CAMERA_ORDER = ("front", "wrist")
CAMERA_CHANNELS = ("rgb", "depth", "segmentation")
LABELS = ("success", "fracture", "fail", "unknown")
FACT_KINDS = ("material", "placement", "lighting", "camera")
SEGMENTATION_CLASSES = ("background", "object", "arm", "gripper", "support", "prop")

# Format 2.0 rules on names, image sizes and video settings.
# An episode uid or object type becomes a path component, so it may not be a device name that Windows reserves.
MAX_NAME_LENGTH = 100
WINDOWS_DEVICE_NAMES = frozenset(("con", "prn", "aux", "nul") + tuple(f"com{i}" for i in range(1, 10))
                                 + tuple(f"lpt{i}" for i in range(1, 10)))
MAX_PIXELS = 2**31 - 1
VIDEO_FIXED = {"codec": "av1", "pix_fmt": "yuv420p", "encoder": "libsvtav1"}
VIDEO_RANGES = {"crf": (1, 63), "gop": (2, None), "preset": (0, 11)}

# ----- The tasks whose records run rollouts -----


@dataclass(frozen=True)
class TaskRecord:
    """What the records of one task carry: its cells, and what it leaves out of or adds to the columns and keys of the format."""

    task_id: str
    cells: tuple
    omits: tuple = ()             # names of format columns, footer keys and benchmark keys the records leave out
    columns: tuple = ()
    benchmark_keys: tuple = ()
    dims: tuple = ()              # (size name in a column shape, benchmark key path that gives it)


# Tasks whose records run rollouts, with their cells; a task not listed here writes no records.
TASK_RECORDS = {
    "PG-T2": TaskRecord("PG-T2", ("train", "ga_s", "ga_p", "train_half")),
    "PG-T3": TaskRecord("PG-T3", ("train", "ga_s")),
}


def gpu_of(footer: dict):
    """The type of graphics card a record was simulated on, or None when its footer does not say."""
    made = footer.get("generation_provenance") or {}
    device = made.get("device")
    return made.get("gpu") or (device.get("gpu") if isinstance(device, dict) else device)


def task_record(task_id):
    """The TaskRecord of a task id, or None when the task writes no records."""
    return TASK_RECORDS.get(task_id)


def columns_of(task: "TaskRecord | None" = None) -> tuple:
    """The columns of a task's records in file order: the format's not left out, then the task's own."""
    if task is None:
        return COLUMNS
    return tuple(c for c in COLUMNS if c.name not in task.omits) + task.columns


def footer_keys_of(task: "TaskRecord | None" = None) -> tuple:
    return FOOTER_KEYS if task is None else tuple(k for k in FOOTER_KEYS if k.name not in task.omits)


def benchmark_keys_of(task: "TaskRecord | None" = None) -> tuple:
    if task is None:
        return BENCHMARK_KEYS
    return tuple(k for k in BENCHMARK_KEYS if k.name not in task.omits) + task.benchmark_keys


def dims_of(task, benchmark: dict) -> dict:
    """The named sizes of a task's column shapes, read from its benchmark block; None where one is missing."""
    out = {}
    for name, path in (task.dims if task is not None else ()):
        v = benchmark
        for part in path.split("."):
            v = v.get(part) if isinstance(v, dict) else None
        out[name] = v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None
    return out


def column_shape(col: Column, substeps: int, dims: dict = None) -> tuple:
    """The concrete shape of one row's value of a column; `dims` gives the task's named sizes."""
    sizes = {"substeps": substeps, **(dims or {})}
    return tuple(sizes[s] if isinstance(s, str) else s for s in col.shape)


def column_size(col: Column, substeps: int, dims: dict = None) -> int:
    n = 1
    for s in column_shape(col, substeps, dims):
        n *= s
    return n


def arrow_schema(substeps: int = protocol.SUBSTEPS, task: "TaskRecord | None" = None, dims: dict = None):
    """The Arrow schema of a format 2.1 trajectory file, column order and field metadata included; with `task`, the
    columns of that task's records."""
    import pyarrow as pa

    scalar = {"bool": pa.bool_(), "int32": pa.int32(), "int64": pa.int64(), "float64": pa.float64(),
              "string": pa.string()}
    fields = []
    for col in columns_of(task):
        meta = None
        if col.type in scalar:
            t = scalar[col.type]
        elif col.type in ("fixed_list", "fixed_list_bool"):
            item = pa.bool_() if col.type == "fixed_list_bool" else pa.float64()
            t = pa.list_(item, column_size(col, substeps, dims))
            meta = {"shape": json.dumps(list(column_shape(col, substeps, dims)))}
        elif col.type == "events":
            t = pa.list_(pa.struct([pa.field(n, scalar[ty], nullable=False) for n, ty, _, _ in EVENT_FIELDS]))
        else:
            raise ValueError(f"unknown column type {col.type}")
        fields.append(pa.field(col.name, t, nullable=False, metadata=meta))
    return pa.schema(fields)


def schema_table() -> str:
    """The schema as a Markdown table, for the docs and for a reader who wants it in one place."""
    lines = ["| Column | Type | Unit | Shape | NaN rule | Since | Meaning |", "|---|---|---|---|---|---|---|"]
    for c in COLUMNS:
        lines.append(f"| `{c.name}` | {c.type} | {c.unit} | {list(c.shape)} | {c.nan_rule} | {c.since} | "
                     f"{c.meaning} |")
    for r in RESERVED:
        lines.append(f"| ({r.slot}) | reserved | | | | 2.1 | {r.status}: {r.source} |")
    lines += ["", "| Footer key | Type | Since | Meaning |", "|---|---|---|---|"]
    for k in FOOTER_KEYS + tuple(FooterKey(f"benchmark.{b.name}", b.type, b.meaning, b.since) for b in BENCHMARK_KEYS):
        lines.append(f"| `{k.name}` | {k.type} | {k.since} | {k.meaning} |")
    for task in TASK_RECORDS.values():
        adds = bool(task.columns or task.benchmark_keys)
        if not (adds or task.omits):
            continue
        out = ", ".join(f"`{n}`" for n in task.omits)
        if task.omits and adds:
            lines += ["", f"{task.task_id} records leave out {out}, and add:"]
        elif task.omits:
            lines += ["", f"{task.task_id} records leave out {out}."]
            continue
        else:
            lines += ["", f"{task.task_id} records add:"]
        lines += ["", "| Column | Type | Unit | Shape | NaN rule | Since | Meaning |", "|---|---|---|---|---|---|---|"]
        for c in task.columns:
            lines.append(f"| `{c.name}` | {c.type} | {c.unit} | {list(c.shape)} | {c.nan_rule} | {c.since} | "
                         f"{c.meaning} |")
        for k in task.benchmark_keys:
            lines.append(f"| `benchmark.{k.name}` | {k.type} | | | | {k.since} | {k.meaning} |")
    return "\n".join(lines) + "\n"
