"""The format 2.0 frames file of a benchmark record that carries camera videos (rgb channel only).

A record (record_format.py) is the trajectory file the scorers read. When the episode has videos, format 2.0 also
wants a frames file: one row per published frame, the video frame's step, each camera's K and world-to-camera
transform, and the robot and object state of the trajectory at that step (OpenPhysGraspGen docs/dataset/format.md
@a063f2a, "Frames file"). The runner records no per-contact forces, depth, segmentation or stress, so the only
channel is rgb; the force magnitudes stay in the trajectory. The columns, their order and their Arrow types are
those of OpenPhysGraspGen's `check_dataset.frame_schema(("rgb",), cameras, image_size)` at a063f2a.

Both files of an episode carry the same footer, byte for byte (format 2.0 "Episode metadata").
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from .record_format import CAMERA_ORDER, FOOTER_KEY

CHANNELS = ("rgb",)
# Columns whose values are the trajectory's at the frame's step (format 2.0 "Values").
FROM_TRAJECTORY = ("robot.ee_pose_cmd", "robot.ee_pose", "robot.arm_q_setpoint", "robot.arm_q",
                   "robot.gripper_width_cmd_m", "robot.gripper_width_setpoint_m", "robot.gripper_width_m",
                   "robot.grip_contact_width_m", "robot.waypoint", "robot.phase", "object.centroid",
                   "object.bbox_min", "object.bbox_max", "object.n_robot_contacts")
MAY_BE_NAN = ("robot.grip_contact_width_m",)
ROTATION_TOL = 1e-6


def columns(cameras):
    """Every column of the frames file with these cameras, in order: name -> (dtype, shape)."""
    if list(cameras) != [c for c in CAMERA_ORDER if c in cameras] or not cameras:
        raise ValueError(f"cameras {cameras!r} are not a nonempty list in the order {CAMERA_ORDER}")
    cols = {"episode_uid": ("string", ()), "frame_index": ("int32", ()), "sim_step": ("int64", ()),
            "sim_time_s": ("float64", ()), "source_frame_index": ("int32", ())}
    # Field by field, each for every camera, as OpenPhysGraspGen's frame_columns orders them.
    for c in cameras:
        cols[f"rgb.{c}.sim_step"] = ("int64", ())
    for c in cameras:
        cols[f"rgb.{c}.video_frame"] = ("int32", ())
    for c in cameras:
        cols[f"camera.{c}.intrinsics"] = ("float64", (3, 3))
    for c in cameras:
        cols[f"camera.{c}.world_to_camera"] = ("float64", (4, 4))
    cols.update({
        "robot.ee_pose_cmd": ("float64", (7,)), "robot.ee_pose": ("float64", (7,)),
        "robot.arm_q_setpoint": ("float64", (6,)), "robot.arm_q": ("float64", (6,)),
        "robot.gripper_width_cmd_m": ("float64", ()), "robot.gripper_width_setpoint_m": ("float64", ()),
        "robot.gripper_width_m": ("float64", ()), "robot.grip_contact_width_m": ("float64", ()),
        "robot.waypoint": ("int32", ()), "robot.phase": ("string", ()),
        "object.centroid": ("float64", (3,)), "object.bbox_min": ("float64", (3,)), "object.bbox_max": ("float64", (3,)),
        "object.n_soft_contacts": ("int32", ()), "object.n_rigid_contacts": ("int32", ()),
        "object.n_robot_contacts": ("int32", ()),
    })
    return cols


def schema(cameras):
    import pyarrow as pa

    fields = []
    for name, (dtype, shape) in columns(cameras).items():
        value = pa.string() if dtype == "string" else pa.from_numpy_dtype(np.dtype(dtype))
        if shape:
            fields.append(pa.field(name, pa.list_(value, int(np.prod(shape))), nullable=False,
                                   metadata={"shape": json.dumps(list(shape))}))
        else:
            fields.append(pa.field(name, value, nullable=False))
    return pa.schema(fields)


def build_table(values: dict, footer: dict):
    """An Arrow table of the frames file; fixed lists may be given as arrays of shape (frames, ...)."""
    import pyarrow as pa

    sch = schema(footer["cameras"])
    unknown = [k for k in values if k not in sch.names]
    if unknown:
        raise ValueError(f"unknown columns {unknown}")
    arrays = []
    for f in sch:
        if f.name not in values:
            raise ValueError(f"column {f.name} is missing")
        v = values[f.name]
        if pa.types.is_fixed_size_list(f.type):
            v = np.asarray(v, dtype=np.float64)
            v = v.reshape(len(v), -1).tolist()
        elif not isinstance(v, list):
            v = np.asarray(v).tolist()
        arrays.append(pa.array(v, type=f.type))
    meta = {FOOTER_KEY: json.dumps(footer, sort_keys=False, separators=(",", ":"), allow_nan=False)}
    return pa.Table.from_arrays(arrays, schema=sch.with_metadata(meta))


def intrinsics_problem(k):
    k = np.asarray(k, dtype=np.float64).reshape(3, 3)
    if k[0, 1] != 0.0 or k[1, 0] != 0.0 or list(k[2]) != [0.0, 0.0, 1.0] or not (k[0, 0] > 0 and k[1, 1] > 0):
        return "is not a pinhole K: skew 0, K[1][0] 0, last row 0 0 1, positive focal lengths"
    return None


def world_to_camera_problem(t):
    t = np.asarray(t, dtype=np.float64).reshape(4, 4)
    r = t[:3, :3]
    if list(t[3]) != [0.0, 0.0, 0.0, 1.0]:
        return "last row is not 0 0 0 1"
    if np.abs(r @ r.T - np.eye(3)).max() > ROTATION_TOL or abs(np.linalg.det(r) - 1.0) > ROTATION_TOL:
        return f"rotation is not orthonormal with det +1 to within {ROTATION_TOL}"
    return None


def validate(table, footer, trajectory) -> list:
    """Problems of a frames file against its footer and its episode's trajectory table, as strings."""
    out = []
    cams = footer.get("cameras") or []
    if list(footer.get("channels") or []) != list(CHANNELS):
        return [f"channels {footer.get('channels')!r}: this frames file carries {list(CHANNELS)} only"]
    expected = schema(cams)
    if table.schema.names != expected.names:
        return [f"columns {table.schema.names} are not {expected.names}"]
    for f in expected:
        got = table.schema.field(f.name)
        if got.type != f.type or (got.metadata or None) != (f.metadata or None):
            out.append(f"{f.name}: type {got.type} {got.metadata} is not {f.type} {f.metadata}")
    raw = (table.schema.metadata or {}).get(FOOTER_KEY.encode())
    tr_raw = (trajectory.schema.metadata or {}).get(FOOTER_KEY.encode())
    if raw is None or raw != tr_raw:
        out.append("the footer is not the trajectory's, byte for byte")
    n = len(table)
    if footer.get("n_frames") != n or n < 1:
        out.append(f"n_frames {footer.get('n_frames')} but the frames file has {n} rows")
        return out
    rfps, fps = footer["recorded_fps"], footer["fps"]
    stride = rfps // fps
    step = np.asarray(table.column("sim_step").to_pylist())
    if not (step[0] > 0 and step[0] % stride == 0 and np.all(np.diff(step) == stride)):
        out.append(f"sim_step must start at a positive multiple of {stride} and go up by {stride}")
    if np.asarray(table.column("frame_index").to_pylist()).tolist() != list(range(n)):
        out.append("frame_index is not 0 to n - 1")
    if not np.array_equal(np.asarray(table.column("sim_time_s").to_pylist()), step / rfps):
        out.append("sim_time_s is not sim_step / recorded_fps")
    if set(table.column("episode_uid").to_pylist()) != {footer.get("episode_uid")}:
        out.append("episode_uid is not the footer's in every row")
    for c in cams:
        if not np.array_equal(np.asarray(table.column(f"rgb.{c}.sim_step").to_pylist()), step):
            out.append(f"rgb.{c}.sim_step is not the frame's sim_step")
        if np.asarray(table.column(f"rgb.{c}.video_frame").to_pylist()).tolist() != list(range(n)):
            out.append(f"rgb.{c}.video_frame is not frame_index")
        for name, rule in ((f"camera.{c}.intrinsics", intrinsics_problem),
                           (f"camera.{c}.world_to_camera", world_to_camera_problem)):
            vals = np.asarray(table.column(name).to_pylist(), dtype=np.float64)
            if not np.isfinite(vals).all():
                out.append(f"{name} must be finite")
                continue
            bad = [i for i, v in enumerate(vals) if rule(v)]
            if bad:
                out.append(f"{name} {rule(vals[bad[0]])} in {len(bad)} frames (first {bad[0]})")
    # The trajectory's values at each frame's step.
    t_step = np.asarray(trajectory.column("sim_step").to_pylist())
    pos = {int(s): i for i, s in enumerate(t_step)}
    missing = [int(s) for s in step if int(s) not in pos]
    if missing:
        out.append(f"frames at steps the trajectory does not have: {missing[:5]}")
        return out
    rows = [pos[int(s)] for s in step]
    finite = np.asarray(trajectory.column("finite").to_pylist())[rows]
    if not finite.all():
        out.append("a frame lies on a step whose object state is not finite")
    for name in FROM_TRAJECTORY:
        a = table.column(name).to_pylist()
        b = [trajectory.column(name)[i].as_py() for i in rows]
        if name == "robot.phase":
            if a != b or not all(isinstance(x, str) and x for x in a):
                out.append(f"{name} is not the trajectory's at the frame's step, or is empty")
            continue
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if not np.array_equal(a, b, equal_nan=True):
            out.append(f"{name} is not the trajectory's at the frame's step")
        elif name not in MAY_BE_NAN and not np.isfinite(a).all():
            out.append(f"{name} must be finite")
    for name in ("object.n_soft_contacts", "object.n_rigid_contacts"):
        if min(table.column(name).to_pylist()) < 0:
            out.append(f"{name} is negative")
    return out


def write(path, values: dict, footer: dict, trajectory):
    """Write a frames file; refuses, writing nothing, one that does not validate against its trajectory."""
    import pyarrow.parquet as pq

    table = build_table(values, footer)
    problems = validate(table, footer, trajectory)
    if problems:
        raise ValueError("frames file refused:\n" + "\n".join(f"  {p}" for p in problems))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()
