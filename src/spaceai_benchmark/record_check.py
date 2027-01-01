"""Validator and writer of format 2.1 records.

`validate_table(table, footer)` checks a record in memory and `validate_record(path)` checks a file; both return
every problem found, not only the first.
`write_record` refuses to write a record that would not validate.
`python -m spaceai_benchmark.record_check RECORD.parquet [--limits FILE] [--rollout-signature HEX]` prints every
problem and exits 0 when there is none, 1 when there are problems, 2 when it cannot run.
Reading and writing need pyarrow (the `records` extra).
"""

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import limits as limits_mod
from . import protocol, strict_json, tasks
from .record_format import (
    CAMERA_CHANNELS,
    CAMERA_ORDER,
    CHANNEL_ORDER,
    EVENT_FIELDS,
    FACT_KINDS,
    FOOTER_KEY,
    LABELS,
    MAX_NAME_LENGTH,
    MAX_PIXELS,
    RESERVED,
    SEGMENTATION_CLASSES,
    TASK_RECORDS,
    VIDEO_FIXED,
    VIDEO_RANGES,
    WINDOWS_DEVICE_NAMES,
    arrow_schema,
    benchmark_keys_of,
    column_shape,
    columns_of,
    dims_of,
    footer_keys_of,
    task_record,
)
from .signature import is_hex64

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
MAX_LISTED_ROWS = 5
SCHEMA_NOTE = f"format {protocol.RECORD_FORMAT_VERSION}, with {len(RESERVED)} reserved fields"


@dataclass(frozen=True)
class Problem:
    """One problem of a record: a short code, where it is, and what is wrong."""

    code: str
    where: str
    message: str

    def __str__(self):
        return f"[{self.code}] {self.where}: {self.message}"


def _rows(mask) -> str:
    idx = np.flatnonzero(mask)
    head = ", ".join(str(int(i)) for i in idx[:MAX_LISTED_ROWS])
    return f"{idx.size} rows (first: {head})"


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _text(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _strict_footer(raw: bytes):
    """Footer JSON: one object of strict JSON (strict_json.py)."""
    data = strict_json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("the footer is not a JSON object")
    return data


# ----- Columns -----


def _type_matches(actual, expected) -> bool:
    """Arrow type equality that ignores the names Parquet gives list items."""
    import pyarrow as pa

    if pa.types.is_fixed_size_list(expected):
        return (pa.types.is_fixed_size_list(actual) and actual.list_size == expected.list_size
                and _type_matches(actual.value_type, expected.value_type))
    if pa.types.is_list(expected):
        return pa.types.is_list(actual) and _type_matches(actual.value_type, expected.value_type)
    if pa.types.is_struct(expected):
        if not pa.types.is_struct(actual) or actual.num_fields != expected.num_fields:
            return False
        return all(actual.field(i).name == expected.field(i).name
                   and _type_matches(actual.field(i).type, expected.field(i).type)
                   for i in range(expected.num_fields))
    return actual.equals(expected)


def _shape(meta):
    """The shape a field's metadata gives, or None when it gives none that can be read."""
    try:
        return json.loads(meta)
    except (TypeError, ValueError):
        return None


def _null_count(array) -> int:
    """Nulls of an Arrow array at any depth: rows, list items and struct fields."""
    import pyarrow as pa

    n, t = array.null_count, array.type
    if pa.types.is_struct(t):
        n += sum(_null_count(child) for child in array.flatten())
    elif pa.types.is_list(t) or pa.types.is_fixed_size_list(t):
        n += _null_count(array.flatten())
    return n


def _check_columns(table, substeps, out, task=None, dims=None):
    expected = arrow_schema(substeps, task, dims)
    names, want = table.schema.names, expected.names
    unknown = [n for n in names if n not in want]
    missing = [n for n in want if n not in names]
    repeated = [n for n in want if names.count(n) > 1]
    if unknown:
        out.append(Problem("columns", "schema", f"unknown columns {unknown}"))
    if missing:
        out.append(Problem("columns", "schema", f"missing columns {missing}"))
    if repeated:
        out.append(Problem("columns", "schema", f"repeated columns {repeated}"))
    if not unknown and not missing and not repeated and names != want:
        out.append(Problem("columns", "schema", "columns are not in the format's order"))
    ok = []
    for f in expected:
        if f.name in missing or f.name in repeated:
            continue
        got = table.schema.field(f.name)
        if not _type_matches(got.type, f.type):
            out.append(Problem("types", f.name, f"type {got.type}, the format says {f.type}"))
            continue
        if f.metadata:
            meta = (got.metadata or {}).get(b"shape")
            if _shape(meta) != _shape(f.metadata[b"shape"]):
                out.append(Problem("shape", f.name, f"field metadata shape {meta!r}, the format says "
                                                    f"{f.metadata[b'shape'].decode()}"))
        if got.nullable:
            out.append(Problem("nulls", f.name, "the schema lets the column hold nulls"))
        nulls = sum(_null_count(chunk) for chunk in table.column(f.name).chunks)
        if nulls:
            out.append(Problem("nulls", f.name, f"{nulls} null values"))
            continue
        ok.append(f.name)
    return ok


def _np(table, name):
    """A scalar column as a numpy array."""
    return table.column(name).combine_chunks().to_numpy(zero_copy_only=False)


def _fixed(table, name, shape):
    """A fixed-list column as an array of shape (rows, *shape)."""
    col = table.column(name).combine_chunks()
    flat = col.flatten().to_numpy(zero_copy_only=False)
    return np.asarray(flat).reshape((len(table),) + tuple(shape))


def _check_floats(name, values, rule, finite, out):
    """Apply a NaN rule of format 2.0 to a float column of shape (rows, ...)."""
    v = values.reshape(len(values), -1)
    fin = np.isfinite(v)
    isnan = np.isnan(v)
    if rule == "finite":
        bad = ~fin.all(axis=1)
        if bad.any():
            out.append(Problem("values", name, f"not finite in {_rows(bad)}"))
    elif rule == "finite_or_nan":
        bad = ~(fin | isnan).all(axis=1)
        if bad.any():
            out.append(Problem("values", name, f"infinite in {_rows(bad)}"))
    elif rule == "nan_exactly_where_not_finite":
        bad = (finite & ~fin.all(axis=1)) | (~finite & ~isnan.all(axis=1))
        if bad.any():
            out.append(Problem("values", name, f"not NaN exactly where `finite` is false in {_rows(bad)}"))
    elif rule == "finite_where_finite":
        bad = (finite & ~fin.all(axis=1)) | (~finite & ~(fin | isnan).all(axis=1))
        if bad.any():
            out.append(Problem("values", name, f"not finite where `finite` is true, or infinite, in {_rows(bad)}"))


def _check_values(table, footer, substeps, ok_cols, out, task=None, dims=None):
    n = len(table)
    col = {c.name: c for c in columns_of(task)}
    if "finite" not in ok_cols:
        return
    finite = _np(table, "finite").astype(bool)
    if "sim_step" in ok_cols:
        step = _np(table, "sim_step")
        if not np.array_equal(step, np.arange(1, n + 1)):
            out.append(Problem("rows", "sim_step", "steps are not consecutive from 1"))
        rfps = footer.get("recorded_fps")
        if "sim_time_s" in ok_cols and _int(rfps) and rfps > 0:
            t = _np(table, "sim_time_s")
            bad = ~(np.abs(t - step / rfps) <= 1e-9)
            if bad.any():
                out.append(Problem("values", "sim_time_s", f"not sim_step / recorded_fps in {_rows(bad)}"))
    if "episode_uid" in ok_cols:
        uids = set(table.column("episode_uid").to_pylist())
        if uids != {footer.get("episode_uid")}:
            out.append(Problem("values", "episode_uid", f"values {sorted(uids)[:3]} are not the footer's episode"))
    if "robot.phase" in ok_cols:
        phases = table.column("robot.phase").to_pylist()
        empty = np.array([not _text(p) for p in phases])
        if empty.any():
            out.append(Problem("values", "robot.phase", f"empty in {_rows(empty)}"))
    for name in ok_cols:
        c = col[name]
        if c.nan_rule == "none":
            continue
        shape = column_shape(c, substeps, dims)
        values = _fixed(table, name, shape) if shape else _np(table, name)
        _check_floats(name, np.asarray(values, dtype=np.float64), c.nan_rule, finite, out)

    # The grasp force fields: F_j is never negative, and pad_in_contact is F_j > 0.1 N.
    normal = None
    if "force.jaw_normal_substeps_n" in ok_cols:
        normal = _fixed(table, "force.jaw_normal_substeps_n", (substeps, 2))
        neg = (normal < 0).reshape(n, -1).any(axis=1)
        if neg.any():
            out.append(Problem("values", "force.jaw_normal_substeps_n", f"negative in {_rows(neg)}"))
    if normal is not None and "contact.pad_in_contact" in ok_cols:
        pad = _fixed(table, "contact.pad_in_contact", (substeps, 2)).astype(bool)
        want = np.nan_to_num(normal, nan=0.0) > protocol.PAD_CONTACT_THRESHOLD_N
        bad = (pad != want).reshape(n, -1).any(axis=1)
        if bad.any():
            out.append(Problem("values", "contact.pad_in_contact",
                               f"not F_j > {protocol.PAD_CONTACT_THRESHOLD_N} N in {_rows(bad)}"))
    if "contact.non_pad" in ok_cols:
        _check_events(table, footer, substeps, ok_cols, out)


def _check_events(table, footer, substeps, ok_cols, out):
    rfps = footer.get("recorded_fps")
    dt = 1.0 / (rfps * substeps) if _int(rfps) and rfps > 0 else None
    steps = _np(table, "sim_step") if "sim_step" in ok_cols else None
    phases = table.column("robot.phase").to_pylist() if "robot.phase" in ok_cols else None
    bad = {}

    def note(kind, row):
        bad.setdefault(kind, []).append(row)

    for r, events in enumerate(table.column("contact.non_pad").to_pylist()):
        seen = set()
        for ev in events:
            key = (ev["substep"], ev["body_id"], ev["shape_id"])
            if key in seen:
                note("more than one event of a body or shape in a substep", r)
            seen.add(key)
            if steps is not None:
                lo = (int(steps[r]) - 1) * substeps
                if not lo <= ev["substep"] < lo + substeps:
                    note("substep outside the row's substeps", r)
            if (ev["body_id"] >= 0) == (ev["shape_id"] >= 0) or min(ev["body_id"], ev["shape_id"]) < -1:
                note("not exactly one of body_id and shape_id (the other -1)", r)
            if not ev["link_name"]:
                note("empty link_name", r)
            f = ev["normal_force_n"]
            if not (math.isfinite(f) and f > 0):
                note("normal_force_n not finite and positive", r)
            elif dt is not None and not math.isclose(ev["impulse_ns"], f * dt, rel_tol=1e-9, abs_tol=1e-15):
                note("impulse_ns is not normal_force_n x the substep length", r)
            if phases is not None and ev["phase"] != phases[r]:
                note("phase is not the row's robot.phase", r)
    for kind, rows in bad.items():
        mask = np.zeros(len(table), dtype=bool)
        mask[rows] = True
        out.append(Problem("values", "contact.non_pad", f"{kind} in {_rows(mask)}"))


# ----- Footer -----


def _safe_name(v) -> bool:
    """Whether a name can be a path component on every file system."""
    return (isinstance(v, str) and NAME_RE.fullmatch(v) is not None and len(v) <= MAX_NAME_LENGTH
            and not v.endswith(".") and v.split(".", 1)[0].lower() not in WINDOWS_DEVICE_NAMES)


def _holds_a_value(v) -> bool:
    """Whether a mapping has a value that is not null, at any depth."""
    return isinstance(v, dict) and any(_holds_a_value(x) if isinstance(x, dict) else x is not None for x in v.values())


def _image_size(v, rgb) -> bool:
    if not (isinstance(v, dict) and set(v) == {"height", "width"} and all(_int(x) and x > 0 for x in v.values())):
        return False
    return v["height"] * v["width"] <= MAX_PIXELS and not (rgb and (v["height"] % 2 or v["width"] % 2))


def _video_settings(v) -> bool:
    if not (isinstance(v, dict) and set(v) == {*VIDEO_FIXED, *VIDEO_RANGES}):
        return False
    return (all(v[k] == want for k, want in VIDEO_FIXED.items())
            and all(_int(v[k]) and lo <= v[k] and (hi is None or v[k] <= hi) for k, (lo, hi) in VIDEO_RANGES.items()))


def _check_footer(footer, n_rows, out, task=None):
    keys = [k.name for k in footer_keys_of(task)]
    missing = [k for k in keys if k not in footer]
    extra = [k for k in footer if k not in keys]
    if missing:
        out.append(Problem("footer", "keys", f"missing keys {missing}"))
    if extra:
        out.append(Problem("footer", "keys", f"unknown keys {extra}"))
    g = footer.get

    def bad(key, msg):
        out.append(Problem("footer", key, msg))

    if g("format") != protocol.RECORD_FORMAT or g("format_version") != protocol.RECORD_FORMAT_VERSION:
        out.append(Problem("format", "format", f"{g('format')} {g('format_version')} is not "
                                               f"{protocol.RECORD_FORMAT} {protocol.RECORD_FORMAT_VERSION}"))
    if g("license") != protocol.RECORD_LICENSE:
        bad("license", f"{g('license')!r} is not {protocol.RECORD_LICENSE}")
    for k in ("dataset_name", "dataset_version", "object_asset"):
        if not _text(g(k)):
            bad(k, "must be a nonempty string")
    for k in ("episode_uid", "object_type"):
        if not _safe_name(g(k)):
            bad(k, f"{g(k)!r} is not a safe path component")
    if g("label") not in LABELS:
        bad("label", f"{g('label')!r} is not one of {list(LABELS)}")
    for k in ("n_frames", "n_steps", "n_tets"):
        if k in keys and not (_int(g(k)) and g(k) >= 1):
            bad(k, "must be an integer of at least 1")
    if _int(g("n_steps")) and g("n_steps") != n_rows:
        out.append(Problem("n_steps", "n_steps", f"{g('n_steps')} but the trajectory has {n_rows} rows"))
    fps, rfps = g("fps"), g("recorded_fps")
    if not (_int(fps) and _int(rfps) and fps > 0 and rfps > 0 and rfps % fps == 0):
        bad("fps", "fps and recorded_fps must be positive integers and fps must divide recorded_fps")
    if rfps != protocol.SIM_FPS:
        out.append(Problem("recorded_fps", "recorded_fps", f"{rfps}, the protocol records at {protocol.SIM_FPS}"))
    channels, cameras = g("channels"), g("cameras")
    if not (isinstance(channels, list) and channels == [c for c in CHANNEL_ORDER if c in channels]
            and len(set(channels)) == len(channels)):
        bad("channels", f"{channels!r} is not a list of {list(CHANNEL_ORDER)} in that order")
        channels = []
    if not (isinstance(cameras, list) and cameras == [c for c in CAMERA_ORDER if c in cameras]
            and len(set(cameras)) == len(cameras)):
        bad("cameras", f"{cameras!r} is not a list of {list(CAMERA_ORDER)} in that order")
        cameras = []
    has_camera_channel = any(c in CAMERA_CHANNELS for c in channels)
    if bool(cameras) != has_camera_channel:
        bad("cameras", "must be empty exactly when no camera channel is listed")
    rgb = "rgb" in channels
    size = g("image_size")
    if not (isinstance(size, dict) and set(size) == set(cameras) and all(_image_size(v, rgb) for v in size.values())):
        bad("image_size", f"must give height and width for each camera, at most {MAX_PIXELS} pixels, and both even "
                          "with rgb")
    seg = g("segmentation_classes")
    if ("segmentation" in channels) != (seg is not None) or (seg is not None and seg != list(SEGMENTATION_CLASSES)):
        bad("segmentation_classes", "must list the six classes with segmentation, and be null without")
    if not (_video_settings(g("video")) if rgb else g("video") is None):
        bad("video", f"must hold {VIDEO_FIXED} and crf, gop and preset in range with rgb, and be null without")
    digests = g("video_sha256")
    if not (isinstance(digests, dict) and set(digests) == set(cameras) and all(is_hex64(v) for v in digests.values())
            if rgb else digests is None):
        bad("video_sha256", "must give each camera's sha256 with rgb, and be null without")
    if not (_text(g("ffmpeg_version")) if rgb else g("ffmpeg_version") is None):
        bad("ffmpeg_version", "must be a nonempty string with rgb and null without")
    facts = g("facts")
    if not isinstance(facts, dict) or not all(_holds_a_value(facts.get(k)) for k in FACT_KINDS):
        bad("facts", f"must hold {list(FACT_KINDS)}, each a mapping with a value that is not null")
    for k in ("task", "header", "generation_provenance", "export_provenance"):
        if g(k) is not None and not isinstance(g(k), dict):
            bad(k, "must be a mapping or null")
    src = g("source_n_frames")
    if src is not None and not (_int(src) and _int(g("n_steps")) and src >= g("n_steps")):
        bad("source_n_frames", "must be null or an integer of at least n_steps")
    if not (_int(g("source_cut_at_row")) and g("source_cut_at_row") >= -1):
        bad("source_cut_at_row", "must be an integer of at least -1")


def _check_benchmark(b, out, task=None) -> int:
    """Checks of the `benchmark` block; returns the substep count the columns should have."""
    if not isinstance(b, dict):
        out.append(Problem("provenance", "benchmark", "the benchmark block is missing or not a mapping"))
        return protocol.SUBSTEPS
    keys = [k.name for k in benchmark_keys_of(task)]
    missing = [k for k in keys if k not in b]
    extra = [k for k in b if k not in keys]
    if missing:
        out.append(Problem("provenance", "benchmark", f"missing keys {missing}"))
    if extra:
        out.append(Problem("provenance", "benchmark", f"unknown keys {extra}"))
    g = b.get

    def bad(key, msg, code="provenance"):
        out.append(Problem(code, f"benchmark.{key}", msg))

    task_id = g("task_id")
    if task is None:
        bad("task_id", f"{task_id!r} is not one of the tasks that run rollouts, {', '.join(TASK_RECORDS)}")
    elif g("cell") not in task.cells:
        bad("cell", f"{g('cell')!r} is not a cell of {task_id}")
    if not (isinstance(g("row_id"), str) and g("row_id")):
        bad("row_id", "must be a nonempty string")
    if g("track") not in protocol.TRACKS:
        bad("track", f"{g('track')!r} is not one of {list(protocol.TRACKS)}")
    engine = {"newton": protocol.NEWTON_VERSION, "warp-lang": protocol.WARP_VERSION}
    if g("engine") != engine:
        bad("engine", f"{g('engine')!r} is not exactly {engine}", code="engine")
    if not (isinstance(g("mesh_id"), str) and NAME_RE.fullmatch(g("mesh_id"))):
        bad("mesh_id", f"{g('mesh_id')!r} is not a registered mesh id")
    scale = g("axis_scale")
    if "axis_scale" in keys and not (isinstance(scale, dict) and set(scale) == {"x", "y", "z"}
                                     and all(_number(v) and v > 0 for v in scale.values())):
        bad("axis_scale", f"{scale!r} is not {{x, y, z}} with positive scales")
    for k in ("scoring_config_hash", "rollout_signature", "checkpoint_sha256", "arm_plan_sha256",
              "settled_state_sha256", "mesh_sha256", "rest_mesh_sha256", "limits_sha256"):
        if k in keys and not is_hex64(g(k)):
            bad(k, "must be a lower-case sha256 in hex")
    task = task_id
    limit = g("limit_n")
    if task == "PG-T2" and not (_number(limit) and limit > 0):
        bad("limit_n", f"{limit!r}: {task} gives one positive limit")
    if task == "PG-T3" and not (isinstance(limit, list) and len(limit) == 3 and all(_number(v) and v > 0 for v in limit)
                                and limit == sorted(limit)):
        bad("limit_n", f"{limit!r}: PG-T3 gives three positive limits in ascending order")
    v = g("limits_version")
    if "limits_version" in keys and not (isinstance(v, str) and limits_mod.VERSION_RE.fullmatch(v)):
        bad("limits_version", f"{v!r} is not <yyyymmdd>_<source>")
    for k in ("policy_action_saturated", "policy_action_rate_limited"):
        if not (_int(g(k)) and g(k) >= 0):
            bad(k, "must be a non-negative integer")
    guess = g("grade_guess")
    if "grade_guess" in keys and guess is not None and (task != "PG-T3" or not (_int(guess) and 0 <= guess <= 2)):
        bad("grade_guess", f"{guess!r}: only PG-T3 gives a guess, a list index 0 to 2")
    sub = g("substeps_per_step")
    if sub != protocol.SUBSTEPS:
        bad("substeps_per_step", f"{sub!r}, the protocol runs {protocol.SUBSTEPS} substeps per frame")
    return sub if _int(sub) and sub > 0 else protocol.SUBSTEPS


# ----- Entry points -----


def validate_table(table, footer) -> list:
    """Every problem of a record held in memory: an Arrow table and its footer mapping."""
    out = []
    if not isinstance(footer, dict):
        return [Problem("footer", FOOTER_KEY, "the footer is not a mapping")]
    b = footer.get("benchmark")
    task = task_record(b.get("task_id")) if isinstance(b, dict) else None
    _check_footer(footer, len(table), out, task)
    substeps = _check_benchmark(b, out, task)
    if isinstance(b, dict) and "mesh_id" in b and b.get("mesh_id") != footer.get("object_asset"):
        out.append(Problem("provenance", "benchmark.mesh_id", f"{b.get('mesh_id')!r} is not the footer's object_asset "
                                                              f"{footer.get('object_asset')!r}"))
    dims = dims_of(task, b if isinstance(b, dict) else {})
    unsized = sorted(k for k, v in dims.items() if v is None)
    if unsized:
        out.append(Problem("provenance", "benchmark", f"no positive integer size for the column dimensions {unsized}"))
        return out
    ok = _check_columns(table, substeps, out, task, dims)
    _check_values(table, footer, substeps, ok, out, task, dims)
    return out


def read_record(path):
    """The table and footer of a record file; raises ValueError when it cannot be read as a record."""
    import pyarrow.parquet as pq

    try:
        try:
            table = pq.read_table(path, page_checksum_verification=True)
        except TypeError:
            table = pq.read_table(path)
    except Exception as e:  # pyarrow raises several types for a damaged file
        raise ValueError(f"not a readable Parquet file: {e}") from e
    meta = table.schema.metadata or {}
    if FOOTER_KEY.encode() not in meta:
        raise ValueError(f"no footer key {FOOTER_KEY!r}")
    try:
        footer = _strict_footer(meta[FOOTER_KEY.encode()])
    except (ValueError, UnicodeDecodeError) as e:
        raise ValueError(f"footer is not strict JSON: {e}") from e
    return table, footer


def _check_limit_given(footer, data, name, out):
    """`benchmark.limit_n` against the limits file: the limit of the row's grade in PG-T2, the three in PG-T3.

    The grade is the one `facts.material` names. A record that names none is held to the grades of its cell.
    """
    b = footer["benchmark"]
    task_id, cell_name = b.get("task_id"), b.get("cell")
    try:
        task = tasks.task(task_id)
        cell = next(c for c in task.cells if c.name == cell_name)
    except (KeyError, StopIteration):
        return  # _check_benchmark has reported the task or the cell
    declared, shape, share = task.objects, task.force_limit.shape, cell.given_share
    objects = [o for o in declared if o.id in cell.objects and o.species == footer.get("object_type")]
    facts = footer.get("facts")
    material = facts.get("material") if isinstance(facts, dict) else None
    grade = material.get("grade") if isinstance(material, dict) else None
    if grade is not None:
        objects = [o for o in objects if o.grade == grade]
    given = {}
    for o in objects:
        grades = tuple(x.grade for x in declared if x.species == o.species)
        try:
            given[o.grade] = limits_mod.given_to_policy(data, shape, o.species, o.grade, grades, share)
        except (KeyError, ValueError):
            continue  # the file has no limit to give this grade
    if b.get("limit_n") not in given.values():
        what = f"{footer.get('object_type')} {grade if grade is not None else 'of any grade'} in {task_id} {cell_name}"
        out.append(Problem("limits", "benchmark.limit_n",
                           f"{b.get('limit_n')!r} is not what {name} gives {what}: {given or 'no limit'}"))


def validate_record(path, limits_path=None, rollout_signature=None) -> list:
    """Every problem of a record file, optionally against a limits file and a release rollout signature."""
    try:
        table, footer = read_record(path)
    except ValueError as e:
        return [Problem("unreadable", str(path), str(e))]
    out = validate_table(table, footer)
    b = footer.get("benchmark") if isinstance(footer.get("benchmark"), dict) else {}
    if limits_path is not None:
        lp = Path(limits_path)
        problems = limits_mod.validate_file(lp)
        if problems:
            out.append(Problem("limits", lp.name, "; ".join(problems)))
        else:
            data, sha = limits_mod.load(lp)
            if b.get("limits_version") == data["version"] and b.get("limits_sha256") == sha:
                _check_limit_given(footer, data, lp.name, out)
            if b.get("limits_version") != data["version"]:
                out.append(Problem("limits", "benchmark.limits_version",
                                   f"{b.get('limits_version')!r} is not the file's version {data['version']}"))
            if b.get("limits_sha256") != sha:
                out.append(Problem("limits", "benchmark.limits_sha256", f"is not the sha256 {sha[:12]} of {lp.name}"))
    if rollout_signature is not None and b.get("rollout_signature") != rollout_signature:
        out.append(Problem("signature", "benchmark.rollout_signature",
                           f"{str(b.get('rollout_signature'))[:12]} is not the release {rollout_signature[:12]}"))
    return out


def build_table(columns: dict, footer: dict):
    """An Arrow table of a record from column values; fixed lists may be given as arrays of shape (rows, ...)."""
    import pyarrow as pa

    b = footer.get("benchmark") or {}
    substeps = b.get("substeps_per_step", protocol.SUBSTEPS)
    task = task_record(b.get("task_id"))
    schema = arrow_schema(substeps, task, dims_of(task, b))
    unknown = [k for k in columns if k not in schema.names]
    if unknown:
        raise ValueError(f"unknown columns {unknown}")
    arrays = []
    for f in schema:
        if f.name not in columns:
            raise ValueError(f"column {f.name} is missing")
        v = columns[f.name]
        if pa.types.is_fixed_size_list(f.type):
            v = np.asarray(v)
            v = v.reshape(len(v), -1).tolist()
        elif not isinstance(v, list):
            v = np.asarray(v).tolist()
        arrays.append(pa.array(v, type=f.type))
    meta = {FOOTER_KEY: json.dumps(footer, sort_keys=False, separators=(",", ":"), allow_nan=False)}
    return pa.Table.from_arrays(arrays, schema=schema.with_metadata(meta))


def write_record(path, columns: dict, footer: dict):
    """Write a record file; refuses, writing nothing, a record that would not validate."""
    import pyarrow.parquet as pq

    table = build_table(columns, footer)
    try:
        # The footer as a reader gets it back, so the JSON rules hold for it too.
        footer = _strict_footer(table.schema.metadata[FOOTER_KEY.encode()])
    except ValueError as e:
        raise ValueError(f"record refused:\n  footer is not strict JSON: {e}") from e
    problems = validate_table(table, footer)
    if problems:
        raise ValueError("record refused:\n" + "\n".join(f"  {p}" for p in problems))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        pq.write_table(table, tmp, write_page_checksum=True)
    except TypeError:
        pq.write_table(table, tmp)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spaceai_benchmark.record_check",
                                 description="Validate format 2.1 records and report every problem.")
    ap.add_argument("records", nargs="+", help="record Parquet files")
    ap.add_argument("--limits", help="the limits file the records were given limits from")
    ap.add_argument("--rollout-signature", help="the release's rollout signature")
    args = ap.parse_args(argv)
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        print("error: reading records needs pyarrow (pip install -e '.[records]')", file=sys.stderr)
        return 2
    print(SCHEMA_NOTE)
    bad = 0
    for r in args.records:
        problems = validate_record(r, args.limits, args.rollout_signature)
        if problems:
            bad += 1
            print(f"{r}: {len(problems)} problems")
            for p in problems:
                print(f"  {p}")
        else:
            print(f"{r}: valid")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
