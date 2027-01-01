import copy
import hashlib
import json

import numpy as np
import pytest

from spaceai_benchmark import limits, protocol, record_format, strict_json
from spaceai_benchmark.record_format import COLUMNS, FOOTER_KEY, RESERVED

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
from spaceai_benchmark import record_check as rc  # noqa: E402

N = 12
SUB = protocol.SUBSTEPS


def columns(n=N):
    step = np.arange(1, n + 1)
    pose = np.tile([0.55, -0.03, 0.1, 0.0, 0.0, 0.0, 1.0], (n, 1))
    normal = np.zeros((n, SUB, 2))
    normal[4:] = 0.5
    normal[4, 0, 1] = 0.05
    phases = ["close"] * 6 + ["lift"] * (n - 6)
    events = [[] for _ in range(n)]
    events[3] = [{"substep": 3 * SUB + 2, "body_id": 7, "shape_id": -1, "link_name": "left_outer_finger",
                  "normal_force_n": 0.5, "impulse_ns": 0.5 / (protocol.SIM_FPS * SUB), "phase": phases[3]}]
    contact_w = np.full(n, np.nan)
    contact_w[4:] = 0.018
    return {
        "episode_uid": ["pg-t2-train-r000"] * n,
        "sim_step": step,
        "sim_time_s": step / protocol.SIM_FPS,
        "finite": np.ones(n, dtype=bool),
        "robot.waypoint": np.where(step > 6, 5, 4).astype(np.int32),
        "robot.phase": phases,
        "robot.ee_pose_cmd": pose,
        "robot.ee_pose": pose,
        "robot.arm_q_setpoint": np.zeros((n, 6)),
        "robot.arm_q": np.zeros((n, 6)),
        "robot.gripper_width_cmd_m": np.full(n, 0.0175),
        "robot.gripper_width_setpoint_m": np.full(n, 0.0175),
        "robot.gripper_width_m": np.full(n, 0.0175),
        "robot.grip_contact_width_m": contact_w,
        "object.centroid": np.tile([0.55, -0.03, -0.058], (n, 1)),
        "object.bbox_min": np.tile([0.54, -0.04, -0.071], (n, 1)),
        "object.bbox_max": np.tile([0.56, -0.02, -0.045], (n, 1)),
        "object.n_robot_contacts": np.zeros(n, dtype=np.int32),
        "force.gripper_force_mag": np.zeros(n),
        "force.ground_force_mag": np.full(n, 0.13),
        "force.jaw_normal_substeps_n": normal,
        "force.jaw_tangential_substeps_n": np.zeros((n, SUB, 2, 2)),
        "contact.pad_in_contact": normal > protocol.PAD_CONTACT_THRESHOLD_N,
        "contact.non_pad": events,
    }


def footer(n=N, **bench):
    b = {
        "task_id": "PG-T2",
        "cell": "train",
        "row_id": "pg-t2.train.r000",
        "track": "touch",
        "engine": {"newton": "1.8.0", "warp-lang": "1.19.0"},
        "scoring_config_hash": "1" * 64,
        "rollout_signature": "2" * 64,
        "checkpoint_sha256": "3" * 64,
        "arm_plan_sha256": "4" * 64,
        "settled_state_sha256": "5" * 64,
        "mesh_id": "tofu_piece",
        "mesh_sha256": "b3cfafbc3faed039adef22344214c62f3a07c818fe6a4e1c262e1acc4f3eb5fb",
        "axis_scale": {"x": 1.02, "y": 0.97, "z": 1.01},
        "rest_mesh_sha256": "7" * 64,
        "limit_n": 2.9,
        "limits_version": "20261208_b3",
        "limits_sha256": "6" * 64,
        "substeps_per_step": SUB,
        "policy_action_saturated": 0,
        "policy_action_rate_limited": 3,
        "grade_guess": None,
    }
    b.update(bench)
    return {
        "format": "physgraspgen-public", "format_version": "2.1", "dataset_name": "physgraspbench-eval",
        "dataset_version": "1.0.0", "license": "CC-BY-4.0", "episode_uid": "pg-t2-train-r000",
        "object_type": "tofu", "object_asset": "tofu_piece", "label": "success", "n_frames": n, "n_steps": n,
        "n_tets": 4947, "fps": 30, "recorded_fps": 60, "channels": ["force"], "cameras": [], "image_size": {},
        "segmentation_classes": None, "video": None, "ffmpeg_version": None, "video_sha256": None,
        "facts": {"material": {"class": "food"}, "placement": {"on": "plate"}, "lighting": {"lights": 1},
                  "camera": {"rig": "plate_cell_v1"}},
        "task": None, "header": None, "generation_provenance": None, "export_provenance": None,
        "source_n_frames": n, "source_cut_at_row": -1, "benchmark": b,
    }


def codes(problems):
    return {p.code for p in problems}


# ----- Schema -----


def test_schema_lists_every_field_once():
    names = [c.name for c in COLUMNS]
    assert len(names) == len(set(names))
    new = {c.name: c for c in COLUMNS if c.since == "2.1"}
    assert set(new) == {"force.jaw_normal_substeps_n", "force.jaw_tangential_substeps_n",
                        "contact.pad_in_contact", "contact.non_pad"}
    assert new["force.jaw_normal_substeps_n"].shape == ("substeps", 2)
    assert new["force.jaw_tangential_substeps_n"].shape == ("substeps", 2, 2)
    assert all(c.unit is not None and c.meaning for c in COLUMNS)
    assert len(RESERVED) == 2 and all(r.status == "name pending" for r in RESERVED)
    schema = record_format.arrow_schema()
    assert schema.names == names
    assert json.loads(schema.field("contact.pad_in_contact").metadata[b"shape"]) == [SUB, 2]
    table = record_format.schema_table()
    assert all(f"`{n}`" in table for n in names) and "reserved" in table
    assert {s.name for s in record_format.SIGNATURES} == {"rollout_signature", "scoring_signature"}


# ----- Valid records -----


def test_valid_record_round_trip(tmp_path):
    p = tmp_path / "r.parquet"
    sha = rc.write_record(p, columns(), footer())
    assert sha == hashlib.sha256(p.read_bytes()).hexdigest()
    assert rc.validate_record(p) == []
    table, f = rc.read_record(p)
    assert f == footer() and len(table) == N
    assert not list(tmp_path.glob("*.part"))


def test_a_non_finite_step_is_allowed_where_the_format_allows_it(tmp_path):
    cols = columns()
    cols["finite"][-1] = False
    for k in ("object.centroid", "object.bbox_min", "object.bbox_max"):
        cols[k][-1] = np.nan
    cols["robot.ee_pose"] = cols["robot.ee_pose"].copy()
    cols["robot.ee_pose"][-1] = np.nan
    cols["force.jaw_normal_substeps_n"][-1] = np.nan
    cols["contact.pad_in_contact"][-1] = False
    rc.write_record(tmp_path / "r.parquet", cols, footer())
    cols["object.centroid"][0] = np.nan
    problems = rc.validate_table(rc.build_table(cols, footer()), footer())
    assert [p.where for p in problems] == ["object.centroid"]


def test_pg_t3_record():
    f = footer(task_id="PG-T3", limit_n=[0.8, 1.6, 2.9], grade_guess=1)
    assert rc.validate_table(rc.build_table(columns(), f), f) == []


# ----- Problems -----


def test_every_problem_is_reported_at_once():
    cols, f = columns(), footer(limit_n=[1.0, 2.0, 3.0])
    f["benchmark"]["engine"] = {"newton": "1.8.1", "warp-lang": "1.19.0"}
    cols["contact.pad_in_contact"] = cols["contact.pad_in_contact"].copy()
    cols["contact.pad_in_contact"][2, 3, 0] = True
    cols["sim_step"] = cols["sim_step"].copy()
    cols["sim_step"][5] = 7
    f["license"] = "CC-BY-NC-4.0"
    problems = rc.validate_table(rc.build_table(cols, f), f)
    assert {"engine", "provenance", "values", "rows", "footer"} <= codes(problems)
    assert len(problems) >= 5


def test_writer_refuses_and_writes_nothing(tmp_path):
    cols = columns()
    cols["force.jaw_normal_substeps_n"] = cols["force.jaw_normal_substeps_n"].copy()
    cols["force.jaw_normal_substeps_n"][1, 0, 0] = -0.2
    with pytest.raises(ValueError, match="negative"):
        rc.write_record(tmp_path / "r.parquet", cols, footer())
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bench, where", [
    ({"limit_n": [1.0, 2.0, 3.0]}, "benchmark.limit_n"),
    ({"grade_guess": 0}, "benchmark.grade_guess"),
    ({"task_id": "PG-T1"}, "benchmark.task_id"),
    ({"track": "oracle"}, "benchmark.track"),
    ({"rollout_signature": "ABC"}, "benchmark.rollout_signature"),
    ({"limits_version": "latest"}, "benchmark.limits_version"),
    ({"policy_action_saturated": -1}, "benchmark.policy_action_saturated"),
    ({"task_id": "PG-T3", "limit_n": [2.9, 1.6, 0.8]}, "benchmark.limit_n"),
    ({"task_id": "PG-T3", "cell": "ga_p", "limit_n": [0.8, 1.6, 2.9]}, "benchmark.cell"),
    ({"axis_scale": [1.0, 1.0, 1.0]}, "benchmark.axis_scale"),
    ({"axis_scale": {"x": 1.0, "y": 0.0, "z": 1.0}}, "benchmark.axis_scale"),
    ({"mesh_id": "tofu_box"}, "benchmark.mesh_id"),
    ({"rest_mesh_sha256": None}, "benchmark.rest_mesh_sha256"),
])
def test_provenance_problems(bench, where):
    f = footer(**bench)
    problems = rc.validate_table(rc.build_table(columns(), f), f)
    assert where in [p.where for p in problems], problems


def test_substep_count_must_be_the_protocol_one():
    f = footer(substeps_per_step=5)
    cols = columns()
    cols["force.jaw_normal_substeps_n"] = cols["force.jaw_normal_substeps_n"][:, :5]
    cols["force.jaw_tangential_substeps_n"] = cols["force.jaw_tangential_substeps_n"][:, :5]
    cols["contact.pad_in_contact"] = cols["contact.pad_in_contact"][:, :5]
    cols["contact.non_pad"] = [[] for _ in range(N)]
    problems = rc.validate_table(rc.build_table(cols, f), f)
    assert [p.where for p in problems] == ["benchmark.substeps_per_step"]


def test_column_problems():
    table = rc.build_table(columns(), footer())
    extra = table.append_column("touch.jaw_force_n", pa.array(np.zeros(N)))
    assert "unknown columns" in str(rc.validate_table(extra, footer()))
    missing = table.drop_columns(["contact.non_pad"])
    assert "missing columns ['contact.non_pad']" in str(rc.validate_table(missing, footer()))
    names = table.schema.names
    swapped = table.select([names[1], names[0]] + names[2:])
    assert "order" in str(rc.validate_table(swapped, footer()))
    i = table.schema.get_field_index("force.jaw_normal_substeps_n")
    schema = table.schema.set(i, table.schema.field(i).with_metadata({"shape": "[5, 4]"}))
    reshaped = pa.Table.from_arrays(table.columns, schema=schema)
    assert codes(rc.validate_table(reshaped, footer())) == {"shape"}
    j = table.schema.get_field_index("object.n_robot_contacts")
    wrong = table.set_column(j, pa.field("object.n_robot_contacts", pa.int64()),
                             pa.array(np.zeros(N, dtype=np.int64)))
    assert codes(rc.validate_table(wrong, footer())) == {"types"}


def test_a_null_inside_a_list_or_an_event_is_refused(tmp_path):
    cols = columns()
    pad = cols["contact.pad_in_contact"].reshape(N, -1).astype(object)
    pad[0, 0] = None
    cols["contact.pad_in_contact"] = pad
    cols["finite"][-1] = False  # `ee_pose` may be NaN here, but not null
    for k in ("object.centroid", "object.bbox_min", "object.bbox_max"):
        cols[k][-1] = np.nan
    pose = cols["robot.ee_pose"].astype(object)
    pose[-1, 2] = None
    cols["robot.ee_pose"] = pose
    problems = rc.validate_table(rc.build_table(cols, footer()), footer())
    assert {(p.code, p.where) for p in problems} == {("nulls", "contact.pad_in_contact"), ("nulls", "robot.ee_pose")}
    with pytest.raises(ValueError, match="1 null values"):
        rc.write_record(tmp_path / "r.parquet", cols, footer())

    cols = columns()
    cols["contact.non_pad"][5] = [None]
    problems = rc.validate_table(rc.build_table(cols, footer()), footer())
    assert [(p.code, p.where) for p in problems] == [("nulls", "contact.non_pad")]


def test_a_malformed_schema_is_reported_and_not_raised():
    table = rc.build_table(columns(), footer())
    i = table.schema.get_field_index("finite")
    repeated = pa.Table.from_arrays(table.columns + [table.column(i)],
                                    schema=table.schema.append(table.schema.field(i)))
    assert "repeated columns ['finite']" in str(rc.validate_table(repeated, footer()))
    nullable = pa.Table.from_arrays(table.columns,
                                    schema=table.schema.set(i, table.schema.field(i).with_nullable(True)))
    assert [(p.code, p.where) for p in rc.validate_table(nullable, footer())] == [("nulls", "finite")]
    j = table.schema.get_field_index("robot.arm_q")
    broken = table.schema.set(j, table.schema.field(j).with_metadata({"shape": "[6"}))
    assert codes(rc.validate_table(pa.Table.from_arrays(table.columns, schema=broken), footer())) == {"shape"}


def test_event_problems():
    cols = columns()
    ev = dict(cols["contact.non_pad"][3][0])
    cols["contact.non_pad"][3] = [
        {**ev, "substep": 0},
        {**ev, "impulse_ns": 1.0},
        {**ev, "shape_id": 2},
        {**ev, "phase": "lift"},
        {**ev, "normal_force_n": 0.7},
    ]
    text = str(rc.validate_table(rc.build_table(cols, footer()), footer()))
    for kind in ("substep outside", "impulse_ns", "exactly one of body_id", "phase is not",
                 "more than one event"):
        assert kind in text


def test_one_event_per_substep_and_body():
    cols = columns()
    ev = cols["contact.non_pad"][3][0]
    cols["contact.non_pad"][3] = [ev, {**ev, "substep": ev["substep"] + 1}, {**ev, "body_id": 8}]
    assert rc.validate_table(rc.build_table(cols, footer()), footer()) == []
    cols["contact.non_pad"][3] = [ev, ev]
    problems = rc.validate_table(rc.build_table(cols, footer()), footer())
    assert ["more than one event" in p.message for p in problems] == [True]


def test_strict_footer(tmp_path):
    table = rc.build_table(columns(), footer())
    deep = b'{"a": ' + b"[" * 32 + b"]" * 32 + b"}"
    for raw in (b'{"a": 1, "a": 2}', b'{"a": NaN}', b"[1, 2]", b'{"a": 1e999}', b'{"a": [-1e999]}',
                b'{"a": 9223372036854775808}', deep, b"[" * 200_000):
        p = tmp_path / "bad.parquet"
        pq.write_table(table.replace_schema_metadata({FOOTER_KEY: raw}), p)
        problems = rc.validate_record(p)
        assert codes(problems) == {"unreadable"}
    p = tmp_path / "none.parquet"
    pq.write_table(table.replace_schema_metadata({}), p)
    assert codes(rc.validate_record(p)) == {"unreadable"}
    p.write_bytes(b"not parquet")
    assert codes(rc.validate_record(p)) == {"unreadable"}


def test_strict_json_limits():
    assert strict_json.loads('{"a": ' + "[" * 31 + "1" + "]" * 31 + "}")  # 32 levels, the value not counted
    assert strict_json.loads('{"a": "[[{\\"[", "b": -9223372036854775808}') == {"a": '[[{"[', "b": -2**63}


def test_the_writer_holds_the_footer_to_the_json_rules(tmp_path):
    deep = 1
    for _ in range(32):
        deep = [deep]
    for value, message in ((deep, "deeper than 32"), (2**63, "int64")):
        f = footer()
        f["header"] = {"x": value}
        with pytest.raises(ValueError, match=message):
            rc.write_record(tmp_path / "r.parquet", columns(), f)
    assert list(tmp_path.iterdir()) == []


# ----- Footer rules of format 2.0 -----


VIDEO = {"codec": "av1", "pix_fmt": "yuv420p", "encoder": "libsvtav1", "crf": 30, "gop": 2, "preset": 8}


def rgb_footer(**change):
    f = footer()
    f.update(channels=["rgb"], cameras=["front", "wrist"], video=dict(VIDEO), ffmpeg_version="ffmpeg version 7.1",
             image_size={c: {"height": 224, "width": 224} for c in ("front", "wrist")},
             video_sha256={c: "a" * 64 for c in ("front", "wrist")})
    f.update(change)
    return f


def footer_problems(f):
    return [p.where for p in rc.validate_table(rc.build_table(columns(), f), f)]


def test_the_runner_writes_the_video_settings_the_format_allows():
    from spaceai_benchmark.runner import video

    assert video.SETTINGS == VIDEO and footer_problems(rgb_footer()) == []


@pytest.mark.parametrize("change, where", [
    ({"object_type": "CON"}, "object_type"),
    ({"object_type": "lpt1.tofu"}, "object_type"),
    ({"object_type": "a" * 101}, "object_type"),
    ({"dataset_name": " "}, "dataset_name"),
    ({"facts": {**footer()["facts"], "material": {"a": {"b": None}}}}, "facts"),
    ({"video": {**VIDEO, "codec": "h264"}}, "video"),
    ({"video": {**VIDEO, "crf": 64}}, "video"),
    ({"video": {}}, "video"),
    ({"video_sha256": {"front": "a" * 64}}, "video_sha256"),
    ({"video_sha256": {"front": "A" * 64, "wrist": "a" * 64}}, "video_sha256"),
    ({"ffmpeg_version": ""}, "ffmpeg_version"),
    ({"image_size": {c: {"height": 225, "width": 224} for c in ("front", "wrist")}}, "image_size"),
    ({"image_size": {c: {"height": 2**16, "width": 2**16} for c in ("front", "wrist")}}, "image_size"),
])
def test_footer_problems(change, where):
    assert footer_problems(rgb_footer(**change)) == [where]


def test_an_episode_may_not_be_named_after_a_windows_device():
    cols = columns()
    cols["episode_uid"] = ["CON"] * N
    f = {**footer(), "episode_uid": "CON"}
    assert [p.where for p in rc.validate_table(rc.build_table(cols, f), f)] == ["episode_uid"]


# ----- Command line, limits and the release signature -----


def limits_file(tmp_path):
    data = {
        "format": limits.FORMAT, "format_version": limits.FORMAT_VERSION, "version": "20261208_b3",
        "date": "2026-12-08", "source": "b3", "pilot": True, "scoring_rule": "nominal",
        "entries": [{"species": "tofu", "grade": "G3", "status": "provisional", "flim_n": 2.9, "fsafe_n": None,
                     "tested_range_n": [0.0, 5.0], "n_specimens": 25, "jig": {"name": "test"},
                     "source_records_sha256": ["a" * 64]}],
    }
    p = tmp_path / "limits_20261208_b3.json"
    p.write_text(json.dumps(data))
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_cli(tmp_path, capsys):
    lp, sha = limits_file(tmp_path)
    good = tmp_path / "good.parquet"
    rc.write_record(good, columns(), footer(limits_sha256=sha))
    assert rc.main([str(good), "--limits", str(lp), "--rollout-signature", "2" * 64]) == 0
    out = capsys.readouterr().out
    assert "valid" in out and "reserved fields" in out
    assert rc.main([str(good), "--rollout-signature", "9" * 64]) == 1
    assert "[signature]" in capsys.readouterr().out
    other = tmp_path / "other.parquet"
    rc.write_record(other, columns(), footer())
    assert rc.main([str(other), "--limits", str(lp)]) == 1
    assert "limits_sha256" in capsys.readouterr().out
    bad = tmp_path / "bad.parquet"
    f = footer()
    f["benchmark"]["engine"] = {"newton": "1.8.0"}
    pq.write_table(rc.build_table(columns(), f), bad)
    assert rc.main([str(good), str(bad)]) == 1
    out = capsys.readouterr().out
    assert "good.parquet: valid" in out and "bad.parquet: 1 problems" in out


@pytest.mark.parametrize("bench, grade, ok", [
    ({"cell": "train", "limit_n": 2.9}, "G3", True),
    ({"cell": "train", "limit_n": 1.6}, "G3", False),
    ({"cell": "ga_p", "limit_n": 1.6}, "G2", True),
    ({"cell": "ga_p", "limit_n": 0.8}, "G2", False),
    ({"cell": "ga_p", "limit_n": 0.8}, None, True),    # no grade named: any grade of the cell
    ({"cell": "ga_p", "limit_n": 2.9}, None, False),   # G3 is not in the cell
    ({"cell": "train", "limit_n": 0.8}, "G1", False),  # nor G1 in this one
    ({"task_id": "PG-T3", "cell": "train", "limit_n": [0.8, 1.6, 2.9]}, "G1", True),
    ({"task_id": "PG-T3", "cell": "train", "limit_n": [0.8, 1.6, 3.0]}, "G1", False),
])
def test_the_limit_given_is_the_one_in_the_limits_file(tmp_path, bench, grade, ok):
    lp, _ = limits_file(tmp_path)
    data = json.loads(lp.read_text())
    data["entries"] = [{**data["entries"][0], "grade": g, "flim_n": v}
                       for g, v in (("G1", 0.8), ("G2", 1.6), ("G3", 2.9))]
    lp.write_text(json.dumps(data))
    f = footer(limits_sha256=hashlib.sha256(lp.read_bytes()).hexdigest(), **bench)
    if grade is not None:
        f["facts"]["material"] = {"species": "tofu", "grade": grade}
    p = tmp_path / "r.parquet"
    rc.write_record(p, columns(), f)
    assert [q.where for q in rc.validate_record(p, limits_path=lp)] == ([] if ok else ["benchmark.limit_n"])


def test_footer_written_is_the_footer_given(tmp_path):
    f = copy.deepcopy(footer())
    rc.write_record(tmp_path / "r.parquet", columns(), f)
    assert f == footer()
