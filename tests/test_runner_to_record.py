import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import pgb_t1, protocol, signature
from spaceai_benchmark.runner import arm_plan

pytest.importorskip("pyarrow")
from spaceai_benchmark import record_check as rc  # noqa: E402

TOOL = Path(__file__).resolve().parents[1] / "tools" / "runner_to_record.py"
SUB = 10
DT = 1.0 / (60 * SUB)
PHASES = ("wait", "close", "lift", "hold", "carry", "place", "release")
START_W, HOLD_W, CAP = 0.0484, 0.0192, 0.1
SETTLE = {"wall_s": 41.5, "plate_over_weight_last_0p1s": 1.0003, "com_speed_last_0p1s_mm_s": 0.02}
GAP_WHERE = {"robot.arm_q_setpoint", "robot.arm_q", "object.bbox_min", "object.bbox_max", "benchmark.cell",
             "benchmark.rollout_signature", "benchmark.limit_n", "benchmark.limits_version", "benchmark.limits_sha256"}


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("runner_to_record", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def plan_dict():
    up, over = (0.0, 0.0, 0.17), (0.0, 0.1, 0.17)
    ends = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), up, up, over, (0.0, 0.1, 0.001), (0.0, 0.1, 0.001)]
    return {"name": "touch_first_carry_10cm", "grasp_p_m": [0.0, 0.0, 0.238], "grasp_q_xyzw": [1.0, 0.0, 0.0, 0.0],
            "segments": [{"phase": p, "duration_s": 0.1, "end_offset_m": list(e)} for p, e in zip(PHASES, ends)],
            "profile": "smoothstep", "policy_start_phase": "close"}


def make_run(tmp_path, tool, kd=0.0, iterations=protocol.SOLVER_ITERATIONS, steps=protocol.SOLVER_STEPS_PER_FRAME,
             hold=protocol.JAW_MOTION):
    """A small episode in the runner's file layout: 0.7 s, close to 19.2 mm, contact from 0.15 s, open at 0.6 s."""
    d = tmp_path / "e_test"
    d.mkdir()
    plan = tool.Plan(plan_dict())
    n_sub = 420
    phase = [plan.segments[plan.index(k * DT)]["phase"] for k in range(n_sub)]
    cmd = np.where(np.arange(n_sub) < 60, START_W, HOLD_W)
    cmd[np.array(phase) == "release"] = START_W
    w, planned, limited = START_W, np.zeros(n_sub), 0
    for k in range(n_sub):
        delta, left = cmd[k] - w, 20 - k % 20
        limited += abs(delta) > CAP * DT * left
        most = min(CAP * DT, abs(delta) / left)
        w += max(-most, min(most, delta))
        planned[k] = w
    F = np.zeros((n_sub, 2))
    F[90:360] = 0.5
    F[90, 1] = 0.05
    F[360, 0] = 9.0
    rot = [np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)]
    pad_pose = np.tile(np.array([0.0, 0.0, 0.0] + rot), (n_sub, 2, 1))
    com = np.tile([0.0, 0.0, 0.0135], (n_sub, 1))
    g = np.zeros((n_sub, 3, 3))
    g[:, 2, 2] = 0.13
    np.savez_compressed(
        d / "fields.npz", t_s=(np.arange(n_sub) + 1) * DT, phase_index=np.array([PHASES.index(p) for p in phase], np.int8),
        phase_names=np.array(PHASES), width_cmd_m=cmd, width_planned_m=planned,
        **{"force.jaw_normal_substeps_n": F, "force.jaw_tangential_substeps_n": np.zeros((n_sub, 2, 2)),
           "contact.pad_in_contact": F > 0.1, "diag.closing_axis": np.tile([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], (n_sub, 1, 1)),
           "diag.face_separation_m": planned, "diag.active_records": np.tile(np.array([3, 4, 70], np.int32), (n_sub, 1)),
           "diag.pad_pose": pad_pose, "diag.object_com_m": com, "diag.object_min_z_m": np.full(n_sub, 0.0006),
           "diag.slot_g_n": g})
    events = [{"substep": k, "body_id": -1, "shape_id": 0, "link_name": "plate", "normal_force_n": 0.13,
               "impulse_ns": 0.13 * DT, "phase": phase[k]} for k in range(0, 200)]
    events.append({"substep": 205, "body_id": 5, "shape_id": None, "link_name": "left_outer_finger",
                   "normal_force_n": 0.2, "impulse_ns": 0.2 * DT, "phase": phase[205]})
    (d / "non_pad.json").write_text(json.dumps(events))
    with open(d / "steps.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["step", "tool0_z_m", "width_cmd_raw_m", "policy_action_saturated", "policy_action_rate_limited"])
        for p in range(n_sub // 20):
            lim = any(abs(cmd[k] - (planned[k - 1] if k else START_W)) > CAP * DT * (20 - k % 20)
                      for k in range(20 * p, 20 * p + 20))
            wr.writerow([p, plan.tool0((20 * p + 20) * DT)[0][2], cmd[20 * p], "False", str(bool(lim))])
    verts = np.random.default_rng(0).random((8, 3)).astype(np.float32)
    tets = np.array([0, 1, 2, 3, 4, 5, 6, 7], np.int32)
    np.savez(tmp_path / "mesh.npz", vertices=verts, tet_indices=tets)
    mesh_sha = hashlib.sha256((tmp_path / "mesh.npz").read_bytes()).hexdigest()
    h = hashlib.sha256(verts.astype("<f4").tobytes() + tets.reshape(-1, 4).astype("<i4").tobytes()).hexdigest()
    np.savez(tmp_path / "row__k.npz", __header__=np.array(json.dumps({"key_sha256": "c" * 64, "meta": SETTLE})))
    run = {
        "status": "finished", "evaluation_signature": "a" * 64,
        "settings": {
            "engine": {"newton": "1.8.0", "warp": "1.19.0"},
            "solver": {"name": "VBD", "iterations": iterations, "fps": 60, "substeps": SUB, "solver_steps_per_frame": steps,
                       "friction_epsilon_m_s": 0.001,
                       "fast_math": True, "rigid_compliant_alm": True, "log_barrier": False, "dat": False,
                       "full_surface_contact": False, "self_contact": False},
            "contact": {"ke_n_per_m": protocol.CONTACT_KE_N_PER_M, "kd": kd, "mu": 0.5, "soft_contact_gap_m": 0.01,
                        "on": "model and every shape"},
            "gripper": {"initial_width_m": START_W, "jaw_speed_cap_m_per_s": CAP},
            "control": {"policy_hz": 30, "hold": hold},
            "arm_plan_hash": "b" * 64,
            "object": {"card": "tofu_g3", "mesh_sha256": mesh_sha, "rest_mesh_sha256": h, "placement": "centred",
                       "placement_yaw_deg": 0.0},
        },
        "start_state": {"mode": "restore", "row": "tofu_g3", "file": "runs/v3/settled/row__k.npz", "key_sha256": "c" * 64,
                        "meta": SETTLE},
        "prototype": {"policy": "FixedWidth", "policy_args": {"width_m": HOLD_W}, "arm_plan": plan_dict(), "tets": 2,
                      "card_status": "literature-provisional"},
        "device": {"gpu": "test"},
        "result": {"placed": True},
    }
    (d / "run.json").write_text(json.dumps(run))
    tool.REGISTERED_MESHES[mesh_sha] = "tofu_piece"
    return d, int(limited)


def args(tmp_path, d, out, *extra):
    return [str(d), "--settled-file", str(tmp_path / "row__k.npz"), "--mesh", str(tmp_path / "mesh.npz"),
            "--runner-commit", "b84a1b4", "--export-commit", "test", "--out", str(out), *extra]


def test_gaps_stop_the_record_and_a_draft_fails_only_on_them(tmp_path, tool):
    d, _ = make_run(tmp_path, tool)
    out = tmp_path / "r.parquet"
    assert tool.main(args(tmp_path, d, out)) == 1
    assert not out.exists()
    assert tool.main(args(tmp_path, d, out, "--draft", "--report", str(tmp_path / "rep.json"))) == 1
    problems = rc.validate_record(out)
    assert {p.where for p in problems} == GAP_WHERE
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert set(rep["gaps"]) == set(tool.GAPS) | set(tool.OLD_RUN_GAPS) | set(tool.NO_ARM_GAPS)
    assert rep["F_jaw_max_n"] == 9.0 and rep["F_jaw_max_phase"] == "release"
    assert rep["pg_t1_task_block"].startswith("the plan touch_first_carry_10cm does not fly")


def test_derived_columns(tmp_path, tool):
    d, limited = make_run(tmp_path, tool)
    cols, footer, gaps, summary, _ = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "b84a1b4", "test")
    assert list(cols["robot.waypoint"][:6]) == [0] * 6 and cols["robot.waypoint"][6] == 1
    assert cols["robot.phase"][6] == "close" and cols["robot.phase"][-1] == "release"
    grip = cols["robot.grip_contact_width_m"]
    assert np.isnan(grip[:9]).all() and np.isfinite(grip[9:]).all()
    assert cols["object.n_robot_contacts"][0] == 7
    assert cols["contact.non_pad"][20][0]["shape_id"] == -1 and cols["contact.non_pad"][20][0]["body_id"] == 5
    b = footer["benchmark"]
    assert b["policy_action_rate_limited"] == limited > 0
    assert b["scoring_config_hash"] == protocol.SCORING_CONFIG_VALUES_SHA256
    assert b["checkpoint_sha256"] == signature.signature({"policy": "FixedWidth", "parameters": {"width_m": HOLD_W}})
    assert b["task_id"] == "PG-T3" and b["track"] == "standard" and b["engine"]["warp-lang"] == "1.19.0"
    assert footer["label"] == "success" and footer["object_asset"] == "tofu_piece"
    assert summary["checks"]["closing_axis_vs_face_normal_max_deg"] < 1e-6
    assert summary["checks"]["tool0_z_vs_steps_csv_max_abs_m"] == 0.0
    # Filled with any valid values, the gap items are all that stands between the draft and a valid record.
    n = len(cols["sim_step"])
    cols["robot.arm_q_setpoint"] = cols["robot.arm_q"] = np.zeros((n, 6))
    cols["object.bbox_min"] = cols["object.centroid"] - 0.01
    cols["object.bbox_max"] = cols["object.centroid"] + 0.01
    b.update(cell="train", rollout_signature="d" * 64, limit_n=[0.5, 1.0, 2.0], limits_version="20261208_b3",
             limits_sha256="e" * 64)
    assert rc.validate_table(rc.build_table(cols, footer), footer) == []


@pytest.mark.parametrize("kw", [{"kd": 0.2}, {"iterations": 800}, {"steps": 10},
                                {"hold": "last command until the next policy step"}])
def test_other_solver_contact_or_jaw_settings_are_refused(tmp_path, tool, kw):
    d, _ = make_run(tmp_path, tool, **kw)
    with pytest.raises(tool.CannotExport, match="scoring config v6"):
        tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "b84a1b4", "test")
    assert tool.main(args(tmp_path, d, tmp_path / "r.parquet", "--draft")) == 2


# ----- A Dec 8 run on the full PG-T2 path: box, limit and manifest recorded, PG-T1 task block written -----

GRASP_P, REST_C, HALF = (0.60, -0.03, 0.20), np.array([0.60, -0.03, 0.0135]), np.array([0.02, 0.015, 0.0129])
MANIFEST = {"policy": "TouchThreshold", "code_commit": "abc1234", "checkpoint_sha256": "f" * 64,
            "inputs": ["sim_time_s", "robot.gripper_width_m", "touch.jaw_force_n"], "reads_limit": False,
            "track": "touch", "normalization": None, "seed": 0, "chunk": {"predict": 1, "execute": 1}}
LIMIT = {"task_id": "PG-T2", "limit_n": 1.6, "limits_version": "20261208_b3", "limits_sha256": "e" * 64,
         "scoring_rule": "nominal"}


def full_plan():
    return arm_plan.full_path_plan(GRASP_P, (1.0, 0.0, 0.0, 0.0), "PG-T2", start_offset_m=(0.02, 0.01, 0.30),
                                   start_yaw_rad=0.1)


def make_full_run(tmp_path, tool):
    """870 frames on the full PG-T2 path: grasp in the close, carried with tool0 from the lift to the second place
    waypoint, set down 10 cm along the runner's carry, opened in the second place waypoint."""
    d, _ = make_run(tmp_path, tool)
    pd = full_plan().to_dict()
    plan = tool.Plan(pd)
    n_sub = 870 * SUB
    phase = [plan.segments[plan.index(k * DT)]["phase"] for k in range(n_sub)]
    names = sorted(set(phase), key=phase.index)
    ph = np.array(phase)
    first = {p: phase.index(p) for p in names}
    tool0 = np.array([plan.tool0((k + 1) * DT)[0] for k in range(n_sub)])
    lift0, open0 = first["lift"], first["release"]
    com = np.tile(REST_C, (n_sub, 1))
    com[lift0:open0] = REST_C + (tool0[lift0:open0] - tool0[lift0])
    com[lift0:open0, 2] = np.maximum(com[lift0:open0, 2], REST_C[2])
    com[open0:] = com[open0 - 1]
    grip0 = first["close"] + 400
    cmd = np.full(n_sub, START_W)
    cmd[first["close"]:open0] = HOLD_W
    w, planned = START_W, np.zeros(n_sub)
    for k in range(n_sub):
        most = min(CAP * DT, abs(cmd[k] - w) / (20 - k % 20))
        w += max(-most, min(most, cmd[k] - w))
        planned[k] = w
    F = np.zeros((n_sub, 2))
    F[grip0:open0] = 0.5
    active = np.zeros((n_sub, 3), np.int32)
    active[grip0:open0, :2] = (3, 4)
    active[:, 2] = 70
    resting = np.isclose(com[:, 2], REST_C[2])
    g = np.zeros((n_sub, 3, 3))
    g[resting, 2, 2] = 0.13
    rot = [np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)]
    np.savez_compressed(
        d / "fields.npz", t_s=(np.arange(n_sub) + 1) * DT,
        phase_index=np.array([names.index(p) for p in phase], np.int8), phase_names=np.array(names),
        width_cmd_m=cmd, width_planned_m=planned,
        **{"force.jaw_normal_substeps_n": F, "force.jaw_tangential_substeps_n": np.zeros((n_sub, 2, 2)),
           "contact.pad_in_contact": F > 0.1,
           "diag.closing_axis": np.tile([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], (n_sub, 1, 1)),
           "diag.face_separation_m": planned, "diag.active_records": active,
           "diag.pad_pose": np.tile(np.array([0.0, 0.0, 0.0] + rot), (n_sub, 2, 1)), "diag.object_com_m": com,
           "diag.object_min_z_m": com[:, 2] - HALF[2], "diag.object_bbox_min_m": com - HALF,
           "diag.object_bbox_max_m": com + HALF, "diag.slot_g_n": g})
    (d / "non_pad.json").write_text("[]")
    with open(d / "steps.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["step", "tool0_z_m", "width_cmd_raw_m", "policy_action_saturated", "policy_action_rate_limited"])
        for p in range(n_sub // 20):
            lim = any(abs(cmd[k] - (planned[k - 1] if k else START_W)) > CAP * DT * (20 - k % 20)
                      for k in range(20 * p, 20 * p + 20))
            wr.writerow([p, plan.tool0((20 * p + 20) * DT)[0][2], cmd[20 * p], "False", str(bool(lim))])
    run = json.loads((d / "run.json").read_text())
    run["prototype"].update(policy="TouchThreshold", arm_plan=pd,
                            policy_args={"target_n": 0.5, "open_phase": "release", "open_width_m": START_W})
    run.update(manifest=MANIFEST, limit=LIMIT, result={})
    (d / "run.json").write_text(json.dumps(run))
    return d


def test_the_bridge_replays_the_runners_full_path(tool):
    ours, theirs = tool.Plan(full_plan().to_dict()), full_plan()
    for t in np.linspace(0.0, theirs.duration_s, 301):
        p, q = ours.tool0(t)
        rp, rq = theirs.tool0_at(t)
        assert np.allclose(p, rp, atol=1e-12)
        assert min(np.abs(q - rq).max(), np.abs(q + rq).max()) < 1e-12


def test_a_full_path_run_gives_a_task_block_the_pg_t1_scorer_reads(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    cols, footer, gaps, summary, _ = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test")
    assert set(gaps) == set(tool.GAPS) | set(tool.NO_ARM_GAPS)
    assert summary["pg_t1_task_block"] == "written"
    assert summary["checks"]["bbox_min_z_vs_lowest_point_max_abs_m"] == 0.0
    b = footer["benchmark"]
    assert (b["task_id"], b["limit_n"], b["limits_version"], b["limits_sha256"]) == ("PG-T2", 1.6, "20261208_b3", "e" * 64)
    assert (b["track"], b["checkpoint_sha256"]) == ("touch", "f" * 64)
    assert footer["generation_provenance"]["manifest"] == MANIFEST
    block = footer["task"]
    assert pgb_t1.task_block_problems(block, 60) == []
    assert block["source"] == "rollout" and block["name"] == "physgraspbench_carry_10cm_v1"
    assert block["frames_per_waypoint"] == [30, 90, 30, 30, 120, 90, 150, 150, 60, 45, 45, 30]
    t = block["place_target"]
    assert np.allclose([t["x_m"], t["y_m"]], [REST_C[0], REST_C[1] + 0.10])
    assert np.isclose(t["half_extent_m"], np.hypot(HALF[0], HALF[1]) + 0.02)
    assert "release" not in cols["robot.phase"] and "rest" not in cols["robot.phase"]
    out = pgb_t1.score_episode({k: np.asarray(v) for k, v in cols.items() if k in pgb_t1.COLUMNS}, footer)
    assert (out["B"]["lifted"], out["B"]["held"]) == (True, True)
    assert out["placed_task"]["verdict"] is True, out["placed_task"]


def test_a_limit_for_another_task_is_refused(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    run = json.loads((d / "run.json").read_text())
    run["limit"] = dict(LIMIT, task_id="PG-T3")
    (d / "run.json").write_text(json.dumps(run))
    with pytest.raises(tool.CannotExport, match="PG-T3 limit on a PG-T2 path"):
        tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test")


# ----- A run on the plate cell: slot kinds in fields.npz and the arm's joint record -----

def add_cell_and_arm(d, tool, tamper=False):
    """Give a full-path run the plate cell's slots (two pads, three supports, two links) and an arm joint record."""
    z = dict(np.load(d / "fields.npz"))
    n_sub = len(z["t_s"])
    g = np.zeros((n_sub, 7, 3))
    g[:, :3] = z["diag.slot_g_n"]
    g[:, 3, 2] = 0.01      # the table: a support slot the old reading (slot 2 alone) would miss
    g[:, 5, 1] = 0.2       # a finger link pushing on the object
    active = np.zeros((n_sub, 7), np.int32)
    active[:, :3] = z["diag.active_records"]
    active[:, 6] = 2
    z.update({"diag.slot_g_n": g, "diag.active_records": active,
              "slot_names": np.array(["left_pad", "right_pad", "plate", "table", "photo_box_floor",
                                      "left_inner_finger", "right_inner_finger"]),
              "slot_kind": np.array(["pad", "pad", "support", "support", "support", "link", "link"])})
    np.savez_compressed(d / "fields.npz", **z)
    run = json.loads((d / "run.json").read_text())
    n_frames = n_sub // SUB + 1
    q = np.round(np.linspace(0.0, 1.0, n_frames)[:, None] * np.arange(1, 7)[None, :], 9).tolist()
    rec = {"arm_plan_hash": run["settings"]["arm_plan_hash"], "plan": {"name": "test"}, "fps": 60,
           "joints": ["j1", "j2", "j3", "j4", "j5", "j6"], "q_rad": q}
    rec["arm_plan_sha256"] = signature.signature(rec)
    sha = rec["arm_plan_sha256"]
    if tamper:
        rec["q_rad"][10][0] += 1e-3
    (d / "arm_joints.json").write_text(json.dumps({"row_id": "n21-01", "task": "PG-T2", **rec, "gates": {}}))
    run["arm_joints"] = {"source": "frozen", "file": "arm_joints.json", "arm_plan_sha256": sha}
    run["settings"]["cell"] = {"name": "plate_cell_v1", "pieces_sha256": "9" * 64}
    (d / "run.json").write_text(json.dumps(run))
    return np.asarray(q), sha


def test_a_cell_run_fills_the_arm_joints_and_sums_the_slots_by_kind(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    q, sha = add_cell_and_arm(d, tool)
    cols, footer, gaps, summary, _ = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test")
    assert set(gaps) == set(tool.GAPS)
    step = np.asarray(cols["sim_step"])
    assert np.array_equal(cols["robot.arm_q_setpoint"], q[np.minimum(step, len(q) - 1)])
    assert np.array_equal(cols["robot.arm_q"], cols["robot.arm_q_setpoint"])
    assert footer["benchmark"]["arm_plan_sha256"] == sha
    # Ground: plate and table; gripper: pads and the link.
    resting = np.isclose(np.asarray(cols["object.centroid"])[:, 2], REST_C[2])
    assert np.allclose(cols["force.ground_force_mag"][resting], 0.14)
    assert np.allclose(cols["force.ground_force_mag"][~resting], 0.01)
    assert np.allclose(cols["force.gripper_force_mag"], 0.2)
    assert summary["checks"]["slots"]["table"] == "support"
    assert np.all(np.asarray(cols["object.n_robot_contacts"]) >= 2)
    assert footer["facts"]["placement"]["support"] == "plate_cell_v1"
    assert (footer["channels"], footer["n_frames"], footer["fps"]) == (["force"], len(step), 60)


def test_non_pad_event_phases_take_the_scene_names_on_a_full_path(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    z = np.load(d / "fields.npz")
    names = [str(x) for x in z["phase_names"]]
    phase = np.array(names)[z["phase_index"].astype(int)]
    ks = [int(np.flatnonzero(phase == p)[0]) for p in ("release", "rest")]
    (d / "non_pad.json").write_text(json.dumps([
        {"substep": k, "body_id": -1, "shape_id": 0, "link_name": "plate", "normal_force_n": 0.13,
         "impulse_ns": 0.13 * DT, "phase": str(phase[k])} for k in ks]))
    cols, footer, gaps, summary, _ = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test")
    got = [cols["contact.non_pad"][k // SUB][0]["phase"] for k in ks]
    assert got == ["place", "retreat"] == [cols["robot.phase"][k // SUB] for k in ks]


def test_a_joint_record_that_does_not_match_its_hash_is_refused(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    add_cell_and_arm(d, tool, tamper=True)
    with pytest.raises(tool.CannotExport, match="not the joint record run.json names"):
        tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test")


def _make_frozen_row(d, arm_plan_sha256):
    run = json.loads((d / "run.json").read_text())
    run["settings"]["frozen_start"] = {"set_sha256": "4" * 64, "row": {
        "row_id": "pg-t2-train-000", "cell": "train", "task": "PG-T2", "arm_plan_sha256": arm_plan_sha256}}
    run["prototype"]["policy_steps"] = 1  # a short test run: no rollout signature, the record carries that gap
    (d / "run.json").write_text(json.dumps(run))


def test_a_frozen_row_record_carries_the_frozen_rows_arm_plan_file_hash(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    _, body_sha = add_cell_and_arm(d, tool)
    file_sha = hashlib.sha256((d / "arm_joints.json").read_bytes()).hexdigest()
    assert file_sha != body_sha
    _make_frozen_row(d, file_sha)
    _, footer, _, _, _ = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test",
                                    frozen_dir=tmp_path / "no-frozen-set")
    assert footer["benchmark"]["arm_plan_sha256"] == file_sha


def test_a_frozen_row_run_whose_joint_file_is_not_the_frozen_plan_is_refused(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    add_cell_and_arm(d, tool)
    _make_frozen_row(d, "5" * 64)
    with pytest.raises(tool.CannotExport, match="not the frozen arm plan"):
        tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test",
                   frozen_dir=tmp_path / "no-frozen-set")


def test_a_row_scaled_mesh_is_checked_with_the_rows_axis_scale(tmp_path, tool):
    d, _ = make_run(tmp_path, tool)
    run = json.loads((d / "run.json").read_text())
    scale = {"x": 0.99, "y": 1.03, "z": 1.0}
    run["settings"]["object"]["axis_scale"] = scale
    run["settings"]["object"]["rest_mesh_sha256"] = tool._rest_mesh_sha256(tmp_path / "mesh.npz", scale)
    (d / "run.json").write_text(json.dumps(run))
    cols, footer, gaps, summary, _ = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "b84a1b4", "test")
    assert footer["benchmark"]["axis_scale"] == scale
    run["settings"]["object"]["axis_scale"] = {"x": 1.0, "y": 1.0, "z": 1.0}
    (d / "run.json").write_text(json.dumps(run))
    with pytest.raises(tool.CannotExport, match="not the registered mesh scaled"):
        tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "b84a1b4", "test")


# ----- A run with videos: the format 2.0 frames file -----

def add_videos(d, first_step=2, scale_frame=None):
    """Give a run two videos (stand-in bytes), their cameras.json and the pipeline's contact counts.

    Frames every second recorded step from `first_step`, as the runner writes them at 30 fps; `scale_frame` doubles
    one frame's wrist world_to_camera so that it is not rigid.
    """
    from spaceai_benchmark.runner import cameras, video

    z = dict(np.load(d / "fields.npz"))
    n_sub = len(z["t_s"])
    z["diag.soft_contact_count"] = (np.arange(n_sub) % 97).astype(np.int32)
    z["diag.rigid_contact_count"] = (np.arange(n_sub) % 13).astype(np.int32)
    np.savez_compressed(d / "fields.npz", **z)
    steps = list(range(first_step, n_sub // SUB + 1, 2))
    spec = {"width": 320, "height": 320, "fov_deg": 45.0}
    k = cameras.opencv_intrinsics(spec).tolist()
    mats = {"rgb.front": {"intrinsics": [], "world_to_camera": []}, "rgb.wrist": {"intrinsics": [], "world_to_camera": []}}
    for i, st in enumerate(steps):
        yaw = 0.001 * st
        q = [0.0, 0.0, np.sin(0.5 * yaw), np.cos(0.5 * yaw)]
        for name, p in (("rgb.front", (1.0, 0.0, 0.5)), ("rgb.wrist", (0.6, 0.0, 0.3 + 1e-4 * st))):
            t = cameras.opencv_world_to_camera(p, q)
            if name == "rgb.wrist" and i == scale_frame:
                t[:3, :3] *= 2.0
            mats[name]["intrinsics"].append(k)
            mats[name]["world_to_camera"].append(t.tolist())
    vd = d / "videos"
    vd.mkdir()
    files = {}
    for name in ("rgb.front", "rgb.wrist"):
        path = vd / f"{name.split('.')[-1]}.mp4"
        path.write_bytes(name.encode() * 100)
        files[name] = {"path": f"videos/{path.name}", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    data = json.dumps({"axes": "OpenCV", "sim_step": steps, "cameras": mats}).encode()
    (vd / "cameras.json").write_bytes(data)
    run = json.loads((d / "run.json").read_text())
    run["cameras"] = {
        "sensor": "newton.sensors.SensorCamera (Newton 1.8.0 ray tracer)", "rays_per_pixel": 1, "shadows": True,
        "textures": False, "light_direction": [0.3, 0.2, -1.0], "cameras": [dict(spec, name="rgb.front")],
        "video": {"settings": dict(video.SETTINGS), "ffmpeg_version": "ffmpeg version 7.1", "fps": 30,
                  "n_frames": len(steps), "image_size": {"height": 320, "width": 320}, "files": files,
                  "cameras_file": {"path": "videos/cameras.json", "sha256": hashlib.sha256(data).hexdigest()}},
    }
    (d / "run.json").write_text(json.dumps(run))
    return np.asarray(steps)


def test_a_run_with_videos_gets_a_frames_file_that_matches_its_trajectory(tmp_path, tool):
    import pyarrow.parquet as pq

    from spaceai_benchmark import frames_file
    from spaceai_benchmark.record_format import FOOTER_KEY

    d = make_full_run(tmp_path, tool)
    add_cell_and_arm(d, tool)
    steps = add_videos(d)
    out, fout = tmp_path / "r.parquet", tmp_path / "r.frames.parquet"
    assert tool.main(args(tmp_path, d, out, "--frames-out", str(fout))) == 1
    assert not out.exists() and not fout.exists()
    rep = tmp_path / "rep.json"
    assert tool.main(args(tmp_path, d, out, "--frames-out", str(fout), "--draft", "--report", str(rep))) == 1
    # Only the frozen-set gaps stop the record; the rgb keys of the footer pass the validator.
    assert {p.where for p in rc.validate_record(out)} == set(tool.GAPS)
    traj, frames = pq.read_table(out), pq.read_table(fout)
    footer = json.loads(traj.schema.metadata[FOOTER_KEY.encode()])
    assert frames.schema.metadata[FOOTER_KEY.encode()] == traj.schema.metadata[FOOTER_KEY.encode()]
    assert frames_file.validate(frames, footer, traj) == []
    assert (footer["channels"], footer["cameras"], footer["fps"], footer["n_frames"]) == (
        ["rgb"], ["front", "wrist"], 30, len(steps))
    assert footer["image_size"] == {c: {"height": 320, "width": 320} for c in ("front", "wrist")}
    run = json.loads((d / "run.json").read_text())
    assert footer["video_sha256"] == {c: run["cameras"]["video"]["files"][f"rgb.{c}"]["sha256"]
                                      for c in ("front", "wrist")}
    assert footer["facts"]["camera"]["rendered"] and footer["facts"]["lighting"]["shadows"] is True
    got = frames.to_pydict()
    assert got["sim_step"] == steps.tolist() and got["source_frame_index"] == (steps - 1).tolist()
    assert got["rgb.wrist.video_frame"] == list(range(len(steps)))
    last = steps * SUB - 1
    assert got["object.n_soft_contacts"] == (last % 97).tolist()
    assert got["object.n_rigid_contacts"] == (last % 13).tolist()
    assert got["robot.phase"] == [traj.column("robot.phase")[int(s) - 1].as_py() for s in steps]
    assert json.loads(rep.read_text())["frames"]["problems"] == []


def test_a_run_with_videos_needs_frames_out_and_its_own_files(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    add_cell_and_arm(d, tool)
    add_videos(d)
    assert tool.main(args(tmp_path, d, tmp_path / "r.parquet", "--draft")) == 2
    (d / "videos" / "wrist.mp4").write_bytes(b"another video")
    with pytest.raises(tool.CannotExport, match="videos/wrist.mp4 is missing or is not the file run.json names"):
        tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test")


@pytest.mark.parametrize("kw, problem", [({"scale_frame": 7}, "camera.wrist.world_to_camera rotation is not"),
                                         ({"first_step": 1}, "sim_step must start at a positive multiple of 2")])
def test_a_frames_file_that_breaks_the_format_is_not_written(tmp_path, tool, kw, problem):
    d = make_full_run(tmp_path, tool)
    add_cell_and_arm(d, tool)
    add_videos(d, **kw)
    out, fout, rep = tmp_path / "r.parquet", tmp_path / "f.parquet", tmp_path / "rep.json"
    assert tool.main(args(tmp_path, d, out, "--frames-out", str(fout), "--draft", "--report", str(rep))) == 1
    assert out.exists() and not fout.exists()
    problems = json.loads(rep.read_text())["frames"]["problems"]
    assert any(p.startswith(problem) for p in problems), problems


def test_a_frame_must_hold_the_trajectorys_state_at_its_step(tmp_path, tool):
    from spaceai_benchmark import frames_file

    d = make_full_run(tmp_path, tool)
    add_cell_and_arm(d, tool)
    add_videos(d)
    cols, footer, gaps, summary, frames = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4",
                                                     "test")
    traj = rc.build_table(cols, footer)
    assert frames_file.validate(frames_file.build_table(frames, footer), footer, traj) == []
    frames["robot.gripper_width_m"] = np.asarray(frames["robot.gripper_width_m"]) + 1e-9
    assert frames_file.validate(frames_file.build_table(frames, footer), footer, traj) == [
        "robot.gripper_width_m is not the trajectory's at the frame's step"]
    with pytest.raises(ValueError, match="frames file refused"):
        frames_file.write(tmp_path / "f.parquet", frames, footer, traj)


def test_the_frames_columns_are_openphysgraspgens(tool):
    from spaceai_benchmark import frames_file

    # check_dataset.frame_schema(("rgb",), ("front", "wrist"), sizes) at OpenPhysGraspGen a063f2a, column names.
    assert list(frames_file.columns(["front", "wrist"])) == [
        "episode_uid", "frame_index", "sim_step", "sim_time_s", "source_frame_index",
        "rgb.front.sim_step", "rgb.wrist.sim_step", "rgb.front.video_frame", "rgb.wrist.video_frame",
        "camera.front.intrinsics", "camera.wrist.intrinsics", "camera.front.world_to_camera",
        "camera.wrist.world_to_camera", "robot.ee_pose_cmd", "robot.ee_pose", "robot.arm_q_setpoint", "robot.arm_q",
        "robot.gripper_width_cmd_m", "robot.gripper_width_setpoint_m", "robot.gripper_width_m",
        "robot.grip_contact_width_m", "robot.waypoint", "robot.phase", "object.centroid", "object.bbox_min",
        "object.bbox_max", "object.n_soft_contacts", "object.n_rigid_contacts", "object.n_robot_contacts"]
    with pytest.raises(ValueError):
        frames_file.columns(["wrist", "front"])


# ----- Runs that are refused, and what a record of a frozen row or a demonstration carries -----


def edit_run(d, change):
    run = json.loads((d / "run.json").read_text())
    change(run)
    (d / "run.json").write_text(json.dumps(run))
    return run


def make_frozen(d, tmp_path, tool, monkeypatch, row_id="pg-t2-train-000"):
    """Give a full-path run on the cell a frozen row, so that nothing its record needs is missing."""
    add_cell_and_arm(d, tool)
    row = {"row_id": row_id, "cell": "train", "task": "PG-T2",
           "arm_plan_sha256": hashlib.sha256((d / "arm_joints.json").read_bytes()).hexdigest(),
           "settled_state_sha256": hashlib.sha256((tmp_path / "row__k.npz").read_bytes()).hexdigest()}
    edit_run(d, lambda r: r["settings"].update(frozen_start={"set_sha256": "4" * 64, "row": row}))
    monkeypatch.setattr(tool.rollout, "run_signature", lambda run, frozen_dir: "d" * 64)


def edit_steps(d, change):
    with open(d / "steps.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows = change(rows)
    with open(d / "steps.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def cut(d, n_rows):
    """Keep the first n_rows recorded steps, as `--max-sim-s` leaves a run."""
    z = dict(np.load(d / "fields.npz"))
    total = len(z["t_s"])
    names = z["phase_names"][: int(z["phase_index"][: n_rows * SUB].max()) + 1]
    np.savez_compressed(d / "fields.npz", **{k: v[: n_rows * SUB] if v.shape[:1] == (total,) else v for k, v in z.items()
                                             if k != "phase_names"}, phase_names=names)
    edit_steps(d, lambda rows: rows[: n_rows // 2])


def blow_up(d, at_row):
    """The object's state and its contact forces are not finite from recorded step at_row on, infinite at first."""
    z = dict(np.load(d / "fields.npz"))
    k = at_row * SUB
    for name in ("diag.object_com_m", "diag.object_min_z_m", "diag.object_bbox_min_m", "diag.object_bbox_max_m",
                 "force.jaw_normal_substeps_n", "force.jaw_tangential_substeps_n", "diag.slot_g_n"):
        z[name] = np.array(z[name], dtype=float)
        z[name][k:] = np.nan
    z["force.jaw_normal_substeps_n"][k] = np.inf
    z["contact.pad_in_contact"][k:] = False
    np.savez_compressed(d / "fields.npz", **z)
    (d / "non_pad.json").write_text(json.dumps([
        {"substep": k, "body_id": -1, "shape_id": 0, "link_name": "plate", "normal_force_n": float("inf"),
         "impulse_ns": float("inf"), "phase": "carry"}]))


def convert(tmp_path, d, tool, **kw):
    return tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test", **kw)


def test_a_frozen_row_with_nothing_missing_is_written(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    out = tmp_path / "r.parquet"
    assert tool.main(args(tmp_path, d, out)) == 0
    assert rc.validate_record(out) == []
    assert rc.read_record(out)[1]["benchmark"]["row_id"] == "pg-t2-train-000"


def test_a_run_cut_short_is_refused(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    cut(d, 500)
    with pytest.raises(tool.CannotExport, match="500 of its plan's 870 recorded steps"):
        convert(tmp_path, d, tool)
    assert tool.main(args(tmp_path, d, tmp_path / "r.parquet", "--draft")) == 2
    assert not (tmp_path / "r.parquet").exists()


def test_a_clipped_command_is_recorded_as_the_policy_gave_it(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)

    def ask_wider(rows):
        rows[3].update(width_cmd_raw_m="0.2", policy_action_saturated="True")
        return rows
    edit_steps(d, ask_wider)
    cols, footer, gaps, _, _ = convert(tmp_path, d, tool)
    assert gaps == {} and footer["benchmark"]["policy_action_saturated"] == 1
    assert cols["robot.gripper_width_cmd_m"][5:9].tolist() == [START_W, 0.2, 0.2, START_W]
    assert cols["robot.gripper_width_setpoint_m"][5:9].tolist() == [START_W] * 4
    assert tool.main(args(tmp_path, d, tmp_path / "r.parquet")) == 0


def test_a_clipped_command_the_runner_did_not_keep_stops_the_record(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    edit_steps(d, lambda rows: [{**{k: v for k, v in r.items() if k != "width_cmd_raw_m"},
                                 "policy_action_saturated": str(i == 3)} for i, r in enumerate(rows)])
    cols, _, gaps, _, _ = convert(tmp_path, d, tool)
    assert list(gaps) == ["robot.gripper_width_cmd_m"]
    assert np.flatnonzero(np.isnan(cols["robot.gripper_width_cmd_m"])).tolist() == [6, 7]
    out = tmp_path / "r.parquet"
    assert tool.main(args(tmp_path, d, out)) == 1 and not out.exists()


def test_commands_that_disagree_with_the_clip_flag_are_refused(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    edit_steps(d, lambda rows: [{**r, "width_cmd_raw_m": "0.2"} if i == 3 else r for i, r in enumerate(rows)])
    with pytest.raises(tool.CannotExport, match="disagree with policy_action_saturated"):
        convert(tmp_path, d, tool)


def test_a_gap_alone_stops_the_write(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    cols, footer, _, _, _ = convert(tmp_path, d, tool)
    out = tmp_path / "r.parquet"
    assert tool.write(cols, footer, out, False, {"object.centroid": "not measured"}) == (None, [])
    assert not out.exists()
    sha, problems = tool.write(cols, footer, out, True, {"object.centroid": "not measured"})
    assert sha and problems == [] and out.exists()


def test_a_run_with_videos_that_blew_up_keeps_its_record_and_fails(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    add_videos(d)
    out, fout, rep = tmp_path / "r.parquet", tmp_path / "f.parquet", tmp_path / "rep.json"
    assert tool.main(args(tmp_path, d, out, "--frames-out", str(fout))) == 0
    assert out.exists() and fout.exists()
    out.unlink()
    fout.unlink()
    blow_up(d, 600)
    assert tool.main(args(tmp_path, d, out, "--frames-out", str(fout), "--report", str(rep))) == 0
    assert rc.validate_record(out) == [] and not fout.exists()
    assert json.loads(rep.read_text())["frames"]["not_owed"].startswith("the object's state is not finite")
    scored = pgb_t1.score_record(out)
    assert (scored["non_finite_row"], scored["B"]["class"], scored["B"]["placed"]) == (600, "non_finite", False)


def test_a_bad_frames_file_does_not_keep_the_record_back(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    add_videos(d, scale_frame=7)
    out, fout = tmp_path / "r.parquet", tmp_path / "f.parquet"
    assert tool.main(args(tmp_path, d, out, "--frames-out", str(fout))) == 1
    assert rc.validate_record(out) == [] and not fout.exists()


def test_another_settle_of_the_same_row_is_refused(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    np.savez(tmp_path / "row__k.npz", __header__=np.array(json.dumps({"key_sha256": "c" * 64,
                                                                      "meta": {**SETTLE, "wall_s": 40.9}})))
    with pytest.raises(tool.CannotExport, match="another settle of the row"):
        convert(tmp_path, d, tool)


def test_a_settled_file_that_is_not_the_frozen_rows_is_refused(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    edit_run(d, lambda r: r["settings"]["frozen_start"]["row"].update(settled_state_sha256="5" * 64))
    with pytest.raises(tool.CannotExport, match="not the settled state of the frozen row pg-t2-train-000"):
        convert(tmp_path, d, tool)


def test_two_runs_in_folders_of_one_name_have_two_episode_uids(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    first = convert(tmp_path, d, tool)[1]["episode_uid"]
    monkeypatch.chdir(d)
    assert convert(tmp_path, ".", tool)[1]["episode_uid"] == first
    assert first.startswith("n24-e_test-")
    edit_run(d, lambda r: r.update(evaluation_signature="b" * 64))
    second = convert(tmp_path, d, tool)[1]["episode_uid"]
    assert second.startswith("n24-e_test-") and second != first


def test_a_demonstration_goes_by_its_seed_and_says_the_limit_it_was_drawn_from(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    edit_run(d, lambda r: (r["start_state"].update(row="proto"),
                           r["settings"].update(demo_start={"seed": 7, "row": {"row_id": "demo-00007", "seed": 7}}),
                           r.update(limit={**LIMIT, "limit_n": 1.12, "true_limit_n": 1.6, "drawn_fraction": 0.7})))
    _, footer, _, _, _ = convert(tmp_path, d, tool)
    assert (footer["benchmark"]["row_id"], footer["benchmark"]["cell"]) == ("demo-00007", None)
    assert footer["generation_provenance"]["demonstration"] == {"seed": 7, "true_limit_n": 1.6, "drawn_fraction": 0.7}


def test_a_joint_record_that_is_missing_is_refused(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    add_cell_and_arm(d, tool)
    (d / "arm_joints.json").unlink()
    with pytest.raises(tool.CannotExport, match="arm_joints.json, the joint record run.json names, is missing"):
        convert(tmp_path, d, tool)


def test_a_run_that_settled_without_saving_its_state_exports_with_that_gap(tmp_path, tool):
    d, _ = make_run(tmp_path, tool)
    run = json.loads((d / "run.json").read_text())
    run["start_state"] = {"mode_requested": "settle", "row": "tofu_g3", "file": None, "key_sha256": "c" * 64,
                          "mode": "settle"}
    (d / "run.json").write_text(json.dumps(run))
    cols, footer, gaps, summary, _ = tool.build(d, None, tmp_path / "mesh.npz", "b84a1b4", "test")
    assert "benchmark.settled_state_sha256" in gaps
    assert footer["generation_provenance"]["start_state"] == {"mode": "settle", "row": "tofu_g3", "file": None,
                                                              "key_sha256": "c" * 64}
    no_settled = [a for a in args(tmp_path, d, tmp_path / "r.parquet") if a not in ("--settled-file",
                                                                                     str(tmp_path / "row__k.npz"))]
    assert tool.main([*no_settled, "--draft"]) == 1
    assert rc.read_record(tmp_path / "r.parquet")[1]["generation_provenance"]["start_state"]["file"] is None


def test_a_restored_run_needs_its_settled_file(tmp_path, tool):
    d, _ = make_run(tmp_path, tool)
    with pytest.raises(tool.CannotExport, match="give --settled-file"):
        tool.build(d, None, tmp_path / "mesh.npz", "b84a1b4", "test")


def test_a_run_of_the_n21_fixed_width_baseline_without_a_manifest_is_exported(tmp_path, tool):
    d, _ = make_run(tmp_path, tool)
    run = json.loads((d / "run.json").read_text())
    params = {"public_width_m": 0.0184, "final_width_m": 0.01748, "v_slow_m_s": 0.005, "policy_hz": 30.0,
              "margin_m": 0.005, "open_phase": "release"}
    run["prototype"]["policy"] = "TwoSpeedFixedWidth"
    run["prototype"]["policy_args"] = {**params, "target_n": None, "open_width_m": None, "command_m": 0.0184,
                                       "mode": "open", "hold_width_m": 0.01748, "stop_t_s": 0.4}
    (d / "run.json").write_text(json.dumps(run))
    cols, footer, gaps, summary, _ = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "b84a1b4", "test")
    assert summary["policy_parameters"] == params
    assert footer["benchmark"]["track"] == "standard"
    assert footer["benchmark"]["checkpoint_sha256"] == signature.signature(
        {"policy": "TwoSpeedFixedWidth", "parameters": params})


def make_dp_run(tmp_path, tool, name="dp-touch"):
    """The full-path run as the runner writes a DP run: the class in prototype.policy, its record() in policy_args."""
    d = make_full_run(tmp_path, tool)
    run = json.loads((d / "run.json").read_text())
    track = "touch" if name == "dp-touch" else "standard"
    run["prototype"].update(policy="DiffusionJawPolicy", policy_args={
        "name": name, "checkpoint_dir": "train/dp-touch-s0/checkpoints/last/pretrained_model",
        "checkpoint_sha256": "d" * 64, "train_seed": 0, "sample_seed": 0, "samples": 400, "horizon": 16,
        "n_obs_steps": 2, "n_action_steps": 1, "latency_ms": [30.0, 31.0]})
    run["manifest"] = {**MANIFEST, "policy": name, "checkpoint_sha256": "d" * 64, "reads_limit": True,
                       "track": track, "chunk": {"predict": 16, "execute": 1}}
    (d / "run.json").write_text(json.dumps(run))
    return d


@pytest.mark.parametrize("name, track", [("dp-touch", "touch"), ("dp-vision", "standard")])
def test_a_dp_run_takes_its_name_track_and_checkpoint_from_its_manifest(tmp_path, tool, name, track):
    d = make_dp_run(tmp_path, tool, name)
    cols, footer, gaps, summary, _ = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test")
    assert (summary["policy"], summary["policy_parameters"]) == (name, {})
    assert (footer["benchmark"]["track"], footer["benchmark"]["checkpoint_sha256"]) == (track, "d" * 64)
    assert footer["generation_provenance"]["manifest"]["policy"] == name
    made = footer["generation_provenance"]
    assert (made["worlds"], made["world"], made["policy_batch"]) == (1, 0, None)


def test_a_policy_from_outside_goes_by_the_name_it_gives_itself(tmp_path, tool):
    d = make_dp_run(tmp_path, tool)
    run = json.loads((d / "run.json").read_text())
    run["prototype"]["policy"] = "OutsidePolicy"
    run["prototype"]["policy_args"].update(name="mine", outside="my_module:make")
    run["manifest"]["policy"] = "mine"
    (d / "run.json").write_text(json.dumps(run))
    cols, footer, gaps, summary, _ = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test")
    assert (summary["policy"], summary["policy_parameters"]) == ("mine", {})
    assert (footer["benchmark"]["track"], footer["benchmark"]["checkpoint_sha256"]) == ("touch", "d" * 64)


def test_a_record_says_how_many_rows_its_run_shared_a_model_with(tmp_path, tool):
    d = make_dp_run(tmp_path, tool)
    run = json.loads((d / "run.json").read_text())
    run["timing"] = {"worlds": 30, "world": 2}
    run["prototype"]["policy_args"]["batch"] = 30
    (d / "run.json").write_text(json.dumps(run))
    made = tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test")[1]["generation_provenance"]
    assert (made["worlds"], made["world"], made["policy_batch"]) == (30, 2, 30)


@pytest.mark.parametrize("change, word", [
    (lambda r: r["prototype"]["policy_args"].update(name="dp-other"), "no known learned policy"),
    (lambda r: r.update(manifest=None), "no run manifest"),
    (lambda r: r["manifest"].update(checkpoint_sha256="e" * 64), "not the one"),
    (lambda r: r["manifest"].update(policy="dp-vision"), "names policy dp-vision"),
])
def test_a_dp_run_that_does_not_match_its_manifest_is_refused(tmp_path, tool, change, word):
    d = make_dp_run(tmp_path, tool)
    run = json.loads((d / "run.json").read_text())
    change(run)
    (d / "run.json").write_text(json.dumps(run))
    with pytest.raises(tool.CannotExport, match=word):
        tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test")


# ----- Runs that are refused, and what a record of a frozen row or a demonstration carries -----


def edit_run(d, change):
    run = json.loads((d / "run.json").read_text())
    change(run)
    (d / "run.json").write_text(json.dumps(run))
    return run


def make_frozen(d, tmp_path, tool, monkeypatch, row_id="pg-t2-train-000"):
    """Give a full-path run on the cell a frozen row, so that nothing its record needs is missing."""
    add_cell_and_arm(d, tool)
    row = {"row_id": row_id, "cell": "train", "task": "PG-T2",
           "arm_plan_sha256": hashlib.sha256((d / "arm_joints.json").read_bytes()).hexdigest(),
           "settled_state_sha256": hashlib.sha256((tmp_path / "row__k.npz").read_bytes()).hexdigest()}
    edit_run(d, lambda r: r["settings"].update(frozen_start={"set_sha256": "4" * 64, "row": row}))
    monkeypatch.setattr(tool.rollout, "run_signature", lambda run, frozen_dir: "d" * 64)


def edit_steps(d, change):
    with open(d / "steps.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows = change(rows)
    with open(d / "steps.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def cut(d, n_rows):
    """Keep the first n_rows recorded steps, as `--max-sim-s` leaves a run."""
    z = dict(np.load(d / "fields.npz"))
    total = len(z["t_s"])
    names = z["phase_names"][: int(z["phase_index"][: n_rows * SUB].max()) + 1]
    np.savez_compressed(d / "fields.npz", **{k: v[: n_rows * SUB] if v.shape[:1] == (total,) else v for k, v in z.items()
                                             if k != "phase_names"}, phase_names=names)
    edit_steps(d, lambda rows: rows[: n_rows // 2])


def blow_up(d, at_row):
    """The object's state and its contact forces are not finite from recorded step at_row on, infinite at first."""
    z = dict(np.load(d / "fields.npz"))
    k = at_row * SUB
    for name in ("diag.object_com_m", "diag.object_min_z_m", "diag.object_bbox_min_m", "diag.object_bbox_max_m",
                 "force.jaw_normal_substeps_n", "force.jaw_tangential_substeps_n", "diag.slot_g_n"):
        z[name] = np.array(z[name], dtype=float)
        z[name][k:] = np.nan
    z["force.jaw_normal_substeps_n"][k] = np.inf
    z["contact.pad_in_contact"][k:] = False
    np.savez_compressed(d / "fields.npz", **z)
    (d / "non_pad.json").write_text(json.dumps([
        {"substep": k, "body_id": -1, "shape_id": 0, "link_name": "plate", "normal_force_n": float("inf"),
         "impulse_ns": float("inf"), "phase": "carry"}]))


def convert(tmp_path, d, tool, **kw):
    return tool.build(d, tmp_path / "row__k.npz", tmp_path / "mesh.npz", "1404db4", "test", **kw)


def test_a_frozen_row_with_nothing_missing_is_written(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    out = tmp_path / "r.parquet"
    assert tool.main(args(tmp_path, d, out)) == 0
    assert rc.validate_record(out) == []
    assert rc.read_record(out)[1]["benchmark"]["row_id"] == "pg-t2-train-000"


def test_a_run_cut_short_is_refused(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    cut(d, 500)
    with pytest.raises(tool.CannotExport, match="500 of its plan's 870 recorded steps"):
        convert(tmp_path, d, tool)
    assert tool.main(args(tmp_path, d, tmp_path / "r.parquet", "--draft")) == 2
    assert not (tmp_path / "r.parquet").exists()


def test_a_clipped_command_is_recorded_as_the_policy_gave_it(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)

    def ask_wider(rows):
        rows[3].update(width_cmd_raw_m="0.2", policy_action_saturated="True")
        return rows
    edit_steps(d, ask_wider)
    cols, footer, gaps, _, _ = convert(tmp_path, d, tool)
    assert gaps == {} and footer["benchmark"]["policy_action_saturated"] == 1
    assert cols["robot.gripper_width_cmd_m"][5:9].tolist() == [START_W, 0.2, 0.2, START_W]
    assert cols["robot.gripper_width_setpoint_m"][5:9].tolist() == [START_W] * 4
    assert tool.main(args(tmp_path, d, tmp_path / "r.parquet")) == 0


def test_a_clipped_command_the_runner_did_not_keep_stops_the_record(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    edit_steps(d, lambda rows: [{**{k: v for k, v in r.items() if k != "width_cmd_raw_m"},
                                 "policy_action_saturated": str(i == 3)} for i, r in enumerate(rows)])
    cols, _, gaps, _, _ = convert(tmp_path, d, tool)
    assert list(gaps) == ["robot.gripper_width_cmd_m"]
    assert np.flatnonzero(np.isnan(cols["robot.gripper_width_cmd_m"])).tolist() == [6, 7]
    out = tmp_path / "r.parquet"
    assert tool.main(args(tmp_path, d, out)) == 1 and not out.exists()


def test_commands_that_disagree_with_the_clip_flag_are_refused(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    edit_steps(d, lambda rows: [{**r, "width_cmd_raw_m": "0.2"} if i == 3 else r for i, r in enumerate(rows)])
    with pytest.raises(tool.CannotExport, match="disagree with policy_action_saturated"):
        convert(tmp_path, d, tool)


def test_a_gap_alone_stops_the_write(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    cols, footer, _, _, _ = convert(tmp_path, d, tool)
    out = tmp_path / "r.parquet"
    assert tool.write(cols, footer, out, False, {"object.centroid": "not measured"}) == (None, [])
    assert not out.exists()
    sha, problems = tool.write(cols, footer, out, True, {"object.centroid": "not measured"})
    assert sha and problems == [] and out.exists()


def test_a_run_with_videos_that_blew_up_keeps_its_record_and_fails(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    add_videos(d)
    out, fout, rep = tmp_path / "r.parquet", tmp_path / "f.parquet", tmp_path / "rep.json"
    assert tool.main(args(tmp_path, d, out, "--frames-out", str(fout))) == 0
    assert out.exists() and fout.exists()
    out.unlink()
    fout.unlink()
    blow_up(d, 600)
    assert tool.main(args(tmp_path, d, out, "--frames-out", str(fout), "--report", str(rep))) == 0
    assert rc.validate_record(out) == [] and not fout.exists()
    assert json.loads(rep.read_text())["frames"]["not_owed"].startswith("the object's state is not finite")
    scored = pgb_t1.score_record(out)
    assert (scored["non_finite_row"], scored["B"]["class"], scored["B"]["placed"]) == (600, "non_finite", False)


def test_a_bad_frames_file_does_not_keep_the_record_back(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    add_videos(d, scale_frame=7)
    out, fout = tmp_path / "r.parquet", tmp_path / "f.parquet"
    assert tool.main(args(tmp_path, d, out, "--frames-out", str(fout))) == 1
    assert rc.validate_record(out) == [] and not fout.exists()


def test_another_settle_of_the_same_row_is_refused(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    np.savez(tmp_path / "row__k.npz", __header__=np.array(json.dumps({"key_sha256": "c" * 64,
                                                                      "meta": {**SETTLE, "wall_s": 40.9}})))
    with pytest.raises(tool.CannotExport, match="another settle of the row"):
        convert(tmp_path, d, tool)


def test_a_settled_file_that_is_not_the_frozen_rows_is_refused(tmp_path, tool, monkeypatch):
    d = make_full_run(tmp_path, tool)
    make_frozen(d, tmp_path, tool, monkeypatch)
    edit_run(d, lambda r: r["settings"]["frozen_start"]["row"].update(settled_state_sha256="5" * 64))
    with pytest.raises(tool.CannotExport, match="not the settled state of the frozen row pg-t2-train-000"):
        convert(tmp_path, d, tool)


def test_a_demonstration_goes_by_its_seed_and_says_the_limit_it_was_drawn_from(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    edit_run(d, lambda r: (r["start_state"].update(row="proto"),
                           r["settings"].update(demo_start={"seed": 7, "row": {"row_id": "demo-00007", "seed": 7}}),
                           r.update(limit={**LIMIT, "limit_n": 1.12, "true_limit_n": 1.6, "drawn_fraction": 0.7})))
    _, footer, _, _, _ = convert(tmp_path, d, tool)
    assert (footer["benchmark"]["row_id"], footer["benchmark"]["cell"]) == ("demo-00007", None)
    assert footer["generation_provenance"]["demonstration"] == {"seed": 7, "true_limit_n": 1.6, "drawn_fraction": 0.7}


def test_a_joint_record_that_is_missing_is_refused(tmp_path, tool):
    d = make_full_run(tmp_path, tool)
    add_cell_and_arm(d, tool)
    (d / "arm_joints.json").unlink()
    with pytest.raises(tool.CannotExport, match="arm_joints.json, the joint record run.json names, is missing"):
        convert(tmp_path, d, tool)
