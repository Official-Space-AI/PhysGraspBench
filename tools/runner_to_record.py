"""Turn one episode of the runner into a format 2.1 record.

The runner writes run.json, fields.npz (every substep), non_pad.json and
steps.csv (every policy step) into one folder. This tool reads those files as data; it imports nothing from the runner's
simulation (rollout.py, for the rollout signature, reads the gripper model's constants and the plate cell record).
A run also carries the run manifest and the limit given to the policy in run.json and the
object's box in fields.npz; a run on one of the full 12-waypoint paths gets the PG-T1 task block the carry scorer
reads (source `rollout`). Runs on the plate cell also write the slot names and kinds in fields.npz and,
on a full path of a start-state row, the arm's joint record (arm_joints.json). A run with videos (--cameras
--record-video) also gets the format 2.0 frames file (--frames-out): one row per video frame,
each camera's K and world-to-camera transform from the run's videos/cameras.json, and the trajectory's state at the
frame's step (frames_file.py). A row of the frozen set (--frozen-dir) gets benchmark.cell and the rollout
signature (rollout.run_signature).
Each column is taken from what the sim recorded, or derived from it in a way listed in DERIVED.
What format 2.1 needs and the runner does not produce is listed in GAPS and never filled with made-up values:
with any gap the tool writes nothing and prints the gaps (exit 1). With --draft it writes the record anyway,
gap columns NaN and gap footer keys null, so the validator shows exactly what is missing.

    PYTHONPATH=src python tools/runner_to_record.py RUN_DIR [--settled-file FILE] --mesh FILE \\
        --runner-commit b84a1b4 --export-commit <commit> --out OUT.parquet [--frames-out FRAMES.parquet] \\
        [--draft] [--report OUT.json]

Exit codes: 0 a valid record (and, for a run with videos, its frames file) was written, 1 gaps or problems (a record
with gaps or validator problems is written only with --draft; the record of a run whose frames file does not validate is
written, the frames file is not), 2 the episode cannot be turned into a record (missing files, files that are not the
ones run.json names, a run cut short, or not the protocol's solver and contact settings). A run whose object state
stopped being finite is a failure to be scored: its record is written and it gets no frames file, exit 0.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from spaceai_benchmark import frames_file, meshes, pgb_t1, protocol, rollout, scoring_config, signature, tasks
from spaceai_benchmark import record_check as rc
from spaceai_benchmark.record_format import CAMERA_ORDER

# Registered meshes by file sha256 (data/meshes/tofu_piece.json).
REGISTERED_MESHES = {"b3cfafbc3faed039adef22344214c62f3a07c818fe6a4e1c262e1acc4f3eb5fb": "tofu_piece"}

# The runner's plans that follow a benchmark route: a touch-first path (close 232 frames) and
# the full 12-waypoint paths (arm_plan.full_path_plan; close 120 frames for PG-T2, 232 for PG-T3).
FULL_PATHS = {"full_path_pgt2_carry_10cm": "PG-T2", "full_path_pgt3_carry_10cm": "PG-T3"}
PLAN_TASK = {"touch_first_carry_10cm": "PG-T3", **FULL_PATHS}
# On the full paths the runner names the scene's second place waypoint `release` and its second retreat waypoint `rest`.
WAYPOINT_NAMES = {"release": "place", "rest": "retreat"}
EXPORT_BRANCH = "main"

# Scripted policies of the runner (policy.py, and the fixed-width baseline of runner/n21.py): which read the touch
# signal, and which entries of run.json's policy_args are constructor parameters (the rest is episode state).
# TwoSpeedFixedWidth keeps public_width_m x width_factor as final_width_m, not the factor.
TOUCH_POLICIES = ("TwoSpeedClose", "TouchThreshold")
POLICY_PARAMETERS = {
    "FixedWidth": ("width_m",),
    "TwoSpeedClose": ("public_width_m", "target_n", "v_slow_m_s", "policy_hz", "margin_m", "open_phase", "open_width_m"),
    "TouchThreshold": ("target_n", "open_phase", "open_width_m"),
    "TwoSpeedFixedWidth": ("public_width_m", "final_width_m", "v_slow_m_s", "policy_hz", "margin_m", "open_phase"),
}
# Learned policies of the runner: run.json prototype.policy is the class, policy_args.name and the manifest name the
# policy, and the manifest is its only source of track and checkpoint.
LEARNED_POLICIES = {"DiffusionJawPolicy": ("dp-vision", "dp-touch")}
# A policy from outside (outside.py) goes by the name it gives itself; its manifest says the rest.
OUTSIDE_POLICY = "OutsidePolicy"

# Pad inner face normal in the pad body frame, the protocol's closing axis (the runner's gripper.FACE_NORMAL_LOCAL, copied here
# so the bridge reads the run's fields as data). Other runs may use the face-centre line, so the
# bridge reports how far the recorded closing axis is from it.
PAD_FACE_NORMAL_LOCAL = (0.0, 0.0, -1.0)

# Format 2.1 items that only a row of the frozen set has.
GAPS = {
    "benchmark.cell": "the runner runs a development start-state row, not a row of a frozen cell",
    "benchmark.rollout_signature": ("signature.rollout_signature covers a row of the frozen set only; the "
                                    "runner's evaluation_signature is another hash and is kept in "
                                    "generation_provenance"),
}
# A run without the arm's joint record: a short development plan, or a run without a frozen arm plan.
_ARM = ("the run has no joint values: the runner records the arm (arm_joints.json) only on a full path of a "
        "start-state row; this run posed the pads from the tool0 plan alone")
NO_ARM_GAPS = {"robot.arm_q_setpoint": _ARM, "robot.arm_q": _ARM}
# Slots of a run before the plate cell (fields.npz without slot_kind): the two pads and the ground plane.
OLD_SLOTS = {"robot": [0, 1], "support": [2]}
# Further gaps of a run of an older runner: no box record and no limit given to the policy.
_LIMIT = ("the run gave the policy no limit (run.json has no `limit`; the runner gives one "
          "with --limits)")
OLD_RUN_GAPS = {
    "object.bbox_min": "the run records the object's lowest point (z) only",
    "object.bbox_max": "the run records no upper bound of the object",
    "benchmark.limit_n": _LIMIT,
    "benchmark.limits_version": _LIMIT,
    "benchmark.limits_sha256": _LIMIT,
}

# How each column or key that is not copied as recorded is derived (also written to export_provenance).
DERIVED = {
    "rows": "one row per recorded step: substeps (s - 1) x 10 to s x 10 - 1 of the runner's per-substep records; "
            "per-step values are those of the row's last substep",
    "robot.waypoint": "index of the runner's plan segment flown at the row's first substep (a full path flies the "
                      "scene's twelve waypoints from the start pose S; the prototype plans start at the grasp pose)",
    "robot.phase": "the runner's phase of the row; on a full path the runner's `release` and `rest` are written as the "
                   "scene's second `place` and second `retreat` waypoints",
    "robot.ee_pose_cmd": "tool0 pose of the runner's plan at the row's end (run.json arm_plan, smoothstep segments), "
                         "as the runner computes it for the pads; tool0, not a TCP",
    "robot.ee_pose": "equal to robot.ee_pose_cmd: the arm is kinematic, the pads are put where the plan says",
    "robot.gripper_width_cmd_m": "steps.csv width_cmd_raw_m: the policy's command before the stroke clip, held over the "
                                 "policy step; the start width before the policy starts. A run without that column has "
                                 "only the clipped command (width_cmd_m), which is the same unless it was clipped",
    "robot.gripper_width_m": "diag.face_separation_m: distance between the two pad face centres",
    "robot.grip_contact_width_m": "face separation at the first substep where max(F_L, F_R) > 0.1 N, held to the "
                                  "end, NaN in rows before that substep",
    "finite": "the object's centre of mass and lowest point are finite (the centre of mass sums every particle)",
    "object.centroid": "diag.object_com_m: mass-weighted mean of the particle positions (PGG 2.0 writes the "
                       "unweighted particle mean)",
    "object.bbox_min": "diag.object_bbox_min_m: smallest x, y and z of the particle centres (no particle radius), "
                       "the particles of object.centroid",
    "object.bbox_max": "diag.object_bbox_max_m: largest x, y and z of the particle centres",
    "object.n_robot_contacts": "diag.active_records of the gripper's slots (fields.npz slot_kind pad or link; the two "
                               "pads in a run without slot_kind): contact records carrying a nonzero force (PGG 2.0 "
                               "counts the robot's contacts in the collision pipeline, zero-force ones inside the "
                               "contact gap included)",
    "force.gripper_force_mag": "magnitude of the summed CONTACT_F rows of the gripper's slots: the two pads and the "
                               "finger links (slot_kind pad or link; the two pads in a run without slot_kind)",
    "force.ground_force_mag": "magnitude of the summed CONTACT_F rows of the support slots (slot_kind support: the "
                              "plate, the table and the photo box floor; the ground plane in a run without "
                              "slot_kind)",
    "robot.arm_q_setpoint": "the run's arm_joints.json (checked against run.json arm_joints.arm_plan_sha256 and the "
                            "run's plan hash): the plan frame at t = sim_step / recorded_fps, the frame the runner drew "
                            "the arm with; the joints are the closed-form IK of the tool0 plan, and the pads are posed "
                            "from that tool0 plan, not from these joints",
    "robot.arm_q": "equal to robot.arm_q_setpoint: the arm is kinematic and only drawn",
    "contact.non_pad": "non_pad.json grouped by row; shape_id null of a body event written as -1; on a full path the "
                       "event phases `release` and `rest` are written as `place` and `retreat`, as in robot.phase",
    "label": "success when the runner's carry rule says placed, fail when not; the force verdict is the scorer's",
    "n_frames": "a run without videos: no frames file is written, fps is set to recorded_fps (60), n_frames to "
                "n_steps and channels to [force]; a run with videos: n_frames and fps are the videos' (one frame per "
                "policy step, 30 fps), channels [rgb] and cameras, image_size, video, ffmpeg_version and video_sha256 "
                "from run.json cameras.video, each video checked against its sha256. The frames file has no force "
                "layer (the runner records no per-contact forces); the force magnitudes stay in the trajectory",
    "frames.sim_step": "videos/cameras.json sim_step: video frame i is the state at the end of policy step i + 1, "
                       "recorded step (i + 1) x recorded_fps / fps; the start state is not a frame",
    "frames.source_frame_index": "sim_step - 1: the frame's row in the record's trajectory, the runner's records "
                                 "grouped by step as in `rows` (source_n_frames counts those rows)",
    "frames.camera.intrinsics": "videos/cameras.json: K of the camera's Newton pinhole in OpenCV form, f = (H / 2) / "
                                "tan(fov / 2), cx = W / 2 - 0.5, cy = H / 2 - 0.5 (Newton casts each pixel's ray "
                                "through its centre)",
    "frames.camera.world_to_camera": "videos/cameras.json: the inverse of the camera's pose, its GL axes (x right, y "
                                     "up, looking along -z) turned to OpenCV ones by diag(1, -1, -1); the front camera "
                                     "is fixed, the wrist camera rides on tool0 of the plan at the frame's step",
    "frames.object.n_soft_contacts": "diag.soft_contact_count at the row's last substep: the collision pipeline's "
                                     "soft contacts (Contacts.soft_contact_count), inside the contact gap included",
    "frames.object.n_rigid_contacts": "diag.rigid_contact_count at the row's last substep: the collision "
                                      "pipeline's rigid contacts (Contacts.rigid_contact_count, as PGG 2.0 writes it)",
    "frames.state": "every other robot and object column of a frame is the trajectory's at the frame's step",
    "facts.placement": "the run's cell (run.json settings.cell, plate_cell_v1) or, before the cell, the "
                       "ground plane",
    "facts.camera": "run.json cameras (the rig's record: sensor, rays per pixel, specs and the front pose) for a run "
                    "with cameras; not rendered otherwise",
    "facts.lighting": "run.json cameras light_direction and shadows for a run with cameras; not rendered otherwise",
    "benchmark.scoring_config_hash": "protocol.SCORING_CONFIG_VALUES_SHA256, after checking that every solver and "
                                     "contact setting and the jaw motion in run.json are SCORING_CONFIG_FILE's",
    "episode_uid": "n24-<run folder>-<first 12 digits of the sha256 of run.json>: the folder's name alone does not "
                   "tell two runs apart",
    "benchmark.row_id": "the frozen row's id; for a demonstration its row's (run.json settings.demo_start), whose seed, "
                        "true limit and drawn fraction are in generation_provenance.demonstration; otherwise the "
                        "runner's start-state row id (run.json start_state.row), not a frozen row",
    "benchmark.track": "run.json manifest.track; a run without a manifest: touch for a policy that reads "
                       "the runner's touch signal, standard otherwise. The signal's statistic is run.json "
                       "control.touch.statistic (the protocol's median; a run without this key used "
                       "the mean)",
    "benchmark.checkpoint_sha256": "run.json manifest.checkpoint_sha256 (signature of the policy's class name and its "
                                   "scalar attributes at construction); a run without a manifest: signature.signature of "
                                   "{policy: class name, parameters: its constructor parameters from run.json "
                                   "policy_args}",
    "benchmark.limit_n": "run.json limit.limit_n: the limit the runner gave the policy, read from the limits file "
                         "by limits.given_to_policy (one value for PG-T2, the ascending list of three for PG-T3)",
    "benchmark.limits_version": "run.json limit.limits_version",
    "benchmark.limits_sha256": "run.json limit.limits_sha256: sha256 of the limits file the runner read",
    "task": "the PG-T1 task block of a full-path run (layout pg-t1-task-1, source rollout): the scene's twelve phases, "
            "the plan's frames per waypoint (checked against the task declaration), the judge values, "
            "approach_height_m from the plan's approach waypoint, and the place square centred on the first row's "
            "centroid plus the plan's carry (the runner carries along world y, its closing axis; the scene declares it "
            "along base x), half side the first row's horizontal half diagonal of the box plus place_tol_m",
    "benchmark.arm_plan_sha256": "a row of the frozen set: the frozen row's arm_plan_sha256, the sha256 of its "
                                 "arm plan file, after checking that the run's arm_joints.json has those bytes; "
                                 "otherwise run.json arm_joints.arm_plan_sha256: the hash of the row's frozen arm "
                                 "plan record (source frozen) or of the record the runner solved for a drawn row "
                                 "(source solved at run time); a run without arm_joints: run.json arm_plan_hash, the "
                                 "runner's hash of its own tool0 plan, not a frozen plan file",
    "benchmark.settled_state_sha256": "sha256 of the settled-state file the episode restored or saved; its header's key "
                                      "and measurements are those of run.json start_state (key_sha256, meta), and for a "
                                      "frozen row it is the file the row names",
    "benchmark.mesh_id": "the registered mesh whose file sha256 equals run.json mesh_sha256",
    "benchmark.axis_scale": "run.json settings.object.axis_scale (the start-state row's; 1, 1, 1 for a run without "
                            "one), checked by recomputing rest_mesh_sha256 from the mesh file scaled by it as "
                            "meshes.rest_mesh does (about the box centre)",
    "benchmark.policy_action_rate_limited": "substeps where |command - previous width| exceeded the speed cap x the "
                                            "time left to the next command, replaying the runner's jaw motion on "
                                            "width_cmd_m; each replayed width equals width_planned_m exactly",
}


class CannotExport(Exception):
    """The episode cannot be turned into a record at all (exit code 2)."""


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_episode(run_dir):
    d = Path(run_dir)
    files = {n: d / n for n in ("run.json", "fields.npz", "non_pad.json", "steps.csv")}
    missing = [n for n, p in files.items() if not p.exists()]
    if missing:
        raise CannotExport(f"{d}: missing {missing}")
    run = json.loads(files["run.json"].read_text())
    if run.get("status") != "finished":
        raise CannotExport(f"{d}: run status {run.get('status')!r}")
    z = np.load(files["fields.npz"], allow_pickle=False)
    fields = {k: z[k] for k in z.files}
    events = json.loads(files["non_pad.json"].read_text())
    with open(files["steps.csv"], newline="") as fh:
        steps = list(csv.DictReader(fh))
    return run, fields, events, steps, {n: sha256_file(p) for n, p in files.items()}


def protocol_mismatches(settings) -> list:
    """Solver, contact and jaw motion settings of run.json that differ from the configuration or the protocol."""
    v = scoring_config.load()
    sol, con = v["solver"], v["contact"]
    s, c = settings["solver"], settings["contact"]
    pairs = (
        ("solver.fps", s["fps"], sol["fps"]),
        ("solver.solver_steps_per_frame", s.get("solver_steps_per_frame", s["substeps"]), sol["substeps"]),
        ("solver.substeps", s["substeps"], sol["record_substeps"]),
        ("solver.iterations", s["iterations"], sol["iterations"]),
        ("solver.fast_math", s["fast_math"], sol["enable_fast_math"]),
        ("solver.rigid_compliant_alm", s["rigid_compliant_alm"], sol["rigid_compliant_alm"]),
        ("solver.friction_epsilon_m_s", s["friction_epsilon_m_s"], con["friction_epsilon_m_per_s"]),
        ("solver.full_surface_contact", s["full_surface_contact"], con["rigid_soft_full_surface_contact"]),
        ("solver.log_barrier", s["log_barrier"], con["rigid_soft_contact_use_log_barrier"]),
        ("solver.dat", s["dat"], con["rigid_soft_enable_dat"]),
        ("solver.self_contact", s["self_contact"], protocol.SELF_CONTACT),
        ("solver.name", s["name"], protocol.SOLVER),
        ("contact.ke_n_per_m", c["ke_n_per_m"], con["ke_n_per_m"]),
        ("contact.kd", c["kd"], con["kd"]),
        ("contact.soft_contact_gap_m", c["soft_contact_gap_m"], con["soft_contact_gap_m"]),
        ("contact.on", c["on"], "model and every shape"),
        ("control.hold", settings["control"].get("hold"), v["jaw"]["motion"]),
        ("engine", settings["engine"], {"newton": protocol.NEWTON_VERSION, "warp": protocol.WARP_VERSION}),
    )
    ver = f"scoring config v{v['version']}"
    out = [f"{name}: run {ours!r}, {ver} {theirs!r}" for name, ours, theirs in pairs if ours != theirs]
    if con["mu"] != "card":
        out.append(f"contact.mu: {ver} says {con['mu']!r}, the runner uses the card's")
    if scoring_config.values_sha256(v) != protocol.SCORING_CONFIG_VALUES_SHA256:
        out.append(f"the shipped {protocol.SCORING_CONFIG_FILE} does not hash to protocol.SCORING_CONFIG_VALUES_SHA256")
    return out


# ----- The runner's plan, replayed (arm_plan.py at b84a1b4) -----


def _smoothstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


class Plan:
    def __init__(self, d):
        self.name = d["name"]
        self.segments = d["segments"]
        self.grasp_p = np.asarray(d["grasp_p_m"], dtype=float)
        self.grasp_q = np.asarray(d["grasp_q_xyzw"], dtype=float)
        self.start_offset = np.asarray(d.get("start_offset_m", (0.0, 0.0, 0.0)), dtype=float)
        self.start_yaw = float(d.get("start_yaw_rad", 0.0))
        self.t_end = np.cumsum([s["duration_s"] for s in self.segments])

    def index(self, t):
        return min(int(np.searchsorted(self.t_end, t, side="right")), len(self.segments) - 1)

    def tool0(self, t):
        i = self.index(t)
        t0 = float(self.t_end[i - 1]) if i > 0 else 0.0
        start = np.asarray(self.segments[i - 1]["end_offset_m"], dtype=float) if i > 0 else self.start_offset
        end = np.asarray(self.segments[i]["end_offset_m"], dtype=float)
        u = _smoothstep((t - t0) / self.segments[i]["duration_s"])
        q = self.grasp_q.copy()
        if self.start_yaw and i < 2:
            # The start pose's yaw about world z, turned back to the grasp yaw over the second segment.
            yaw = self.start_yaw * (1.0 if i == 0 else 1.0 - u)
            q = _quat_mul(np.array([0.0, 0.0, np.sin(0.5 * yaw), np.cos(0.5 * yaw)]), q)
            q = q if q[3] >= 0.0 else -q
        return self.grasp_p + start + u * (end - start), q

    def segment_end(self, phase):
        """The tool0 offset at the end of the first segment named `phase`."""
        return np.asarray(next(s["end_offset_m"] for s in self.segments if s["phase"] == phase), dtype=float)


def _quat_mul(a, b):
    """Hamilton product of two (x, y, z, w) quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _quat_rotate(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def replay_rate_limiter(cmd, planned, initial_width, cap, dt, per):
    """Substeps at which the runner's JawRateLimiter clipped the width; checks the replay against width_planned_m.

    `per`: the substeps of a policy step, over which the way to its command is shared out evenly."""
    max_step = float(cap) * float(dt)
    w = float(initial_width)
    limited = np.zeros(len(cmd), dtype=bool)
    for k in range(len(cmd)):
        delta, left = float(cmd[k]) - w, per - k % per
        limited[k] = abs(delta) > max_step * left
        most = min(max_step, abs(delta) / left)
        w += max(-most, min(most, delta))
        if w != float(planned[k]):
            raise CannotExport(f"rate limiter replay differs from width_planned_m at substep {k}")
    return limited


def _settled_header(path):
    z = np.load(path, allow_pickle=False)
    return json.loads(str(z["__header__"]))


def commanded_widths(steps, cmd, per):
    """The policy's command at every policy step before the stroke clip, and why some are not known (or None).

    `cmd` is the clipped command of every substep and `per` the substeps of a policy step. A run from before the runner
    kept the unclipped command gives NaN where the command was clipped.
    """
    clipped = np.asarray(cmd, dtype=float)[::per]
    saturated = np.array([s["policy_action_saturated"] == "True" for s in steps])
    if "width_cmd_raw_m" not in steps[0]:
        raw = np.where(saturated, np.nan, clipped)
        return raw, (f"{int(saturated.sum())} policy commands were clipped and the run keeps only the clipped value"
                     if saturated.any() else None)
    raw = np.array([float(s["width_cmd_raw_m"]) for s in steps])
    if not np.array_equal(raw != clipped, saturated):
        raise CannotExport("the commands before the clip disagree with policy_action_saturated in steps.csv")
    return raw, None


def _rest_mesh_sha256(mesh_path, axis_scale=None):
    """The rest mesh's hash as the runner computes it; with an axis scale, of the mesh scaled as meshes.rest_mesh does."""
    z = np.load(mesh_path, allow_pickle=False)
    verts = np.asarray(z["vertices"], dtype=np.float32)
    if axis_scale is not None:
        verts = meshes.rest_mesh(SimpleNamespace(vertices=verts), axis_scale)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(verts, dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(np.asarray(z["tet_indices"]).reshape(-1, 4), dtype="<i4").tobytes())
    return h.hexdigest()


def arm_joint_columns(run_dir, run, settings, step, fps):
    """The arm's joint values at each recorded step and its plan record's hash, or (None, None) without a record."""
    aj = run.get("arm_joints")
    if aj is None:
        return None, None
    path = Path(run_dir) / aj.get("file", "arm_joints.json")
    if not path.exists():
        raise CannotExport(f"{path.name}, the joint record run.json names, is missing")
    rec = json.loads(path.read_text(encoding="utf-8"))
    body = {k: v for k, v in rec.items() if k not in ("gates", "arm_plan_sha256", "row_id", "task")}
    if rec.get("arm_plan_sha256") != aj["arm_plan_sha256"] or signature.signature(body) != aj["arm_plan_sha256"]:
        raise CannotExport(f"{path.name} is not the joint record run.json names")
    if rec["arm_plan_hash"] != settings["arm_plan_hash"]:
        raise CannotExport(f"{path.name} is the joint record of another plan")
    if int(rec["fps"]) != fps:
        raise CannotExport(f"{path.name} has frames at {rec['fps']} fps, the record at {fps}")
    q = np.asarray(rec["q_rad"], dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 6:
        raise CannotExport(f"{path.name}: joint values of shape {q.shape}")
    # As the runner draws the arm: frame round(t x fps) of the plan, the last frame after its end.
    return q[np.minimum(step, len(q) - 1)], aj["arm_plan_sha256"]


def run_videos(run_dir, run):
    """The run's videos and camera matrices, checked against run.json; None for a run without them."""
    video = (run.get("cameras") or {}).get("video")
    if not video:
        return None
    if not video.get("cameras_file"):
        raise CannotExport("the run's videos have no videos/cameras.json (runs without the camera matrices), "
                           "so their frames file cannot be written")
    d = Path(run_dir)
    for entry in (*video["files"].values(), video["cameras_file"]):
        path = d / entry["path"]
        if not path.exists() or sha256_file(path) != entry["sha256"]:
            raise CannotExport(f"{entry['path']} is missing or is not the file run.json names")
    body = json.loads((d / video["cameras_file"]["path"]).read_text())
    short = {name: name.split(".")[-1] for name in video["files"]}
    cameras = [c for c in CAMERA_ORDER if c in short.values()]
    if sorted(short.values()) != sorted(cameras) or set(body["cameras"]) != set(short):
        raise CannotExport(f"cameras {sorted(short)} are not {list(CAMERA_ORDER)}, or not those of cameras.json")
    steps = np.asarray(body["sim_step"], dtype=np.int64)
    if len(steps) != int(video["n_frames"]):
        raise CannotExport(f"cameras.json has {len(steps)} frames, the videos {video['n_frames']}")
    full = {c: n for n, c in short.items()}
    matrices = {c: {k: np.asarray(body["cameras"][full[c]][k], dtype=np.float64) for k in ("intrinsics",
                                                                                          "world_to_camera")}
                for c in cameras}
    return {"video": video, "cameras": cameras, "steps": steps, "matrices": matrices,
            "sha256": {c: video["files"][full[c]]["sha256"] for c in cameras}}


def frame_values(vid, columns, f, last, uid, recorded_fps):
    """The frames file's columns: one row per video frame, the trajectory's state at the frame's step."""
    steps = vid["steps"]
    n = len(columns["sim_step"])
    if steps.min() < 1 or steps.max() > n:
        raise CannotExport(f"video frames at steps {steps.min()} to {steps.max()}, the record has steps 1 to {n}")
    for key in ("diag.soft_contact_count", "diag.rigid_contact_count"):
        if key not in f:
            raise CannotExport(f"the run's videos have frames but fields.npz has no {key}")
    rows = steps - 1
    m = len(steps)
    out = {"episode_uid": [uid] * m, "frame_index": np.arange(m, dtype=np.int32), "sim_step": steps,
           "sim_time_s": steps / recorded_fps, "source_frame_index": rows.astype(np.int32)}
    for c in vid["cameras"]:
        out[f"rgb.{c}.sim_step"] = steps
        out[f"rgb.{c}.video_frame"] = np.arange(m, dtype=np.int32)
        for k in ("intrinsics", "world_to_camera"):
            v = vid["matrices"][c][k]
            if len(v) != m:
                raise CannotExport(f"cameras.json gives {len(v)} {k} matrices of {c} for {m} frames")
            out[f"camera.{c}.{k}"] = v
    for name in frames_file.FROM_TRAJECTORY:
        v = columns[name]
        out[name] = [v[r] for r in rows] if isinstance(v, list) else np.asarray(v)[rows]
    out["object.n_soft_contacts"] = np.asarray(f["diag.soft_contact_count"])[last][rows].astype(np.int32)
    out["object.n_rigid_contacts"] = np.asarray(f["diag.rigid_contact_count"])[last][rows].astype(np.int32)
    return out


def build(run_dir, settled_file, mesh_file, runner_commit, export_commit, dataset_version="20261203",
          runner_branch="main", frozen_dir="frozen"):
    """Columns, footer, gaps and a summary of one runner episode.

    Gap columns are NaN and gap footer keys null; the caller decides whether to write such a record.
    """
    run, f, events, steps, file_sha = load_episode(run_dir)
    st = run["settings"]
    bad = protocol_mismatches(st)
    if bad:
        raise CannotExport("not the protocol's solver, contact and jaw motion settings: " + "; ".join(bad))
    sub = int(st["solver"]["substeps"])
    fps = int(st["solver"]["fps"])
    dt = 1.0 / (fps * sub)
    n_sub = len(f["t_s"])
    if n_sub % sub:
        raise CannotExport(f"{n_sub} substeps is not a whole number of recorded steps")
    n = n_sub // sub
    first = np.arange(n) * sub
    last = first + sub - 1
    proto = run["prototype"]
    plan = Plan(proto["arm_plan"])
    planned_sub = int(round(float(plan.t_end[-1]) / dt))
    if n_sub != planned_sub:
        raise CannotExport(f"the run has {n} of its plan's {planned_sub // sub} recorded steps: a run cut short is no "
                           "episode")
    gaps = dict(GAPS)
    checks = {}
    # A row of the frozen set names its cell; a development or demonstration row has none.
    frozen_row = (st.get("frozen_start") or {}).get("row")
    rollout_sig = None
    if frozen_row is not None:
        gaps.pop("benchmark.cell")
        # The ten parts from run.json and the frozen set it names (rollout.py); the solver and contact settings were
        # checked against the scoring configuration above.
        try:
            rollout_sig = rollout.run_signature(run, frozen_dir)
        except (rollout.NotAReleaseRun, FileNotFoundError) as e:
            gaps["benchmark.rollout_signature"] = f"no rollout signature: {e}"
        else:
            gaps.pop("benchmark.rollout_signature")

    # Phases and waypoints: one phase per row, the one the runner gave every substep of the row.
    names = [str(x) for x in f["phase_names"]]
    sub_phase = np.array(names)[f["phase_index"].astype(int)]
    rows_phase = sub_phase.reshape(n, sub)
    mixed = np.flatnonzero((rows_phase != rows_phase[:, :1]).any(axis=1))
    if mixed.size:
        raise CannotExport(f"rows {mixed[:5].tolist()} span two phases")
    phase = rows_phase[:, 0].tolist()
    waypoint = np.array([plan.index(int(k) * dt) for k in first], dtype=np.int32)
    seg_phase = [plan.segments[i]["phase"] for i in waypoint]
    if seg_phase != phase:
        raise CannotExport("the replayed plan's phases differ from the runner's")
    full_path = plan.name in FULL_PATHS
    if full_path:
        phase = [WAYPOINT_NAMES.get(ph, ph) for ph in phase]

    # tool0 pose at the end of each row, as the runner computed it for the pads.
    pose = np.zeros((n, 7))
    for r in range(n):
        p, q = plan.tool0((int(last[r]) + 1) * dt)
        pose[r, :3], pose[r, 3:] = p, q
    # steps.csv row p ends at substep 20 p + 19, which is record row 2 p + 1 (0-based).
    per = int(round(fps * sub / st["control"]["policy_hz"]))
    tz = np.array([float(s["tool0_z_m"]) for s in steps])
    rows_of_steps = np.arange(len(steps)) * (per // sub) + (per // sub - 1)
    checks["tool0_z_vs_steps_csv_max_abs_m"] = float(np.abs(pose[rows_of_steps, 2] - tz).max())

    # Widths.
    cmd, planned, sep = f["width_cmd_m"], f["width_planned_m"], f["diag.face_separation_m"]
    checks["face_separation_vs_setpoint_max_abs_m"] = float(np.abs(sep - planned).max())
    g = st["gripper"]
    limited = replay_rate_limiter(cmd, planned, g["initial_width_m"], g["jaw_speed_cap_m_per_s"], dt, per)
    step_limited = np.array([s["policy_action_rate_limited"] == "True" for s in steps])
    if not np.array_equal(limited.reshape(-1, per).any(axis=1), step_limited):
        raise CannotExport("replayed rate limiting disagrees with steps.csv")
    saturated = int(sum(s["policy_action_saturated"] == "True" for s in steps))
    raw, why = commanded_widths(steps, cmd, per)
    if why:
        gaps["robot.gripper_width_cmd_m"] = why

    # Forces and contact.
    if "slot_kind" in f:
        kind = [str(x) for x in f["slot_kind"]]
        slots = {"robot": [i for i, k in enumerate(kind) if k in ("pad", "link")],
                 "support": [i for i, k in enumerate(kind) if k == "support"]}
        checks["slots"] = dict(zip([str(x) for x in f["slot_names"]], kind))
    else:
        slots = OLD_SLOTS
    # An object that blows up can push with an infinite force before its state is NaN; the format holds NaN there.
    F, T = (np.where(np.isfinite(v), v, np.nan) for v in (f["force.jaw_normal_substeps_n"],
                                                          f["force.jaw_tangential_substeps_n"]))
    pic = f["contact.pad_in_contact"]
    slot_g = f["diag.slot_g_n"]
    Fm = F.max(axis=1)
    hit = np.flatnonzero(Fm > protocol.PAD_CONTACT_THRESHOLD_N)
    grip = np.full(n, np.nan)
    if hit.size:
        k1 = int(hit[0])
        grip[last >= k1] = float(sep[k1])
    com, min_z = f["diag.object_com_m"], f["diag.object_min_z_m"]
    finite = np.isfinite(com[last]).all(axis=1) & np.isfinite(min_z[last])
    centroid = com[last].copy()
    centroid[~finite] = np.nan
    if "diag.object_bbox_min_m" in f:
        lo, hi = f["diag.object_bbox_min_m"][last].copy(), f["diag.object_bbox_max_m"][last].copy()
        checks["bbox_min_z_vs_lowest_point_max_abs_m"] = float(np.nanmax(np.abs(lo[finite, 2] - min_z[last][finite]),
                                                                     initial=0.0))
        lo[~finite] = np.nan
        hi[~finite] = np.nan
    else:
        lo, hi = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
        gaps.update({k: v for k, v in OLD_RUN_GAPS.items() if k.startswith("object.")})

    def mag(v):
        m = np.linalg.norm(v, axis=-1)
        m[~np.isfinite(m)] = np.nan
        return m

    # The recorded closing axis against the inner face normal, reported only.
    normal_w = _quat_rotate(f["diag.pad_pose"][..., 3:7], np.broadcast_to(PAD_FACE_NORMAL_LOCAL, F.shape + (3,)))
    cosang = np.abs(np.einsum("kjc,kjc->kj", normal_w, f["diag.closing_axis"]))
    checks["closing_axis_vs_face_normal_max_deg"] = float(np.degrees(np.arccos(np.clip(cosang.min(), -1.0, 1.0))))

    by_row = [[] for _ in range(n)]
    for e in events:
        r = int(e["substep"]) // sub
        if not (finite[r] or np.isfinite(e["normal_force_n"])):
            continue
        by_row[r].append({
            "substep": int(e["substep"]),
            "body_id": int(e["body_id"]) if e["body_id"] is not None else -1,
            "shape_id": int(e["shape_id"]) if e["shape_id"] is not None else -1,
            "link_name": str(e["link_name"]),
            "normal_force_n": float(e["normal_force_n"]),
            "impulse_ns": float(e["impulse_ns"]),
            "phase": WAYPOINT_NAMES.get(str(e["phase"]), str(e["phase"])) if full_path else str(e["phase"]),
        })
    checks["non_pad_links"] = sorted({e["link_name"] for e in events})

    step = np.arange(1, n + 1)
    run_name = Path(run_dir).resolve().name
    uid = f"n24-{run_name}-{file_sha['run.json'][:12]}"
    arm_q, arm_sha = arm_joint_columns(run_dir, run, st, step, fps)
    if arm_q is None:
        arm_q = np.full((n, 6), np.nan)
        gaps.update(NO_ARM_GAPS)
    elif frozen_row is not None and frozen_row.get("arm_plan_sha256"):
        # The frozen row hashes its arm plan file's bytes (freeze.py), the joint record its body (arm_ik.py).
        got = sha256_file(Path(run_dir) / run["arm_joints"].get("file", "arm_joints.json"))
        if got != frozen_row["arm_plan_sha256"]:
            raise CannotExport(f"the run's joint record is not the frozen arm plan of {frozen_row.get('row_id')}")
        arm_sha = got
    active = f["diag.active_records"][last]
    columns = {
        "episode_uid": [uid] * n,
        "sim_step": step,
        "sim_time_s": step / fps,
        "finite": finite,
        "robot.waypoint": waypoint,
        "robot.phase": phase,
        "robot.ee_pose_cmd": pose,
        "robot.ee_pose": pose,
        "robot.arm_q_setpoint": arm_q,
        "robot.arm_q": arm_q.copy(),
        "robot.gripper_width_cmd_m": np.repeat(raw, per // sub),
        "robot.gripper_width_setpoint_m": planned[last],
        "robot.gripper_width_m": sep[last],
        "robot.grip_contact_width_m": grip,
        "object.centroid": centroid,
        "object.bbox_min": lo,
        "object.bbox_max": hi,
        "object.n_robot_contacts": active[:, slots["robot"]].sum(axis=1).astype(np.int32),
        "force.gripper_force_mag": mag(slot_g[last][:, slots["robot"]].sum(axis=1)),
        "force.ground_force_mag": mag(slot_g[last][:, slots["support"]].sum(axis=1)),
        "force.jaw_normal_substeps_n": F.reshape(n, sub, 2),
        "force.jaw_tangential_substeps_n": T.reshape(n, sub, 2, 2),
        "contact.pad_in_contact": pic.reshape(n, sub, 2),
        "contact.non_pad": by_row,
    }
    vid = run_videos(run_dir, run)
    frames = frame_values(vid, columns, f, last, uid, fps) if vid else None

    # Footer.
    obj = st["object"]
    mesh_sha = obj["mesh_sha256"]
    mesh_id = REGISTERED_MESHES.get(mesh_sha)
    if mesh_id is None:
        raise CannotExport(f"mesh {mesh_sha[:12]} is not a registered mesh")
    if sha256_file(mesh_file) != mesh_sha:
        raise CannotExport(f"{mesh_file} is not the mesh the run used")
    # A start-state row scales the registered mesh along its axes (run.json settings.object.axis_scale).
    axis_scale = obj.get("axis_scale") or {"x": 1.0, "y": 1.0, "z": 1.0}
    if _rest_mesh_sha256(mesh_file, axis_scale) != obj["rest_mesh_sha256"]:
        raise CannotExport(f"the run's rest mesh is not the registered mesh scaled by {axis_scale}")
    start = run["start_state"]
    if start["mode"] == "restore" or start.get("saved"):
        if settled_file is None:
            raise CannotExport(f"the run used the settled-state file {start['file']}: give --settled-file")
        if Path(settled_file).name != Path(start["file"]).name:
            raise CannotExport(f"{settled_file} is not the settled-state file {start['file']} of the run")
        header = _settled_header(settled_file)
        if header["key_sha256"] != start["key_sha256"]:
            raise CannotExport(f"{settled_file} was not made under the run's settled-state key")
        # Two settles of one row share the name and the key; the measurements of the settle tell them apart.
        if header.get("meta") != start.get("meta"):
            raise CannotExport(f"{settled_file} is another settle of the row than the one the run started from")
        settled_sha = sha256_file(settled_file)
        if frozen_row is not None and settled_sha != frozen_row.get("settled_state_sha256", settled_sha):
            raise CannotExport(f"{settled_file} is not the settled state of the frozen row {frozen_row.get('row_id')}")
    else:
        settled_sha = None
        gaps["benchmark.settled_state_sha256"] = "the episode settled without saving its state"
    pol = proto["policy"]
    man = run.get("manifest")
    if pol in LEARNED_POLICIES or pol == OUTSIDE_POLICY:
        name = proto["policy_args"].get("name")
        if pol != OUTSIDE_POLICY and name not in LEARNED_POLICIES[pol]:
            raise CannotExport(f"the {pol} run names no known learned policy ({name!r})")
        if man is None:
            raise CannotExport(f"the {name} run has no run manifest to take its track and checkpoint from")
        if man["checkpoint_sha256"] != proto["policy_args"].get("checkpoint_sha256"):
            raise CannotExport(f"the run manifest's checkpoint is not the one the {name} run loaded")
        pol = name
    if pol not in POLICY_PARAMETERS and man is None:
        raise CannotExport(f"unknown runner policy {pol} and no run manifest to take its checkpoint from")
    pol_params = {k: proto["policy_args"][k] for k in POLICY_PARAMETERS.get(pol, ()) if k in proto["policy_args"]}
    task = PLAN_TASK.get(plan.name)
    if task is None:
        gaps["benchmark.task_id"] = f"the runner's plan {plan.name} follows no benchmark route"
    if man is not None:
        if man["policy"] != pol:
            raise CannotExport(f"the run manifest names policy {man['policy']}, the run ran {pol}")
        track, checkpoint = man["track"], man["checkpoint_sha256"]
    else:
        track = "touch" if pol in TOUCH_POLICIES else "standard"
        checkpoint = signature.signature({"policy": pol, "parameters": pol_params})
    given = run.get("limit")
    if given is not None:
        if given["task_id"] != task:
            raise CannotExport(f"the run gave the policy the {given['task_id']} limit on a {task} path")
        limit = {"limit_n": given["limit_n"], "limits_version": given["limits_version"],
                 "limits_sha256": given["limits_sha256"]}
    else:
        limit = dict.fromkeys(("limit_n", "limits_version", "limits_sha256"))
        gaps.update({k: v for k, v in OLD_RUN_GAPS.items() if k.startswith("benchmark.limit")})
    task_block, why_no_block = pg_t1_task_block(plan, task, fps, centroid, lo, hi) if full_path else (
        None, f"the plan {plan.name} does not fly the scene's twelve waypoints")
    res = run["result"]
    label = "success" if res.get("placed") is True else "fail" if res.get("placed") is False else "unknown"
    card = obj["card"]
    species, _, grade = card.partition("_")
    gap_keys = {k.split(".", 1)[1] for k in gaps if k.startswith("benchmark.")}
    cell, cam = st.get("cell"), run.get("cameras")

    demo = st.get("demo_start")
    named = frozen_row or (demo or {}).get("row") or {"row_id": start["row"]}
    demonstration = demo and {"seed": demo["seed"], **{k: (given or {}).get(k) for k in ("true_limit_n", "drawn_fraction")}}

    def bench(key, value):
        return None if key in gap_keys else value

    benchmark = {
        "task_id": bench("task_id", task),
        "cell": frozen_row["cell"] if frozen_row is not None else None,
        "row_id": named["row_id"],
        "track": track,
        "engine": {"newton": st["engine"]["newton"], "warp-lang": st["engine"]["warp"]},
        "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256,
        "rollout_signature": rollout_sig,
        "checkpoint_sha256": checkpoint,
        "arm_plan_sha256": arm_sha or st["arm_plan_hash"],
        "settled_state_sha256": bench("settled_state_sha256", settled_sha),
        "mesh_id": mesh_id,
        "mesh_sha256": mesh_sha,
        "axis_scale": {a: float(axis_scale[a]) for a in ("x", "y", "z")},
        "rest_mesh_sha256": obj["rest_mesh_sha256"],
        **limit,
        "substeps_per_step": sub,
        "policy_action_saturated": saturated,
        "policy_action_rate_limited": int(limited.sum()),
        "grade_guess": None,
    }
    footer = {
        "format": protocol.RECORD_FORMAT,
        "format_version": protocol.RECORD_FORMAT_VERSION,
        "dataset_name": "physgraspbench-n24-samples",
        "dataset_version": dataset_version,
        "license": protocol.RECORD_LICENSE,
        "episode_uid": uid,
        "object_type": species,
        "object_asset": mesh_id,
        "label": label,
        "n_frames": len(frames["sim_step"]) if vid else n,
        "n_steps": n,
        "n_tets": int(proto["tets"]),
        "fps": int(vid["video"]["fps"]) if vid else fps,
        "recorded_fps": fps,
        "channels": ["rgb"] if vid else ["force"],
        "cameras": list(vid["cameras"]) if vid else [],
        "image_size": {c: {"height": int(vid["video"]["image_size"]["height"]),
                           "width": int(vid["video"]["image_size"]["width"])} for c in vid["cameras"]} if vid else {},
        "segmentation_classes": None,
        "video": dict(vid["video"]["settings"]) if vid else None,
        "ffmpeg_version": vid["video"]["ffmpeg_version"] if vid else None,
        "video_sha256": dict(vid["sha256"]) if vid else None,
        "facts": {
            "material": {"species": species, "grade": grade.upper(), "card": card,
                         "card_status": proto.get("card_status")},
            "placement": {"support": cell["name"] if cell else "ground plane (runner prototype, before plate_cell_v1)",
                          "cell_pieces_sha256": cell["pieces_sha256"] if cell else None,
                          "rule": obj["placement"], "yaw_deg": obj["placement_yaw_deg"]},
            "lighting": ({"rendered": True, **{k: cam[k] for k in ("light_direction", "shadows", "textures")
                                               if k in cam}} if cam else
                         {"rendered": False, "note": "the run had no cameras"}),
            "camera": ({"rendered": True, **{k: cam[k] for k in ("sensor", "rays_per_pixel", "anti_aliasing",
                                                                 "cameras", "front_pos_m", "front_quat_xyzw",
                                                                 "front_target_m", "drawn") if k in cam}} if cam else
                       {"rendered": False, "note": "the run had no cameras"}),
        },
        "task": task_block,
        "header": None,
        "generation_provenance": {
            "runner": "C1 episode runner prototype",
            "branch": runner_branch,
            "commit": runner_commit,
            "manifest": man,
            "run": run_name,
            **({"demonstration": demonstration} if demo else {}),
            "files_sha256": file_sha,
            "runner_evaluation_signature": run["evaluation_signature"],
            "start_state": {"mode": start["mode"], "row": start["row"],
                            "file": Path(start["file"]).name if start.get("file") else None,
                            "key_sha256": start.get("key_sha256")},
            "gpu": run["device"]["gpu"],
            # How many rows shared the run's model and which of them this is (runner/together.py), and how many observations
            # the policy's network answers at once: a graphics card may round another way when one of them changes.
            "worlds": run.get("timing", {}).get("worlds", 1),
            "world": run.get("timing", {}).get("world", 0),
            "policy_batch": proto["policy_args"].get("batch"),
        },
        "export_provenance": {
            "tool": "tools/runner_to_record.py",
            "tool_sha256": sha256_file(__file__),
            "branch": EXPORT_BRANCH,
            "commit": export_commit,
            "derived": DERIVED,
            "gaps": gaps,
        },
        "source_n_frames": n,
        "source_cut_at_row": -1,
        "benchmark": benchmark,
    }

    # Numbers a reader of the record wants first (not written into the record).
    t = (np.arange(n_sub) + 1) * dt
    k_max = int(Fm.argmax())
    summary = {
        "run": run_name, "episode_uid": uid, "label": label, "task_id": task, "card": card,
        "policy": pol, "policy_parameters": pol_params, "plan": proto["arm_plan"]["name"],
        "rows": n, "substeps": n_sub,
        "F_jaw_max_n": float(Fm[k_max]), "F_jaw_max_t_s": float(t[k_max]), "F_jaw_max_phase": str(sub_phase[k_max]),
        "F_jaw_max_by_phase_n": {ph: float(Fm[sub_phase == ph].max()) for ph in names},
        "first_contact_t_s": float(t[hit[0]]) if hit.size else None,
        "grip_contact_width_m": float(sep[hit[0]]) if hit.size else None,
        "runner_result": {k: res.get(k) for k in (
            "lifted", "held_through_carry", "dropped_before_place", "placed", "carry_end_pads_in_contact",
            "object_com_rise_m", "carry_min_z_m", "carry_plate_force_max_n", "rest_min_z_m",
            "F_L_hold_mean_n", "F_R_hold_mean_n")},
        "checks": checks,
        "pg_t1_task_block": "written" if task_block is not None else why_no_block,
        "gaps": sorted(gaps),
        "video_frames": len(frames["sim_step"]) if vid else None,
        "non_finite_rows": int((~finite).sum()),
    }
    return columns, footer, gaps, summary, frames


def pg_t1_task_block(plan, task, fps, centroid, lo, hi):
    """(block, None), or (None, why) when the run cannot carry the PG-T1 task block (DERIVED["task"])."""
    decl = tasks.task(task)
    frames = [int(round(s["duration_s"] * fps)) for s in plan.segments]
    want = list(decl.scene.arm_path.frames(decl.close_frames))
    if frames != want:
        return None, f"the plan's frames per waypoint {frames} are not the {task} declaration's {want}"
    phases = [WAYPOINT_NAMES.get(s["phase"], s["phase"]) for s in plan.segments]
    if phases != list(pgb_t1.PUT_DOWN):
        return None, f"the plan's phases {phases} are not the scene's {list(pgb_t1.PUT_DOWN)}"
    if not (np.isfinite(centroid[0]).all() and np.isfinite(lo[0]).all() and np.isfinite(hi[0]).all()):
        return None, "the first row has no finite centroid and box, so the place square has no centre or size"
    carry = plan.segment_end("carry") - plan.segment_end("hold")
    half = 0.5 * (hi[0] - lo[0])
    block = {
        "layout": pgb_t1.TASK_LAYOUT,
        "source": "rollout",
        "name": decl.route,
        "phases": phases,
        "frames_per_waypoint": frames,
        "stop_reason": None,
        "criterion_id": pgb_t1.CRITERION_ID,
        "floor_arm": None,
        "judge": {**pgb_t1.JUDGE_VALUES, "approach_height_m": float(plan.segment_end("approach")[2]),
                  "place_error_tol_m": None},
        "place_target": {"x_m": float(centroid[0, 0] + carry[0]), "y_m": float(centroid[0, 1] + carry[1]),
                         "half_extent_m": float(np.hypot(half[0], half[1]) + pgb_t1.JUDGE.place_tol_m)},
        "keep_labels": None,
        "keep_requires_lift": False,
        "stages": None,
        "agreement": None,
        "place": None,
    }
    problems = pgb_t1.task_block_problems(block, fps)
    if problems:
        raise CannotExport("the PG-T1 task block is refused by pgb-t1-v1: " + "; ".join(problems))
    return block, None


def write(columns, footer, out, draft, gaps=()):
    """Write the record: through write_record when valid and without gaps; otherwise only with `draft`, as a draft."""
    import pyarrow.parquet as pq

    table = rc.build_table(columns, footer)
    problems = rc.validate_table(table, footer)
    if (problems or gaps) and not draft:
        return None, problems
    if not problems:
        return rc.write_record(out, columns, footer), problems
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        pq.write_table(table, out, write_page_checksum=True)
    except TypeError:
        pq.write_table(table, out)
    return sha256_file(out), problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--settled-file", help="the settled-state file run.json start_state names (not for a run that "
                    "settled without saving its state)")
    ap.add_argument("--mesh", required=True, help="the mesh file the run loaded")
    ap.add_argument("--runner-commit", required=True)
    ap.add_argument("--export-commit", required=True)
    ap.add_argument("--runner-branch", default="main", help="the runner's branch (generation_provenance)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-out", help="the frames file of a run with videos (required for one)")
    ap.add_argument("--frozen-dir", default="frozen", help="the frozen set a frozen-row run names (default frozen)")
    ap.add_argument("--draft", action="store_true", help="write the record even with gaps or problems")
    ap.add_argument("--report", help="write the summary, gaps and validator problems as JSON here")
    a = ap.parse_args(argv)
    try:
        columns, footer, gaps, summary, frames = build(a.run_dir, a.settled_file, a.mesh, a.runner_commit,
                                                       a.export_commit, runner_branch=a.runner_branch,
                                                       frozen_dir=a.frozen_dir)
    except CannotExport as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if (frames is None) != (a.frames_out is None):
        print("error: " + ("the run has videos: give --frames-out" if frames is not None else
                           "--frames-out given, but the run has no videos"), file=sys.stderr)
        return 2
    frame_problems, no_frames = [], None
    if summary["non_finite_rows"]:
        no_frames = "the object's state is not finite in every step, and the format has no frames of such a run"
    elif frames is not None:
        trajectory = rc.build_table(columns, footer)
        frame_problems = frames_file.validate(frames_file.build_table(frames, footer), footer, trajectory)
    # The record is the trajectory's and is scored: what the frames file lacks does not keep it back.
    sha, problems = write(columns, footer, a.out, a.draft, gaps)
    frames_sha = None
    if frames is not None and sha and not frame_problems and not no_frames:
        frames_sha = frames_file.write(a.frames_out, frames, footer, trajectory)
    summary["written"] = str(a.out) if sha else None
    summary["sha256"] = sha
    summary["validator_problems"] = [str(p) for p in problems]
    if frames is not None:
        summary["frames"] = {"written": str(a.frames_out) if frames_sha else None, "sha256": frames_sha,
                             "n_frames": len(frames["sim_step"]), "problems": frame_problems, "not_owed": no_frames}
    if a.report:
        Path(a.report).write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{a.run_dir}: {len(gaps)} gaps, {len(problems)} validator problems, "
          f"{'written ' + str(a.out) if sha else 'nothing written'}")
    if frames is not None:
        print(f"  frames: {len(frame_problems)} problems, "
              f"{'written ' + str(a.frames_out) if frames_sha else 'not written'}{': ' + no_frames if no_frames else ''}")
    for k, why in sorted(gaps.items()):
        print(f"  gap {k}: {why}")
    for prob in frame_problems:
        print(f"  frames problem: {prob}")
    return 0 if not problems and not gaps and not frame_problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
