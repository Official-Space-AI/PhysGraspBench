"""One episode: scripted arm, policy on the jaw width, kinematic pads, VBD object; records and timing.

Before the episode the object settles for 240 frames with the jaws still at the start width (not recorded),
or the settled state of its start-state row is restored from a file instead (settled.py).
The policy acts at the policy rate from the plan's policy start phase; before that the jaws hold their initial width.
A command holds until the next policy step, and the jaw goes to it at an even speed over that step, under the speed cap.
A policy that reads touch gets the interface's touch signal (touch.py), built from the true jaw force every policy step;
a demonstration records the same signal for training, though its servo does not read it.
"""

import csv
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np

from .. import frozen, meshes, protocol, signature
from ..policy import Observation
from . import arm_plan, cards, fields, gripper, manifest, n21_rows, plate_cell, robot_meshes, settled, tofu_look
from .cameras import design_to_runner
from .touch import TouchSensor

# The defaults of a run's control, and where each comes from.
CONTROL_DEFAULTS = {
    "policy_hz": (protocol.POLICY_HZ, "protocol.POLICY_HZ"),
    "jaw_speed_cap_m_per_s": (protocol.JAW_SPEED_CAP_M_PER_S, "protocol.JAW_SPEED_CAP_M_PER_S"),
    "jaw_width_range_m": ("URDF stroke", "the URDF pads open to WIDTH_OPEN_M"),
}

# Start width = min(open width, the object's width across the closing axis + 30 mm).
START_WIDTH_MARGIN_M = n21_rows.WIDTH_MARGIN_M
# The object may lag the tool by this much over the carry and still count as carried (design carry_slip_tol).
CARRY_SLIP_TOL_M = 0.02
# Rest balance tolerance: plate force within 5 % of the weight.
REST_FORCE_TOL = 0.05
# Dropped: after the lift, the centre-of-mass rise is under this for two frames in a row before the set-down
# (for the 0.17 m lift).
DROP_RISE_M = 0.12
DROP_CONFIRM_FRAMES = 2
# The arm's joint record of a full-path run (n21_rows.solve_arm's record), written beside run.json.
ARM_JOINTS_FILE = "arm_joints.json"


def placement_rotation(card, yaw_deg):
    """The card's rotation, turned by `yaw_deg` about the vertical; the card's own quaternion when the yaw is zero."""
    if not yaw_deg:
        return list(card["rot_quat_xyzw"])
    r = gripper.rot_z(np.deg2rad(float(yaw_deg))) @ gripper.matrix_from_quat(card["rot_quat_xyzw"])
    return [float(v) for v in gripper.quat_from_matrix(r)]


def start_row(s):
    """The start-state row of a run: an N21 development row, a drawn demonstration row or a frozen-set row."""
    return s.get("n21_row") or s.get("demo_row") or s.get("frozen_row")


def touch_sensor(policy, s):
    """The run's touch signal: for a policy that reads touch, and for a demonstration, which records the signal a
    touch-track policy would read so dp-touch can train on it; None otherwise."""
    if not (getattr(policy, "uses_touch", False) or "demo_row" in s):
        return None
    return TouchSensor(seed=s.get("touch_seed", 0), statistic=s.get("touch_statistic", protocol.TOUCH_STATISTIC))


def build_plan(s, grasp_p, tool0_q):
    kind = s.get("plan", "proto")
    if "frozen_row" in s:
        from .. import freeze

        row = s["frozen_row"]
        if freeze.TASK_PLANS.get(row["task"]) != kind:
            raise ValueError(f"{row['row_id']} is a {row['task']} row; its plan is {freeze.TASK_PLANS[row['task']]}")
        # The frozen plan follows the settled centre (scene.ARM_PATH); a settle job has none yet.
        return freeze.row_plan(row, centre_xy=row.get("settled_centre_xy_m"), fps=s["fps"])
    if kind == "proto":
        return arm_plan.prototype_plan(grasp_p, tool0_q, s["wait_s"], s["close_s"], s["lift_s"], s["hold_s"], s["lift_m"])
    if kind in ("touch_first", "touch_first_carry"):
        return arm_plan.touch_first_plan(grasp_p, tool0_q, s["wait_s"], carry=(kind == "touch_first_carry"),
                                         fps=s["fps"])
    if kind in ("pgt2_full", "pgt3_full"):
        kwargs = {}
        row = s.get("n21_row") or s.get("demo_row")
        if row is not None:
            pose = row["start_pose"]
            kwargs = {"start_offset_m": n21_rows.start_tool0_m(pose) - grasp_p, "start_yaw_rad": pose["yaw_offset_rad"]}
        return arm_plan.full_path_plan(grasp_p, tool0_q, task="PG-T2" if kind == "pgt2_full" else "PG-T3",
                                       fps=s["fps"], **kwargs)
    raise ValueError(f"unknown plan {kind!r}")


def arm_joints(s, row, plan):
    """The arm's joint values along a row's full path, and where they came from; (None, None) without a row.

    An N21 row reads its frozen plan (evaluation does not solve IK again). A drawn demonstration row is
    solved here, before the scene is built, so a row the arm cannot follow stops the run at no GPU cost.
    """
    if row is None or s.get("plan") not in ("pgt2_full", "pgt3_full"):
        return None, None
    task = "PG-T2" if s["plan"] == "pgt2_full" else "PG-T3"
    if "n21_row" in s:
        joints, source = n21_rows.load_arm_plan(row["row_id"], task), "frozen"
    elif "frozen_row" in s and row.get("arm_plan_file"):
        path = Path(s["frozen_dir"]) / row["arm_plan_file"]
        if frozen.file_sha256(path) != row["arm_plan_sha256"]:
            raise frozen.FrozenSetChanged(f"{row['row_id']}: {path.name} is not the frozen arm plan")
        joints, source = json.loads(path.read_text(encoding="utf-8")), "frozen"
    else:
        joints, source = n21_rows.solve_arm(plan, row["row_id"], task, fps=s["fps"]), "solved at run time"
    if joints["arm_plan_hash"] != plan.plan_hash():
        raise ValueError(f"{row['row_id']} {task}: the frozen arm plan is not this run's plan")
    return joints, source


def evaluation_settings(s, card, mesh_sha, plan, newton_version, warp_version, rot, touch_record, rest_sha=None):
    """Every setting that can change a verdict, hashed into the evaluation signature (device and paths excluded).

    Whether the settled state was computed or restored is not a setting: both give the same start state.
    """
    steps = int(s.get("solver_steps", 1))
    return {
        "engine": {"newton": newton_version, "warp": warp_version},
        "solver": {
            "name": "VBD", "iterations": s["iterations"], "fps": s["fps"], "substeps": s["substeps"],
            "friction_epsilon_m_s": s["friction_epsilon_m_s"], "fast_math": s["fast_math"],
            "rigid_compliant_alm": True, "log_barrier": False, "dat": False, "full_surface_contact": False,
            "self_contact": False, **({"solver_steps_per_frame": s["substeps"] * steps} if steps > 1 else {}),
        },
        "contact": {"ke_n_per_m": s["contact_ke"], "kd": s["contact_kd"], "mu": card["mu"],
                    "soft_contact_gap_m": s["soft_contact_gap_m"], "on": "model and every shape"},
        "gripper": {"model": "kinematic_pads_and_links_2f140_urdf_chain",
                    "constants_sha256": gripper.constants_record()["sha256"],
                    "link_mesh_sha256": {k: v for k, v in sorted(robot_meshes.MESH_SHA256.items())
                                         if k.startswith("robotiq_2f140/")},
                    "jaw_speed_cap_m_per_s": s["jaw_speed_cap_m_per_s"],
                    "width_range_m": [max(0.0, gripper.WIDTH_CLOSED_M), gripper.WIDTH_OPEN_M],
                    "initial_width_m": s["initial_width_m"], "pad_clearance_m": s["pad_clearance_m"]},
        "control": {"policy_hz": s["policy_hz"], "hold": gripper.JAW_MOTIONS[s.get("jaw_motion", "even")],
                    "touch": touch_record},
        "settle": {"frames": int(s["settle_frames"]), "arm": "grasp pose", "jaw": "start width, still"},
        "cell": plate_cell.record(),
        "arm_plan_hash": plan.plan_hash(),
        "object": {"card": card["name"], "card_sha256": card["sha256"], "mesh_sha256": mesh_sha,
                   "rest_mesh_sha256": rest_sha,
                   "E_pa": card["E_pa"], "nu": card["nu"], "density_kg_m3": card["density_kg_m3"],
                   "k_damp": card["k_damp"], "particle_radius_m": card["particle_radius_m"],
                   "rot_quat_xyzw": [float(v) for v in rot], "placement_yaw_deg": float(s.get("yaw_deg") or 0.0),
                   "placement": "centred on the grasp axis, resting on the plate"},
        "fields": {"pad_threshold_n": s["pad_threshold_n"], "closing_axis": "inner face normal of each pad (D1)",
                   "compressive_part": "clamp the net force (D2 option 1)"},
    }


def restore_key_basis(s, settings):
    """The settings a start state was saved under: an E4 replay (replay.py) restores its record's frozen state under
    the record's iterations and contact ke, which its variant changes for the episode only."""
    rep = s.get("replay")
    if not rep:
        return settings
    nominal = rep["nominal"]
    return {**settings, "solver": {**settings["solver"], "iterations": nominal["iterations"]},
            "contact": {**settings["contact"], "ke_n_per_m": nominal["contact_ke_n_per_m"]}}


def _settle_measurements(stepper, n_settle, dt, weight, wall_s):
    """Rest balance and stillness over the last 0.1 s of the settle (the settle gate)."""
    # The window is 0.1 s, or the whole settle when a short test settle is shorter.
    w = max(1, min(int(round(0.1 / dt)), n_settle - 1))
    a, b = n_settle - w, n_settle
    support = [i for i, kind in enumerate(stepper.slot_kind) if kind == "support"]
    plate = stepper.slot_normal(a, b)[:, support].sum(axis=1)
    com = stepper.rec_com[a - 1:b].numpy().astype(np.float64)
    min_z = float(stepper.rec_min_z[b - 1:b].numpy()[0])
    speed = float(np.linalg.norm(com[-1] - com[0]) / (w * dt))
    ratio = float(plate.mean() / weight)
    return {
        "frames_substeps": int(n_settle), "wall_s": wall_s,
        "plate_normal_force_mean_last_0p1s_n": float(plate.mean()),
        "plate_normal_force_min_max_last_0p1s_n": [float(plate.min()), float(plate.max())],
        "weight_n": weight, "plate_over_weight_last_0p1s": ratio,
        "com_speed_last_0p1s_mm_s": speed * 1e3, "com_m": com[-1].tolist(), "min_z_m": min_z,
        "gate": {"support_force_within_5pct": bool(abs(ratio - 1.0) <= REST_FORCE_TOL),
                 "com_speed_below_1mm_s": bool(speed < 1e-3)},
    }


def start_state(s, scene, stepper, settings, tool0_p, tool0_q, kin0, n_settle, dt):
    """Settle the object, or restore its settled state; returns what was done and the settle's measurements.

    Modes: `settle` always settles (and saves the state if the row has no file yet, else compares with the file),
    `restore` needs the file, `auto` restores when the file exists and settles otherwise.
    """
    import warp as wp

    row = s.get("start_row") or "proto"
    key = settled.key_settings(row, settings, s["settle_frames"], tool0_p, tool0_q)
    path = settled.path_for(s["settled_dir"], row, key) if s.get("settled_dir") else None
    if "frozen_row" in s:
        from .. import freeze

        # A frozen-set row keys its settle on its settle job: the grasp setting stays out, since the pads stand
        # at S, far from the object, during the settle (freeze.py). One file per job, under a fixed name.
        frow = s["frozen_row"]
        job = freeze.settle_job(frow)
        row = job["settle_id"]
        # S enters through the job's start_pose: the tool0 floats computed through the grasp pose differ in the last
        # bits between grasp settings, while the pads stand far from the object.
        key = {**key, "row": row, "object": {**key["object"], "row_sha256": signature.signature(job)},
               "gripper": {**key["gripper"], "pad_clearance_m": None},
               "settle": {"frames": key["settle"]["frames"], "arm": "start pose S of the settle job",
                          "jaw": key["settle"]["jaw"]}}
        if s.get("settle_only"):
            path = Path(s["settled_dir"]) / f"{row}.npz"
        else:
            path = Path(s["frozen_dir"]) / frow["settled_state_file"]
            if s.get("start_state") != "restore":
                raise ValueError("a frozen-set row restores its frozen settled state (--start-state restore)")
            if frozen.file_sha256(path) != frow["settled_state_sha256"]:
                raise frozen.FrozenSetChanged(f"{frow['row_id']}: {path.name} is not the frozen settled state")
    mode = s.get("start_state") or "settle"
    info = {"mode_requested": mode, "row": row, "file": str(path) if path else None,
            "key_sha256": signature.signature(key)}
    if mode == "auto":
        mode = "restore" if path is not None and path.exists() else "settle"
    info["mode"] = mode
    weight = scene.object_mass_kg * 9.81
    if mode == "restore":
        if path is None or not path.exists():
            raise FileNotFoundError(f"no settled state for row {row} ({path})")
        header, arrays = settled.load(path, key)
        info["key_sha256"] = header["key_sha256"]
        info["restored_arrays"] = scene.restore(arrays)
        stepper.set_counter(n_settle)
        info["meta"] = header["meta"]
        return info
    if mode != "settle":
        raise ValueError(f"unknown start-state mode {mode!r}")
    t0 = time.perf_counter()
    rows = np.zeros((n_settle, len(kin0), 7))
    for j, (pp, qq) in enumerate(kin0):
        rows[:, j, :3], rows[:, j, 3:] = pp, qq
    stepper.upload(0, rows)
    stepper.run(n_settle)
    wp.synchronize_device(scene.model.device)
    info["meta"] = _settle_measurements(stepper, n_settle, dt, weight, time.perf_counter() - t0)
    print(f"[settle] {n_settle} substeps in {info['meta']['wall_s']:.1f} s, plate/weight "
          f"{info['meta']['plate_over_weight_last_0p1s']:.5f}, com speed {info['meta']['com_speed_last_0p1s_mm_s']:.4f} mm/s",
          flush=True)
    if path is not None:
        saved = False
        if not path.exists():
            try:
                settled.save(path, scene, key, info["meta"])
                saved = True
            except FileExistsError:
                saved = False
        info["saved"] = saved
        if not saved:
            # Another run made this row's file: compare this settle with it (a repeatability check).
            _, arrays = settled.load(path, key)
            info["compare_to_saved_max_abs"] = settled.max_differences(settled.capture(scene), arrays)
    return info


def _kabsch(a, b, w):
    """Rotation r with b ~ r a about the weighted centres (a, b: [n, 3])."""
    ca, cb = np.average(a, axis=0, weights=w), np.average(b, axis=0, weights=w)
    h = ((a - ca) * w[:, None]).T @ (b - cb)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def settle_result(s, scene, start, out, rot, wall_s):
    """Stage 2 of freezing: the settled state of one settle job, its gate and the settled pose; written to settle.json.

    Poses are in the runner frame: [x, y, z, qx, qy, qz, qw], the position being the centre of mass. The settled
    centre the arm plan follows is the centre of the settled particles' box in x and y (sim.object_placement puts
    that box centre on the pick point before the settle).
    """
    w = scene.model.particle_mass.numpy().astype(np.float64)
    q0 = scene.model.particle_q.numpy().astype(np.float64)
    q1 = scene.state0.particle_q.numpy().astype(np.float64)
    r_settle = _kabsch(q0, q1, w)
    r0 = gripper.matrix_from_quat(rot)
    lo, hi = q1.min(axis=0), q1.max(axis=0)
    meta = start["meta"]
    path = Path(start["file"])
    res = {
        "schema": "b7-settle-result-v1",
        "settle_id": start["row"],
        "job": s["settle_job"],
        "card_sha256": cards.load_card(s["card"])["sha256"],
        "gate": meta["gate"],
        "passed": bool(all(meta["gate"].values())),
        "measurements": meta,
        "nominal_pose": [*np.average(q0, axis=0, weights=w).tolist(), *[float(v) for v in rot]],
        "settled_pose": [*np.average(q1, axis=0, weights=w).tolist(),
                         *gripper.quat_from_matrix(r_settle @ r0).tolist()],
        "settle_rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(r_settle) - 1.0) / 2.0, -1.0, 1.0)))),
        "settled_centre_xy_m": (0.5 * (lo[:2] + hi[:2])).tolist(),
        "settled_box_m": [lo.tolist(), hi.tolist()],
        "state_file": path.name,
        "state_sha256": frozen.file_sha256(path),
        "key_sha256": start["key_sha256"],
        "saved": start.get("saved"),
        "compare_to_saved_max_abs": start.get("compare_to_saved_max_abs"),
        "wall_s": wall_s,
    }
    (out / "settle.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    print("SETTLE", json.dumps({k: res[k] for k in ("settle_id", "passed", "settled_centre_xy_m",
                                                     "settle_rotation_deg", "wall_s")}, default=float), flush=True)
    return res


def dropped_before(com_z, k_from, k_to, substeps_per_frame):
    """True when the centre-of-mass rise is under DROP_RISE_M at the end of two frames in a row in [k_from, k_to]."""
    ends = np.arange(substeps_per_frame - 1, len(com_z), substeps_per_frame)
    ends = ends[(ends >= k_from) & (ends <= k_to)]
    low = (com_z[ends] - com_z[0]) < DROP_RISE_M
    run = np.convolve(low.astype(int), np.ones(DROP_CONFIRM_FRAMES, dtype=int), mode="valid")
    return bool((run >= DROP_CONFIRM_FRAMES).any())


def outcome(plan, phase, F, pic, rec, support_n, width_actual, dt, sub_per_policy, threshold_n, weight,
            substeps_per_frame=10):
    """Result numbers of one episode from its per-substep records (episode substeps only).

    `support_n` is the normal force of the cell's contact groups (plate, table, photo box floor) per substep.
    """
    ph = np.asarray(phase)
    n = len(ph)
    com, min_z = rec["com"], rec["min_z"]
    Fm = F.max(axis=1)
    r = {"weight_n": weight}
    hit = np.nonzero(Fm > threshold_n)[0]
    k1 = int(hit[0]) if hit.size else None
    r["first_contact_s"] = float((k1 + 1) * dt) if k1 is not None else None
    r["first_contact_width_m"] = float(width_actual[k1]) if k1 is not None else None
    r["first_contact_substep_F_n"] = F[k1].tolist() if k1 is not None else None
    r["first_contact_next_substep_F_n"] = F[k1 + 1].tolist() if k1 is not None and k1 + 1 < n else None
    r["F_jaw_max_n"] = float(Fm.max())
    r["F_jaw_max_s"] = float((int(Fm.argmax()) + 1) * dt)
    keep = np.ones(n, dtype=bool)
    if k1 is not None:
        keep[k1] = False
    r["F_jaw_max_excl_first_contact_substep_n"] = float(Fm[keep].max()) if keep.any() else 0.0
    r["F_jaw_max_excl_first_contact_substep_s"] = float((int(np.nonzero(keep)[0][Fm[keep].argmax()]) + 1) * dt)
    Fw = F[: (n // sub_per_policy) * sub_per_policy].reshape(-1, sub_per_policy, 2).mean(axis=1)
    r["F_interval_mean_max_n"] = float(Fw.max())
    wait = ph == "wait"
    r["plate_over_weight_wait"] = float(support_n[wait].mean() / weight) if wait.any() else None

    # Lift and hold, read at the end of the hold.
    hold = np.nonzero(ph == "hold")[0]
    lift_m = float(plan.tool0_at(plan.phase_start_s("hold"))[0][2] - plan.grasp_p[2])
    r["lift_m"] = lift_m
    if hold.size:
        kh = int(hold[-1])
        last = slice(max(0, kh + 1 - int(round(0.1 / dt))), kh + 1)
        r["object_min_z_end_of_hold_m"] = float(min_z[kh])
        r["object_com_rise_m"] = float(com[kh, 2] - com[0, 2])
        r["plate_normal_force_last_0p1s_of_hold_max_n"] = float(support_n[last].max())
        r["lifted"] = bool(kh == n - 1 or ph[kh + 1] != "hold") and bool(
            min_z[kh] > 0.5 * lift_m and support_n[last].max() == 0.0)
        ends = [int(p * sub_per_policy + sub_per_policy - 1) for p in range(n // sub_per_policy)
                if ph[p * sub_per_policy] == "hold"]
        r["F_L_hold_mean_n"] = float(F[ends, 0].mean())
        r["F_R_hold_mean_n"] = float(F[ends, 1].mean())
        r["F_hold_substep_mean_n"] = F[hold].mean(axis=0).tolist()
        r["F_hold_end_n"] = F[kh].tolist()
    else:
        r["lifted"] = False
        r["F_L_hold_mean_n"] = r["F_R_hold_mean_n"] = None

    # Carry and set-down, when the plan has them.
    if (ph == "carry").any():
        car = np.nonzero(ph == "carry")[0]
        kc0, kc1 = int(car[0]), int(car[-1])
        tool_disp = float(plan.tool0_at((kc1 + 1) * dt)[0][1] - plan.tool0_at(kc0 * dt)[0][1])
        obj_disp = float(com[kc1, 1] - com[kc0 - 1, 1])
        air = slice(int(hold[0]), kc1 + 1)
        r["carry_tool_disp_m"] = tool_disp
        r["carry_object_disp_m"] = obj_disp
        r["carry_min_z_m"] = float(min_z[air].min())
        r["carry_plate_force_max_n"] = float(support_n[air].max())
        r["F_carry_max_n"] = float(F[car].max())
        r["F_carry_min_n"] = F[car].min(axis=0).tolist()
        r["carry_end_pads_in_contact"] = pic[kc1].tolist()
        r["dropped_before_place"] = dropped_before(com[:, 2], int(hold[0]), kc1, substeps_per_frame)
        # Held: lifted, both pads still loaded at the end of the carry, not dropped, and moved with the tool.
        r["held_through_carry"] = bool(r["lifted"] and bool(pic[kc1].all()) and not r["dropped_before_place"]
                                       and support_n[air].max() == 0.0 and abs(obj_disp - tool_disp) <= CARRY_SLIP_TOL_M)
        place = np.nonzero(ph == "place")[0]
        kp = int(place[-1])
        r["place_end_min_z_m"] = float(min_z[kp])
        r["place_end_object_disp_m"] = float(com[kp, 1] - com[0, 1])
        r["place_end_F_n"] = F[kp].tolist()
        rest = np.nonzero(ph == "rest")[0]
        if rest.size:
            a, b = int(rest[0]), int(rest[-1])
            r["rest_plate_over_weight"] = float(support_n[rest].mean() / weight)
            r["rest_com_speed_mm_s"] = float(np.linalg.norm(com[b] - com[a]) / max((b - a) * dt, dt) * 1e3)
            r["rest_object_disp_m"] = float(com[b, 1] - com[0, 1])
            r["rest_min_z_m"] = float(min_z[b])
            r["rest_pad_contact"] = bool(pic[rest].any())
            r["placed"] = bool(r["held_through_carry"] and abs(r["rest_object_disp_m"] - tool_disp) <= CARRY_SLIP_TOL_M
                               and abs(r["rest_plate_over_weight"] - 1.0) <= REST_FORCE_TOL and not r["rest_pad_contact"])
    return r


def chunk_commands(width, execute):
    """The commands of one policy answer the runner will run: a single width, or the first `execute` of a chunk."""
    if np.ndim(width) == 0:
        return [float(width)]
    widths = [float(v) for v in np.asarray(width, dtype=np.float64).ravel()]
    if not 1 <= len(widths) <= protocol.CHUNK_PREDICT_MAX:
        raise ValueError(f"a chunk has 1 to {protocol.CHUNK_PREDICT_MAX} commands, got {len(widths)}")
    if len(widths) < execute:
        raise ValueError(f"the manifest runs {execute} commands per chunk, the policy gave {len(widths)}")
    return widths[:execute]


class PolicyError(RuntimeError):
    """The policy raised or gave no usable command: its own failure, so the row counts as one."""


def out_of_memory(exc) -> bool:
    """Whether an error of the policy is the machine's failure, so that the row has to run again."""
    return isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError"


def jaw_commands(action, execute):
    """The widths the runner will run of an Action."""
    return chunk_commands(action.jaw_width_m, execute)


def next_commands(policy, obs, last, execute, read=jaw_commands):
    """(commands, asked): the policy's next commands, or the last one again when the touch signal is not finite. A generator, as
    `episode` is: it yields the Ask and gets the answer, or the exception that the policy raised. `read(answer, execute)` takes the
    commands from the answer and raises when it holds none.

    The simulation has blown up then. A policy without touch does not notice and runs to the end, so one with touch does,
    too, and the scorer finds the row non-finite for both.
    """
    if obs.touch is not None and not np.isfinite(obs.touch).all():
        return [last], False
    try:
        commands = read((yield Ask("act", policy.act, (obs,))), execute)
    except Exception as exc:
        if out_of_memory(exc):
            raise   # the machine's failure
        raise PolicyError(f"{type(policy).__name__} at t = {obs.t_s:.3f} s: {type(exc).__name__}: {exc}") from exc
    if not np.isfinite(commands).all():
        raise PolicyError(f"{type(policy).__name__} gave a command that is not finite at t = {obs.t_s:.3f} s")
    return commands, True


def policy_args(policy):
    """What run.json keeps of the policy: its record() when it has one (a learned policy holds a model that JSON cannot
    write), else its attributes."""
    record = getattr(policy, "record", None)
    return record() if callable(record) else getattr(policy, "__dict__", {})


def _memory_record(device):
    """Device memory seen from this process: Warp's pool high-water mark and the device's free memory now."""
    import warp as wp

    d = wp.get_device(device)
    rec = {"pid": os.getpid()}
    for name in ("get_mempool_used_mem_current", "get_mempool_used_mem_high"):
        fn = getattr(wp, name, None)
        if fn is not None and d.is_cuda:
            try:
                rec[name.replace("get_", "") + "_bytes"] = int(fn(d))
            except Exception as exc:  # recorded, not fatal
                rec[name + "_error"] = str(exc)
    if d.is_cuda:
        rec["device_free_bytes"] = int(d.free_memory)
        rec["device_total_bytes"] = int(d.total_memory)
    return rec


class StageClock:
    """Wall time of the episode loop by stage: `mark` gives the time since the last mark to the stage it names."""

    def __init__(self):
        self.seconds = {}
        self.start()

    def start(self):
        self._last = time.perf_counter()

    def mark(self, stage):
        now = time.perf_counter()
        self.seconds[stage] = self.seconds.get(stage, 0.0) + now - self._last
        self._last = now


class Ask(NamedTuple):
    """Work of an episode that touches the model: `do(*args)`, or the same for every episode in the model at once (together.py)."""

    what: str
    do: Callable
    args: tuple = ()
    kwargs: dict[str, Any] = {}


def run_episode(s, policy, out_dir):
    """Run one episode with settings `s` and write steps.csv, fields.npz, non_pad.json and run.json into `out_dir`."""
    return answered(episode(s, policy, out_dir))


def answered(steps):
    """What a generator of Asks returns, each answered by itself."""
    answer = None
    while True:
        try:
            ask = steps.throw(answer) if isinstance(answer, Exception) else steps.send(answer)
        except StopIteration as end:
            return end.value
        try:
            answer = ask.do(*ask.args, **ask.kwargs)
        except Exception as exc:
            answer = exc    # the generator says what it means


def episode(s, policy, out_dir, clock=None, beside=None):
    """`run_episode` as a generator: it yields an Ask, gets the answer and returns the run. Episodes in one model share
    `clock`, and `beside` says how many they are and which one this is."""
    import warp as wp

    import newton

    from . import sim

    if "n21" in s and (newton.__version__, wp.__version__) != (protocol.NEWTON_VERSION, protocol.WARP_VERSION):
        raise ValueError("N21 requires the protocol versions of Newton and Warp")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    if s.get("device"):
        wp.set_device(s["device"])
    card = cards.load_card(s["card"])
    verts, tets, mesh_sha = cards.load_mesh(s["mesh"], card["mesh_sha256"])
    row = start_row(s)
    if row is not None:
        asset = meshes.load(row["mesh_id"])
        if asset.sha256 != mesh_sha or mesh_sha != row["mesh_sha256"]:
            raise cards.MeshMismatch(f"start row {row['row_id']} requires the registered tofu mesh")
        verts = meshes.rest_mesh(asset, row["axis_scale"])
        card["E_pa"] *= row["E_scale"]
        s["object_xy_m"] = design_to_runner((*row["pick_xy_jitter_m"], 0.0))[:2].tolist()
    rest_sha = cards.rest_mesh_sha256(verts, tets)
    if row is not None and rest_sha != row["rest_mesh_sha256"]:
        raise ValueError(f"{row['row_id']}: scaled rest mesh hash changed")
    dt = 1.0 / (s["fps"] * s["substeps"])
    s["dt_s"] = dt
    sub_per_policy = int(round(s["fps"] * s["substeps"] / s["policy_hz"]))
    if sub_per_policy * s["policy_hz"] != s["fps"] * s["substeps"] or sub_per_policy % 2:
        raise ValueError("the policy period must be an even number of substeps")
    n_settle = int(s["settle_frames"]) * int(s["substeps"])
    if n_settle % 2:
        raise ValueError("the settle must be an even number of substeps")

    # Grasp pose: tool0 above the object, approach axis down, closing axis along world y (the object's y extent).
    rot = placement_rotation(card, s.get("yaw_deg"))
    _, extent = sim.object_placement(verts, rot, card["particle_radius_m"])
    width_across = row["width_across_m"] if row is not None else float(extent[1])
    if s.get("initial_width_m") is None:
        s["initial_width_m"] = min(gripper.WIDTH_OPEN_M, width_across + START_WIDTH_MARGIN_M)
    tool0_q = gripper.quat_from_matrix(gripper.rot_x(np.pi))
    reach = gripper.pad_reach_below_tool0(width_across)
    grasp_p = np.array([0.0, 0.0, s["pad_clearance_m"] + reach])
    if row is not None:
        grasp_p[:2] = s["object_xy_m"]
        grasp_p[0] -= row["lateral_offset_m"]  # design +y along the pad width maps to runner -x
    plan = build_plan(s, grasp_p, tool0_q)
    joints, joints_source = arm_joints(s, row, plan)
    n_policy = int(np.floor(plan.duration_s * s["policy_hz"] + 1e-9))
    if s.get("max_sim_s"):
        n_policy = min(n_policy, int(np.floor(s["max_sim_s"] * s["policy_hz"] + 1e-9)))
    n_sub = n_policy * sub_per_policy

    if "manifest" not in s:
        raise ValueError("a run needs its run manifest; run_episode.py writes one for its policies")
    man = manifest.check(s["manifest"])
    manifest.write(out, man)
    if man["track"] != manifest.track_of(policy):
        raise ValueError(f"the manifest says track {man['track']}, the policy reads the {manifest.track_of(policy)} inputs")
    chunk_execute = man["chunk"]["execute"]
    given = s.get("limit")
    policy.reset()
    if getattr(policy, "open_phase", None):
        policy.open_at_s = plan.phase_start_s(policy.open_phase)
        if policy.open_width_m is None:
            policy.open_width_m = float(s["initial_width_m"])
    if getattr(policy, "ease_phase", None):
        policy.ease_at_s = plan.phase_start_s(policy.ease_phase)
    touch = touch_sensor(policy, s)

    limiter = gripper.JawRateLimiter(s["initial_width_m"], s["jaw_speed_cap_m_per_s"], dt)
    even = s.get("jaw_motion", "even") == "even"  # else the whole way at the speed cap, for comparisons
    p0, q0 = plan.tool0_at(0.0)
    kin0 = gripper.kinematic_world_poses(p0, q0, s["initial_width_m"])
    scene = yield Ask("scene", sim.Scene, (s, card, verts, tets, kin0, rot, None if joints is None else joints["q_rad"][0]))

    def arm_q_at(t):
        """Joint values of the frozen plan at time t (its frames are at the plan's fps), or None without a plan."""
        if joints is None:
            return None
        q = joints["q_rad"]
        return np.asarray(q[min(len(q) - 1, int(round(t * joints["fps"])))], dtype=float)
    stepper = yield Ask("stepper", sim.Stepper, (scene, n_settle + n_sub, s["use_graph"]))
    device_name = str(scene.model.device)
    gpu_name = wp.get_device(scene.model.device).name

    settings = evaluation_settings(s, card, mesh_sha, plan, newton.__version__, wp.__version__, rot,
                                   touch.record() if touch else None, rest_sha)
    # What the run gives the policy and how it asks: part of the rollout, so part of the signature.
    settings["run"] = {"manifest_sha256": signature.signature(man), "track": man["track"],
                       "reads_limit": man["reads_limit"], "chunk": man["chunk"], "limit": given}
    if joints is not None:
        # The joint values only draw the arm, but the drawing is what a vision policy reads.
        settings["arm_joints_sha256"] = joints["arm_plan_sha256"]
        settings["arm_drawn"] = list(sim.ARM_LINKS)
    # Of a run without cameras too, so that its settings are the release's.
    settings["look"] = tofu_look.declared()
    if "n21" in s:
        settings["n21"] = s["n21"]
    if "n21_row" in s:
        settings["n21_start"] = {"set_sha256": s["n21_set_sha256"], "row": row}
    elif "demo_row" in s:
        settings["demo_start"] = {"seed": row["seed"], "row": row}
    elif "frozen_row" in s and not s.get("settle_only"):
        settings["frozen_start"] = {"set_sha256": s["frozen_set_sha256"], "row": row}
    if row is not None:
        settings["object"].update(row_sha256=signature.signature(row), axis_scale=row["axis_scale"],
                                  E_scale=row["E_scale"], placement_xy_m=s["object_xy_m"],
                                  placement="row pick point, resting on the plate")
        settings["settle"]["arm"] = "row start TCP"
    if s.get("replay"):
        # An E4 replay is not an evaluation run, even unperturbed, so its signature is never the record's.
        settings["replay"] = {k: s["replay"][k] for k in ("variant", "contact_ke_factor", "iteration_factor",
                                                           "source_evaluation_signature")}
    sig = signature.signature(settings)
    print(f"[run] {card['name']} E {card['E_pa']:.0f} Pa iterations {s['iterations']} device {device_name} ({gpu_name}) "
          f"graph {stepper.graph is not None} capture {stepper.capture_s:.1f} s, settle {n_settle} substeps, "
          f"{n_policy} policy steps, {n_sub} substeps, width across {width_across * 1e3:.2f} mm, "
          f"start width {s['initial_width_m'] * 1e3:.2f} mm", flush=True)
    start = start_state(s, scene, stepper, restore_key_basis(s, settings), p0, q0, kin0, n_settle, dt)
    print(f"[run] start state: {start['mode']} ({start['file']})", flush=True)
    if s.get("settle_only"):
        return settle_result(s, scene, start, out, rot, time.perf_counter() - t_start)

    # Cameras (N9 timing): both rendered at every policy step, from the state at the start of the step.
    rig, cam = None, None
    if s.get("cameras"):
        from . import tofu_cameras

        t0c = time.perf_counter()
        rig = yield Ask("rig", tofu_cameras.episode_cameras, (
            verts, tets, scene, (0.0, 0.0) if row else tuple(grasp_p[:2]), float(s.get("carry_m", 0.10)), s.get("cam_spp", 9),
            s.get("cam_shadows", True), row))
        build_c = time.perf_counter() - t0c
        wp.synchronize_device(scene.model.device)
        t0c = time.perf_counter()
        yield Ask("render", rig.render, (scene.state0, *plan.tool0_at(0.0)), {"arm_q": arm_q_at(0.0)})  # first render: builds the kernels
        rig.render_gpu_ms = []
        cam = {**rig.record(), "rig_build_s": build_c, "first_render_s": time.perf_counter() - t0c,
               "png_write_s": 0.0, "frames_saved": []}
        (out / "frames").mkdir(exist_ok=True)
        print(f"[run] cameras: {rig.spp} rays per pixel, shadows {rig.shadows}, rig {build_c:.1f} s, "
              f"first render {cam['first_render_s']:.1f} s", flush=True)
    save_steps = set(int(v) for v in (s.get("cam_save_steps") or []))
    videos = None
    if s.get("record_video"):
        if rig is None:
            raise ValueError("--record-video needs --cameras")
        if sub_per_policy % int(s["substeps"]):
            raise ValueError("a video frame must fall on a recorded step: the policy period is not whole frames")
        from . import video

        videos = video.EpisodeVideos(out / "videos", [spec["name"] for spec in rig.specs],
                                     (rig.specs[0]["height"], rig.specs[0]["width"]), s["policy_hz"])
    step_images = None
    if s.get("save_images"):
        if rig is None:
            raise ValueError("--save-images needs --cameras")
        from . import video

        step_images = video.StepImages(out / video.IMAGES_DIR, [spec["name"] for spec in rig.specs], n_policy,
                                       (rig.specs[0]["height"], rig.specs[0]["width"]))

    # Concurrent episodes on one GPU (N9 packing): every process waits here until all have built their scene,
    # so the timed loops overlap.
    barrier = None
    if s.get("barrier_dir"):
        bdir = Path(s["barrier_dir"])
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / f"{platform.node()}_{os.getpid()}").touch()
        t0b = time.perf_counter()
        while len(list(bdir.iterdir())) < int(s["barrier_n"]):
            if time.perf_counter() - t0b > 1800.0:
                raise TimeoutError(f"barrier {bdir}: {len(list(bdir.iterdir()))} of {s['barrier_n']} after 1800 s")
            time.sleep(0.2)
        barrier = {"dir": str(bdir), "n": int(s["barrier_n"]), "wait_s": time.perf_counter() - t0b}

    snaps = None
    if s.get("save_render"):
        from . import render_file

        snaps = render_file.Snapshots(verts, tets, sim.ARM_LINKS if joints is not None else ())

    def snapshot(t):
        """The state now, at time t, for a renderer (waits for the GPU)."""
        q = arm_q_at(t)
        snaps.add(t, scene.particles(), gripper.kinematic_world_poses(*plan.tool0_at(t), limiter.width_m),
                  None if q is None else sim.arm_body_poses(q), limiter.width_m)

    n0 = n_settle
    queued = []          # commands of the current chunk still to run, one per policy step
    true_windows = []    # privileged track: per-jaw median of the true force of each finished interval
    width_cmd = np.zeros(n_sub)
    width_plan = np.zeros(n_sub)
    touch_obs = np.full((n_policy, 2), np.nan)
    chunk_starts = []
    phase = []
    steps = []
    command = asked = s["initial_width_m"]    # the policy's command after and before the stroke clip
    t_loop = time.perf_counter()
    t_loop_unix = time.time()
    cpu_loop = time.process_time()
    clock = clock or StageClock()
    clock.start()
    for p in range(n_policy):
        k0 = p * sub_per_policy
        t0 = k0 * dt
        saturated = False
        images = {}
        if snaps is not None:
            snapshot(t0)
        if rig is not None:
            wp.synchronize_device(scene.model.device)  # the render waits for the physics in any case
            clock.mark("physics")
            images = yield Ask("render", rig.render, (scene.state0, *plan.tool0_at(t0)), {"step": p, "arm_q": arm_q_at(t0)})
            clock.mark("cameras")
            # Format 2.0 publishes frames from the first positive step on its grid, so the start state (step 0)
            # is the policy's first image but not a video frame; the end state is rendered once after the loop.
            if videos is not None and p > 0:
                videos.write(images, k0 // int(s["substeps"]), rig.matrices(*plan.tool0_at(t0)))
            if step_images is not None:
                step_images.write(p, images)
            if p in save_steps:
                t0p = time.perf_counter()
                for name, img in images.items():
                    fn = f"{name.replace('.', '_')}_step{p:04d}_t{t0:06.3f}s_{plan.phase_at(t0)}.png"
                    (out / "frames" / fn).write_bytes(cameras.png_bytes(img))
                    cam["frames_saved"].append(fn)
                cam["png_write_s"] += time.perf_counter() - t0p
            clock.mark("save_images")
        if t0 >= plan.policy_start_s - 1e-12:
            tv = None
            if touch is not None:
                # Read the finished intervals the delayed signal needs (this waits for the GPU).
                while len(touch.windows) < touch.windows_needed(p):
                    a = n0 + len(touch.windows) * sub_per_policy
                    g, pose = stepper.window(a, a + sub_per_policy)
                    touch.push(fields.jaw_fields(g, pose, gripper.FACE_OFFSET_LOCAL, gripper.FACE_NORMAL_LOCAL, gripper.APPROACH_AXIS_LOCAL,
                                                 gripper.WIDTH_AXIS_LOCAL)["force.jaw_normal_substeps_n"])
                tv = touch.observe(p)
                touch_obs[p] = tv
                clock.mark("touch" if rig is not None else "physics")  # without cameras this is the wait
            if not queued:
                priv = None
                if man["track"] == "privileged":
                    # The true force of the freshest finished interval, no noise and no delay.
                    while len(true_windows) < p:
                        a = n0 + len(true_windows) * sub_per_policy
                        g, pose = stepper.window(a, a + sub_per_policy)
                        Fw = fields.jaw_fields(g, pose, gripper.FACE_OFFSET_LOCAL, gripper.FACE_NORMAL_LOCAL,
                                               gripper.APPROACH_AXIS_LOCAL, gripper.WIDTH_AXIS_LOCAL)
                        true_windows.append(np.median(Fw["force.jaw_normal_substeps_n"], axis=0))
                    priv = {"force.jaw_normal_n": true_windows[p - 1] if p else np.zeros(2)}
                    if given is not None and "grade_index" in given:  # a PG-T3 demonstration: the true grade
                        priv["object.grade_index"] = given["grade_index"]
                obs = Observation(t_s=t0, jaw_width_m=limiter.width_m, images=images, touch=tv,
                                  limit_n=None if given is None else given["limit_n"], privileged=priv)
                clock.mark("motion")
                queued, was_asked = yield from next_commands(policy, obs, asked, chunk_execute)
                clock.mark("policy")
                if was_asked:
                    chunk_starts.append(p)
            asked = float(queued.pop(0))
            command, saturated = gripper.clip_command(asked)
        tool0, widths, rate_limited = [], [], False
        for i in range(sub_per_policy):
            k = k0 + i
            w, lim = limiter.step(command, sub_per_policy - i if even else 1)
            rate_limited |= lim
            tool0.append(plan.tool0_at((k + 1) * dt))
            widths.append(w)
            width_cmd[k], width_plan[k] = command, w
            phase.append(plan.phase_at(k * dt))
        rows = gripper.kinematic_path(*zip(*tool0), widths)
        clock.mark("motion")
        stepper.upload(n0 + k0, rows)
        yield Ask("run", stepper.run, (sub_per_policy,))
        clock.mark("physics")
        steps.append({"step": p, "t_s": (k0 + sub_per_policy) * dt, "phase": phase[k0],
                      "width_cmd_m": command, "width_cmd_raw_m": asked, "policy_action_saturated": saturated,
                      "policy_action_rate_limited": rate_limited,
                      "tool0_z_m": float(plan.tool0_at((k0 + sub_per_policy) * dt)[0][2]),
                      "touch_obs_L_n": float(touch_obs[p, 0]), "touch_obs_R_n": float(touch_obs[p, 1])})
        if s.get("print_every_steps") and (p + 1) % s["print_every_steps"] == 0:
            wp.synchronize_device(scene.model.device)
            clock.mark("physics")
            el = time.perf_counter() - t_loop
            sim_t = (k0 + sub_per_policy) * dt
            print(f"[run] t {sim_t:6.3f} s {phase[k0]:7s} wall {el:8.1f} s ({el / sim_t:7.1f} wall s per sim s)", flush=True)
    if snaps is not None:
        snapshot(n_sub * dt)
    rec_all = stepper.records()
    loop_s = time.perf_counter() - t_loop
    clock.mark("physics")
    cpu_loop = time.process_time() - cpu_loop
    t_loop_end_unix = time.time()
    if rig is not None:
        g = np.asarray(rig.render_gpu_ms)
        cam["renders_per_camera"] = int(n_policy)
        if videos is not None:
            t_end = n_sub * dt
            images = yield Ask("render", rig.render, (scene.state0, *plan.tool0_at(t_end)),
                               {"step": n_policy, "arm_q": arm_q_at(t_end)})
            videos.write(images, n_sub // int(s["substeps"]), rig.matrices(*plan.tool0_at(t_end)))
            cam["renders_per_camera"] += 1
            t0v = time.perf_counter()
            cam["video"] = videos.close()
            cam["video"]["close_s"] = time.perf_counter() - t0v
        if step_images is not None:
            t0v = time.perf_counter()
            cam["images"] = step_images.close()
            cam["images"]["close_s"] = time.perf_counter() - t0v
        if g.size:  # CUDA events; none on the CPU
            cam.update({"render_gpu_ms_two_cameras_mean": float(g.mean()),
                        "render_gpu_ms_two_cameras_p50": float(np.median(g)),
                        "render_gpu_ms_two_cameras_p95": float(np.percentile(g, 95)),
                        "render_gpu_ms_two_cameras_max": float(g.max()), "render_gpu_s_total": float(g.sum() / 1e3)})
        if s.get("cam_bench"):
            pt, qt = plan.tool0_at(plan.phase_start_s("hold"))
            if joints is not None:
                scene.set_arm(scene.state0, arm_q_at(plan.phase_start_s("hold")))
            cam["bench_state"] = "end of the episode; wrist camera at the hold pose"
            cam["bench"] = rig.bench(scene.state0, pt, qt, [(1, False), (1, True), (9, False), (9, True)],
                                     int(s["cam_bench"]))
    rec = {k: v[n0:] for k, v in rec_all.items()}

    # Fields per substep (fields.py), then one row per policy step.
    # Slots 0 and 1 are the left and right pad shapes (Scene.slots), then the cell's support groups, then the finger
    # links; the jaw force is the pads'. fields.npz carries the slot names and kinds for the record tool.
    g_jaw = rec["g"][:, 0:2, :]
    F = fields.jaw_fields(g_jaw, rec["pad_pose"], gripper.FACE_OFFSET_LOCAL, gripper.FACE_NORMAL_LOCAL,
                          gripper.APPROACH_AXIS_LOCAL,
                          gripper.WIDTH_AXIS_LOCAL, s["pad_threshold_n"])
    non_pad_slots = [i for i, kind in enumerate(stepper.slot_kind) if kind != "pad"]
    support_slots = [i for i, kind in enumerate(stepper.slot_kind) if kind == "support"]
    events = fields.non_pad_events(rec["normal_sum"][:, non_pad_slots], [stepper.slot_keys[i] for i in non_pad_slots],
                                   [stepper.slot_names[i] for i in non_pad_slots], phase, dt)
    Fn = F["force.jaw_normal_substeps_n"]
    pic = F["contact.pad_in_contact"]
    non_pad_n = rec["normal_sum"][:, non_pad_slots].sum(axis=1)
    support_n = rec["normal_sum"][:, support_slots].sum(axis=1)
    width_actual = F["diag.face_separation_m"]
    rows_out = []
    for st in steps:
        a, b = st["step"] * sub_per_policy, (st["step"] + 1) * sub_per_policy
        rows_out.append({
            **st,
            "width_actual_m": float(width_actual[b - 1]),
            "F_L_n": float(Fn[b - 1, 0]), "F_R_n": float(Fn[b - 1, 1]),
            "F_L_max_n": float(Fn[a:b, 0].max()), "F_R_max_n": float(Fn[a:b, 1].max()),
            "F_L_interval_mean_n": float(Fn[a:b, 0].mean()), "F_R_interval_mean_n": float(Fn[a:b, 1].mean()),
            "pad_in_contact_L": bool(pic[a:b, 0].any()), "pad_in_contact_R": bool(pic[a:b, 1].any()),
            "non_pad_any": bool((non_pad_n[a:b] > 0.0).any()), "non_pad_n": float(non_pad_n[b - 1]),
            "obj_com_y_m": float(rec["com"][b - 1, 1]),
            "obj_com_z_m": float(rec["com"][b - 1, 2]), "obj_min_z_m": float(rec["min_z"][b - 1]),
        })
    with open(out / "steps.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    phase_names = sorted(set(phase), key=phase.index)
    np.savez_compressed(
        out / "fields.npz",
        t_s=(np.arange(n_sub) + 1) * dt,
        phase_index=np.array([phase_names.index(ph) for ph in phase], dtype=np.int8),
        phase_names=np.array(phase_names),
        width_cmd_m=width_cmd, width_planned_m=width_plan, touch_obs_n=touch_obs,
        slot_names=np.array(stepper.slot_names), slot_kind=np.array(stepper.slot_kind),
        **{k: v for k, v in F.items()},
        **{"diag.clamped_per_record_n": rec["clamped"], "diag.n_outward_records": rec["outward"],
           "diag.active_records": rec["active"], "diag.soft_contact_count": rec["count"],
           "diag.rigid_contact_count": rec["rigid_count"],
           "diag.pad_pose": rec["pad_pose"], "diag.object_com_m": rec["com"], "diag.object_min_z_m": rec["min_z"],
           "diag.object_bbox_min_m": rec["bbox_min"], "diag.object_bbox_max_m": rec["bbox_max"],
           "diag.slot_g_n": rec["g"], "diag.slot_normal_sum_n": rec["normal_sum"]},
    )
    with open(out / "non_pad.json", "w") as fh:
        json.dump(events, fh)

    sim_s = n_sub * dt
    weight = scene.object_mass_kg * 9.81
    result = outcome(plan, phase, Fn, pic, rec, support_n, width_actual, dt, sub_per_policy, s["pad_threshold_n"], weight,
                     substeps_per_frame=int(s["substeps"]))
    result.update({
        "soft_contact_count_max": int(rec["count"].max()), "soft_contact_max": scene.soft_contact_max,
        "outward_records_max": rec["outward"].max(axis=0).tolist(),
        "clamp_net_vs_per_record_max_diff_n": float(np.abs(rec["clamped"] - Fn).max()),
        "width_across_m": width_across,
    })
    timing = {
        "build_s": scene.build_s, "graph": stepper.graph is not None, "graph_error": stepper.graph_error,
        "capture_s": stepper.capture_s, "settle_wall_s": start["meta"].get("wall_s") if start["mode"] == "settle" else 0.0,
        "loop_stage_s": clock.seconds, "loop_cpu_s": cpu_loop,
        "loop_wall_s": loop_s, "sim_s": sim_s,
        "wall_s_per_sim_s": loop_s / sim_s, "total_wall_s": time.perf_counter() - t_start,
        "touch_readback": touch is not None,
        "note": "loop_wall_s covers the episode's substep loop and the record read-back, not model build, graph "
                "capture or the settle",
        "loop_start_unix": t_loop_unix, "loop_end_unix": t_loop_end_unix,
        "cameras": cam is not None,
        "wall_s_per_sim_s_excl_png": (loop_s - (cam["png_write_s"] if cam else 0.0)) / sim_s,
        "barrier": barrier,
        "memory": _memory_record(scene.model.device),
        **(beside or {}),
    }
    render = snaps.write(out) if snaps is not None else None
    run = {
        "status": "finished",
        "evaluation_signature": sig,
        "settings": settings,
        "draft_values": {k: {"value": v[0], "source": v[1]} for k, v in CONTROL_DEFAULTS.items()},
        "start_state": start,
        "manifest": man,
        "limit": given,
        "arm_joints": None if joints is None else {
            "source": joints_source, "file": ARM_JOINTS_FILE, "arm_plan_sha256": joints["arm_plan_sha256"],
            "ik": joints["ik"], "urdf_sha256": joints["urdf_sha256"], "fps": joints["fps"], "gates": joints["gates"]},
        "chunks": {"execute": chunk_execute, "asked_at_steps": len(chunk_starts),
                   "first_steps": chunk_starts[:4]},
        "prototype": {"policy": type(policy).__name__, "policy_args": policy_args(policy),
                      "arm_plan": plan.to_dict(), "object_pos_m": scene.object_pos.tolist(),
                      "object_extent_m": scene.object_extent.tolist(), "object_mass_kg": scene.object_mass_kg,
                      "particles": len(verts), "tets": int(len(tets) // 4),
                      "card_file": card["file"], "card_status": card["status"], "card_regime": card["regime"],
                      "gripper_constants": gripper.constants_record(),
                      "width_open_m": gripper.WIDTH_OPEN_M, "policy_steps": n_policy, "substeps": n_sub},
        "device": {"name": device_name, "gpu": gpu_name, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "host": platform.node()},
        "timing": timing,
        "cameras": cam,
        "render": render,
        "result": result,
    }
    if s.get("replay"):
        run["replay"] = s["replay"]
    if joints is not None:
        # The joint values the arm was drawn with, for the record tool (robot.arm_q_setpoint and robot.arm_q).
        (out / ARM_JOINTS_FILE).write_text(json.dumps(joints, separators=(",", ":")) + "\n", encoding="utf-8")
    # Whole or not at all: a run.json says that the run is finished.
    part = out / "run.json.part"
    part.write_text(json.dumps(run, indent=1, default=float))
    part.replace(out / "run.json")
    return run
