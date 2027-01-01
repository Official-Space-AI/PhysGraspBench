"""Run one grasp episode and write its records.

Examples:
    python -m spaceai_benchmark.runner.run_episode --card tofu.toml --mesh tofu.npz --out runs/tofu
    python -m spaceai_benchmark.runner.run_episode --card tofu.toml --mesh tofu.npz \\
        --settled-dir settled --start-state auto --plan touch_first --policy two-speed --target-n 1.0 --v-slow 0.01 \\
        --out runs/tofu_two_speed
"""

import argparse
import copy
import functools
import hashlib
import json
import os
import shlex
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

from .. import gpu, limits, outside, protocol, scene, tasks
from ..policy import FixedWidth, PrivilegedForceServo, TouchFirstForceServo, TouchThreshold, TwoSpeedClose
from . import cards, gripper, manifest, n21, n21_rows
from .episode import CONTROL_DEFAULTS, PolicyError, run_episode
from .manifest import POLICY_FAILED


def load_settle_job(spec_str):
    """A settle job, `JOBS.jsonl#SETTLE_ID`, from a stage 1 jobs file (freeze.py)."""
    path, _, settle_id = spec_str.partition("#")
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line:
            job = json.loads(line)
            if job["settle_id"] == settle_id:
                return job
    raise KeyError(f"no settle job {settle_id!r} in {path}")


def settle_job_row(job):
    """The row a settle job runs: the job's object and start, with the Train central grasp (S does not depend on it)."""
    return {**job, "row_id": job["settle_id"], "lateral_offset_m": 0.0, "approach_yaw_deg": 0.0,
            "pad_clearance_m": 0.003, "ga_s_setting": None, "touch_seed": 0}


DP_POLICIES = ("dp-vision", "dp-touch")
POLICIES = ("fixed", "two-speed", "touch-threshold", "force-servo", *n21.BASELINES, *DP_POLICIES)


def policy_name(text):
    if text not in POLICIES and not outside.is_outside(text):
        raise argparse.ArgumentTypeError(f"{text!r} is neither one of {', '.join(POLICIES)} nor module:function")
    return text


@functools.lru_cache(maxsize=1)
def load_dp(checkpoint, device, sampler, runs):
    """The checkpoint's policy, kept for the next rows of this process (run_rows.py); run_episode resets it per row."""
    from ..dp.policy import DiffusionJawPolicy

    return DiffusionJawPolicy(checkpoint, device=device, sampler=sampler, runs=runs)


def dp_policy(a, s, ap):
    """dp-vision or dp-touch from --checkpoint, on a frozen row, or, for the checks before the evaluation, on the start
    row and limit fraction of a demonstration seed, written outside the demonstrations' folder."""
    if not (a.checkpoint and a.limits and a.cameras):
        ap.error(f"{a.policy} needs --checkpoint, --limits and --cameras")
    task_id = n21.PLANS.get(a.plan)
    if a.n21_limits or task_id is None:
        ap.error(f"{a.policy} runs PG-T2 or PG-T3 rows: --plan pgt2_full or pgt3_full and --limits, not --n21-limits")
    if not protocol_run_settings(a) or a.max_sim_s:
        ap.error(f"{a.policy} runs under the protocol's solver, sensor and gripper settings, to the end")
    if a.chunk_execute != protocol.CHUNK_EXECUTE:
        ap.error(f"{a.policy} runs --chunk-execute {protocol.CHUNK_EXECUTE} (protocol.CHUNK_EXECUTE)")
    if "frozen_row" in s:
        if a.demo_seed is not None:
            ap.error("a frozen row or a demonstration seed, not both")
    elif a.demo_seed is not None and task_id == "PG-T2":
        first, last = protocol.demo_seed_band("PG-T2")
        if not first <= a.demo_seed <= last:
            ap.error(f"--demo-seed is a PG-T2 demonstration seed, {first} to {last}")
        if any(v is not None for v in (a.yaw_deg, a.initial_width, a.pad_clearance, a.touch_seed)):
            ap.error("a demonstration row fixes placement, start width, pad clearance and seeds")
        if cards.load_card(a.card)["name"] not in tasks.PG_T2.contract.training_objects:
            ap.error(f"demonstration rows use {tasks.PG_T2.contract.training_objects}")
        row = n21_rows.draw_row(a.demo_seed, f"demo-{a.demo_seed:05d}")
        s.update(demo_row=row, yaw_deg=row["yaw_jitter_deg"], initial_width_m=row["start_width_m"],
                 pad_clearance_m=row["pad_clearance_m"], touch_seed=row["touch_seed"])
    else:
        ap.error(f"{a.policy} starts from a frozen row (--frozen-row) or, on PG-T2, a demonstration row (--demo-seed)")
    from ..dp.policy import from_env

    try:
        # A copy an episode: the weights are shared, the history and the noise are its own (together.py).
        policy = copy.copy(load_dp(a.checkpoint, a.device, **from_env()))
    except ValueError as exc:
        ap.error(str(exc))
    if policy.name != a.policy:
        ap.error(f"{a.checkpoint} is a {policy.name} checkpoint, not {a.policy}")
    if policy.task != task_id:
        ap.error(f"{a.checkpoint} was trained on {policy.task}, the row is of {task_id}")
    if policy.n_action_steps != a.chunk_execute:
        ap.error(f"the checkpoint runs {policy.n_action_steps} actions per sample, the run executes {a.chunk_execute}")
    if "frozen_row" in s:
        from .. import freeze

        policy.place = freeze.row_number(a.frozen_dir, s["frozen_row"]) % policy.BATCH
    return policy


def outside_policy(a, s, ap):
    """The policy `module:function` gives, on a row of the frozen set."""
    if "frozen_row" not in s:
        ap.error("a policy of your own starts from a frozen row (--frozen-row)")
    if not a.limits or a.n21_limits or a.max_sim_s:
        ap.error("a policy of your own runs a frozen row to its end, with --limits and without --n21-limits")
    policy = outside.make(a.policy, s["frozen_row"]["task"])
    if policy.uses_cameras and not a.cameras:
        ap.error(f"{policy.name} reads the images: add --cameras")
    return policy


def make_policy(a, width_across_m):
    if a.policy == "fixed":
        w = a.width if a.width is not None else a.width_factor * width_across_m
        return FixedWidth(w)
    if a.policy == "two-speed":
        return TwoSpeedClose(width_across_m, a.target_n, a.v_slow, a.policy_hz, margin_m=a.switch_margin,
                             open_phase=a.open_phase)
    if a.policy == "touch-threshold":
        return TouchThreshold(a.target_n, open_phase=a.open_phase)
    raise ValueError(a.policy)


DEMO_SERVO_GAIN_M_PER_N = 1.0e-4


def demo_expert(task_id, fraction=protocol.DEMO_SERVO_FRACTION, gain_m_per_n=DEMO_SERVO_GAIN_M_PER_N):
    """The scripted expert of a task's demonstrations: the force servo of PG-T2, touch first on PG-T3."""
    motion = dict(gain_m_per_n=gain_m_per_n, margin_m=protocol.BASELINE_FAST_MARGIN_M, open_phase="release",
                  contact_n=protocol.DEMO_CONTACT_FORCE_N, contact_speed_m_s=protocol.DEMO_CONTACT_SPEED_M_S)
    if task_id == "PG-T2":
        return PrivilegedForceServo(n21.PUBLIC_WIDTH_M, n21.SLOW_M_S, protocol.POLICY_HZ, fraction, **motion)
    return TouchFirstForceServo(n21.PUBLIC_WIDTH_M, n21.SLOW_M_S, protocol.POLICY_HZ, fraction,
                                probe_n=protocol.DEMO_PROBE_FORCE_N, probe_fraction=protocol.DEMO_PROBE_LIMIT_FRACTION,
                                probe_open_m=protocol.DEMO_PROBE_OPEN_M,
                                probe_hold_steps=protocol.DEMO_PROBE_HOLD_STEPS, alike=tasks.alike_grades("PG-T3"),
                                shared=protocol.DEMO_SHARED_TARGET, floor=protocol.HOLD_FLOOR_OF_LIMIT,
                                ease_phase=protocol.DEMO_EASE_PHASE, ease=protocol.DEMO_EASE_FRACTION, **motion)


def demo_limit(given, true_limit_n, seed):
    """The limit record of a demonstration: what `given_limit` read, times the seed's fraction. A PG-T3 record also says
    which entry of the given list is the true grade's, for the demonstration expert and the acceptance rule."""
    u = n21_rows.demo_limit_fraction(seed)
    full = given["limit_n"]
    if np.ndim(full) == 0:
        return {**given, "limit_n": u * full, "true_limit_n": full, "drawn_fraction": u, "demo_seed": seed}
    i = full.index(true_limit_n)
    scaled = [u * v for v in full]
    return {**given, "limit_n": scaled, "true_limit_n": true_limit_n, "drawn_fraction": u, "demo_seed": seed,
            "grade_index": i, "grade_limit_n": scaled[i], "true_limits_n": full}


def with_grade(given, true_limit_n):
    """The limit record of the demonstration controller on a frozen row: a list also says which entry is the true grade's."""
    if np.ndim(given["limit_n"]) == 0:
        return given
    i = given["limit_n"].index(true_limit_n)
    return {**given, "grade_index": i, "grade_limit_n": given["limit_n"][i]}


def parse_solver(text):
    """(solver steps in a substep, iterations) of "60x16": 60 solver steps a frame of 16 iterations each. The steps are a
    multiple of protocol.SUBSTEPS, so a record keeps its substeps of 1/600 s (sim.py)."""
    try:
        steps, iterations = map(int, text.split("x"))
    except ValueError:
        raise ValueError(f"solver {text!r}, expected STEPSxITERATIONS, e.g. 60x16") from None
    if min(steps, iterations) < 1 or steps % protocol.SUBSTEPS:
        raise ValueError(f"solver {text}: the steps a frame must be a multiple of {protocol.SUBSTEPS}")
    return steps // protocol.SUBSTEPS, iterations


def protocol_run_settings(a):
    """Solver, sensor and gripper settings of the protocol (v3), which N21 and the demonstrations must use; --solver may
    set the solver steps and iterations of demonstrations."""
    iterations = protocol.SOLVER_ITERATIONS if a.solver is None else parse_solver(a.solver)[1]
    return (a.fps, a.substeps, a.policy_hz, a.iterations, a.contact_kd, a.contact_ke, a.jaw_speed_cap,
            gripper.JAW_MOTIONS[a.jaw_motion], a.pad_threshold_n, a.soft_contact_gap, a.friction_epsilon,
            a.fast_math) == (
        protocol.SIM_FPS, protocol.SUBSTEPS, protocol.POLICY_HZ, iterations, protocol.CONTACT_KD,
        protocol.CONTACT_KE_N_PER_M, protocol.JAW_SPEED_CAP_M_PER_S, protocol.JAW_MOTION,
        protocol.PAD_CONTACT_THRESHOLD_N, protocol.CONTACT_GAP_M, protocol.FRICTION_EPSILON_M_S, protocol.FAST_MATH)


def grade_limit(limits_path, card_name):
    """The limit of one object's own grade, whatever its task gives the policy."""
    obj = next(o for o in tasks.PG_T3.objects if o.id == card_name)
    return limits.given_to_policy(limits.load(limits_path)[0], "one", obj.species, obj.grade)


def given_limit(limits_path, plan, card_name, share=1.0):
    """The limit_n the run gives the policy, `share` of the limits file's, with the file it came from."""
    task_id = n21.PLANS.get(plan)
    if task_id is None:
        raise ValueError(f"plan {plan} follows no task route; a limit goes with pgt2_full or pgt3_full")
    spec = tasks.task(task_id)
    obj = next((o for o in spec.objects if o.id == card_name), None)
    if obj is None:
        raise ValueError(f"card {card_name} is not an object of {task_id}")
    data, digest = limits.load(limits_path)
    value = limits.given_to_policy(data, spec.force_limit.shape, obj.species, obj.grade,
                                   tuple(o.grade for o in spec.objects if o.species == obj.species), share)
    return {"task_id": task_id, "limit_n": value, "limits_version": data["version"], "limits_sha256": digest,
            "scoring_rule": data["scoring_rule"], **({} if share == 1.0 else {"given_share": share})}


def code_commit():
    """The benchmark code's git commit, or a digest of the package files when the code is not a git checkout."""
    if os.environ.get("SPACEAI_BENCH_COMMIT"):
        return os.environ["SPACEAI_BENCH_COMMIT"]
    root = Path(__file__).resolve().parents[1]
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes())
    return "package-sha256:" + h.hexdigest()


def object_width_across(card_path, mesh_path, yaw_deg):
    """The object's public width along the closing axis (world y), as the runner places it."""
    from . import cards, episode, sim

    card = cards.load_card(card_path)
    verts, _, _ = cards.load_mesh(mesh_path, card["mesh_sha256"])
    rot = episode.placement_rotation(card, yaw_deg)
    _, extent = sim.object_placement(verts, rot, card["particle_radius_m"])
    return float(extent[1])


def stopped_early(run) -> bool:
    """Whether the run ended more than half a policy step before its path did; tools/run_report.py gives it no verdict."""
    path_s = sum(part["duration_s"] for part in run["prototype"]["arm_plan"]["segments"])
    return run["timing"]["sim_s"] < path_s - 0.5 / run["settings"]["control"]["policy_hz"]


def prepare(argv=None):
    """The settings, the policy and the output folder of a run, and what `main` prints of the finished run."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", required=True, help="object card TOML")
    ap.add_argument("--mesh", required=True, help="tet mesh npz named by the card (its SHA-256 is checked)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None, help="Warp device, e.g. cuda:0 or cpu")
    ap.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True, help="CUDA graph of two substeps")
    # Solver and contact: protocol values by default.
    ap.add_argument("--iterations", type=int, default=protocol.SOLVER_ITERATIONS, help="of each solver step")
    ap.add_argument("--solver", help="demonstrations only: solver steps a frame x iterations, e.g. 10x800 (default: the "
                                     f"protocol's {protocol.SOLVER_STEPS_PER_FRAME}x{protocol.SOLVER_ITERATIONS})")
    ap.add_argument("--fps", type=int, default=protocol.SIM_FPS)
    ap.add_argument("--substeps", type=int, default=protocol.SUBSTEPS)
    ap.add_argument("--contact-ke", type=float, default=protocol.CONTACT_KE_N_PER_M)
    ap.add_argument("--contact-kd", type=float, default=protocol.CONTACT_KD)
    ap.add_argument("--soft-contact-gap", type=float, default=0.01)
    ap.add_argument("--friction-epsilon", type=float, default=1e-3)
    ap.add_argument("--fast-math", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pad-threshold-n", type=float, default=0.1)
    # Control.
    ap.add_argument("--policy-hz", type=int, default=CONTROL_DEFAULTS["policy_hz"][0])
    ap.add_argument("--jaw-speed-cap", type=float, default=CONTROL_DEFAULTS["jaw_speed_cap_m_per_s"][0])
    ap.add_argument("--jaw-motion", choices=tuple(gripper.JAW_MOTIONS), default="even",
                    help="how the jaw goes to each command: evenly over the policy step (the protocol), or at the "
                         "speed cap and then still (comparisons; another signature)")
    # Start state: a 240-frame settle, or its saved result (settled.py).
    ap.add_argument("--settle-frames", type=int, default=240)
    ap.add_argument("--start-state", choices=("settle", "restore", "auto"), default="settle")
    ap.add_argument("--settled-dir", default=None, help="folder of settled-state files, one per start-state row")
    ap.add_argument("--frozen-row", help="run a row of the frozen set: TASK/CELL#ROW_ID, e.g. PG-T2/train#pg-t2-train-000")
    ap.add_argument("--frozen-dir", default="frozen", help="the frozen set folder (manifest.json, rows, states, arm plans)")
    ap.add_argument("--settle-job", help="stage 2 of freezing: settle one job JOBS.jsonl#SETTLE_ID into --settled-dir and stop")
    ap.add_argument("--start-row", default="proto", help="N21 development row n21-01 to n21-10; otherwise a settled-state file label")
    # Object placement and gripper start.
    ap.add_argument("--yaw-deg", type=float, help="turn the card's rotation about the vertical [deg]")
    ap.add_argument("--initial-width", type=float, default=None,
                    help="jaw width at the start [m]; default min(open width, width across + 30 mm)")
    ap.add_argument("--pad-clearance", type=float, help="pad far end above the plate at the object's width [m]")
    # Arm plan.
    ap.add_argument("--plan", choices=("proto", "touch_first", "touch_first_carry", "pgt2_full", "pgt3_full"),
                    default="proto", help="pgt2_full, pgt3_full: the whole 12-waypoint path, 14.50 s and 16.37 s")
    ap.add_argument("--wait-s", type=float, default=0.1, help="still time with the jaws open before the policy starts")
    ap.add_argument("--close-s", type=float, default=0.5, help="proto plan only")
    ap.add_argument("--lift-s", type=float, default=1.0, help="proto plan only")
    ap.add_argument("--hold-s", type=float, default=0.8, help="proto plan only")
    ap.add_argument("--lift-m", type=float, default=0.03, help="proto plan only")
    # Policy.
    ap.add_argument("--policy", type=policy_name, default="fixed",
                    help=f"one of {', '.join(POLICIES)}, or module:function for a policy of your own (outside.py). force-servo: the "
                         "scripted expert of the plan's demonstrations (privileged); dp-vision, dp-touch: a trained checkpoint "
                         "(--checkpoint)")
    ap.add_argument("--demo-seed", type=int, help="force-servo and the DP checks: demonstration seed; draws the start "
                                                  "row and the fraction of the true limit the policy gets")
    ap.add_argument("--checkpoint", help="dp-vision, dp-touch: the pretrained_model folder of a LeRobot checkpoint")
    ap.add_argument("--servo-fraction", type=float, default=protocol.DEMO_SERVO_FRACTION,
                    help="force-servo: hold the true F_jaw at this fraction of the given limit")
    ap.add_argument("--servo-gain", type=float, default=DEMO_SERVO_GAIN_M_PER_N, help="force-servo: width step per newton of error [m/N]")
    ap.add_argument("--width", type=float, default=None, help="fixed: commanded jaw width [m]")
    ap.add_argument("--width-factor", type=float, default=None, help="fixed: command this times the width across")
    ap.add_argument("--target-n", type=float, default=None, help="touch policies: stop when touch reaches this [N]")
    ap.add_argument("--v-slow", type=float, default=None, help="two-speed: mean closing speed after the switch [m/s]")
    ap.add_argument("--switch-margin", type=float, default=0.005, help="two-speed: switch at width across + this [m]")
    ap.add_argument("--open-phase", default=None, help="touch policies: open to the start width at this plan phase")
    ap.add_argument("--n21-limits", help="versioned nominal limits file for N21 (required for touch-threshold)")
    ap.add_argument("--limits", help="limits file whose limit_n the run gives the policy (pgt2_full, pgt3_full); "
                                     "default the N21 limits file when one is given")
    ap.add_argument("--chunk-execute", type=int, default=protocol.CHUNK_EXECUTE,
                    help="commands of a chunk run before the policy is asked again (run manifest); a frozen row runs "
                         "the protocol's CHUNK_EXECUTE")
    ap.add_argument("--touch-seed", type=int)
    ap.add_argument("--touch-statistic", choices=("median", "mean"), default=protocol.TOUCH_STATISTIC,
                    help="touch signal over one policy interval; mean only for comparisons")
    ap.add_argument("--max-sim-s", type=float, default=None, help="stop early (timing probes)")
    # Cameras and packing (N9 timing).
    ap.add_argument("--cameras", action="store_true", help="render rgb.front and rgb.wrist at every policy step")
    ap.add_argument("--cam-spp", type=int, default=9, help="rays per pixel; 9 is supersample 3 (SSAA)")
    ap.add_argument("--cam-shadows", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cam-save-steps", default="", help="policy steps whose two images are saved as PNG, e.g. 0,90,150")
    ap.add_argument("--cam-bench", type=int, default=0, help="after the episode, render each camera setting this often")
    ap.add_argument("--record-video", action="store_true",
                    help="with --cameras, write videos/front.mp4 and videos/wrist.mp4 (format 2.0: AV1, libsvtav1)")
    ap.add_argument("--save-images", action="store_true",
                    help="with --cameras, write images/front.npy and images/wrist.npy: the policy's images without "
                         "loss, uint8, one row per policy step (training data)")
    ap.add_argument("--save-render", action="store_true",
                    help="write render.npz: the deformed object and the robot body poses at every policy step")
    ap.add_argument("--barrier-dir", default=None, help="concurrent runs: wait here until --barrier-n runs are ready")
    ap.add_argument("--barrier-n", type=int, default=1)
    ap.add_argument("--print-every-steps", type=int, default=15)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        ap.error(f"{a.out} is there already, and a run never writes over another: give --out a new folder")
    gpu.need(a.device)
    if a.record_video:
        # Checked before the settle, which takes minutes, so a run never ends without the videos it was asked for.
        if not a.cameras:
            ap.error("--record-video needs --cameras")
        from . import video

        try:
            video.find_ffmpeg()
        except RuntimeError as exc:
            ap.error(str(exc))
    solver_steps = protocol.SOLVER_STEPS_PER_SUBSTEP
    if a.solver is not None:
        if a.policy != "force-servo" or a.iterations != protocol.SOLVER_ITERATIONS:
            ap.error("--solver sets the solver of a demonstration (--policy force-servo), without --iterations")
        try:
            solver_steps, a.iterations = parse_solver(a.solver)
        except ValueError as exc:
            ap.error(str(exc))
    if a.policy == "fixed" and a.width is None and a.width_factor is None:
        a.width = 0.015
    s = {
        "card": a.card, "mesh": a.mesh, "device": a.device, "use_graph": a.graph,
        "iterations": a.iterations, "fps": a.fps, "substeps": a.substeps,
        "contact_ke": a.contact_ke, "contact_kd": a.contact_kd, "soft_contact_gap_m": a.soft_contact_gap,
        "friction_epsilon_m_s": a.friction_epsilon, "fast_math": a.fast_math, "pad_threshold_n": a.pad_threshold_n,
        "policy_hz": a.policy_hz, "jaw_speed_cap_m_per_s": a.jaw_speed_cap,
        "settle_frames": a.settle_frames, "start_state": a.start_state, "settled_dir": a.settled_dir,
        "start_row": a.start_row, "yaw_deg": a.yaw_deg or 0.0,
        "initial_width_m": a.initial_width, "pad_clearance_m": 0.003 if a.pad_clearance is None else a.pad_clearance,
        "plan": a.plan, "wait_s": a.wait_s, "close_s": a.close_s, "lift_s": a.lift_s, "hold_s": a.hold_s,
        "lift_m": a.lift_m, "touch_seed": a.touch_seed or 0, "touch_statistic": a.touch_statistic,
        "max_sim_s": a.max_sim_s, "print_every_steps": a.print_every_steps,
        "cameras": a.cameras, "cam_spp": a.cam_spp, "cam_shadows": a.cam_shadows,
        "cam_save_steps": [int(v) for v in a.cam_save_steps.split(",") if v.strip()], "cam_bench": a.cam_bench,
        "record_video": a.record_video, "save_images": a.save_images,
        "barrier_dir": a.barrier_dir, "barrier_n": a.barrier_n,
    }
    if a.save_render:
        s["save_render"] = True
    if solver_steps > 1:
        s["solver_steps"] = solver_steps
    if a.jaw_motion != "even":
        s["jaw_motion"] = a.jaw_motion
    if a.frozen_row:
        if a.settle_job:
            ap.error("--frozen-row runs a frozen row; --settle-job makes one")
        if any(v is not None for v in (a.yaw_deg, a.initial_width, a.pad_clearance, a.touch_seed)):
            ap.error("a frozen row fixes placement, start width, pad clearance and noise seeds")
        if a.start_state != "restore":
            ap.error("a frozen row restores its frozen settled state: --start-state restore")
        if not protocol_run_settings(a) or a.settle_frames != scene.SETTLE.frames:
            ap.error("a frozen row runs under the protocol's solver, sensor and gripper settings")
        if a.chunk_execute != protocol.CHUNK_EXECUTE:
            ap.error(f"a frozen row runs --chunk-execute {protocol.CHUNK_EXECUTE} (protocol.CHUNK_EXECUTE)")
        from .. import freeze

        cell_spec, _, row_id = a.frozen_row.partition("#")
        task_id, _, cell_name = cell_spec.partition("/")
        try:
            row, set_sha = freeze.load_frozen_row(a.frozen_dir, task_id.upper(), cell_name, row_id)
        except (KeyError, ValueError, OSError) as exc:
            ap.error(str(exc))
        if cards.load_card(a.card)["sha256"] != row["card_sha256"]:
            ap.error(f"{row_id} was frozen with another {row['card_id']} card")
        if a.plan not in ("proto", freeze.TASK_PLANS[row["task"]]):
            ap.error(f"{row_id} is a {row['task']} row: --plan {freeze.TASK_PLANS[row['task']]}")
        a.plan = freeze.TASK_PLANS[row["task"]]
        s.update(frozen_row=row, frozen_dir=str(a.frozen_dir), frozen_set_sha256=set_sha, start_row=row["row_id"],
                 yaw_deg=row["yaw_jitter_deg"], initial_width_m=row["start_width_m"],
                 pad_clearance_m=row["pad_clearance_m"], touch_seed=row["touch_seed"], plan=a.plan)
    if a.settle_job:
        if (a.policy != "fixed" or a.limits or a.n21_limits or a.cameras or a.record_video or a.save_images
                or a.max_sim_s):
            ap.error("--settle-job only settles: no policy, limits, cameras or time limit")
        if any(v is not None for v in (a.yaw_deg, a.initial_width, a.pad_clearance, a.touch_seed)):
            ap.error("a settle job takes placement and start width from its row")
        if not protocol_run_settings(a) or a.settle_frames != scene.SETTLE.frames:
            ap.error("a settle job needs the protocol's solver, sensor rate, jaw cap and motion and settle length")
        if not a.settled_dir:
            ap.error("--settle-job needs --settled-dir")
        from .. import freeze

        job = load_settle_job(a.settle_job)
        row = settle_job_row(job)
        if cards.load_card(a.card)["name"] != job["card_id"]:
            ap.error(f"settle job {job['settle_id']} needs card {job['card_id']}")
        a.plan = freeze.TASK_PLANS[job["task"]]
        a.width = row["start_width_m"]
        s.update(frozen_row=row, settle_only=True, settle_job=job, start_row=job["settle_id"], start_state="settle",
                 yaw_deg=row["yaw_jitter_deg"], initial_width_m=row["start_width_m"],
                 pad_clearance_m=row["pad_clearance_m"], plan=a.plan)
        policy = make_policy(a, row["width_across_m"])
    elif a.policy in n21.BASELINES:
        if any(x is not None for x in (a.width, a.width_factor, a.target_n)) or (
                a.v_slow not in (None, n21.SLOW_M_S) or a.switch_margin != protocol.BASELINE_FAST_MARGIN_M
                or a.open_phase not in (None, "release")):
            ap.error("N21 fixes the width factor, touch fraction, speed, switch margin and opening phase")
        if a.plan not in n21.PLANS:
            ap.error("N21 needs --plan pgt2_full or pgt3_full")
        if not protocol_run_settings(a):
            ap.error("N21 needs the protocol's solver, sensor rate, jaw speed cap and jaw motion")
        if a.start_row in n21_rows.ROW_IDS:
            if any(v is not None for v in (a.yaw_deg, a.initial_width, a.pad_clearance, a.touch_seed)):
                ap.error("N21 placement, start width, pad clearance and noise seeds come from its shared row")
            rows, set_hash = n21_rows.load()
            row = rows[a.start_row]
            s.update(n21_row=row, n21_set_sha256=set_hash, yaw_deg=row["yaw_jitter_deg"],
                     initial_width_m=row["start_width_m"], pad_clearance_m=row["pad_clearance_m"],
                     touch_seed=row["touch_seed"])
        elif "frozen_row" in s:
            pass  # a frozen evaluation row: placement, width and seeds come from the row
        elif not a.max_sim_s or a.start_row.startswith("n21-"):
            ap.error("N21 needs a shared --start-row n21-01 through n21-10")
        # Older timing probes may use a cache label; those runs have no frozen row and do not enter the matrix.
        try:
            policy, meta = n21.make_baseline(a.policy, n21.PLANS[a.plan], cards.load_card(a.card)["name"], a.n21_limits,
                                             limits.share_of(s.get("frozen_row") or {}))
        except (ValueError, KeyError, OSError) as exc:
            ap.error(str(exc))
        s.update(n21=meta, touch_statistic=protocol.TOUCH_STATISTIC)
    elif a.policy in DP_POLICIES:
        policy = dp_policy(a, s, ap)
    elif outside.is_outside(a.policy):
        policy = outside_policy(a, s, ap)
    elif a.policy == "force-servo" and "frozen_row" in s:
        # The demonstrations' controller on an evaluation row, for the solver robustness check (e4.py). It reads the true
        # force, so its runs are in the privileged track and never headline.
        if not a.limits or a.n21_limits or a.demo_seed is not None or a.max_sim_s:
            ap.error("force-servo runs a frozen row to its end, with --limits and without --n21-limits or --demo-seed")
        if (a.servo_fraction, a.servo_gain) != (protocol.DEMO_SERVO_FRACTION, DEMO_SERVO_GAIN_M_PER_N):
            ap.error("force-servo runs a frozen row as it makes the demonstrations: no --servo-fraction or --servo-gain")
        policy = demo_expert(s["frozen_row"]["task"], a.servo_fraction, a.servo_gain)
    elif a.policy == "force-servo":
        task_id = n21.PLANS.get(a.plan)
        bands = {t: protocol.demo_seed_band(t) for t in n21.PLANS.values()}
        if task_id is None or a.demo_seed is None or not bands[task_id][0] <= a.demo_seed <= bands[task_id][1] or not a.limits:
            ap.error("force-servo makes demonstrations: --limits, and --plan pgt2_full with --demo-seed {} to {} or "
                     "--plan pgt3_full with --demo-seed {} to {}".format(*bands["PG-T2"], *bands["PG-T3"]))
        if a.n21_limits or any(v is not None for v in (a.yaw_deg, a.initial_width, a.pad_clearance, a.touch_seed)):
            ap.error("a demonstration takes placement, start width, pad clearance and seeds from its drawn row")
        if not protocol_run_settings(a) and not a.max_sim_s:
            # A short probe (--max-sim-s) may use other settings; demos.accept never counts it.
            ap.error("demonstrations need the protocol's solver, sensor rate, jaw speed cap and jaw motion")
        card_name = cards.load_card(a.card)["name"]
        wanted = tasks.PG_T2.contract.training_objects if task_id == "PG-T2" else (n21_rows.demo_grade(a.demo_seed),)
        if card_name not in wanted:
            ap.error(f"{task_id} demonstration {a.demo_seed} uses {wanted}, not {card_name}")
        if task_id == "PG-T3" and not n21_rows.demo_seed_used(a.demo_seed) and not a.max_sim_s:
            ap.error(f"PG-T3 demonstration {a.demo_seed} would get {n21_rows.demo_limit_fraction(a.demo_seed):.3f} of the "
                     f"limits, outside {protocol.DEMO_LIMIT_FRACTION_PG_T3}")
        row = n21_rows.draw_row(a.demo_seed, f"demo-{a.demo_seed:05d}")
        s.update(demo_row=row, yaw_deg=row["yaw_jitter_deg"], initial_width_m=row["start_width_m"],
                 pad_clearance_m=row["pad_clearance_m"], touch_seed=row["touch_seed"])
        policy = demo_expert(task_id, a.servo_fraction, a.servo_gain)
    else:
        if a.n21_limits:
            ap.error("--n21-limits applies only to an N21 baseline")
        a.target_n = 1.0 if a.target_n is None else a.target_n
        a.v_slow = 0.01 if a.v_slow is None else a.v_slow
        policy = make_policy(a, object_width_across(a.card, a.mesh, s["yaw_deg"]))
    limits_path = a.limits or a.n21_limits
    if limits_path:
        try:
            s["limit"] = given_limit(limits_path, a.plan, cards.load_card(a.card)["name"], limits.share_of(s.get("frozen_row") or {}))
        except (ValueError, KeyError, OSError) as exc:
            ap.error(str(exc))
        if a.policy == "force-servo" and "frozen_row" in s:
            s["limit"] = with_grade(s["limit"], grade_limit(limits_path, cards.load_card(a.card)["name"]))
        elif a.policy == "force-servo" or (a.policy in DP_POLICIES and a.demo_seed is not None):
            # The demonstration's draw: a DP check on a demonstration row gets the limit that demonstration got.
            s["limit"] = demo_limit(s["limit"], grade_limit(limits_path, cards.load_card(a.card)["name"]), a.demo_seed)
    if a.policy in DP_POLICIES:
        s["manifest"] = manifest.learned(policy, code_commit=code_commit(), chunk_execute=a.chunk_execute)
    elif outside.is_outside(a.policy):
        s["manifest"] = policy.manifest(code_commit=code_commit(), chunk_execute=a.chunk_execute)
    else:
        s["manifest"] = manifest.builtin(policy, code_commit=code_commit(), chunk_execute=a.chunk_execute)
    # Claim this output once; an interrupted retry must not mix fields with an older run.json.
    Path(a.out).mkdir(parents=True, exist_ok=False)

    def report(run):
        if a.settle_job:
            return
        if a.policy in n21.BASELINES and not a.max_sim_s:
            print("N21", json.dumps(n21.score_run(a.out, a.n21_limits), allow_nan=False))
        print("RESULT", json.dumps({"signature": run["evaluation_signature"][:16], "start": run["start_state"]["mode"],
                                    **run["result"], **run["timing"]}, default=float))
        page = shlex.join(["python", "tools/run_report.py", str(Path(a.out)), *(["--limits", limits_path] if limits_path else []),
                           "--out", f"{Path(a.out)}.html"])
        if a.max_sim_s and stopped_early(run):
            print(f"[run] stopped by --max-sim-s before the end of its path, so it has no verdict. What it did, on a page: {page}", file=sys.stderr)
        else:
            placed = {True: "the object was placed", False: "the object was not placed"}.get(run["result"].get("placed"), "nothing was to be placed")
            print(f"[run] finished, {placed}. The verdict and its reason, on a page: {page}", file=sys.stderr)
        if not a.record_video:
            print(f"[run] no camera videos: add --cameras --record-video to write {a.out}/videos/front.mp4 and "
                  "wrist.mp4 (needs ffmpeg with libsvtav1)", file=sys.stderr)

    return s, policy, a.out, report


def main(argv=None):
    s, policy, out, report = prepare(argv)
    try:
        run = run_episode(s, policy, out)
    except PolicyError:
        traceback.print_exc()
        sys.exit(POLICY_FAILED)
    report(run)


if __name__ == "__main__":
    main()
