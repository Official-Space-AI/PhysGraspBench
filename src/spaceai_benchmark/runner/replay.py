"""Replay a finished frozen-row run open-loop under one E4 variant (e4.py).

The replay restores the record's frozen settled state, gives the jaw the record's command at every policy step and
runs the same scene and route under the variant's contact stiffness or iteration count; it writes the same files as
a run (run.json, run_manifest.json, steps.csv, fields.npz, non_pad.json, arm_joints.json), no cameras.

    python -m spaceai_benchmark.runner.replay SOURCE_RUN --variant ke_x0.5 --frozen-dir FROZEN --mesh MESH \\
        --device cuda:0 --require-gpu "NVIDIA H200" --out OUT

The record must have run under the protocol's settings on a frozen row. The replay keeps its run manifest (the same
policy and checkpoint) and its limit, and adds a `replay` block to run.json: the variant, the source and its hashes,
and both GPU types. A replay on another GPU type than its record is refused unless `--allow-other-device` (probes);
the control is then no longer a test of the replay. `--max-sim-s` cuts a probe short; it gets no verdict.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .. import e4, freeze, frozen, protocol, scene, signature
from ..policy import Action, Policy
from . import cards, manifest

# The run settings a record must have been made under, as run.json stores them, with the protocol's values.
NOMINAL = {
    ("solver", "iterations"): protocol.SOLVER_ITERATIONS, ("solver", "fps"): protocol.SIM_FPS,
    ("solver", "substeps"): protocol.SUBSTEPS, ("solver", "solver_steps_per_frame"): protocol.SOLVER_STEPS_PER_FRAME,
    ("solver", "friction_epsilon_m_s"): protocol.FRICTION_EPSILON_M_S,
    ("solver", "fast_math"): protocol.FAST_MATH, ("contact", "ke_n_per_m"): protocol.CONTACT_KE_N_PER_M,
    ("contact", "kd"): protocol.CONTACT_KD, ("contact", "soft_contact_gap_m"): protocol.CONTACT_GAP_M,
    ("control", "policy_hz"): protocol.POLICY_HZ, ("control", "hold"): protocol.JAW_MOTION,
    ("gripper", "jaw_speed_cap_m_per_s"): protocol.JAW_SPEED_CAP_M_PER_S,
    ("fields", "pad_threshold_n"): protocol.PAD_CONTACT_THRESHOLD_N, ("settle", "frames"): scene.SETTLE.frames,
}


class SourceError(ValueError):
    """A run folder that E4 cannot replay."""


def replay_limiter(commands, initial_width_m, cap_m_per_s, dt, sub_per_policy):
    """The jaw setpoint at every substep that the runner makes of one command per policy step: the way left shared out
    evenly over the substeps left before the next command, under the speed cap (gripper.JawRateLimiter)."""
    w, step, out = float(initial_width_m), float(cap_m_per_s) * float(dt), []
    for c in commands:
        for i in range(sub_per_policy):
            way = float(c) - w
            most = min(step, abs(way) / (sub_per_policy - i))
            w += max(-most, min(most, way))
            out.append(w)
    return np.asarray(out)


def load_source(run_dir):
    """The record to replay: run.json, its run manifest, the command of every policy step and the hashes."""
    run_dir = Path(run_dir)
    try:
        run = json.loads((run_dir / "run.json").read_text())
        man = manifest.load(run_dir / manifest.FILE_NAME)
    except (OSError, ValueError) as exc:
        raise SourceError(f"{run_dir}: {exc}") from exc
    if run.get("status") != "finished":
        raise SourceError(f"{run_dir}: the run did not finish")
    if run.get("replay"):
        raise SourceError(f"{run_dir}: a replay is not a record; replay the record it came from")
    st = run["settings"]
    if "frozen_start" not in st:
        raise SourceError(f"{run_dir}: not a frozen-row run")
    # A run of one solver step a substep does not name its steps (episode.py).
    off = [f"{a}.{b} {st[a].get(b)!r}" for (a, b), v in NOMINAL.items() if st[a].get(b) != v]
    if off:
        raise SourceError(f"{run_dir}: not made under the protocol's settings ({', '.join(off)})")
    if run["start_state"]["mode"] != "restore":
        raise SourceError(f"{run_dir}: the record settled instead of restoring its frozen state")
    if man["chunk"]["execute"] != protocol.CHUNK_EXECUTE or man != run["manifest"]:
        raise SourceError(f"{run_dir}: the run manifest is not the run's, or it ran another chunk length")
    sub = protocol.SUBSTEPS * protocol.SIM_FPS // protocol.POLICY_HZ
    n_policy = int(run["prototype"]["policy_steps"])
    with np.load(run_dir / "fields.npz", allow_pickle=False) as f:
        cmd = np.asarray(f["width_cmd_m"], dtype=float)
        planned = np.asarray(f["width_planned_m"], dtype=float)
    if len(cmd) != n_policy * sub:
        raise SourceError(f"{run_dir}: {len(cmd)} commanded substeps for {n_policy} policy steps")
    steps = cmd.reshape(n_policy, sub)
    if (steps != steps[:, :1]).any():
        raise SourceError(f"{run_dir}: a command changes inside a policy step")
    commands = steps[:, 0]
    dt = 1.0 / (protocol.SIM_FPS * protocol.SUBSTEPS)
    again = replay_limiter(commands, st["gripper"]["initial_width_m"], st["gripper"]["jaw_speed_cap_m_per_s"], dt, sub)
    if not np.array_equal(again, planned):
        raise SourceError(f"{run_dir}: the recorded commands do not give the recorded jaw setpoints")
    return {"dir": run_dir, "run": run, "manifest": man, "commands": commands,
            "run_json_sha256": frozen.file_sha256(run_dir / "run.json"),
            "fields_sha256": frozen.file_sha256(run_dir / "fields.npz")}


class ReplayPolicy(Policy):
    """Gives back the record's command of each policy step. It declares the record's track and limit reading, so the
    runner builds the same touch signal and the run manifest stays the record's; it reads neither."""

    def __init__(self, commands, policy_hz, track, reads_limit, source_policy):
        self.commands = [float(c) for c in commands]
        self.policy_hz = float(policy_hz)
        self.uses_touch = track == "touch"
        self.privileged = track == "privileged"
        self.reads_limit = bool(reads_limit)
        self.source_policy = source_policy
        self.asked = 0

    def reset(self):
        self.asked = 0

    def act(self, obs):
        x = obs.t_s * self.policy_hz
        p = int(round(x))
        if abs(x - p) > 1e-6 or not 0 <= p < len(self.commands):
            raise ValueError(f"no recorded command at t = {obs.t_s} s")
        self.asked += 1
        return Action(jaw_width_m=self.commands[p])

    def record(self):
        return {"replay_of": self.source_policy, "commands": len(self.commands), "asked": self.asked,
                "commands_sha256": signature.signature(self.commands)}


def replay_settings(src, variant, *, frozen_dir, card, mesh, device=None, graph=True, max_sim_s=None,
                    print_every_steps=15):
    """The runner's settings `s` of the replay: the record's frozen-row settings, then the variant's ke or iterations."""
    run, st = src["run"], src["run"]["settings"]
    row_src = st["frozen_start"]["row"]
    try:
        row, set_sha = freeze.load_frozen_row(frozen_dir, row_src["task"], row_src["cell"], row_src["row_id"])
    except (KeyError, ValueError, OSError, frozen.FrozenSetChanged) as exc:
        raise SourceError(str(exc)) from exc
    if row != row_src or set_sha != st["frozen_start"]["set_sha256"]:
        raise SourceError(f"{row['row_id']}: the record's row or frozen set is not {frozen_dir}'s")
    c = cards.load_card(card)
    if c["sha256"] != row["card_sha256"] or c["sha256"] != st["object"]["card_sha256"]:
        raise SourceError(f"{card} is not the card {row['row_id']} was frozen and run with")
    ke, iterations = e4.variant_values(variant)
    touch = st["control"].get("touch") or {}
    s = {
        "card": str(card), "mesh": str(mesh), "device": device, "use_graph": graph,
        "iterations": iterations, "fps": st["solver"]["fps"], "substeps": st["solver"]["substeps"],
        "solver_steps": st["solver"]["solver_steps_per_frame"] // st["solver"]["substeps"],
        "contact_ke": ke, "contact_kd": st["contact"]["kd"], "soft_contact_gap_m": st["contact"]["soft_contact_gap_m"],
        "friction_epsilon_m_s": st["solver"]["friction_epsilon_m_s"], "fast_math": st["solver"]["fast_math"],
        "pad_threshold_n": st["fields"]["pad_threshold_n"], "policy_hz": st["control"]["policy_hz"],
        "jaw_speed_cap_m_per_s": st["gripper"]["jaw_speed_cap_m_per_s"],
        "settle_frames": st["settle"]["frames"], "start_state": "restore", "settled_dir": None,
        "start_row": row["row_id"], "yaw_deg": row["yaw_jitter_deg"], "initial_width_m": row["start_width_m"],
        "pad_clearance_m": row["pad_clearance_m"], "plan": freeze.TASK_PLANS[row["task"]],
        # run_episode's defaults; only the prototype plan reads them.
        "wait_s": 0.1, "close_s": 0.5, "lift_s": 1.0, "hold_s": 0.8, "lift_m": 0.03,
        "touch_seed": row["touch_seed"], "touch_statistic": touch.get("statistic", protocol.TOUCH_STATISTIC),
        "max_sim_s": max_sim_s, "print_every_steps": print_every_steps,
        "cameras": False, "cam_spp": 9, "cam_shadows": True, "cam_save_steps": [], "cam_bench": 0,
        "record_video": False, "save_images": False, "barrier_dir": None, "barrier_n": 1,
        "frozen_row": row, "frozen_dir": str(frozen_dir), "frozen_set_sha256": set_sha,
        "limit": run["limit"], "manifest": src["manifest"],
    }
    if "n21" in st:
        s["n21"] = st["n21"]
    s["replay"] = {
        "variant": variant,
        "contact_ke_factor": ke / protocol.CONTACT_KE_N_PER_M,
        "iteration_factor": iterations / protocol.SOLVER_ITERATIONS,
        "nominal": {"contact_ke_n_per_m": st["contact"]["ke_n_per_m"], "iterations": st["solver"]["iterations"]},
        "commands": "open-loop: the record's width command of every policy step (fields.npz width_cmd_m)",
        "source_run": str(src["dir"]),
        "source_run_json_sha256": src["run_json_sha256"],
        "source_fields_sha256": src["fields_sha256"],
        "source_evaluation_signature": run["evaluation_signature"],
        "source_start_key_sha256": run["start_state"]["key_sha256"],
        "source_policy": src["manifest"]["policy"],
        "source_gpu": run["device"]["gpu"],
    }
    return s


def device_name(device):
    import warp as wp

    return wp.get_device(device).name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="a finished frozen-row run folder (the record)")
    ap.add_argument("--variant", required=True, choices=e4.VARIANTS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frozen-dir", default="frozen")
    ap.add_argument("--cards", help="card folder (default FROZEN_DIR/cards)")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--require-gpu", help=f"refuse another device than this (headline: {protocol.ROBUST_DEVICE})")
    ap.add_argument("--allow-other-device", action="store_true",
                    help="probes only: replay on another device type than the record's")
    ap.add_argument("--max-sim-s", type=float, help="probes only: stop early; the replay has no verdict")
    ap.add_argument("--print-every-steps", type=int, default=15)
    a = ap.parse_args(argv)
    try:
        src = load_source(a.source)
        row = src["run"]["settings"]["frozen_start"]["row"]
        card = Path(a.cards or Path(a.frozen_dir) / freeze.CARD_DIR) / f"{row['card_id']}.toml"
        s = replay_settings(src, a.variant, frozen_dir=a.frozen_dir, card=card, mesh=a.mesh, device=a.device,
                            graph=a.graph, max_sim_s=a.max_sim_s, print_every_steps=a.print_every_steps)
    except (SourceError, OSError, KeyError) as exc:
        ap.error(str(exc))
    import newton
    import warp as wp

    if (newton.__version__, wp.__version__) != (protocol.NEWTON_VERSION, protocol.WARP_VERSION):
        ap.error(f"E4 replays on Newton {protocol.NEWTON_VERSION} and Warp {protocol.WARP_VERSION}")
    gpu, source_gpu = device_name(a.device), s["replay"]["source_gpu"]
    if a.require_gpu and gpu != a.require_gpu:
        ap.error(f"this device is {gpu}, the replay needs {a.require_gpu}")
    if gpu != source_gpu and not a.allow_other_device:
        ap.error(f"the record ran on {source_gpu}, this device is {gpu}: replay it on the same GPU type")
    s["replay"].update(gpu=gpu, same_device_type=gpu == source_gpu, probe=bool(a.max_sim_s))
    policy = ReplayPolicy(src["commands"], s["policy_hz"], src["manifest"]["track"], src["manifest"]["reads_limit"],
                          src["manifest"]["policy"])
    from .episode import run_episode

    Path(a.out).mkdir(parents=True, exist_ok=False)
    run = run_episode(s, policy, a.out)
    out = {"variant": a.variant, "row": row["row_id"], "policy": src["manifest"]["policy"], "gpu": gpu,
           "same_device_type": gpu == source_gpu, "asked": policy.asked,
           "placed": run["result"].get("placed"), "F_jaw_max_n": run["result"]["F_jaw_max_n"]}
    if a.variant == e4.CONTROL:
        out["max_force_diff_to_record_n"] = e4.force_difference(a.source, a.out)
    print("REPLAY", json.dumps(out, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
