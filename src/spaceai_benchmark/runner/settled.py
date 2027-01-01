"""Settled start state: settle once per start-state row, save it, and restore it instead of settling.

The settle is 240 frames, not recorded, with the arm at its start pose and the jaws at the start width.
Restoring writes every array that carries state from one substep to the next back into the same device arrays,
so the episode that follows is the one that would follow the settle in the same process.
What carries state was read from SolverVBD of Newton 1.8.0:
the particle positions and velocities and the body poses and velocities, in both states;
the solver's previous body poses, from which it takes the kinematic pads' motion;
and its first-step mask, which makes a new solver take the pads' previous pose from the current one.
The solver rebases the particle history from the incoming state every step, and the runner finds contacts again every
substep, so the plate contact carries nothing over; the contact penalty and history arrays are saved anyway, being small.
"""

import json
import math
from pathlib import Path

import numpy as np

from .. import signature

FORMAT = "spaceai-settled-state-v1"
STATE_FIELDS = ("particle_q", "particle_qd", "body_q", "body_qd")
SOLVER_FIELDS = (
    "body_q_prev",
    "_rigid_pose_rebaseline_mask",
    "_coupling_body_q_prev_snapshot",
    "_coupling_particle_q_prev_snapshot",
    "particle_q_prev",
    "pos_prev_collision_detection",
    "body_q_prev_collision_detection",
    "body_particle_contact_penalty_k",
    "body_body_contact_penalty_k",
    "body_body_contact_lambda",
    "_prev_contact_lambda",
    "_prev_contact_penalty_k",
    "_prev_contact_normal",
    "_prev_contact_frame",
    "_contact_history_reset_mask",
    "_contact_history_reset_pending",
)


def key_settings(row_id, settings, settle_frames, tool0_p, tool0_q):
    """Everything the settled state depends on: the row, engine, solver, contact, cell, object, gripper start and settle.

    The object part carries the card hash, the mesh file hash and the rest-mesh hash (the vertices and tets the engine
    gets, so a per-row axis scale changes the key), the material values and the placement;
    the solver part carries the iteration count, and the contact part ke, kd, mu and the gap.
    """
    g = settings["gripper"]
    return {
        "row": row_id,
        "engine": settings["engine"],
        "solver": settings["solver"],
        "contact": settings["contact"],
        "cell": settings["cell"],
        # The drawn arm adds bodies (no collision), so a state saved without it has other array shapes.
        "arm_drawn": settings.get("arm_drawn"),
        "object": settings["object"],
        "gripper": {"model": g["model"], "constants_sha256": g["constants_sha256"],
                    "link_mesh_sha256": g.get("link_mesh_sha256"),
                    "initial_width_m": g["initial_width_m"], "pad_clearance_m": g["pad_clearance_m"]},
        "settle": {"frames": int(settle_frames), "tool0_p_m": [float(v) for v in tool0_p],
                   "tool0_q_xyzw": [float(v) for v in tool0_q], "jaw": "start width, still"},
    }


def path_for(directory, row_id, key):
    return Path(directory) / f"{row_id}__{signature.signature(key)[:16]}.npz"


def saved_arrays(scene):
    """(name, warp array) of every saved array that exists in this scene."""
    import warp as wp

    out = []
    for tag, st in (("state0", scene.state0), ("state1", scene.state1)):
        for f in STATE_FIELDS:
            a = getattr(st, f, None)
            if isinstance(a, wp.array) and a.size > 0:
                out.append((f"{tag}.{f}", a))
    for f in SOLVER_FIELDS:
        a = getattr(scene.solver, f, None)
        if isinstance(a, wp.array) and a.size > 0:
            out.append((f"solver.{f}", a))
    return out


def capture(scene):
    """Host copies of every saved array, as {name: numpy array}."""
    import warp as wp

    wp.synchronize_device(scene.model.device)
    return {name: a.numpy().copy() for name, a in saved_arrays(scene)}


def save(path, scene, key, meta):
    """Write the settled state of `scene` with its key and the settle's measurements; never overwrites."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} exists; settled states are written once")
    arrays = capture(scene)
    header = {"format": FORMAT, "key": key, "key_sha256": signature.signature(key), "meta": meta,
              "arrays": sorted(arrays)}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, __header__=np.array(json.dumps(header, default=float)), **{n.replace(".", "__"): v for n, v in arrays.items()})
    tmp.rename(path)
    return header


def same_key(a, b):
    """Whether two keys as JSON holds them agree. Their floats may differ in the last digits: another CPU rounds a norm or a
    sine its own way, and a state settled on one machine must restore on any other."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_key(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same_key, a, b))
    if type(a) is type(b) is float:
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
    return a == b


def load(path, key):
    """Header and arrays of a settled-state file, after checking that it was made under `key`."""
    data = np.load(path, allow_pickle=False)
    header = json.loads(str(data["__header__"]))
    if header.get("format") != FORMAT:
        raise ValueError(f"{path}: not a settled-state file ({header.get('format')})")
    want = signature.signature(key)
    if header["key_sha256"] != want and not same_key(header["key"], json.loads(json.dumps(key, default=float))):
        raise ValueError(f"{path}: made under key {header['key_sha256'][:16]}, this episode needs {want[:16]}")
    arrays = {n: data[n.replace(".", "__")] for n in header["arrays"]}
    return header, arrays


def restore(scene, arrays):
    """Write saved arrays back into the scene's device arrays (same shapes and types), before the first substep."""
    import warp as wp

    present = dict(saved_arrays(scene))
    missing = sorted(set(present) - set(arrays))
    if missing:
        raise ValueError(f"settled state lacks {missing}")
    for name, a in present.items():
        v = arrays[name]
        if tuple(v.shape) != tuple(a.numpy().shape):
            raise ValueError(f"{name}: saved shape {v.shape} is not {a.numpy().shape}")
        a.assign(v)
    wp.synchronize_device(scene.model.device)
    return sorted(present)


def max_differences(a, b):
    """Largest absolute difference per array name present in both dicts (float arrays only)."""
    out = {}
    for name in sorted(set(a) & set(b)):
        x, y = np.asarray(a[name]), np.asarray(b[name])
        if x.shape != y.shape:
            out[name] = None
        elif x.dtype.kind == "f":
            out[name] = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.size else 0.0
        else:
            out[name] = float(np.count_nonzero(x != y))
    return out
