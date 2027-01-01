"""Run manifest of a policy run: what the policy is, what it reads, its track and chunk.

`run_manifest.json` sits next to the run's records. A run without a valid manifest is refused. `reads_limit` decides
whether the run's records may be re-scored on the CPU after the limits change: only a policy that does
not read `limit_n` may be.
"""

import json
from pathlib import Path

from .. import protocol, signature

FILE_NAME = "run_manifest.json"
POLICY_FAILED = 3   # run_episode.py's exit code when the policy failed, not the machine; the launchers write it into FAILED
KEYS = ("policy", "code_commit", "checkpoint_sha256", "inputs", "reads_limit", "track", "normalization", "seed",
        "chunk")
# Inputs a run may declare; the privileged ones only in the privileged track.
STANDARD_INPUTS = ("sim_time_s", "robot.gripper_width_m", *protocol.OBS_CAMERAS, protocol.OBS_LIMIT_KEY)
TOUCH_INPUT = "touch.jaw_force_n"
PRIVILEGED_INPUTS = ("force.jaw_normal_n", "object.grade_index")


def track_of(policy) -> str:
    if getattr(policy, "privileged", False):
        return "privileged"
    return "touch" if getattr(policy, "uses_touch", False) else "standard"


def chunk_problem(c):
    """What is wrong with the chunk of a manifest or a model card; None when nothing is. `per_prediction` is there only when a policy
    that is asked at every step answers more than one step from one prediction."""
    if not (isinstance(c, dict) and set(c) - {"per_prediction"} == {"predict", "execute"} and all(type(v) is int for v in c.values())):
        return "chunk must be {predict, execute} as integers, and per_prediction where a prediction answers several steps"
    if not 1 <= c["execute"] <= c["predict"] <= protocol.CHUNK_PREDICT_MAX:
        return f"chunk must satisfy 1 <= execute <= predict <= {protocol.CHUNK_PREDICT_MAX}"
    if "per_prediction" in c and not (c["execute"] == 1 < c["per_prediction"] <= c["predict"]):
        return "chunk: per_prediction is 2 to predict, with execute 1"
    return None


def builtin(policy, *, code_commit: str, chunk_execute: int = 1, seed: int = 0) -> dict:
    """The manifest of a scripted policy of this package: its checkpoint is its class name and parameters, or its `rule` where a
    parameter follows from what the row gives it, so that the policy has one checkpoint on all rows."""
    track = track_of(policy)
    params = {k: v for k, v in vars(policy).items() if isinstance(v, (int, float, str, bool, type(None)))}
    inputs = ["sim_time_s", "robot.gripper_width_m"]
    if getattr(policy, "reads_limit", False):
        inputs.append(protocol.OBS_LIMIT_KEY)
    if track in ("touch", "privileged") and getattr(policy, "uses_touch", False):
        inputs.append(TOUCH_INPUT)
    if track == "privileged":
        inputs.extend(getattr(policy, "privileged_inputs", PRIVILEGED_INPUTS[:1]))
    return {
        "policy": type(policy).__name__,
        "code_commit": code_commit,
        "checkpoint_sha256": signature.signature({"policy": type(policy).__name__, "parameters": getattr(policy, "rule", None) or params}),
        "inputs": inputs,
        "reads_limit": bool(getattr(policy, "reads_limit", False)),
        "track": track,
        "normalization": None,
        "seed": int(seed),
        "chunk": {"predict": int(chunk_execute), "execute": int(chunk_execute)},
    }


def learned(policy, *, code_commit: str, chunk_execute: int = protocol.CHUNK_EXECUTE) -> dict:
    """The manifest of a trained policy (dp-vision, dp-touch): its checkpoint hash, training seed and what it reads."""
    track = track_of(policy)
    if track == "privileged":
        raise ValueError("a learned baseline reads no privileged input")
    if policy.train_seed is None:
        raise ValueError(f"{policy.name}: the checkpoint does not say its training seed (train_config.json)")
    return {
        "policy": policy.name,
        "code_commit": code_commit,
        "checkpoint_sha256": policy.checkpoint_sha256,
        "inputs": [*STANDARD_INPUTS, *([TOUCH_INPUT] if track == "touch" else [])],
        "reads_limit": True,
        "track": track,
        "normalization": dict(policy.normalization),
        "seed": int(policy.train_seed),
        "chunk": {"predict": int(policy.horizon), "execute": int(chunk_execute),
                  **({"per_prediction": int(policy.runs)} if getattr(policy, "runs", 1) > 1 else {})},
    }


def problems(m) -> list:
    """Everything wrong with a manifest; empty when it is valid."""
    if not isinstance(m, dict):
        return ["the manifest is not a mapping"]
    out = [f"missing {k}" for k in KEYS if k not in m]
    out += [f"unknown key {k}" for k in m if k not in KEYS]
    if out:
        return out
    if m["track"] not in protocol.TRACKS:
        out.append(f"track must be one of {', '.join(protocol.TRACKS)}")
    if not isinstance(m["reads_limit"], bool):
        out.append("reads_limit must be true or false")
    if not signature.is_hex64(m["checkpoint_sha256"]):
        out.append("checkpoint_sha256 must be 64 hex digits")
    if not isinstance(m["code_commit"], str) or not m["code_commit"]:
        out.append("code_commit must name the policy code's commit")
    inputs = m["inputs"]
    if not isinstance(inputs, list) or not all(isinstance(v, str) for v in inputs):
        out.append("inputs must be a list of observation keys")
    else:
        allowed = set(STANDARD_INPUTS)
        if m["track"] in ("touch", "privileged"):
            allowed.add(TOUCH_INPUT)
        if m["track"] == "privileged":
            allowed.update(PRIVILEGED_INPUTS)
        out += [f"input {v} is not allowed in the {m['track']} track" for v in inputs if v not in allowed]
        if isinstance(m["reads_limit"], bool) and m["reads_limit"] != (protocol.OBS_LIMIT_KEY in inputs):
            out.append("reads_limit must say whether limit_n is among the inputs")
    if chunk_problem(m["chunk"]):
        out.append(chunk_problem(m["chunk"]))
    if type(m["seed"]) is not int:
        out.append("seed must be an integer")
    return out


def check(m) -> dict:
    found = problems(m)
    if found:
        raise ValueError("run manifest: " + "; ".join(found))
    return m


def write(out_dir, m) -> str:
    """Write the manifest into the run folder and return its signature (it goes into the evaluation signature)."""
    check(m)
    Path(out_dir, FILE_NAME).write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    return signature.signature(m)


def load(path) -> dict:
    return check(json.loads(Path(path).read_text()))
