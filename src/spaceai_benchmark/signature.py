"""Signatures: hashes over the settings that can change a verdict.

There are two, so that a change of the force limits does not look like a change of the rollouts.
The rollout signature covers everything that decides the trajectory, and the limit given to the policy.
Each record carries it.
The scoring signature covers the scorer, its constants, the limits and the force cards used to score.
Each scored result carries it.
The limits file enters both by its numbers only: its name, its notes and how the limits were found are outside both.
Recording options, the device and wall-clock times are outside both.
"""

import hashlib
import json
import math
import re

# The ten parts of the rollout signature, in the order they are signed.
ROLLOUT_PARTS = (
    "task_declaration",       # task declaration hash: instruction template, time cap, stages, early failure
    "solver_contact",         # hash of the solver and contact settings (scoring_config.solver_contact_sha256)
    "scene_and_arm_plans",    # scene file hash and the hash of the arm plan set
    "frozen_set",             # frozen set hash: row files and settled states
    "gripper",                # gripper model constants sha256, width range, speed cap, start width rule
    "policy_interface",       # observation keys, resolution, rate, chunk execute count, first command, hold rule
    "reset_and_termination",  # settled-state restore and the three early failures
    "force_cards",            # hashes of the force cards
    "sensors",                # touch sensor model, camera and lighting rules
    "limit_given",            # the limit_n given to the policy, nothing else of its limits file
)

# The four parts of the scoring signature.
SCORING_PARTS = (
    "scorer",                 # scorer id and version
    "judge_constants",        # force window, contact threshold, contact-start cap, PG-T3 band, put-down constants
    "scoring_limits_sha256",  # the numbers the score takes from the limits file (limits.scoring_sha256), not the file
    "force_cards_sha256",     # sha256 over the force card hashes
)

# Keys that must not appear anywhere inside a signature's parts.
OUTSIDE_SIGNATURES = frozenset({
    "device", "gpu_name", "wall_time_s", "wall_s", "output_dir", "out_dir", "record_video", "video_on",
})

_HEX64 = re.compile(r"[0-9a-f]{64}")


def canonical(value):
    """A JSON text that is the same for equal settings: sorted keys, no spaces, floats in repr form."""

    def norm(v):
        if isinstance(v, float):
            if not math.isfinite(v):
                raise ValueError(f"setting is not finite: {v!r}")
            return {"__float__": repr(v)}
        if isinstance(v, dict):
            return {str(k): norm(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        if v is None or isinstance(v, (bool, int, str)):
            return v
        raise TypeError(f"setting of type {type(v).__name__} has no canonical form")

    return json.dumps(norm(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def signature(settings) -> str:
    """SHA-256 of the canonical form of `settings`, as 64 hex characters."""
    return hashlib.sha256(canonical(settings).encode("ascii")).hexdigest()


def is_hex64(value) -> bool:
    """Whether a value is a lower-case SHA-256 in hex."""
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _outside_keys(value, path=""):
    """Paths of keys inside `value` that belong outside the signatures."""
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            here = f"{path}.{k}" if path else str(k)
            if str(k) in OUTSIDE_SIGNATURES:
                found.append(here)
            found.extend(_outside_keys(v, here))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            found.extend(_outside_keys(v, f"{path}[{i}]"))
    return found


def _checked(kind: str, parts: dict, names: tuple) -> dict:
    """The parts as they are hashed, after checking that exactly the named parts are there."""
    if not isinstance(parts, dict):
        raise TypeError(f"{kind} signature parts must be a dict")
    missing = [n for n in names if n not in parts]
    extra = sorted(set(parts) - set(names))
    if missing or extra:
        raise ValueError(f"{kind} signature: missing parts {missing}, unknown parts {extra}")
    outside = _outside_keys(parts)
    if outside:
        raise ValueError(f"{kind} signature: settings outside the signatures were given: {outside}")
    # The kind is hashed too, so equal parts never give equal rollout and scoring signatures.
    return {"signature": kind, "version": 1, "parts": parts}


def rollout_parts_check(parts: dict):
    """Refuse rollout parts whose fixed-form items are malformed."""
    if not is_hex64(parts.get("solver_contact")):
        raise ValueError("rollout signature: solver_contact must be 64 hex")
    if not is_hex64(parts.get("frozen_set")):
        raise ValueError("rollout signature: frozen_set must be the frozen set sha256 (64 hex)")
    given = parts.get("limit_given")
    if not isinstance(given, dict) or set(given) != {"limit_n"}:
        raise ValueError("rollout signature: limit_given must hold limit_n alone")
    limit = given["limit_n"]
    values = limit if isinstance(limit, (list, tuple)) else [limit]
    if not values or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in values):
        raise ValueError("rollout signature: limit_n must be a positive number or a list of them")


def rollout_signature(parts: dict) -> str:
    """Signature of everything that decides a rollout, including the limit given to the policy."""
    body = _checked("rollout", parts, ROLLOUT_PARTS)
    rollout_parts_check(parts)
    return signature(body)


def scoring_signature(parts: dict) -> str:
    """Signature of how a record is scored: scorer, constants, the limits' numbers and force cards."""
    body = _checked("scoring", parts, SCORING_PARTS)
    for name in ("scoring_limits_sha256", "force_cards_sha256"):
        if not is_hex64(parts[name]):
            raise ValueError(f"scoring signature: {name} must be 64 hex")
    return signature(body)


class SignatureMismatch(Exception):
    """A record ran, or a result was scored, under other settings than the release."""


def check(record_signature: str, release_signature: str):
    """Raise SignatureMismatch when the two signatures differ."""
    if record_signature != release_signature:
        raise SignatureMismatch(f"record {record_signature[:12]} is not release {release_signature[:12]}")
