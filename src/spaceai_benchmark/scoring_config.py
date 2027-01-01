"""The force loop's scoring configuration, as shipped with the benchmark.

Every record and results file names the SHA-256 of this file's values, the parsed TOML as sorted, compact JSON:
comments and layout do not change it, and any changed value does.
"""

import hashlib
import json
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from . import protocol

DATA_DIR = Path(__file__).parent / "data" / "config"


def path(name: str = protocol.SCORING_CONFIG_FILE) -> Path:
    """Path of a shipped scoring configuration."""
    return DATA_DIR / name


def load(name: str = protocol.SCORING_CONFIG_FILE) -> dict:
    """Parsed values of a shipped scoring configuration."""
    return tomllib.loads(path(name).read_text(encoding="utf-8"))


def values_sha256(values: dict) -> str:
    """SHA-256 of the values (sorted, compact JSON, non-ASCII kept)."""
    text = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def solver_contact_sha256(values: dict = None) -> str:
    """Values hash of [solver] and [contact] alone, for the rollout signature: a changed value of [compare] or [check]
    changes no rollout. The jaw motion is in the signature by itself (rollout.policy_part)."""
    values = load() if values is None else values
    return values_sha256({k: values[k] for k in ("solver", "contact")})


def file_sha256(name: str = protocol.SCORING_CONFIG_FILE) -> str:
    """SHA-256 of the shipped file's bytes."""
    return hashlib.sha256(path(name).read_bytes()).hexdigest()


def protocol_mismatches(values: dict) -> list:
    """Protocol constants that disagree with the configuration, [compare] and [check] included."""
    solver, contact = values["solver"], values["contact"]
    compare, check, jaw = values.get("compare", {}), values.get("check", {}), values.get("jaw", {})
    s = "PENDING" if protocol.PASS_THRESHOLD_S is protocol.PENDING else protocol.PASS_THRESHOLD_S
    variants = [list(b) for b in protocol.DEPTH_ZERO_BAND_VARIANTS]
    pairs = (
        ("SIM_FPS", protocol.SIM_FPS, solver["fps"]),
        ("SOLVER_STEPS_PER_FRAME", protocol.SOLVER_STEPS_PER_FRAME, solver["substeps"]),
        # Versions before 5 recorded every solver step.
        ("SUBSTEPS", protocol.SUBSTEPS, solver.get("record_substeps", solver["substeps"])),
        ("SOLVER_ITERATIONS", protocol.SOLVER_ITERATIONS, solver["iterations"]),
        ("FAST_MATH", protocol.FAST_MATH, solver["enable_fast_math"]),
        ("RIGID_COMPLIANT_ALM", protocol.RIGID_COMPLIANT_ALM, solver["rigid_compliant_alm"]),
        ("CONTACT_KE_N_PER_M", protocol.CONTACT_KE_N_PER_M, contact["ke_n_per_m"]),
        ("CONTACT_KD", protocol.CONTACT_KD, contact["kd"]),
        ("CONTACT_GAP_M", protocol.CONTACT_GAP_M, contact["soft_contact_gap_m"]),
        ("FRICTION_EPSILON_M_S", protocol.FRICTION_EPSILON_M_S, contact["friction_epsilon_m_per_s"]),
        ("FULL_SURFACE_CONTACT", protocol.FULL_SURFACE_CONTACT, contact["rigid_soft_full_surface_contact"]),
        ("LOG_BARRIER", protocol.LOG_BARRIER, contact["rigid_soft_contact_use_log_barrier"]),
        ("DAT", protocol.DAT, contact["rigid_soft_enable_dat"]),
        # Versions before 6 do not name the jaw motion: at the speed cap to each command, then still.
        ("JAW_MOTION", protocol.JAW_MOTION, jaw.get("motion", "last command until the next policy step")),
        ("JAW_SPEED_CAP_M_PER_S", protocol.JAW_SPEED_CAP_M_PER_S, jaw.get("speed_cap_m_per_s", 0.1)),
        ("DEPTH_ZERO", protocol.DEPTH_ZERO, compare.get("zero")),
        ("DEPTH_BIN_MM", protocol.DEPTH_BIN_MM, compare.get("bin_mm")),
        ("DEPTH_ZERO_BAND_LO_N", protocol.DEPTH_ZERO_BAND_LO_N, compare.get("band_lo_n")),
        ("DEPTH_ZERO_BAND_HI_FRAC", protocol.DEPTH_ZERO_BAND_HI_FRAC, compare.get("band_hi_frac")),
        ("DEPTH_ZERO_MIN_BAND_POINTS", protocol.DEPTH_ZERO_MIN_BAND_POINTS, compare.get("min_band_points")),
        ("DEPTH_ZERO_BAND_VARIANTS", variants, compare.get("band_variants")),
        ("MATCH_FORCE_FLOOR_N", protocol.MATCH_FORCE_FLOOR_N, compare.get("f_floor_n")),
        ("PASS_THRESHOLD_S", s, check.get("s_log10")),
    )
    return [f"{name}: protocol {ours!r}, config {theirs!r}" for name, ours, theirs in pairs if ours != theirs]
