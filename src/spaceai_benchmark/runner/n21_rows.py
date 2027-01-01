"""The ten paired N21 development settings, independent of grade, task, policy and limits."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from .. import frozen, meshes, protocol, scene, tasks
from . import arm_ik, arm_plan, gripper
from .cameras import design_to_runner

DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "n21"
FILENAME = "start_conditions.jsonl"
ARM_FILENAME = "arm_plans.jsonl"
ARM_TASKS = ("PG-T2", "PG-T3")
FIRST_SEED = 21_000
ROW_IDS = tuple(f"n21-{i:02d}" for i in range(1, 11))
WIDTH_MARGIN_M = 0.030


def start_tool0_m(pose):
    """Start TCP in the runner frame; pan about the plate-centre bearing, height in robot-base coordinates."""
    cx, cy = scene.PLATE.centre_xy_m
    angle = math.atan2(cy, cx) + pose["pan_sign"] * pose["pan_offset_rad"]
    r = pose["base_radius_m"]
    return design_to_runner((r * math.cos(angle) - scene.PICK_XY_M[0],
                             r * math.sin(angle) - scene.PICK_XY_M[1],
                             pose["height_m"] - scene.PLATE.floor_top_z_m))


def uniform(rng, low, high):
    """Round the affine draw once, matching the frozen rows on hosts with or without hardware FMA."""
    return float(Fraction(high - low) * Fraction(float(rng.random())) + Fraction(low))


def draw_fields(rng, draws):
    return {d.field: uniform(rng, d.low, d.high) for d in draws}


def nested_fields(rng, draws):
    return {k.split(".")[1]: v for k, v in draw_fields(rng, draws).items()}


def generate():
    return [draw_row(FIRST_SEED + i, row_id) for i, row_id in enumerate(ROW_IDS)]


def row_grasp(row, pad_clearance_m=None):
    """tool0 at the grasp, runner frame: over the row's pick point, shifted along the pad width, pads down."""
    xy = design_to_runner((*row["pick_xy_jitter_m"], 0.0))[:2]
    clearance = row["pad_clearance_m"] if pad_clearance_m is None else pad_clearance_m
    grasp_p = np.array([xy[0] - row["lateral_offset_m"], xy[1],  # design +y along the pad width is runner -x
                        clearance + gripper.pad_reach_below_tool0(row["width_across_m"])])
    return grasp_p, gripper.quat_from_matrix(gripper.rot_x(np.pi))


def row_plan(row, task, fps=60):
    """The full episode path of a row: from its start pose S to the grasp, then the task's fixed waypoints."""
    grasp_p, grasp_q = row_grasp(row)
    pose = row["start_pose"]
    return arm_plan.full_path_plan(grasp_p, grasp_q, task=task, fps=fps, start_offset_m=start_tool0_m(pose) - grasp_p,
                                   start_yaw_rad=pose["yaw_offset_rad"])


def solve_arm(plan, row_id, task, fps=60):
    """Joint values for a row's plan at `fps`, with the gates (elbow up, cell clearance, limits, 180 deg/s)."""
    solved = arm_ik.solve_plan(plan, fps=fps)
    arm_ik.check_speed(solved)
    return {"row_id": row_id, "task": task, **arm_ik.frozen_record(plan, solved)}


def generate_arm_plans(rows):
    return [solve_arm(row_plan(row, task), row["row_id"], task) for row in rows for task in ARM_TASKS]


# The objects PG-T3 demonstration seeds take in turn.
PG_T3_GRADES = tasks.PG_T3.contract.training_objects


def demo_grade(seed):
    """The object of a PG-T3 demonstration seed: the three grades in turn from the first seed of the band."""
    first, last = protocol.demo_seed_band("PG-T3")
    if not first <= seed <= last:
        raise ValueError(f"{seed} is not a PG-T3 demonstration seed, {first} to {last}")
    return PG_T3_GRADES[(seed - first) % len(PG_T3_GRADES)]


def demo_limit_fraction(seed):
    """The fraction of the true limits a demonstration gives its policy, drawn from its seed."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 1])))
    return uniform(rng, *protocol.DEMO_LIMIT_FRACTION)


def demo_limit_band(seed):
    """The band of protocol.DEMO_LIMIT_BANDS_PG_T2 a PG-T2 demonstration seed is in, 0 for the lowest limits."""
    return int(np.searchsorted(protocol.DEMO_LIMIT_BANDS_PG_T2[1:-1], demo_limit_fraction(seed), side="right"))


def demo_seed_used(seed):
    """Whether a PG-T3 demonstration seed drew a fraction the training data uses (protocol.DEMO_LIMIT_FRACTION_PG_T3)."""
    lo, hi = protocol.DEMO_LIMIT_FRACTION_PG_T3
    return lo <= demo_limit_fraction(seed) <= hi


def draw_row(seed, row_id):
    """One start setting of the training distribution, drawn from `seed` (N21 rows, PG-T2 and PG-T3 demonstrations)."""
    asset = meshes.load("tofu_piece")
    rng = np.random.Generator(np.random.PCG64(seed))
    physics = draw_fields(rng, tasks.PER_ROW_PHYSICS)
    scale = {axis: physics[f"axis_scale.{axis}"] for axis in meshes.AXES}
    vertices = meshes.rest_mesh(asset, scale)
    meshes.check_rest_mesh(asset, vertices, scale)
    width = meshes.width_across_m(asset, scale)
    xy = [physics[f"pick_xy_jitter_m[{axis}]"] for axis in ("x", "y")]
    grasp = {f.name: uniform(rng, *f.train) for f in tasks.GRASP_FACTORS}
    pose = nested_fields(rng, scene.START_POSE_DRAWS)
    # The side is still drawn so later fields keep their values, but the pan goes to +y: from -y the straight search
    # path crosses the photo box's back panel (arm_ik gate).
    rng.choice([-1, 1])
    pose["pan_sign"] = 1
    clearance = np.linalg.norm(start_tool0_m(pose)[:2] - design_to_runner((*xy, 0))[:2])
    if clearance < scene.ARM_PATH.min_object_clearance_m:
        raise ValueError(f"{row_id}: start TCP too close to pick point")
    return {
        "row_id": row_id, "seed": seed, "mesh_id": asset.id, "mesh_sha256": asset.sha256,
        "axis_scale": scale, "rest_mesh_sha256": meshes.rest_mesh_sha256(vertices, asset.tets),
        "E_scale": physics["E_scale"], "yaw_jitter_deg": physics["yaw_jitter_deg"],
        "pick_xy_jitter_m": xy, **grasp, "width_across_m": width,
        "start_width_m": min(gripper.WIDTH_OPEN_M, width + WIDTH_MARGIN_M), "start_pose": pose,
        "front_camera": nested_fields(rng, scene.CAMERAS[0].swing),
        "light": nested_fields(rng, scene.LIGHTING.direction_draws),
        "noise_seed": int(rng.integers(0, 2**32)), "touch_seed": int(rng.integers(0, 2**32)),
    }


def write(directory):
    rows = generate()
    entry = frozen.write_rows(rows, directory / FILENAME)
    arm_entry = frozen.write_rows(generate_arm_plans(rows), directory / ARM_FILENAME)
    manifest = {"schema": "n21-development-starts-v1", "rng": "numpy.PCG64",
                "seed_range": [FIRST_SEED, FIRST_SEED + len(ROW_IDS) - 1],
                "scope": "N21 development, shared across PG-T2/PG-T3, tofu G1/G2/G3 and both baselines",
                "revision": "start pan on the +y side only, so every row passes the arm plan gate; arm plan "
                            "gates rounded to 9 decimals, so the file reproduces on every machine",
                "start_conditions": entry, "arm_plans": arm_entry}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return entry


def load(directory=DIRECTORY):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["start_conditions"]
    if manifest["schema"] != "n21-development-starts-v1" or entry["file"] != FILENAME:
        raise ValueError("unknown N21 development start set")
    rows = frozen.read_rows(directory / FILENAME, entry)
    if tuple(r["row_id"] for r in rows) != ROW_IDS:
        raise ValueError("expected the ten N21 development rows in order")
    return {row["row_id"]: row for row in rows}, entry["sha256"]


def load_arm_plan(row_id, task, directory=DIRECTORY):
    """The frozen joint plan of one row and task, after checking the file against the manifest."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["arm_plans"]
    if entry["file"] != ARM_FILENAME:
        raise ValueError("unknown N21 arm plan file")
    for rec in frozen.read_rows(directory / ARM_FILENAME, entry):
        if (rec["row_id"], rec["task"]) == (row_id, task):
            return rec
    raise KeyError(f"no frozen arm plan for {row_id} {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="write reproducible rows and manifest to a directory")
    args = parser.parse_args()
    if args.write:
        print(json.dumps(write(args.write)))
    else:
        rows, digest = load()
        if list(rows.values()) != generate():
            raise ValueError("packaged N21 rows differ from the seeded draws")
        print(f"{len(rows)} verified N21 development rows, SHA-256 {digest}")


if __name__ == "__main__":
    main()
