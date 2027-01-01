"""Freezing the evaluation start states, stage 1: candidates, CPU gates and the settle jobs.

A cell with rows of its own draws candidate start settings from seeds `seed_base + i` in seed order (tasks.py).
A candidate becomes rows by the cell's object rule (cycle: accepted setting k gives object k mod n; each: one row per
object) and grasp rule (central: the drawn Train grasp; ga_s: accepted setting k takes GA-S setting k mod 8).
The invalid-start rules of the declaration run in two stages:

- here, on the CPU and on the nominal pick point: the start TCP clearance, the arm plan's IK gates (3) and, for GA-S
  rows, the pad box against the plate (4);
- after the GPU settle (stage 2): the settle gate (2), and the same IK and pad gates again on the settled centre,
  which the frozen arm plan follows (scene.ARM_PATH).

Stage 1 lists the settle jobs. A settle job is one candidate and one object: the arm stands at the start pose S, more
than `scene.ARM_PATH.min_object_clearance_m` from the object, so the settled state does not depend on the grasp
setting, and one settle serves whichever object and GA-S setting the candidate takes after stage 2. Every object of
the cell is settled for every listed candidate: the accepted ones, the ones rejected on the CPU (stage 3 checks them
again on the settled centre) and a few spares past the last accepted one, so a rejection after the settle shifts the
later rows without another GPU round in the usual case.
Rows are never chosen or changed by a policy's result.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import frozen, meshes, protocol, scene, spec, tasks
from .runner import arm_ik, arm_plan, cards, gripper, n21_rows, plate_cell
from .runner.cameras import design_to_runner

TASK_PLANS = {"PG-T2": "pgt2_full", "PG-T3": "pgt3_full"}
STAGE1_SCHEMA = "b7-stage1-v1"
SETTLE_JOB_SCHEMA = "b7-settle-job-v1"


def spares(n: int) -> int:
    """Spare candidates settled past the last accepted one: 5 % of the cell, at least 2."""
    return max(2, math.ceil(0.05 * n))


def cells_with_rows():
    """(task, cell) of every cell with rows of its own, in declaration order: drawn, or on the start settings of another cell."""
    return [(t, c) for t in tasks.TASKS for c in t.cells if c.rows_from is None and (c.starts_from or c.seed_base is not None)]


def find_cell(task_id: str, cell_name: str):
    t = tasks.task(task_id.upper())
    for c in t.cells:
        if c.name == cell_name:
            if c.rows_from is not None or (c.seed_base is None and c.starts_from is None):
                raise ValueError(f"{t.id} {c.name} re-scores {c.rows_from} and has no rows of its own")
            return t, c
    raise KeyError(f"{t.id} has no cell {cell_name!r}")


def objects_of(cell) -> list:
    by_id = {o.id: o for o in tasks.TOFU}
    return [by_id[o] for o in cell.objects]


def ga_s_settings(t):
    return spec.fixed_settings(t.grasp_factors)


# ----- Candidate start settings -----


def draw_setting(cell, i: int) -> dict:
    """Candidate i of a cell: the start setting drawn from seed `seed_base + i`.

    The draws, their order and the rounding are those of n21_rows.draw_row, so the same seed gives the
    same values in both; the grasp is the Train draw, which a GA-S cell replaces by its fixed setting.
    """
    if not 0 <= i < protocol.CELL_SEED_BAND:
        raise ValueError(f"{cell.name}: candidate {i} is outside the seed band of {protocol.CELL_SEED_BAND}")
    seed = cell.seed_base + i
    row = n21_rows.draw_row(seed, f"seed-{seed}")
    row.pop("row_id")
    return row


def setting_id(t, cell, k: int) -> str:
    return f"{t.id.lower()}-{cell.name.replace('_', '-')}-{k:03d}"


def rows_for(t, cell, setting: dict, k: int) -> list:
    """The rows accepted start setting k gives: objects by the cell's rule, grasp by its kind."""
    objs = objects_of(cell)
    if cell.object_rule == "each":
        chosen = objs
    elif cell.object_rule == "cycle":
        chosen = [objs[k % len(objs)]]
    else:
        raise ValueError(f"unknown object rule {cell.object_rule!r}")
    grasp = {f.name: setting[f.name] for f in t.grasp_factors}
    ga_s = None
    if cell.grasp == "ga_s":
        settings = ga_s_settings(t)
        ga_s = k % len(settings)
        grasp = dict(settings[ga_s].values)
    elif cell.grasp != "central":
        raise ValueError(f"unknown grasp kind {cell.grasp!r}")
    sid = setting_id(t, cell, k)
    out = []
    for o in chosen:
        asset = meshes.load(o.mesh.id)
        row_id = sid if len(objs) == 1 or cell.object_rule == "cycle" else f"{sid}-{o.grade.lower()}"
        out.append({
            "row_id": row_id, "task": t.id, "cell": cell.name, "seed": setting["seed"],
            "species": o.species, "grade": o.grade, "card_id": o.card.id, "card_sha256": None,
            "mesh_id": setting["mesh_id"], "mesh_sha256": setting["mesh_sha256"],
            "axis_scale": setting["axis_scale"], "rest_mesh_sha256": setting["rest_mesh_sha256"],
            "E_scale": setting["E_scale"], "yaw_jitter_deg": setting["yaw_jitter_deg"],
            "pick_xy_jitter_m": setting["pick_xy_jitter_m"],
            "mass_kg": meshes.mass_kg(asset, setting["axis_scale"], o.card.density_kg_m3), "mu": o.card.mu,
            "width_across_m": setting["width_across_m"], "start_width_m": setting["start_width_m"],
            **grasp, "ga_s_setting": ga_s, "start_setting_id": sid,
            "start_pose": setting["start_pose"], "front_camera": setting["front_camera"], "light": setting["light"],
            "noise_seed": setting["noise_seed"], "touch_seed": setting["touch_seed"],
        })
    return out


# ----- Grasp pose and arm plan of a row (runner frame) -----


def grasp_pose(row, centre_xy=None):
    """tool0 at the grasp: over the object centre, shifted along the turned pad width, pads down, turned by the
    row's approach yaw about the vertical (scene.ARM_PATH). `centre_xy` is the runner-frame object centre; by default
    the row's nominal pick point. With approach yaw 0 this is n21_rows.row_grasp."""
    xy = design_to_runner((*row["pick_xy_jitter_m"], 0.0))[:2] if centre_xy is None else np.asarray(centre_xy, float)
    turn = gripper.rot_z(math.radians(row["approach_yaw_deg"]))
    # Design +y along the pad width is runner -x; the offset turns with the gripper.
    offset = turn @ np.array([-row["lateral_offset_m"], 0.0, 0.0])
    p = np.array([xy[0] + offset[0], xy[1] + offset[1],
                  row["pad_clearance_m"] + gripper.pad_reach_below_tool0(row["width_across_m"])])
    return p, gripper.quat_from_matrix(turn @ gripper.rot_x(np.pi))


def row_plan(row, centre_xy=None, fps=protocol.SIM_FPS):
    """The full episode path of a row from its start pose S.

    S, position and orientation, does not depend on the grasp setting: the plan turns S by the start yaw on top of
    the grasp orientation, so the approach yaw is taken out of the start yaw here and the search segment turns the
    tool into it. With approach yaw 0 (Train, GA-P) this is n21_rows.row_plan.
    """
    grasp_p, grasp_q = grasp_pose(row, centre_xy)
    pose = row["start_pose"]
    return arm_plan.full_path_plan(grasp_p, grasp_q, task=row["task"], fps=fps,
                                   start_offset_m=n21_rows.start_tool0_m(pose) - grasp_p,
                                   start_yaw_rad=pose["yaw_offset_rad"] - math.radians(row["approach_yaw_deg"]))


# ----- Rule (4): the closed pad boxes against the plate -----


def _box_corners(p, r, half):
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    return p + (signs * half) @ r.T


def _box_points(p, r, half, n=(4, 8, 2)):
    """Points on a box surface grid, for the floor test (a pad crossing the floor top shows a point inside)."""
    axes = [np.linspace(-h, h, k + 1) for h, k in zip(half, n)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    on_face = np.any(np.isclose(np.abs(g), half), axis=1)
    return p + g[on_face] @ r.T


def _obb_overlap(pa, ra, ha, pb, rb, hb, eps=1e-12):
    """Separating-axis test of two oriented boxes (centres, rotation matrices with the box axes as columns, halves)."""
    t = pb - pa
    axes = [ra[:, i] for i in range(3)] + [rb[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            c = np.cross(ra[:, i], rb[:, j])
            if np.linalg.norm(c) > 1e-9:
                axes.append(c / np.linalg.norm(c))
    for a in axes:
        sa = sum(ha[i] * abs(a @ ra[:, i]) for i in range(3))
        sb = sum(hb[i] * abs(a @ rb[:, i]) for i in range(3))
        if abs(t @ a) > sa + sb + eps:
            return False
    return True


def pad_plate_check(plan, fps=protocol.SIM_FPS):
    """Rule (4): the pad boxes closed to the narrowest width may not overlap the plate floor or a rim box at any frame
    of the arm path. Returns (ok, first problem or None, smallest pad height above the floor top [m])."""
    pieces = plate_cell.pieces()
    floor = next(p for p in pieces if p.name == "plate_floor")
    rims = [(np.array(p.centre), gripper.rot_z(p.yaw_rad), np.array(p.half)) for p in pieces if p.name.startswith("rim_")]
    fc, (fr, _, fh) = np.array(floor.centre), floor.half
    half = 0.5 * np.array(gripper.PAD_BOX_SIZE_M)
    lowest = math.inf
    n = int(round(plan.duration_s * fps))
    for k in range(n + 1):
        t = min(k / fps, plan.duration_s)
        p, q = plan.tool0_at(t)
        for side, (pp, pq) in zip(("left", "right"), gripper.pad_world_poses(p, q, gripper.WIDTH_CLOSED_M)):
            r = gripper.matrix_from_quat(pq)
            corners = _box_corners(pp, r, half)
            lowest = min(lowest, float(corners[:, 2].min()))
            if corners[:, 2].min() <= fc[2] + fh:
                pts = _box_points(pp, r, half)
                inside = (np.hypot(pts[:, 0] - fc[0], pts[:, 1] - fc[1]) <= fr) & (np.abs(pts[:, 2] - fc[2]) <= fh)
                if inside.any():
                    return False, f"frame {k} ({plan.phase_at(t)}): {side} pad in the plate floor", lowest
            centre_reach = np.linalg.norm(half)
            for rc, rr, rh in rims:
                if np.linalg.norm(pp - rc) > centre_reach + np.linalg.norm(rh):
                    continue
                if _obb_overlap(pp, r, half, rc, rr, rh):
                    return False, f"frame {k} ({plan.phase_at(t)}): {side} pad in a rim box", lowest
    return True, None, lowest


# ----- CPU gates of one row -----


def cpu_gates(row, centre_xy=None, keep_plan=False):
    """The invalid-start rules that need no simulation, on a row and an object centre. Returns (ok, reason, values).

    With `keep_plan`, a passing row's values carry its frozen arm plan record under "arm_record".
    """
    values = {}
    try:
        plan = row_plan(row, centre_xy)
    except ValueError as exc:
        return False, f"arm plan: {exc}", values
    try:
        solved = arm_ik.solve_plan(plan, fps=protocol.SIM_FPS)
        arm_ik.check_speed(solved)
    except arm_ik.PlanNotSolvable as exc:
        return False, f"rule (3) IK: {exc}", values
    values.update(elbow_up_margin_min_m=round(solved["elbow_up_margin_min_m"], 9),
                  clearance_min_m=round(solved["clearance_min_m"], 9),
                  max_joint_speed_rad_s=round(solved["max_joint_speed_rad_s"], 9),
                  arm_plan_hash=plan.plan_hash())
    if row["ga_s_setting"] is not None:
        ok, why, lowest = pad_plate_check(plan)
        values["closed_pad_lowest_z_m"] = round(lowest, 9)
        if not ok:
            return False, f"rule (4) pad box: {why}", values
    if keep_plan:
        values["arm_record"] = {"row_id": row["row_id"], "task": row["task"], **arm_ik.frozen_record(plan, solved)}
    return True, None, values


# ----- Stage 1: pre-selection and settle jobs -----


def settle_job(row) -> dict:
    """What a settle depends on: the object, its per-row physics and placement, the start width and S.

    The grasp fields are left out: the pads stand at S during the settle, far from the object. A row on the start setting of
    another cell has that cell's job.
    """
    keep = ("task", "cell", "seed", "species", "grade", "card_id", "mesh_id", "mesh_sha256", "axis_scale",
            "rest_mesh_sha256", "E_scale", "yaw_jitter_deg", "pick_xy_jitter_m", "mass_kg", "mu", "width_across_m",
            "start_width_m", "start_pose")
    cell = tasks.task(row["task"]).cell(row["cell"])
    job = {**{k: row[k] for k in keep}, "cell": cell.starts_from or cell.name}
    job["schema"] = SETTLE_JOB_SCHEMA
    job["settle_id"] = f"{row['task'].lower()}-{job['cell'].replace('_', '-')}-s{row['seed']}-{row['card_id']}"
    return job


def preselect(t, cell, n=None, extra=None, log=None):
    """Stage 1 of one cell: accept start settings in seed order on the CPU gates until `n` (the cell's count) are
    accepted, then list `extra` spare candidates (spares(n) by default) whose gates are not decided yet.
    The settle jobs cover every candidate up to the last spare whose start pose is valid, rejected ones included.

    Each: a setting is dropped for every object when any of its rows fails (rule 6 of PG-T3).
    """
    if cell.starts_from is not None:
        raise ValueError(f"{t.id} {cell.name} uses the start settings of {cell.starts_from} and draws none")
    n = cell.start_settings if n is None else n
    extra = spares(n) if extra is None else extra
    if extra < 0:
        raise ValueError(f"spare candidates cannot be negative ({extra})")
    accepted, rejected, values = [], [], {}
    i = 0
    while len(accepted) < n:
        if i >= protocol.CELL_SEED_BAND:
            raise RuntimeError(f"{t.id} {cell.name}: the seed band ran out after {len(accepted)} of {n} settings")
        seed, k = cell.seed_base + i, len(accepted)
        problem, row_values = None, {}
        try:
            setting = draw_setting(cell, i)
        except ValueError as exc:
            problem = f"start pose: {exc}"
        else:
            for row in rows_for(t, cell, setting, k):
                ok, why, v = cpu_gates(row)
                row_values[row["row_id"]] = v
                if not ok:
                    problem = why
                    break
        if problem is None:
            accepted.append({"candidate": i, "seed": seed, "k": k})
            values[str(seed)] = row_values
        else:
            rejected.append({"candidate": i, "seed": seed, "as_k": k, "reason": problem})
        if log:
            log(f"{t.id} {cell.name} candidate {i} seed {seed}: "
                + ("accepted as k=%d" % k if problem is None else f"rejected ({problem})"))
        i += 1
    spare = [{"candidate": j, "seed": cell.seed_base + j} for j in range(i, min(i + extra, protocol.CELL_SEED_BAND))]
    jobs = []
    # Stage 3 walks every candidate up to the last row, so a candidate rejected here is settled too: it is checked
    # again on its settled centre, and a rejection after the settle can shift it to another k (GA-S setting).
    for c in sorted(accepted + rejected + spare, key=lambda c: c["candidate"]):
        try:
            setting = draw_setting(cell, c["candidate"])
        except ValueError:
            continue  # the start TCP is too close: stage 3 rejects it without a settle
        # Settle every object of the cell for every listed candidate: the object a cycle cell gives a candidate
        # depends on how many were accepted before it, which the settle gate can still change.
        # In a cycle cell, acceptance index j gives object j (mod n), so j = the object's place picks it.
        for j, o in enumerate(objects_of(cell)):
            row = next(r for r in rows_for(t, cell, setting, j) if r["card_id"] == o.card.id)
            jobs.append(settle_job(row))
    return {
        "schema": STAGE1_SCHEMA, "task": t.id, "cell": cell.name, "seed_base": cell.seed_base,
        "start_settings": n, "object_rule": cell.object_rule, "grasp": cell.grasp,
        "rollout_declaration_sha256": spec.rollout_declaration_hash(t),
        "accepted": accepted, "rejected": rejected, "spares": spare, "gate_values": values,
        "settle_jobs": [j["settle_id"] for j in jobs],
    }, jobs


def stage1_paths(out_dir, t, cell):
    d = Path(out_dir) / t.id.lower()
    return d / f"{cell.name}.stage1.json", d / f"{cell.name}.settle_jobs.jsonl"


def write_stage1(out_dir, t, cell, n=None, extra=None, log=None):
    pre, jobs = preselect(t, cell, n=n, extra=extra, log=log)
    summary_path, jobs_path = stage1_paths(out_dir, t, cell)
    entry = frozen.write_rows(jobs, jobs_path)
    pre["settle_jobs_file"] = entry
    summary_path.write_text(json.dumps(pre, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return pre


def grade_cards(base_card, out_dir):
    """Write one card per declared object from a species card: the card's name and [material].E become the grade's.

    Every other value the runner reads must already equal the declaration (tasks.py), or nothing is written.
    Returns {card_id: (path, sha256)}.
    """
    import re

    from .runner.cards import tomllib  # tomllib, or tomli before Python 3.11

    text = Path(base_card).read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    base = cards.load_card(base_card)
    out = {}
    for o in tasks.TOFU:
        c = o.card
        want = {"nu": c.nu, "density_kg_m3": c.density_kg_m3, "k_damp": c.k_damp, "mu": c.mu,
                "particle_radius_m": c.particle_radius_m, "mesh_sha256": o.mesh.sha256}
        diff = {k: (base[k], v) for k, v in want.items() if not (base[k] == v or (isinstance(v, float)
                                                                                  and math.isclose(base[k], v, rel_tol=1e-3)))}
        if raw["name"] != o.species or diff:
            raise ValueError(f"{base_card}: not the declared {o.species} card: {diff or raw['name']}")
        body = re.sub(r'(?m)^name = ".*"$', f'name = "{c.id}"', text, count=1)
        body = re.sub(r"(?m)^E = .*$", f"E = {c.E_pa!r}    # [Pa] the declared {o.grade} value (tasks.py), {c.E_status}",
                      body, count=1)
        header = (f"# Grade card {c.id} ({o.grade_name}), written by `python -m spaceai_benchmark.freeze cards` from\n"
                  f"# {Path(base_card).name} (sha256 {base['sha256']}): name and [material].E set to the declaration\n"
                  f"# (tasks.py, E {c.E_pa:.0f} Pa, {c.E_status}); every other value is the source card's.\n")
        path = Path(out_dir) / f"{c.id}.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(header + body, encoding="utf-8")
        got = cards.load_card(path)
        if got["name"] != c.id or got["E_pa"] != c.E_pa:
            raise ValueError(f"{path}: the grade values did not take")
        out[c.id] = (str(path), got["sha256"])
    return out


# ----- Stage 3: the frozen rows from the settle results -----

FROZEN_SET_SCHEMA = "physgraspbench-frozen-set-v1"
STATE_DIR, SETTLE_DIR, ARM_DIR, CARD_DIR = "state", "settle", "arm", "cards"


class NeedSettles(RuntimeError):
    """Stage 3 reached candidates that stage 2 has not settled; `settle_ids` lists what to run next."""

    def __init__(self, message, settle_ids):
        super().__init__(message)
        self.settle_ids = settle_ids


def settle_result(frozen_dir, settle_id):
    """The stage 2 result of a settle job, after checking its state file; None when the job has not run."""
    path = Path(frozen_dir) / SETTLE_DIR / settle_id / "settle.json"
    if not path.exists():
        return None
    res = json.loads(path.read_text(encoding="utf-8"))
    state = Path(frozen_dir) / STATE_DIR / res["state_file"]
    if res["settle_id"] != settle_id or frozen.file_sha256(state) != res["state_sha256"]:
        raise frozen.FrozenSetChanged(f"{settle_id}: the settle result does not match {state}")
    return res


def _card_sha256(frozen_dir, card_id):
    return cards.load_card(Path(frozen_dir) / CARD_DIR / f"{card_id}.toml")["sha256"]


def build_on_starts(t, cell, frozen_dir) -> dict:
    """Stage 3 of a cell on the start settings of another one, whose row file is there: its rows again, each with the share of the
    limit this cell gives. The settled states and arm plans are the same files."""
    d = Path(frozen_dir) / t.id.lower()
    source = d / f"{cell.starts_from}.jsonl"
    if not source.exists():
        raise NeedSettles(f"{t.id} {cell.name}: {cell.starts_from} is not built yet, and its start settings are used again", [])
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    out = [{**r, "row_id": setting_id(t, cell, k), "cell": cell.name, "given_share": cell.given_share} for k, r in enumerate(rows)]
    return {"task": t.id, "cell": cell.name, "rollout_declaration_sha256": spec.rollout_declaration_hash(t),
            "rows_file": frozen.write_rows(out, d / f"{cell.name}.jsonl"), "starts_from": cell.starts_from}


def build_cell(t, cell, frozen_dir, n=None, log=None):
    """Stage 3 of one cell: accept start settings in seed order on every invalid-start rule, the settle gate and
    the IK and pad gates on the settled centre, until `n` are accepted; write the row file, the rejected candidates
    next to it, and one arm plan file per row. Raises NeedSettles when a candidate has no settle result yet."""
    if cell.starts_from is not None:
        return build_on_starts(t, cell, frozen_dir)
    frozen_dir = Path(frozen_dir)
    n = cell.start_settings if n is None else n
    rows_out, arms, rejected = [], [], []
    i = 0
    while len(rows_out) < n * (len(cell.objects) if cell.object_rule == "each" else 1):
        if i >= protocol.CELL_SEED_BAND:
            raise RuntimeError(f"{t.id} {cell.name}: the seed band ran out")
        seed = cell.seed_base + i
        k = len({r["start_setting_id"] for r in rows_out})
        try:
            setting = draw_setting(cell, i)
        except ValueError as exc:
            rejected.append({"candidate": i, "seed": seed, "as_k": k, "reason": f"start pose: {exc}"})
            i += 1
            continue
        rows = rows_for(t, cell, setting, k)
        missing = [settle_job(r)["settle_id"] for r in rows if settle_result(frozen_dir, settle_job(r)["settle_id"]) is None]
        if missing:
            raise NeedSettles(f"{t.id} {cell.name}: candidate {i} (seed {seed}) has no settle result", missing)
        problem, done = None, []
        for row in rows:
            res = settle_result(frozen_dir, settle_job(row)["settle_id"])
            if res.get("card_sha256") != _card_sha256(frozen_dir, row["card_id"]):
                raise frozen.FrozenSetChanged(f"{res['settle_id']} settled with another {row['card_id']} card")
            if not res["passed"]:
                problem = f"rule (2) settle gate: {res['gate']}"
                break
            ok, why, v = cpu_gates(row, centre_xy=res["settled_centre_xy_m"], keep_plan=True)
            if not ok:
                problem = f"{why} (settled centre)"
                break
            arm = v.pop("arm_record")
            arm_file = f"{ARM_DIR}/{row['row_id']}.json"
            done.append(({**row, "card_sha256": _card_sha256(frozen_dir, row["card_id"]),
                          "nominal_pose": res["nominal_pose"], "settled_pose": res["settled_pose"],
                          "settled_centre_xy_m": res["settled_centre_xy_m"],
                          "settled_state_file": f"{STATE_DIR}/{res['state_file']}",
                          "settled_state_sha256": res["state_sha256"], "arm_plan_file": arm_file,
                          "gates": {**v, "settle": res["gate"]}}, arm))
        if problem is None:
            for row, arm in done:
                path = frozen_dir / row["arm_plan_file"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(arm, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
                row["arm_plan_sha256"] = frozen.file_sha256(path)
                rows_out.append(row)
        else:
            rejected.append({"candidate": i, "seed": seed, "as_k": k, "reason": problem})
        if log:
            log(f"{t.id} {cell.name} candidate {i} seed {seed}: " + (f"rows k={k}" if problem is None else problem))
        i += 1
    d = frozen_dir / t.id.lower()
    entry = frozen.write_rows(rows_out, d / f"{cell.name}.jsonl")
    rej = frozen.write_rows(rejected, d / f"{cell.name}.rejected.jsonl")
    return {"task": t.id, "cell": cell.name, "rollout_declaration_sha256": spec.rollout_declaration_hash(t),
            "rows_file": entry, "rejected_file": rej, "last_candidate": i - 1}


def write_manifest(frozen_dir, cells):
    """The frozen set's manifest: cards, then each cell's row file and rejected file; its hash is the frozen set
    hash of the rollout signature (row files carry the settled state and arm plan hashes of every row).

    Of the declaration only the part that decides a rollout is in it, item 1 of the rollout signature: a change of the
    judge or of a text leaves the frozen set as it is. cells/ carries the hash of the whole declaration."""
    frozen_dir = Path(frozen_dir)
    body = {
        "schema": FROZEN_SET_SCHEMA,
        "cards": {o.card.id: _card_sha256(frozen_dir, o.card.id) for o in tasks.TOFU},
        "cells": sorted(cells, key=lambda c: (c["task"], c["cell"])),
        "complete": sorted((c["task"], c["cell"]) for c in cells) == sorted((t.id, c.name) for t, c in cells_with_rows()),
    }
    from .signature import signature

    body["frozen_set_sha256"] = signature({k: body[k] for k in ("schema", "cards", "cells")})
    (frozen_dir / "manifest.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return body


def load_frozen_row(frozen_dir, task_id, cell_name, row_id):
    """One row of the frozen set after checking the manifest's row file; returns (row, frozen_set_sha256)."""
    frozen_dir = Path(frozen_dir)
    man = json.loads((frozen_dir / "manifest.json").read_text(encoding="utf-8"))
    if man.get("schema") != FROZEN_SET_SCHEMA:
        raise ValueError(f"{frozen_dir}: not a frozen set")
    entry = next((c for c in man["cells"] if (c["task"], c["cell"]) == (task_id, cell_name)), None)
    if entry is None:
        raise KeyError(f"the frozen set has no {task_id} {cell_name}")
    for row in frozen.read_rows(frozen_dir / task_id.lower() / entry["rows_file"]["file"], entry["rows_file"]):
        if row["row_id"] == row_id:
            return row, man["frozen_set_sha256"]
    raise KeyError(f"no row {row_id} in {task_id} {cell_name}")


def row_number(frozen_dir, row) -> int:
    """The place of a frozen row in the file of its cell, from 0."""
    lines = (Path(frozen_dir) / row["task"].lower() / f"{row['cell']}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["row_id"] for line in lines if line].index(row["row_id"])


def pending_jobs(frozen_dir, shard=(0, 1)):
    """Every listed settle job without a settle result, cell by cell in declaration order: (jobs file, job).

    `shard` (k, n) keeps the jobs whose place in the full ordered list is k mod n, so n machines or GPUs can share
    the list without running a job twice.
    """
    frozen_dir = Path(frozen_dir)
    out = []
    place = -1
    for t, c in cells_with_rows():
        summary, jobs_path = stage1_paths(frozen_dir, t, c)
        if not summary.exists():
            continue
        entry = json.loads(summary.read_text(encoding="utf-8"))["settle_jobs_file"]
        for job in frozen.read_rows(jobs_path, entry):
            place += 1
            if place % shard[1] != shard[0]:
                continue
            if not (frozen_dir / SETTLE_DIR / job["settle_id"] / "settle.json").exists():
                out.append((jobs_path, job))
    return out


def run_settles(frozen_dir, mesh, gpus, per_gpu, python="python", limit=None, log=print, shard=(0, 1)):
    """Stage 2 on this machine: run the pending settle jobs, `per_gpu` processes on each GPU, until none is left."""
    import os
    import shutil
    import subprocess
    import time

    frozen_dir = Path(frozen_dir)
    todo = pending_jobs(frozen_dir, shard)[:limit]
    slots = [g for g in gpus for _ in range(per_gpu)]
    running = {}
    failed = []
    t0 = time.time()
    done = 0
    while todo or running:
        while todo and len(running) < len(slots):
            busy = list(running.values())
            gpu = next(g for g in slots if busy.count(g) < slots.count(g))
            jobs_path, job = todo.pop(0)
            out = frozen_dir / SETTLE_DIR / job["settle_id"]
            if out.exists():
                shutil.rmtree(out)  # an interrupted attempt of this job: no settle.json was written
            out.parent.mkdir(parents=True, exist_ok=True)
            log_path = frozen_dir / SETTLE_DIR / f"{job['settle_id']}.log"
            cmd = [python, "-m", "spaceai_benchmark.runner.run_episode",
                   "--settle-job", f"{jobs_path}#{job['settle_id']}",
                   "--card", str(frozen_dir / CARD_DIR / f"{job['card_id']}.toml"), "--mesh", str(mesh),
                   "--device", "cuda:0", "--settled-dir", str(frozen_dir / STATE_DIR), "--out", str(out)]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
            proc = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env)
            running[proc] = gpu
        time.sleep(2)
        for proc in [p for p in running if p.poll() is not None]:
            gpu = running.pop(proc)
            done += 1
            if proc.returncode != 0:
                failed.append(proc.args[proc.args.index("--settle-job") + 1])
            log(f"[settle] {done} done, {len(failed)} failed, {len(running)} running, {len(todo)} left, "
                f"{(time.time() - t0) / 60:.1f} min")
    return failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("cards", help="write the grade cards of the declaration from a species card")
    pc.add_argument("base_card", type=Path)
    pc.add_argument("--out", default=Path("frozen/cards"), type=Path)
    p1 = sub.add_parser("plan", help="stage 1: candidates, CPU gates and settle jobs of one cell or of all")
    p1.add_argument("--task", help="PG-T2 or PG-T3 (all cells with rows when left out)")
    p1.add_argument("--cell")
    p1.add_argument("--out", default="frozen", type=Path)
    p1.add_argument("--extra", type=int, help="spare candidates past the last accepted one (default max(2, 5 %% of "
                                              "the cell)); raise it when `build` stops with NEED")
    p1.add_argument("--quiet", action="store_true")
    pb = sub.add_parser("build", help="stage 3: frozen rows, rejected candidates, arm plans and the manifest")
    pb.add_argument("--task")
    pb.add_argument("--cell")
    pb.add_argument("--frozen", default=Path("frozen"), type=Path)
    pb.add_argument("--out", type=Path, help="ignored; the row file goes to FROZEN/<task>/<cell>.jsonl")
    pb.add_argument("--quiet", action="store_true")
    ps = sub.add_parser("settle", help="stage 2 on this machine: run the pending settle jobs on local GPUs")
    ps.add_argument("--frozen", default=Path("frozen"), type=Path)
    ps.add_argument("--mesh", default=Path(__file__).parent / "data" / "meshes" / "tofu_piece.npz", type=Path)
    ps.add_argument("--gpus", default="0", help="comma-separated GPU indices")
    ps.add_argument("--per-gpu", type=int, default=1, help="processes per GPU")
    ps.add_argument("--limit", type=int, help="run at most this many jobs")
    ps.add_argument("--python", default="python")
    ps.add_argument("--shard", default="0/1", help="K/N: run only the jobs whose place in the list is K mod N")
    a = ap.parse_args(argv)
    if a.cmd == "settle":
        shard = tuple(int(v) for v in a.shard.split("/"))
        print(f"{len(pending_jobs(a.frozen, shard))} pending settle jobs in shard {a.shard}")
        failed = run_settles(a.frozen, a.mesh, [int(g) for g in a.gpus.split(",")], a.per_gpu, a.python, a.limit,
                             shard=shard)
        print(json.dumps({"failed": failed}))
    if a.cmd in ("build", "plan") and bool(a.task) != bool(a.cell):
        ap.error("give --task and --cell together, or neither")
    if a.cmd == "build":
        todo = [find_cell(a.task, a.cell)] if a.task else cells_with_rows()
        done = []
        man_path = a.frozen / "manifest.json"
        if man_path.exists():
            done = [c for c in json.loads(man_path.read_text())["cells"]
                    if (c["task"], c["cell"]) not in {(t.id, c2.name) for t, c2 in todo}]
        need = []
        for t, c in todo:
            try:
                done.append(build_cell(t, c, a.frozen, log=None if a.quiet else print))
            except NeedSettles as exc:
                print(f"NEED {t.id} {c.name}: {exc}")
                need += exc.settle_ids
        if not done:
            print(json.dumps({"complete": False, "cells": [], "need_settles": need}))
            return
        man = write_manifest(a.frozen, done)
        print(json.dumps({"complete": man["complete"], "frozen_set_sha256": man["frozen_set_sha256"],
                          "cells": [(c["task"], c["cell"], c["rows_file"]["rows"]) for c in man["cells"]],
                          "need_settles": need}))
    if a.cmd == "cards":
        print(json.dumps(grade_cards(a.base_card, a.out), indent=1))
    if a.cmd == "plan":
        todo = [find_cell(a.task, a.cell)] if a.task else [(t, c) for t, c in cells_with_rows() if c.starts_from is None]
        for t, c in todo:
            pre = write_stage1(a.out, t, c, extra=a.extra, log=None if a.quiet else print)
            print(json.dumps({"task": t.id, "cell": c.name, "accepted": len(pre["accepted"]),
                              "rejected": len(pre["rejected"]), "spares": len(pre["spares"]),
                              "settle_jobs": len(pre["settle_jobs"])}))


if __name__ == "__main__":
    main()
