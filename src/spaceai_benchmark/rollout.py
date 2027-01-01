"""The rollout signature of an evaluation run: its ten parts as the release declares them, and as a run used them.

`release_parts` builds the parts from the declarations, the protocol and the frozen set, for one task and one limit
given to the policy. `run_parts` builds the same parts from what a frozen-row run wrote in run.json. A run made under
the release's settings gives equal parts, so equal signatures; any setting the run changed shows as another
signature. Neither function guesses a value: a part that needs a PENDING protocol value must be given it.

The signature depends on the limit given, so a release has one rollout signature per task and given limit:
PG-T2 gives each grade its own limit (one per grade), PG-T3 gives every row the same ascending list (one per task).
"""

import json
from pathlib import Path

from . import frozen, limits, protocol, scene, scoring_config, signature, spec, tasks
from .runner import gripper, plate_cell, robot_meshes, tofu_look

# The plan each task's rows run (freeze.TASK_PLANS), and the name that plan carries in run.json.
TASK_PLANS = {"PG-T2": "pgt2_full", "PG-T3": "pgt3_full"}
PLAN_NAMES = {"PG-T2": "full_path_pgt2_carry_10cm", "PG-T3": "full_path_pgt3_carry_10cm"}
GRIPPER_MODEL = "kinematic_pads_and_links_2f140_urdf_chain"
HOLD_RULE = protocol.JAW_MOTION
START_RULE = "restore the row's settled state; evaluation does not settle again"
FIRST_COMMAND = "the start width: min(open width, width across the closing axis + START_WIDTH_MARGIN_M)"
TOUCH_MODEL_KEYS = ("sigma_n", "quantum_n", "delay_steps", "statistic", "window")


class NotAReleaseRun(ValueError):
    """A run that cannot carry a rollout signature: not a frozen-set row, or cut short."""


def _task(task_id):
    if task_id not in TASK_PLANS:
        raise ValueError(f"{task_id} runs no rollouts of its own (PG-T1 re-scores PG-T2 records)")
    return tasks.task(task_id)


def task_declaration(task_id) -> str:
    """Item 1: the hash of the declaration's rollout part (instruction, time cap, route, stages, early failure)."""
    return spec.rollout_declaration_hash(_task(task_id))


def _manifest(frozen_dir) -> dict:
    frozen_dir = Path(frozen_dir)
    man = json.loads((frozen_dir / "manifest.json").read_text(encoding="utf-8"))
    if man.get("schema") != "physgraspbench-frozen-set-v1":
        raise ValueError(f"{frozen_dir}: not a frozen set")
    return man


def task_rows(frozen_dir, task_id) -> dict:
    """Every frozen row of the task's cells, by row id, after checking each row file against the manifest."""
    frozen_dir = Path(frozen_dir)
    rows = {}
    for c in _manifest(frozen_dir)["cells"]:
        if c["task"] == task_id:
            for row in frozen.read_rows(frozen_dir / task_id.lower() / c["rows_file"]["file"], c["rows_file"]):
                rows[row["row_id"]] = row
    if not rows:
        raise ValueError(f"the frozen set has no {task_id} rows")
    return rows


def _plan_set(plans) -> str:
    return signature.signature({"arm_plans": plans})


def arm_plan_set_sha256(frozen_dir, task_id) -> str:
    """The hash of the task's arm plan set: every row id of its cells with its arm plan file's sha256."""
    return _plan_set({k: r["arm_plan_sha256"] for k, r in task_rows(frozen_dir, task_id).items()})


def card_ids(task_id) -> list:
    """The force cards a task's rows use, in id order."""
    return sorted({o for c in _task(task_id).cells for o in c.objects})


def _cards(man, task_id) -> dict:
    out = {}
    for card in card_ids(task_id):
        if man["cards"].get(card) is None:
            raise ValueError(f"the frozen set has no card file for {card}")
        out[card] = man["cards"][card]
    return out


def gripper_part() -> dict:
    """Item 5 as the release declares it: the model's constants, its stroke, speed cap and start width rule."""
    return {
        "model": GRIPPER_MODEL,
        "constants_sha256": gripper.constants_record()["sha256"],
        "link_mesh_sha256": {k: v for k, v in sorted(robot_meshes.MESH_SHA256.items())
                             if k.startswith("robotiq_2f140/")},
        "width_range_m": [max(0.0, gripper.WIDTH_CLOSED_M), gripper.WIDTH_OPEN_M],
        "jaw_speed_cap_m_per_s": protocol.JAW_SPEED_CAP_M_PER_S,
        "start_width_margin_m": protocol.START_WIDTH_MARGIN_M,
    }


def policy_part(chunk_execute) -> dict:
    """Item 6: what the policy may read, at what rate, how its chunks run and what holds between its steps."""
    if chunk_execute is None:
        raise ValueError("the chunk execute count is PENDING (protocol.CHUNK_EXECUTE); give the run's to compare")
    return {
        "obs_state_keys": list(protocol.OBS_STATE_KEYS),
        "cameras": list(protocol.OBS_CAMERAS),
        "image_hw": [protocol.IMAGE_HEIGHT, protocol.IMAGE_WIDTH],
        "limit_key": protocol.OBS_LIMIT_KEY,
        "policy_hz": protocol.POLICY_HZ,
        "chunk_execute": int(chunk_execute),
        "chunk_predict_max": protocol.CHUNK_PREDICT_MAX,
        "first_command": FIRST_COMMAND,
        "hold": HOLD_RULE,
        "response_timeout_s": protocol.POLICY_RESPONSE_TIMEOUT_S,
    }


def reset_part(task_id) -> dict:
    """Item 7: how an episode starts, and the task's rule for its early failures (the list is in item 1)."""
    return {
        "start": START_RULE,
        "settle_frames": scene.SETTLE.frames,
        "settle_gate": {"rest_force_tolerance": protocol.REST_FORCE_TOLERANCE, "com_speed_max_m_s": 1.0e-3},
        "early_failure_rule": dict(_task(task_id).contract.notes)["early failure"],
    }


def touch_model() -> dict:
    """The touch sensor model without its per-row seed, in the form TouchSensor.record writes it."""
    return {"sigma_n": protocol.TOUCH_NOISE_SIGMA_N, "quantum_n": protocol.TOUCH_QUANTUM_N,
            "delay_steps": protocol.TOUCH_DELAY_POLICY_STEPS, "statistic": protocol.TOUCH_STATISTIC,
            "window": "one policy interval"}


def sensors_part(look) -> dict:
    """Item 9: the touch model, the camera and lighting declarations every row's draws come from, and the look of the
    pictures (`tofu_look.declared`)."""
    return {
        "touch_key": protocol.TOUCH_KEY,
        "touch_model": touch_model(),
        "cameras_sha256": signature.signature({"cameras": spec.plain(scene.CAMERAS)}),
        "lighting_sha256": signature.signature({"lighting": spec.plain(scene.LIGHTING)}),
        "camera_rule": scene.SCENE.camera_rule,
        "look": look,
    }


def limit_part(limit_n) -> dict:
    """Item 10: the limit given to the policy; the limits file decides nothing else of a rollout."""
    return {"limit_n": [float(v) for v in limit_n] if isinstance(limit_n, (list, tuple)) else float(limit_n)}


def release_limits(limits_path, task_id) -> dict:
    """Every limit a release run of the task gives: {card id: limit part}, and {"card id at share": limit part} for the cells that
    give a share of it."""
    t = _task(task_id)
    data, _ = limits.load(limits_path)
    by_id = {o.id: o for o in t.objects}
    out = {}
    for card in card_ids(task_id):
        o = by_id[card]
        # As run_episode.given_limit: the grades of the task's objects of the same species.
        grades = tuple(x.grade for x in t.objects if x.species == o.species)
        for share in sorted({c.given_share for c in t.cells if c.rows_from is None and card in c.objects}, reverse=True):
            value = limits.given_to_policy(data, t.force_limit.shape, o.species, o.grade, grades, share)
            out[card if share == 1.0 else f"{card} at {share:g}"] = limit_part(value)
    return out


def release_parts(task_id, frozen_dir, limit_given, chunk_execute=protocol.CHUNK_EXECUTE) -> dict:
    """The ten parts of a release run of `task_id` that gives the policy `limit_given` (a limit part)."""
    man = _manifest(frozen_dir)
    return {
        "task_declaration": task_declaration(task_id),
        "solver_contact": scoring_config.solver_contact_sha256(),
        "scene_and_arm_plans": {"cell_sha256": signature.signature({"cell": plate_cell.record()}),
                                "arm_plan_set_sha256": arm_plan_set_sha256(frozen_dir, task_id)},
        "frozen_set": man["frozen_set_sha256"],
        "gripper": gripper_part(),
        "policy_interface": policy_part(chunk_execute),
        "reset_and_termination": reset_part(task_id),
        "force_cards": _cards(man, task_id),
        "sensors": sensors_part(tofu_look.declared()),
        "limit_given": dict(limit_given),
    }


def release_signatures(frozen_dir, limits_path, chunk_execute=protocol.CHUNK_EXECUTE, task_ids=tuple(TASK_PLANS)):
    """The release's rollout signatures: {task: {card id: signature}} for every card of the task's rows."""
    out = {}
    for task_id in task_ids:
        out[task_id] = {card: signature.rollout_signature(release_parts(task_id, frozen_dir, given, chunk_execute))
                        for card, given in release_limits(limits_path, task_id).items()}
    return out


# ----- From a run -----


def run_parts(run: dict, frozen_dir, protocol_problems=()) -> dict:
    """The ten parts of a frozen-row run, from its run.json and the frozen set it names.

    `protocol_problems` lists the run's solver and contact settings that differ from the scoring configuration
    (tools/runner_to_record.protocol_mismatches); with any, solver_contact is the hash of the run's own settings, so
    the signature differs from the release's.
    """
    st = run["settings"]
    if run.get("replay") or st.get("replay"):
        raise NotAReleaseRun("the run is an E4 replay of a record, not an evaluation run")
    fs = st.get("frozen_start")
    if not fs:
        raise NotAReleaseRun("the run is not a frozen-set row (settings.frozen_start is missing)")
    row = fs["row"]
    task_id = row["task"]
    t = _task(task_id)
    plan = run["prototype"]["arm_plan"]["name"]
    if plan != PLAN_NAMES[task_id]:
        raise NotAReleaseRun(f"the run flew plan {plan}, a {task_id} row runs {PLAN_NAMES[task_id]}")
    pol_hz = st["control"]["policy_hz"]
    steps = run["prototype"]["policy_steps"]
    if steps * protocol.SIM_FPS != t.episode_frames * pol_hz:
        raise NotAReleaseRun(f"the run took {steps} policy steps, the {task_id} time cap is {t.episode_frames} "
                             f"frames at {protocol.SIM_FPS} fps")
    if run["start_state"]["mode"] != "restore":
        raise NotAReleaseRun(f"the run's start state was {run['start_state']['mode']}, a release run restores it")
    if run.get("limit") is None:
        raise NotAReleaseRun("the run gave the policy no limit")

    man = _manifest(frozen_dir)
    if fs["set_sha256"] != man["frozen_set_sha256"]:
        raise NotAReleaseRun(f"the run used frozen set {fs['set_sha256'][:12]}, {frozen_dir} is "
                             f"{man['frozen_set_sha256'][:12]}")
    cards = _cards(man, task_id)
    obj = st["object"]
    # The run's own card hash takes the place of the frozen one, so a run with another card shows.
    cards[obj["card"]] = obj["card_sha256"]

    rows = task_rows(frozen_dir, task_id)
    if row["row_id"] not in rows:
        raise NotAReleaseRun(f"{row['row_id']} is not a row of the frozen set")
    plans = {k: r["arm_plan_sha256"] for k, r in rows.items()}
    # The runner checked the arm plan file against the row it ran; a row that differs from the frozen one shows here.
    if row != rows[row["row_id"]]:
        plans[row["row_id"]] = signature.signature({"changed_row": row})

    g = st["gripper"]
    expected_width = min(gripper.WIDTH_OPEN_M, row["width_across_m"] + protocol.START_WIDTH_MARGIN_M)
    margin = protocol.START_WIDTH_MARGIN_M if g["initial_width_m"] == expected_width else (
        {"initial_width_m": g["initial_width_m"], "width_across_m": row["width_across_m"]})
    gripper_run = {
        "model": g["model"],
        "constants_sha256": g["constants_sha256"],
        "link_mesh_sha256": g["link_mesh_sha256"],
        "width_range_m": g["width_range_m"],
        "jaw_speed_cap_m_per_s": g["jaw_speed_cap_m_per_s"],
        "start_width_margin_m": margin,
    }

    man_run = run["manifest"]
    policy = policy_part(man_run["chunk"]["execute"])
    policy["policy_hz"] = pol_hz
    policy["hold"] = st["control"]["hold"]

    reset = reset_part(task_id)
    reset["settle_frames"] = st["settle"]["frames"]

    sensors = sensors_part(st.get("look"))
    touch = st["control"].get("touch")
    if touch is not None:
        sensors["touch_model"] = {k: touch.get(k, "mean" if k == "statistic" else None) for k in TOUCH_MODEL_KEYS}

    given = run["limit"]
    solver_contact = scoring_config.solver_contact_sha256() if not protocol_problems else signature.signature(
        {"solver": st["solver"], "contact": st["contact"], "engine": st["engine"]})
    return {
        "task_declaration": task_declaration(task_id),
        "solver_contact": solver_contact,
        "scene_and_arm_plans": {"cell_sha256": signature.signature({"cell": st["cell"]}),
                                "arm_plan_set_sha256": _plan_set(plans)},
        "frozen_set": fs["set_sha256"],
        "gripper": gripper_run,
        "policy_interface": policy,
        "reset_and_termination": reset,
        "force_cards": cards,
        "sensors": sensors,
        "limit_given": limit_part(given["limit_n"]),
    }


def run_signature(run: dict, frozen_dir, protocol_problems=()) -> str:
    """The rollout signature of a frozen-row run."""
    return signature.rollout_signature(run_parts(run, frozen_dir, protocol_problems))
