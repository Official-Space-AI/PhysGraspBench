"""The rollout signature of a frozen-row run: the same as the release's when the run kept the release settings."""

import copy
import json

import pytest

from spaceai_benchmark import freeze, protocol, rollout, scoring_config, signature
from spaceai_benchmark.runner import gripper, plate_cell, robot_meshes, tofu_look

from test_freeze import _base_card, _fake_settle
from test_limits import b3, write as write_limits


@pytest.fixture(scope="module")
def frozen_set(tmp_path_factory):
    """Two PG-T2 ga_p rows (G1, G2) built from fake settles, and a pilot limits file."""
    tmp = tmp_path_factory.mktemp("rollout")
    fz = tmp / "frozen"
    freeze.grade_cards(_base_card(tmp / "tofu.toml"), fz / freeze.CARD_DIR)
    t, cell = freeze.find_cell("PG-T2", "ga_p")
    _, jobs = freeze.preselect(t, cell, n=2, extra=0)
    for j in jobs:
        _fake_settle(fz, j)
    out = freeze.build_cell(t, cell, fz, n=2)
    freeze.write_manifest(fz, [out])
    rows = freeze.frozen.read_rows(fz / "pg-t2" / "ga_p.jsonl", out["rows_file"])
    return fz, rows, write_limits(tmp, b3())


def _run(fz, row, limits_path, chunk_execute=1):
    """A run.json as the runner writes it for a frozen row under the release settings (the parts the signature
    reads)."""
    given = rollout.release_limits(limits_path, row["task"])[row["card_id"]]
    set_sha = json.loads((fz / "manifest.json").read_text())["frozen_set_sha256"]
    return {
        "settings": {
            "engine": {"newton": protocol.NEWTON_VERSION, "warp": protocol.WARP_VERSION},
            "solver": {"name": "VBD"}, "contact": {"ke_n_per_m": protocol.CONTACT_KE_N_PER_M},
            "gripper": {"model": rollout.GRIPPER_MODEL, "constants_sha256": gripper.constants_record()["sha256"],
                        "link_mesh_sha256": {k: v for k, v in sorted(robot_meshes.MESH_SHA256.items())
                                             if k.startswith("robotiq_2f140/")},
                        "jaw_speed_cap_m_per_s": protocol.JAW_SPEED_CAP_M_PER_S,
                        "width_range_m": [max(0.0, gripper.WIDTH_CLOSED_M), gripper.WIDTH_OPEN_M],
                        "initial_width_m": min(gripper.WIDTH_OPEN_M,
                                               row["width_across_m"] + protocol.START_WIDTH_MARGIN_M),
                        "pad_clearance_m": None},
            "control": {"policy_hz": protocol.POLICY_HZ, "hold": rollout.HOLD_RULE, "touch": None},
            "settle": {"frames": 240, "arm": "start pose S of the settle job", "jaw": "start width, still"},
            "cell": plate_cell.record(),
            "look": tofu_look.declared(),
            "object": {"card": row["card_id"], "card_sha256": row["card_sha256"]},
            "arm_joints_sha256": "b" * 64,
            "frozen_start": {"set_sha256": set_sha, "row": copy.deepcopy(row)},
        },
        "prototype": {"arm_plan": {"name": rollout.PLAN_NAMES[row["task"]]}, "policy_steps": 435},
        "start_state": {"mode": "restore"},
        "manifest": {"chunk": {"predict": chunk_execute, "execute": chunk_execute}},
        "limit": {"task_id": row["task"], "limit_n": given["limit_n"], "limits_version": "20261208_b3",
                  "limits_sha256": "e" * 64, "scoring_rule": "nominal"},
    }


def _release(fz, row, limits_path, chunk_execute=1):
    given = rollout.release_limits(limits_path, row["task"])[row["card_id"]]
    return signature.rollout_signature(rollout.release_parts(row["task"], fz, given, chunk_execute))


def test_a_release_run_has_the_release_signature(frozen_set):
    fz, rows, lim = frozen_set
    for row in rows:
        run = _run(fz, row, lim)
        assert rollout.run_parts(run, fz) == rollout.release_parts(
            "PG-T2", fz, rollout.release_limits(lim, "PG-T2")[row["card_id"]], 1)
        assert rollout.run_signature(run, fz) == _release(fz, row, lim)
    # G1 and G2 are given different limits, so their signatures differ.
    assert _release(fz, rows[0], lim) != _release(fz, rows[1], lim)


def _set(d, path, value):
    *head, last = path
    for k in head:
        d = d[k]
    d[last] = value


@pytest.mark.parametrize("path,value", [
    (("settings", "gripper", "jaw_speed_cap_m_per_s"), 0.2),
    (("settings", "gripper", "initial_width_m"), 0.1),
    (("settings", "gripper", "constants_sha256"), "c" * 64),
    (("settings", "control", "hold"), "repeat the chunk's last action"),
    (("settings", "control", "touch"), {"sigma_n": 0.5, "quantum_n": 0.08, "delay_steps": 1, "seed": 7,
                                        "window": "one policy interval", "statistic": "median"}),
    (("settings", "settle", "frames"), 120),
    (("settings", "cell", "rim_segments"), 16),
    (("settings", "look"), None),
    (("settings", "look", "name"), "plain"),
    (("settings", "look", "sha256"), "e" * 64),
    (("settings", "object", "card_sha256"), "d" * 64),
    (("settings", "frozen_start", "row", "lateral_offset_m"), 0.004),
    (("manifest", "chunk", "execute"), 4),
    (("limit", "limit_n"), 0.5),
])
def test_a_changed_setting_changes_the_signature(frozen_set, path, value):
    fz, rows, lim = frozen_set
    run = _run(fz, rows[0], lim)
    _set(run, path, value)
    assert rollout.run_signature(run, fz) != _release(fz, rows[0], lim)


def test_the_limits_file_enters_the_signature_by_its_numbers_only(frozen_set, tmp_path):
    fz, rows, lim = frozen_set
    run, sigs = _run(fz, rows[0], lim), rollout.release_signatures(fz, lim, task_ids=("PG-T2",))
    run["limit"].update(limits_version="20261224_other", limits_sha256="f" * 64)
    assert rollout.run_signature(run, fz) == sigs["PG-T2"]["tofu_g1"]
    other = b3()
    other.update(version="20261224_other", date="2026-12-24", source="other", pilot=False, note="the same numbers")
    for e in other["entries"]:
        e.update(status="Nominal only", n_specimens=0, jig={"name": "none"}, source_records_sha256=None)
    assert rollout.release_signatures(fz, write_limits(tmp_path, other), task_ids=("PG-T2",)) == sigs
    other["entries"][0]["flim_n"] = 0.9
    changed = rollout.release_signatures(fz, write_limits(tmp_path, other), task_ids=("PG-T2",))["PG-T2"]
    assert [k for k, v in changed.items() if v != sigs["PG-T2"][k]] == ["tofu_g1"]


def test_a_changed_card_check_leaves_the_signature_alone(monkeypatch, frozen_set):
    fz, rows, lim = frozen_set
    was, shipped = _release(fz, rows[0], lim), scoring_config.load()
    for section, key, value, same in (("check", "s_log10", 0.5, True), ("compare", "bin_mm", 0.2, True),
                                      ("contact", "kd", 0.2, False), ("solver", "iterations", 32, False)):
        new = {**shipped, section: {**shipped[section], key: value}}
        monkeypatch.setattr(scoring_config, "load", lambda name=None, new=new: new)
        assert (_release(fz, rows[0], lim) == was) is same, section


def test_other_solver_settings_change_the_signature(frozen_set):
    fz, rows, lim = frozen_set
    run = _run(fz, rows[0], lim)
    other = rollout.run_signature(run, fz, protocol_problems=["solver.iterations: run 400"])
    assert other != _release(fz, rows[0], lim)


def test_touch_seed_alone_does_not_change_the_signature(frozen_set):
    fz, rows, lim = frozen_set
    run = _run(fz, rows[0], lim)
    run["settings"]["control"]["touch"] = {"sigma_n": protocol.TOUCH_NOISE_SIGMA_N,
                                           "quantum_n": protocol.TOUCH_QUANTUM_N,
                                           "delay_steps": protocol.TOUCH_DELAY_POLICY_STEPS, "seed": 123,
                                           "window": "one policy interval", "statistic": protocol.TOUCH_STATISTIC}
    assert rollout.run_signature(run, fz) == _release(fz, rows[0], lim)


@pytest.mark.parametrize("path,value,why", [
    (("settings", "frozen_start"), None, "not a frozen-set row"),
    (("prototype", "policy_steps"), 300, "time cap"),
    (("prototype", "arm_plan", "name"), "touch_first_carry_10cm", "flew plan"),
    (("start_state", "mode"), "settle", "restores"),
    (("limit",), None, "no limit"),
    (("settings", "frozen_start", "set_sha256"), "f" * 64, "frozen set"),
    (("settings", "frozen_start", "row", "row_id"), "pg-t2-ga_p-099", "not a row"),
])
def test_runs_that_are_not_release_runs_get_no_signature(frozen_set, path, value, why):
    fz, rows, lim = frozen_set
    run = _run(fz, rows[0], lim)
    _set(run, path, value)
    with pytest.raises(rollout.NotAReleaseRun, match=why):
        rollout.run_parts(run, fz)


def test_release_limits_follow_the_force_limit_shape(frozen_set):
    _, _, lim = frozen_set
    t2 = rollout.release_limits(lim, "PG-T2")
    assert {k: v["limit_n"] for k, v in t2.items()} == {"tofu_g1": 0.8, "tofu_g2": 1.6, "tofu_g3": 2.9, "tofu_g3 at 0.5": 1.45}
    t3 = rollout.release_limits(lim, "PG-T3")
    assert all(v["limit_n"] == [0.8, 1.6, 2.9] for v in t3.values())


def test_release_runs_the_protocol_chunk_execute_count(frozen_set):
    fz, rows, lim = frozen_set
    given = rollout.release_limits(lim, "PG-T2")["tofu_g1"]
    assert rollout.release_parts("PG-T2", fz, given)["policy_interface"]["chunk_execute"] == protocol.CHUNK_EXECUTE == 1
    with pytest.raises(ValueError, match="PENDING"):
        rollout.release_parts("PG-T2", fz, given, None)
    sigs = rollout.release_signatures(fz, lim, task_ids=("PG-T2",))
    assert sigs["PG-T2"]["tofu_g1"] == _release(fz, rows[0], lim)
    # A run that executes another count is outside the release.
    assert rollout.release_signatures(fz, lim, 8, task_ids=("PG-T2",))["PG-T2"]["tofu_g1"] != sigs["PG-T2"]["tofu_g1"]


def test_task_declarations_differ_and_pg_t1_has_no_rollouts():
    assert rollout.task_declaration("PG-T2") != rollout.task_declaration("PG-T3")
    with pytest.raises(ValueError, match="re-scores"):
        rollout.task_declaration("PG-T1")
