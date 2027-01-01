"""The results file of a PG-T2 run with its PG-T1 cells, from records of the scorer's own tests, and the model card of a LeRobot
checkpoint that ran them."""

import json
import shutil

import pytest

pytest.importorskip("pyarrow")

import pyarrow.parquet as pq  # noqa: E402

from spaceai_benchmark import aggregate, frozen, lerobot_card, protocol, results, tasks  # noqa: E402
from spaceai_benchmark.runner import manifest as run_manifest  # noqa: E402

import test_pgb_t2 as t2  # noqa: E402
from test_pgb_t2 import run  # noqa: E402, F401  (fixture: four Train records, their frozen rows and limits)

CARD = {
    "name": "mine", "baseline": False, "base": "scripted", "pretrained_weights": None, "code": {"repo": "https://example.org/code", "commit": "c" * 40},
    "inputs": {"cameras": [], "image_hw": None, "state": ["robot.gripper_width_m", "sim_time_s"], "touch": False, "limit": True},
    "actions": results.ACTIONS, "chunk": {"predict": 1, "execute": 1}, "recipe": None, "demos": None,
    "seeds": [{"seed": 0, "checkpoint_sha256": "3" * 64}], "seeds_trained": None, "checkpoint_selection": None, "track": "standard",
    "eval_image_digest": None,
    "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256, "inference_latency_ms": None}


@pytest.fixture
def runs(run, tmp_path, monkeypatch):  # noqa: F811
    """The records of a run where aggregate.py looks for them."""
    folder = tmp_path / "runs/mine/seed-0" / aggregate.RECORDS
    folder.parent.mkdir(parents=True)
    shutil.copytree(run["dir"], folder)
    limits_data, limits_sha = aggregate.limits.load(run["limits"])
    monkeypatch.setattr(aggregate, "release_block", lambda *a: {
        **run["release"], "limits": {"version": limits_data["version"], "sha256": limits_sha, "pilot": True}})
    monkeypatch.setattr(t2.pgb_t2_report, "load_row", lambda frozen, cell, rid: (run["rows"][(cell, rid)], t2.FROZEN_SET))
    return {**run, "runs": tmp_path / "runs", "records": folder}


def build(runs, card=CARD):
    return aggregate.build("PG-T2", runs["runs"], [card], runs["frozen"], runs["limits"])


def test_the_file_holds_the_cells_of_the_task_and_of_pg_t1(runs):
    body = build(runs)
    assert results.problems(body, aggregate.limits.load(runs["limits"])[0]) == []
    said = {(e["task"], e["cell"]): e for e in body["results"]}
    assert set(said) == {("PG-T2", "train"), ("PG-T1", "train")}
    task, motion = said["PG-T2", "train"], said["PG-T1", "train"]
    assert (task["successes"], task["rows_scored"], task["rows_frozen"], task["status"]) == (2, 4, 120, "partial")
    assert task["failures"] == {"over_limit_after_lift": 1}
    assert (task["force_not_valid_rows"], task["rate"], task["rate_without_force_not_valid"]) == (1, 2 / 4, 2 / 3)
    assert (motion["force_not_valid_rows"], motion["failures"]) == (0, {})
    assert (motion["successes"], motion["rows_scored"], motion["scorer"]["id"]) == (4, 4, "pgb-t1-v1")
    assert {(e["gpu"], e["gpu_as_declared"]) for e in body["results"]} == {(protocol.DECLARED_GPU, True)}
    assert body["models"][0]["status"] == {"PG-T1": "partial", "PG-T2": "partial"}


def test_a_refused_record_is_refused_for_both_tasks(runs):
    t2.write_t2(runs["records"], uid="pg-t2-train-r000", kind="success", rollout_signature="9" * 64)
    said = {e["task"]: e for e in build(runs)["results"]}
    for e in said.values():
        assert (e["rows_scored"], [r["row_id"] for r in e["refused"]]) == (3, ["pg.t2.train.r000"])
    assert ("mine seed 0 PG-T2 train: no result of 117 of the 120 rows, 1 of them with a record that the scorer refused (rollout_signature)"
            in results.left_out(build(runs)))


@pytest.mark.parametrize("beside, word", [("pg.t2.train.r000", "row_twice"), ("broken", "unreadable"), ("cut", "record_check")])
def test_a_second_record_of_a_row_and_one_of_no_row_stop_it(runs, beside, word):
    """The scorer takes the first of two by the name of the file, so a second run of a failed row could stand in its place."""
    first = runs["records"] / "0-first.parquet"
    first.write_bytes(b"no record")
    if beside != "broken":
        t2.write_t2(runs["records"], uid="0-first", row_id="pg.t2.train.r000")
    if beside == "cut":         # refused before it takes its row, so the whole record of the row counts
        pq.write_table(pq.read_table(first).slice(0, 100), first)
    with pytest.raises(ValueError, match=rf"a row has one record.*\[{word}\]"):
        build(runs)


def test_a_row_whose_policy_failed_counts_for_both_tasks_and_one_that_the_machine_stopped_is_missing(runs):
    rows = [{"row_id": f"pg.t2.train.r{i:03d}", "start_setting_id": f"start-{i}", "species": "tofu", "grade": "G3"} for i in range(8)]
    entry = frozen.write_rows(rows, runs["frozen"] / "pg-t2/train.jsonl")
    (runs["frozen"] / "manifest.json").write_text(json.dumps({"cells": [{"task": "PG-T2", "cell": "train", "rows_file": entry}]}))
    for i, code in ((5, run_manifest.POLICY_FAILED), (6, 1)):
        failed = runs["records"].parent / aggregate.RUNS / rows[i]["row_id"]
        failed.mkdir(parents=True)
        (failed / "FAILED").write_text(f"{code}\n")
    said = {e["task"]: e for e in build(runs)["results"]}
    assert (said["PG-T2"]["successes"], said["PG-T2"]["rows_scored"]) == (2, 5) and said["PG-T2"]["starts"]["start-5"] == [0, 1]
    assert said["PG-T2"]["failures"] == {"over_limit_after_lift": 1, "policy_error": 1} and said["PG-T1"]["failures"] == {"policy_error": 1}
    (runs["records"].parent / aggregate.RUNS / "pg-t2-other").mkdir()
    (runs["records"].parent / aggregate.RUNS / "pg-t2-other/FAILED").write_text("3\n")
    with pytest.raises(ValueError, match="pg-t2-other are not rows"):
        build(runs)


def test_the_command_says_which_rows_have_no_result_and_where_a_failure_of_the_policy_stands(runs, tmp_path, capsys):
    (tmp_path / "card.json").write_text(json.dumps(CARD))
    aggregate.main(["--task", "PG-T2", "--runs", str(runs["runs"]), "--cards", str(tmp_path / "card.json"), "--frozen", str(runs["frozen"]),
                    "--limits", str(runs["limits"]), "--out", str(tmp_path / "results.json")])
    said = capsys.readouterr().out
    assert "  mine seed 0 PG-T2 train: no result of 116 of the 120 rows\n" in said and "runs/<row>/FAILED" in said


def test_a_card_that_is_no_json_is_named(runs, tmp_path, capsys):
    (tmp_path / "card.json").write_text("{")
    with pytest.raises(SystemExit):
        aggregate.main(["--task", "PG-T2", "--runs", str(runs["runs"]), "--cards", str(tmp_path / "card.json"), "--frozen", str(runs["frozen"]),
                        "--limits", str(runs["limits"]), "--out", str(tmp_path / "results.json")])
    assert f"{tmp_path / 'card.json'} is no model card" in capsys.readouterr().err


def test_the_card_must_be_the_one_of_the_run(runs):
    for change, word in (({"track": "touch"}, "the card says touch"), ({"chunk": {"predict": 16, "execute": 1}}, "not the card's")):
        with pytest.raises(ValueError, match=word):
            build(runs, {**CARD, **change})


def test_every_pg_t1_cell_re_scores_a_cell_of_a_task_with_a_report():
    assert {c.rows_from[0] for c in tasks.PG_T1.cells} == set(aggregate.REPORTS)


def test_the_card_of_a_lerobot_checkpoint_matches_its_run_manifest(tmp_path):
    ckpt = tmp_path / "train/checkpoints/last/pretrained_model"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text(json.dumps({"type": "smolvla", "chunk_size": 16, "optimizer_lr": 1e-4}))
    (ckpt / "train_config.json").write_text(json.dumps({"seed": 0, "batch_size": 8, "steps": 100}))
    (tmp_path / "data/meta").mkdir(parents=True)
    (tmp_path / "data/meta/spaceai_source.json").write_text(json.dumps(
        {"episodes": [{}] * 3, "generator_sha256": "b" * 64, "seed_band": [0, 4999]}))
    m = t2.manifest(policy="mine", track="touch", chunk={"predict": 16, "execute": 1}, checkpoint_sha256="d" * 64,
                    inputs=["sim_time_s", "robot.gripper_width_m", *protocol.OBS_CAMERAS, protocol.OBS_LIMIT_KEY, run_manifest.TOUCH_INPUT])
    said = {"name": "mine", "checkpoint_sha256": lerobot_card.checkpoint_sha256(ckpt)}
    for i in range(2):
        row = tmp_path / f"runs/mine/seed-0/runs/row-{i}"
        row.mkdir(parents=True)
        (row / "run.json").write_text(json.dumps({
            "status": "finished", "manifest": m, "device": {"gpu": "some GPU"},
            "prototype": {"policy_args": {"describe": said, "latency_ms": [100.0, 120.0]}}}))
    ask = {"runs": tmp_path / "runs/mine/seed-0", "train": tmp_path / "train", "data": tmp_path / "data", "hours": 0.5,
           "weights": [("base", "somewhere, version 1")], "repo": "https://example.org/code", "commit": "f" * 40}
    card = lerobot_card.build(**ask)
    assert results.card_problems(card) == [] == results.card_vs_manifest(card, m) == results.card_non_headline(card)
    assert card["inputs"]["state"] == ["robot.gripper_width_m", "sim_time_s"] and card["demos"]["sets"][0]["count"] == 3
    (ckpt / "model.safetensors").write_text("other weights")
    with pytest.raises(lerobot_card.CardError, match="other weights"):
        lerobot_card.build(**ask)
