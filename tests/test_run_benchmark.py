"""run_benchmark.py without a GPU: which rows it runs, how it bundles them, and what it does with stopped and failed ones."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pyarrow")

import test_pgb_t2 as t2  # noqa: E402
from spaceai_benchmark import aggregate, frozen, pgb_t1_report, pgb_t2_report  # noqa: E402
from test_pgb_t2 import run as scored_run  # noqa: E402, F401  (fixture: four Train records, two of them successes)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tool():
    spec = importlib.util.spec_from_file_location("run_benchmark", ROOT / "run_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def args(tmp_path, **more):
    frozen = tmp_path / "frozen"
    return SimpleNamespace(**{"task": "PG-T2", "policy": "my_module:make", "checkpoint": None, "frozen": frozen, "limits": tmp_path / "l.json",
                              "mesh": tmp_path / "m.npz", "out": tmp_path / "out", "gpus": ["0", "3"], "together": 2, "cameras": True,
                              "videos": False, "commit": "c" * 40, **more})


ROWS = [{"task": "PG-T2", "cell": "ga_s", "row_id": f"pg-t2-ga-s-{i:03d}", "card_id": "tofu_g3"} for i in range(7)]


def test_a_row_becomes_the_arguments_of_run_episode(tool, tmp_path):
    a = tool.row_arguments(args(tmp_path), ROWS[2])
    assert a[a.index("--frozen-row") + 1] == "PG-T2/ga_s#pg-t2-ga-s-002" and a[a.index("--policy") + 1] == "my_module:make"
    assert a[a.index("--limits") + 1].endswith("l.json") and "--cameras" in a and "--record-video" not in a
    assert a[a.index("--out") + 1].endswith("out/runs/pg-t2-ga-s-002")
    assert "--n21-limits" in tool.row_arguments(args(tmp_path, policy="n21-fixed-width"), ROWS[2])


def test_rows_run_in_bundles_and_only_the_unfinished_ones(tool, tmp_path, monkeypatch, capsys):
    a, asked, threads = args(tmp_path), [], []

    def together(command, input, env, **_):
        lines = [line.split("\t") for line in input.splitlines()]
        rows = [Path(line[line.index("--out") + 1]) for line in lines]
        asked.append((env["CUDA_VISIBLE_DEVICES"], [r.name for r in rows]))
        threads.append(env["OMP_NUM_THREADS"])
        for run in rows:
            if run.name != "pg-t2-ga-s-005":
                run.mkdir(parents=True)
                (run / "run.json").write_text(json.dumps({"status": "finished"}))
            else:
                (a.out / "logs/pg-t2-ga-s-005.log").write_text("PolicyError: no answer\nEXIT 3\n")

    monkeypatch.setattr(tool.subprocess, "run", together)
    done, stopped, failed, no_memory = (a.out / "runs" / ROWS[i]["row_id"] for i in range(4))
    for run in (done, stopped, failed, no_memory):
        run.mkdir(parents=True)
    (done / "run.json").write_text(json.dumps({"status": "finished"}))
    (failed / "FAILED").write_text("3\n")           # the policy's own failure is its result
    (no_memory / "FAILED").write_text("1\n")        # the computer's is not
    tool.run_rows(a, ROWS, {})
    assert sorted(name for _, names in asked for name in names) == [ROWS[i]["row_id"] for i in (1, 3, 4, 5, 6)]
    assert sorted(len(names) for _, names in asked) == [1, 2, 2] and {gpu for gpu, _ in asked} <= {"0", "3"}
    assert len(list((a.out / "stopped").iterdir())) == 2 and tool.finished(stopped) and tool.finished(no_memory)
    assert tool.failed(a.out / "runs/pg-t2-ga-s-005") == "3" and "pg-t2-ga-s-005 failed, by its policy" in capsys.readouterr().out
    assert tool.failed(failed) == "3" and tool.failed(done) is None
    assert set(threads) == {"1"}
    tool.run_rows(args(tmp_path / "again"), ROWS[:1], {"OMP_NUM_THREADS": "4"})
    assert threads[-1] == "4"


def without_rows(tool, a, monkeypatch, problems=()):
    """`run` with nothing to run and nothing to score."""
    a.limits = ROOT / "limits/limits_20261224_press.json"
    a.mesh.write_bytes(b"mesh")
    for name, result in (("frozen_rows", ([], "f" * 64)), ("run_rows", None), ("export", problems), ("score", {
            "run_refusals": [], "refused_records": [], "cells": {}, "starts_passed": {"passed": 0, "starts": 0, "rows_per_start": 5}})):
        monkeypatch.setattr(tool, name, lambda *_, result=result: list(result) if name == "export" else result)


def test_without_a_gpu_it_stops_before_it_makes_the_folder(tool, tmp_path, monkeypatch):
    a = args(tmp_path, dry_run=False)
    without_rows(tool, a, monkeypatch)
    monkeypatch.setattr(tool, "frozen_rows", lambda _: (ROWS[:2], "f" * 64))
    asked = []

    def check(command, env, **_):
        asked.append(env["CUDA_VISIBLE_DEVICES"])
        return SimpleNamespace(returncode=int(asked[-1] == "3"), stderr="Warp CUDA warning: none\nno NVIDIA GPU found\n")

    monkeypatch.setattr(tool.subprocess, "run", check)
    with pytest.raises(ValueError, match="^GPU 3: no NVIDIA GPU found$"):
        tool.run(a)
    assert asked == ["0", "3"] and not a.out.exists()
    for row, name, text in zip(ROWS, ("run.json", "FAILED"), (json.dumps({"status": "finished"}), "3\n")):
        (a.out / "runs" / row["row_id"]).mkdir(parents=True)
        (a.out / "runs" / row["row_id"] / name).write_text(text)
    assert tool.run(a) == 0 and len(asked) == 2         # nothing is left to run, so the records are scored without a GPU


def test_a_folder_is_of_one_way_to_run_the_weights(tool, tmp_path, monkeypatch):
    a = args(tmp_path, policy="dp-touch", checkpoint=tmp_path / "weights", dry_run=False)
    a.checkpoint.mkdir()
    (a.checkpoint / "config.json").write_text(json.dumps({"noise_scheduler_type": "DDPM", "num_train_timesteps": 100}))
    (a.checkpoint / "model.safetensors").write_bytes(b"weights")
    without_rows(tool, a, monkeypatch)
    assert tool.run(a) == 0 and tool.run(a) == 0
    for name, value in (("SPACEAI_DP_RUNS", "8"), ("SPACEAI_DP_SAMPLER", "DDIM-10")):
        with monkeypatch.context() as m, pytest.raises(ValueError, match="another evaluation: other checkpoint_sha256"):
            m.setenv(name, value)
            tool.run(a)
    assert tool.run(a) == 0


def test_a_folder_is_of_one_model_of_spaceai_policy(tool, tmp_path, monkeypatch):
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_text(name)
    a = args(tmp_path, policy="spaceai_benchmark.runner.lerobot_policy:from_env", dry_run=False)
    without_rows(tool, a, monkeypatch)
    monkeypatch.setenv("SPACEAI_POLICY", str(tmp_path / "one"))
    assert tool.run(a) == 0 and tool.run(a) == 0
    monkeypatch.setenv("SPACEAI_POLICY", str(tmp_path / "two"))
    with pytest.raises(ValueError, match="another evaluation: other checkpoint_sha256"):
        tool.run(a)
    monkeypatch.setenv("SPACEAI_POLICY", str(tmp_path / "gone"))
    with pytest.raises(FileNotFoundError):
        tool.run(a)
    assert tool.weights_sha256(args(tmp_path, policy="spaceai_benchmark.tofu_scripts:by_touch")) is None     # reads no such name


def test_it_says_how_many_problems_there_are(tool, tmp_path, monkeypatch, capsys):
    a = args(tmp_path, dry_run=False)
    without_rows(tool, a, monkeypatch, [f"row {i}" for i in range(25)])
    assert tool.run(a) == 1
    said = capsys.readouterr().out
    assert "25 problems, the first 20:" in said and "row 19" in said and "row 20" not in said


def test_rows_whose_policy_failed_are_in_every_count_of_the_reports(tool, tmp_path, monkeypatch, scored_run):  # noqa: F811
    a = args(tmp_path, frozen=scored_run["frozen"], limits=scored_run["limits"])
    a.out.mkdir()
    scored_run["dir"].rename(a.out / aggregate.RECORDS)
    ids = [f"pg.t2.train.r{i:03d}" for i in range(31)]
    entry = frozen.write_rows([{"row_id": r, "start_setting_id": r, "species": "tofu", "grade": "G3"} for r in ids], a.frozen / "pg-t2/train.jsonl")
    (a.frozen / "manifest.json").write_text(json.dumps({"cells": [{"task": "PG-T2", "cell": "train", "rows_file": entry}]}))
    for r in ids[4:]:       # after the four with a record, 25 that the policy failed and 2 that the computer stopped
        (a.out / "runs" / r).mkdir(parents=True)
        (a.out / "runs" / r / "FAILED").write_text("3\n" if r < ids[29] else "1\n")
    rows = {row_id: {**row, "start_setting_id": row_id} for (_, row_id), row in scored_run["rows"].items()}
    monkeypatch.setattr(aggregate, "release_block", lambda *_: scored_run["release"])
    monkeypatch.setattr(pgb_t2_report, "load_row", lambda folder, cell, row_id: (rows[row_id], t2.FROZEN_SET))
    monkeypatch.setattr(pgb_t1_report, "_frozen_row", lambda folder, bench: rows[bench["row_id"]])
    report = tool.score(a)
    cell = report["cells"]["train"]
    assert (cell["successes"], cell["rows_scored"], cell["fails"], cell["force_not_valid"]) == (2, 29, 26, 1)
    assert cell["rate"] == 2 / 29 and cell["interval"] == list(pgb_t2_report.stats.wilson(2, 29))
    assert cell["rate_force_not_valid_excluded"] == 2 / 28
    assert cell["failure_classes"] == {"over_limit_after_lift": 1, "policy_error": 25}
    assert report["starts_passed"]["starts_not_complete"] == 29         # none has its row of train_half
    assert json.loads((a.out / "pgb_t2_report.json").read_text()) == report
    lines = [json.loads(line) for line in (a.out / "pgb_t2_episodes.jsonl").read_text().splitlines()]
    assert [e["row_id"] for e in lines] == ids[:29] and sum(e["success"] for e in lines) == 2
    motion = json.loads((a.out / "pgb_t1_report.json").read_text())
    for table in (motion["cells"]["train"][k] for k in ("overall", "by_grade", "by_object_type")):
        table = table if "n" in table else next(iter(table.values()))
        assert table["n"] == 29 and table["B"]["headline"]["of_all"] == 4 / 29 and table["B"]["placed"]["not_reached"] == 25
        assert table["B"]["failures"]["counts"]["policy_error"] == 25 and table["B"]["failures"]["of_all"]["policy_error"] == 25 / 29
    (a.out / "runs" / ids[0]).mkdir()
    (a.out / "runs" / ids[0] / "FAILED").write_text("3\n")
    with pytest.raises(ValueError, match="has a record, and its policy failed"):
        tool.score(a)


def test_only_the_policys_own_failure_is_told_from_the_computers(tool, tmp_path):
    log = tmp_path / "row.log"
    assert tool.exit_code(log) == 1
    for text, code in (("", 1), ("EXIT 1\n", 1), ("EXIT 3\n", 3), ("EXIT 3\nmore\n", 1), ("CUDA error\n", 1)):
        log.write_text(text)
        assert tool.exit_code(log) == code


@pytest.mark.parametrize("extra, word", [
    (["--policy", "nothing"], "module:function"), (["--policy", "dp-touch"], "--checkpoint"),
    (["--policy", "a:b", "--gpus", "0,0"], "--gpus"), (["--policy", "a:b", "--task", "PG-T5"], "invalid choice")])
def test_it_refuses_a_command_that_cannot_run(tool, monkeypatch, capsys, extra, word):
    monkeypatch.setattr(tool.sys, "argv", ["run_benchmark.py", "--task", "PG-T2", "--limits", "l", "--out", "o", "--commit", "c", *extra])
    with pytest.raises(SystemExit):
        tool.main()
    assert word in capsys.readouterr().err


def test_a_limits_file_without_the_grade_is_refused_before_a_row_runs(tool, tmp_path):
    whole = ROOT / "limits/limits_20261224_press.json"
    tool.needs_limits_of(ROWS, whole)
    data = json.loads(whole.read_text(encoding="utf-8"))
    data["entries"].pop()
    short = tmp_path / whole.name
    short.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KeyError, match="tofu G3"):
        tool.needs_limits_of(ROWS, short)


@pytest.mark.parametrize("visible, extra, gpus", [
    (None, [], ["0"]), ("1", [], ["1"]), ("1,0", [], ["1"]), ("", [], [""]), ("1", ["--gpus", "0,1"], ["0", "1"])])
def test_it_takes_no_gpu_that_the_environment_hides(tool, monkeypatch, visible, extra, gpus):
    monkeypatch.setattr(tool.sys, "argv", ["run_benchmark.py", "--task", "PG-T2", "--limits", "l", "--out", "o", "--commit", "c",
                                           "--policy", "a:b", *extra])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setattr(tool, "run", lambda a: a.gpus)
    assert tool.main() == gpus


def test_a_copy_without_git_is_asked_for_the_commit(tool, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tool.sys, "argv", ["run_benchmark.py", "--task", "PG-T2", "--limits", "l", "--out", "o", "--policy", "a:b"])
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(SystemExit):
        tool.main()
    assert "--commit" in capsys.readouterr().err


def test_what_git_says_is_passed_on_when_it_names_no_commit(tool, tmp_path, monkeypatch):
    """A folder of another user, as in a container, is a checkout to which git gives no answer: its own words say what to do."""
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    commit, why = tool.head()
    assert commit == "" and "not a git repository" in why
    monkeypatch.setattr(tool.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=128, stdout="", stderr="fatal: detected dubious ownership\n"))
    assert tool.head() == ("", "fatal: detected dubious ownership")


def test_an_empty_cuda_visible_devices_is_said_by_name(tool):
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES is empty"):
        tool.needs_gpus([""], {})
