"""Every results file in `submissions/` (README, "Submit a result") is whole and belongs to this version of the benchmark."""

import copy
import json
from pathlib import Path

import pytest

from spaceai_benchmark import __version__, limits, protocol, release, results, rollout, tasks

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = sorted(p for p in (ROOT / "submissions").glob("*") if p.is_dir())


def names_this_version(path) -> bool:
    body = json.loads(path.read_text(encoding="utf-8"))
    return isinstance(body, dict) and body.get("format") == results.FORMAT and body["benchmark_version"] == __version__


PUBLISHED = [p for p in sorted((ROOT / "docs/evidence").rglob("*.json")) if names_this_version(p)]     # an older one is a record of its time


NAMES = {f"results_{task_id.lower()}.json": task_id for task_id in release.TASKS}


def wrong(folder) -> list:
    """What is wrong with a submission: results files of this version, with every row, whose models are the submitter's own."""
    found, out = sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".json"), []
    files = [p for p in found if p.parent == folder and p.name in NAMES]
    out += [f"{p.relative_to(folder)}: is not read; a submission holds no JSON but its results files, {', '.join(NAMES)}" for p in found
            if p not in files]
    if not files or not (folder / "README.md").is_file():
        out.append("a submission has a README.md and a results file for every task it ran, results_pg-t2.json and so on")
    for path in files:
        body = json.loads(path.read_text(encoding="utf-8"))
        names = [m["name"] for m in body["models"]]
        said = [] if folder.name in names else [f"the folder is called {folder.name}, the models {names}"]
        said += [f"{n} is a baseline of the benchmark" for n in names if n in results.BASELINES]
        ran = sorted(body["release"]["frozen_sets"])
        said += [] if ran == [NAMES[path.name]] else [f"holds the results of {' and '.join(ran)}"]
        out += [f"{path.name}: {s}" for s in said + (release.problems(body, ROOT) or results.left_out(body))]
    return out


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda p: p.name)
def test_a_submission_is_whole(folder):
    said = wrong(folder)
    assert not said, "\n".join(["", *said])       # every one in full: pytest cuts a list short


@pytest.mark.parametrize("path", PUBLISHED, ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_a_published_file_belongs_to_the_version_it_names(path):
    assert release.problems(json.loads(path.read_text(encoding="utf-8")), ROOT) == []


def test_a_wrong_submission_is_seen(tmp_path):
    body = json.loads(PUBLISHED[0].read_text(encoding="utf-8"))
    body["results"][0]["successes"] += 1
    folder = tmp_path / "mine"
    folder.mkdir()
    assert "README.md" in wrong(folder)[0]
    (folder / "results_pg-t2.json").write_text(json.dumps(body), encoding="utf-8")
    said = "; ".join(wrong(folder))
    assert "README.md" in said and "the folder is called mine" in said and "successes" in said


def test_a_second_file_of_a_task_and_one_of_another_name_are_seen(tmp_path):
    """One file a task: of two that differ, one would be the better of two runs."""
    folder = tmp_path / "mine"
    (folder / "more").mkdir(parents=True)
    (folder / "README.md").write_text("mine", encoding="utf-8")
    body = json.dumps(grasp_file("PG-T2"))
    (folder / "results_pg-t2.json").write_text(body, encoding="utf-8")
    assert wrong(folder) == []
    for name, word in (("results_pg-t2_again.json", "is not read"), ("more/results_pg-t2.json", "is not read"), ("scores.JSON", "is not read"),
                       ("results_pg-t3.json", "holds the results of PG-T2")):
        (folder / name).write_text(body, encoding="utf-8")
        said = wrong(folder)
        assert len(said) == 1 and said[0].startswith(f"{name}: ") and word in said[0]
        (folder / name).unlink()


@pytest.mark.parametrize("task_id", ["PG-T2", "PG-T3"])
def test_a_submission_without_the_rows_its_policy_failed_on_is_seen(tmp_path, task_id):
    """Left out, such rows raise the rate of the cell, and nothing in the file is wrong."""
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "README.md").write_text("mine", encoding="utf-8")
    said = {}
    for counted in (True, False):
        body = grasp_file(task_id, failed=10, counted=counted)
        assert release.problems(body, ROOT) == []
        (folder / f"results_{task_id.lower()}.json").write_text(json.dumps(body), encoding="utf-8")
        said[counted] = wrong(folder)
        rate = next(e["rate"] for e in body["results"] if (e["task"], e["cell"]) == (task_id, "ga_s"))
        assert rate == (50 / 60 if counted else 1)
    assert said[True] == [] and f"results_{task_id.lower()}.json: mine seed 0 {task_id} ga_s: no result of 10 of the 60 rows" in said[False]
    body = grasp_file(task_id)
    body["results"] = [e for e in body["results"] if e["cell"] != "ga_s"]
    assert [s.split(": ")[-1] for s in results.left_out(body) if f"{task_id} ga_s" in s] == ["no result of 60 of the 60 rows"]


# ----- Files that agree with themselves and are of another version -----


CARD = {
    "name": "mine", "baseline": False, "base": "scripted", "pretrained_weights": None, "code": {"repo": "https://example.org/code", "commit": "c" * 40},
    "inputs": {"cameras": [], "image_hw": None, "state": ["robot.gripper_width_m", "sim_time_s"], "touch": False, "limit": True},
    "chunk": {"predict": 1, "execute": 1}, "recipe": None, "demos": None, "seeds": [{"seed": 0, "checkpoint_sha256": "3" * 64}],
    "seeds_trained": None, "checkpoint_selection": None, "track": "standard", "eval_image_digest": None,
    "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256, "inference_latency_ms": None}


def grasp_file(task_id, failed=0, counted=True) -> dict:
    """A results file of this version in which every row passes but the first `failed` of a cell: their policy failed, which is `counted`
    or left out."""
    ours, card = release.of(task_id, str(ROOT)), {**CARD, "actions": results.ACTIONS}
    grades = {r: row["grade"] for r, row in rollout.task_rows(ROOT / "frozen", "PG-T3").items()}    # its results give the rate of each
    ran = {"success": True, "non_finite": False, "record_sha256": "a" * 64, "gpu": protocol.DECLARED_GPU,
           "rollout_signature": sorted(ours["release"]["rollout_signatures"][task_id].values())[0]}
    entries = []
    for (task, cell), (scorer, signed) in ours["scorers"].items():
        rows = [{"row_id": r, "start_setting_id": s, "grade": grades.get(r)} for r, s in ours["rows"][task, cell].items()]
        lost = [{**row, "policy_failed": True} for row in rows[:failed]] if counted else []
        entries.append(results.cell_result(card, 0, task, cell, scorer, lost + [{**ran, **row} for row in rows[failed:]], ours["limits"], signed))
    return json.loads(json.dumps(results.build(copy.deepcopy(ours["release"]), [card], entries, __version__)))


@pytest.fixture(scope="module")
def files():
    """{task: a results file of this version, in which every row passes}."""
    return {task_id: grasp_file(task_id) for task_id in ("PG-T2", "PG-T3")}


def other_rows(body, task_id):
    body["release"]["frozen_sets"][task_id] = "4" * 64


def no_limits_hash(body, task_id):
    body["release"]["limits"]["sha256"] = "0" * 64


def other_version(body, task_id):
    body["benchmark_version"] = "0.0.0.dev0"


def other_scoring(body, task_id):
    body["results"][0]["scoring_signature"] = "0" * 64


def other_simulation(body, task_id):
    at = body["release"]["rollout_signatures"][task_id]
    at.update(dict.fromkeys(at, "1" * 64))
    for e in body["results"]:
        e["rollout_signatures"] = ["1" * 64]


def other_starts(body, task_id):
    for e in body["results"]:
        e["starts"] = {f"{start}-of-mine": said for start, said in e["starts"].items()}


def other_limits(body, task_id):
    """Other limits than those of this version, 0.8, 1.6 and 2.9 N."""
    data, sha = limits.load(ROOT / "tests/fixtures/limits_20261224_benchmark.json")
    body["release"]["limits"] = {"version": data["version"], "sha256": sha, "pilot": data["pilot"]}
    for e in body["results"]:
        e["limit_status"] = results.limit_status(data, e["task"], e["cell"])


@pytest.mark.parametrize("task_id", ["PG-T2", "PG-T3"])
@pytest.mark.parametrize("change, word", [
    (other_rows, "release.frozen_sets"), (no_limits_hash, "release.limits"), (other_version, "benchmark_version is 0.0.0.dev0"),
    (other_scoring, "scoring_signature"), (other_simulation, "release.rollout_signatures"), (other_starts, "starts are not those"),
    (other_limits, "release.limits")], ids=lambda v: v.__name__ if callable(v) else "")
def test_a_file_of_another_version_is_refused(files, task_id, change, word):
    body = copy.deepcopy(files[task_id])
    assert release.problems(body, ROOT) == []
    change(body, task_id)
    assert results.problems(body) == []         # nothing in the file itself says it
    assert any(word in p for p in release.problems(body, ROOT))


@pytest.mark.parametrize("task_id", ["PG-T2", "PG-T3"])
def test_records_that_do_not_say_how_they_were_simulated_are_refused(files, task_id):
    body = copy.deepcopy(files[task_id])
    for e in body["results"]:
        e["rollout_signatures"] = []
    assert any("rollout_signatures is empty" in p for p in release.problems(body, ROOT))


def test_a_file_is_of_one_task_and_names_rows_and_a_scorer_that_are_ours(files):
    both = copy.deepcopy(files["PG-T2"])
    both["release"]["frozen_sets"]["PG-T3"] = files["PG-T3"]["release"]["frozen_sets"]["PG-T3"]
    assert "of one task" in release.problems(both, ROOT)[0]
    refused = copy.deepcopy(files["PG-T2"])
    refused["results"], refused["task_score"], refused["models"][0]["status"] = [], [], {}
    assert release.problems(refused, ROOT) == ["the file holds no results"]
    body = copy.deepcopy(files["PG-T2"])
    body["results"][0]["scorer"]["version"] = "0.1"
    said = "; ".join(release.problems(body, ROOT))
    assert "scored by" in said


def test_every_task_with_results_has_its_cells_and_those_of_pg_t1():
    held = [key for task_id in release.TASKS for key in release.of(task_id, str(ROOT))["rows"]]
    want = [(t.id, c.name) for t in (tasks.PG_T2, tasks.PG_T3, tasks.PG_T1) for c in t.cells]
    assert sorted(held) == sorted(want)
    nothing = {"release": {"frozen_sets": dict.fromkeys(release.TASKS)}, "models": [{"name": "mine", "seeds": [{"seed": 0}]}], "results": []}
    assert len(results.left_out(nothing)) == len(want)
    assert all(len(release.of(release.rows_from(*key), str(ROOT))["rows"][key]) == results._rows_frozen(*key) for key in want)
