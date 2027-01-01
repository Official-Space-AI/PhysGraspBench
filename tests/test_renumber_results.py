"""Our results files under another version number: what changes, what comes back, and what is refused (tools/renumber_results.py)."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from spaceai_benchmark import __version__, compare, release, results

ROOT = Path(__file__).resolve().parents[1]
NEXT = "9.9.9"
T2 = ROOT / "docs/evidence/tofu_scripts_h200_20261229/results_pg-t2.json"
T3 = ROOT / "docs/evidence/tofu_dp_h200_20261229/results_pg-t3.json"


def load():
    spec = importlib.util.spec_from_file_location("renumber_results", ROOT / "tools/renumber_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = load()
OURS = [path for path, version in tool.found().items() if version == __version__]


def differences(a, b, at=()) -> set:
    """The places at which two JSON values differ, a list by its index."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {x for k in a.keys() | b.keys() for x in (differences(a[k], b[k], (*at, k)) if k in a and k in b else {(*at, k)})}
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return {x for i, (p, q) in enumerate(zip(a, b)) for x in differences(p, q, (*at, i))}
    return set() if type(a) is type(b) and a == b else {at}


def test_there_are_files_of_every_task_to_try():
    assert {task for path in OURS for task in json.loads(path.read_text())["release"]["frozen_sets"]} == set(release.TASKS)


@pytest.mark.parametrize("path", OURS, ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_only_the_number_and_what_holds_it_change_and_the_file_comes_back(path):
    text = path.read_text(encoding="utf-8")
    body, new = json.loads(text), json.loads(tool.renumber(text, __version__, NEXT))
    assert {(e["task"], e["scoring_signature"]) for e in body["results"]}.isdisjoint((e["task"], e["scoring_signature"]) for e in new["results"])
    for place in differences(body, new):
        assert (place == ("benchmark_version",) or place[0] == results.RENUMBERED
                or place[0] == "results" and place[2:] in {("scorer", "version"), ("scoring_signature",)})
    was, first = new[results.RENUMBERED], tool.before(new)
    assert tool.sha256(first) == was["file_sha256"] and json.loads(first)["benchmark_version"] == was["from"]
    if results.RENUMBERED in body:          # it was carried over to this version, and still names the one that scored it
        assert was["from"] == body[results.RENUMBERED]["from"] and first == tool.before(body)
    else:
        assert first == text and was["from"] == __version__


@pytest.mark.parametrize("path", [T2, T3], ids=["PG-T2", "PG-T3"])
def test_a_result_under_the_next_number_can_be_compared_with_ours_once_they_are_carried_over(path):
    text = path.read_text(encoding="utf-8")
    ours = json.loads(text)
    theirs = tool.numbered({k: v for k, v in ours.items() if k != results.RENUMBERED}, NEXT)      # as if another had run the same today
    assert "run or scored by other rules" in "".join(compare.lines([ours, theirs]))
    assert "NOT COMPARED" not in "".join(compare.lines([json.loads(tool.renumber(text, __version__, NEXT)), theirs]))


def test_a_file_carried_over_twice_names_the_version_that_scored_it():
    text = T2.read_text(encoding="utf-8")
    twice = json.loads(tool.renumber(tool.renumber(text, __version__, NEXT), NEXT, "10.0.0"))
    once = json.loads(tool.renumber(text, __version__, "10.0.0"))
    assert twice == once


def other_rules(tmp_path, change) -> Path:
    """The repository's frozen sets, with limits in which one number is another."""
    shutil.copytree(ROOT / "limits", tmp_path / "limits")
    (tmp_path / "frozen").symlink_to(ROOT / "frozen")
    data = json.loads((tmp_path / release.LIMITS_FILE).read_text(encoding="utf-8"))
    for e in data["entries"]:
        change(e)
    (tmp_path / release.LIMITS_FILE).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("path", [T2, T3], ids=["PG-T2", "PG-T3"])
def test_a_file_scored_with_another_limit_is_refused(tmp_path, path):
    root = other_rules(tmp_path, lambda e: e.update(flim_n=e["flim_n"] * 1.01))
    with pytest.raises(ValueError, match="is not what these rules make under .*limits"):
        tool.renumber(path.read_text(encoding="utf-8"), __version__, NEXT, root)


def test_a_file_scored_by_another_constant_is_refused(monkeypatch):
    """The limits and the rows are the same here, and only the signature shows it."""
    from spaceai_benchmark import pgb_t2
    constants = pgb_t2.judge_constants(pgb_t2.DEFAULT)
    monkeypatch.setattr(pgb_t2, "judge_constants", lambda c: {**constants, "one_more": 1})
    release.of.cache_clear()
    try:
        with pytest.raises(ValueError, match="scoring_signature is not the one of this version"):
            tool.renumber(T2.read_text(encoding="utf-8"), __version__, NEXT)
    finally:
        release.of.cache_clear()


def a_success_more(body):
    body["results"][0]["successes"] += 1


def one_letter(body):
    at = body["results"][0]
    at["scoring_signature"] = ("0" if at["scoring_signature"][0] != "0" else "1") + at["scoring_signature"][1:]


def another_scorer(body):
    body["results"][0]["scorer"]["id"] = "pgb-t2-v0"


@pytest.mark.parametrize("change", [a_success_more, one_letter, another_scorer], ids=lambda f: f.__name__)
def test_a_file_that_was_changed_is_refused(change):
    body = json.loads(T2.read_text(encoding="utf-8"))
    change(body)
    with pytest.raises(ValueError, match="is not what these rules make"):
        tool.renumber(tool.text_of(body), __version__, NEXT)


def test_a_file_written_another_way_or_of_another_version_is_refused():
    text = T2.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="byte for byte"):
        tool.renumber(json.dumps(json.loads(text)), __version__, NEXT)
    body = json.loads(text)
    body.setdefault(results.RENUMBERED, {"from": "0.9", "file_sha256": "a" * 64, "why": "x"})["file_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="does not give back the file"):
        tool.renumber(tool.text_of(body), __version__, NEXT)
    with pytest.raises(ValueError, match="benchmark_version is"):
        tool.renumber(text, "0.0.0.dev0", NEXT)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A repository with two results files of this version and one of another, as the tool sees it once the number was raised."""
    for name in ("limits", "frozen"):
        (tmp_path / name).symlink_to(ROOT / name)
    (tmp_path / "docs/evidence").mkdir(parents=True)
    shutil.copy(T3, tmp_path / "docs/evidence")
    shutil.copy(T2, tmp_path / "docs/evidence")
    old = json.loads(T3.read_text(encoding="utf-8"))
    (tmp_path / "docs/evidence/old.json").write_text(tool.text_of({**old, "benchmark_version": "0.0.0.dev0"}), encoding="utf-8")
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "__version__", NEXT)
    return tmp_path


def test_the_command_writes_all_files_of_the_version_or_none(folder, capsys):
    held = lambda: {p.name: p.read_text(encoding="utf-8") for p in folder.rglob("*.json")
                    if p.parent.name == "evidence"}
    first = held()
    tool.main(["--from", __version__])
    assert held() == first and "Nothing was written" in capsys.readouterr().out
    wrong = json.loads(first[T3.name])
    one_letter(wrong)
    (folder / "docs/evidence" / T3.name).write_text(tool.text_of(wrong), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        tool.main(["--from", __version__, "--write"])
    said = capsys.readouterr().err
    assert stop.value.code == 2 and "Nothing was written" in said and f"docs/evidence/{T3.name}: is not what" in said
    assert held()[T2.name] == first[T2.name]
    (folder / "docs/evidence" / T3.name).write_text(first[T3.name], encoding="utf-8")
    tool.main(["--from", __version__, "--write"])
    assert "left as it is, of version 0.0.0.dev0: docs/evidence/old.json" in capsys.readouterr().out
    now = held()
    assert now["old.json"] == first["old.json"]
    assert [json.loads(now[p.name])["benchmark_version"] for p in (T2, T3)] == [NEXT, NEXT]


def test_it_waits_until_the_number_was_raised(capsys):
    with pytest.raises(SystemExit):
        tool.main(["--from", __version__])
    assert "raise its number first" in capsys.readouterr().err


@pytest.mark.parametrize("was", [None, {}, {"from": __version__, "file_sha256": "a" * 64, "why": "x"}, {"from": "1", "file_sha256": "a", "why": "x"}])
def test_a_file_that_says_wrongly_where_it_comes_from_is_refused(was):
    body = {**json.loads(T3.read_text(encoding="utf-8")), results.RENUMBERED: was}
    assert any(p.startswith("renumbered must hold") for p in results.problems(body))
