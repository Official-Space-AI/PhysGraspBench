"""No results file in the repository drops out of `test_submissions.py` without a word, above all when the version goes up.

`test_submissions.py` leaves out every published file (`docs/evidence/`) that names another version and says nothing about it. Here each
results file is either checked there or stands in `LEFT_OUT` with a reason. After a change of `__version__`, make a file named here again
for the new version or, if it stays as a record of its time, give the reason in `LEFT_OUT`.
"""

import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

import spaceai_benchmark
from spaceai_benchmark import __version__, release, results

ROOT = Path(__file__).resolve().parent.parent
CHECKS = "tests/test_submissions.py"
NOT_OURS = {"build", "data", "dist", "outputs", "runs"}     # at the top of the repository, as in .gitignore; so is what starts with a dot

LEFT_OUT = {}       # {file: why it is not checked}


def found(root) -> dict:
    """{file: the version it names} of every results file under `root`. A file counts by its format, by a `benchmark_version` or, where
    results are handed in, by its name, so that one with a wrong format is found too; so is JSON that cannot be read."""
    out = {}
    for path in sorted(root.rglob("*.json")):
        at = path.relative_to(root)
        if at.parts[0] in NOT_OURS or at.parts[0].startswith("."):
            continue
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            out[at.as_posix()] = "not readable"
            continue
        body = body if isinstance(body, dict) else {}
        named = at.parts[0] == "submissions" and path.name.startswith("results")
        if named or body.get("format") == results.FORMAT or "benchmark_version" in body:
            out[at.as_posix()] = str(body.get("benchmark_version", "not given"))
    return out


def checked(root, version, monkeypatch) -> set:
    """The files that `test_submissions.py` under `root` checks at a version: the module is loaded anew, so the choice is its own."""
    with monkeypatch.context() as m:
        m.setattr(spaceai_benchmark, "__version__", version)
        spec = importlib.util.spec_from_file_location("submissions_at_a_version", root / CHECKS)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    handed_in = [p for folder in module.FOLDERS for p in folder.glob("results*.json")]      # as `wrong` there reads a folder
    return {p.relative_to(root).as_posix() for p in [*handed_in, *module.PUBLISHED]}


def faults(root, version, left_out, monkeypatch) -> list:
    files, seen = found(root), checked(root, version, monkeypatch)
    out = [] if seen else [f"{CHECKS} checks no results file at version {version}"]
    out += [f"{f}: names version {said}, the benchmark is at {version}; {CHECKS} does not check it and LEFT_OUT gives no reason"
            for f, said in files.items() if f not in seen and f not in left_out]
    out += [f"{f}: in LEFT_OUT, but there is no such results file" for f in left_out if f not in files]
    out += [f"{f}: in LEFT_OUT, but {CHECKS} checks it" for f in left_out if f in seen]
    return out + [f"{f}: in LEFT_OUT without a reason" for f, why in left_out.items() if not why.strip()]


def next_version(version) -> str:
    """1.0.0 after 1.0.0rc1, 1.1.0 after 1.0.0."""
    major, minor, patch = re.match(r"(\d+)\.(\d+)\.(\d+)", version).groups()
    final = f"{major}.{minor}.{patch}"
    return final if final != version else f"{major}.{int(minor) + 1}.0"


def test_every_results_file_is_checked_or_left_out_for_a_reason(monkeypatch):
    said = faults(ROOT, __version__, LEFT_OUT, monkeypatch)
    assert not said, "\n" + "\n".join(said)


def test_the_next_version_names_every_file_that_would_drop_out(monkeypatch):
    after, files = next_version(__version__), found(ROOT)
    dropped = checked(ROOT, __version__, monkeypatch) - checked(ROOT, after, monkeypatch)
    assert dropped == {f for f, said in files.items()
                       if f.startswith("docs/evidence/") and said == __version__ and f not in LEFT_OUT}
    said = faults(ROOT, after, LEFT_OUT, monkeypatch)
    for f in dropped:
        assert any(s.startswith(f"{f}: names version {__version__}, the benchmark is at {after};") for s in said)


# ----- A small repository, whatever the real one holds -----


PUBLISHED, OLD = "docs/evidence/run/PG-T2.json", "docs/evidence/old/PG-T2.json"


def put(root, name, version, form=results.FORMAT):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": form, "benchmark_version": version}), encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "tests").mkdir()
    shutil.copy(ROOT / CHECKS, tmp_path / CHECKS)
    put(tmp_path, PUBLISHED, "1.0.0rc1")
    put(tmp_path, OLD, "0.9.0")
    return tmp_path


def test_a_file_that_drops_out_is_named_with_both_versions(repo, monkeypatch):
    put(repo, "submissions/mine/results_pg-t2.json", "1.0.0rc1")
    assert faults(repo, "1.0.0rc1", {OLD: "a record"}, monkeypatch) == []
    said = faults(repo, "1.0.0", {OLD: "a record"}, monkeypatch)
    assert len(said) == 1 and said[0].startswith(f"{PUBLISHED}: names version 1.0.0rc1, the benchmark is at 1.0.0;")


def test_no_checked_file_is_a_fault_even_with_a_reason_for_each(repo, monkeypatch):
    said = faults(repo, "1.0.0", {OLD: "a record", PUBLISHED: "a record"}, monkeypatch)
    assert said == [f"{CHECKS} checks no results file at version 1.0.0"]


@pytest.mark.parametrize("left_out, fault", [
    ({OLD: "a record", "docs/evidence/gone.json": "a record"}, "docs/evidence/gone.json: in LEFT_OUT, but there is no such results file"),
    ({OLD: "a record", PUBLISHED: "a record"}, f"{PUBLISHED}: in LEFT_OUT, but {CHECKS} checks it"),
    ({OLD: " "}, f"{OLD}: in LEFT_OUT without a reason")], ids=["gone", "checked", "no-reason"])
def test_a_wrong_entry_in_the_list_is_a_fault(repo, monkeypatch, left_out, fault):
    assert faults(repo, "1.0.0rc1", left_out, monkeypatch) == [fault]


@pytest.mark.parametrize("name, form", [
    ("submissions/mine/more/results_pg-t2.json", results.FORMAT), ("docs/results_pg-t2.json", results.FORMAT),
    ("docs/evidence/run/PG-T3.json", "another-format")], ids=["too-deep", "elsewhere", "other-format"])
def test_a_file_of_this_version_that_is_not_checked_is_a_fault_too(repo, monkeypatch, name, form):
    put(repo, name, "1.0.0rc1", form)
    said = faults(repo, "1.0.0rc1", {OLD: "a record"}, monkeypatch)
    assert len(said) == 1 and said[0].startswith(f"{name}: names version 1.0.0rc1")
