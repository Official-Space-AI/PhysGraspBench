"""THIRD_PARTY_NOTICES.md against the repository: its paths are here, every file known to come from outside is in one of its
entries, and the licence texts it points to are here."""

import json
import re
from pathlib import Path

import pytest

from spaceai_benchmark.runner import robot_meshes

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"
DATA = ROOT / "src/spaceai_benchmark/data"
# The folders git keeps files in; what a user downloads or runs (data/, runs/, outputs/) is not looked at.
FOLDERS = ("cells", "docs", "frozen", "licenses", "limits", "src", "tests", "tools")
QUOTED = re.compile(r"`([^`\n]+)`")
# A quoted path and, after a folder, the names in brackets that say which of its files are meant.
LISTED = re.compile(r"`([^`\n]+)`(?:\s+\(([^)]*)\))?")

# Files confirmed by hand to hold work from outside; the searches below find new ones by their words or their type.
ROBOT = [f"src/spaceai_benchmark/data/robot/{name}" for name in robot_meshes.MESH_SHA256]
CODE = {".py", ".sh", ".toml", ".yaml", ".yml"}
SHAPES = {".stl", ".obj", ".ply", ".dae", ".usd", ".usda", ".usdc", ".usdz", ".glb", ".gltf", ".step", ".stp", ".urdf"}
# A copyright line of somebody else, or words that say where code was taken from.
FROM_OUTSIDE = re.compile(r"copyright (?:\(c\)|©) [\d, -]+(?!SpaceAI)[a-z]|\badapted from\b|\bupstream\b[^\n]*\bexample\b", re.I)


def entries() -> dict:
    """{title: {label: text}} of the notices, a label for each `- Label:` of an entry."""
    out = {}
    for part in re.split(r"^## ", NOTICES.read_text(encoding="utf-8"), flags=re.M)[1:]:
        title, _, body = part.partition("\n")
        assert title not in out, f"two entries are called {title!r}"
        out[title] = dict(re.findall(r"^- (\w+): (.*?)(?=^- |\Z)", body, flags=re.M | re.S))
    return out


def named_files() -> list:
    """The paths in the Files lines. A folder followed by names in brackets stands for those files only; one without names ends
    in a slash and stands for all it holds."""
    out = []
    for e in entries().values():
        for path, names in LISTED.findall(e.get("Files", "")):
            inside = QUOTED.findall(names) if path.endswith("/") else []
            out += [path + name for name in inside] or [path]
    return out


def absent() -> list:
    """The paths of this repository that the notices name and that are not here."""
    quoted = QUOTED.findall(NOTICES.read_text(encoding="utf-8"))
    ours = [q for q in quoted if "/" in q and q.split("/")[0] in FOLDERS]       # the others are paths in another repository
    return sorted(p for p in {*ours, *named_files()} if not (ROOT / p).exists())


def missing(paths) -> list:
    """Those of `paths` that no entry covers, by name or by its folder."""
    named = named_files()
    return [p for p in paths if not any(p == n or (n.endswith("/") and p.startswith(n)) for n in named)]


def files(suffixes) -> list:
    return sorted(p.relative_to(ROOT).as_posix() for folder in FOLDERS for p in (ROOT / folder).rglob("*")
                  if p.suffix.lower() in suffixes and p != Path(__file__).resolve())


def test_every_entry_says_source_licence_and_changes():
    assert entries()
    assert {t: sorted({"Source", "Licence", "Changes"} - set(e)) for t, e in entries().items()
            if not {"Source", "Licence", "Changes"} <= set(e)} == {}


def test_the_paths_are_here():
    assert absent() == []


@pytest.mark.parametrize("path", ROBOT)
def test_a_wrong_file_name_is_found(path, tmp_path, monkeypatch):
    """One name changed in the notices, also one that stands in brackets after its folder: the wrong path is reported, and the
    file it stood for is no longer in an entry."""
    folder, _, name = path.rpartition("/")
    text = NOTICES.read_text(encoding="utf-8")
    quoted = f"`{path}`" if f"`{path}`" in text else f"`{name}`"
    changed = tmp_path / "notices.md"
    changed.write_text(text.replace(quoted, quoted.replace(name, "nonexistent.file"), 1), encoding="utf-8")
    monkeypatch.setitem(globals(), "NOTICES", changed)
    assert absent() == [f"{folder}/nonexistent.file"]
    assert missing([path]) == [path]


@pytest.mark.parametrize("path", ROBOT)
def test_a_confirmed_file_is_here_and_in_an_entry(path):
    assert (ROOT / path).is_file()
    assert missing([path]) == []


def test_code_that_says_it_is_from_outside_is_in_an_entry():
    said = [p for p in files(CODE) if FROM_OUTSIDE.search((ROOT / p).read_text(encoding="utf-8"))]
    assert FROM_OUTSIDE.search("# Copyright (c) 2026 The Newton Developers")       # the search finds what it should
    assert missing(said) == []


def test_shape_files_are_in_an_entry():
    found = files(SHAPES)
    assert set(ROBOT) <= set(found)
    assert missing(found) == []


def test_other_packaged_shapes_have_a_manifest_that_says_they_are_our_own():
    unsaid = []
    for p in sorted(DATA.rglob("*.npz")):
        manifest = DATA / "meshes" / f"{p.stem}.json"
        own = manifest.exists() and "no third-party content" in json.loads(manifest.read_text(encoding="utf-8"))["rights"]
        if not own:
            unsaid.append(p.relative_to(ROOT).as_posix())
    assert missing(unsaid) == []


def test_the_licence_texts_are_here():
    cited = {t: [q for q in QUOTED.findall(e["Licence"]) if "/" in q] for t, e in entries().items()}
    assert [t for t, paths in cited.items() if not paths] == []
    assert [p for paths in cited.values() for p in paths if not (ROOT / p).is_file() or not (ROOT / p).stat().st_size] == []
    kept = {p.relative_to(ROOT).as_posix() for p in (ROOT / "licenses").iterdir()}
    assert kept - {p for paths in cited.values() for p in paths} == set()
