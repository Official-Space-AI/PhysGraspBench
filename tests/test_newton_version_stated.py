"""The versions of Newton and Warp that docs/scope.md gives for the published scores are the only ones that can be installed."""

import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from spaceai_benchmark import protocol

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
STATED = re.compile(r"\*\*The published scores were made with Newton (\d+(?:\.\d+)+) and Warp (\d+(?:\.\d+)+)\.\*\*")


def stated() -> dict:
    """Package -> the version the page gives, which it says once."""
    (newton, warp), = STATED.findall((ROOT / "docs/scope.md").read_text(encoding="utf-8"))
    return {"newton": newton, "warp-lang": warp}


def conditions(package) -> list:
    """Every requirement of pyproject.toml on a package, in the dependencies, the extras and the dependency groups."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lists = [project["project"].get("dependencies", []), *project["project"].get("optional-dependencies", {}).values(),
             *project.get("dependency-groups", {}).values()]
    said = [r for some in lists for r in some if isinstance(r, str)]  # a group may also include another one, as a table
    return [r for r in said if canonicalize_name(Requirement(r).name) == package]


def allows_only(requirement, version) -> bool:
    """Whether a requirement is one exact pin on `version`."""
    r = Requirement(requirement)
    return r.url is None and [(s.operator, s.version) for s in r.specifier] == [("==", version)]


@pytest.mark.parametrize("package", ["newton", "warp-lang"])
def test_only_the_stated_version_can_be_installed(package):
    asked = conditions(package)
    assert asked, f"pyproject.toml does not ask for {package}"
    assert [r for r in asked if not allows_only(r, stated()[package])] == []


@pytest.mark.parametrize("package", ["newton", "warp-lang"])
def test_the_lock_file_has_the_stated_version(package):
    locked = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    assert [p["version"] for p in locked if p["name"] == package] == [stated()[package]]


def test_the_stated_versions_are_those_the_records_must_name():
    assert stated() == {"newton": protocol.NEWTON_VERSION, "warp-lang": protocol.WARP_VERSION}


@pytest.mark.parametrize("requirement", ["newton", "newton>=1.8.0", "newton~=1.8.0", "newton==1.8.*", "newton>=1.8,<1.10", "newton==1.9.0",
                                         "newton[examples]>=1.8.0", "newton @ https://example.com/newton-1.8.0-py3-none-any.whl"])
def test_a_wider_condition_or_another_version_is_seen(requirement):
    assert allows_only("newton==1.8.0", "1.8.0") and not allows_only(requirement, "1.8.0")
