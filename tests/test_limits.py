import copy
import json
from pathlib import Path

import pytest

from spaceai_benchmark import limits, tasks


def entry(grade, status="provisional", flim=2.0, fsafe=None, rng=(0.0, 5.0)):
    return {
        "species": "tofu",
        "grade": grade,
        "status": status,
        "flim_n": flim,
        "fsafe_n": fsafe,
        "tested_range_n": None if rng is None else list(rng),
        "n_specimens": 25,
        "jig": {"name": "test"},
        "source_records_sha256": ["a" * 64],
    }


def b3():
    return {
        "format": limits.FORMAT,
        "format_version": limits.FORMAT_VERSION,
        "version": "20261208_b3",
        "date": "2026-12-08",
        "source": "b3",
        "pilot": True,
        "scoring_rule": "nominal",
        "entries": [entry("G1", flim=0.8), entry("G2", flim=1.6), entry("G3", flim=2.9)],
    }


def write(tmp_path, data, name=None):
    p = tmp_path / (name or limits.file_name(data["version"]))
    p.write_text(json.dumps(data))
    return p


def test_valid_file_and_cli(tmp_path, capsys):
    p = write(tmp_path, b3())
    assert limits.validate_file(p) == []
    data, sha = limits.load(p)
    assert len(sha) == 64 and data["version"] == "20261208_b3"
    assert limits.main([str(p)]) == 0
    assert "valid" in capsys.readouterr().out


@pytest.mark.parametrize("change, expect", [
    (lambda d: d.update(date="2026-12-09"), "not the version's date"),
    (lambda d: d.update(source="b4"), "not the version's source"),
    (lambda d: d.update(version="b3"), "is not <yyyymmdd>_<source>"),
    (lambda d: d.update(format_version="2.0"), "format must be"),
    (lambda d: d.update(scoring_rule="strict"), "scoring_rule"),
    (lambda d: d.update(scoring_rule="conservative"), "scoring_rule"),
    (lambda d: d["entries"].__setitem__(0, entry("G1", status="Nominal only", flim=0.8, rng=(1.0, 5.0))),
     "below the tested range bottom"),
    (lambda d: d["entries"].__setitem__(0, entry("G1", status="Established", flim=1.0, fsafe=1.5)), "above flim_n"),
    (lambda d: d.update(extra=1), "unknown keys"),
    (lambda d: d["entries"].append(entry("G3")), "listed twice"),
    (lambda d: d["entries"].__setitem__(0, entry("G1", status="Qualified", flim=1.0)), "flim_n must be null"),
    (lambda d: d["entries"].__setitem__(0, entry("G1", status="Established", flim=1.0)), "needs fsafe_n"),
    (lambda d: d["entries"].__setitem__(0, entry("G1", status="Nominal only", flim=1.0, fsafe=0.5)),
     "fsafe_n must be null"),
    (lambda d: d["entries"].__setitem__(0, entry("G1", flim=6.0)), "above the tested range top"),
    (lambda d: d["entries"].__setitem__(0, entry("G1", status="Nominal only", rng=None)), "tested_range_n is needed"),
    (lambda d: d["entries"][0].update(status="Nominal only", jig=None), "jig must be"),
    (lambda d: d["entries"].__setitem__(0, entry("G1", rng=(3.0, 1.0))), "0 <= low < high"),
    (lambda d: d["entries"][0].update(source_records_sha256=["XYZ"]), "sha256 hex"),
    (lambda d: d["entries"][0].update(source_records_sha256=[]), "no source record hash"),
    (lambda d: d["entries"][0].pop("source_records_sha256"), "missing keys"),
    (lambda d: d["entries"][0].update(status="Established", fsafe_n=0.5, source_records_sha256=None),
     "needs source record hashes"),
    (lambda d: d["entries"][0].update(status="Good"), "is not one of"),
    (lambda d: d["entries"][0].update(jig={}), "jig must be"),
])
def test_problems_are_found(tmp_path, change, expect):
    data = b3()
    change(data)
    problems = limits.validate(data, name="limits_20261208_b3.json")
    assert any(expect in p for p in problems), problems


TOFU = Path(__file__).resolve().parents[1] / "limits" / "limits_20261224_press.json"


def test_the_tofu_limits_file():
    """The tofu limits: set by the benchmark, scored on Flim, with nothing said of tests."""
    data, _ = limits.load(TOFU)
    assert data["pilot"] is False and {e["status"] for e in data["entries"]} == {limits.SET_NOT_MEASURED}
    assert {e["grade"]: (limits.role(e), limits.scoring_limit(e)) for e in data["entries"]} == {
        "G1": (limits.ROLE_SCORED, 1.0), "G2": (limits.ROLE_SCORED, 2.5), "G3": (limits.ROLE_SCORED, 3.4)}
    assert all(e[k] is None for e in data["entries"] for k in limits.OF_TESTS)
    given = [limits.given_to_policy(data, shape, "tofu", grade, ("G1", "G2", "G3"))
             for shape, grade in (("one", "G1"), ("one", "G2"), ("one", "G3"), ("ascending_list_of_3", "G1"))]
    assert given == [1.0, 2.5, 3.4, [1.0, 2.5, 3.4]]


def test_a_limit_set_by_the_benchmark_names_no_test():
    """Every field of a test must be null and Flim a number; the table of roles the scoring signature lists stays as it was."""
    data, _ = limits.load(TOFU)
    for k, v in (("fsafe_n", 0.5), ("tested_range_n", [0.0, 5.0]), ("n_specimens", 25), ("jig", {"name": "pad"}),
                 ("source_records_sha256", ["a" * 64])):
        other = copy.deepcopy(data)
        other["entries"][0][k] = v
        assert limits.validate(other) == [f"entries[0]: {k} must be null, no test gave this limit"]
    for v in (None, 0.0, True):
        other = copy.deepcopy(data)
        other["entries"][0]["flim_n"] = v
        assert limits.validate(other) == ["entries[0]: flim_n must be a positive number"]
    assert limits.SET_NOT_MEASURED not in limits.STATUS_ROLES
    weak = {**data["entries"][0], "flim_n": 0.3}
    assert limits.role(weak) == limits.ROLE_FORCE_ONLY


def test_a_provisional_limit_may_leave_out_its_tests():
    data = b3()
    data["entries"][0].update(tested_range_n=None, jig=None, source_records_sha256=None)
    assert limits.validate(data) == []
    assert limits.role(data["entries"][0]) == limits.ROLE_SCORED and limits.limit_given(data["entries"][0]) == 0.8
    data["entries"][0]["n_specimens"] = None
    assert limits.validate(data) == ["entries[0]: n_specimens must be a non-negative integer"]


def allowed_holds(t):
    """{(grade, share of its limit): (lowest, highest hold force)} of the force-scored cells of a task, under TOFU."""
    data, _ = limits.load(TOFU)
    out = {}
    for cell in t.cells:
        for card in cell.objects if cell.force_scored else ():
            grade = next(o for o in t.objects if o.id == card).grade
            limit = cell.given_share * limits.scoring_limit(limits.entry(data, "tofu", grade))
            out[grade, cell.given_share] = tuple(b * limit for b in t.hold_force.band)
    return out


def one_force(ranges):
    """Whether one hold force lies in every one of the ranges."""
    return max(lo for lo, _ in ranges) <= min(hi for _, hi in ranges)


def test_no_force_passes_every_row_of_a_start():
    """The hold floor stands on these numbers: when a limit changes and this fails, compute protocol.HOLD_FLOOR_OF_LIMIT again."""
    t2, t3 = allowed_holds(tasks.PG_T2), allowed_holds(tasks.PG_T3)
    assert set(t3) == {("G1", 1.0), ("G2", 1.0), ("G3", 1.0)} and set(t2) == set(t3) | {("G3", 0.5)}
    assert not one_force(t3.values())                                  # PG-T3 runs a start in all three grades
    assert not one_force([t2["G3", 1.0], t2["G3", 0.5]])               # PG-T2 runs a Train start under both limits
    # Stew and pan-fry tofu have the same stiffness, so PG-T3 leaves a force that passes in both. In PG-T2 they are never two rows of one start.
    assert one_force([t3["G2", 1.0], t3["G3", 1.0]]) and tasks.TOFU_G2.card.E_pa == tasks.TOFU_G3.card.E_pa
    assert not one_force([t2["G1", 1.0], t2["G2", 1.0]])               # GA-P: a force that is always the same passes one of its two grades


def test_the_check_finds_a_force_that_passes_everywhere():
    assert one_force([(0.6, 1.0), (1.0, 1.4)]) and not one_force([(0.6, 1.0), (0.9, 1.4), (1.1, 1.5)])


def test_file_name_must_carry_the_version(tmp_path):
    p = write(tmp_path, b3(), name="limits_latest.json")
    assert any("file name" in p for p in limits.validate_file(p))


def test_every_problem_is_reported_at_once():
    data = b3()
    data["date"] = "2026-01-01"
    data["entries"][0]["status"] = "Good"
    data["entries"][1]["jig"] = {}
    assert len(limits.validate(data)) == 3


def test_strict_json(tmp_path):
    p = tmp_path / "limits_20261208_b3.json"
    p.write_text('{"format": "a", "format": "b"}')
    assert limits.validate_file(p)[0].startswith("unreadable")
    for bad in ("NaN", "1e999"):
        p.write_text(json.dumps(b3()).replace("0.8", bad))
        assert limits.validate_file(p)[0].startswith("unreadable")


def test_roles_and_given_limits():
    # Scored on Flim; a limit under 3 x 0.13 N is force-only.
    assert limits.role(entry("G3", flim=2.9)) == limits.ROLE_SCORED
    assert limits.scoring_limit(entry("G3", flim=2.9)) == 2.9
    weak = entry("G1", flim=0.3)
    assert limits.role(weak) == limits.ROLE_FORCE_ONLY and limits.scoring_limit(weak) is None
    assert limits.limit_given(weak) == 5.0
    q = entry("G2", status="Qualified", flim=None, rng=(0.0, 4.0))
    assert limits.role(q) == limits.ROLE_QUALIFIED and limits.scoring_limit(q) == 4.0
    u = entry("G2", status="Unscored", flim=None, rng=None)
    assert limits.role(u) == limits.ROLE_FORCE_ONLY
    with pytest.raises(ValueError):
        limits.limit_given(u)
    e = entry("G1", status="Insufficient onset range", flim=None)
    assert limits.limit_given(e) == 5.0


def test_entry_lookup():
    data = copy.deepcopy(b3())
    assert limits.entry(data, "tofu", "G2")["flim_n"] == 1.6
    with pytest.raises(KeyError):
        limits.entry(data, "rice_cake", "G1")


def test_the_scoring_hash_takes_the_numbers_and_nothing_else():
    """Two files with the same limits, told in other words and under another name, score under one hash."""
    grades = [("tofu", g) for g in ("G1", "G2", "G3")]
    data = b3()
    was = limits.scoring_sha256(data, grades)
    other = copy.deepcopy(data)
    other.update(version="20261224_other", date="2026-12-24", source="other", pilot=False, note="other words")
    for e in other["entries"]:
        e.update(status="Nominal only", n_specimens=0, jig={"name": "none"}, source_records_sha256=None, note="other words")
    other["entries"].reverse()
    assert limits.validate(other) == [] and limits.scoring_sha256(other, reversed(grades)) == was
    assert limits.scoring_sha256(limits.load(Path(__file__).parent / "fixtures/limits_20261224_benchmark.json")[0], grades) == was
    assert limits.scoring_sha256(limits.load(TOFU)[0], grades) != was    # other numbers
    for change in ({"flim_n": 0.9}, {"flim_n": 0.3}, {"status": "Unscored", "flim_n": None, "tested_range_n": None}):
        other["entries"][-1].update(change)
        assert limits.scoring_sha256(other, grades) != was
    # A grade of another food changes nothing for these three.
    data["entries"].append({**entry("G1", flim=1.7), "species": "mochi"})
    assert limits.scoring_sha256(data, grades) == was
    assert limits.scoring_sha256(data, grades[:2]) != was
