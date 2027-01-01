"""Runner rollout records in tests/fixtures/records: each one through the validator and the scorers that exist today.

The fixtures are runner episodes: records and limits copied byte for byte, run.json
without the run's host and settled-state path, fields.npz cut to the arrays n21.score_run reads;
tests/fixtures/records/README.md gives their sources. manifest.json holds every file's sha256, the source run files'
sha256 and every expected value; these tests recompute the values with this code.
`valid_substeps` is a reference of protocol section 2 for the C2 and C3 scorers to compare with; it is not a scorer.
The fixtures were run under scoring config v3 (contact ke 1e5), so they are checked against the settings they carry.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import pgb_t1, protocol, scoring_config
from spaceai_benchmark.runner import n21

pytest.importorskip("pyarrow")
from spaceai_benchmark import record_check as rc  # noqa: E402

ROOT = Path(__file__).resolve().parent / "fixtures" / "records"
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
FIXTURES = MANIFEST["fixtures"]
WITH_RECORD = sorted(n for n, f in FIXTURES.items() if "record" in f["files"])
SUB = protocol.SUBSTEPS
# Protocol section 2: the 0.1 N added to every bound. The same number as protocol.PAD_BALANCE_SLACK_N.
BALANCE_TOL_N = 0.1


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_path(name):
    return ROOT / name / FIXTURES[name]["files"]["record"]


def limits_path(name):
    return ROOT / MANIFEST["limits"][FIXTURES[name]["limits"]]["file"]


def same(actual, expected):
    """Equal, with floats compared to 1e-12 relative."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            same(actual[k], v) for k, v in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(same(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, float):
        return actual == pytest.approx(expected, rel=1e-12)
    return actual == expected


def valid_substeps(path, mass_kg, mu, limit_n):
    """Protocol section 2 on one record: force window, not-valid substeps, peak over valid substeps, force verdict.

    Choices the protocol leaves open, taken as the checks of Dec 8 took them:
    a is the central second difference of object.centroid at 60 Hz, given to the row's ten substeps, and |a| is its
    full magnitude (the record has no closing-axis column, and the full magnitude bounds that component from above);
    every contact.non_pad event of a substep counts, with no D3 window; a static shape (body_id -1) is support
    (`ground` below), as eval_protocol section 2 says. pgb_t2 takes only static shapes named as support groups;
    every event in these records is the static `plate`, so the two rules agree here (test below).
    The window ends at the first row of the release waypoint whose width setpoint rises, the row resolution of a
    record; M and mu are not record fields, so they come from the run's run.json.
    """
    table, _ = rc.read_record(path)
    n = len(table)
    col = lambda name: table.column(name).to_pylist()  # noqa: E731
    F = np.asarray(col("force.jaw_normal_substeps_n"), dtype=np.float64).reshape(n * SUB, 2)
    c = np.asarray(col("object.centroid"), dtype=np.float64)
    a = np.full_like(c, np.nan)
    a[1:-1] = (c[2:] - 2 * c[1:-1] + c[:-2]) * protocol.SIM_FPS ** 2
    ma = mass_kg * np.repeat(np.linalg.norm(a, axis=1), SUB)
    ground, other = np.zeros(n * SUB), np.zeros(n * SUB)
    for events in col("contact.non_pad"):
        for e in events:
            (ground if e["body_id"] == -1 else other)[e["substep"]] += e["normal_force_n"]
    bound = np.nan_to_num(ma + BALANCE_TOL_N + mu * ground + np.sqrt(1 + mu ** 2) * other, nan=np.inf)

    phase = np.asarray(col("robot.phase"))
    waypoint = np.asarray(col("robot.waypoint"))
    setpoint = np.asarray(col("robot.gripper_width_setpoint_m"))
    # The prototype route names the release rows; the full path writes them as its last place waypoint.
    if (phase == "release").any():
        release = phase == "release"
    else:
        release = (phase == "place") & (waypoint == waypoint[phase == "place"].max())
    opening = np.flatnonzero(release[1:] & (np.diff(setpoint) > 0)) + 1
    end = int(opening[0]) * SUB if opening.size else n * SUB
    fjaw = F.max(axis=1)
    first = int(np.flatnonzero(fjaw[:end] > protocol.PAD_CONTACT_THRESHOLD_N)[0])

    k = np.arange(n * SUB)
    window = (k >= first) & (k < end)
    not_valid = window & (np.abs(F[:, 0] - F[:, 1]) > bound)
    valid = window & ~not_valid
    over = window & (fjaw > limit_n)
    out = {"window": [first, end], "window_substeps": int(window.sum()), "not_valid_substeps": int(not_valid.sum()),
           "over_limit_substeps": int(over.sum()), "over_limit_valid": int((over & valid).sum()),
           "over_limit_not_valid": int((over & not_valid).sum()), "peak_n": float(fjaw[window].max()),
           "peak_valid_n": float(fjaw[valid].max()),
           "peak_valid_substep": int(np.flatnonzero(valid)[fjaw[valid].argmax()])}
    # An episode that would fail only on not-valid substeps reports force not valid (protocol section 2).
    out["force"] = "fail" if out["over_limit_valid"] else "force not valid" if out["over_limit_not_valid"] else "ok"
    reopens = bool((np.diff(setpoint)[end // SUB:] < 0).any())
    return out, reopens


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_fixture_files_are_the_listed_bytes(name):
    d = ROOT / name
    listed = FIXTURES[name]["sha256"]
    present = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and p.name != "README.md"}
    assert present == set(listed)
    for rel, digest in listed.items():
        assert sha256(d / rel) == digest, rel
    assert (d / "README.md").is_file()


def test_limits_files_are_the_listed_bytes():
    for entry in MANIFEST["limits"].values():
        assert sha256(ROOT / entry["file"]) == entry["sha256"]


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_run_json_leaves_out_the_host_and_the_settled_state_path(name):
    assert MANIFEST["run_json_removed_keys"] == ["device.host", "start_state.file"]
    run = json.loads((ROOT / name / "run" / "run.json").read_text())
    assert "host" not in run["device"] and "file" not in run["start_state"]
    assert set(FIXTURES[name]["source_sha256"]) == {"run/run.json", "run/fields.npz"}


def test_no_fixture_text_names_a_home_directory():
    for p in sorted(ROOT.rglob("*")):
        if p.suffix in (".json", ".md"):
            assert "/home/" not in p.read_text(), p.relative_to(ROOT)


@pytest.mark.parametrize("name", WITH_RECORD)
def test_the_record_footer_names_the_source_run_files(name):
    # The footer pins the run.json and fields.npz the record was made from; manifest.json keeps their sha256.
    _, footer = rc.read_record(record_path(name))
    pinned = footer["generation_provenance"]["files_sha256"]
    source = FIXTURES[name]["source_sha256"]
    assert (pinned["run.json"], pinned["fields.npz"]) == (source["run/run.json"], source["run/fields.npz"])


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_each_fixture_carries_the_scoring_config_it_was_run_under(name):
    # v3, contact ke 1e5: run before v4 set ke to 1e4. Checked against what the run carries, not the protocol.
    under = MANIFEST["recorded_under"]
    values = scoring_config.load(under["scoring_config"])
    assert scoring_config.values_sha256(values) == under["values_sha256"]
    run = json.loads((ROOT / name / "run" / "run.json").read_text())
    solver, contact = run["settings"]["solver"], run["settings"]["contact"]
    assert contact["ke_n_per_m"] == values["contact"]["ke_n_per_m"] == under["contact_ke_n_per_m"]
    assert (contact["kd"], solver["iterations"]) == (values["contact"]["kd"], values["solver"]["iterations"])
    if "record" in FIXTURES[name]["files"]:
        _, footer = rc.read_record(record_path(name))
        assert footer["benchmark"]["scoring_config_hash"] == under["values_sha256"]


@pytest.mark.parametrize("name", WITH_RECORD)
def test_every_non_pad_event_is_the_static_plate(name):
    # So the support by body_id -1 (eval_protocol section 2, the reference) and by support-group name (pgb_t2) agree here.
    table, _ = rc.read_record(record_path(name))
    events = [e for row in table.column("contact.non_pad").to_pylist() for e in row]
    assert events and all(e["body_id"] == -1 and e["shape_id"] >= 0 and e["link_name"] == "plate" for e in events)


@pytest.mark.parametrize("name", WITH_RECORD)
def test_the_validator_lists_exactly_the_known_gaps(name):
    problems = [[p.code, p.where] for p in rc.validate_record(record_path(name))]
    assert problems == FIXTURES[name]["expected"]["record_check"]


def test_the_pgt2_record_names_the_limits_file_it_was_given():
    name = "pgt2_g2_fixed_n21-01"
    with_limits = rc.validate_record(record_path(name), limits_path=limits_path(name))
    assert [[p.code, p.where] for p in with_limits] == FIXTURES[name]["expected"]["record_check"]
    _, footer = rc.read_record(record_path(name))
    assert footer["benchmark"]["limit_n"] == FIXTURES[name]["limit_n"]


@pytest.mark.parametrize("name", WITH_RECORD)
def test_pgb_t1_scores_or_refuses_each_record(name):
    expected = FIXTURES[name]["expected"]["pgb_t1"]
    if "refused" in expected:
        with pytest.raises(pgb_t1.Refused) as err:
            pgb_t1.score_record(record_path(name))
        assert err.value.word == expected["refused"]
        return
    scored = pgb_t1.score_record(record_path(name))
    for criterion in ("B", "C"):
        assert {k: scored[criterion][k] for k in expected[criterion]} == expected[criterion]


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_n21_scores_each_run(name):
    expected = FIXTURES[name]["expected"]
    scored = n21.score_run(ROOT / name / "run", limits_path(name))
    assert same({k: scored[k] for k in expected["n21"]}, expected["n21"])
    assert n21.score_run(ROOT / name / "run")["status"] == expected["n21_status_without_limits"]


@pytest.mark.parametrize("name", WITH_RECORD)
def test_the_record_carries_the_runs_jaw_forces_and_window(name):
    table, footer = rc.read_record(record_path(name))
    with np.load(ROOT / name / "run" / "fields.npz") as fields:
        forces = fields["force.jaw_normal_substeps_n"]
    in_record = np.asarray(table.column("force.jaw_normal_substeps_n").to_pylist()).reshape(-1, 2)
    assert footer["benchmark"]["substeps_per_step"] == SUB
    assert np.array_equal(in_record, forces)
    run = json.loads((ROOT / name / "run" / "run.json").read_text())
    assert run["prototype"]["object_mass_kg"] == FIXTURES[name]["object_mass_kg"]
    assert run["settings"]["contact"]["mu"] == FIXTURES[name]["mu"]
    # The record's row-resolution window is the substep window n21 reads from the run.
    n21_window = [FIXTURES[name]["expected"]["n21"][k] for k in ("window_first_substep", "window_end_exclusive")]
    assert FIXTURES[name]["expected"]["valid_substeps"]["window"] == n21_window


@pytest.mark.parametrize("name", WITH_RECORD)
def test_valid_substeps_reference(name):
    fx = FIXTURES[name]
    got, reopens = valid_substeps(record_path(name), fx["object_mass_kg"], fx["mu"], fx["limit_n"])
    assert same(got, fx["expected"]["valid_substeps"])
    assert not reopens  # no fixture moves its setpoint inward after the window, so none tests the reopen guard


def test_the_touch_episode_fails_n21_only_on_substeps_that_are_not_valid():
    # Dec 8 and Dec 14: 543 over-limit substeps break pad balance with no non-pad contact, and the 3 set-down
    # substeps break it beyond the plate's friction bound, so the episode reports force not valid, not a failure.
    fx = FIXTURES["pgt3_g1_touch_n21-01"]
    assert fx["expected"]["n21"]["status"] == "dry_run_fail"
    got, _ = valid_substeps(record_path("pgt3_g1_touch_n21-01"), fx["object_mass_kg"], fx["mu"], fx["limit_n"])
    assert got["over_limit_substeps"] == got["over_limit_not_valid"] == fx["expected"]["n21"]["over_limit_substeps"]
    assert got["force"] == "force not valid"
