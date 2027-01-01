"""tools/contact_process.py on the runner episodes of tests/fixtures/records, on changed copies of them, and on records of a frozen set.

The expected peaks and shares are computed here from the raw arrays, with the force windows that tests/fixtures/records/manifest.json lists.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

import test_pgb_t2 as t2  # noqa: E402  (these two write format 2.1 records that the scorers take)
import test_pgb_t3 as t3  # noqa: E402
from spaceai_benchmark import frozen, record_format  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "tests" / "fixtures" / "records"
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
FIXTURES = MANIFEST["fixtures"]
WITH_RECORD = sorted(n for n, f in FIXTURES.items() if "record" in f["files"])
LIMITS = ROOT / MANIFEST["limits"]["b3_pilot"]["file"]
FORCE = "force.jaw_normal_substeps_n"
SUBSTEP_HZ = 600


def command(folders, tmp_path, limits=LIMITS, *more):
    """(exit code, table, JSON report, errors) of the command, run as a user runs it, with no graphics card in sight."""
    out = tmp_path / "out.json"
    done = subprocess.run([sys.executable, REPO / "tools" / "contact_process.py", *folders, "--limits", limits, "--json", out, *more],
                          capture_output=True, text=True, cwd=tmp_path, env={"CUDA_VISIBLE_DEVICES": "", "PATH": ""})
    return done.returncode, done.stdout, json.loads(out.read_text()) if out.exists() else None, done.stderr


def lines_of(table):
    """The episodes of the table: {name: {column: text}}."""
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("| ")]
    return {r[0]: dict(zip(rows[0], r)) for r in rows[1:]}


def raw_forces(name, folder=None):
    """max(F_L, F_R) a substep, read from the file itself."""
    folder = folder or ROOT / name
    if name in WITH_RECORD:
        values = pq.read_table(folder / FIXTURES[name]["files"]["record"]).column(FORCE).to_pylist()
    else:
        values = np.load(folder / "run" / "fields.npz")[FORCE]
    return np.asarray(values, dtype=float).reshape(-1, 2).max(axis=1)


def by_hand(name, folder=None):
    start, end = (FIXTURES[name]["expected"]["n21"][k] for k in ("window_first_substep", "window_end_exclusive"))
    force = raw_forces(name, folder)[start:end]
    return force.max(), (force > FIXTURES[name]["limit_n"]).sum() / (end - start), end - start


def changed_copy(name, tmp_path, change):
    """A copy of a fixture whose record table went through `change`."""
    folder = tmp_path / name
    shutil.copytree(ROOT / name, folder)
    path = folder / FIXTURES[name]["files"]["record"]
    pq.write_table(change(pq.read_table(path)), path)
    return folder


def with_forces(edit):
    """A change of the substep forces: edit(array of shape (substeps, 2)) in place."""
    def change(table):
        i, field = table.schema.get_field_index(FORCE), table.schema.field(FORCE)
        f = np.asarray(table.column(FORCE).to_pylist(), dtype=float).reshape(-1, 2)
        edit(f)
        return table.set_column(i, field, pa.array(f.reshape(len(table), -1).tolist(), type=field.type))
    return change


@pytest.fixture(scope="module")
def five(tmp_path_factory):
    return command([ROOT / n for n in sorted(FIXTURES)], tmp_path_factory.mktemp("five"))


def test_the_five_episodes_give_a_table_and_json(five):
    code, table, report, errors = five
    assert (code, errors, report["problems"], report["official_score"]) == (0, "", [], False)
    assert len(FIXTURES) == len(report["episodes"]) == 5
    assert list(lines_of(table)) == [e["record"] for e in report["episodes"]]
    assert [e["record"].split("/")[0] for e in report["episodes"]] == sorted(FIXTURES)
    assert "not an official score" in table and "not measured damage thresholds" in table


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_peak_and_share_over_the_limit_are_those_of_the_raw_forces(five, name):
    e = next(e for e in five[2]["episodes"] if e["record"].startswith(name + "/"))
    m, (peak, share, n) = e["metrics"], by_hand(name)
    limit = FIXTURES[name]["limit_n"]
    assert (e["task"], e["grade"], e["limit_n"]) == (FIXTURES[name]["task"], FIXTURES[name]["grade"], limit)
    assert m["window_substeps"] == n
    assert m["peak_force_n"] == pytest.approx(peak, rel=1e-12)
    assert m["peak_over_limit"] == pytest.approx(peak / limit, rel=1e-12)
    assert m["over_limit_share"] == pytest.approx(share, rel=1e-12)
    assert m["over_limit_time_s"] == pytest.approx(share * n / SUBSTEP_HZ, rel=1e-12)
    assert m["hold_force_median_n"] == pytest.approx(FIXTURES[name]["expected"]["n21"]["hold_median_n"], rel=1e-12)
    line = lines_of(five[1])[e["record"]]
    assert (line["Peak force (N)"], line["Time over limit (%)"]) == (f"{peak:.3f}", f"{100 * share:.2f}")


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_valid_columns_are_those_of_the_protocol_reference(five, name):
    m = next(e["metrics"] for e in five[2]["episodes"] if e["record"].startswith(name + "/"))
    ref = FIXTURES[name]["expected"].get("valid_substeps")
    if ref is None:  # run files only: the pad balance cannot be checked, and nothing stands in for it
        assert [m[k] for k in ("peak_force_valid_n", "peak_over_limit_valid", "over_limit_share_valid", "hold_force_median_valid_n",
                               "not_valid_substeps")] == [None] * 5
        return
    assert m["not_valid_substeps"] == ref["not_valid_substeps"]
    assert m["peak_force_valid_n"] == pytest.approx(ref["peak_valid_n"], rel=1e-12)
    assert m["over_limit_share_valid"] == pytest.approx(
        ref["over_limit_valid"] / (ref["window_substeps"] - ref["not_valid_substeps"]), rel=1e-12)


def test_failed_episodes_keep_their_line_with_their_outcome(five):
    for e in five[2]["episodes"]:
        name = e["record"].split("/")[0]
        checks = FIXTURES[name]["expected"]["n21"]["checks"]
        assert (e["success"], e["placed"]) == (all(checks.values()), checks["placed"])
        assert lines_of(five[1])[e["record"]]["Success"] == ("yes" if e["success"] else "no")
    assert not any(e["placed"] for e in five[2]["episodes"] if e["record"].startswith("pgt3_drop_g1/"))


@pytest.mark.parametrize("name", ["pgt3_success_g3", "pgt3_g1_touch_n21-01"])
def test_forces_raised_over_the_limit_raise_the_share(tmp_path, five, name):
    start = FIXTURES[name]["expected"]["n21"]["window_first_substep"]
    limit = FIXTURES[name]["limit_n"]

    def press(f):
        assert (f[start:start + 200] <= limit).all()
        f[start:start + 200] = limit + 1.0

    folder = changed_copy(name, tmp_path, with_forces(press))
    code, _, report, _ = command([folder], tmp_path)
    before = next(e["metrics"] for e in five[2]["episodes"] if e["record"].startswith(name + "/"))
    e = report["episodes"][0]
    assert code == 0 and e["metrics"]["over_limit_share"] > before["over_limit_share"]
    assert e["metrics"]["over_limit_share"] == pytest.approx(before["over_limit_share"] + 200 / before["window_substeps"], rel=1e-12)
    assert e["metrics"]["over_limit_share"] == pytest.approx(by_hand(name, folder)[1], rel=1e-12)
    # The run folder beside the copy still has the old forces, so its verdict is not taken for the copy.
    assert e["success"] is None and "forces of the run folder" in " ".join(e["notes"])


@pytest.mark.parametrize("channel", [FORCE, "object.centroid", "robot.gripper_width_setpoint_m", "contact.non_pad"])
def test_a_record_without_a_channel_is_an_error_that_names_both(tmp_path, channel):
    folder = changed_copy("pgt3_success_g3", tmp_path, lambda t: t.drop_columns([channel]))
    code, table, report, errors = command([folder, ROOT / "pgt3_drop_g1"], tmp_path)
    assert code == 2
    assert "pgt3_success_g3/pgt3_success_draft.parquet" in errors and f"{channel} is missing" in errors
    bad, good = (next(e for e in report["episodes"] if n in e["record"]) for n in ("success_g3", "drop_g1"))
    assert set(bad["metrics"].values()) == {None} and channel in bad["error"]
    assert good["error"] is None and good["metrics"]["peak_force_n"] > 0  # the other episode is still measured


@pytest.mark.parametrize("finite", [True, False])
def test_a_nan_force_is_an_error_that_names_the_record_and_the_channel(tmp_path, finite):
    def change(table):
        def spoil(f):
            f[3000:3010, 0] = np.nan
        table = with_forces(spoil)(table)
        if finite:
            return table
        flags = [i != 300 for i in range(len(table))]  # the format lets the force be NaN here; there is no number for it all the same
        return table.set_column(table.schema.get_field_index("finite"), table.schema.field("finite"), pa.array(flags))

    folder = changed_copy("pgt3_success_g3", tmp_path, change)
    code, table, report, errors = command([folder], tmp_path)
    assert code == 2 and "pgt3_success_draft.parquet" in errors and FORCE in errors
    assert set(report["episodes"][0]["metrics"].values()) == {None}
    line = next(iter(lines_of(table).values()))
    assert (line["Peak force (N)"], line["Time over limit (%)"]) == ("n/a", "n/a")


def with_footer(**keys):
    """A change of the footer keys; None takes the key away."""
    def change(table):
        footer = json.loads(table.schema.metadata[b"physgraspgen"])
        footer = {k: v for k, v in {**footer, **keys}.items() if v is not None}
        return table.replace_schema_metadata({**table.schema.metadata, b"physgraspgen": json.dumps(footer).encode()})
    return change


@pytest.mark.parametrize(("change", "said"), [
    (lambda t: t.slice(0, 500), "n_steps: 808 but the trajectory has 500 rows"),
    (lambda t: t.slice(0, 807), "n_steps: 808 but the trajectory has 807 rows"),
    (lambda t: with_footer(n_steps=500)(t.slice(0, 500)), "source_n_frames: the runner recorded 808 but the trajectory has 500 rows"),
    (lambda t: with_footer(n_steps=500, source_n_frames=500, source_cut_at_row=500)(t.slice(0, 500)), "source_cut_at_row: 500"),
    (with_footer(n_steps=900), "n_steps: 900 but the trajectory has 808 rows"),
    (with_footer(n_steps=None), "n_steps: must be an integer"),
    (with_footer(recorded_fps=30), "recorded_fps: 30"),
    (lambda t: t.slice(300), "sim_step: steps are not consecutive from 1"),
], ids=["tail", "last_row", "tail_and_n_steps", "export_cut", "longer_footer", "no_n_steps", "other_rate", "head"])
def test_a_record_that_is_not_the_whole_episode_is_an_error_without_metrics(tmp_path, change, said):
    folder = changed_copy("pgt3_drop_g1", tmp_path, change)
    code, table, report, errors = command([folder, ROOT / "pgt3_success_g3"], tmp_path)
    assert code == 2 and "pgt3_drop_g1/pgt3_drop_draft.parquet" in errors and said in errors
    bad, good = (next(e for e in report["episodes"] if n in e["record"]) for n in ("drop_g1", "success_g3"))
    assert set(bad["metrics"].values()) == {None} and said in bad["error"]
    line = lines_of(table)[bad["record"]]
    assert (line["Peak force (N)"], line["Time over limit (%)"]) == ("n/a", "n/a")
    assert good["error"] is None and good["metrics"]["peak_force_n"] > 0


def with_rows(rows, **values):
    """A change that writes one value over some rows of the scalar columns waypoint and phase."""
    def change(table):
        for key, value in values.items():
            name = f"robot.{key}"
            i, field = table.schema.get_field_index(name), table.schema.field(name)
            column = table.column(name).to_pylist()
            column[rows] = [value] * len(column[rows])
            table = table.set_column(i, field, pa.array(column, type=field.type))
        return table
    return change


def with_nan(name, row=None):
    """A change that makes a row of a float column NaN, or every row."""
    def change(table):
        i, field = table.schema.get_field_index(name), table.schema.field(name)
        a = np.array(table.column(name).to_pylist(), dtype=float)
        a[slice(None) if row is None else row] = np.nan
        return table.set_column(i, field, pa.array(a.tolist(), type=field.type))
    return change


def assert_refused(name, tmp_path, change, *said):
    """The changed copy ends in an error that names the record and says `said`, and its line has no metric."""
    code, table, report, errors = command([changed_copy(name, tmp_path, change)], tmp_path)
    assert code == 2 and FIXTURES[name]["files"]["record"] in errors
    assert [t for t in said if t not in errors] == []
    assert set(report["episodes"][0]["metrics"].values()) == {None}
    line = next(iter(lines_of(table).values()))
    assert (line["Peak force (N)"], line["Time over limit (%)"]) == ("n/a", "n/a")


ROUTE_FAULTS = {
    # 982 rows: hold 502 to 651, the second place waypoint 862 to 906, the last waypoint 952 to 981.
    "waypoint_of_the_last_row": ("pgt3_g1_touch_n21-01", with_rows(slice(981, 982), waypoint=0), "row 981"),
    "phase_of_one_row": ("pgt3_g1_touch_n21-01", with_rows(slice(700, 701), phase="hold"), "row 700"),
    "both_of_one_row": ("pgt3_g1_touch_n21-01", with_rows(slice(100, 101), waypoint=6, phase="hold"), "row 100"),
    "a_waypoint_out_of_the_route": ("pgt3_g1_touch_n21-01", with_rows(slice(981, 982), waypoint=12), "row 981"),
    "an_early_opening": ("pgt3_g1_touch_n21-01", with_rows(slice(850, 862), waypoint=9), "12 rows"),
    "the_route_of_pg_t2": ("pgt2_g2_fixed_n21-01", with_rows(slice(869, 870), waypoint=0), "row 869"),
    # The runner's first route, 808 rows: wait 0 to 5, close 6 to 237, release 688 to 732.
    "first_route_waypoint": ("pgt3_drop_g1", with_rows(slice(807, 808), waypoint=0), "row 807"),
    "first_route_phase": ("pgt3_drop_g1", with_rows(slice(100, 101), phase="release"), "row 100"),
    "first_route_both": ("pgt3_success_g3", with_rows(slice(680, 688), waypoint=6, phase="release"), "8 rows"),
}


@pytest.mark.parametrize("fault", ROUTE_FAULTS)
def test_a_row_off_the_arm_plan_is_an_error_without_metrics(tmp_path, fault):
    name, change, said = ROUTE_FAULTS[fault]
    assert_refused(name, tmp_path, change, "robot.waypoint and robot.phase", said)


@pytest.mark.parametrize("channel", [c.name for c in record_format.columns_of(record_format.task_record("PG-T3"))])
def test_a_record_without_any_one_column_of_the_format_is_an_error(tmp_path, channel):
    assert_refused("pgt3_success_g3", tmp_path, lambda t: t.drop_columns([channel]), f"channel {channel} is missing")


@pytest.mark.parametrize("channel", ["object.bbox_min", "object.bbox_max", "robot.ee_pose", "robot.gripper_width_cmd_m",
                                     "force.ground_force_mag"])
def test_a_nan_in_a_column_of_the_verdict_is_an_error(tmp_path, channel):
    assert_refused("pgt2_g2_fixed_n21-01", tmp_path, with_nan(channel, 400), channel)


def test_a_record_of_a_frozen_set_needs_the_values_of_the_verdict(tmp_path):
    records, fz = tmp_path / "records", tmp_path / "frozen"
    records.mkdir()
    path, row_id = t3.write_t3(records)
    pq.write_table(with_nan("object.bbox_min")(pq.read_table(path)), path)
    entry = frozen.write_rows([t3.frozen_row(row_id)], fz / "pg-t3" / "train.jsonl")
    (fz / "manifest.json").write_text(json.dumps({"cells": [{"task": "PG-T3", "cell": "train", "rows_file": entry}]}))
    code, _, report, errors = command([records], tmp_path, t2.limits_file(tmp_path), "--frozen", fz)
    assert code == 2 and path.name in errors and "object.bbox_min" in errors
    assert set(report["episodes"][0]["metrics"].values()) == {None}


def test_a_shorter_record_is_measured_only_when_it_says_why_it_stopped(tmp_path):
    def cut(stop_reason):
        def change(table):
            task = json.loads(table.schema.metadata[b"physgraspgen"])["task"]
            return with_footer(n_steps=600, source_n_frames=600, task={**task, "stop_reason": stop_reason})(table.slice(0, 600))
        return change

    name = "pgt2_g2_fixed_n21-01"
    assert_refused(name, tmp_path / "cut", cut(None), "600 rows, the arm plan has 870")
    folder = changed_copy(name, tmp_path / "stopped", cut("dropped"))
    code, _, report, _ = command([folder], tmp_path)
    start = FIXTURES[name]["expected"]["n21"]["window_first_substep"]
    assert code == 0 and report["episodes"][0]["metrics"]["peak_force_n"] == raw_forces(name, folder)[start:].max()


@pytest.mark.parametrize(("fault", "said"), [("nan", FORCE), ("missing", FORCE), ("torn", "not a readable runner folder"),
                                             ("cut", "partial episode"), ("phase", "substep 100 is in 'hold'")])
def test_a_broken_runner_folder_is_an_error(tmp_path, fault, said):
    name = "pgt3_g1_fixed_n21-01"
    folder = tmp_path / name
    shutil.copytree(ROOT / name, folder)
    path = folder / "run" / "fields.npz"
    with np.load(path) as z:
        arrays = {k: z[k].copy() for k in z.files}
    if fault == "torn":
        path.write_bytes(path.read_bytes()[:1000])
    else:
        if fault == "nan":
            arrays[FORCE][5000, 1] = np.nan
        elif fault == "phase":
            arrays["phase_index"][100] = arrays["phase_names"].tolist().index("hold")
        elif fault == "cut":
            arrays.update({k: v[:5000] for k, v in arrays.items() if k != "phase_names"})
        else:
            del arrays[FORCE]
        np.savez(path, **arrays)
    code, _, report, errors = command([folder], tmp_path)
    assert code == 2 and name in errors and said in errors
    assert set(report["episodes"][0]["metrics"].values()) == {None}


def test_an_empty_folder_and_a_bad_limits_file_are_errors(tmp_path):
    (tmp_path / "empty").mkdir()
    code, _, _, errors = command([tmp_path / "empty"], tmp_path)
    assert code == 2 and "empty" in errors and "no *.parquet record" in errors
    code, table, _, errors = command([ROOT / "pgt3_success_g3"], tmp_path, tmp_path / "none.json")
    assert code == 1 and table == "" and "none.json" in errors


def test_records_of_a_frozen_set_get_the_scorers_verdict_the_rows_limit_and_a_line_for_a_failed_policy(tmp_path):
    records, runs, fz = tmp_path / "seed-0" / "records", tmp_path / "seed-0" / "runs", tmp_path / "frozen"
    records.mkdir(parents=True)
    limits = t2.limits_file(tmp_path)
    (records / "run_manifest.json").write_text(json.dumps(t2.manifest()))
    rows = [t2.half_row(t2.write_t2(records, uid=f"r{i}", cell="train_half", grip=grip, limit_n=1.45, row_id=f"r{i}")[1])
            for i, grip in enumerate((1.0, 2.0))]
    rows += [{**rows[0], "row_id": r} for r in ("r2", "r3")]
    for row_id, exit_code in (("r2", 3), ("r3", 124)):  # the policy failed; the computer stopped the run
        (runs / row_id).mkdir(parents=True)
        (runs / row_id / "FAILED").write_text(f"{exit_code}\n")
    entry = frozen.write_rows(rows, fz / "pg-t2" / "train_half.jsonl")
    (fz / "manifest.json").write_text(json.dumps({"cells": [{"task": "PG-T2", "cell": "train_half", "rows_file": entry}]}))

    code, _, report, errors = command([tmp_path / "seed-0"], tmp_path, limits, "--frozen", fz)
    good, over, failed, stopped = report["episodes"]
    # Half of the 2.9 N of G3: the row's own limit, not the grade's.
    assert (good["limit_n"], good["verdict"], good["verdict_source"], good["notes"]) == (1.45, "success", "pgb-t2-v1", [])
    assert (good["metrics"]["peak_force_n"], good["metrics"]["over_limit_share"]) == (1.0, 0.0)
    assert (over["success"], over["failure_class"], over["metrics"]["over_limit_share"]) == (False, "over_limit_before_lift", 1.0)
    assert (failed["success"], failed["failure_class"], failed["error"]) == (False, "policy_error", None)
    assert set(failed["metrics"].values()) == {None}
    assert code == 2 and "runs/r3" in errors and "code 124" in errors and "r2" not in errors
    assert stopped["success"] is None


def test_a_run_without_a_record_and_without_a_reason_is_an_error(tmp_path):
    records, runs = tmp_path / "seed-0" / "records", tmp_path / "seed-0" / "runs"
    records.mkdir(parents=True)
    t2.write_t2(records, uid="r0", row_id="r0")
    for row_id in ("r0", "r1"):  # run_benchmark.py was killed during r1, or the export of its record failed
        (runs / row_id).mkdir(parents=True)
    code, _, report, errors = command([tmp_path / "seed-0"], tmp_path, t2.limits_file(tmp_path))
    assert code == 2 and "runs/r1: the run left neither a record nor a FAILED file" in errors and "runs/r0" not in errors
    assert [e["success"] for e in report["episodes"]][1:] == [None] and set(report["episodes"][1]["metrics"].values()) == {None}


@pytest.mark.parametrize("given, noted", [([0.8, 1.6, 2.9], False), ([0.8, 1.6, 2.5], True)])
def test_pg_t3_limits_other_than_the_files_get_a_note(tmp_path, given, noted):
    records, fz = tmp_path / "records", tmp_path / "frozen"
    records.mkdir()
    row = t3.frozen_row(t3.write_t3(records, uid="r0", grip=2.0, row_id="r0", limit_n=given)[1])
    entry = frozen.write_rows([row], fz / "pg-t3" / "train.jsonl")
    (fz / "manifest.json").write_text(json.dumps({"cells": [{"task": "PG-T3", "cell": "train", "rows_file": entry}]}))
    code, _, report, _ = command([records], tmp_path, t2.limits_file(tmp_path), "--frozen", fz)
    said = "the policy was given 0.8, 1.6, 2.5 N, this limits file says 0.8, 1.6, 2.9 N"
    assert code == 0 and (said in report["episodes"][0]["notes"]) == noted


def test_a_pg_t3_record_of_a_frozen_set_gets_the_verdict_of_its_scorer(tmp_path):
    records, fz = tmp_path / "records", tmp_path / "frozen"
    records.mkdir()
    limits = t2.limits_file(tmp_path)
    grips = {"r0": 2.0, "r1": 3.0}  # G3: 2.9 N
    rows = [t3.frozen_row(t3.write_t3(records, uid=r, grip=grip, row_id=r, limit_n=[0.8, 1.6, 2.9])[1]) for r, grip in grips.items()]
    entry = frozen.write_rows(rows, fz / "pg-t3" / "train.jsonl")
    (fz / "manifest.json").write_text(json.dumps({"cells": [{"task": "PG-T3", "cell": "train", "rows_file": entry}]}))
    code, _, report, errors = command([records], tmp_path, limits, "--frozen", fz)
    assert (code, errors) == (0, "")
    good, over = report["episodes"]
    assert (good["success"], good["verdict_source"], good["limit_n"], good["notes"]) == (True, "pgb-t3-v1", 2.9, [])
    assert (good["metrics"]["peak_force_n"], good["metrics"]["over_limit_share"]) == (2.0, 0.0)
    assert (over["success"], over["metrics"]["over_limit_share"], over["metrics"]["over_limit_share_valid"]) == (False, 1.0, 1.0)
