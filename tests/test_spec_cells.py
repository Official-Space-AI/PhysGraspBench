import dataclasses
import hashlib
from pathlib import Path

import pytest
import yaml

from spaceai_benchmark import cells, outside, protocol, scene, spec, tasks
from spaceai_benchmark.spec import DeclarationError

REPO = Path(__file__).resolve().parents[1]


def replace_cell(task, name, **over):
    return dataclasses.replace(task, cells=tuple(
        dataclasses.replace(c, **over) if c.name == name else c for c in task.cells))


def with_task(new):
    return tuple(new if t.id == new.id else t for t in tasks.TASKS)


def problems_of(task_list):
    with pytest.raises(DeclarationError) as e:
        spec.check(task_list)
    return e.value.problems


# ----- The declarations as the design states them -----


def test_declarations_are_valid():
    tasks.check_all()


def test_time_caps_follow_the_arm_path():
    assert tasks.PG_T1.episode_frames == tasks.PG_T2.episode_frames == 870
    assert tasks.PG_T3.episode_frames == 982
    assert round(tasks.PG_T2.time_cap_s, 2) == 14.5
    assert round(tasks.PG_T3.time_cap_s, 2) == 16.37
    assert tasks.task("pg-t3") is tasks.PG_T3 and tasks.task("PG-T1") is tasks.PG_T1


def test_one_shared_scene():
    assert all(t.scene is scene.SCENE for t in tasks.TASKS)
    assert tasks.PG_T1.judge is tasks.PG_T2.judge is tasks.PG_T3.judge


def test_rows_add_up_to_the_evaluation_set():
    own = {(t.id, c.name): c.rows for t in tasks.TASKS for c in t.cells if c.rows_from is None}
    assert own == {("PG-T2", "train"): 120, ("PG-T2", "ga_s"): 60, ("PG-T2", "ga_p"): 60, ("PG-T2", "train_half"): 120,
                   ("PG-T3", "train"): 150, ("PG-T3", "ga_s"): 60}
    assert sum(own.values()) == protocol.TOTAL_ROWS
    assert dict(tasks.PG_T2.cell("ga_p").derived_per_object()) == {"tofu_g1": 30, "tofu_g2": 30}
    assert dict(tasks.PG_T3.cell("train").derived_per_object()) == {"tofu_g1": 50, "tofu_g2": 50, "tofu_g3": 50}


def test_headline_cells_of_each_task():
    def headline(t):
        return [c.name for c in t.cells if c.headline]

    assert headline(tasks.PG_T1) == ["train", "ga_s", "ga_p"]
    assert headline(tasks.PG_T2) == ["train", "ga_p", "train_half"]
    assert headline(tasks.PG_T3) == ["train"]
    assert [c.name for c in tasks.PG_T2.cells if c.force_scored] == ["train", "ga_p", "train_half"]


def test_ga_s_settings_and_their_rows():
    settings = tasks.PG_T2.ga_s_settings()
    assert len(settings) == 8
    combos = {tuple(v for _, v in s.values) for s in settings}
    assert combos == {(a, b, c) for a in (-0.015, 0.015) for b in (-30.0, 30.0) for c in (0.003, 0.009)}
    # Design 0-16: settings 0 to 3 get one start setting more than 4 to 7.
    assert tasks.PG_T2.cell("ga_s").rows_per_setting(8) == (8, 8, 8, 8, 7, 7, 7, 7)
    assert tasks.PG_T3.cell("ga_s").rows_per_setting(8) == (9, 9, 9, 9, 6, 6, 6, 6)
    # The balanced order gives every level of every factor the same rows.
    rows = tasks.PG_T2.cell("ga_s").rows_per_setting(8)
    for j in range(3):
        per_level = {}
        for s, n in zip(settings, rows):
            per_level[s.values[j][1]] = per_level.get(s.values[j][1], 0) + n
        assert set(per_level.values()) == {30}


def test_scene_numbers_derived_as_the_design_states():
    assert scene.front_camera_position_m() == pytest.approx((0.664, 0.333, 0.278), abs=5e-4)
    front, wrist = scene.CAMERAS
    assert (front.fx_px, wrist.fx_px) == (386.3, 228.5)
    assert (front.swing[2].low, front.swing[2].high) == (0.4635, 0.504)
    assert scene.LAYOUT.workspace_z_m == (-0.071, 0.229)
    g3 = tasks.TOFU_G3
    assert g3.nominal_width_across_m() == pytest.approx(0.018404, abs=1e-6)
    assert g3.start_width_m(g3.nominal_width_across_m()) == pytest.approx(0.048404, abs=1e-6)
    assert g3.start_width_m(0.2) == protocol.JAW_WIDTH_RANGE_M[1]
    assert g3.nominal_mass_kg == pytest.approx(0.013287, abs=1e-6)
    assert g3.horizontal_half_diagonal_m() == pytest.approx(0.0152, abs=1e-4)
    assert g3.horizontal_half_diagonal_m(1.05) == pytest.approx(0.0160, abs=1e-4)
    assert g3.horizontal_half_diagonal_m() + scene.PLACE_TOL_M == pytest.approx(0.0352, abs=1e-4)
    assert dict(scene.PHYSICS)["solver"][1] == ("iterations", protocol.SOLVER_ITERATIONS)


def test_declared_mesh_is_the_registered_n10_mesh():
    meshes = pytest.importorskip("spaceai_benchmark.meshes")
    asset = meshes.load(tasks.TOFU_MESH.id)
    m = tasks.TOFU_MESH
    assert (asset.sha256, len(asset.vertices), len(asset.tets)) == (m.sha256, m.nodes, m.tets)
    assert asset.extent_m.tolist() == list(m.extent_m) and asset.volume_m3 == pytest.approx(m.volume_m3, rel=1e-12)
    assert asset.closing_axis == m.closing_axis
    scale = {"x": 1.02, "y": 0.97, "z": 1.01}
    g3 = tasks.TOFU_G3
    assert meshes.mass_kg(asset, scale, g3.card.density_kg_m3) == pytest.approx(
        g3.nominal_mass_kg * 1.02 * 0.97 * 1.01, rel=1e-12)
    assert meshes.width_across_m(asset, scale) == pytest.approx(g3.nominal_width_across_m() * 0.97, rel=1e-12)


def test_row_fields_follow_the_n10_mesh_names():
    names = [f.name for f in tasks.ROW_FIELDS]
    assert {"mesh_id", "mesh_sha256", "axis_scale", "rest_mesh_sha256"} <= set(names)
    assert "asset_id" not in names
    assert [d.field for d in tasks.PER_ROW_PHYSICS[:3]] == ["axis_scale.x", "axis_scale.y", "axis_scale.z"]
    assert all(o.mesh is tasks.TOFU_MESH and o.mesh.id == "tofu_piece" for o in tasks.TOFU)


def test_rows_hold_no_limit_and_pg_t3_gets_a_list():
    assert not any("limit" in f.name for f in tasks.ROW_FIELDS)
    assert tasks.PG_T2.force_limit.shape == "one"
    assert tasks.PG_T3.force_limit.shape == "ascending_list_of_3"
    assert tasks.PG_T2.hold_force == tasks.PG_T3.hold_force and tasks.PG_T3.hold_force.band == (0.6, 1.0)
    for t in (tasks.PG_T2, tasks.PG_T3):
        assert t.contract.instruction.endswith("Hold it with at least 60 % of that limit.") and "hold_in_band" in t.contract.stages
        assert outside.INSTRUCTIONS[t.id].endswith("Hold it with at least 60 % of that limit.")
    assert tasks.PG_T3.touch_rule.max_contact_starts == 3
    assert tasks.PG_T1.force_limit is None


def test_hashes_see_a_changed_value():
    h = spec.declaration_hash(tasks.PG_T2)
    j = dataclasses.replace(tasks.JUDGE_CARRY_10CM, hold_seconds=3.0)
    assert spec.declaration_hash(dataclasses.replace(tasks.PG_T2, judge=j)) != h
    assert spec.declaration_hash(tasks.PG_T2) == h
    # The frozen set and item 1 of the rollout signature see the instruction, not the judge.
    rolls = spec.rollout_declaration_hash(tasks.PG_T2)
    assert spec.rollout_declaration_hash(dataclasses.replace(tasks.PG_T2, judge=j)) == rolls
    told = dataclasses.replace(tasks.PG_T2.contract, instruction="Pick it up.")
    assert spec.rollout_declaration_hash(dataclasses.replace(tasks.PG_T2, contract=told)) != rolls
    assert set(spec.rollout_declaration(tasks.PG_T3)) >= {"instruction", "time_cap_frames", "stages", "early_failure"}
    assert spec.judge_constants(tasks.PG_T3)["hold_force"]["band"] == [0.6, 1.0]


# ----- Invalid combinations are refused -----


@pytest.mark.parametrize("make, expect", [
    (lambda: with_task(replace_cell(tasks.PG_T2, "ga_p", objects=("tofu_g3", "tofu_g2"),
                                    per_object=(("tofu_g3", 30), ("tofu_g2", 30)))), "not held out"),
    (lambda: with_task(dataclasses.replace(tasks.PG_T2, contract=dataclasses.replace(
        tasks.PG_T2.contract, held_out_objects=("tofu_g1", "tofu_g2", "tofu_g3")))), "both in training"),
    (lambda: with_task(replace_cell(tasks.PG_T2, "ga_p", rows=61)), "start settings give"),
    (lambda: with_task(replace_cell(tasks.PG_T2, "ga_p", per_object=(("tofu_g1", 31), ("tofu_g2", 29)))),
     "object rule gives"),
    (lambda: with_task(replace_cell(tasks.PG_T3, "train", seed_base=100_000)), "seeds overlap PG-T2/train"),
    (lambda: with_task(replace_cell(tasks.PG_T3, "train", seed_base=5_000)), "below the evaluation seeds"),
    (lambda: with_task(replace_cell(tasks.PG_T2, "ga_s", force_scored=True)), "central grasp"),
    (lambda: with_task(dataclasses.replace(tasks.PG_T2, episode_frames=800)), "waypoints add up"),
    (lambda: with_task(replace_cell(tasks.PG_T1, "aux_pg_t3_train", headline=True)), "another route"),
    (lambda: with_task(dataclasses.replace(tasks.PG_T2, row_fields=tasks.ROW_FIELDS + (
        spec.RowField("limit_n", "float", "N", "limit"),))), "limits file"),
    (lambda: with_task(replace_cell(tasks.PG_T1, "train", rows_from=("PG-T2", "nope"))), "not declared"),
    (lambda: with_task(dataclasses.replace(tasks.PG_T2, grasp_factors=tuple(
        dataclasses.replace(r, held_out=(r.train[0], r.train[1])) for r in tasks.GRASP_FACTORS))),
     "inside the training range"),
    (lambda: with_task(dataclasses.replace(tasks.PG_T2, per_row_physics=(
        dataclasses.replace(tasks.PER_ROW_PHYSICS[0], why=""),) + tasks.PER_ROW_PHYSICS[1:])), "no reason"),
    (lambda: with_task(replace_cell(tasks.PG_T3, "ga_s", start_settings=19, rows=57,
                                    per_object=(("tofu_g1", 19), ("tofu_g2", 19), ("tofu_g3", 19)))),
     "the protocol gives 60"),
    (lambda: with_task(replace_cell(tasks.PG_T2, "train_half", given_share=1.0)), "given share"),
    (lambda: with_task(replace_cell(tasks.PG_T2, "train_half", starts_from="nope")), "nope"),
    (lambda: with_task(replace_cell(tasks.PG_T2, "train_half", seed_base=130_000)), "seed"),
    (lambda: with_task(replace_cell(tasks.PG_T2, "train", given_share=0.0)), "given share"),
])
def test_invalid_combinations_are_refused(make, expect):
    problems = problems_of(make())
    assert any(expect in p for p in problems), problems


def test_pick_jitter_beyond_the_plate_is_refused():
    big = dataclasses.replace(scene.SCENE, layout=dataclasses.replace(scene.LAYOUT, pick_jitter_m=0.04))
    problems = problems_of(tuple(dataclasses.replace(t, scene=big) for t in tasks.TASKS))
    assert any("beyond the inner radius" in p for p in problems)


def test_every_problem_is_listed_at_once():
    bad = replace_cell(tasks.PG_T2, "ga_p", rows=61, force_scored=True, grasp="ga_s")
    problems = problems_of(with_task(bad))
    assert len(problems) >= 3


# ----- Generated cell files -----


def test_generate_writes_one_file_per_cell_and_a_manifest():
    files = cells.generate()
    expected = ({f"{t.slug}/{c.name}.yaml" for t in tasks.TASKS for c in t.cells} | {cells.MANIFEST})
    assert set(files) == expected
    assert len(expected) == 12
    assert cells.generate() == files
    for path, text in files.items():
        assert text.startswith("# Generated, edit the declaration, not this file.")
        assert yaml.safe_load(text)
    manifest = yaml.safe_load(files[cells.MANIFEST])
    assert manifest["rows_of_their_own"] == 570
    for e in manifest["cells"]:
        assert e["sha256"] == hashlib.sha256(files[e["file"]].encode()).hexdigest()
        doc = yaml.safe_load(files[e["file"]])
        assert doc["generated"]["declaration_sha256"] == e["declaration_sha256"]
        assert doc["cell"]["rows"] == e["rows"]
        assert doc["declaration"]["id"] == e["task"]


def test_cell_file_content():
    doc = yaml.safe_load(cells.generate()["pg-t2/ga_s.yaml"])
    c = doc["cell"]
    assert c["grasp"]["kind"] == "ga_s" and len(c["grasp"]["settings"]) == 8
    assert [s["rows"] for s in c["grasp"]["settings"]] == [8, 8, 8, 8, 7, 7, 7, 7]
    assert c["seed_base"] == 110_000 and "110000 + i" in c["seed_rule"] and "k mod 8" in c["seed_rule"]
    assert c["build_command"].endswith("--cell ga_s --out frozen/pg-t2/ga_s.jsonl")
    t1 = yaml.safe_load(cells.generate()["pg-t1/train.yaml"])["cell"]
    assert t1["rows_from"] == {"task": "PG-T2", "cell": "train", "new_rollouts": 0}
    half = yaml.safe_load(cells.generate()["pg-t2/train_half.yaml"])["cell"]
    assert (half["starts_from"], half["given_share"]) == ("train", 0.5) and "seed_base" not in half
    assert half["seed_rule"].startswith("no draws of its own") and half["build_command"].endswith("frozen/pg-t2/train_half.jsonl")
    t3 = yaml.safe_load(cells.generate()["pg-t3/train.yaml"])["cell"]
    assert "one row per object" in t3["seed_rule"]
    assert t3["grasp"]["lateral_offset_m"]["uniform"] == [-0.002, 0.002]


def test_generator_refuses_and_writes_nothing(tmp_path):
    bad = with_task(replace_cell(tasks.PG_T2, "ga_p", rows=61))
    with pytest.raises(DeclarationError):
        cells.write(tmp_path / "out", bad)
    assert not (tmp_path / "out").exists()


def test_cli_write_check_and_single_cell(tmp_path, capsys):
    out = tmp_path / "cells"
    assert cells.main(["--out", str(out)]) == 0
    assert cells.main(["--out", str(out), "--check"]) == 0
    f = out / "pg-t2" / "train.yaml"
    f.write_text(f.read_text() + "# hand edit\n")
    stale = out / "pg-t2" / "old.yaml"
    stale.write_text(cells.HEADER + "old: 1\n")
    assert cells.main(["--out", str(out), "--check"]) == 1
    text = capsys.readouterr().out
    assert "changed: pg-t2/train.yaml" in text and "stale: pg-t2/old.yaml" in text
    assert cells.main(["--out", str(out)]) == 0
    assert not stale.exists()
    assert cells.main(["--out", str(out), "--check"]) == 0
    assert cells.main(["--task", "pg-t3", "--cell", "ga_p"]) == 2
    assert cells.main(["--task", "pg-t9", "--cell", "train"]) == 2
    assert cells.main(["--task", "PG-T2"]) == 2
    capsys.readouterr()
    assert cells.main(["--task", "PG-T2", "--cell", "train"]) == 0
    assert yaml.safe_load(capsys.readouterr().out)["cell"]["rows"] == 120


def test_committed_cells_are_up_to_date():
    assert cells.differences(REPO / "cells") == []
