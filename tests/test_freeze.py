"""Stage 1 of freezing: candidate draws, rows of a start setting, CPU gates and settle jobs (CPU only)."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import freeze, limits, protocol, rollout, tasks
from spaceai_benchmark.runner import n21_rows


def test_every_cell_with_rows_is_found():
    found = [(t.id, c.name) for t, c in freeze.cells_with_rows()]
    assert found == [("PG-T2", "train"), ("PG-T2", "ga_s"), ("PG-T2", "ga_p"), ("PG-T2", "train_half"),
                     ("PG-T3", "train"), ("PG-T3", "ga_s")]
    with pytest.raises(ValueError):
        freeze.find_cell("PG-T1", "train")


def test_draws_are_the_n21_draws_of_the_same_seed():
    rows, _ = n21_rows.load()
    _, cell = freeze.find_cell("PG-T2", "train")
    cell = dataclasses.replace(cell, seed_base=n21_rows.FIRST_SEED)
    for i, row in enumerate(rows.values()):
        expected = {k: v for k, v in row.items() if k != "row_id"}
        assert freeze.draw_setting(cell, i) == expected


def test_draws_stay_inside_the_seed_band():
    _, cell = freeze.find_cell("PG-T2", "train")
    with pytest.raises(ValueError):
        freeze.draw_setting(cell, protocol.CELL_SEED_BAND)


def test_grasp_pose_is_the_n21_grasp_at_zero_yaw():
    rows, _ = n21_rows.load()
    for row in rows.values():
        p, q = freeze.grasp_pose({**row, "approach_yaw_deg": 0.0})
        p0, q0 = n21_rows.row_grasp(row)
        assert np.array_equal(p, p0) and np.array_equal(q, q0)


def test_approach_yaw_turns_the_closing_axis_and_the_offset():
    rows, _ = n21_rows.load()
    row = {**rows["n21-01"], "approach_yaw_deg": 30.0, "lateral_offset_m": 0.015}
    p, q = freeze.grasp_pose(row, centre_xy=(0.0, 0.0))
    # The offset of 15 mm lies along the turned pad width.
    assert np.isclose(np.hypot(p[0], p[1]), 0.015)
    assert np.isclose(np.degrees(np.arctan2(p[1], p[0])), 180.0 + 30.0 - 360.0)


def test_ga_s_rows_take_setting_k_mod_8():
    t, cell = freeze.find_cell("PG-T2", "ga_s")
    settings = freeze.ga_s_settings(t)
    assert len(settings) == 8
    setting = freeze.draw_setting(cell, 0)
    for k in range(16):
        (row,) = freeze.rows_for(t, cell, setting, k)
        assert row["ga_s_setting"] == k % 8
        for name, value in settings[k % 8].values:
            assert row[name] == value


def test_central_rows_keep_the_train_draw():
    t, cell = freeze.find_cell("PG-T2", "train")
    setting = freeze.draw_setting(cell, 3)
    (row,) = freeze.rows_for(t, cell, setting, 7)
    assert row["ga_s_setting"] is None
    assert row["lateral_offset_m"] == setting["lateral_offset_m"]
    assert row["row_id"] == "pg-t2-train-007" and row["seed"] == 100_003


def test_cycle_cell_alternates_the_objects():
    t, cell = freeze.find_cell("PG-T2", "ga_p")
    setting = freeze.draw_setting(cell, 0)
    grades = [freeze.rows_for(t, cell, setting, k)[0]["grade"] for k in range(4)]
    assert grades == ["G1", "G2", "G1", "G2"]


def test_each_cell_gives_one_row_per_grade_on_one_start_setting():
    t, cell = freeze.find_cell("PG-T3", "train")
    rows = freeze.rows_for(t, cell, freeze.draw_setting(cell, 0), 4)
    assert [r["grade"] for r in rows] == ["G1", "G2", "G3"]
    assert {r["start_setting_id"] for r in rows} == {"pg-t3-train-004"}
    assert len({r["row_id"] for r in rows}) == 3
    geometry = {k: v for k, v in rows[0].items() if k not in ("row_id", "grade", "card_id", "mass_kg")}
    for r in rows[1:]:
        assert {k: v for k, v in r.items() if k not in ("row_id", "grade", "card_id", "mass_kg")} == geometry


def test_rule_4_rejects_a_pad_below_the_floor():
    t, cell = freeze.find_cell("PG-T2", "ga_s")
    (row,) = freeze.rows_for(t, cell, freeze.draw_setting(cell, 0), 0)
    ok, why, lowest = freeze.pad_plate_check(freeze.row_plan(row))
    assert ok and why is None and lowest > 0
    ok, why, lowest = freeze.pad_plate_check(freeze.row_plan({**row, "pad_clearance_m": -0.002}))
    assert not ok and "plate floor" in why and lowest < 0


def test_settle_job_leaves_the_grasp_out():
    t, cell = freeze.find_cell("PG-T2", "ga_s")
    setting = freeze.draw_setting(cell, 0)
    a, b = (freeze.rows_for(t, cell, setting, k)[0] for k in (0, 5))
    assert a["approach_yaw_deg"] != b["approach_yaw_deg"] or a["lateral_offset_m"] != b["lateral_offset_m"]
    ja, jb = freeze.settle_job(a), freeze.settle_job(b)
    assert ja == jb
    assert not {"lateral_offset_m", "approach_yaw_deg", "pad_clearance_m", "ga_s_setting"} & set(ja)


def test_preselect_lists_every_object_of_accepted_and_spare_candidates():
    t, cell = freeze.find_cell("PG-T2", "ga_p")
    pre, jobs = freeze.preselect(t, cell, n=2, extra=1)
    assert [a["k"] for a in pre["accepted"]] == [0, 1] and not pre["rejected"]
    assert [s["candidate"] for s in pre["spares"]] == [2]
    assert len(jobs) == 3 * 2
    assert len({j["settle_id"] for j in jobs}) == len(jobs)
    assert {j["card_id"] for j in jobs} == {"tofu_g1", "tofu_g2"}
    again, jobs_again = freeze.preselect(t, cell, n=2, extra=1)
    assert again == pre and jobs_again == jobs


def test_spares_are_five_percent_and_at_least_two():
    assert freeze.spares(20) == 2 and freeze.spares(60) == 3 and freeze.spares(120) == 6
    assert tasks.PG_T2.cells[0].start_settings == 120


def test_start_pose_s_does_not_depend_on_the_grasp_setting():
    t, cell = freeze.find_cell("PG-T2", "ga_s")
    setting = freeze.draw_setting(cell, 0)
    starts = set()
    for k in range(8):
        (row,) = freeze.rows_for(t, cell, setting, k)
        p, q = freeze.row_plan(row).tool0_at(0.0)
        starts.add((tuple(np.round(p, 12)), tuple(np.round(q * np.sign(q[3] or 1.0), 12))))
    assert len(starts) == 1


def test_train_plan_is_the_n21_plan():
    rows, _ = n21_rows.load()
    row = {**rows["n21-02"], "approach_yaw_deg": 0.0, "task": "PG-T2"}
    assert freeze.row_plan(row).plan_hash() == n21_rows.row_plan(rows["n21-02"], "PG-T2").plan_hash()


# ----- Stage 3 with stand-in settle results -----

def _base_card(path):
    c = tasks.TOFU_G2.card
    path.write_text(f'''name = "tofu"
[material]
E = {c.E_pa}
nu = {c.nu}
density = {c.density_kg_m3}
k_damp = {c.k_damp}
[contact]
particle_radius = {c.particle_radius_m}
[grasp]
soft_contact_mu = {c.mu}
[geometry]
rot_quat = [0.0, 0.0, 0.0, 1.0]
[provisional]
status = "literature-provisional"
mesh_sha256 = "{tasks.TOFU_MESH.sha256}"
''', encoding="utf-8")
    return path


def _fake_settle(frozen_dir, job, passed=True, shift_mm=0.3):
    import json

    state = frozen_dir / freeze.STATE_DIR / f"{job['settle_id']}.npz"
    state.parent.mkdir(parents=True, exist_ok=True)
    np.savez(state, x=np.arange(3) + job["seed"])
    nominal = freeze.grasp_pose({**job, "row_id": "x", "lateral_offset_m": 0.0, "approach_yaw_deg": 0.0,
                                 "pad_clearance_m": 0.003})[0]
    res = {"settle_id": job["settle_id"], "passed": passed, "gate": {"support_force_within_5pct": passed},
           "card_sha256": freeze._card_sha256(frozen_dir, job["card_id"]),
           "nominal_pose": [0.0] * 7, "settled_pose": [0.0] * 7,
           "settled_centre_xy_m": [nominal[0] + 1e-3 * shift_mm, nominal[1]],
           "state_file": state.name, "state_sha256": freeze.frozen.file_sha256(state)}
    d = frozen_dir / freeze.SETTLE_DIR / job["settle_id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "settle.json").write_text(json.dumps(res), encoding="utf-8")


def test_build_takes_the_next_candidate_when_a_settle_fails(tmp_path):
    freeze.grade_cards(_base_card(tmp_path / "tofu.toml"), tmp_path / "frozen" / freeze.CARD_DIR)
    fz = tmp_path / "frozen"
    t, cell = freeze.find_cell("PG-T2", "ga_p")
    _, jobs = freeze.preselect(t, cell, n=2, extra=1)
    for j in jobs:
        _fake_settle(fz, j, passed=not (j["seed"] == cell.seed_base and j["card_id"] == "tofu_g1"))
    out = freeze.build_cell(t, cell, fz, n=2)
    rows = freeze.frozen.read_rows(fz / "pg-t2" / "ga_p.jsonl", out["rows_file"])
    # Candidate 0 fails as G1 (k = 0), so candidate 1 becomes k = 0 with G1, candidate 2 k = 1 with G2.
    assert [(r["seed"], r["grade"]) for r in rows] == [(cell.seed_base + 1, "G1"), (cell.seed_base + 2, "G2")]
    rej = freeze.frozen.read_rows(fz / "pg-t2" / "ga_p.rejected.jsonl", out["rejected_file"])
    assert [r["candidate"] for r in rej] == [0] and "settle gate" in rej[0]["reason"]
    for r in rows:
        assert freeze.frozen.file_sha256(fz / r["arm_plan_file"]) == r["arm_plan_sha256"]
        assert freeze.frozen.file_sha256(fz / r["settled_state_file"]) == r["settled_state_sha256"]
        assert r["card_sha256"] == freeze._card_sha256(fz, r["card_id"])
    man = freeze.write_manifest(fz, [out])
    assert not man["complete"]
    assert man["cells"][0]["rollout_declaration_sha256"] == rollout.task_declaration("PG-T2")
    assert "declaration_sha256" not in man["cells"][0]
    row, digest = freeze.load_frozen_row(fz, "PG-T2", "ga_p", rows[1]["row_id"])
    assert freeze.row_number(fz, row) == 1
    assert row == rows[1] and digest == man["frozen_set_sha256"]


def test_a_cell_on_the_starts_of_another_repeats_its_rows_with_its_share_of_the_limit(tmp_path):
    freeze.grade_cards(_base_card(tmp_path / "tofu.toml"), tmp_path / "frozen" / freeze.CARD_DIR)
    fz = tmp_path / "frozen"
    t, train = freeze.find_cell("PG-T2", "train")
    _, half = freeze.find_cell("PG-T2", "train_half")
    with pytest.raises(freeze.NeedSettles, match="train is not built yet"):
        freeze.build_cell(t, half, fz)
    with pytest.raises(ValueError, match="draws none"):
        freeze.preselect(t, half)
    _, jobs = freeze.preselect(t, train, n=2, extra=0)
    for j in jobs:
        _fake_settle(fz, j)
    built = [freeze.build_cell(t, train, fz, n=2), freeze.build_cell(t, half, fz)]
    a, b = (freeze.frozen.read_rows(fz / "pg-t2" / f"{c}.jsonl", e["rows_file"]) for c, e in zip(("train", "train_half"), built))
    assert [r["row_id"] for r in b] == ["pg-t2-train-half-000", "pg-t2-train-half-001"] and built[1]["starts_from"] == "train"
    own = {"row_id", "cell", "given_share"}
    for x, y in zip(a, b):
        assert "given_share" not in x and y["given_share"] == 0.5 and y["cell"] == "train_half"
        assert {k: v for k, v in x.items() if k not in own} == {k: v for k, v in y.items() if k not in own}
        # The settled state of the Train row is the state of this one: its key is made of the settle job.
        assert freeze.settle_job(x) == freeze.settle_job(y)
    freeze.write_manifest(fz, built)
    row, _ = freeze.load_frozen_row(fz, "PG-T2", "train_half", "pg-t2-train-half-001")
    assert freeze.row_number(fz, row) == 1 and limits.share_of(row) == 0.5 and limits.share_of(a[0]) == 1.0


def test_build_lists_the_settles_it_still_needs(tmp_path):
    freeze.grade_cards(_base_card(tmp_path / "tofu.toml"), tmp_path / "frozen" / freeze.CARD_DIR)
    fz = tmp_path / "frozen"
    t, cell = freeze.find_cell("PG-T2", "ga_p")
    _, jobs = freeze.preselect(t, cell, n=1, extra=0)
    for j in jobs:
        _fake_settle(fz, j, passed=False)
    with pytest.raises(freeze.NeedSettles) as exc:
        freeze.build_cell(t, cell, fz, n=1)
    assert exc.value.settle_ids == [f"pg-t2-ga-p-s{cell.seed_base + 1}-tofu_g1"]


def test_build_walks_past_a_candidate_stage_1_rejected(tmp_path):
    # PG-T2 GA-S candidate 3 fails rule (3) as k = 3 (GA-S setting 3, approach yaw +30 deg) in stage 1.
    freeze.grade_cards(_base_card(tmp_path / "tofu.toml"), tmp_path / "frozen" / freeze.CARD_DIR)
    fz = tmp_path / "frozen"
    t, cell = freeze.find_cell("PG-T2", "ga_s")
    pre, jobs = freeze.preselect(t, cell, n=4, extra=1)
    assert [(r["candidate"], r["as_k"]) for r in pre["rejected"]] == [(3, 3)]
    assert "rule (3)" in pre["rejected"][0]["reason"]
    # Stage 3 checks the rejected candidate again on its settled centre, so stage 1 lists its settle.
    assert [j["seed"] - cell.seed_base for j in jobs] == [0, 1, 2, 3, 4, 5]
    for j in jobs:
        _fake_settle(fz, j)
    out = freeze.build_cell(t, cell, fz, n=4)
    rows = freeze.frozen.read_rows(fz / "pg-t2" / "ga_s.jsonl", out["rows_file"])
    assert [(r["seed"] - cell.seed_base, r["ga_s_setting"]) for r in rows] == [(0, 0), (1, 1), (2, 2), (4, 3)]
    rej = freeze.frozen.read_rows(fz / "pg-t2" / "ga_s.rejected.jsonl", out["rejected_file"])
    assert [(r["candidate"], r["as_k"]) for r in rej] == [(3, 3)]
    assert "rule (3)" in rej[0]["reason"] and "settled centre" in rej[0]["reason"]


def test_preselect_refuses_negative_spares():
    t, cell = freeze.find_cell("PG-T2", "ga_p")
    with pytest.raises(ValueError):
        freeze.preselect(t, cell, n=1, extra=-1)


def test_plan_and_build_take_task_and_cell_together(capsys):
    for cmd in ("plan", "build"):
        with pytest.raises(SystemExit):
            freeze.main([cmd, "--task", "PG-T2"])
        assert "together" in capsys.readouterr().err


def test_grade_cards_refuse_a_card_that_is_not_the_declared_one(tmp_path):
    base = _base_card(tmp_path / "tofu.toml")
    base.write_text(base.read_text().replace("soft_contact_mu = 0.5", "soft_contact_mu = 0.25"))
    with pytest.raises(ValueError):
        freeze.grade_cards(base, tmp_path / "cards")


def test_the_committed_grade_cards_are_what_the_command_writes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    written = freeze.grade_cards(root / "src/spaceai_benchmark/data/cards/tofu.toml", tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {p.name: p.read_bytes() for p in (root / "frozen/cards").iterdir()}
    manifest = json.loads((root / "frozen/manifest.json").read_text(encoding="utf-8"))
    assert {card: sha for card, (_, sha) in written.items()} == manifest["cards"]


def test_the_committed_rows_are_of_the_declaration_of_now():
    """A change of what the rows are drawn from shows here: then freeze the rows again, or their manifest names a task that is gone."""
    manifest = json.loads((Path(__file__).resolve().parents[1] / "frozen/manifest.json").read_text(encoding="utf-8"))
    assert {c["task"] for c in manifest["cells"]} == {"PG-T2", "PG-T3"}
    for c in manifest["cells"]:
        assert c["rollout_declaration_sha256"] == rollout.task_declaration(c["task"]), (c["task"], c["cell"])
