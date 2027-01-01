"""N21 regressions that distinguish the approved force window, baselines and unscored rows."""
import json

import numpy as np
import pytest

from spaceai_benchmark import limits, signature
from spaceai_benchmark.policy import Observation
from spaceai_benchmark.runner import n21, n21_rows
from spaceai_benchmark.runner.touch import TouchSensor
from test_limits import b3, write


def test_n21_touch_is_delayed_per_jaw_median():
    sensor = TouchSensor(sigma_n=0, statistic="median")
    values = np.tile([0.16, 0.32], (20, 1))
    values[0, 0] = 120.0
    sensor.push(values)
    assert sensor.observe(1).tolist() == [0, 0]
    assert np.allclose(sensor.observe(2), [0.16, 0.32])
    assert sensor.record()["statistic"] == "median"
    assert TouchSensor().record()["statistic"] == "median"  # the protocol's default
    assert "statistic" not in TouchSensor(statistic="mean").record()  # historical signature


def test_fixed_baseline_closes_by_width_without_touch_and_reopens():
    p, _ = n21.make_baseline("n21-fixed-width", "PG-T3", "tofu_g3")
    assert not p.uses_touch
    width = 0.0484
    for step in range(48):
        obs = Observation(step / 30, width, {}, None, None)
        new = p.act(obs).jaw_width_m
        if step == 0:
            assert new == pytest.approx(0.0234)
        else:
            assert 0 <= width - new <= 0.005 / 30 + 1e-12
        width = new
    assert width == pytest.approx(0.01748)
    p.open_at_s, p.open_width_m = 2, 0.0484
    assert p.act(Observation(2, width, {}, None, None)).jaw_width_m == 0.0484


def test_touch_baseline_uses_only_public_limits(tmp_path):
    path = write(tmp_path, b3())
    for task, grade, target in (("PG-T2", "g2", 0.8), ("PG-T3", "g2", 0.4), ("PG-T3", "g3", 0.4)):
        policy, meta = n21.make_baseline("n21-touch-threshold", task, f"tofu_{grade}", path)
        assert meta["target_n"] == policy.target_n == target
        assert limits.load(path)[1] == meta["limits_sha256"]
        assert policy.act(Observation(1, 0.019, {}, np.array([0, target]), None)).jaw_width_m == 0.019
        assert policy.mode == "hold"
    with pytest.raises(ValueError, match="public limits"):
        n21.make_baseline("n21-touch-threshold", "PG-T3", "tofu_g2")


def trace():
    phase = np.repeat(["close", "lift", "hold", "carry", "place", "release", "retreat", "rest"],
                      [120, 2, 3, 2, 2, 3, 2, 2])
    force = np.full((len(phase), 2), 0.5)
    width = np.full(len(phase), 0.018)
    return phase, width, force


def test_force_window_keeps_slip_and_ends_only_at_an_outward_setpoint_in_release():
    phase, width, force = trace()
    release = np.flatnonzero(phase == "release")[0]
    width[124:126] += 0.0005  # earlier loosening cannot end the window
    width[release + 1:] += 0.00001
    force[125, 1] = 7.17
    force[release + 1, 0] = 10.09
    m = n21.measurements(phase, width, force)
    assert m["window_end_exclusive"] == release + 1 and m["peak_n"] == 7.17
    assert m["peak_phase"] == "carry" and m["contact_starts"] == 1
    assert m["hold_median_n"] == 0.5
    width[:] = 0.018  # never opens; the late spike stays in the window
    assert n21.measurements(phase, width, force)["peak_n"] == 10.09


def test_contact_break_and_strict_threshold():
    phase, width, force = trace()
    force[:120] = 0.1
    force[[0, 30, 61, 92], 0] = 0.2  # 29 off, then 30 off twice
    assert n21.measurements(phase, width, force)["contact_starts"] == 3
    force[:] = 0.1
    m = n21.measurements(phase, width, force)
    assert m["contact_starts"] == 0 and m["peak_n"] is None
    assert n21.verdict("PG-T3", m, 1.0, True)["contact"] is False


def test_score_boundaries_are_inclusive_and_task_specific():
    m = {"peak_n": 2, "hold_median_n": 0.6 * 2, "contact_starts": 3}
    assert all(n21.verdict("PG-T3", m, 2, True).values())
    m.update(contact_starts=4)
    assert all(n21.verdict("PG-T2", m, 2, True).values())
    m.update(hold_median_n=1.19)
    assert n21.verdict("PG-T2", m, 2, True) == {"placed": True, "contact": True, "force_ok": True, "hold_in_band": False}
    t3 = n21.verdict("PG-T3", m, 2, True)
    assert not t3["touch_ok"] and not t3["hold_in_band"]
    assert n21.verdict("PG-T3", m, None, True)["force_ok"] is None
    m["peak_n"] = 2.0001
    assert not n21.verdict("PG-T2", m, 2, True)["force_ok"]


def test_incomplete_and_nonfinite_traces_rejected():
    phase, width, force = trace()
    with pytest.raises(ValueError, match="complete"):
        n21.measurements(phase[:-2], width[:-2], force[:-2])
    force[3, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        n21.measurements(phase, width, force)


def test_summary_pairs_rows_and_never_counts_old_runs():
    rows, set_hash = n21_rows.load()
    a = {"set_sha256": set_hash, "row_sha256": signature.signature(rows["n21-01"]),
         "task": "PG-T3", "grade": "G1", "row": "n21-01", "baseline": "n21-fixed-width",
         "start_key": "a", "plan_hash": "b", "status": "pending_limits"}
    b = {**a, "baseline": "n21-touch-threshold", "status": "dry_run_fail"}
    report = n21.summarize([a, b, {"status": "historical_diagnostic"}, {**a, "set_sha256": None}])
    assert sum(r["planned_rows"] for r in report) == 120
    assert sum(r["paired_rows"] for r in report) == 2
    assert sum(r["pass"] for r in report) == 0
    with pytest.raises(ValueError, match="unknown N21 start"):
        n21.summarize([{**a, "row_sha256": "changed"}])
    with pytest.raises(ValueError, match="repeated"):
        n21.summarize([a, a])
    with pytest.raises(ValueError, match="unmatched"):
        n21.summarize([a, {**b, "start_key": "different"}])


def test_run_directory_through_scorer(tmp_path):
    phase, width, force = trace()
    names, indices = np.unique(phase, return_inverse=True)
    np.savez(tmp_path / "fields.npz", phase_names=names, phase_index=indices, width_planned_m=width,
             **{"force.jaw_normal_substeps_n": force})
    run = {"status": "finished", "result": {"placed": True}, "start_state": {"row": "r1", "key_sha256": "k"},
           "settings": {"object": {"card": "tofu_g1"}, "solver": {"fps": 60, "substeps": 10}, "arm_plan_hash": "p",
                        "n21": {"task": "PG-T3", "baseline": "n21-fixed-width"}},
           "prototype": {"arm_plan": {"name": "full_path_pgt3_carry_10cm",
                                      "segments": [{"duration_s": len(phase) / 600}]}, "card_status": "test"}}
    report = tmp_path / "run.json"
    report.write_text(json.dumps(run))
    assert n21.score_run(tmp_path)["status"] == "pending_limits"
    data = b3()
    path = write(tmp_path, data)
    result = n21.score_run(tmp_path, path)
    assert result["status"] == "dry_run_pass" and result["compatible_positive_limit"]
    force[125, 1] = 7.17
    np.savez(tmp_path / "fields.npz", phase_names=names, phase_index=indices, width_planned_m=width,
             **{"force.jaw_normal_substeps_n": force})
    result = n21.score_run(tmp_path, path)
    assert result["status"] == "dry_run_fail" and not result["compatible_positive_limit"]
    assert result["first_over_limit_phase"] == "carry" and result["over_limit_substeps"] == 1
    data["entries"][0].update(status="Unscored", flim_n=None)
    path = write(tmp_path, data)
    assert n21.score_run(tmp_path, path)["status"] == "force_only"
    run["settings"]["n21"].update(baseline="n21-touch-threshold", target_n=9.0)
    report.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="different public limits"):
        n21.score_run(tmp_path, path)
    del run["settings"]["n21"]
    report.write_text(json.dumps(run))
    assert n21.score_run(tmp_path, path)["status"] == "historical_diagnostic"
