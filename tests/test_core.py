import json

import pytest

from spaceai_benchmark import frozen, protocol, signature, stats


def test_signature_ignores_key_order_and_sees_float_changes():
    a = {"iterations": 3200, "ke": 1.0e5, "cell": "T2-train"}
    b = {"cell": "T2-train", "ke": 1.0e5, "iterations": 3200}
    assert signature.signature(a) == signature.signature(b)
    assert signature.signature(a) != signature.signature({**a, "ke": 1.0e5 * (1 + 1e-12)})
    with pytest.raises(signature.SignatureMismatch):
        signature.check(signature.signature(a), signature.signature({**a, "iterations": 1600}))


def test_signature_refuses_non_finite():
    with pytest.raises(ValueError):
        signature.signature({"x": float("nan")})


def test_frozen_rows_round_trip_and_change_detected(tmp_path):
    rows = [{"row": i, "x_m": 0.01 * i} for i in range(5)]
    entry = frozen.write_rows(rows, tmp_path / "cell.jsonl")
    assert entry["rows"] == 5
    assert frozen.read_rows(tmp_path / "cell.jsonl", entry) == rows
    p = tmp_path / "cell.jsonl"
    p.write_text(p.read_text() + json.dumps({"row": 5}) + "\n")
    with pytest.raises(frozen.FrozenSetChanged):
        frozen.read_rows(p, entry)


def test_wilson_known_values():
    lo, hi = stats.wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 1e-3
    lo, hi = stats.wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    with pytest.raises(ValueError):
        stats.wilson(3, 2)


def test_pending_protocol_value_stops():
    assert protocol.require("SOLVER_ITERATIONS") == 16
    assert protocol.require("PASS_THRESHOLD_S") == 0.60
    assert protocol.require("CHUNK_EXECUTE") == 1
    with pytest.raises(RuntimeError):
        protocol.require("BASELINE_V_SLOW_M_S")
    with pytest.raises(KeyError):
        protocol.require("NO_SUCH_VALUE")


def test_protocol_holds_the_design_section_2_numbers():
    assert protocol.require("POLICY_HZ") == 30
    assert protocol.SUBSTEPS_PER_POLICY_STEP == 20
    assert protocol.require("JAW_WIDTH_RANGE_M") == (0.0, 0.1285)
    assert protocol.require("JAW_SPEED_CAP_M_PER_S") == 0.1
    assert protocol.require("ROWS_PER_CELL") == 60
    assert protocol.require("DEPTH_ZERO") == "press_program"
    assert protocol.require("DEPTH_BIN_MM") == 0.1
    assert protocol.TOUCH_WINDOW_SUBSTEPS == 20
    assert protocol.require("SOLVER_STEPS_PER_FRAME") == 60 and protocol.SOLVER_STEPS_PER_SUBSTEP == 6
    assert protocol.SUBSTEPS == 10 and protocol.SUBSTEP_HZ == 600
    assert protocol.TOUCH_STATISTIC == "median"
    # The robustness check is 120 rows x 2 checkpoints x 4 replays.
    rows = sum(n for _, _, n in protocol.ROBUST_ROWS)
    assert rows * len(protocol.ROBUST_CHECKPOINTS) * (len(protocol.ROBUST_CONTACT_KE_FACTORS) + 2) == 960


def test_experiment_values_stay_pending():
    assert set(protocol.pending()) == {
        "BASELINE_K_MAX_N_PER_M",
        "BASELINE_V_SLOW_M_S",
        "PG_T3_GRADE_BLIND_RULE_PASSES",
    }
    for name in protocol.pending():
        with pytest.raises(RuntimeError):
            protocol.require(name)
