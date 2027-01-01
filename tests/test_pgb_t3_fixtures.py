"""pgb-t3-v1's touch and band rules on the real PG-T3 rollout of tests/fixtures/records.

The record pgt3_g1_touch_n21-01 is an n21-touch-threshold G1 episode on the full PG-T3 path. pgb-t1-v1 refuses it (its
task block predates the judge block), so the rules are run on its arrays, against the n21 dry-run values and the
protocol section 2 reference in manifest.json.
"""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
from spaceai_benchmark import pgb_t2, pgb_t3, record_check  # noqa: E402

ROOT = Path(__file__).resolve().parent / "fixtures" / "records"
NAME = "pgt3_g1_touch_n21-01"
pytestmark = pytest.mark.skipif(not (ROOT / NAME).is_dir(),
                                reason="needs tests/fixtures/records")


def test_contact_starts_f_hold_and_force_validity_match_the_reference():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    expected = manifest["fixtures"][NAME]["expected"]
    run = json.loads((ROOT / NAME / "run" / "run.json").read_text())
    table, _ = record_check.read_record(ROOT / NAME / manifest["fixtures"][NAME]["files"]["record"])
    row = {"mass_kg": run["prototype"]["object_mass_kg"], "mu": run["settings"]["contact"]["mu"],
           "start_width_m": run["settings"]["gripper"]["initial_width_m"]}
    ep, marks, _ = pgb_t2.episode_arrays(table, row)
    n21, ref = expected["n21"], expected["valid_substeps"]
    out = pgb_t3.score_forces(ep, marks, pgb_t2.Motion(True, True, True, marks.lift_start // 10 + 30, "success"), True,
                              n21["limit_n"])
    assert out["touch"]["starts"] == n21["contact_starts"] == 3
    assert out["hold"]["hold_force_n"] == pytest.approx(n21["hold_median_n"], rel=1e-12)
    assert (out["window"]["start"], out["window"]["first_end"] + 1) == tuple(ref["window"])
    assert (out["n_over_valid"], out["n_over_invalid"], out["n_invalid_window"]) == (
        ref["over_limit_valid"], ref["over_limit_not_valid"], ref["not_valid_substeps"])
    assert out["peak_valid_n"] == pytest.approx(ref["peak_valid_n"], rel=1e-12)
    # Force not valid (every over-limit substep breaks pad balance), but F_hold 0.35 N is under 0.5 x 0.8 N on both
    # medians, so the verdict is a fail, as n21's.
    assert (out["force_status"], out["hold"]["status"]) == ("not_valid", "below_band")
    assert (out["verdict"], out["failure_class"]) == ("fail", "hold_below_band")
    assert np.isclose(out["hold"]["hold_force_valid_n"], 0.35025, atol=1e-4)
