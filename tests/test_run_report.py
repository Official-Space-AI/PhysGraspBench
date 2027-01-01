"""The HTML run report (tools/run_report.py) on small made-up runs."""

import base64
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import protocol
from test_limits import b3, write

TOOL = Path(__file__).resolve().parents[1] / "tools" / "run_report.py"
PHASES = ["search", "approach", "descend", "close", "lift", "hold", "carry", "place", "release", "retreat", "rest"]


@pytest.fixture(scope="module")
def report():
    spec = importlib.util.spec_from_file_location("run_report", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_run(root, name, force_n, *, iterations=protocol.SOLVER_ITERATIONS, steps=protocol.SOLVER_STEPS_PER_FRAME,
             stop_s=None, videos=True, placed=True):
    """A PG-T2 path of 1.2 s: 0.1 s per phase and 0.2 s of close; the jaws press force_n from mid-close to the
    release, and a 9 N spike follows the opening."""
    d = root / name
    (d / "videos").mkdir(parents=True)
    durations = [0.2 if p == "close" else 0.1 for p in PHASES]
    idx = np.repeat(np.arange(len(PHASES)), [round(s * protocol.SUBSTEP_HZ) for s in durations])
    n = len(idx) if stop_s is None else round(stop_s * protocol.SUBSTEP_HZ)
    idx = idx[:n]
    t = (np.arange(n) + 1) / protocol.SUBSTEP_HZ
    phase = np.array(PHASES)[idx]
    width = np.full(n, 0.02)
    release = np.flatnonzero(phase == "release")
    force = np.zeros((n, 2))
    close = np.flatnonzero(phase == "close")
    if release.size:
        width[release[0] + 1:] = 0.02 + 0.001 * np.arange(1, n - release[0])
        force[close[len(close) // 2]:release[0] + 1] = force_n
        force[release[0] + 5] = 9.0
    else:
        force[close[len(close) // 2]:] = force_n
    np.savez(d / "fields.npz", t_s=t, phase_index=idx.astype(np.int8), phase_names=np.array(PHASES),
             width_planned_m=width, **{"force.jaw_normal_substeps_n": force})
    files = {}
    if videos:
        for cam in ("front", "wrist"):
            raw = f"{name}-{cam}-not-really-av1".encode()
            (d / "videos" / f"{cam}.mp4").write_bytes(raw)
            files[f"rgb.{cam}"] = {"path": f"videos/{cam}.mp4", "sha256": hashlib.sha256(raw).hexdigest()}
    run = {
        "status": "finished", "evaluation_signature": "e" * 64,
        "settings": {
            "engine": {"newton": "1.8.0", "warp": "1.19.0"},
            "solver": {"iterations": iterations, "fps": protocol.SIM_FPS, "substeps": protocol.SUBSTEPS,
                       **({} if steps == protocol.SUBSTEPS else {"solver_steps_per_frame": steps}),
                       "friction_epsilon_m_s": protocol.FRICTION_EPSILON_M_S, "fast_math": protocol.FAST_MATH},
            "control": {"policy_hz": protocol.POLICY_HZ},
            "contact": {"ke_n_per_m": protocol.CONTACT_KE_N_PER_M, "kd": protocol.CONTACT_KD,
                        "soft_contact_gap_m": protocol.CONTACT_GAP_M},
            "gripper": {"jaw_speed_cap_m_per_s": protocol.JAW_SPEED_CAP_M_PER_S},
            "fields": {"pad_threshold_n": protocol.PAD_CONTACT_THRESHOLD_N},
            "object": {"card": "tofu_g2", "E_pa": 28740.0}, "arm_plan_hash": "p" * 64,
        },
        "start_state": {"row": "proto", "key_sha256": "k" * 64, "mode": "settle"},
        "limit": None,
        "prototype": {"policy": "FixedWidth", "card_status": "test", "arm_plan": {
            "name": "full_path_pgt2_carry_10cm",
            "segments": [{"phase": p, "duration_s": s} for p, s in zip(PHASES, durations)]}},
        "device": {"gpu": "test"}, "timing": {},
        "cameras": {"video": {"n_frames": n // protocol.SUBSTEPS_PER_POLICY_STEP, "files": files}} if videos else None,
        "result": {"lifted": True, "held_through_carry": True, "placed": placed, "F_jaw_max_n": 9.0,
                   "F_jaw_max_s": float(t[release[0] + 5]) if release.size else None},
    }
    (d / "run.json").write_text(json.dumps(run))
    return d


def test_a_frame_shows_its_largest_force_at_the_time_of_its_state(report):
    t = (np.arange(60) + 1) / 600
    f = np.zeros((60, 2))
    f[5, 1], f[25, 0], f[59, 0] = 2.0, 3.0, 1.0
    ft, ff = report.frame_series(t, f, 20)
    np.testing.assert_allclose(ft, [1 / 30, 2 / 30, 3 / 30])
    np.testing.assert_allclose(ff, [2.0, 3.0, 1.0])


def test_the_report_says_that_the_limit_is_set_and_not_measured(report):
    assert "Set by the benchmark, not a measured damage threshold" in report.GUIDE and "without damage" not in report.GUIDE


def test_the_failed_run_comes_first_with_its_reason_and_videos(report, tmp_path, capsys):
    limits = write(tmp_path, b3())
    ok = make_run(tmp_path, "gentle", 1.0)
    bad = make_run(tmp_path, "hard", 3.0)
    out = tmp_path / "report.html"
    assert report.main([f"{ok}=gentle run", str(bad), "--limits", str(limits), "--out", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    assert page.index("<h2>hard</h2>") < page.index("<h2>gentle run</h2>")
    assert "The jaw force reached 3.00 N in the close, 1.9 times the 1.6 N limit." in page
    assert "Placed, and the jaw force stayed at or under the 1.6 N limit (peak 1.00 N)." in page
    assert "off the scale: 9.00 N" in page and "after the force window" in page
    for d in (ok, bad):
        assert base64.b64encode((d / "videos" / "front.mp4").read_bytes()).decode() in page
    assert "the limits file 20261208_b3 is a pilot" in page and "no start-state row" in page
    assert 'src="http' not in page and "<link" not in page
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].split()[0] == "fail" and printed[1].split()[0] == "pass"


def test_videos_are_embedded_for_the_first_runs_only(report, tmp_path):
    runs = [make_run(tmp_path, "hard", 3.0), make_run(tmp_path, "gentle", 1.0)]
    plain = make_run(tmp_path, "plain", 1.0, videos=False)
    out = tmp_path / "r.html"
    report.main([*map(str, runs), str(plain), "--limits", str(write(tmp_path, b3())), "--out", str(out),
                 "--videos", "1"])
    page = out.read_text(encoding="utf-8")
    assert base64.b64encode(b"hard-front-not-really-av1").decode() in page
    assert base64.b64encode(b"gentle-front-not-really-av1").decode() not in page
    assert "Videos not embedded" in page and "--cameras --record-video" in page


def test_a_quick_or_stopped_run_is_not_a_benchmark_number(report, tmp_path):
    quick = report.load_run(make_run(tmp_path, "quick", 1.0, iterations=800, steps=protocol.SUBSTEPS))
    assert quick["verdict"] == "no verdict"  # no limits file: the force is not checked
    assert "solver iterations 800, where the protocol has 16" in quick["not_benchmark"]
    assert "solver steps per frame 10, where the protocol has 60" in quick["not_benchmark"]
    assert not any("solver" in why for why in report.load_run(make_run(tmp_path, "same", 1.0))["not_benchmark"])
    assert "no --limits given" in " ".join(quick["reasons"])
    stopped = report.load_run(make_run(tmp_path, "stopped", 1.0, stop_s=0.5))
    assert stopped["verdict"] == "incomplete" and "a partial episode" in stopped["not_benchmark"]
    assert stopped["reasons"] == ["The run stopped at 0.50 s of the plan's 1.20 s (--max-sim-s), so it has no "
                                  "verdict."]


def test_a_dropped_object_fails_on_placement(report, tmp_path):
    r = report.load_run(make_run(tmp_path, "dropped", 1.0, placed=False), write(tmp_path, b3()))
    assert r["verdict"] == "fail" and r["reasons"] == ["The object was not placed."]


def test_a_run_it_cannot_read_stops_the_report(report, tmp_path, capsys):
    assert report.main([str(tmp_path / "missing"), "--out", str(tmp_path / "r.html")]) == 1
    assert "missing" in capsys.readouterr().err and not (tmp_path / "r.html").exists()


def test_a_missed_placement_says_which_condition_it_missed(report, tmp_path):
    d = make_run(tmp_path, "unbalanced", 1.0, placed=False)
    run = json.loads((d / "run.json").read_text())
    run["result"].update(carry_tool_disp_m=0.1, rest_object_disp_m=0.0993, rest_plate_over_weight=1.076,
                         rest_pad_contact=False)
    (d / "run.json").write_text(json.dumps(run))
    r = report.load_run(d, write(tmp_path, b3()))
    assert r["reasons"] == ["The object was not placed: at rest the plate carried 1.076 times its weight, "
                            "outside 1 \u00b1 0.05."]
    assert report.placement_failures({"carry_tool_disp_m": 0.1, "rest_object_disp_m": 0.07,
                                      "rest_pad_contact": True}) == [
        "it came to rest 30 mm from where the arm carried it (the rule allows 20 mm)",
        "a pad still touched it at rest"]
