"""E4: which rows and replays, the replay's settings and source checks, and how verdicts compare."""

import json
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import e4, freeze, frozen, policy, protocol, rollout, stats
from spaceai_benchmark.policy import FixedWidth, Observation
from spaceai_benchmark.runner import cards, episode, gripper, manifest, replay, run_episode, settled

ROOT = Path(__file__).resolve().parents[1]
CARD = str(ROOT / "frozen" / "cards" / "tofu_g3.toml")
KE = protocol.CONTACT_KE_N_PER_M  # the nominal contact ke a record runs under
# The solver block a record under the protocol carries.
SOLVER = {"iterations": 16, "fps": 60, "substeps": 10, "solver_steps_per_frame": 60, "friction_epsilon_m_s": 1e-3,
          "fast_math": True}
LIMITS = {"format": "physgraspbench-limits", "format_version": "1.0", "version": "20261208_b3", "date": "2026-12-08",
          "source": "b3", "pilot": True, "scoring_rule": "nominal", "entries": [
              {"species": "tofu", "grade": g, "status": "provisional", "flim_n": f, "fsafe_n": None,
               "tested_range_n": [0.0, 5.0], "n_specimens": 25,
               "jig": {"name": "test"},
               "source_records_sha256": ["a" * 64]} for g, f in (("G1", 0.8), ("G2", 1.6), ("G3", 2.9))]}


def limits_file(tmp_path):
    p = tmp_path / "limits_20261208_b3.json"
    p.write_text(json.dumps(LIMITS))
    return p


def full_row(task, cell, i, card_id, seed):
    grade = card_id[-2:].upper()
    return {"task": task, "cell": cell, "row_id": f"{task.lower()}-{cell}-{i:03d}-{card_id}", "card_id": card_id,
            "grade": grade, "species": "tofu", "seed": seed, "start_setting_id": None, "yaw_jitter_deg": 1.5,
            "start_width_m": 0.0483, "pad_clearance_m": 0.003, "touch_seed": 7, "mass_kg": 0.0137, "mu": 0.5,
            "card_sha256": cards.load_card(CARD)["sha256"]}


def make_frozen(tmp_path):
    """A frozen set with the four E4 cells in the layout freeze.py writes (rows only)."""
    d = tmp_path / "frozen"
    cells = []
    layout = {("PG-T2", "train"): [("tofu_g3", 100_000 + i) for i in range(120)],
              ("PG-T2", "train_half"): [("tofu_g3", 100_000 + i) for i in range(120)],
              ("PG-T2", "ga_p"): [(("tofu_g1", "tofu_g2")[i % 2], 120_000 + i) for i in range(60)],
              ("PG-T3", "train"): [(c, 200_000 + i) for i in range(50) for c in ("tofu_g1", "tofu_g2", "tofu_g3")]}
    for (task, cell), items in layout.items():
        rows = [full_row(task, cell, i, c, s) for i, (c, s) in enumerate(items)]
        entry = frozen.write_rows(rows, d / task.lower() / f"{cell}.jsonl")
        cells.append({"task": task, "cell": cell, "rows_file": entry})
    body = {"schema": freeze.FROZEN_SET_SCHEMA, "cards": {}, "cells": cells, "complete": True}
    body["frozen_set_sha256"] = "f" * 64
    (d / "manifest.json").write_text(json.dumps(body))
    return d


# ----- Rows, policies, replays -----


def test_variants_are_the_protocols():
    assert e4.VARIANTS == ("control", "ke_x0.5", "ke_x2", "iter_x2")
    assert e4.variant_values("control") == (1.0e4, 16)
    assert e4.variant_values("ke_x0.5") == (5.0e3, 16)
    assert e4.variant_values("ke_x2") == (2.0e4, 16)
    assert e4.variant_values("iter_x2") == (1.0e4, 32)
    with pytest.raises(ValueError):
        e4.variant_values("ke_x3")


def test_the_rows_are_the_first_in_frozen_order_with_equal_grades_and_whole_settings(tmp_path):
    rows, sha = e4.select_rows(make_frozen(tmp_path))
    assert sha == "f" * 64 and len(rows) == 120
    by = {}
    for r in rows:
        by.setdefault((r["task"], r["cell"]), []).append(r)
    for cell in ("train", "train_half"):
        assert [r["start_setting"] for r in by[("PG-T2", cell)]] == list(range(100_000, 100_030))
    gap = by[("PG-T2", "ga_p")]
    assert [r["grade"] for r in gap].count("G1") == 15 and [r["grade"] for r in gap].count("G2") == 15
    assert max(r["start_setting"] for r in gap) == 120_029
    t3 = by[("PG-T3", "train")]
    assert sorted({r["start_setting"] for r in t3}) == list(range(200_000, 200_010))
    assert sorted(r["grade"] for r in t3) == ["G1"] * 10 + ["G2"] * 10 + ["G3"] * 10


def test_a_cell_that_cannot_give_equal_grades_is_refused():
    cell = e4._cell("PG-T2", "ga_p")
    rows = [full_row("PG-T2", "ga_p", i, "tofu_g1", i) for i in range(40)]
    with pytest.raises(ValueError, match="E4 needs 15 of each"):
        e4.pick(rows, cell, 30)


def test_v1_0_is_960_replays_and_420_150_150_perturbed_verdicts_per_grade(tmp_path):
    fd = make_frozen(tmp_path)
    rows, _ = e4.select_rows(fd)
    pol = e4.parse_policies("v1.0")
    src = e4.parse_sources("PG-T2=/a,PG-T3=/b", pol)
    items = e4.entries(rows, pol, src, tmp_path / "out")
    assert len(items) == 960
    per_grade = {}
    for e in items:
        if e["variant"] != "control":
            per_grade[e["grade"]] = per_grade.get(e["grade"], 0) + 1
    assert per_grade == {"G3": 420, "G1": 150, "G2": 150}
    dp = e4.parse_policies("dp")
    dp_rows, _ = e4.select_rows(fd, {t for t, _ in dp})
    assert len(e4.entries(dp_rows, dp, e4.parse_sources("PG-T2=/a", dp), tmp_path)) == 720
    fallback = e4.parse_policies("PG-T2:n21-touch-threshold,PG-T3:n21-touch-threshold")
    assert len(e4.entries(rows, fallback, e4.parse_sources("PG-T2=/a,PG-T3=/b", fallback), tmp_path)) == 480


def test_entries_keep_a_rows_four_variants_together_and_shards_cover_each_once(tmp_path):
    rows, _ = e4.select_rows(make_frozen(tmp_path))
    pol = e4.parse_policies("v1.0")
    items = e4.entries(rows, pol, e4.parse_sources("PG-T2:scripted-touch=/x,PG-T2=/a,PG-T3=/b", pol), "/o")
    assert [e["variant"] for e in items[:4]] == list(e4.VARIANTS)
    assert [e["variant"] for e in items[4:8]] == list(e4.VARIANTS[1:] + e4.VARIANTS[:1])
    doubled = [sum(e["variant"] == "iter_x2" for e in e4.shard(items, k, 30)) for k in range(30)]
    assert max(doubled) - min(doubled) <= 2  # 32 replays per shard, about 8 of them at twice the cost
    assert items[0]["source"] == f"/x/scripted-touch-s0/runs/{rows[0]['row_id']}"
    assert items[0]["out"] == f"/o/scripted-touch-s0/control/runs/{rows[0]['row_id']}"
    seen = [(e["policy"], e["row_id"], e["variant"]) for k in range(7) for e in e4.shard(items, k, 7)]
    assert sorted(seen) == sorted((e["policy"], e["row_id"], e["variant"]) for e in items)
    assert len(set(seen)) == 960


def test_v1_0_names_the_two_scripted_controllers():
    from spaceai_benchmark import tofu_scripts

    class Episode:
        def __init__(self, task):
            self.task = task

    # A policy that no controller calls itself would leave every replay waiting for its record.
    named = {(t, c(Episode(t)).describe()["name"]) for t in ("PG-T2", "PG-T3") for c in (tofu_scripts.ByTouch, tofu_scripts.ByWidth)}
    assert set(e4.parse_policies("v1.0")) == named


def test_policies_and_sources_are_checked():
    with pytest.raises(ValueError):
        e4.parse_policies("n21-fixed-width")
    with pytest.raises(ValueError, match="no source root"):
        e4.parse_sources("PG-T2=/a", e4.parse_policies("v1.0"))


# ----- The verdict of a run folder -----


def write_run(d, task="PG-T2", cell="train", grade="G3", F=None, placed=True, setpoint=None, phases=None, com=None,
              replay=None, gpu="NVIDIA H200", given_share=None):
    """A finished run folder with 1 s of substeps: close, lift, hold, release, rest (200, 100, 100, 100, 100)."""
    d.mkdir(parents=True, exist_ok=True)
    names = ["close", "lift", "hold", "release", "rest"]
    lens = [200, 100, 100, 100, 100]
    n = sum(lens)
    idx = np.repeat(np.arange(5), lens) if phases is None else phases
    if F is None:
        F = np.zeros((n, 2))
        F[100:450] = 2.0  # G3 limit 2.9: hold 2.0 is in [1.74, 2.9]
    if setpoint is None:
        setpoint = np.full(n, 0.02)
        setpoint[450:] = 0.03
    row = {"task": task, "cell": cell, "row_id": f"r-{grade}", "grade": grade, "species": "tofu", "mass_kg": 0.0137,
           "mu": 0.5, **({} if given_share is None else {"given_share": given_share})}
    run = {"status": "finished", "settings": {"frozen_start": {"set_sha256": "f" * 64, "row": row},
                                              "solver": {"substeps": 10, "fps": 60}},
           "prototype": {"arm_plan": {"segments": [{"duration_s": n / 600}]}}, "manifest": {"policy": "P"},
           "device": {"gpu": gpu}, "result": {"placed": placed}}
    if replay:
        run["replay"] = replay
    (d / "run.json").write_text(json.dumps(run))
    np.savez(d / "fields.npz", **{"force.jaw_normal_substeps_n": F, "phase_names": np.array(names),
                                  "phase_index": idx.astype(np.int8), "width_planned_m": setpoint,
                                  "slot_kind": np.array(["pad", "pad", "support", "link"]),
                                  "diag.slot_normal_sum_n": np.zeros((n, 4)),
                                  "diag.object_com_m": np.zeros((n, 3)) if com is None else com})
    return d


def test_force_window_ends_before_the_first_outward_move_and_reopens_on_an_inward_one():
    f = np.zeros((20, 2))
    f[3:] = 1.0
    sp = np.full(20, 0.02)
    sp[12:15] = 0.03
    sp[15:] = 0.01
    mask, start = e4.force_window(f, sp, 10)
    assert start == 3
    assert mask[3:12].all() and not mask[12:15].any() and mask[15:].all()
    mask, _ = e4.force_window(f, np.r_[np.full(5, 0.03), np.full(15, 0.02)], 10)
    assert mask[3:].all()  # an inward move before the second place waypoint does not end it


def test_pad_balance_allows_support_friction_and_other_contact():
    f = np.array([[1.0, 1.05], [1.0, 1.5], [1.0, 1.5], [1.0, 1.5]])
    valid = e4.substep_validity(f, np.zeros(4), [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.4], 0.0137, 0.5)
    assert valid.tolist() == [True, False, True, True]


def test_judge_reads_the_valid_peak_over_the_window(tmp_path):
    lim = json.loads(json.dumps(LIMITS))
    F = np.zeros((600, 2))
    F[100:450] = 2.0
    F[300] = 2.5
    F[460] = 9.0  # after the jaws open: outside the window
    j = e4.judge(write_run(tmp_path / "a", F=F), lim)
    assert j["verdict"] == "success" and j["peak_valid_n"] == 2.5 and j["n_window"] == 350
    F[200] = [5.0, 1.0]  # over the limit on one pad only: not valid
    j = e4.judge(write_run(tmp_path / "b", F=F), lim)
    assert j["verdict"] == "force_not_valid" and j["peak_valid_n"] == 2.5 and j["n_over_invalid"] == 1
    F[201] = [3.0, 3.0]  # over the limit and balanced
    assert e4.judge(write_run(tmp_path / "c", F=F), lim)["failure"] == "over_limit"
    assert e4.judge(write_run(tmp_path / "d", placed=False), lim)["failure"] == "not_placed"
    assert e4.judge(write_run(tmp_path / "e", F=np.zeros((600, 2))), lim)["failure"] == "never_contacted"
    F2 = np.zeros((600, 2))
    F2[100:450] = 2.0
    F2[50] = np.nan
    assert e4.judge(write_run(tmp_path / "f", F=F2), lim)["failure"] == "non_finite"


def test_judge_pg_t2_needs_the_hold_and_reads_the_limit_the_row_gave(tmp_path):
    lim = json.loads(json.dumps(LIMITS))
    F = np.zeros((600, 2))
    F[100:450] = 1.7  # under 0.6 x 2.9 N
    assert e4.judge(write_run(tmp_path / "a", F=F), lim)["failure"] == "hold_below_band"
    half = {"cell": "train_half", "given_share": 0.5}  # the limit is 1.45 N, the floor 0.87 N
    j = e4.judge(write_run(tmp_path / "b", F=F, **half), lim)
    assert j["failure"] == "over_limit" and j["limit_n"] == 1.45
    F[100:450] = 1.0
    assert e4.judge(write_run(tmp_path / "c", F=F, **half), lim)["verdict"] == "success"
    F[100:450] = 0.8
    assert e4.judge(write_run(tmp_path / "d", F=F, **half), lim)["failure"] == "hold_below_band"


def test_judge_pg_t3_needs_the_hold_in_its_band_and_three_contact_starts(tmp_path):
    lim = json.loads(json.dumps(LIMITS))
    F = np.zeros((600, 2))
    F[100:450] = 0.5  # G1 limit 0.8: hold 0.5 is in [0.48, 0.8]
    assert e4.judge(write_run(tmp_path / "a", task="PG-T3", grade="G1", F=F), lim)["verdict"] == "success"
    F[100:450] = 0.3
    assert e4.judge(write_run(tmp_path / "b", task="PG-T3", grade="G1", F=F), lim)["failure"] == "hold_below_band"
    F[100:450] = 0.5
    for a in (20, 60, 100, 140):
        F[a:a + 5] = 0.5
        F[a + 5:a + 40] = 0.0
    F[150:450] = 0.5
    j = e4.judge(write_run(tmp_path / "c", task="PG-T3", grade="G1", F=F), lim)
    assert j["contact_starts"] == 4 and j["failure"] == "contact_starts"


def test_a_cut_probe_is_judged_without_a_verdict(tmp_path):
    lim = json.loads(json.dumps(LIMITS))
    d = write_run(tmp_path / "a")
    run = json.loads((d / "run.json").read_text())
    run["prototype"]["arm_plan"]["segments"] = [{"duration_s": 2.0}]
    (d / "run.json").write_text(json.dumps(run))
    with pytest.raises(e4.NotJudged):
        e4.judge(d, lim)
    assert e4.judge(d, lim, partial_ok=True)["verdict"] is None


# ----- Comparison -----


def j(verdict="success", peak=2.0, finite=True, grade="G3"):
    return {"verdict": verdict, "peak_valid_n": peak, "finite": finite, "grade": grade, "device_gpu": "NVIDIA H200"}


def test_flips_count_against_the_control_and_delta_is_the_largest_log_ratio():
    r = e4.compare_pair(j(peak=1.0), {"control": j(peak=2.0), "ke_x0.5": j(peak=1.0), "ke_x2": j(peak=4.0),
                                      "iter_x2": j("fail", peak=2.5)})
    assert r["flips"] == {"ke_x0.5": False, "ke_x2": False, "iter_x2": True}
    assert r["delta"] == pytest.approx(np.log10(2.0)) and r["delta_flag"] is None
    assert r["replay_error"]["same_verdict"] and r["replay_error"]["peak_diff_n"] == 1.0


def test_delta_flags_a_zero_peak_and_a_failed_perturbed_run():
    base = {"control": j(), "ke_x0.5": j(), "ke_x2": j()}
    assert e4.compare_pair(None, {**base, "iter_x2": j(peak=None)})["delta_flag"] == "no_valid_peak"
    assert e4.compare_pair(None, {**base, "iter_x2": j(peak=0.0)})["delta_flag"] == "zero_peak"
    r = e4.compare_pair(None, {**base, "iter_x2": "failed"})
    assert r["delta_flag"] == "failed_perturbed_run" and r["flips"]["iter_x2"] is True
    assert e4.compare_pair(None, {**base, "iter_x2": j(finite=False)})["delta_flag"] == "failed_perturbed_run"
    r = e4.compare_pair(None, {"control": j()})
    assert r["delta_flag"] == "missing" and r["flips"] == dict.fromkeys(e4.PERTURBATIONS)


def pairs_with(flips_by_grade, n_per_grade, task="PG-T2", policy="force-servo", control="success"):
    out = []
    for g, k in flips_by_grade.items():
        for i in range(n_per_grade):
            out.append({"task": task, "cell": "train", "grade": g, "policy": policy, "delta": 0.01, "delta_flag": None,
                        "replay_error": None, "replays": {"control": {"verdict": control}},
                        "flips": {v: (i * 3 + m) < k for m, v in enumerate(e4.PERTURBATIONS)}})
    return out


def test_the_rule_is_2_percent_overall_and_5_percent_per_grade_with_the_design_consequences():
    s = e4.flip_summary(pairs_with({"G3": 1, "G1": 1}, 50))
    assert s["status"] == "pass" and s["overall"]["n"] == 300 and s["overall"]["flips"] == 2
    s = e4.flip_summary(pairs_with({"G3": 8}, 50) + pairs_with({"G1": 0}, 100))
    assert s["over_grades"] == ["G3"] and not s["over_overall"] and s["status"] == "fail"
    assert any("PG-T2 is scored from GA-P alone" in c for c in s["consequences"])
    s = e4.flip_summary(pairs_with({"G3": 7, "G1": 7}, 100, task="PG-T3"))
    assert s["over_overall"] and "robustness check failed" in s["consequences"][0]
    assert any("PG-T3 Train goes non-headline" in c for c in e4.consequences(False, ["G1"], {"PG-T3"}))
    missing = pairs_with({"G3": 0}, 2)
    missing[0]["flips"]["ke_x2"] = None
    assert e4.flip_summary(missing)["status"] == "incomplete"


def test_the_flips_are_counted_per_policy_beside_what_its_controls_gave():
    s = e4.flip_summary(pairs_with({"G3": 3}, 50) + pairs_with({"G3": 0}, 50, policy="n21-touch-threshold", control="fail"))
    a, b = s["per_policy"]["PG-T2:force-servo"], s["per_policy"]["PG-T2:n21-touch-threshold"]
    assert (a["n"], a["flips"], a["controls"]) == (150, 3, {"success": 50}) and a["share"] == 0.02
    assert (b["n"], b["flips"], b["controls"]) == (150, 0, {"fail": 50}) and s["overall"]["share"] == 0.01


def dp_pairs(touch_wins, rows=90, flip_setting=None):
    out = []
    for i in range(rows):
        for pol in e4.DP_PAIR:
            ok = pol == "dp-touch" and i < touch_wins
            reps = {v: j("success" if ok else "fail") for v in e4.VARIANTS}
            if flip_setting and pol == "dp-vision" and i < touch_wins + 5:
                reps[flip_setting] = j("success")
            out.append({"row_id": f"r{i}", "policy": pol, "start_setting": i, "original": j("success" if ok else "fail"),
                        "replays": reps})
    return out


def test_the_dp_comparison_must_keep_its_sign_and_significance():
    r = e4.dp_comparison(dp_pairs(20))
    c = r["settings"]["control"]
    assert c["sign"] == 1 and c["significant"] and c["n"] == 90 and r["keeps_sign_and_significance"]
    r = e4.dp_comparison(dp_pairs(20, flip_setting="ke_x2"))
    assert r["settings"]["ke_x2"]["sign"] == -1 and r["keeps_sign_and_significance"] is False


def test_paired_bootstrap_and_mcnemar():
    a = [0, 0, 1, 1, 0, 1] * 10
    b = [1, 0, 1, 1, 1, 1] * 10
    units = [i // 2 for i in range(60)]
    d1 = e4.paired_touch_vs_vision(a, b, units)
    assert d1 == e4.paired_touch_vs_vision(a, b, units)  # seed 0
    assert d1[0] == pytest.approx(20 / 60) and d1[1] < d1[0] < d1[2]
    assert d1[3] == pytest.approx(stats.mcnemar_exact(0, 20))
    assert e4.paired_touch_vs_vision([0] * 10, [1] * 10, list(range(10)))[3] == pytest.approx(2 / 1024)
    assert e4.paired_touch_vs_vision([1, 0], [1, 0], [0, 1])[3] == 1.0
    with pytest.raises(ValueError):
        e4.paired_touch_vs_vision([1], [1, 0], [0, 1])


# ----- The replay -----


def test_the_limiter_replay_is_the_runners():
    rng = np.random.default_rng(1)
    cmds = rng.uniform(0.0, 0.1, 40)
    dt = 1.0 / 600
    lim = gripper.JawRateLimiter(0.05, 0.1, dt)
    want = [lim.step(c, 20 - i)[0] for c in cmds for i in range(20)]
    assert np.array_equal(replay.replay_limiter(cmds, 0.05, 0.1, dt, 20), np.array(want))


def test_the_replay_policy_gives_the_recorded_command_of_each_step():
    p = replay.ReplayPolicy([0.05, 0.04, 0.03], 30, "touch", True, "TwoSpeedClose")
    assert p.uses_touch and p.reads_limit and not p.privileged and manifest.track_of(p) == "touch"
    obs = Observation(t_s=2 * 20 / 600, jaw_width_m=0.0, images={}, touch=None, limit_n=None)
    assert p.act(obs).jaw_width_m == 0.03 and p.asked == 1
    with pytest.raises(ValueError):
        p.act(Observation(t_s=0.1, jaw_width_m=0.0, images={}, touch=None, limit_n=None))
    assert p.record()["replay_of"] == "TwoSpeedClose"


def source_run(d, commands=(0.0483,) * 3 + (0.02,) * 3, **change):
    d.mkdir(parents=True, exist_ok=True)
    man = manifest.builtin(FixedWidth(0.02), code_commit="313e5ab")
    manifest.write(d, man)
    st = {"solver": dict(SOLVER),
          "contact": {"ke_n_per_m": KE, "kd": 0.0, "soft_contact_gap_m": 0.01},
          "control": {"policy_hz": 30, "hold": protocol.JAW_MOTION},
          "gripper": {"jaw_speed_cap_m_per_s": 0.1, "initial_width_m": 0.0483}, "fields": {"pad_threshold_n": 0.1},
          "settle": {"frames": 240}, "frozen_start": {"set_sha256": "f" * 64, "row": {}}}
    run = {"status": "finished", "settings": st, "start_state": {"mode": "restore", "key_sha256": "k"},
           "manifest": man, "prototype": {"policy_steps": len(commands)}, "device": {"gpu": "NVIDIA H200"},
           "evaluation_signature": "s", "limit": None}
    for k, v in change.items():
        if "__" in k:
            a, b = k.split("__")
            run["settings"][a][b] = v
        else:
            run[k] = v
    (d / "run.json").write_text(json.dumps(run))
    cmd = np.repeat(np.asarray(commands, dtype=float), 20)
    planned = replay.replay_limiter(commands, 0.0483, 0.1, 1 / 600, 20)
    np.savez(d / "fields.npz", width_cmd_m=cmd, width_planned_m=planned)
    return d


def test_a_record_is_checked_before_it_is_replayed(tmp_path):
    src = replay.load_source(source_run(tmp_path / "ok"))
    assert list(src["commands"]) == [0.0483] * 3 + [0.02] * 3
    for name, change, word in (("a", {"status": "running"}, "did not finish"),
                               ("b", {"replay": {"variant": "control"}}, "a replay is not a record"),
                               ("c", {"solver__iterations": 800}, "solver.iterations 800"),
                               ("c2", {"solver__solver_steps_per_frame": None}, "solver.solver_steps_per_frame None"),
                               ("d", {"contact__ke_n_per_m": KE / 2}, "contact.ke_n_per_m"),
                               ("d2", {"control__hold": "last command until the next policy step"}, "control.hold"),
                               ("e", {"start_state": {"mode": "settle"}}, "settled instead")):
        with pytest.raises(replay.SourceError, match=word):
            replay.load_source(source_run(tmp_path / name, **change))
    d = source_run(tmp_path / "f")
    with np.load(d / "fields.npz") as f:
        planned = f["width_planned_m"].copy()
    planned[30] += 1e-6
    np.savez(d / "fields.npz", width_cmd_m=np.repeat([0.0483] * 3 + [0.02] * 3, 20), width_planned_m=planned)
    with pytest.raises(replay.SourceError, match="do not give the recorded jaw setpoints"):
        replay.load_source(d)


def test_the_control_replays_under_the_evaluation_settings_and_a_variant_changes_only_its_value(tmp_path,
                                                                                                monkeypatch):
    fd = make_frozen(tmp_path)
    lim = limits_file(tmp_path)
    row, set_sha = freeze.load_frozen_row(fd, "PG-T2", "train", "pg-t2-train-000-tofu_g3")
    captured = {}

    class Stop(Exception):
        pass

    def fake(s, policy, out):
        captured.update(s)
        raise Stop

    monkeypatch.setattr(run_episode, "run_episode", fake)
    with pytest.raises(Stop):
        run_episode.main(["--card", CARD, "--mesh", "m.npz", "--out", str(tmp_path / "o"), "--policy",
                          "n21-touch-threshold", "--n21-limits", str(lim), "--frozen-row",
                          f"PG-T2/train#{row['row_id']}", "--frozen-dir", str(fd), "--start-state", "restore"])
    st = {"solver": SOLVER,
          "contact": {"ke_n_per_m": KE, "kd": 0.0, "soft_contact_gap_m": 0.01},
          "control": {"policy_hz": 30, "hold": protocol.JAW_MOTION, "touch": {"statistic": "median"}},
          "fields": {"pad_threshold_n": 0.1},
          "gripper": {"jaw_speed_cap_m_per_s": 0.1}, "settle": {"frames": 240},
          "frozen_start": {"set_sha256": set_sha, "row": row}, "object": {"card_sha256": row["card_sha256"]},
          "n21": captured["n21"]}
    src = {"dir": tmp_path / "rec", "manifest": captured["manifest"], "run_json_sha256": "a", "fields_sha256": "b",
           "run": {"settings": st, "limit": captured["limit"], "evaluation_signature": "e",
                   "start_state": {"key_sha256": "k"}, "device": {"gpu": "NVIDIA H200"}}}
    s = replay.replay_settings(src, "control", frozen_dir=str(fd), card=CARD, mesh="m.npz")
    assert s.pop("replay")["nominal"] == {"contact_ke_n_per_m": KE, "iterations": 16}
    assert s == captured and s["solver_steps"] == 6
    for v, key, value in (("ke_x0.5", "contact_ke", KE / 2), ("ke_x2", "contact_ke", KE * 2),
                          ("iter_x2", "iterations", 32)):
        sv = replay.replay_settings(src, v, frozen_dir=str(fd), card=CARD, mesh="m.npz")
        assert sv[key] == value and sv["replay"]["variant"] == v
        assert {k for k in s if sv[k] != s[k]} == {key}
    with pytest.raises(replay.SourceError, match="not the card"):
        replay.replay_settings(src, "control", frozen_dir=str(fd), card=str(ROOT / "frozen/cards/tofu_g1.toml"),
                               mesh="m.npz")


@pytest.mark.parametrize("task, cell, card, kind", [("PG-T2", "train", "tofu_g3", policy.PrivilegedForceServo),
                                                    ("PG-T3", "train", "tofu_g2", policy.TouchFirstForceServo)])
def test_the_demonstrations_controller_runs_a_frozen_row_and_is_privileged(tmp_path, monkeypatch, task, cell, card, kind):
    fd, lim = make_frozen(tmp_path), limits_file(tmp_path)
    row = next(r for r in e4.select_rows(fd)[0] if (r["task"], r["cell"], r["card_id"]) == (task, cell, card))
    card_file = ROOT / "frozen" / "cards" / f"{card}.toml"
    full = freeze.load_frozen_row(fd, task, cell, row["row_id"])[0]
    monkeypatch.setattr(freeze, "load_frozen_row", lambda *a: ({**full, "card_sha256": cards.load_card(card_file)["sha256"]}, "f"))
    argv = ["--card", str(card_file), "--mesh", "m.npz", "--policy", "force-servo", "--limits", str(lim), "--frozen-row",
            f"{task}/{cell}#{row['row_id']}", "--frozen-dir", str(fd), "--start-state", "restore", "--out"]
    s, p, _, _ = run_episode.prepare(argv + [str(tmp_path / "o")])
    assert type(p) is kind and p.fraction == 0.7 and s["manifest"]["track"] == "privileged" and "demo_row" not in s
    if task == "PG-T2":
        assert s["limit"]["limit_n"] == 2.9 and "grade_index" not in s["limit"]
    else:
        assert s["limit"]["limit_n"] == [0.8, 1.6, 2.9]
        assert (s["limit"]["grade_index"], s["limit"]["grade_limit_n"]) == (1, 1.6)
    for more in (["--servo-fraction", "0.6"], ["--demo-seed", "3"], ["--max-sim-s", "1"]):
        with pytest.raises(SystemExit):
            run_episode.prepare(argv + [str(tmp_path / "x"), *more])


def test_a_variant_restores_the_frozen_state_under_the_records_key():
    settings = {"engine": {}, "solver": {"iterations": 32, "solver_steps_per_frame": 60},
                "contact": {"ke_n_per_m": 2e5}, "cell": {}, "object": {},
                "gripper": {"model": "m", "constants_sha256": "c", "initial_width_m": 0.04,
                                          "pad_clearance_m": 0.003}}
    s = {"replay": {"nominal": {"iterations": 16, "contact_ke_n_per_m": 1e5}}}
    nominal = {**settings, "solver": {"iterations": 16, "solver_steps_per_frame": 60},
               "contact": {"ke_n_per_m": 1e5}}
    key = settled.key_settings("r", episode.restore_key_basis(s, settings), 240, [0, 0, 0], [0, 0, 0, 1])
    assert key == settled.key_settings("r", nominal, 240, [0, 0, 0], [0, 0, 0, 1])
    assert episode.restore_key_basis({}, settings) is settings


def test_a_replay_never_gets_a_release_rollout_signature():
    with pytest.raises(rollout.NotAReleaseRun, match="E4 replay"):
        rollout.run_parts({"settings": {"frozen_start": {}}, "replay": {"variant": "control"}}, "frozen")


def test_a_replay_on_another_gpu_type_than_its_record_is_refused_before_it_runs(tmp_path, capsys):
    newton = pytest.importorskip("newton")
    wp = pytest.importorskip("warp")
    if (newton.__version__, wp.__version__) != (protocol.NEWTON_VERSION, protocol.WARP_VERSION):
        pytest.skip(f"replay refuses Newton {newton.__version__} / Warp {wp.__version__} before it reads the GPU type")
    fd = make_frozen(tmp_path)
    row, set_sha = freeze.load_frozen_row(fd, "PG-T2", "train", "pg-t2-train-000-tofu_g3")
    d = source_run(tmp_path / "rec")
    run = json.loads((d / "run.json").read_text())
    run["settings"].update(frozen_start={"set_sha256": set_sha, "row": row},
                           object={"card_sha256": row["card_sha256"]})
    (d / "run.json").write_text(json.dumps(run))
    base = [str(d), "--variant", "ke_x2", "--frozen-dir", str(fd), "--mesh", "m.npz", "--device", "cpu",
            "--cards", str(ROOT / "frozen" / "cards")]
    for extra, word in (((), "replay it on the same GPU type"), (("--require-gpu", "NVIDIA H200"), "needs NVIDIA H200")):
        with pytest.raises(SystemExit):
            replay.main([*base, *extra, "--out", str(tmp_path / "o")])
        assert word in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_judge_can_require_a_control_to_match_its_record(tmp_path, capsys):
    lim = limits_file(tmp_path)
    a, b = write_run(tmp_path / "a"), write_run(tmp_path / "b", replay={"variant": "control"})
    assert e4.main(["judge", str(a), str(b), "--limits", str(lim), "--expect-same"]) == 0
    assert capsys.readouterr().out.strip().endswith("SAME")
    F = np.zeros((600, 2))
    F[100:450] = 1.0
    F[300] = 1.0 + 1e-5
    c = write_run(tmp_path / "c", F=F)
    assert e4.main(["judge", str(a), str(c), "--limits", str(lim), "--expect-same"]) == 1
    assert "DIFFERS" in capsys.readouterr().out
    assert e4.main(["judge", str(a), "--limits", str(lim), "--expect-same"]) == 1
