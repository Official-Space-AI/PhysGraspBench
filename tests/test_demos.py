"""CPU tests of the demonstration pieces: the servo, the drawn row and limit, and which runs count."""

import json
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import protocol
from spaceai_benchmark.policy import FixedWidth, Observation, PrivilegedForceServo, TwoSpeedClose
from spaceai_benchmark.runner import cards, demos, episode, gripper, manifest, n21_rows, run_episode

LIMIT = 2.0


def obs(t, width, force, limit=LIMIT):
    return Observation(t_s=t, jaw_width_m=width, images={}, touch=None, limit_n=limit,
                       privileged={"force.jaw_normal_n": np.array([force, 0.5 * force])})


def servo():
    p = PrivilegedForceServo(0.0184, 0.005, 30, 0.7, gain_m_per_n=1e-4, margin_m=0.005, open_phase="release",
                             open_width_m=0.048)
    p.open_at_s = 10.0
    return p


def test_the_servo_declares_the_privileged_track_and_reads_the_limit():
    m = manifest.builtin(servo(), code_commit="abc")
    assert m["track"] == "privileged" and m["reads_limit"] is True and manifest.problems(m) == []
    assert protocol.OBS_LIMIT_KEY in m["inputs"] and "force.jaw_normal_n" in m["inputs"]
    assert "touch.jaw_force_n" not in m["inputs"]


def test_the_servo_closes_in_two_speeds_then_holds_seventy_percent_of_the_given_limit():
    p = servo()
    step = 0.005 / 30
    assert p.act(obs(3.0, 0.048, 0.0)).jaw_width_m == pytest.approx(0.0234)      # fast to the switch width
    assert p.act(obs(3.1, 0.0234, 0.0)).jaw_width_m == pytest.approx(0.0234 - step)  # then slow
    a = p.act(obs(3.2, 0.0200, 1.6))                                            # 1.6 N >= 0.7 x 2 N: servo
    assert p.mode == "servo" and a.jaw_width_m == pytest.approx(0.0200 + 1e-4 * 0.2)
    a = p.act(obs(3.3, 0.0200, 9.0))                                            # far above: open at most one step
    assert a.jaw_width_m == pytest.approx(0.0200 + 1e-4 * 0.2 + step)
    w = a.jaw_width_m
    assert p.act(obs(3.4, w, 1.0)).jaw_width_m == pytest.approx(w - 1e-4 * 0.4)  # below: close
    assert p.act(obs(10.0, w, 1.4)).jaw_width_m == 0.048 and p.mode == "open"


def test_the_servo_takes_the_smallest_of_a_list_and_refuses_without_the_true_force():
    p = servo()
    p.act(obs(3.0, 0.0200, 0.0, limit=[1.0, 2.0, 3.0]))
    p.act(obs(3.1, 0.0200, 0.71, limit=[1.0, 2.0, 3.0]))
    assert p.mode == "servo"
    with pytest.raises(RuntimeError, match="true jaw force"):
        servo().act(Observation(3.0, 0.02, {}, None, LIMIT, None))


def closing_peak(p, limit, start_m, n_per_m):
    """The largest force of a close on a spring under the even jaw motion: a step's median is the force half way."""
    w, median, peak = start_m, 0.0, 0.0
    for k in range(120):
        cmd = p.act(obs(3.0 + k / 30, w, median, limit)).jaw_width_m
        median = max(0.0, (0.0184 - 0.5 * (w + cmd)) * n_per_m)
        w = cmd
        peak = max(peak, (0.0184 - w) * n_per_m)
    assert p.mode == "servo" and median == pytest.approx(0.7 * limit, rel=0.05)
    return peak


def test_the_pg_t2_expert_closes_at_one_speed_and_stays_under_the_lowest_limit():
    """One step of 5 mm/s is about 0.08 N on the 10 kPa tofu (0.5 kN/m, a sixth of what 578 runs gave at 60 kPa), so a stop that
    comes a step late stays under the lowest limit a demonstration gets."""
    p = run_episode.demo_expert("PG-T2")
    assert type(p) is PrivilegedForceServo
    p.open_at_s = 10.0
    w = p.act(obs(3.0, 0.0230, 0.0)).jaw_width_m
    assert w == pytest.approx(0.0230 - 0.005 / 30)
    assert p.act(obs(3.1, w, protocol.DEMO_CONTACT_FORCE_N)).jaw_width_m == pytest.approx(w - 0.005 / 30)
    limit = protocol.DEMO_LIMIT_FRACTION[0] * 3.4
    for start in 0.0200 + np.linspace(0.0, 0.005 / 30, 21):
        new = run_episode.demo_expert("PG-T2")
        new.open_at_s = 10.0
        assert closing_peak(new, limit, start, 500.0) < limit


def test_a_demonstration_records_the_touch_tracks_signal_from_its_rows_seed():
    row = n21_rows.draw_row(3, "demo-00003")
    s = {"demo_row": row, "touch_seed": row["touch_seed"]}
    t = episode.touch_sensor(servo(), s)
    assert t.record() == {"sigma_n": protocol.TOUCH_NOISE_SIGMA_N, "quantum_n": protocol.TOUCH_QUANTUM_N,
                          "delay_steps": protocol.TOUCH_DELAY_POLICY_STEPS, "seed": row["touch_seed"],
                          "window": "one policy interval", "statistic": "median"}
    # The signal is the touch track's: the same sensor, seed and forces give the same readings step by step.
    track = episode.touch_sensor(TwoSpeedClose(0.0184, 1.0, 0.005, 30), s)
    force = np.random.default_rng(0).uniform(0.0, 3.0, (6, protocol.SUBSTEPS_PER_POLICY_STEP, 2))
    for p in range(7):
        for sensor in (t, track):
            while len(sensor.windows) < sensor.windows_needed(p):
                sensor.push(force[len(sensor.windows)])
        assert np.array_equal(t.observe(p), track.observe(p))
    # Outside a demonstration only a policy that reads touch gets the signal.
    assert episode.touch_sensor(servo(), {"touch_seed": 1}) is None
    assert episode.touch_sensor(FixedWidth(0.02), {"touch_seed": 1}) is None


def test_the_servo_ignores_the_touch_it_is_given():
    a, b = servo(), servo()
    for t, w, f in ((3.0, 0.048, 0.0), (3.1, 0.0234, 0.5), (3.2, 0.0230, 1.6), (3.3, 0.0231, 1.2)):
        with_touch = Observation(t, w, {}, np.array([5.0, 5.0]), LIMIT, {"force.jaw_normal_n": np.array([f, f])})
        assert a.act(obs(t, w, f)).jaw_width_m == b.act(with_touch).jaw_width_m


def test_a_demonstration_row_is_drawn_like_the_n21_rows():
    rows, _ = n21_rows.load()
    assert n21_rows.draw_row(n21_rows.FIRST_SEED, "n21-01") == rows["n21-01"]
    a, b = n21_rows.draw_row(0, "demo-00000"), n21_rows.draw_row(1, "demo-00001")
    assert a != b and a == n21_rows.draw_row(0, "demo-00000")


def test_the_given_fraction_of_the_limit_is_drawn_per_seed_in_range():
    u = [n21_rows.demo_limit_fraction(s) for s in range(200)]
    lo, hi = protocol.DEMO_LIMIT_FRACTION
    assert all(lo <= x <= hi for x in u) and len(set(u)) == 200
    assert n21_rows.demo_limit_fraction(7) == u[7]
    assert max(u) - min(u) > 0.5 * (hi - lo)


@pytest.mark.parametrize("extra, word", [
    ([], "--demo-seed"),
    (["--demo-seed", "5000"], "--demo-seed"),
    (["--demo-seed", "3", "--plan", "pgt3_full"], "pgt2_full"),
    (["--demo-seed", "3", "--yaw-deg", "2"], "drawn row"),
    (["--demo-seed", "3", "--iterations", "20"], "protocol's solver"),
    (["--demo-seed", "3", "--jaw-motion", "cap"], "jaw motion"),
])
def test_the_runner_refuses_a_demonstration_it_cannot_make(tmp_path, capsys, extra, word):
    argv = ["--card", "c.toml", "--mesh", "m.npz", "--out", str(tmp_path / "o"), "--policy", "force-servo",
            "--limits", "l.json", "--plan", "pgt2_full", *extra]
    if "--plan" in extra:
        argv[argv.index("--plan") + 1:argv.index("--plan") + 2] = []
        argv.remove("--plan")
    with pytest.raises(SystemExit):
        run_episode.main(argv)
    assert word in capsys.readouterr().err


def make_demo(tmp_path, seed, peak=1.2, placed=True, limit=2.0, iterations=protocol.SOLVER_ITERATIONS,
              jaws=gripper.JAW_MOTION, hold=1.3, sha=None):
    d = tmp_path / f"demo-{seed:05d}"
    d.mkdir()
    phase = np.repeat(["search", "close", "lift", "hold", "carry", "place", "release", "retreat", "rest"],
                      [5, 20, 4, 4, 4, 4, 4, 4, 4])
    force = np.zeros((len(phase), 2))
    force[10:45] = hold
    force[30, 0] = peak
    width = np.full(len(phase), 0.018)
    width[np.flatnonzero(phase == "release")[0] + 1:] = 0.04
    names, idx = np.unique(phase, return_inverse=True)
    np.savez(d / "fields.npz", phase_names=names, phase_index=idx, width_planned_m=width,
             **{"force.jaw_normal_substeps_n": force})
    run = {"status": "finished", "result": {"placed": placed},
           "settings": {"demo_start": {"seed": seed, "row": {}},
                        "solver": {"iterations": iterations, "solver_steps_per_frame": protocol.SOLVER_STEPS_PER_FRAME},
                        "contact": {"kd": protocol.CONTACT_KD},
                        "control": {"hold": jaws},
                        "object": {"card": "tofu_g3", "card_sha256": sha or demos.card_hashes()["tofu_g3"]},
                        "run": {"limit": {"limit_n": limit, "true_limit_n": 2.5, "drawn_fraction": 0.8}}}}
    (d / "run.json").write_text(json.dumps(run))
    return d


def test_a_demonstration_counts_when_placed_inside_the_limit_it_got(tmp_path):
    assert demos.accept(make_demo(tmp_path, 0))["accepted"] is True
    v = demos.accept(make_demo(tmp_path, 1, peak=2.01))
    assert not v["accepted"] and v["why"] == "over the given limit at 1 substeps"
    assert demos.accept(make_demo(tmp_path, 2, placed=False))["why"] == "not placed"
    assert demos.accept(make_demo(tmp_path, 3, iterations=20))["why"].startswith("not the protocol")
    # The floor is on the limit it got (2.0 N), not on the true one.
    assert demos.accept(make_demo(tmp_path, 4, hold=1.21))["accepted"]
    v = demos.accept(make_demo(tmp_path, 5, hold=1.19))
    assert not v["accepted"] and v["why"].startswith("hold at 0.")


def test_a_verdict_written_before_the_floor_is_judged_with_it(tmp_path):
    weak, firm = make_demo(tmp_path, 0, hold=1.1), make_demo(tmp_path, 1)
    for d in (weak, firm):
        (d / "demo_verdict.json").write_text(json.dumps({**demos.accept(d), "accepted": True, "why": None}))
    a, b = demos.read_verdicts([weak, firm])
    assert not a["accepted"] and a["why"] == "hold at 0.55 of the given limit" and b["accepted"]


def test_a_run_with_another_force_card_never_counts_even_with_a_kept_verdict(tmp_path):
    old = make_demo(tmp_path, 0, sha="0" * 64)
    assert demos.accept(old)["why"] == demos.OTHER_CARD
    (old / "demo_verdict.json").write_text(json.dumps({**demos.accept(make_demo(tmp_path, 1)), "run": old.name}))
    v = demos.read_verdicts([old])[0]
    assert not v["accepted"] and v["why"] == demos.OTHER_CARD


def test_the_cards_that_count_are_those_of_the_frozen_set():
    frozen = Path(__file__).resolve().parents[1] / "frozen"
    assert demos.card_hashes() == json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))["cards"]
    assert demos.card_hashes() == {p.stem: cards.load_card(p)["sha256"] for p in (frozen / "cards").glob("tofu_*.toml")}


def test_a_run_with_the_earlier_jaw_motion_never_counts_even_with_a_kept_verdict(tmp_path):
    old = make_demo(tmp_path, 0, jaws=gripper.JAW_MOTIONS["cap"])
    assert demos.accept(old)["why"] == "not made with jaws that move evenly"
    assert not demos.read_verdicts([old])[0]["accepted"] and not (old / "demo_verdict.json").exists()
    # A verdict file of the earlier code does not name the motion.
    (old / "demo_verdict.json").write_text(json.dumps({"run": old.name, "seed": 0, "accepted": True, "why": None,
                                                       "solver": demos.PROTOCOL_SOLVER}))
    assert not demos.read_verdicts([old])[0]["accepted"]
    new = make_demo(tmp_path, 1)
    assert demos.read_verdicts([new])[0] == json.loads((new / "demo_verdict.json").read_text())


def test_the_kept_set_reads_seeds_in_order_up_to_the_first_missing_one(tmp_path):
    vs = [demos.accept(make_demo(tmp_path, s, peak=3.0 if s == 1 else 1.2)) for s in (0, 1, 2, 3, 5)]
    k = demos.kept(vs, count=10)
    assert k["kept"] == ["demo-00000", "demo-00002", "demo-00003"] and k["seeds_read"] == [0, 3]
    assert not k["complete"] and k["counted"] == 4
    assert demos.kept(vs, count=2)["kept"] == ["demo-00000", "demo-00002"] and demos.kept(vs, count=2)["complete"]


def test_a_failed_seed_counts_as_tried_not_as_missing(tmp_path, capsys):
    runs = [make_demo(tmp_path, 0), tmp_path / "demo-00001", make_demo(tmp_path, 2)]
    runs[1].mkdir()
    (runs[1] / "FAILED").touch()
    assert demos.main([str(r) for r in runs] + ["--kept", str(tmp_path / "k.json")]) == 1
    k = json.loads((tmp_path / "k.json").read_text())
    assert k["kept"] == ["demo-00000", "demo-00002"] and k["runs"] == 3 and k["counted"] == 2
    assert (runs[0] / "demo_verdict.json").exists()


def seeds_of_band(band, n):
    return [s for s in range(200) if n21_rows.demo_limit_band(s) == band][:n]


def verdicts_of(seeds, rejected=()):
    return [{"run": f"demo-{s:05d}", "seed": s, "accepted": s not in rejected} for s in seeds]


def test_a_band_is_where_the_given_limit_is():
    edges = protocol.DEMO_LIMIT_BANDS_PG_T2
    assert (edges[0], edges[-1]) == protocol.DEMO_LIMIT_FRACTION and protocol.DEMO_COUNT_PG_T2 % (len(edges) - 1) == 0
    for s in range(200):
        b = n21_rows.demo_limit_band(s)
        assert edges[b] <= n21_rows.demo_limit_fraction(s) <= edges[b + 1]


def test_the_pg_t2_set_takes_the_same_number_from_every_band_of_limits():
    seeds = range(60)
    low = seeds_of_band(0, 3)
    k = demos.kept_by_limit(verdicts_of(seeds, rejected=low[:2]), count=8)
    assert k["complete"] and len(k["kept"]) == 8 and k["kept"] == sorted(k["kept"])
    bands = [n21_rows.demo_limit_band(int(r[-5:])) for r in k["kept"]]
    assert [bands.count(b) for b in range(4)] == [2, 2, 2, 2]
    assert f"demo-{low[2]:05d}" in k["kept"] and f"demo-{low[0]:05d}" not in k["kept"]
    # Too few in one band leaves the set open, however many the others have.
    k = demos.kept_by_limit(verdicts_of(seeds, rejected=seeds_of_band(0, 200)), count=8)
    assert not k["complete"] and [x["complete"] for x in k["bands"].values()] == [False, True, True, True]


def test_need_stops_the_launchers_band_by_band(tmp_path, monkeypatch):
    low, high = seeds_of_band(0, 3), seeds_of_band(3, 2)
    upto = [s for s in range(max(low[1], high[0]) + 1)]
    runs = [make_demo(tmp_path, s, peak=2.01 if s == low[0] else 1.2) for s in upto if s != low[1]]
    ask = lambda seed: demos.main(["--need", str(seed), *map(str, runs)])
    monkeypatch.setattr(demos.kept_by_limit, "__defaults__", (4,))
    assert ask(low[2]) == 0 and ask(high[1]) == 3
    runs.append(make_demo(tmp_path, low[1]))
    assert ask(low[2]) == 3
