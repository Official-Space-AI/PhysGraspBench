"""CPU tests of the PG-T3 demonstrations: the touch-first expert, the grade and limits of a seed, which runs count."""

import json

import numpy as np
import pytest

from spaceai_benchmark import protocol, tasks
from spaceai_benchmark.policy import Observation, PrivilegedForceServo, TouchFirstForceServo
from spaceai_benchmark.runner import demos, gripper, manifest, n21, n21_rows, run_episode

from test_limits import b3, write

SUB = protocol.SUBSTEPS_PER_POLICY_STEP
FULL = [1.0, 2.5, 3.4]        # the limits of now: G2 and G3 need a force that passes in both
WIDTH = 0.0184      # where the pads meet the object
RELEASE_S = 9.0


def obs(t, width, force, limits, grade=0):
    return Observation(t_s=t, jaw_width_m=width, images={}, touch=None, limit_n=limits,
                       privileged={"force.jaw_normal_n": np.array([force, 0.9 * force]), "object.grade_index": grade})


def expert():
    p = run_episode.demo_expert("PG-T3")
    p.open_at_s, p.open_width_m = RELEASE_S, 0.048
    return p


def grasp(grade, limits, stiffness_n_per_m, steps=240):
    """The expert against a spring that answers one policy step late; returns widths, forces and modes per step."""
    p, w, f = expert(), 0.048, 0.0
    out = []
    for k in range(steps):
        cmd = p.act(obs(3.0 + k / 30, w, f, limits, grade)).jaw_width_m
        reach = protocol.JAW_SPEED_CAP_M_PER_S / protocol.POLICY_HZ
        w += min(max(cmd - w, -reach), reach)
        f = max(0.0, (WIDTH - w) * stiffness_n_per_m)
        out.append((w, f, p.mode))
    widths, forces, modes = zip(*out)
    return p, np.array(widths), np.array(forces), modes


# Newtons per metre of jaw travel in the grip, from the H200 trials of Dec 24 (5 and 10 kPa).
STIFFNESS = (350.0, 900.0, 900.0)


def test_the_expert_declares_the_true_grade_as_a_privileged_input():
    m = manifest.builtin(expert(), code_commit="abc")
    assert m["track"] == "privileged" and m["reads_limit"] is True and manifest.problems(m) == []
    assert {"force.jaw_normal_n", "object.grade_index", protocol.OBS_LIMIT_KEY} <= set(m["inputs"])
    # The PG-T2 servo still declares what it declared when the set was made.
    m2 = manifest.builtin(run_episode.demo_expert("PG-T2"), code_commit="abc")
    assert "object.grade_index" not in m2["inputs"] and type(run_episode.demo_expert("PG-T2")) is PrivilegedForceServo


@pytest.mark.parametrize("u", protocol.DEMO_LIMIT_FRACTION_PG_T3)
@pytest.mark.parametrize("grade", [0, 1, 2])
def test_the_expert_touches_opens_and_holds_the_force_of_its_grade(grade, u):
    limits = [u * v for v in FULL]
    p, w, f, modes = grasp(grade, limits, STIFFNESS[grade])
    order = [m for i, m in enumerate(modes) if i == 0 or m != modes[i - 1]]
    assert order == ["fast", "slow", "touch", "back_off", "slow", "servo", "open"]
    probe = min(protocol.DEMO_PROBE_FORCE_N, protocol.DEMO_PROBE_LIMIT_FRACTION * limits[0])
    touch = [i for i, m in enumerate(modes) if m == "touch"]
    assert len(touch) == protocol.DEMO_PROBE_HOLD_STEPS
    # The touch reaches its force and stays under its own grade's limit; the jaws then clear the object.
    assert probe <= f[touch].max() < limits[grade]
    second = modes.index("slow", touch[-1])
    assert f[touch[-1]:second + 1].min() == 0.0
    assert w[touch[-1]:second + 1].max() == pytest.approx(p.probe_width_m + protocol.DEMO_PROBE_OPEN_M, abs=1e-6)
    # The grip settles in the hold band of its own grade without going over that grade's limit.
    held = f[[i for i, m in enumerate(modes) if m == "servo"]]
    # G2 and G3 feel the same and get one force: it is over the floor of G3 and under the limit of G2.
    want = u * (0.7 * 1.0 if grade == 0 else 0.6 * 3.4 + 0.35 * (2.5 - 0.6 * 3.4))
    assert p.grip_target_n(limits, grade) == pytest.approx(want) and held[-1] == pytest.approx(want, rel=0.05)
    assert f.max() <= (limits[0] if grade == 0 else limits[1]) and (grade == 0 or held[-1] >= 0.6 * limits[2])
    assert modes[-1] == "open" and w[-1] > w[second]


def test_the_grade_changes_nothing_until_the_second_close_reaches_the_lowest_target():
    """What a policy sees up to there is the same whichever grade the expert was told, so the touch is what tells."""
    limits, reached = FULL, 0.7 * FULL[0]
    rng = np.random.default_rng(0)
    trio = [expert() for _ in range(3)]
    w, second = 0.048, 0.0
    for k in range(140):
        # One force history for all three: it follows the width, with noise, and stays under the lowest target.
        f = min(max(0.0, (WIDTH - w) * STIFFNESS[1] + rng.normal(0, 0.01) * (w < WIDTH)), 0.99 * reached)
        cmds = [p.act(obs(3.0 + k / 30, w, f, limits, g)).jaw_width_m for g, p in enumerate(trio)]
        assert cmds[0] == cmds[1] == cmds[2]
        second = max(second, f) if trio[0].touched and trio[0].mode == "slow" else second
        w += min(max(cmds[0] - w, -1 / 300), 1 / 300)
    assert second > protocol.DEMO_PROBE_FORCE_N     # the test reached the grip


def test_the_expert_refuses_one_limit_and_a_missing_grade():
    with pytest.raises(RuntimeError, match="list of limits"):
        expert().act(obs(3.0, 0.02, 0.0, 1.6))
    with pytest.raises(RuntimeError, match="true grade"):
        expert().act(Observation(3.0, 0.02, {}, None, FULL, {"force.jaw_normal_n": np.zeros(2)}))


def used(n, grade=None):
    """The first n PG-T3 seeds with a factor in the range, one grade after the other, or all of one grade."""
    step, lo = len(FULL), protocol.demo_seed_band("PG-T3")[0]
    per = [[s for s in range(lo + g, lo + 600, step) if n21_rows.demo_seed_used(s)] for g in range(step)]
    return per[grade][:n] if grade is not None else [per[i % step][i // step] for i in range(n)]


# ----- A seed's grade, start and limits -----


def test_the_grades_take_turns_and_only_training_grades_appear():
    lo, hi = protocol.demo_seed_band("PG-T3")
    grades = [n21_rows.demo_grade(s) for s in range(lo, lo + 360)]
    assert grades[:4] == ["tofu_g1", "tofu_g2", "tofu_g3", "tofu_g1"]
    assert {g: grades.count(g) for g in set(grades)} == dict.fromkeys(tasks.PG_T3.contract.training_objects, 120)
    for s in (lo - 1, hi + 1, 0, protocol.EVAL_SEED_MIN):
        with pytest.raises(ValueError, match="not a PG-T3 demonstration seed"):
            n21_rows.demo_grade(s)


def test_no_evaluation_seed_or_start_is_a_demonstration():
    lo, hi = protocol.demo_seed_band("PG-T3")
    for task in (tasks.PG_T1, tasks.PG_T2, tasks.PG_T3):
        for c in task.cells:
            if c.seed_base is not None:
                assert hi < c.seed_base, (task.id, c.name)
    t2_lo, t2_hi = protocol.demo_seed_band("PG-T2")
    assert t2_hi < lo and all(not lo <= r["seed"] <= hi for r in n21_rows.load()[0].values())
    # The starts differ as well: no demonstration repeats an N21 development row's draws.
    starts = {json.dumps(n21_rows.draw_row(s, "x")["axis_scale"]) for s in range(lo, lo + 60)}
    assert len(starts) == 60
    assert not starts & {json.dumps(r["axis_scale"]) for r in n21_rows.load()[0].values()}


def test_the_three_limits_share_the_seeds_factor_and_name_the_true_grade():
    given = {"task_id": "PG-T3", "limit_n": list(FULL), "limits_version": "v"}
    for seed, true in zip(used(3), FULL):
        d = run_episode.demo_limit(given, true, seed)
        u = n21_rows.demo_limit_fraction(seed)
        assert 0.8 <= u <= 1.0 and d["drawn_fraction"] == u and d["limit_n"] == [u * v for v in FULL]
        assert d["true_limits_n"] == FULL and d["true_limit_n"] == true
        assert d["grade_limit_n"] == u * true == d["limit_n"][d["grade_index"]]
    one = run_episode.demo_limit({"task_id": "PG-T2", "limit_n": 1.6}, 1.6, 3)
    assert set(one) == {"task_id", "limit_n", "true_limit_n", "drawn_fraction", "demo_seed"}


def runner_args(tmp_path, seed, card, plan="pgt3_full"):
    return ["--card", card, "--mesh", "unused", "--out", str(tmp_path / f"{plan}-{seed}-{card}"), "--policy",
            "force-servo", "--limits", str(write(tmp_path, b3())), "--plan", plan, "--demo-seed", str(seed)]


def test_the_runner_makes_the_seeds_grade_with_all_three_scaled_limits(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_episode.cards, "load_card", lambda p: {"name": p})
    got = []

    def capture(settings, policy, out):
        got.append((settings, policy))
        return {"evaluation_signature": "test", "start_state": {"mode": "test"}, "result": {}, "timing": {}}

    monkeypatch.setattr(run_episode, "run_episode", capture)
    ok = used(1, grade=1)[0]
    run_episode.main(runner_args(tmp_path, ok, "tofu_g2"))
    s, policy = got[0]
    row = n21_rows.draw_row(ok, f"demo-{ok:05d}")
    assert isinstance(policy, TouchFirstForceServo) and s["demo_row"] == row and s["touch_seed"] == row["touch_seed"]
    assert s["limit"]["grade_index"] == 1 and len(s["limit"]["limit_n"]) == 3
    assert s["manifest"]["track"] == "privileged"
    # Seed 5001 drew 0.645, under the range.
    for seed, card, plan, word in ((ok, "tofu_g1", "pgt3_full", "tofu_g2"), (3, "tofu_g1", "pgt3_full", "5000"),
                                   (ok, "tofu_g2", "pgt2_full", "4999"), (100_000, "tofu_g1", "pgt3_full", "9999"),
                                   (5001, "tofu_g2", "pgt3_full", "0.645 of the limits, outside (0.8, 1.0)")):
        with pytest.raises(SystemExit):
            run_episode.main(runner_args(tmp_path, seed, card, plan))
        assert word in capsys.readouterr().err
    assert len(got) == 1


# ----- Which runs count -----


def make_demo(tmp_path, seed, u=0.8, hold=None, peak=None, touches=1, placed=True, card=None,
              ke=protocol.CONTACT_KE_N_PER_M, iterations=protocol.SOLVER_ITERATIONS, steps=protocol.SOLVER_STEPS_PER_FRAME):
    """A PG-T3 run folder: `touches` touches at 0.3 N, then a grip at `hold` x the grade's given limit (as the expert grips)."""
    d = tmp_path / f"demo-{seed:05d}"
    d.mkdir()
    grade = n21_rows.demo_grade(seed)
    i = tasks.PG_T3.contract.training_objects.index(grade)
    hold = hold or (0.7, 0.88, 0.647)[i]     # G2 and G3 at one force, 2.2 N x u
    limits = [u * v for v in FULL]
    gap = protocol.CONTACT_BREAK_SUBSTEPS + 10
    phase = np.repeat(["search", "close", "lift", "hold", "carry", "place", "release", "retreat", "rest"],
                      [20, 8 * gap, 40, 40, 40, 40, 40, 40, 40])
    force = np.zeros((len(phase), 2))
    for k in range(touches):
        force[20 + 2 * k * gap:20 + (2 * k + 1) * gap] = 0.3
    grip, release = 20 + 2 * touches * gap, int(np.flatnonzero(phase == "release")[0])
    force[grip:release + 5] = hold * limits[i]
    if peak is not None:
        force[grip + 3, 1] = peak * limits[i]
    width = np.full(len(phase), 0.018)
    width[release + 1:] = 0.04
    names, idx = np.unique(phase, return_inverse=True)
    np.savez(d / "fields.npz", phase_names=names, phase_index=idx, width_planned_m=width,
             **{"force.jaw_normal_substeps_n": force})
    given = {"task_id": "PG-T3", "limit_n": list(FULL)}
    limit = {**run_episode.demo_limit(given, FULL[i], seed), "limit_n": limits, "grade_limit_n": limits[i],
             "drawn_fraction": u}
    run = {"status": "finished", "result": {"placed": placed},
           "settings": {"demo_start": {"seed": seed, "row": {}}, "control": {"hold": gripper.JAW_MOTION},
                        "solver": {"iterations": iterations, "substeps": protocol.SUBSTEPS,
                                   **({"solver_steps_per_frame": steps} if steps > protocol.SUBSTEPS else {})},
                        "object": {"card": card or grade, "card_sha256": demos.card_hashes()[card or grade]},
                        "contact": {"kd": protocol.CONTACT_KD, "ke_n_per_m": ke},
                        "run": {"limit": limit}}}
    (d / "run.json").write_text(json.dumps(run))
    return d


def test_a_demonstration_counts_on_the_hold_band_and_the_contacts_under_the_given_limits(tmp_path):
    v = demos.accept(make_demo(tmp_path, 5000))
    assert v["accepted"] and v["grade"] == "tofu_g1" and v["contact_starts"] == 2
    assert v["given_limit_n"] == pytest.approx(0.8) and v["hold_median_n"] == pytest.approx(0.7 * 0.8)
    assert demos.accept(make_demo(tmp_path, 5001, touches=2))["accepted"]
    for seed, change, why in (
        (5002, {"peak": 1.01}, "over the given limit at 1 substeps"),
        (5003, {"hold": 0.45}, "hold at 0.45 of the given limit"),
        (5004, {"touches": 0}, "1 contact starts before the lift"),
        (5005, {"touches": 3}, "4 contact starts before the lift"),
        (5006, {"placed": False}, "not placed"),
        (5007, {"card": "tofu_g1"}, "ran tofu_g1, the seed's grade is tofu_g2"),
        (5008, {"ke": 1.0e5}, "not the protocol's solver and contact settings"),
        (5009, {"iterations": 20}, "not the protocol's solver and contact settings"),
    ):
        v = demos.accept(make_demo(tmp_path, seed, **change))
        assert not v["accepted"] and v["why"] == why


def test_a_grip_for_another_grade_does_not_count(tmp_path):
    """G1 breaks under the grip of the others. G2 and G3 feel the same, so each counts only under the limits of both."""
    why = lambda seed, hold: demos.accept(make_demo(tmp_path, seed, hold=hold))["why"]
    assert why(5000, 2.2 / 1.0).startswith("over the given limit")
    assert why(5001, 0.7) == "hold at 0.51 of the given limit" and why(5002, 0.78).startswith("over the given limit")


def test_a_kept_verdict_is_held_to_the_limits_of_both_grades_that_feel_the_same(tmp_path):
    """A verdict file from before knows its own grade's limit only."""
    runs = [make_demo(tmp_path, 5000), make_demo(tmp_path, 5001, hold=0.7), make_demo(tmp_path, 5002, hold=0.78), make_demo(tmp_path, 5004)]
    for d in runs:
        (d / "demo_verdict.json").write_text(json.dumps({**demos.accept(d), "accepted": True, "why": None}))
    g1, weak, hard, both = demos.read_verdicts(runs)
    assert g1["accepted"] and both["accepted"] and both["grade"] == "tofu_g2"
    assert weak["grade"] == "tofu_g2" and weak["why"] == demos.accept(runs[1])["why"] == "hold at 0.51 of the given limit"
    assert hard["grade"] == "tofu_g3" and hard["why"].startswith("peak of 2.12 N over a limit it has to pass under, 2.00 N")


def verdicts(seeds, rejected=()):
    return [{"run": f"demo-{s:05d}", "seed": s, "accepted": s not in rejected, "why": None} for s in seeds]


def runs_of(seeds):
    return [f"demo-{s:05d}" for s in seeds]


def test_every_grade_keeps_its_first_accepted_seeds_and_does_not_wait_for_the_others():
    g1, g2, g3 = (used(4, grade=g) for g in range(3))
    # The second G2 seed is not finished: G2 is read up to the first, G1 and G3 are read on.
    k = demos.kept_by_grade(verdicts([*g1, g2[0], *g2[2:], *g3], rejected=[g1[1]]), count=2)
    assert k["grades"]["tofu_g1"]["kept"] == runs_of([g1[0], g1[2]])
    assert k["grades"]["tofu_g2"]["kept"] == runs_of(g2[:1]) and k["grades"]["tofu_g2"]["seeds_read"][1] < g2[1]
    assert k["grades"]["tofu_g3"]["kept"] == runs_of(g3[:2])
    assert not k["complete"] and k["kept"] == sorted(k["kept"]) and len(k["kept"]) == 5
    assert (k["counted"], k["runs"]) == (10, 11)
    # A later seed never replaces an earlier one, so the order the GPUs finish in does not matter.
    done = demos.kept_by_grade(verdicts([*g1, *g2, *g3], rejected=[g1[1]]), count=2)
    assert done["complete"] and done["kept"] == sorted(runs_of([g1[0], g1[2], *g2[:2], *g3[:2]]))


def test_a_run_outside_the_factor_range_is_counted_but_never_kept_nor_waited_for():
    lo, hi = protocol.DEMO_LIMIT_FRACTION_PG_T3
    seeds = range(5000, 5060)
    inside = [s for s in seeds if lo <= n21_rows.demo_limit_fraction(s) <= hi]
    assert 0 < len(inside) < len(seeds) and inside == [s for s in seeds if n21_rows.demo_seed_used(s)]
    with_low, without = demos.kept_by_grade(verdicts(seeds), count=3), demos.kept_by_grade(verdicts(inside), count=3)
    assert with_low["complete"] and with_low["kept"] == without["kept"]
    assert {int(r[-5:]) for r in with_low["kept"]} <= set(inside)
    assert sum(g["outside_range"] for g in with_low["grades"].values()) == len(seeds) - len(inside)
    assert not any(g["outside_range"] for g in without["grades"].values())


def test_need_says_whether_a_seed_is_still_wanted(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(demos.kept_by_grade, "__defaults__", (1,))
    (a, a2), (b, b2), (c, c2) = (used(2, grade=g) for g in range(3))
    runs = [make_demo(tmp_path, a), tmp_path / f"demo-{b:05d}", make_demo(tmp_path, c, hold=0.4)]
    runs[1].mkdir()
    (runs[1] / "FAILED").touch()
    ask = lambda seed: demos.main(["--task", "PG-T3", "--need", str(seed), *map(str, runs)])
    # G1 has its one demonstration; G2 failed and G3 was rejected, so both still need a seed.
    assert ask(a2) == 3 and ask(b2) == 0 and ask(c2) == 0
    assert demos.main(["--task", "PG-T3", "--kept", str(tmp_path / "k.json"), *map(str, runs)]) == 1
    k = json.loads((tmp_path / "k.json").read_text())
    assert k["task"] == "PG-T3" and k["kept"] == runs_of([a]) and len(k["verdicts"]) == 3
    out = capsys.readouterr().out
    assert "tofu_g2: 0 of 1 runs count" in out and "the run failed" in out and "hold" in out


def test_the_public_width_of_the_expert_is_the_baselines():
    assert expert().public_width_m == n21.PUBLIC_WIDTH_M


# ----- Another solver (solver steps a frame x iterations) -----


def test_the_solver_argument():
    assert run_episode.parse_solver("60x13") == (6, 13) and run_episode.parse_solver("40x25") == (4, 25)
    assert run_episode.parse_solver("10x800") == (1, 800)
    for bad in ("15x100", "60", "60x0", "0x13", "ax3"):
        with pytest.raises(ValueError, match="solver"):
            run_episode.parse_solver(bad)


def test_the_runner_takes_another_solver_for_demonstrations_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_episode.cards, "load_card", lambda p: {"name": p})
    got = []
    monkeypatch.setattr(run_episode, "run_episode", lambda s, policy, out: got.append(s) or {
        "evaluation_signature": "test", "start_state": {"mode": "test"}, "result": {}, "timing": {}})
    ok = used(3, grade=1)
    for seed, extra in zip(ok, ([], ["--solver", "60x13"], ["--solver", "10x800"])):
        run_episode.main(runner_args(tmp_path, seed, "tofu_g2") + extra)
    plain, other, old = got
    assert (other["solver_steps"], other["iterations"], other["substeps"], other["fps"]) == (6, 13, 10, 60)
    assert (plain["solver_steps"], plain["iterations"]) == (6, 16)
    # The earlier solver of one step a substep leaves no trace of the steps in the settings.
    assert "solver_steps" not in old and old["iterations"] == 800
    (tmp_path / "new").mkdir()
    base = runner_args(tmp_path / "new", ok[0], "tofu_g2")
    for argv, word in ((base + ["--solver", "15x13"], "multiple of 10"),
                       (base + ["--iterations", "13"], "protocol's solver"),
                       (base + ["--solver", "60x13", "--iterations", "20"], "without --iterations"),
                       (["--card", "tofu_g2", "--mesh", "m", "--out", str(tmp_path / "f"), "--solver", "60x13"],
                        "demonstration")):
        with pytest.raises(SystemExit):
            run_episode.main(argv)
        assert word in capsys.readouterr().err


def test_a_set_takes_the_runs_of_its_own_solver(tmp_path):
    a, b = used(2, grade=0)
    new, old = make_demo(tmp_path, a), make_demo(tmp_path, b, iterations=800, steps=10)
    assert demos.accept(new)["solver"] == demos.PROTOCOL_SOLVER == "60x16" and demos.accept(new)["accepted"]
    assert demos.accept(old, "10x800")["accepted"] and demos.accept(old, "10x800")["solver"] == "10x800"
    why = "not the protocol's solver and contact settings"
    assert demos.accept(old)["why"] == demos.accept(new, "10x800")["why"] == demos.accept(new, "40x16")["why"] == why
    # The kept verdict of a run is for its own solver, whichever set asks first, and an old file means 10x800.
    assert [v["accepted"] for v in demos.read_verdicts([new, old])] == [True, False]
    assert (new / "demo_verdict.json").exists() and not (old / "demo_verdict.json").exists()
    assert [v["accepted"] for v in demos.read_verdicts([new, old], "10x800")] == [False, True]
    v = json.loads((old / "demo_verdict.json").read_text())
    v.pop("solver")
    (old / "demo_verdict.json").write_text(json.dumps(v))
    assert [v["accepted"] for v in demos.read_verdicts([new, old])] == [True, False]
    assert [v["accepted"] for v in demos.read_verdicts([new, old], "10x800")] == [False, True]


def test_another_limits_file_changes_what_a_demonstration_gets_and_nothing_else(tmp_path):
    data = {"format": "physgraspbench-limits", "format_version": "1.0", "version": "20270105_b4", "date": "2027-01-05",
            "source": "b4", "pilot": False, "scoring_rule": "nominal",
            "entries": [{"species": "tofu", "grade": g, "status": "provisional", "flim_n": v, "fsafe_n": None,
                         "tested_range_n": [0.0, 5.0], "n_specimens": 25, "jig": {"name": "test"},
                         "source_records_sha256": ["b" * 64]} for g, v in (("G1", 1.0), ("G2", 2.0), ("G3", 3.5))]}
    path = tmp_path / "limits_20270105_b4.json"
    path.write_text(json.dumps(data))
    seed = used(1, grade=1)[0]
    given = run_episode.given_limit(path, "pgt3_full", "tofu_g2")
    d = run_episode.demo_limit(given, run_episode.grade_limit(path, "tofu_g2"), seed)
    u = n21_rows.demo_limit_fraction(seed)
    assert d["limit_n"] == [u * 1.0, u * 2.0, u * 3.5] and d["grade_limit_n"] == u * 2.0
    assert d["true_limits_n"] == [1.0, 2.0, 3.5] and d["limits_version"] == "20270105_b4"


def test_the_grip_eases_on_the_way_down_to_the_plate():
    """Every grade alike, from the start of the descent; the hold before it, which is scored, is not touched."""
    assert tasks.alike_grades("PG-T3") == ((1, 2),)
    for grade in range(3):
        p = expert()
        p.ease_at_s = 7.0
        w, f, forces = 0.048, 0.0, []
        for k in range(180):
            cmd = p.act(obs(3.0 + k / 30, w, f, FULL, grade)).jaw_width_m
            w += min(max(cmd - w, -1 / 300), 1 / 300)
            f = max(0.0, (WIDTH - w) * STIFFNESS[grade])
            forces.append(f)
        target = p.grip_target_n(FULL, grade)
        assert forces[119] == pytest.approx(target, rel=0.05)                       # t = 6.97 s
        assert forces[150] < 0.9 * target and forces[179] >= 0.74 * target          # one second later, and at the opening


def test_grades_that_feel_the_same_need_a_force_that_passes_in_both():
    with pytest.raises(ValueError, match="no force passes"):
        expert().grip_target_n([0.8, 1.6, 2.9], 1)
