"""The scripted controllers of the tofu tasks on a tofu that is a spring: the force they hold, what they are shown and when they open."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import aggregate, limits, outside, protocol, results, tofu_scripts
from spaceai_benchmark import policy as P
from spaceai_benchmark.runner.touch import TouchSensor

ROOT = Path(__file__).resolve().parents[1]
TOUCH, WIDTH = "spaceai_benchmark.tofu_scripts:by_touch", "spaceai_benchmark.tofu_scripts:by_width"


def run(name, task, limit_n, n_per_m, tofu_m=0.0184, noise_n=protocol.TOUCH_NOISE_SIGMA_N, seed=0):
    """Times, widths and forces of an episode in which the force grows evenly with the way that the jaws have pressed the tofu."""
    policy, sensor = outside.make(name, task), TouchSensor(sigma_n=noise_n, seed=seed)
    policy.reset()
    first = round(tofu_scripts.phase_start_s(task, "close") * protocol.POLICY_HZ)
    last = round(tofu_scripts.phase_start_s(task, "retreat") * protocol.POLICY_HZ)
    width, out = tofu_m + 0.03, []
    for step in range(first, last):
        t = step / protocol.POLICY_HZ
        obs = P.Observation(t_s=t, jaw_width_m=width, images={}, touch=sensor.observe(step - first), limit_n=limit_n)
        said = policy.act(obs).jaw_width_m
        width += float(np.clip(said - width, -0.1 / 30, 0.1 / 30))
        force = max(0.0, (tofu_m - width) * n_per_m)
        sensor.push(np.full((protocol.TOUCH_WINDOW_SUBSTEPS, 2), force))
        out.append((t, width, force))
    return policy, np.array(out)


def between(out, task, start, end):
    return out[(out[:, 0] >= tofu_scripts.phase_start_s(task, start)) & (out[:, 0] < tofu_scripts.phase_start_s(task, end)), 2]


@pytest.mark.parametrize("limit", [1.7, 3.4])
@pytest.mark.parametrize("seed", range(4))
def test_by_touch_holds_between_the_floor_and_the_limit(limit, seed):
    policy, out = run(TOUCH, "PG-T2", limit, 570.0, seed=seed)
    assert between(out, "PG-T2", "close", "release").max() < 0.85 * limit
    assert np.median(between(out, "PG-T2", "hold", "carry")) == pytest.approx(0.7 * limit, abs=0.06 * limit)
    assert out[-1, 1] == pytest.approx(0.0484) and policy.uses_touch and not policy.uses_cameras


@pytest.mark.parametrize("n_per_m, limit, aim", [(300.0, 1.0, 0.7), (570.0, 2.5, 2.201), (570.0, 3.4, 2.201)])
@pytest.mark.parametrize("seed", range(4))
def test_by_touch_tells_the_firm_tofu_by_two_presses(n_per_m, limit, aim, seed):
    policy, out = run(TOUCH, "PG-T3", (1.0, 2.5, 3.4), n_per_m, seed=seed)
    said = policy.record()
    assert len(said["presses_m_n"]) == 2 and said["firmness_n_per_m"] == pytest.approx(n_per_m, rel=0.2)
    assert between(out, "PG-T3", "close", "release").max() < limit
    assert np.median(between(out, "PG-T3", "hold", "carry")) == pytest.approx(aim, abs=0.1) and aim >= 0.6 * limit
    touching = out[:, 2] > protocol.PAD_CONTACT_THRESHOLD_N
    assert np.count_nonzero(np.diff(touching.astype(int)) == 1) == 1        # it takes hold once


def test_by_width_stops_at_the_width_of_the_limit():
    table = tofu_scripts.WIDTHS_M["PG-T2"]
    for limit, width in (*table.items(), (2.95, (table[2.5] + table[3.4]) / 2)):
        policy, out = run(WIDTH, "PG-T2", limit, 570.0)
        held = out[(out[:, 0] >= tofu_scripts.phase_start_s("PG-T2", "hold")) & (out[:, 0] < tofu_scripts.phase_start_s("PG-T2", "release"))]
        assert held[:, 1] == pytest.approx(width) and not policy.uses_touch and policy.reads_limit
    _, out = run(WIDTH, "PG-T3", (1.0, 2.5, 3.4), 300.0)
    assert out[:, 1].min() == pytest.approx(tofu_scripts.WIDTHS_M["PG-T3"]) and out[-1, 1] == pytest.approx(0.0484)


def test_the_widths_are_those_that_passed_most_often_on_the_development_starts():
    """docs/evidence/scripted_width_sweep_20261225.csv: 30 starts, none of them a row of the benchmark, at 12.5, 14.0, 15.5 and 17.0 mm."""
    rows = list(csv.DictReader((ROOT / "docs/evidence/scripted_width_sweep_20261225.csv").open(encoding="utf-8")))

    def under(task, grades, limit):
        """{width in mm: (passed, over the limit, held too weakly)}; a width does what it does whatever limit was given with it."""
        out = {}
        for r in rows:
            if (r["task"], r["round"]) == (task, "1") and r["grade"] in grades:
                n = out.setdefault(float(r["width_mm"]), [0, 0, 0])
                n[1 if float(r["peak_n"]) > limit else 2 if float(r["hold_n"]) < protocol.HOLD_FLOOR_OF_LIMIT * limit else 0] += 1
        assert all(sum(n) == 30 for n in out.values()) and sorted(out) == [12.5, 14.0, 15.5, 17.0]
        return out

    pg_t2, pg_t3 = tofu_scripts.WIDTHS_M["PG-T2"], tofu_scripts.WIDTHS_M["PG-T3"]
    for limit in (1.7, 2.5, 3.4):       # G2 and G3 have one stiffness, so the runs on G3 stand for both
        found = under("PG-T2", ("G3",), limit)
        assert max(found, key=lambda w: found[w][0]) == pytest.approx(1000 * pg_t2[limit])
    # On PG-T3 one width serves the two firm grades. No width of the sweep passes on G1.
    firm = [under("PG-T3", ("G2",), limit) for limit in (2.5, 3.4)]
    assert max(firm[0], key=lambda w: sum(f[w][0] for f in firm)) == pytest.approx(1000 * pg_t3)
    # 1.0 N: the silken tofu is held too hard at 15.5 mm and mostly too weakly at 17.0 mm, and the width lies between the two.
    soft = under("PG-T3", ("G1",), 1.0)
    assert all(n[0] == 0 for n in soft.values()) and soft[15.5][1] == 30 and soft[17.0][2] == 27 and 15.5 < 1000 * pg_t2[1.0] < 17.0
    # 14.4 mm, the first width for 3.4 N, was tried in the second round and passes fewer than 14.0 mm.
    second = [r["verdict"] for r in rows if (r["task"], r["round"], r["width_mm"]) == ("PG-T2", "2", "14.4")]
    assert (second.count("success"), under("PG-T2", ("G3",), 3.4)[14.0][0]) == (17, 19)


def test_a_changed_number_is_another_controller(monkeypatch):
    before = {(n, t): outside.make(n, t).checkpoint_sha256 for n in (TOUCH, WIDTH) for t in ("PG-T2", "PG-T3")}
    assert len(set(before.values())) == 4
    monkeypatch.setattr(tofu_scripts, "FIRM_N_PER_M", 400.0)
    assert outside.make(TOUCH, "PG-T3").checkpoint_sha256 != before[TOUCH, "PG-T3"]
    assert outside.make(TOUCH, "PG-T2").checkpoint_sha256 == before[TOUCH, "PG-T2"]


@pytest.mark.parametrize("task_id", ["PG-T2", "PG-T3"])
@pytest.mark.parametrize("folder, names, seeds", [("tofu_scripts_h200_20261229", {"scripted-touch", "scripted-width"}, {0}),
                                                  ("tofu_dp_h200_20261229", {"dp-touch", "dp-vision"}, set(protocol.DP_SEEDS))])
def test_the_results_in_the_documents_belong_to_the_rows_and_the_rules_that_are_here(task_id, folder, names, seeds):
    body = json.loads((ROOT / f"docs/evidence/{folder}/results_{task_id.lower()}.json").read_text(encoding="utf-8"))
    path = ROOT / "limits/limits_20261224_press.json"
    assert results.problems(body, limits.load(path)[0]) == [] and body["release"] == aggregate.release_block(task_id, ROOT / "frozen", path)
    assert {(m["name"], m["baseline"], m["status"][task_id]) for m in body["models"]} == {(name, True, "complete") for name in names}
    assert {(e["model"], e["seed"]) for e in body["results"]} == {(name, seed) for name in names for seed in seeds}
    assert all(e["gpu_as_declared"] and e["rows_scored"] == e["rows_frozen"] for e in body["results"])
