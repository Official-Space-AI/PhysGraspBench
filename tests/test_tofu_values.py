"""CPU tests of the two tools that put new tofu values in place: tools/set_tofu_values.py and tools/tofu_demo_bundle.py."""

import importlib.util
import json
from pathlib import Path

import pytest

from spaceai_benchmark import limits, protocol, tasks
from spaceai_benchmark.runner import demos, n21_rows

REPO = Path(__file__).parents[1]
TOFU = REPO / "limits/limits_20261224_press.json"


def tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_new_limits_file_is_the_old_one_with_other_numbers():
    old = json.loads(TOFU.read_text())
    new = tool("set_tofu_values").limits_file(old, (1.6, 3.0, 5.5), "20261225_benchmark", "a note")
    assert limits.validate(new, "limits_20261225_benchmark.json") == []
    assert [limits.scoring_limit(e) for e in new["entries"]] == [1.6, 3.0, 5.5]
    assert [{**e, "flim_n": None} for e in new["entries"]] == [{**e, "flim_n": None} for e in old["entries"]]
    with pytest.raises(ValueError):
        tool("set_tofu_values").limits_file(old, (1.6, 3.0, -5.5), "20261225_benchmark", "a note")


def test_limits_that_one_force_passes_are_seen():
    one = tool("set_tofu_values").one_force_passes
    assert not one((1.0, 2.5, 3.4), protocol.HOLD_FLOOR_OF_LIMIT)
    assert one((2.1, 2.5, 3.4), protocol.HOLD_FLOOR_OF_LIMIT) and one((1.8, 2.0, 3.0), protocol.HOLD_FLOOR_OF_LIMIT)    # 0.6 x 3.0 is 1.8 itself


def test_the_declaration_takes_the_new_stiffness():
    text = (REPO / "src/spaceai_benchmark/tasks.py").read_text()
    new = tool("set_tofu_values").declare(text, (10, 11.5, 14), 'by "the benchmark"')
    space = {"__name__": tasks.__name__, "__package__": tasks.__package__}
    exec(compile(new, "tasks.py", "exec"), space)
    assert [o.card.E_pa for o in space["TOFU"]] == [10000.0, 11500.0, 14000.0]
    assert {o.card.E_status for o in space["TOFU"]} == {'by "the benchmark"'}
    assert sum(a != b for a, b in zip(text.splitlines(), new.splitlines())) == 4


@pytest.mark.parametrize("task, count", (("PG-T2", protocol.DEMO_COUNT_PG_T2), ("PG-T3", 3 * protocol.DEMO_COUNT_PG_T3_PER_GRADE)))
def test_the_planned_seeds_make_the_kept_set(task, count):
    """When the planned seeds run and those named here are turned down, the next plan completes the set the real rule keeps."""
    needed = tool("tofu_demo_bundle").needed
    first = needed(task, set())
    assert len(first) == count and first == sorted(first)
    down = set(first[3:40:9])
    second = needed(task, down)
    assert len(second) == count and not down & set(second) and set(first) - down <= set(second)
    ran = sorted(set(first) | set(second))
    verdicts = [{"seed": s, "run": f"demo-{s:05d}", "accepted": s not in down} for s in ran]
    k = demos.kept_by_limit(verdicts) if task == "PG-T2" else demos.kept_by_grade(verdicts)
    assert k["complete"] and k["kept"] == [f"demo-{s:05d}" for s in second]
    assert all(s < protocol.EVAL_SEED_MIN for s in ran) and (task == "PG-T2" or all(map(n21_rows.demo_seed_used, ran)))


def test_the_bundle_tool_takes_the_seeds_after_its_options(monkeypatch, tmp_path):
    b, got = tool("tofu_demo_bundle"), []
    monkeypatch.setattr(b, "run", lambda a: got.append((a.task, a.seeds)) or 0)
    assert b.main(["run", "--task", "PG-T3", "--out", str(tmp_path), "--limits", "x.json", "--mesh", "m.npz", "--seeds", "5001", "5002"]) == 0
    assert got == [("PG-T3", [5001, 5002])]


def test_a_card_that_goes_away_costs_no_seed(monkeypatch, tmp_path):
    """An error of one run turns its seed down. One that ended every run left is the card's: those seeds stay to be made."""
    pytest.importorskip("warp")
    pytest.importorskip("newton")
    from spaceai_benchmark.runner import run_episode, together

    b, card, own = tool("tofu_demo_bundle"), RuntimeError("CUDA error 700"), ValueError("this run")
    monkeypatch.setattr(b, "settle_all", lambda *a: [])
    monkeypatch.setattr(run_episode, "prepare", lambda args: (Path(args[-1]).mkdir(), None, None, None))
    monkeypatch.setattr(together, "run_together", lambda jobs, logs: [{}, own, card, card])
    monkeypatch.setattr(demos, "accept_cached", lambda *a: None)
    assert b.main(["run", "--task", "PG-T2", "--out", str(tmp_path), "--limits", "x.json", "--mesh", "m.npz", "--seeds", "1", "2", "3", "4"]) == 1
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == ["demo-00001", "demo-00002"]
    assert "this run" in (tmp_path / "runs/demo-00002/FAILED").read_text()
