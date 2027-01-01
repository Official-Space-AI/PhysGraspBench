"""Which policies can be told apart: the exact test on starts, and what is said of each beside the one above it."""

import copy
from pathlib import Path

import pytest

from spaceai_benchmark import compare, results, stats

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence"
T2, T3 = ([EVIDENCE / f"tofu_{who}_h200_20261229/results_pg-t{n}.json" for who in ("dp", "scripts")] for n in (2, 3))


def read(*files):
    return [results.load(f) for f in files]


@pytest.mark.parametrize("b, c", [(0, 0), (0, 5), (0, 6), (4, 11), (9, 6), (30, 12)])
def test_with_one_row_a_start_it_is_mcnemars_test(b, c):
    assert stats.paired_sign_p([1] * b + [-1] * c + [0] * 7) == pytest.approx(stats.mcnemar_exact(b, c))


def test_starts_of_unlike_weight_by_hand():
    # 3, 1 and 1 to one side: of the eight ways to lay them two reach 5. With 3 against 1 and 1 the sum is 1, and all eight do.
    assert stats.paired_sign_p([3, 1, 1]) == pytest.approx(2 / 8)
    assert stats.paired_sign_p([3, -1, -1]) == pytest.approx(1.0)


def test_five_starts_of_50_are_never_enough_and_fifteen_always():
    p = {d: [stats.mcnemar_exact((m + d) // 2, (m - d) // 2) for m in range(d, 51, 2)] for d in (5, 6, 14, 15)}
    assert min(p[5]) > compare.LEVEL >= min(p[6]) and max(p[14]) > compare.LEVEL >= max(p[15])


@pytest.mark.parametrize("files", [T2, T3], ids=["PG-T2", "PG-T3"])
def test_the_scores_it_compares_are_those_of_the_files(files):
    bodies = read(*files)
    found, short = compare.runs_of(bodies)
    assert short == []
    said = [(s["task"], s["model"], s["score"]) for body in bodies for s in body["task_score"] if s["score"] is not None]
    assert said and all(found[t][m]["score"] == pytest.approx(score) for t, m, score in said)


def test_each_policy_is_held_against_the_one_above_it():
    said = compare.lines(read(*T2))
    assert said[0] == "PG-T1, from the highest score down:" and said[5:7] == ["PG-T2, from the highest score down:", "  1.000 scripted-touch"]
    assert [line.split()[1].rstrip(":") for line in said[7:10]] == ["dp-touch", "dp-vision", "scripted-width"]
    assert [": told apart" in line for line in said[7:10]] == [True, True, True]
    assert [line.split(" from ")[-1] for line in said[7:10]] == ["3 pairs of runs", "9 pairs of runs", "3 pairs of runs"]
    assert said[10:] == [compare.CHECKPOINTS_ONLY]


def test_seven_starts_that_one_seed_of_three_misses_do_not_tell_two_policies_apart():
    # Averaged over the seeds, 7 starts lie to one side and none to the other, p 2/128; two of the three runs are the same as the other policy's.
    starts = [f"s{i}" for i in range(64)]
    other = {"passed": [[dict.fromkeys(starts, True)]]}
    ours = {"passed": [[{s: k > 0 or i >= 7 for i, s in enumerate(starts)}] for k in range(3)]}
    assert stats.paired_sign_p([1] * 7) == pytest.approx(2 / 128)
    assert compare.pair(ours, other) == {"runs": 3, "p": 1.0}


def test_the_p_of_several_runs_is_twice_the_middle_one():
    starts = [f"s{i}" for i in range(64)]
    other = {"passed": [[dict.fromkeys(starts, True)]]}
    ours = {"passed": [[{s: i >= n for i, s in enumerate(starts)}] for n in (6, 7, 8)]}
    assert compare.pair(ours, other)["p"] == pytest.approx(2 * 2 / 128)


def test_a_policy_run_twice_is_not_told_apart_from_itself():
    said = compare.lines(read(T3[1], T3[1]))
    assert [line.split(":")[0].strip() for line in said[1:5]] == [
        "1.000 scripted-touch", "1.000 scripted-touch, file 2", "0.000 scripted-width", "0.000 scripted-width, file 2"]
    assert ["CANNOT be told apart" in line for line in said[2:5]] == [True, False, True]


def other_gpu(body, name="NVIDIA GeForce RTX 5090"):
    body = copy.deepcopy(body)
    for e in body["results"]:
        e["gpu"] = name
    return body


def test_a_table_of_two_types_of_gpu_says_who_was_not_compared():
    learned, scripted = read(*T3)
    said = compare.lines([learned, other_gpu(scripted)])
    assert said[0] == "PG-T3, on NVIDIA GeForce RTX 5090, from the highest score down:" and said[3].startswith("PG-T3, on NVIDIA H200")
    assert [line.split()[1].rstrip(":") for line in said[1:3] + said[4:6]] == ["scripted-touch", "scripted-width", "dp-touch", "dp-vision"]
    assert ": told apart" in said[2] and ":" not in said[4] and ": told apart" in said[5]


def test_two_types_of_gpu_whose_scores_alternate_are_two_lists():
    """In one list each would stand between two of the other type, and no pair be compared that could be."""
    ours, = read(T3[1])
    theirs = other_gpu(ours)
    said = compare.lines([ours, theirs])
    assert [": told apart" in line for line in said[:6]] == [False, False, True] * 2 and "NOT COMPARED" not in "".join(said)
    theirs["task_score"] = [t for t in theirs["task_score"] if t["model"] == "scripted-width"]
    assert "NOT COMPARED, the only one on this type of GPU" in "".join(compare.lines([ours, theirs]))


def test_a_policy_that_failed_by_itself_in_every_row_is_named_and_has_no_type_of_gpu():
    bodies = copy.deepcopy(read(T3[1], T3[0]))
    for e in bodies[0]["results"]:
        if e["model"] == "scripted-width":
            e.update(gpu=None, rollout_signatures=[], starts={s: [0, n] for s, (_, n) in e["starts"].items()})
    said = compare.lines(bodies)
    assert "PG-T3, scripted-width: left out, the policy itself failed in every row" in said
    assert "None" not in "".join(said) and "NOT COMPARED" not in "".join(said) and len(said) == 6
    assert compare.lines(bodies[:1]) == ["PG-T3, scripted-width: left out, the policy itself failed in every row",
                                         "No two policies are left to compare."]
    bodies[0]["task_score"] = [t for t in bodies[0]["task_score"] if t["model"] == "scripted-width"]
    assert compare.lines(bodies[:1]) == []


@pytest.mark.parametrize("key", ["rollout_signatures", "scoring_signature"])
def test_a_run_by_other_rules_is_not_compared(key):
    ours, mine = read(T3[1], T3[1])
    for e in mine["results"]:
        e[key] = ["0" * 64] if key == "rollout_signatures" else "0" * 64
    assert "NOT COMPARED with the one above, run or scored by other rules" in "".join(compare.lines([ours, mine]))


def test_results_on_other_frozen_rows_are_not_compared_though_the_rows_have_the_same_names():
    ours, mine = read(T3[1], T3[1])
    mine["release"]["frozen_sets"] = {"PG-T3": "0" * 64}
    said = [line for line in compare.lines([ours, mine]) if "NOT COMPARED" in line]
    assert said and all(line.endswith("other starts") for line in said)


def test_a_file_whose_release_names_no_rollout_signature_is_read():
    """So is a file in which the policy itself failed in every row: it holds no record, and so no signature to look up."""
    ours, mine = read(T3[1], T3[1])
    mine["release"]["rollout_signatures"] = None
    for e in mine["results"]:
        e.update(rollout_signatures=[], gpu=None)
    assert any("left out, the policy itself failed in every row" in line for line in compare.lines([ours, mine]))


def test_a_policy_with_rows_missing_is_named_and_left_out():
    learned, scripted = read(*T3)
    next(e for e in learned["results"] if (e["model"], e["seed"], e["task"], e["cell"]) == ("dp-vision", 1, "PG-T3", "train"))["rows_scored"] = 149
    said = compare.lines([learned, scripted])
    assert "PG-T3, dp-vision: left out, rows are missing" in said and not any(" dp-vision" in line for line in said if line.startswith("  "))
    # The file of PG-T3 names PG-T1 for cells that are in no score of it: nothing is missing there.
    assert not any("PG-T1" in line for line in said)


def test_policies_that_are_told_the_way_of_the_arm_stand_apart():
    learned, told = read(*T3)
    for card in told["models"]:
        card["track"] = "privileged"
    said = compare.lines([learned, told])
    assert [line.split(":")[0].strip() for line in said[:6]] == [
        "PG-T3, from the highest score down", "0.407 dp-touch", "0.007 dp-vision",
        "PG-T3, told the way of the arm, from the highest score down", "1.000 scripted-touch", "0.000 scripted-width"]
