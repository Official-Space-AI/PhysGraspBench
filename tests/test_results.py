"""The results file and its model cards: statuses, recomputed numbers and refusals."""

import copy
import json
import math

import numpy as np
import pytest

from spaceai_benchmark import protocol, results, signature, stats, tasks

from test_limits import b3, entry

SIG_T2 = "2" * 64
SIG_T3 = "3" * 64


def _b6(task_id, **change):
    """The released demonstrations of a task, as one entry of a card's `demos.sets`."""
    seeds = {t: [lo, hi] for t, lo, hi in protocol.DEMO_SEEDS}
    return {"task": task_id, "count": 400, "generator_sha256": "d" * 64, "seed_band": seeds[task_id], **change}


def _card(name, track="standard", learned=False, n_seeds=None, touch=False):
    n = n_seeds if n_seeds is not None else (len(protocol.DP_SEEDS) if learned else 1)
    return {
        "name": name,
        "baseline": name in results.BASELINES,
        "base": "Diffusion Policy, CNN, 96 x 96 input" if learned else "scripted two-speed close",
        "pretrained_weights": [] if learned else None,
        "code": {"repo": "Official-Space-AI/spaceai-benchmark", "commit": "a" * 40},
        "inputs": {"cameras": ["rgb.front", "rgb.wrist"] if learned else [],
                   "image_hw": [protocol.IMAGE_HEIGHT, protocol.IMAGE_WIDTH] if learned else None,
                   "state": ["robot.gripper_width_m", "sim_time_s"], "touch": touch, "limit": learned},
        "actions": results.ACTIONS,
        "chunk": {"predict": 16, "execute": 8} if learned else {"predict": 1, "execute": 1},
        "recipe": {"lr": 1e-4, "batch": 64, "steps": 100000, "gpu": "B300", "wall_hours": 6.0} if learned else None,
        "demos": {"sets": [_b6("PG-T2")], "additional_data": []} if learned else None,
        "seeds": [{"seed": s, "checkpoint_sha256": signature.signature({"model": name, "seed": s})} for s in range(n)],
        "seeds_trained": n if learned else None,
        "checkpoint_selection": "last checkpoint, fixed before the evaluation" if learned else None,
        "track": track,
        "eval_image_digest": None,
        "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256,
        "inference_latency_ms": {"median_ms": 12.0, "p95_ms": 20.0, "gpu": "B300"} if learned else None,
    }


def _verdicts(task_id, cell_name, n=None, k=None, non_finite=0, refused=0, failure=None):
    rows = results._rows_frozen(task_id, cell_name)
    n = rows if n is None else n
    k = n // 2 if k is None else k
    source = tasks.task(task_id)
    c = next(c for c in source.cells if c.name == cell_name)
    sig = SIG_T3 if (c.rows_from or (task_id,))[0] == "PG-T3" else SIG_T2
    cell = results._cell(*c.rows_from)[1] if c.rows_from else c
    starts = getattr(cell, "start_settings", None) or rows
    grades = [results._species_grade(card)[1] for card, _ in cell.per_object] if task_id == "PG-T3" else ()
    out = []
    for i in range(n):
        v = {"row_id": f"r{i:03d}", "start_setting_id": f"s{i % starts:03d}", "success": i < k, "non_finite": k <= i < k + non_finite,
             "rollout_signature": sig, "record_sha256": f"{i:064x}", "gpu": protocol.DECLARED_GPU}
        if failure and i >= k + non_finite:
            v["failure"] = failure
        if grades:                                                  # the rows of one grade, then those of the next
            v["grade"] = grades[i // starts]
        out.append(v)
    out += [{"row_id": f"x{i:03d}", "refused": "format"} for i in range(refused)]
    return out


def _entries(card, task_ids, lim, **kw):
    out = []
    for s in card["seeds"]:
        for task_id in task_ids:
            for c in tasks.task(task_id).cells:
                out.append(results.cell_result(card, s["seed"], task_id, c.name, {"id": "pgb-x", "version": "0"},
                                               _verdicts(task_id, c.name, **kw), lim, "5" * 64))
    return out


def _release(lim):
    return {"frozen_sets": {t: "f" * 64 for t in ("PG-T2", "PG-T3")}, "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256,
            "limits": {"version": lim["version"], "sha256": "e" * 64, "pilot": lim["pilot"]},
            "rollout_signatures": {"PG-T2": {"tofu_g1": SIG_T2, "tofu_g2": SIG_T2, "tofu_g3": SIG_T2},
                                   "PG-T3": {"tofu_g1": SIG_T3, "tofu_g2": SIG_T3, "tofu_g3": SIG_T3}}}


@pytest.fixture
def full():
    lim = b3()
    cards = [_card("scripted-width"), _card("scripted-touch", track="touch", touch=True),
             _card("dp-vision", learned=True), _card("dp-touch", track="touch", learned=True, touch=True)]
    entries = []
    for c in cards:
        entries += _entries(c, results.BASELINE_TASKS[c["name"]], lim)
    return lim, cards, entries


def test_cards_of_the_baselines_are_valid(full):
    _, cards, _ = full
    for c in cards:
        assert results.card_problems(c) == []


@pytest.mark.parametrize("change,expect", [
    (lambda c: c["inputs"].update(cameras=["rgb.top"]), "unknown cameras"),
    (lambda c: c["inputs"].update(state=["object.centroid"]), "may not read"),
    (lambda c: c["inputs"].update(touch=True), "touch or privileged track"),
    (lambda c: c.update(scoring_config_hash="0" * 64), "scoring configuration"),
    (lambda c: c.update(chunk={"predict": 4, "execute": 8}), "chunk"),
    (lambda c: c["seeds"].append(dict(c["seeds"][0])), "once"),
    (lambda c: c.update(eval_image_digest="latest"), "eval_image_digest"),
    (lambda c: c.update(demos=None), "demos"),
    (lambda c: c.pop("track"), "missing track"),
    (lambda c: c.pop("baseline"), "missing baseline"),
    (lambda c: c.update(baseline=None), "baseline must be true"),
    (lambda c: c.update(baseline=False), "dp-vision is the name of a baseline"),
    (lambda c: c.update(name="our-new-policy"), "must be named scripted-width or"),
    (lambda c: c["code"].update(repo="someone/else"), "must name code of"),
    (lambda c: c.update(seeds_trained=None), "seeds_trained must count"),
    (lambda c: c.update(seeds_trained=2), "seeds_trained must count"),
    (lambda c: c.update(seeds_trained=True), "seeds_trained must count"),
    (lambda c: c.update(recipe=None, demos=None), "has no seeds_trained"),
    (lambda c: c["inference_latency_ms"].pop("gpu"), "inference_latency_ms must hold"),
    (lambda c: c["inference_latency_ms"].update(one_at_a_time=None), "inference_latency_ms must hold"),
    (lambda c: c["inference_latency_ms"].update(one_at_a_time={"median_ms": 9.0, "gpu": "B300"}), "inference_latency_ms must hold"),
    (lambda c: c["inference_latency_ms"].update(one_at_a_time=dict(c["inference_latency_ms"], one_at_a_time={})), "must hold"),
])
def test_card_problems(change, expect):
    card = _card("dp-vision", learned=True)
    change(card)
    assert any(expect in p for p in results.card_problems(card))


def test_card_against_its_run_manifest():
    card = _card("dp-vision", learned=True)
    m = {"policy": "DP", "code_commit": "a" * 40, "checkpoint_sha256": card["seeds"][1]["checkpoint_sha256"],
         "inputs": ["sim_time_s", "robot.gripper_width_m", "rgb.front", "rgb.wrist", "limit_n"], "reads_limit": True,
         "track": "standard", "normalization": None, "seed": 1, "chunk": {"predict": 16, "execute": 8}}
    assert results.card_vs_manifest(card, m) == []
    bad = dict(m, chunk={"predict": 16, "execute": 1}, inputs=m["inputs"][:3], reads_limit=False)
    found = results.card_vs_manifest(card, bad)
    assert any("chunk" in p for p in found) and any("limit input" in p for p in found)
    assert any("rgb.wrist" in p for p in found)
    # A baseline must have run at the commit its card names; what a submitted model calls its code is its own.
    other = dict(m, code_commit="b" * 40)
    assert results.card_vs_manifest(card, other) == [f"the baseline ran at commit {'b' * 40}, the card says {'a' * 40}"]
    assert results.card_vs_manifest(dict(card, name="outside-policy", baseline=False), other) == []


def test_non_headline_models():
    assert results.card_non_headline(_card("fixed-width")) == []
    assert results.card_non_headline(_card("oracle", track="privileged"))
    assert results.card_non_headline(_card("dp-vision", learned=True, n_seeds=1))
    other = _card("dp-vision", learned=True)
    other["demos"]["additional_data"] = ["physgraspgen dataset 1.0.0"]
    assert "beyond the released" in results.card_non_headline(other)[0]


def test_cell_result_counts_non_finite_rows_as_failures():
    lim = b3()
    card = _card("fixed-width")
    e = results.cell_result(card, 0, "PG-T2", "train", {"id": "pgb-t2-v1", "version": "0"},
                            _verdicts("PG-T2", "train", k=60, non_finite=0), lim, "5" * 64)
    assert (e["rows_scored"], e["successes"], e["status"]) == (120, 60, "complete")
    assert e["interval"] == list(stats.wilson(60, 120))
    v = _verdicts("PG-T2", "train", n=118, k=60, refused=2)
    v[0]["non_finite"] = True  # a success that went non-finite is a failure
    e = results.cell_result(card, 0, "PG-T2", "train", {"id": "pgb-t2-v1", "version": "0"}, v, lim, "5" * 64)
    assert (e["successes"], e["non_finite_rows"], e["status"]) == (59, 1, "partial")
    assert [r["refused"] for r in e["refused"]] == ["format", "format"]


def test_a_row_the_policy_failed_stays_in_the_denominator_without_a_record():
    lim, card = b3(), _card("fixed-width")
    ran = _verdicts("PG-T2", "train", n=118, k=60, failure="dropped")
    v = ran + [{"row_id": f"r{i:03d}", "policy_failed": True} for i in (118, 119)]
    e, short = (results.cell_result(card, 0, "PG-T2", "train", {"id": "pgb-t2-v1", "version": "0"}, x, lim, "5" * 64)
                for x in (v, ran))
    assert (e["rows_scored"], e["successes"], e["rate"], e["status"]) == (120, 60, 0.5, "complete")
    assert e["failures"] == {"dropped": 58, "policy_error": 2} and e["non_finite_rows"] == 0
    assert (short["rows_scored"], short["status"]) == (118, "partial")   # rows a machine stopped are missing, not failed
    assert e["rollout_signatures"] == short["rollout_signatures"] and e["records_sha256"] == short["records_sha256"]


def test_a_force_scored_cell_without_a_scored_limit_is_not_headline():
    lim = b3()
    lim["entries"][0] = entry("G1", status="Qualified", flim=None, rng=(0.0, 1.2))
    card = _card("fixed-width")
    e = results.cell_result(card, 0, "PG-T2", "ga_p", {"id": "pgb-t2-v1", "version": "0"},
                            _verdicts("PG-T2", "ga_p"), lim, "5" * 64)
    assert e["limit_status"]["tofu_g1"]["role"] == "qualified" and not e["headline_cell"]
    assert e["status"] == "non-headline"
    # PG-T1 re-scores the same rows but does not score force, so its GA-P stays a headline cell.
    e1 = results.cell_result(card, 0, "PG-T1", "ga_p", {"id": "pgb-t1-v1", "version": "0"},
                             _verdicts("PG-T1", "ga_p"), lim, "5" * 64)
    assert e1["headline_cell"] and e1["status"] == "complete"


def test_a_full_file_is_complete_and_passes(full):
    lim, cards, entries = full
    data = results.build(_release(lim), cards, entries, "1.0.0")
    assert results.problems(data, lim) == []
    assert data["status"] == "complete"


def test_a_missing_seed_cell_makes_the_file_partial(full):
    lim, cards, entries = full
    dropped = [e for e in entries if not (e["model"] == "dp-touch" and e["seed"] == 2 and e["task"] == "PG-T3")]
    data = results.build(_release(lim), cards, dropped, "1.0.0")
    assert results.problems(data, lim) == []
    assert data["status"] == "partial"
    dp_touch = next(m for m in data["models"] if m["name"] == "dp-touch")
    assert dp_touch["status"] == {"PG-T1": "complete", "PG-T2": "complete", "PG-T3": "partial"}


@pytest.mark.parametrize("tamper,expect", [
    (lambda d: d["results"][0].update(rate=0.99), "rate"),
    (lambda d: d["results"][0].update(interval=[0.0, 1.0]), "Wilson"),
    (lambda d: d["results"][0].update(status="partial"), "status"),
    (lambda d: d["results"][0].update(rollout_signatures=["9" * 64]), "not in the release"),
    (lambda d: d["results"][0].update(rows_frozen=10), "rows_frozen"),
    (lambda d: d["models"][0].update(actions="where the arm goes"), "actions must be one of"),
    (lambda d: d["results"][0].update(checkpoint_sha256="0" * 64), "checkpoint"),
    (lambda d: d["results"].append(copy.deepcopy(d["results"][0])), "twice"),
    (lambda d: d["models"][0].update(status={"PG-T2": "partial"}), "status"),
    (lambda d: d.update(status="partial"), "status"),
    (lambda d: d.update(task_score="mean of cells"), "does not follow"),
    (lambda d: d["task_score"][0].update(score=0.99), "does not follow"),
    (lambda d: d["results"][0].update(starts={"s000": [0, 1]}), "starts must give"),
    (lambda d: d["results"][0].update(gpu=None), "gpu must name"),
    (lambda d: d["results"][0].update(gpu_as_declared=False), "gpu_as_declared does not follow"),
    (lambda d: d["results"][0].update(gpu="RTX 5090", gpu_as_declared=False), "those of one task in a file are from one type"),
    (lambda d: d["release"].update(scoring_config_hash="0" * 64), "scoring_config_hash"),
    (lambda d: d["release"].update(frozen_sets={}), "64 hex for every task"),
    (lambda d: d["release"].update(frozen_sets="f" * 64), "64 hex for every task"),
    (lambda d: d["release"]["frozen_sets"].pop("PG-T3"), "does not name the rows of PG-T3"),       # PG-T1 re-scores them too
])
def test_the_checker_recomputes_every_number(full, tamper, expect):
    lim, cards, entries = full
    data = results.build(_release(lim), cards, entries, "1.0.0")
    tamper(data)
    assert any(expect in p for p in results.problems(data, lim))


def test_a_result_names_its_type_of_gpu_and_another_type_is_marked_and_not_refused():
    lim, card = b3(), dict(_card("dp-touch", track="touch", learned=True, touch=True, n_seeds=1), name="theirs", baseline=False)
    entry = lambda v: results.cell_result(card, 0, "PG-T2", "train", {"id": "pgb-t2-v1", "version": "0"}, v, lim, "5" * 64)
    ours = entry(_verdicts("PG-T2", "train"))
    theirs = entry([{**v, "gpu": "NVIDIA GeForce RTX 5090"} for v in _verdicts("PG-T2", "train")])
    assert (ours["gpu"], ours["gpu_as_declared"]) == ("NVIDIA H200", True)
    assert (theirs["gpu"], theirs["gpu_as_declared"], theirs["status"]) == ("NVIDIA GeForce RTX 5090", False, ours["status"])
    told = [results.build(_release(lim), [card], [e], "1.0.0") for e in (ours, theirs)]
    assert [results.problems(d, lim) for d in told] == [[], []]
    assert results.gpu_notes(told[0]) == [] and results.gpu_notes(told[1])[0].startswith("PG-T2 ran on NVIDIA GeForce RTX 5090. ")


def test_rows_of_two_types_of_gpu_are_no_result_and_neither_is_a_record_that_does_not_say():
    lim, v = b3(), _verdicts("PG-T2", "train")
    entry = lambda v: results.cell_result(_card("fixed-width"), 0, "PG-T2", "train", {"id": "pgb-t2-v1", "version": "0"}, v, lim, "5" * 64)
    with pytest.raises(ValueError, match="rows from NVIDIA H200 and RTX 5090"):
        entry([{**v[0], "gpu": "RTX 5090"}, *v[1:]])
    with pytest.raises(ValueError, match="does not name the GPU"):
        entry([{**v[0], "gpu": None}, *v[1:]])
    e = entry([{"row_id": r["row_id"], "start_setting_id": r["start_setting_id"], "policy_failed": True} for r in v])
    assert (e["rows_scored"], e["successes"], e["gpu"], e["gpu_as_declared"]) == (120, 0, None, None)


def test_limit_status_is_checked_against_the_limits_file(full):
    lim, cards, entries = full
    data = results.build(_release(lim), cards, entries, "1.0.0")
    other = b3()
    other["pilot"] = False
    assert any("limit_status" in p for p in results.problems(data, other))


def test_failures_are_counted_by_class():
    lim = b3()
    card = _card("fixed-width")
    v = _verdicts("PG-T2", "train", k=100, non_finite=2, failure="over_limit_before_lift")
    v[-1]["failure"] = "dropped"
    v[-2].pop("failure")
    e = results.cell_result(card, 0, "PG-T2", "train", {"id": "pgb-t2-v1", "version": "0"}, v, lim, "5" * 64)
    assert e["failures"] == {"dropped": 1, "non_finite": 2, "over_limit_before_lift": 16, "unclassified": 1}
    assert sum(e["failures"].values()) == e["rows_scored"] - e["successes"]


@pytest.mark.parametrize("tamper,expect", [
    (lambda e: e["failures"].update(dropped=e["failures"].get("dropped", 0) + 1), "every failed row once"),
    (lambda e: e["failures"].update({"crushed": e["failures"].pop("unclassified")}), "not the task's"),
])
def test_the_checker_reads_the_failure_counts(full, tamper, expect):
    lim, cards, entries = full
    data = results.build(_release(lim), cards, entries, "1.0.0")
    e = next(e for e in data["results"] if e["task"] == "PG-T2")
    tamper(e)
    assert any(expect in p for p in results.problems(data, lim))


def test_failure_classes_name_each_class_once():
    for task_id in ("PG-T1", "PG-T2", "PG-T3"):
        named = results.failure_classes(task_id)
        assert len(named) == len(set(named)), task_id
    assert results.failure_classes("PG-T1")[-2:] == (results.NON_FINITE, results.UNCLASSIFIED)


# ----- Training seeds: the learned baselines need three, any other model one (eval_protocol section 10) -----


def _with_outside_model(full, n_seeds):
    lim, cards, entries = full
    card = _card("outside-policy", learned=True, n_seeds=n_seeds)
    return lim, card, cards + [card], entries + _entries(card, ("PG-T1", "PG-T2", "PG-T3"), lim)


def test_an_outside_model_counts_with_one_checkpoint(full):
    lim, card, cards, entries = _with_outside_model(full, 1)
    assert results.card_non_headline(card) == []
    data = results.build(_release(lim), cards, entries, "1.0.0")
    assert results.problems(data, lim) == []
    mine = [e for e in data["results"] if e["model"] == card["name"]]
    assert {e["status"] for e in mine if e["headline_cell"]} == {"complete"}
    stated = next(m for m in data["models"] if m["name"] == card["name"])
    assert stated["status"] == {"PG-T1": "complete", "PG-T2": "complete", "PG-T3": "complete"}


@pytest.mark.parametrize("name", ["dp-vision", "dp-touch"])
@pytest.mark.parametrize("seeds", [[0], [0, 1], [0, 1, 2, 3], [0, 1, 5]])
def test_a_learned_baseline_needs_the_protocols_seeds(name, seeds):
    lim = b3()
    touch = name == "dp-touch"
    card = _card(name, track="touch" if touch else "standard", learned=True, n_seeds=len(seeds), touch=touch)
    for s, seed in zip(card["seeds"], seeds):
        s["seed"] = seed
    assert results.card_problems(card) == []
    assert results.card_non_headline(card) == [f"training seeds {seeds}, the protocol trains [0, 1, 2]"]
    entries = _entries(card, ("PG-T2",), lim)
    assert {e["status"] for e in entries} == {"non-headline"}
    assert results.model_status(card, entries) == {"PG-T2": "non-headline"}


def test_every_seed_of_an_outside_model_is_reported(full):
    lim, card, cards, entries = _with_outside_model(full, 2)
    data = results.build(_release(lim), cards, entries, "1.0.0")
    assert results.problems(data, lim) == []
    train = [e for e in data["results"] if (e["model"], e["task"], e["cell"]) == (card["name"], "PG-T2", "train")]
    assert [(e["seed"], e["status"]) for e in train] == [(0, "complete"), (1, "complete")]
    # A seed on the card without its results holds the model back, so none of the listed seeds can be left out.
    only_one = [e for e in entries if not (e["model"] == card["name"] and e["seed"] == 1)]
    assert set(results.model_status(card, only_one).values()) == {"partial"}


def test_the_mark_makes_a_baseline_and_not_the_name(full):
    _, cards, entries = full
    # A submitted model that took a baseline's name is told so, and is not held to the seeds of the baselines.
    outside = dict(_card("dp-touch", track="touch", learned=True, n_seeds=1, touch=True), baseline=False)
    assert results.card_non_headline(outside) == []
    assert results.card_problems(outside) == ["dp-touch is the name of a baseline: another model needs its own"]
    # A baseline of ours under another name keeps the rule, and its card is refused.
    renamed = dict(_card("dp-vision", learned=True, n_seeds=1), name="dp-vision-2")
    assert results.card_non_headline(renamed) == ["training seeds [0], the protocol trains [0, 1, 2]"]
    assert any("must be named" in p for p in results.card_problems(renamed))
    # The file needs the baselines themselves, so a card without the mark does not stand in for one.
    assert results.file_status(cards, entries) == "complete"
    assert results.file_status([dict(c, baseline=c["name"] != "dp-touch") for c in cards], entries) == "partial"


def test_a_card_says_how_many_seeds_were_trained(full):
    lim, card, cards, entries = _with_outside_model(full, 1)
    card["seeds_trained"] = 5
    assert results.card_problems(card) == [] and results.card_non_headline(card) == []
    data = results.build(_release(lim), cards, entries, "1.0.0")
    assert results.problems(data, lim) == []
    stated = next(m for m in data["models"] if m["name"] == card["name"])
    assert (len(stated["seeds"]), stated["seeds_trained"]) == (1, 5)


# ----- Task score and the share of starts that pass in every row (eval_protocol section 10) -----


def _pg_t2_scores(card, passes, lim, refused=0, refused_cell="ga_p"):
    """The PG-T2 line of the score for {cell: successes}, the successes on the first rows of the cell."""
    entries = []
    for c in tasks.PG_T2.cells:
        v = _verdicts("PG-T2", c.name, k=passes.get(c.name, 0))
        if refused and c.name == refused_cell:
            v = v[:-refused] + [{"row_id": f"x{i}", "refused": "format"} for i in range(refused)]
        entries.append(results.cell_result(card, 0, "PG-T2", c.name, {"id": "pgb-t2-v1", "version": "0"}, v, lim, "5" * 64))
    return results.task_scores([card], entries)


def test_half_of_the_pg_t2_score_is_the_share_of_train_starts_that_pass_under_both_limits():
    assert [[name for name, _ in g] for g in results._start_groups("PG-T2")] == [["train", "train_half"], ["ga_p"]]
    card = _card("fixed-width")
    split, = _pg_t2_scores(card, {"train": 120, "train_half": 0, "ga_p": 60}, b3())
    both, = _pg_t2_scores(card, {"train": 60, "train_half": 60, "ga_p": 60}, b3())
    # The same rates of rows: a policy that passes one limit only has nothing for its Train starts.
    assert (split["score"], split["status"]) == ((0.0 + 1.0) / 2, "complete")
    assert (both["score"], both["status"]) == ((0.5 + 1.0) / 2, "complete")
    assert split["interval"][0] < 0.5 < split["interval"][1] and both["interval"][0] < 0.75 < both["interval"][1]
    assert [(p["passed"], p["starts"], p["rows_per_start"]) for p in split["starts_passed"]] == [(0, 120, 2)]
    passed, = both["starts_passed"]
    assert (passed["seed"], passed["passed"], passed["rate"], passed["interval"]) == (0, 60, 0.5, list(stats.wilson(60, 120)))


def test_a_pg_t2_policy_that_passes_every_row_has_the_whole_score():
    line, = _pg_t2_scores(_card("fixed-width"), {"train": 120, "train_half": 120, "ga_p": 60}, b3())
    assert (line["score"], line["interval"][1], line["starts_passed"][0]["passed"]) == (1.0, 1.0, 120)
    assert line["interval"][0] == pytest.approx(0.966, abs=1e-3)


@pytest.mark.parametrize("cell", ["train", "train_half"])
def test_a_start_without_its_other_row_leaves_pg_t2_without_a_score(cell):
    """Neither a failure nor left out: the score waits until the row is there, as for any missing row."""
    line, = _pg_t2_scores(_card("fixed-width"), {"train": 120, "train_half": 120, "ga_p": 60}, b3(), refused=1, refused_cell=cell)
    assert (line["score"], line["interval"], line["status"]) == (None, None, "partial")
    passed, = line["starts_passed"]
    assert (passed["passed"], passed["starts"], passed["starts_not_complete"]) == (119, 119, 1)


def _pg_t3_train(card, passes, lim, seed=0, refused=0):
    """The PG-T3 train result of a policy that passes the starts `passes` gives for each grade."""
    v = [{"row_id": f"{g}-{i:03d}", "start_setting_id": f"s{i:03d}", "grade": g, "success": i in passes[g], "non_finite": False,
          "rollout_signature": SIG_T3, "record_sha256": "0" * 64, "gpu": protocol.DECLARED_GPU} for g in passes for i in range(50)]
    v = v[:len(v) - refused] + [{"row_id": f"x{i}", "refused": "format"} for i in range(refused)]
    return results.cell_result(card, seed, "PG-T3", "train", {"id": "pgb-t3-v1", "version": "0"}, v, lim, "5" * 64)


def test_pg_t3_is_scored_by_the_starts_that_pass_in_all_three_grades():
    lim, card = b3(), _card("fixed-width")
    entry = _pg_t3_train(card, {"G1": range(50), "G2": range(45), "G3": range(10, 50)}, lim)
    line, = results.task_scores([card], [entry])
    assert entry["rate"] == 135 / 150 and line["score"] == pytest.approx(35 / 50)
    # Its interval is over the 50 starts, each counted once.
    assert (line["score"], line["interval"]) == results._score([[{f"s{i:03d}": 10 <= i < 45 for i in range(50)}]])
    passed, = line["starts_passed"]
    assert (passed["passed"], passed["starts"], passed["interval"]) == (35, 50, list(stats.wilson(35, 50)))
    assert {g: (b["successes"], b["rows_scored"], b["rate"]) for g, b in entry["grades"].items()} == {
        "G1": (50, 50, 1.0), "G2": (45, 50, 0.9), "G3": (40, 50, 0.8)}


def test_a_policy_that_never_passes_a_start_in_every_grade_scores_zero(full):
    lim, card = b3(), _card("fixed-width")
    entry = _pg_t3_train(card, {"G1": range(0), "G2": range(50), "G3": range(50)}, lim)
    line, = results.task_scores([card], [entry])
    assert entry["rate"] == 100 / 150 and line["score"] == 0.0
    assert line["interval"] == pytest.approx(stats.wilson(0, 50)) and stats.wilson(0, 50)[1] > 0.07
    assert line["starts_passed"][0]["interval"] == list(stats.wilson(0, 50))
    lim, cards, entries = full                # its models pass the first half of the rows, of two grades
    lines = {(x["model"], x["task"]): x for x in results.build(_release(lim), cards, entries, "1.0.0")["task_score"]}
    t3 = lines[("dp-touch", "PG-T3")]
    assert t3["score"] == 0.0 and [p["rows_per_start"] for p in t3["starts_passed"]] == [3] * len(protocol.DP_SEEDS)
    assert lines[("scripted-width", "PG-T1")]["starts_passed"] is None


def test_the_pg_t3_score_of_several_seeds_is_the_mean_of_their_shares():
    lim, card = b3(), _card("outside-policy", learned=True, n_seeds=2)
    entries = [_pg_t3_train(card, {"G1": range(50), "G2": range(50), "G3": range(n)}, lim, seed) for seed, n in enumerate((50, 30))]
    line, = results.task_scores([card], entries)
    assert line["score"] == pytest.approx((1.0 + 0.6) / 2) and [p["passed"] for p in line["starts_passed"]] == [50, 30]


def test_pg_t3_has_no_score_while_a_start_lacks_a_grade():
    lim, card = b3(), _card("fixed-width")
    whole = {g: range(50) for g in ("G1", "G2", "G3")}
    entry = _pg_t3_train(card, whole, lim, refused=1)
    line, = results.task_scores([card], [entry])
    assert (line["score"], line["status"], line["starts_passed"][0]["starts_not_complete"]) == (None, "partial", 1)
    # Rows that do not name the start they share cannot be paired.
    entry = _pg_t3_train(card, whole, lim)
    entry["starts"] = {f"r{i:03d}": [1, 1] for i in range(150)}
    assert results.task_scores([card], [entry])[0]["score"] is None


@pytest.mark.parametrize("tamper,expect", [
    (lambda g: g["G1"].update(successes=49), "rate and interval are not those of 49/50"),
    (lambda g: g["G1"].update(rate=0.5), "rate and interval are not those of 50/50"),
    (lambda g: g["G1"].update(successes=51), "needs 0 <= successes"),
    (lambda g: g["G1"].pop("interval"), "of every grade"),
    (lambda g: g.pop("G2"), "do not add up"),
    (lambda g: g.update(G4=g.pop("G2")), "G4, which the cell has not"),
])
def test_the_checker_recomputes_the_rate_of_each_grade(tamper, expect):
    lim, card = b3(), _card("fixed-width")
    data = results.build(_release(lim), [card], [_pg_t3_train(card, {"G1": range(50), "G2": range(40), "G3": range(30)}, lim)], "1.0.0")
    assert results.problems(data, lim) == []
    tamper(data["results"][0]["grades"])
    assert any(expect in p for p in results.problems(data, lim))


def test_a_task_with_a_missing_row_has_no_score():
    line, = _pg_t2_scores(_card("fixed-width"), {"train": 120, "train_half": 60, "ga_p": 30}, b3(), refused=1)
    assert (line["score"], line["interval"], line["status"]) == (None, None, "partial")
    assert line["starts_passed"][0]["passed"] == 60


def test_the_score_of_several_seeds_is_the_mean_of_their_rates():
    groups = [[{"a": True, "b": False}, {"a": True, "b": True}]]
    score, (lo, hi) = results._score(groups)
    assert score == 0.75 and lo == 0.5 and hi == 1.0


def _starts(k, n):
    """n start settings of which the first k pass."""
    return {f"s{i:03d}": i < k for i in range(n)}


@pytest.mark.parametrize("k", [0, 64])
def test_a_score_at_0_or_100_percent_has_the_wilson_interval_of_its_starts(k):
    score, interval = results._score([[_starts(k, 64)]])
    assert score == k / 64 and interval == pytest.approx(stats.wilson(k, 64), abs=1e-12)
    # Three seeds that agree on every start know no more about the starts than one.
    assert results._score([[_starts(k, 64)] * 3]) == (score, pytest.approx(interval, abs=1e-12))
    lo, hi = interval
    assert 0.0 <= lo < hi <= 1.0 and (lo == 0.0 or hi == 1.0) and hi - lo == pytest.approx(0.0566, abs=1e-4)


def test_the_interval_of_parts_without_spread_joins_their_wilson_intervals():
    score, (lo, hi) = results._score([[_starts(120, 120)], [_starts(60, 60)]])
    reach = [1 - stats.wilson(n, n)[0] for n in (120, 60)]
    assert (score, hi) == (1.0, 1.0) and 1 - lo == pytest.approx(math.hypot(*reach) / 2)
    assert max(reach) / 2 < 1 - lo < sum(reach) / 2
    # One part passes everywhere and one nowhere: the score is known no better.
    score, (lo, hi) = results._score([[_starts(60, 60)], [_starts(0, 60)]])
    assert score == 0.5 and 0.5 - lo == pytest.approx(hi - 0.5) == pytest.approx(stats.wilson(0, 60)[1] / 2)


def test_a_part_without_spread_widens_the_interval_on_the_side_where_it_can_err():
    half = _starts(30, 60)
    alone = results._score([[half]])[1]
    score, (lo, hi) = results._score([[half], [_starts(60, 60)]])
    assert score == 0.75 and hi == pytest.approx(0.5 + alone[1] / 2) and lo < 0.5 + alone[0] / 2


def test_the_interval_of_a_score_with_spread_in_every_part_is_the_bootstrap():
    groups = [[_starts(30, 60), _starts(40, 60)], [_starts(1, 50), _starts(0, 50)]]
    rng, means = np.random.default_rng(protocol.BOOTSTRAP_SEED), []
    for seeds in groups:
        share = np.mean([[float(s[k]) for k in sorted(s)] for s in seeds], axis=0)
        means.append(share[rng.integers(0, len(share), size=(protocol.BOOTSTRAP_RESAMPLES, len(share)))].mean(axis=1))
    score, interval = results._score(groups)
    assert score == pytest.approx((35 / 60 + 0.5 / 50) / 2) and interval == pytest.approx(np.quantile(np.mean(means, axis=0), [0.025, 0.975]))


def test_seeds_that_differ_only_from_each_other_leave_a_part_without_spread():
    """Every start passes with one seed and fails with the other: the mean of the two intervals."""
    score, interval = results._score([[_starts(50, 50), _starts(0, 50)]])
    assert score == 0.5 and interval == pytest.approx(np.mean([stats.wilson(50, 50), stats.wilson(0, 50)], axis=0))
    other = {s: not passed for s, passed in _starts(25, 50).items()}
    score, interval = results._score([[_starts(25, 50), other]])
    assert score == 0.5 and interval == pytest.approx(stats.wilson(25, 50))


def _pg_t2_starts(train, half, ga_p):
    """The `starts` of the three headline cells of PG-T2 for a policy that passes the first so many starts of each."""
    return {name: {f"{'g' if name == 'ga_p' else 's'}{i:03d}": [int(i < k), 1] for i in range(n)}
            for name, k, n in (("train", train, 120), ("train_half", half, 120), ("ga_p", ga_p, 60))}


def test_the_difference_of_two_models_is_that_of_their_scores_paired_by_start():
    a = {0: _pg_t2_starts(120, 90, 30), 1: _pg_t2_starts(90, 120, 30)}
    b = {0: _pg_t2_starts(60, 120, 30), 1: _pg_t2_starts(120, 60, 30)}
    diff, (lo, hi) = results.score_difference("PG-T2", a, b)
    # Train starts 90 of 120 against 60 of 120, GA-P the same rows: (0.25 + 0) / 2.
    assert diff == pytest.approx(0.125) and 0 < lo < diff < hi
    assert results.score_difference("PG-T2", b, a)[0] == pytest.approx(-diff)
    # The same starts pass, so nothing is left to differ, however the starts are drawn.
    assert results.score_difference("PG-T2", a, a) == (0.0, [0.0, 0.0])
    # Paired, the interval is narrower than from two draws that do not know of each other.
    group = [results._passed_starts([_pg_t2_starts(90, 90, 0)[c] for c in ("train", "train_half")])]
    assert hi - lo < results._score([group])[1][1] - results._score([group])[1][0]


def test_the_difference_of_two_models_waits_for_every_row():
    whole, short, other = _pg_t2_starts(60, 60, 30), _pg_t2_starts(60, 60, 30), _pg_t2_starts(60, 60, 30)
    del short["ga_p"]["g059"]
    other["ga_p"]["x000"] = other["ga_p"].pop("g000")
    with pytest.raises(ValueError, match="a row is missing"):
        results.score_difference("PG-T2", {0: whole}, {0: short})
    with pytest.raises(ValueError, match="same start settings"):
        results.score_difference("PG-T2", {0: whole}, {0: other})
    with pytest.raises(ValueError, match="without seeds"):
        results.score_difference("PG-T2", {0: whole}, {})


# ----- Episodes whose force is not valid, and the failure classes -----


def test_force_not_valid_episodes_stay_in_n_and_are_not_failures():
    """protocol.FORCE_NOT_VALID_COUNTING: a non-success kept in n, outside the failure classes, with the rate
    without these episodes beside the rate (eval_protocol section 2)."""
    assert protocol.FORCE_NOT_VALID_COUNTING == "in_denominator"
    lim = b3()
    v = _verdicts("PG-T2", "train", k=60, non_finite=1, failure="dropped")
    for row in v[61:64]:
        row.pop("failure")
        row["force_not_valid"] = True
    v[0]["force_not_valid"] = True  # a success stays a success
    e = results.cell_result(_card("fixed-width"), 0, "PG-T2", "train", {"id": "pgb-t2-v1", "version": "0"}, v, lim,
                            "5" * 64)
    assert (e["rows_scored"], e["successes"], e["force_not_valid_rows"]) == (120, 60, 3)
    assert e["rate"] == 60 / 120 and e["rate_without_force_not_valid"] == 60 / 117
    assert e["failures"] == {"dropped": 56, "non_finite": 1}
    assert sum(e["failures"].values()) == e["rows_scored"] - e["successes"] - e["force_not_valid_rows"]


@pytest.mark.parametrize("tamper,expect", [
    (lambda e: e.update(force_not_valid_rows=1), "every failed row once"),
    (lambda e: e.update(rate_without_force_not_valid=0.9), "rate_without_force_not_valid"),
    (lambda e: e.update(force_not_valid_rows=-1), "force-not-valid rows"),
])
def test_the_checker_reads_the_force_not_valid_rows(full, tamper, expect):
    lim, cards, entries = full
    data = results.build(_release(lim), cards, entries, "1.0.0")
    e = next(e for e in data["results"] if e["task"] == "PG-T2")
    tamper(e)
    assert any(expect in p for p in results.problems(data, lim))


def test_a_task_without_named_classes_still_refuses_other_words():
    assert set(results.failure_classes("PG-T3")) >= {results.NON_FINITE, results.UNCLASSIFIED, "undecided"}
    for word in ("succes", "success", "crushed"):
        assert word not in results.failure_classes("PG-T3")
    for task_id in ("PG-T2", "PG-T3"):
        assert {"undecided", "not_decidable"} <= set(results.failure_classes(task_id)), task_id


# ----- Training data: pretrained weights are named, other data is additional (eval_protocol section 3) -----

IMAGENET = {"name": "ResNet18, ImageNet-1k", "source": "torchvision ResNet18_Weights.IMAGENET1K_V1"}
OWN = "own teleoperated tofu grasps, 200 episodes"


def _trained_on(weights=(), b6=True, extra=()):
    card = _card("outside-policy", learned=True, n_seeds=1)
    card["pretrained_weights"] = list(weights)
    card["demos"].update(additional_data=list(extra))
    if not b6:
        card["demos"]["sets"] = []
    return card


@pytest.mark.parametrize("b6", [True, False])
def test_a_model_that_names_its_pretrained_weights_is_headline(full, b6):
    lim, cards, entries = full
    card = _trained_on(weights=[IMAGENET], b6=b6)
    assert results.card_problems(card) == [] and results.card_non_headline(card) == []
    entries = entries + _entries(card, ("PG-T1", "PG-T2", "PG-T3"), lim)
    data = results.build(_release(lim), cards + [card], entries, "1.0.0")
    assert results.problems(data, lim) == []
    stated = next(m for m in data["models"] if m["name"] == card["name"])
    assert set(stated["status"].values()) == {"complete"} and stated["pretrained_weights"] == [IMAGENET]


@pytest.mark.parametrize("weights", [[], [IMAGENET]])
@pytest.mark.parametrize("b6", [True, False])
def test_more_demonstrations_are_additional_data(weights, b6):
    card = _trained_on(weights=weights, b6=b6, extra=[OWN])
    assert results.card_problems(card) == []
    assert results.card_non_headline(card) == [f"additional data beyond the released demonstrations: ['{OWN}']"]
    assert {e["status"] for e in _entries(card, ("PG-T2",), b3())} == {"non-headline"}


@pytest.mark.parametrize("change,expect", [
    (lambda c: c.pop("pretrained_weights"), "missing pretrained_weights"),
    (lambda c: c.update(pretrained_weights=None), "pretrained_weights must list"),
    (lambda c: c.update(pretrained_weights=["ImageNet"]), "pretrained_weights must list"),
    (lambda c: c.update(pretrained_weights=[{"name": "ImageNet"}]), "pretrained_weights must list"),
    (lambda c: c.update(pretrained_weights=[dict(IMAGENET, source=" ")]), "pretrained_weights must list"),
    (lambda c: c.pop("checkpoint_selection"), "missing checkpoint_selection"),
    (lambda c: c.update(checkpoint_selection=""), "how the checkpoint was chosen"),
    (lambda c: c["demos"].update(additional_data="own data"), "additional_data must list"),
    (lambda c: c["demos"].update(additional_data=[None]), "additional_data must list"),
    (lambda c: c["demos"].pop("additional_data"), "demos must hold sets, additional_data"),
    (lambda c: c["demos"].update(count=400), "demos must hold sets, additional_data"),   # both shapes at once
    (lambda c: c["demos"].update(sets=None), "demos.sets must list"),
    (lambda c: c["demos"].update(sets=_b6("PG-T2")), "demos.sets must list"),
    (lambda c: c["demos"].update(sets=["PG-T2"]), "demos.sets must list"),
    (lambda c: c["demos"]["sets"][0].pop("task"), "demos.sets must list"),
    (lambda c: c["demos"]["sets"][0].update(grade="tofu_g3"), "demos.sets must list"),
    (lambda c: c["demos"]["sets"][0].update(task="PG-T1"), "sets[0].task must be a task with released"),
    (lambda c: c["demos"]["sets"][0].update(task=None), "sets[0].task must be a task with released"),
    (lambda c: c["demos"]["sets"][0].update(task=["PG-T2"]), "sets[0].task must be a task with released"),
    (lambda c: c["demos"]["sets"][0].update(count=0), "sets[0].count must be"),
    (lambda c: c["demos"]["sets"][0].update(count=None), "sets[0].count must be"),
    (lambda c: c["demos"]["sets"][0].update(count=True), "sets[0].count must be"),
    (lambda c: c["demos"]["sets"][0].update(generator_sha256=None), "sets[0].generator_sha256 must be 64 hex"),
    (lambda c: c["demos"]["sets"][0].update(seed_band=None), "seeds of PG-T2 (0 to 4999)"),
    (lambda c: c["demos"]["sets"][0].update(seed_band=[5_000, 9_999]), "seeds of PG-T2 (0 to 4999)"),
    (lambda c: c["demos"]["sets"][0].update(task="PG-T3"), "seeds of PG-T3 (5000 to 9999)"),
    (lambda c: c["demos"]["sets"][0].update(seed_band=[0, 9_999]), "sets[0].seed_band must be"),   # over both tasks
    (lambda c: c["demos"]["sets"][0].update(seed_band=[4_999, 0]), "sets[0].seed_band must be"),
    (lambda c: c["demos"]["sets"][0].update(seed_band=[0.0, 4_999.0]), "sets[0].seed_band must be"),
    (lambda c: c["demos"]["sets"].append(_b6("PG-T3", count=0)), "sets[1].count must be"),   # every set is checked
    (lambda c: c["demos"]["sets"].append(_b6("PG-T2", seed_band=[0, 9])), "sets[1]: PG-T2 has a set already"),
    (lambda c: c["demos"].update(sets=[]), "what it learned from"),
])
def test_what_a_card_must_say_about_its_training(change, expect):
    card = _trained_on()
    change(card)
    found = results.card_problems(card)
    assert len(found) == 1 and expect in found[0]


@pytest.mark.parametrize("sets", [[_b6("PG-T2")], [_b6("PG-T2", seed_band=[0, 812])], [_b6("PG-T3")],
                                  [_b6("PG-T3"), _b6("PG-T2")], *([_b6(t)] for t, *_ in protocol.DEMO_SEEDS[2:])])
def test_a_card_lists_one_set_of_demonstrations_per_task(sets):
    card = _trained_on()
    card["demos"]["sets"] = sets
    assert results.card_problems(card) == [] and results.demo_sets(card["demos"]) == sets


# PG-T3's demonstrations hold G1 and G2, the tofu that PG-T1 and PG-T2 hold out (eval_protocol section 3).

SEEN_IN_T3 = "trained on the PG-T3 demonstrations, whose objects tofu_g1 and tofu_g2 {} holds out of training"


def test_which_demonstrations_a_task_does_not_allow():
    """The rule follows from the contracts; a change there must not move it unseen."""
    closed = {}
    for t in tasks.TASKS:
        for source, *_ in protocol.DEMO_SEEDS:
            card = _trained_on()
            card["demos"]["sets"] = [_b6(source)]
            if results.demos_non_headline(card, t.id):
                closed.setdefault(t.id, []).append(source)
    assert closed == {"PG-T1": ["PG-T3"], "PG-T2": ["PG-T3"]}


def _one_set(card):
    """The card with the `demos` of format 2.0: one set, without its task."""
    s, = card["demos"]["sets"] or [{"count": 0, "generator_sha256": None, "seed_band": None}]
    demos = {k: s[k] for k in ("count", "generator_sha256", "seed_band")}
    return dict(card, demos={**demos, "additional_data": card["demos"]["additional_data"]})


@pytest.mark.parametrize("sets,old", [([_b6("PG-T3")], False), ([_b6("PG-T3")], True),
                                      ([_b6("PG-T2"), _b6("PG-T3")], False)])
def test_a_model_trained_on_the_pg_t3_demonstrations_is_headline_on_pg_t3_only(full, sets, old):
    lim, cards, entries = full
    card = _trained_on()
    card["demos"]["sets"] = sets
    card = _one_set(card) if old else card
    assert results.card_problems(card) == [] and results.card_non_headline(card) == []
    assert results.demos_non_headline(card, "PG-T1") == [SEEN_IN_T3.format("PG-T1")]
    assert results.demos_non_headline(card, "PG-T2") == [SEEN_IN_T3.format("PG-T2")]
    assert results.demos_non_headline(card, "PG-T3") == []
    mine = _entries(card, ("PG-T1", "PG-T2", "PG-T3"), lim)
    assert {e["status"] for e in mine if e["task"] != "PG-T3"} == {"non-headline"}
    assert {e["status"] for e in mine if e["task"] == "PG-T3" and e["headline_cell"]} == {"complete"}
    data = results.build(_release(lim), cards + [card], entries + mine, "1.0.0")
    assert results.problems(data, lim) == []
    stated = next(m for m in data["models"] if m["name"] == card["name"])
    assert stated["status"] == {"PG-T1": "non-headline", "PG-T2": "non-headline", "PG-T3": "complete"}
    # A file that calls it complete on PG-T2 all the same is refused, for each result and for the model.
    stated["status"]["PG-T2"] = "complete"
    for e in data["results"]:
        if (e["model"], e["task"], e["cell"]) == (card["name"], "PG-T2", "ga_p"):
            e["status"] = "complete"
    found = results.problems(data, lim)
    assert len(found) == 2 and all("the rules give" in p and "non-headline" in p for p in found)


# ----- Cards of format 2.0: one set, whose task is known by its seeds -----


@pytest.mark.parametrize("sets", [[], [_b6("PG-T2")], [_b6("PG-T2", seed_band=[0, 812])], [_b6("PG-T3")]])
def test_a_card_of_format_2_0_is_read_as_one_set(sets):
    card = _trained_on(weights=[IMAGENET])
    card["demos"]["sets"] = sets
    old = _one_set(card)
    assert "sets" not in old["demos"] and results.card_problems(old) == []
    assert results.demo_sets(old["demos"]) == sets


@pytest.mark.parametrize("change,expect", [
    ({"count": None}, "demos.count"),
    ({"generator_sha256": None}, "must be 64 hex"),
    ({"seed_band": None}, "seed_band must be"),
    ({"seed_band": [0, 99_999]}, "seed_band must be"),
    ({"seed_band": [0, 9_999]}, "seed_band must be"),   # over the seeds of both tasks
    ({"seed_band": [4_999, 0]}, "seed_band must be"),
    ({"seed_band": [0.0, 4_999.0]}, "seed_band must be"),
    ({"count": 0, "additional_data": [OWN]}, "must be null without released demonstrations"),
    ({"count": 0, "generator_sha256": None, "seed_band": None}, "what it learned from"),
])
def test_what_a_card_of_format_2_0_must_say_about_its_demonstrations(change, expect):
    card = _one_set(_trained_on())
    card["demos"].update(change)
    found = results.card_problems(card)
    assert len(found) == 1 and expect in found[0]


def test_a_results_file_of_format_2_0_is_read(full):
    lim, cards, entries = full
    old = [_one_set(c) if c["demos"] else c for c in cards]
    data = dict(results.build(_release(lim), old, entries, "1.0.0"), format_version="2.0")
    assert data["status"] == "complete" and results.problems(data, lim) == []
    # A card names its sets from 2.1 on.
    mixed = [c if c["name"] == "dp-touch" else o for c, o in zip(cards, old)]
    data = dict(results.build(_release(lim), mixed, entries, "1.0.0"), format_version="2.0")
    at = [m["name"] for m in data["models"]].index("dp-touch")
    assert results.problems(data, lim) == [f"models[{at}]: demos.sets needs format 2.1"]
    assert results.problems(dict(data, format_version="2.1"), lim) == []


def test_the_seed_bands_of_the_demonstrations_are_apart():
    bands = sorted((lo, hi) for _, lo, hi in protocol.DEMO_SEEDS)
    assert all(a <= b < c for (a, b), (c, _) in zip(bands, bands[1:] + [(protocol.EVAL_SEED_MIN, 0)]))


def test_every_task_says_which_objects_are_in_training_and_which_are_held_out():
    for t in tasks.TASKS:
        trained, held = set(t.contract.training_objects), set(t.contract.held_out_objects)
        used = {o for c in t.cells for o in results.cell_cards(t.id, c.name)}
        assert trained and not trained & held and used <= trained | held, t.id


@pytest.mark.parametrize("change", [{"pretrained_weights": [IMAGENET]}, {"checkpoint_selection": "last checkpoint"}])
def test_a_scripted_policy_has_no_weights_and_no_checkpoint_choice(change):
    card = dict(_card("fixed-width"), **change)
    assert results.card_problems(card) == [f"a scripted policy (recipe null) has no {k}" for k in change]


def test_an_older_results_file_is_refused(full, tmp_path):
    lim, cards, entries = full
    data = dict(results.build(_release(lim), cards, entries, "1.0.0"), format_version="1.6")
    assert results.problems(data, lim) == ["format must be physgraspbench-results 2.0 or 2.1: build a file of another version again from its records"]
    # Whatever else an older file lacks, this is what it says.
    assert results.problems({k: v for k, v in data.items() if k != "task_score"}, lim) == results.problems(data, lim)
    path = tmp_path / results.FILE_NAME
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="format must be physgraspbench-results 2.0 or 2.1"):
        results.load(path)
