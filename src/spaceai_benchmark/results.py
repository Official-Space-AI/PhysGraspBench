"""The results file (results_v1.json) and its model cards.

Every number the site shows is drawn from this one file. A result is one model checkpoint (one seed) on one cell:
k successes of n scored rows with the Wilson 95 % interval, the cell's non-finite rows, the limit status of every
grade in it (pilot marked), the rollout signatures of its records and the scoring signature it was scored under.

Statuses: a result is `non-headline` when the model is outside the approved setup (privileged inputs, a
learned baseline with other training seeds than protocol.DP_SEEDS, additional training data beyond the released
demonstrations and the pretrained weights its card names, or, on a task that holds objects out of training, the
demonstrations of a task that trains on them) or the cell is not a headline cell (declared so, or a
force-scored cell whose grades have no scored limit); else `complete` when every frozen row of the cell was scored, `partial` when
some are missing. A model that is not a baseline needs one checkpoint; one that lists more seeds reports them all. A model is complete when it has complete
results on every headline cell of every task, for each seed on its card; the file is complete when every baseline is, on the
tasks that have a headline cell.
A baseline is known by the `baseline` mark on its card, not by its name. Only the cards of our own baselines carry it: their code is in
our repository, and their runs must come from the commit the card names.
A task's score is the mean over its headline cells of the share of start settings that pass in every row they have, where cells on
the same start settings count as one (docs/eval_protocol.md section 10). In most cells a start has one row, and the share is the rate
of the rows. A Train start of PG-T2 has a row under each of two limits, and one of PG-T3 a row in each grade: it counts when it passes
in all of them. The rates of the cells, and in PG-T3 of the grades, stand beside the score.

The checker recomputes every derived number and status, so a file that passes holds no number it cannot show.
"""

import json
import math
from pathlib import Path

import numpy as np

from . import limits, protocol, signature, stats, tasks
from .runner import manifest

FORMAT = "physgraspbench-results"
# 2.0: two lines of development had used the numbers 1.2 to 1.6 for different things; this holds what both had (docs/eval_protocol.md,
# section 12, has the table).
# 2.1: a card lists its released demonstrations as one set per task (`demos.sets`), which its status on a task depends on.
FORMAT_VERSION = "2.1"
READ_VERSIONS = ("2.0", FORMAT_VERSION)   # a 2.0 card describes one set and does not name its task: see demo_sets()
FILE_NAME = "results_v1.json"
STATUSES = protocol.RESULT_STATUSES  # ("complete", "partial", "non-headline")

# The baselines a complete file holds, with the tasks whose table each is on: the two scripted controllers (tofu_scripts.py) and the DP pair of the primary comparison; PG-T1's table is scripted-width and the six DP versions.
BASELINE_TASKS = {
    "scripted-width": ("PG-T1", "PG-T2", "PG-T3"),
    "scripted-touch": ("PG-T2", "PG-T3"),
    "dp-vision": ("PG-T1", "PG-T2", "PG-T3"),
    "dp-touch": ("PG-T1", "PG-T2", "PG-T3"),
}
# All names that are kept for our baselines: beside those, the names of the scripted ones of PG-T4 to PG-T7, tasks that are not in this version.
BASELINES = (*BASELINE_TASKS, "fixed-motion", "force-aware", "fixed-width", "touch-threshold")
BASELINE_REPO = "Official-Space-AI/spaceai-benchmark"
ACTIONS = "absolute jaw width [m], one target per policy step"
# What a model card may state, by the actions it names: the state keys it may read, the cameras, and the scoring configuration it must name.
CARD_RULES = {ACTIONS: {"state": protocol.OBS_STATE_KEYS, "cameras": protocol.OBS_CAMERAS,
                        "scoring_config_hash": protocol.SCORING_CONFIG_VALUES_SHA256}}

MODEL_CARD_KEYS = ("name", "baseline", "base", "pretrained_weights", "code", "inputs", "actions", "chunk", "recipe",
                   "demos", "seeds", "seeds_trained", "checkpoint_selection", "track", "eval_image_digest",
                   "scoring_config_hash", "inference_latency_ms")
WEIGHTS_KEYS = ("name", "source")   # source: where the weights come from, with their version
CARD_INPUT_KEYS = ("cameras", "image_hw", "state", "touch", "limit")
RECIPE_KEYS = ("lr", "batch", "steps", "gpu", "wall_hours")
# `sets` lists the released demonstrations, one entry per task; additional_data names every other training data.
DEMO_KEYS = ("sets", "additional_data")
SET_KEYS = ("task", "count", "generator_sha256", "seed_band")
ONE_SET_KEYS = ("count", "generator_sha256", "seed_band", "additional_data")   # `demos` in a card of format 2.0
LEARNED_KEYS = ("pretrained_weights", "demos", "checkpoint_selection")   # null for a scripted policy
LATENCY_KEYS = ("median_ms", "p95_ms", "gpu")         # of the calls of the evaluation
LATENCY_ALONE = "one_at_a_time"     # may stand beside them: the same three for one episode a call with nothing else on the GPU
RESULT_KEYS = ("model", "seed", "checkpoint_sha256", "task", "cell", "scorer", "rows_frozen", "rows_scored",
               "refused", "successes", "rate", "interval", "starts", "non_finite_rows",
               "force_not_valid_rows", "rate_without_force_not_valid", "failures", "limit_status",
               "rollout_signatures",
               "scoring_signature", "records_sha256", "gpu", "gpu_as_declared", "headline_cell", "status")


def grade_block(scored) -> dict:
    """{grade: successes, rows scored, rate and Wilson interval} of a cell's scored rows, whose verdicts name their `grade`."""
    out = {}
    for g in sorted({v["grade"] for v in scored}):
        mine = [bool(v["success"]) and not v["non_finite"] for v in scored if v["grade"] == g]
        k, n = sum(mine), len(mine)
        out[g] = {"successes": k, "rows_scored": n, "rate": k / n, "interval": list(stats.wilson(k, n))}
    return out


def grade_problems(block, entry) -> list:
    """What is wrong with a result's `grades`: every number is recomputed, and the grades add up to the cell."""
    _, c = _cell(entry["task"], entry["cell"])
    rows = {_species_grade(card)[1]: n for card, n in c.per_object}
    if not (isinstance(block, dict) and all(isinstance(b, dict) and set(b) == {"successes", "rows_scored", "rate", "interval"}
                                            for b in block.values())):
        return ["grades must give successes, rows_scored, rate and interval of every grade"]
    out = [f"grades names {g}, which the cell has not" for g in block if g not in rows]
    for g, b in block.items():
        k, n = b["successes"], b["rows_scored"]
        if not (type(k) is int and type(n) is int and 0 <= k <= n and 0 < n <= rows.get(g, n)):
            return out + [f"grades.{g} needs 0 <= successes <= rows_scored, at most the {rows.get(g)} rows of the grade"]
        if not _same([b["rate"], b["interval"]], [k / n, list(stats.wilson(k, n))]):
            out.append(f"grades.{g}: rate and interval are not those of {k}/{n}")
    if [sum(b[key] for b in block.values()) for key in ("successes", "rows_scored")] != [entry["successes"], entry["rows_scored"]]:
        out.append("grades do not add up to the cell")
    return out


# Keys a task adds to its result entries, each with how it is built from the verdicts and how it is checked against the
# entry. PG-T3 gives the rate of each grade.
TASK_RESULT_KEYS = {
    "PG-T3": {"grades": (grade_block, grade_problems)},
}
TOP_KEYS = ("format", "format_version", "benchmark_version", "release", "task_score", "models", "results", "status")
RENUMBERED = "renumbered"    # only in a file that tools/renumber_results.py carried over to a version with another number
RENUMBERED_KEYS = ("from", "file_sha256", "why")
RELEASE_KEYS = ("frozen_sets", "scoring_config_hash", "limits", "rollout_signatures")
# Every failure is counted under one class (Kress-Gazit et al. 2024: report failure modes, not only rates).
NON_FINITE = "non_finite"
UNCLASSIFIED = "unclassified"
POLICY_ERROR = "policy_error"   # the policy raised or gave no usable command, so its run did not end and has no record
# The scorers' classes for a failure whose stage could not be decided (pgb-t1-v1, used by pgb-t2-v1 and pgb-t3-v1).
UNDECIDED_CLASSES = ("undecided", "not_decidable")


# ----- Model cards -----


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_latency(lat) -> bool:
    """Whether a card's latency holds LATENCY_KEYS and nothing else but, perhaps, the same under LATENCY_ALONE."""
    if not isinstance(lat, dict):
        return False
    times = [{k: v for k, v in lat.items() if k != LATENCY_ALONE}, *([lat[LATENCY_ALONE]] if LATENCY_ALONE in lat else [])]
    return all(isinstance(t, dict) and set(t) == set(LATENCY_KEYS) and _is_number(t["median_ms"]) and _is_number(t["p95_ms"]) for t in times)


def _baseline_problems(card) -> list:
    """What is wrong with the mark of our baselines: only their cards have it, and their names are kept for them."""
    mark, name, code = card["baseline"], card["name"], card["code"]
    if type(mark) is not bool:
        return ["baseline must be true for a baseline of this benchmark and false for any other model"]
    if not mark:
        return [f"{name} is the name of a baseline: another model needs its own"] if name in BASELINES else []
    out = [] if name in BASELINES else [f"a card marked as a baseline must be named {' or '.join(BASELINES)}"]
    if isinstance(code, dict) and code.get("repo") != BASELINE_REPO:
        out.append(f"a card marked as a baseline must name code of {BASELINE_REPO}")
    return out


def _is_text(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def band_task(v):
    """The task whose demonstration seeds hold the band [first, last], or None."""
    if not (isinstance(v, list) and len(v) == 2 and all(type(s) is int for s in v)):
        return None
    return next((task_id for task_id, lo, hi in protocol.DEMO_SEEDS if lo <= v[0] <= v[1] <= hi), None)


def demo_sets(demos) -> list:
    """The demonstration sets of a valid card's `demos`. A card of format 2.0 describes one set, whose task its seed
    band gives, or none with count 0."""
    if "sets" in demos:
        return demos["sets"]
    if not demos["count"]:
        return []
    return [{"task": band_task(demos["seed_band"]), **{k: demos[k] for k in SET_KEYS[1:]}}]


def _sets_problems(sets) -> list:
    """Everything wrong with `demos.sets`."""
    if not (isinstance(sets, list) and all(isinstance(s, dict) and set(s) == set(SET_KEYS) for s in sets)):
        return [f"demos.sets must list {{{', '.join(SET_KEYS)}}} for each task whose released demonstrations were used (an "
                "empty list for none)"]
    seeds = {task_id: (lo, hi) for task_id, lo, hi in protocol.DEMO_SEEDS}
    out = []
    for i, s in enumerate(sets):
        where, task_id = f"demos.sets[{i}]", s["task"]
        if not (isinstance(task_id, str) and task_id in seeds):
            out.append(f"{where}.task must be a task with released demonstrations ({', '.join(seeds)})")
            continue
        if not (type(s["count"]) is int and s["count"] > 0):
            out.append(f"{where}.count must be the number of demonstrations, above 0")
        if not signature.is_hex64(s["generator_sha256"]):
            out.append(f"{where}.generator_sha256 must be 64 hex")
        if band_task(s["seed_band"]) != task_id:
            out.append(f"{where}.seed_band must be [first, last] inside the demonstration seeds of {task_id} "
                       "({} to {})".format(*seeds[task_id]))
        if any(task_id == other["task"] for other in sets[:i]):
            out.append(f"{where}: {task_id} has a set already, a task has one")
    return out


def _one_set_problems(d) -> list:
    """Everything wrong with the released demonstrations of a card of format 2.0."""
    if not (type(d["count"]) is int and d["count"] >= 0):
        return ["demos.count must be the number of released demonstrations, 0 for none"]
    out = []
    if d["count"] and not signature.is_hex64(d["generator_sha256"]):
        out.append("demos.generator_sha256 must be 64 hex")
    if d["count"] and band_task(d["seed_band"]) is None:
        bands = ", ".join(f"{task_id} {lo} to {hi}" for task_id, lo, hi in protocol.DEMO_SEEDS)
        out.append(f"demos.seed_band must be [first, last] inside the demonstration seeds of one task ({bands})")
    if not d["count"] and not (d["generator_sha256"] is None and d["seed_band"] is None):
        out.append("demos.generator_sha256 and demos.seed_band must be null without released demonstrations")
    return out


def _training_problems(card) -> list:
    """Everything wrong with what a learned policy says about its training data and its checkpoint."""
    out = []
    weights = card["pretrained_weights"]
    if not (isinstance(weights, list) and all(isinstance(w, dict) and set(w) == set(WEIGHTS_KEYS)
                                              and all(_is_text(v) for v in w.values()) for w in weights)):
        out.append(f"pretrained_weights must list {{{', '.join(WEIGHTS_KEYS)}}} for all weights the training started "
                   "from (an empty list when it started from none)")
    if not _is_text(card["checkpoint_selection"]):
        out.append("checkpoint_selection must say how the checkpoint was chosen")
    d = card["demos"]
    if not (isinstance(d, dict) and set(d) in (set(DEMO_KEYS), set(ONE_SET_KEYS))):
        return out + [f"demos must hold {', '.join(DEMO_KEYS)} for a learned policy"]
    out += _sets_problems(d["sets"]) if "sets" in d else _one_set_problems(d)
    extra = d["additional_data"]
    if not (isinstance(extra, list) and all(_is_text(v) for v in extra)):
        out.append("demos.additional_data must list the names of the additional training data")
    elif (d["sets"] == [] if "sets" in d else d["count"] == 0) and not (extra or weights):
        out.append("a learned policy must name what it learned from: released demonstrations, additional data or weights")
    return out


def card_problems(card) -> list:
    """Everything wrong with one model card."""
    if not isinstance(card, dict):
        return ["the model card is not a mapping"]
    out = [f"missing {k}" for k in MODEL_CARD_KEYS if k not in card]
    out += [f"unknown key {k}" for k in card if k not in MODEL_CARD_KEYS]
    if out:
        return out
    name = card["name"]
    if not isinstance(name, str) or not name:
        out.append("name must be a non-empty string")
    if not isinstance(card["base"], str) or not card["base"]:
        out.append("base must say what the model is built on")
    code = card["code"]
    if not (isinstance(code, dict) and set(code) == {"repo", "commit"} and all(isinstance(code[k], str) and code[k]
                                                                              for k in code)):
        out.append("code must be {repo, commit}")
    elif "YOU/YOUR-CODE" in code["repo"]:
        out.append("code.repo is still the README's example: name the repository of the code that made the model")
    out += _baseline_problems(card)
    rule = CARD_RULES.get(card["actions"]) if isinstance(card["actions"], str) else None
    if rule is None:
        out.append(f"actions must be one of {list(CARD_RULES)}")
        rule = CARD_RULES[ACTIONS]
    inp = card["inputs"]
    if not (isinstance(inp, dict) and set(inp) == set(CARD_INPUT_KEYS)):
        out.append(f"inputs must hold {', '.join(CARD_INPUT_KEYS)}")
    else:
        unknown = [c for c in inp["cameras"] if c not in rule["cameras"]]
        if unknown:
            out.append(f"inputs.cameras names unknown cameras {unknown}")
        if inp["cameras"] and inp["image_hw"] != [protocol.IMAGE_HEIGHT, protocol.IMAGE_WIDTH]:
            out.append(f"inputs.image_hw must be the rendered {protocol.IMAGE_HEIGHT} x {protocol.IMAGE_WIDTH} "
                       "(a model that resizes says so in base)")
        bad_state = [k for k in inp["state"] if k not in rule["state"]]
        if bad_state:
            out.append(f"inputs.state names keys the policy may not read: {bad_state}")
        if not isinstance(inp["touch"], bool) or not isinstance(inp["limit"], bool):
            out.append("inputs.touch and inputs.limit must be true or false")
    if manifest.chunk_problem(card["chunk"]):
        out.append(manifest.chunk_problem(card["chunk"]))
    learned = card["recipe"] is not None
    if learned:
        r = card["recipe"]
        if not (isinstance(r, dict) and set(r) == set(RECIPE_KEYS)):
            out.append(f"recipe must hold {', '.join(RECIPE_KEYS)} (or be null for a scripted policy)")
        out += _training_problems(card)
    else:
        out += [f"a scripted policy (recipe null) has no {k}" for k in LEARNED_KEYS if card[k] is not None]
    seeds = card["seeds"]
    if not (isinstance(seeds, list) and seeds and all(isinstance(s, dict) and set(s) == {"seed", "checkpoint_sha256"}
                                                      and type(s["seed"]) is int
                                                      and signature.is_hex64(s["checkpoint_sha256"]) for s in seeds)):
        out.append("seeds must list {seed, checkpoint_sha256} with a 64-hex checkpoint")
    elif len({s["seed"] for s in seeds}) != len(seeds) or len({s["checkpoint_sha256"] for s in seeds}) != len(seeds):
        out.append("each seed and each checkpoint appears once")
    trained = card["seeds_trained"]
    if not learned:
        if trained is not None:
            out.append("a scripted policy (recipe null) has no seeds_trained")
    elif not (type(trained) is int and trained >= max(len(seeds) if isinstance(seeds, list) else 0, 1)):
        out.append("seeds_trained must count every training seed of the model, those without results too, so at least "
                   "the seeds the card lists")
    if card["track"] not in protocol.TRACKS:
        out.append(f"track must be one of {', '.join(protocol.TRACKS)}")
    elif isinstance(inp, dict) and inp.get("touch") is True and card["track"] == "standard":
        out.append("a model that reads touch is in the touch or privileged track")
    digest = card["eval_image_digest"]
    if digest is not None and not (isinstance(digest, str) and digest.startswith("sha256:")
                                   and signature.is_hex64(digest[7:])):
        out.append("eval_image_digest must be sha256:<64 hex> or null")
    want = rule["scoring_config_hash"]
    if (card["scoring_config_hash"] != want) if want else not signature.is_hex64(card["scoring_config_hash"]):
        out.append("scoring_config_hash is not the protocol's scoring configuration")
    if card["inference_latency_ms"] is not None and not _is_latency(card["inference_latency_ms"]):
        out.append(f"inference_latency_ms must hold {', '.join(LATENCY_KEYS)}, may hold the same under {LATENCY_ALONE}, or be null")
    return out


def card_vs_manifest(card, m) -> list:
    """Where a run manifest disagrees with the model card of the model it ran."""
    out = [f"run manifest: {p}" for p in manifest.problems(m)]
    if out:
        return out
    seeds = {s["checkpoint_sha256"]: s["seed"] for s in card["seeds"]}
    if m["checkpoint_sha256"] not in seeds:
        out.append(f"checkpoint {m['checkpoint_sha256'][:12]} is not one of the card's seeds")
    if card["baseline"] and m["code_commit"] != card["code"]["commit"]:
        out.append(f"the baseline ran at commit {m['code_commit']}, the card says {card['code']['commit']}")
    if m["track"] != card["track"]:
        out.append(f"the run is in the {m['track']} track, the card says {card['track']}")
    if m["chunk"] != card["chunk"]:
        out.append(f"the run's chunk {m['chunk']} is not the card's {card['chunk']}")
    inp = card["inputs"]
    reads = set(m["inputs"])
    if (manifest.TOUCH_INPUT in reads) != inp["touch"]:
        out.append("the run's touch input does not match the card")
    if (protocol.OBS_LIMIT_KEY in reads) != inp["limit"]:
        out.append("the run's limit input does not match the card")
    missing = [c for c in inp["cameras"] if c not in reads]
    if missing:
        out.append(f"the card's cameras {missing} are not among the run's inputs")
    return out


def card_non_headline(card) -> list:
    """Why a model is outside the approved setup on every task; empty when it is inside."""
    why = []
    if card["track"] not in protocol.HEADLINE_TRACKS:
        why.append(f"{card['track']} track")
    if card["recipe"] is not None:
        seeds = sorted(s["seed"] for s in card["seeds"])
        if card["baseline"] and seeds != sorted(protocol.DP_SEEDS):
            why.append(f"training seeds {seeds}, the protocol trains {sorted(protocol.DP_SEEDS)}")
        if card["demos"]["additional_data"]:
            why.append(f"additional data beyond the released demonstrations: {card['demos']['additional_data']}")
    return why


def demos_non_headline(card, task_id) -> list:
    """Why a model's released demonstrations put it outside the approved setup on one task: each set of a task that trains on
    objects this task holds out. PG-T3's set holds G1 and G2, so with it GA-P is no longer held out. Empty when it is
    inside."""
    if card["recipe"] is None:
        return []
    held_out = set(tasks.task(task_id).contract.held_out_objects)
    trained_on = {t.id: t.contract.training_objects for t in tasks.TASKS}       # the sets of PG-T4 to PG-T7 hold no tofu
    why = []
    for s in demo_sets(card["demos"]):
        seen = sorted(held_out.intersection(trained_on.get(s["task"], ())))
        if seen:
            why.append(f"trained on the {s['task']} demonstrations, whose objects {' and '.join(seen)} {task_id} holds "
                       "out of training")
    return why


# ----- Results -----


def _cell(task_id, cell_name):
    t = tasks.task(task_id)
    c = next((c for c in t.cells if c.name == cell_name), None)
    if c is None:
        raise KeyError(f"{task_id} has no cell {cell_name}")
    return t, c


def cell_cards(task_id, cell_name) -> tuple:
    """The force cards a cell's rows use (a re-scoring cell uses those of the cell it reads)."""
    _, c = _cell(task_id, cell_name)
    if c.rows_from is not None:
        return cell_cards(*c.rows_from)
    return tuple(c.objects)


def _species_grade(card) -> tuple:
    """Species and grade of a force card, as the task that declares the object states them."""
    for t in tasks.TASKS:
        for o in t.objects:
            if o.id == card:
                return o.species, o.grade
    raise KeyError(f"no task declares an object {card!r}")


def limit_status(limits_data, task_id, cell_name) -> dict:
    """The limit status of every grade in the cell: {card: {status, role, pilot}} (the site's badge)."""
    out = {}
    for card in cell_cards(task_id, cell_name):
        e = limits.entry(limits_data, *_species_grade(card))
        out[card] = {"status": e["status"], "role": limits.role(e), "pilot": bool(limits_data["pilot"])}
    return out


def headline_cell(task_id, cell_name, status) -> bool:
    """Whether a cell counts in the headline: declared so and, if force-scored, with a scored limit for every grade."""
    _, c = _cell(task_id, cell_name)
    if not c.headline:
        return False
    if c.force_scored:
        return all(s["role"] == limits.ROLE_SCORED for s in status.values())
    return True


def entry_keys(entry) -> tuple:
    """The keys a result entry holds: the common ones and those its task adds."""
    task_id = entry.get("task") if isinstance(entry, dict) else None
    return RESULT_KEYS + tuple(TASK_RESULT_KEYS.get(task_id, {}) if isinstance(task_id, str) else ())


def _rows_frozen(task_id, cell_name) -> int:
    _, c = _cell(task_id, cell_name)
    if c.rows_from is not None:
        return _rows_frozen(*c.rows_from)
    return c.rows


def result_status(card, entry) -> str:
    if card_non_headline(card) or demos_non_headline(card, entry["task"]) or not entry["headline_cell"]:
        return "non-headline"
    full = entry["rows_scored"] == entry["rows_frozen"] and not entry["refused"]
    return "complete" if full else "partial"


def cell_result(card, seed, task_id, cell_name, scorer, verdicts, limits_data, scoring_signature) -> dict:
    """One result from the scorer's verdicts of one checkpoint on one cell.

    `verdicts` holds one entry per record: {row_id, success (bool), non_finite (bool), rollout_signature,
    record_sha256, gpu (the type of graphics card it ran on), and optionally start_setting_id (the row itself when missing), failure: the
    scorer's class of a failed row, and
    force_not_valid (bool): the scorer reported `force not valid`}, or {row_id, refused: <word>} for a record the scorer refused.
    A non-finite row counts as a failure and stays in the denominator (tasks._EARLY_FAILURE_RULE); its class is `non_finite`, and a
    failure the scorer did not class is `unclassified`. A row whose run ended with the policy's own failure (manifest.POLICY_FAILED)
    has no record and stays in the denominator, too: {row_id, start_setting_id, policy_failed: True}, class `policy_error`. A row the
    machine stopped is left out until it has run. A `force not valid` episode is a non-success but not a failure
    (protocol.FORCE_NOT_VALID_COUNTING): it stays in n, is not counted under a failure class, and the rate without these episodes is
    reported beside the rate. A task in TASK_RESULT_KEYS adds its own keys, built from the same verdicts (PG-T3: `grade`).
    A result is from one type of GPU: rows of two are refused, and so is a record that does not say. `gpu_as_declared` says whether it is
    the type our published results are made on (protocol.DECLARED_GPU); both are null when the policy failed in every row.
    """
    ck = next((s["checkpoint_sha256"] for s in card["seeds"] if s["seed"] == seed), None)
    if ck is None:
        raise KeyError(f"{card['name']} has no seed {seed}")
    verdicts = [{**v, "success": False, "non_finite": False, "failure": POLICY_ERROR} if v.get("policy_failed") else v for v in verdicts]
    scored = [v for v in verdicts if not v.get("refused")]
    recorded = [v for v in scored if v.get("failure") != POLICY_ERROR]
    refused = sorted(({"row_id": v["row_id"], "refused": v["refused"]} for v in verdicts if v.get("refused")),
                     key=lambda r: r["row_id"])
    ids = [v["row_id"] for v in verdicts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{task_id} {cell_name}: a row is scored twice")
    gpus = {v.get("gpu") for v in recorded}
    if not all(gpus):
        raise ValueError(f"{task_id} {cell_name}: a record does not name the GPU it was made on")
    if len(gpus) > 1:
        raise ValueError(f"{task_id} {cell_name}: rows from {' and '.join(sorted(gpus))}, and a result is from one type of GPU")
    gpu = next(iter(gpus), None)
    k = sum(bool(v["success"]) and not v["non_finite"] for v in scored)
    n = len(scored)
    fnv = sum(_force_not_valid(v) for v in scored)
    status = limit_status(limits_data, task_id, cell_name)
    entry = {
        "model": card["name"], "seed": seed, "checkpoint_sha256": ck, "task": task_id, "cell": cell_name,
        "scorer": dict(scorer), "rows_frozen": _rows_frozen(task_id, cell_name), "rows_scored": n,
        "refused": refused, "successes": k, "rate": k / n if n else None,
        "interval": list(stats.wilson(k, n)) if n else None,
        "starts": _start_counts(scored),
        "non_finite_rows": sum(bool(v["non_finite"]) for v in scored),
        "force_not_valid_rows": fnv,
        "rate_without_force_not_valid": k / (n - fnv) if n - fnv else None,
        "failures": _failure_counts(scored),
        "limit_status": status,
        "rollout_signatures": sorted({v["rollout_signature"] for v in recorded}),
        "scoring_signature": scoring_signature,
        "records_sha256": signature.signature({"records": {v["row_id"]: v["record_sha256"] for v in recorded}}),
        "gpu": gpu, "gpu_as_declared": gpu_as_declared(gpu),
        "headline_cell": headline_cell(task_id, cell_name, status),
    }
    for key, (build_key, _) in TASK_RESULT_KEYS.get(task_id, {}).items():
        entry[key] = build_key(scored)
    entry["status"] = result_status(card, entry)
    return entry


def gpu_as_declared(gpu):
    """Whether a type of graphics card is the one our published results are made on; None without one."""
    return None if gpu is None else gpu == protocol.DECLARED_GPU


def gpu_notes(body) -> list:
    """A line for every other type of GPU in a results file, to go below a printed table."""
    at = {}
    for e in body["results"]:
        if e["gpu_as_declared"] is False:
            at.setdefault(e["gpu"], set()).add(e["task"])
    return [f"{', '.join(sorted(ids))} ran on {gpu}. The published results are made on {protocol.DECLARED_GPU}, and a row can end another way "
            "on another type." for gpu, ids in sorted(at.items())]


def read_card(path) -> dict:
    """The model card in a file; what is not JSON is refused by the name of the file."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path} is no model card: {exc}") from exc


def left_out(body) -> list:
    """The frozen rows that a results file has no result of, a line for every checkpoint and cell. Such a file agrees with itself, because a
    cell says how many rows it scored; a submitted model runs on every frozen row (docs/eval_protocol.md, section 10)."""
    ran = body["release"]["frozen_sets"]
    cells = [(t, c.name) for t in sorted(ran) for c in tasks.task(t).cells]
    cells += [(tasks.PG_T1.id, c.name) for c in tasks.PG_T1.cells if c.rows_from[0] in ran]
    entries = {(e["model"], e["seed"], e["task"], e["cell"]): e for e in body["results"]}
    out = []
    for card in body["models"]:
        for seed in (s["seed"] for s in card["seeds"]):
            for t, c in cells:
                e = entries.get((card["name"], seed, t, c), {"rows_scored": 0, "refused": []})
                frozen, n, words = _rows_frozen(t, c), e["rows_scored"], sorted({r["refused"] for r in e["refused"]})
                if n < frozen:
                    out.append(f"{card['name']} seed {seed} {t} {c}: no result of {frozen - n} of the {frozen} rows"
                               + (f", {len(e['refused'])} of them with a record that the scorer refused ({', '.join(words)})" if words else ""))
    return out


def _start_counts(scored) -> dict:
    """{start setting: [successes, rows scored]}, what the task score's interval and the shares by start are made of."""
    out = {}
    for v in scored:
        at = out.setdefault(v.get("start_setting_id") or v["row_id"], [0, 0])
        at[0] += bool(v["success"]) and not v["non_finite"]
        at[1] += 1
    return dict(sorted(out.items()))


def _force_not_valid(v) -> bool:
    """Whether a scored row is a `force not valid` episode: a non-success that is not a failure."""
    return bool(v.get("force_not_valid")) and not v["success"] and not v["non_finite"]


def _failure_counts(scored) -> dict:
    counts = {}
    for v in scored:
        if v["non_finite"]:
            c = NON_FINITE
        elif v["success"] or _force_not_valid(v):
            continue
        else:
            c = v.get("failure") or v.get("outcome") or UNCLASSIFIED
        counts[c] = counts.get(c, 0) + 1
    return dict(sorted(counts.items()))


def failure_classes(task_id) -> tuple:
    """The failure classes a task's results may count: its contract's (PG-T1: pgb-t1-v1's), the undecided classes,
    non_finite, policy_error and unclassified. A task whose contract names no class yet allows only the shared ones."""
    if task_id == "PG-T1":
        from .pgb_t1 import CLASSES

        named = tuple(c for c in CLASSES if c not in ("success", NON_FINITE))
    else:
        named = tuple(c for c in tasks.task(task_id).contract.failure_classes if c != NON_FINITE)
    named += tuple(c for c in UNDECIDED_CLASSES if c not in named)
    return named + (POLICY_ERROR, NON_FINITE, UNCLASSIFIED)


def headline_cells(task_id) -> list:
    """The declared headline cells of a task."""
    return [c.name for c in tasks.task(task_id).cells if c.headline]


def _start_groups(task_id) -> list:
    """The declared headline cells of a task, those on the same start settings together, with the rows a start has in each:
    [[(cell name, rows a start), ...], ...]."""
    groups = {}
    for name in headline_cells(task_id):
        _, c = _cell(task_id, name)
        source = _cell(*c.rows_from)[1] if c.rows_from is not None else c
        rows = source.rows // source.start_settings if getattr(source, "start_settings", None) else 1
        groups.setdefault(getattr(source, "starts_from", None) or source.name, []).append((name, rows))
    return list(groups.values())


def _passed_starts(cells) -> dict:
    """{start setting: whether it passes in every row it has} of the `starts` of cells on the same start settings."""
    return {s: all(starts[s][0] == starts[s][1] for starts in cells) for s in sorted(cells[0])}


def _score(groups, resamples=protocol.BOOTSTRAP_RESAMPLES, seed=protocol.BOOTSTRAP_SEED) -> tuple:
    """(score, interval) of groups of cells on the same start settings, each group the _passed_starts of its seeds: a group's share is
    the mean of its seeds' shares, the score that of the groups. The interval resamples the start settings of each group, and a drawn
    start brings every seed. A group in which every start has the same share gives the resampling nothing to vary, as at 0 or 100 %. The
    interval is then put together from one interval of each group (docs/eval_protocol.md section 10): the Wilson interval over the
    start settings for such a group, the mean over its seeds, and the bootstrap interval for the others."""
    shares = [_share_of_seeds(seeds) for seeds in groups]
    draws = _draws(shares, resamples, seed)
    score = float(np.mean([share.mean() for share in shares]))
    if all(np.ptp(share) > 1e-12 for share in shares):
        return score, _percentiles(np.mean(draws, axis=0))
    below = above = 0.0
    for seeds, share, draw in zip(groups, shares, draws):
        lo, hi = _percentiles(draw) if np.ptp(share) > 1e-12 else np.mean([stats.wilson(sum(p.values()), len(p)) for p in seeds], axis=0)
        below, above = below + (share.mean() - lo) ** 2, above + (hi - share.mean()) ** 2
    return score, [max(0.0, float(score - math.sqrt(below) / len(groups))), min(1.0, float(score + math.sqrt(above) / len(groups)))]


def _share_of_seeds(seeds):
    """For each start setting, in the order of their names, the share of the seeds that pass it."""
    return np.mean([[float(passed[s]) for s in sorted(seeds[0])] for passed in seeds], axis=0)


def _draws(shares, resamples, seed) -> list:
    """For each group its mean share in every resample of its start settings."""
    rng = np.random.default_rng(seed)
    return [share[rng.integers(0, len(share), size=(resamples, len(share)))].mean(axis=1) for share in shares]


def _percentiles(draws, level=protocol.INTERVAL_LEVEL) -> list:
    lo, hi = np.quantile(draws, [(1 - level) / 2, 1 - (1 - level) / 2])
    return [float(lo), float(hi)]


def score_difference(task_id, a, b, resamples=protocol.BOOTSTRAP_RESAMPLES, seed=protocol.BOOTSTRAP_SEED) -> tuple:
    """(score of a minus score of b, its interval): the primary comparison of two models (protocol section 10).

    `a` and `b` are {seed: {headline cell: the `starts` of its result entry}}. The start settings are resampled as for the interval of a score, and
    a drawn start brings every seed of both models, so what makes a start hard for both does not widen the interval.
    """
    shares = []
    for group in _start_groups(task_id):
        passed = []
        for model in (a, b):
            if not model:
                raise ValueError("a model without seeds")
            for cells in model.values():
                for name, rows in group:
                    if sum(n for _, n in cells[name].values()) != _rows_frozen(task_id, name) or any(n != rows for _, n in cells[name].values()):
                        raise ValueError(f"{task_id} {name}: a row is missing, and a score waits for every row")
            passed.append([_passed_starts([cells[name] for name, _ in group]) for cells in model.values()])
        if len({frozenset(p) for seeds in passed for p in seeds}) != 1:
            raise ValueError(f"{task_id}: the two models did not run the same start settings")
        shares.append(_share_of_seeds(passed[0]) - _share_of_seeds(passed[1]))
    if not shares:
        raise ValueError(f"{task_id} has no headline cell")
    return float(np.mean([share.mean() for share in shares])), _percentiles(np.mean(_draws(shares, resamples, seed), axis=0))


def task_scores(cards, entries) -> list:
    """One line for every model and task it has results on: {model, task, status, score, interval, starts_passed}.

    A model gets a score when all rows of every headline cell of the task are scored for every seed of its card; a cell that the
    limits file leaves without a force score does not count. A start setting that lacks one of its rows is no failure: like any missing
    row it leaves the task without a score. `starts_passed` lists, for each seed, how many start settings pass in every row they have
    (stats.starts_passed), on the cells whose starts have more than one row; null for the other tasks.
    """
    at = {(e["model"], e["seed"], e["task"], e["cell"]): e for e in entries}
    out = []
    for card in sorted(cards, key=lambda c: c["name"]):
        seeds = [s["seed"] for s in card["seeds"]]
        for task_id, status in model_status(card, entries).items():
            groups, whole, passed = [], True, []
            for group in _start_groups(task_id):
                found = {name: [at.get((card["name"], s, task_id, name)) for s in seeds] for name, _ in group}
                if sum(rows for _, rows in group) > 1:
                    for i, s in enumerate(seeds):
                        mine = [found[name][i] for name, _ in group]
                        rows = [(start, j < k) for e in mine if e for start, (k, n) in e["starts"].items() for j in range(n)]
                        passed.append({"seed": s, **stats.starts_passed(rows, sum(rows for _, rows in group))})
                whole &= all(e and e["rows_scored"] == e["rows_frozen"] for es in found.values() for e in es)
                # Every start setting has all of its rows, in each cell of the group.
                whole &= all(n == rows for name, rows in group for e in found[name] if e for _, n in e["starts"].values())
                whole &= len({frozenset(e["starts"]) for es in found.values() for e in es if e}) == 1
                counted = [es for es in found.values() if all(e and e["headline_cell"] for e in es)]
                if whole and counted:
                    groups.append([_passed_starts([es[i]["starts"] for es in counted]) for i in range(len(seeds))])
            score, interval = _score(groups) if whole and groups else (None, None)
            out.append({"model": card["name"], "task": task_id, "status": status, "score": score, "interval": interval,
                        "starts_passed": passed or None})
    return out


def model_status(card, entries) -> dict:
    """{task: status} for every task the model has results on.

    complete: complete results on every headline cell of the task, for each seed; partial: some missing;
    non-headline: the model is outside the approved setup on the task, or the task has no headline cell.
    """
    mine = [e for e in entries if e["model"] == card["name"]]
    out = {}
    for task_id in sorted({e["task"] for e in mine}):
        if card_non_headline(card) or demos_non_headline(card, task_id) or not headline_cells(task_id):
            out[task_id] = "non-headline"
            continue
        out[task_id] = "complete"
        for s in card["seeds"]:
            for cell_name in headline_cells(task_id):
                e = next((e for e in mine if (e["seed"], e["task"], e["cell"]) == (s["seed"], task_id, cell_name)),
                         None)
                # A cell that is not a headline cell under the release's limits does not hold the model back.
                if e is None or (e["headline_cell"] and e["status"] != "complete"):
                    out[task_id] = "partial"
    return out


def file_status(cards, entries) -> str:
    by_name = {c["name"]: c for c in cards if c["baseline"]}
    for name, task_ids in BASELINE_TASKS.items():
        counted = [t for t in task_ids if headline_cells(t)]
        if not counted:
            continue
        if name not in by_name:
            return "partial"
        st = model_status(by_name[name], entries)
        if any(st.get(t) != "complete" for t in counted):
            return "partial"
    return "complete"


def build(release, cards, entries, benchmark_version) -> dict:
    """The results file from the release block, the model cards and the cell results."""
    body = {
        "format": FORMAT, "format_version": FORMAT_VERSION, "benchmark_version": benchmark_version,
        "release": release, "task_score": task_scores(cards, entries),
        "models": [{**c, "status": model_status(c, entries)} for c in sorted(cards, key=lambda c: c["name"])],
        "results": sorted(entries, key=lambda e: (e["model"], e["seed"], e["task"], e["cell"])),
    }
    body["status"] = file_status(cards, entries)
    return body


def _close(a, b) -> bool:
    return a is None and b is None or (a is not None and b is not None and abs(a - b) <= 1e-12)


def _same(a, b) -> bool:
    """Equal, with floats to 1e-9."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return abs(a - b) <= 1e-9 if _is_number(a) and _is_number(b) else a == b


def problems(data, limits_data=None) -> list:
    """Everything wrong with a results file; with the limits file, the limit statuses are checked against it too."""
    if not isinstance(data, dict):
        return ["the results file is not a mapping"]
    if data.get("format") != FORMAT or data.get("format_version") not in READ_VERSIONS:
        return [f"format must be {FORMAT} {' or '.join(READ_VERSIONS)}: build a file of another version again from its records"]
    out = [f"missing {k}" for k in TOP_KEYS if k not in data]
    out += [f"unknown key {k}" for k in data if k not in (*TOP_KEYS, RENUMBERED)]
    was = data.get(RENUMBERED)
    if RENUMBERED in data and not (isinstance(was, dict) and set(was) == set(RENUMBERED_KEYS) and signature.is_hex64(was["file_sha256"])
                                   and _is_text(was["why"]) and _is_text(was["from"]) and was["from"] != data.get("benchmark_version")):
        out.append(f"{RENUMBERED} must hold {', '.join(RENUMBERED_KEYS)}: another version, the sha256 of the file it was, and a sentence")
    if out:
        return out
    rel = data["release"]
    if not (isinstance(rel, dict) and set(rel) == set(RELEASE_KEYS)):
        return out + [f"release must hold {', '.join(RELEASE_KEYS)}"]
    sets = rel["frozen_sets"]
    if not (isinstance(sets, dict) and sets and all(signature.is_hex64(v) for v in sets.values())):
        out.append("release.frozen_sets must give 64 hex for every task of the file")
        sets = {}
    if rel["scoring_config_hash"] != protocol.SCORING_CONFIG_VALUES_SHA256:
        out.append("release.scoring_config_hash is not the protocol's")
    if limits_data is not None and (rel["limits"] or {}).get("version") != limits_data["version"]:
        out.append("release.limits names another limits file than the one given")

    cards = {}
    for i, c in enumerate(data["models"]):
        stated = c.get("status") if isinstance(c, dict) else None
        card = {k: v for k, v in c.items() if k != "status"} if isinstance(c, dict) else c
        found = card_problems(card)
        out += [f"models[{i}]: {p}" for p in found]
        if found:
            continue
        if data["format_version"] in READ_VERSIONS[:-1] and card["demos"] and "sets" in card["demos"]:
            out.append(f"models[{i}]: demos.sets needs format {FORMAT_VERSION}")
        if card["name"] in cards:
            out.append(f"models[{i}]: {card['name']} appears twice")
        cards[card["name"]] = (card, stated)

    entries = data["results"]
    seen, ran_on = set(), {}
    for i, e in enumerate(entries):
        where = f"results[{i}]"
        if not (isinstance(e, dict) and set(e) == set(entry_keys(e))):
            out.append(f"{where}: must hold exactly {', '.join(entry_keys(e))}")
            continue
        where = f"results[{i}] {e['model']} seed {e['seed']} {e['task']} {e['cell']}"
        key = (e["model"], e["seed"], e["task"], e["cell"])
        if key in seen:
            out.append(f"{where}: appears twice")
        seen.add(key)
        if e["model"] not in cards:
            out.append(f"{where}: no model card")
            continue
        card = cards[e["model"]][0]
        ck = {s["seed"]: s["checkpoint_sha256"] for s in card["seeds"]}
        if ck.get(e["seed"]) != e["checkpoint_sha256"]:
            out.append(f"{where}: checkpoint is not the card's for this seed")
        try:
            frozen_rows = _rows_frozen(e["task"], e["cell"])
        except KeyError as exc:
            out.append(f"{where}: {exc}")
            continue
        if e["rows_frozen"] != frozen_rows:
            out.append(f"{where}: rows_frozen {e['rows_frozen']}, the cell has {frozen_rows}")
        n, k = e["rows_scored"], e["successes"]
        if not (type(n) is int and type(k) is int and 0 <= k <= n and n + len(e["refused"]) <= frozen_rows):
            out.append(f"{where}: needs 0 <= successes <= rows_scored and scored + refused <= rows_frozen")
            continue
        if not _close(e["rate"], k / n if n else None):
            out.append(f"{where}: rate is not successes / rows_scored")
        want = list(stats.wilson(k, n)) if n else None
        if (want is None) != (e["interval"] is None) or (want and not all(_close(a, b) for a, b in
                                                                          zip(want, e["interval"]))):
            out.append(f"{where}: interval is not the Wilson 95 % interval of {k}/{n}")
        starts = e["starts"]
        if not (isinstance(starts, dict) and all(isinstance(v, list) and len(v) == 2 and all(type(x) is int for x in v)
                                                 and 0 <= v[0] <= v[1] and v[1] > 0 for v in starts.values())
                and [sum(v[i] for v in starts.values()) for i in (0, 1)] == [k, n]):
            out.append(f"{where}: starts must give [successes, rows scored] of every start setting, {k} and {n} in all")
        fnv = e["force_not_valid_rows"]
        if not (type(fnv) is int and 0 <= fnv <= n - k):
            out.append(f"{where}: force-not-valid rows are non-successes, so at most rows_scored - successes")
            continue
        if not _close(e["rate_without_force_not_valid"], k / (n - fnv) if n - fnv else None):
            out.append(f"{where}: rate_without_force_not_valid is not successes / (rows_scored - force_not_valid_rows)")
        if not (type(e["non_finite_rows"]) is int and 0 <= e["non_finite_rows"] <= n - k - fnv):
            out.append(f"{where}: non-finite rows are failures, so at most rows_scored - successes - force_not_valid_rows")
        fails = e["failures"]
        if not (isinstance(fails, dict) and all(type(v) is int and v > 0 for v in fails.values())
                and sum(fails.values()) == n - k - fnv):
            out.append(f"{where}: failures must count every failed row once ({n - k - fnv}) under one class each")
        else:
            allowed = failure_classes(e["task"])
            odd = sorted(c for c in fails if c not in allowed)
            if odd:
                out.append(f"{where}: failure classes {odd} are not the task's")
            if fails.get(NON_FINITE, 0) != e["non_finite_rows"]:
                out.append(f"{where}: the non_finite failures differ from non_finite_rows")
        if limits_data is not None and e["limit_status"] != limit_status(limits_data, e["task"], e["cell"]):
            out.append(f"{where}: limit_status is not the limits file's")
        if e["headline_cell"] != headline_cell(e["task"], e["cell"], e["limit_status"]):
            out.append(f"{where}: headline_cell does not follow the cell and its limit roles")
        # A PG-T1 cell re-scores another task's records, so its rollouts and rows are that task's.
        _, c = _cell(e["task"], e["cell"])
        source = c.rows_from[0] if c.rows_from is not None else e["task"]
        if sets and source not in sets:
            out.append(f"{where}: release.frozen_sets does not name the rows of {source}")
        allowed = set((rel["rollout_signatures"] or {}).get(source, {}).values())
        stray = [s for s in e["rollout_signatures"] if s not in allowed]
        if stray:
            out.append(f"{where}: records with rollout signatures not in the release: "
                       f"{[s[:12] for s in stray]}")
        if not signature.is_hex64(e["scoring_signature"]) or not signature.is_hex64(e["records_sha256"]):
            out.append(f"{where}: scoring_signature and records_sha256 must be 64 hex")
        ran = n - (fails.get(POLICY_ERROR, 0) if isinstance(fails, dict) else 0)
        if ran > 0 and not e["rollout_signatures"]:
            out.append(f"{where}: rollout_signatures is empty, and {ran} rows have a record")
        if (e["gpu"] is not None) != (ran > 0) or not (e["gpu"] is None or _is_text(e["gpu"])):
            out.append(f"{where}: gpu must name the type of GPU its records were made on, null when there is no record")
        if e["gpu_as_declared"] is not gpu_as_declared(e["gpu"]):
            out.append(f"{where}: gpu_as_declared does not follow from {e['gpu']} and the declared {protocol.DECLARED_GPU}")
        if e["gpu"] is not None:
            ran_on.setdefault(e["task"], set()).add(str(e["gpu"]))
        if e["status"] != result_status(card, e):
            out.append(f"{where}: status {e['status']!r}, the rules give {result_status(card, e)!r}")
        for key, (_, check_key) in TASK_RESULT_KEYS.get(e["task"], {}).items():
            out += [f"{where}: {p}" for p in check_key(e[key], e)]

    out += [f"the results of {task_id} are from {' and '.join(sorted(types))}: those of one task in a file are from one type of GPU"
            for task_id, types in ran_on.items() if len(types) > 1]
    plain = [e for e in entries if isinstance(e, dict) and set(e) == set(entry_keys(e))]
    for name, (card, stated) in cards.items():
        if stated != model_status(card, plain):
            out.append(f"model {name}: status {stated!r}, the rules give {model_status(card, plain)!r}")
    if data["status"] != file_status([c for c, _ in cards.values()], plain):
        out.append(f"status {data['status']!r}, the rules give {file_status([c for c, _ in cards.values()], plain)!r}")
    if not out and not _same(data["task_score"], task_scores([c for c, _ in cards.values()], plain)):
        out.append("task_score does not follow from the results")
    return out


def load(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    found = problems(data)
    if found:
        raise ValueError(f"{path}: " + "; ".join(found))
    return data
