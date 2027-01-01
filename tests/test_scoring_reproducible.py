"""The same records give the same scores on any computer: PG-T1 to PG-T3, scored by the commands of the README.

Each task has one small run whose rows partly succeed and partly fail, made of the records of the scorers' own tests on the frozen rows of
this repository. It is scored once as it is and then again: a second time, with the files made and listed in other orders, in processes with
other hash seeds, after other global random seeds, and from another folder under another name. What is compared is the whole results file,
the scorer's report and its line of every row, and those of PG-T1, which scores the rows of PG-T2 and PG-T3 again.

Nothing is left out of the comparison, and no number has a tolerance: these files hold no time and no path, and the sums in them do not
depend on the order of the files. If a time or a path is ever added, leave out that one key by name, here, with the reason.

Only a few rows of a run have a record. The others say that their policy failed, which counts as a failure and needs no record, so every row
is there, and the score and its bootstrap interval are computed as for a whole run. No task needs a graphics card to be scored.
"""

import functools
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from spaceai_benchmark import aggregate, frozen, pgb_t2_report, protocol, results, rollout  # noqa: E402
from spaceai_benchmark.runner import manifest as run_manifest  # noqa: E402

import test_pgb_t2 as t2  # noqa: E402
import test_pgb_t3 as t3  # noqa: E402
from test_aggregate import CARD  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRESS = ROOT / "limits/limits_20261224_press.json"      # the limits file the README names
FROZEN = ROOT / "frozen"
ALL = pytest.mark.parametrize("task_id", ("PG-T2", "PG-T3"))
CHECKPOINT = CARD["seeds"][0]["checkpoint_sha256"]


# ----- One run of each task -----


# {cell: {place of the row in the cell: how write_t2 or write_t3 makes its record}}. The grades of the rows are G3 in Train of PG-T2, G1, G2, G1
# in GA-P, and G1, G2, G3 in turn in PG-T3; their limits 1.0, 2.5 and 3.4 N, and a hold passes from 60 % of the limit on.
FOUR = [(200, 205, 0.3), (210, 215, 0.3), (220, 225, 0.3)]      # three touches before the grip: one contact too many
RECORDS = {
    "PG-T2": {"train": {0: {"grip": 2.5}, 1: {"grip": 2.5, "kind": "not_valid"}, 2: {"grip": 3.6}, 3: {"grip": 2.7}},
              "train_half": {0: {"grip": 1.3}, 1: {"grip": 1.3}, 3: {"grip": 0.6}},
              "ga_p": {0: {"grip": 0.8}, 1: {"grip": 0.8}, 2: {"grip": 0.7}}, "ga_s": {0: {"grip": 2.5}}},
    "PG-T3": {"train": {0: {"grip": 0.8, "grade_guess": 0}, 1: {"grip": 2.0, "grade_guess": 1}, 2: {"grip": 2.5, "grade_guess": 1},
                        3: {"grip": 0.8, "touches": FOUR}, 4: {"grip": 2.2}, 5: {"grip": 1.1, "grade_guess": 0}},
              "ga_s": {0: {"grip": 0.8}, 1: {"grip": 2.0, "touches": FOUR}}},
}


def card_of(task_id) -> dict:
    """The model card of the run; the policy of PG-T3 reads the touch, as the records of its tests do."""
    if task_id == "PG-T3":
        return {**CARD, "track": "touch", "inputs": {**CARD["inputs"], "touch": True}}
    return CARD


def manifest_of(task_id) -> dict:
    touch = [run_manifest.TOUCH_INPUT] if task_id == "PG-T3" else []
    return t2.manifest(policy="mine", checkpoint_sha256=CHECKPOINT, track=card_of(task_id)["track"],
                       inputs=["sim_time_s", "robot.gripper_width_m", protocol.OBS_LIMIT_KEY, *touch])


def make_tofu(task_id, folder):
    """What run_benchmark.py leaves: the records with their manifest, and a FAILED for each row its policy failed on."""
    records, runs = folder / aggregate.RECORDS, folder / aggregate.RUNS
    records.mkdir(parents=True)
    (records / run_manifest.FILE_NAME).write_text(json.dumps(manifest_of(task_id)), encoding="utf-8")
    signatures = rollout.release_signatures(FROZEN, PRESS, task_ids=(task_id,))[task_id]
    given = rollout.release_limits(PRESS, task_id)
    for c in json.loads((FROZEN / "manifest.json").read_text(encoding="utf-8"))["cells"]:
        if c["task"] != task_id:
            continue
        for k, row in enumerate(frozen.read_rows(FROZEN / task_id.lower() / c["rows_file"]["file"], c["rows_file"])):
            how = RECORDS[task_id][c["cell"]].get(k)
            if how is None:
                (runs / row["row_id"]).mkdir(parents=True)
                (runs / row["row_id"] / "FAILED").write_text(f"{run_manifest.POLICY_FAILED}\n", encoding="utf-8")
                continue
            of = row["card_id"] + (f" at {row['given_share']:g}" if row.get("given_share") else "")
            (t2.write_t2 if task_id == "PG-T2" else t3.write_t3)(
                records, uid=row["row_id"], cell=c["cell"], row_id=row["row_id"], rollout_signature=signatures[of],
                limits_version="20261224_press", **given[of], **{key: row[key] for key in (*t2.ROW_HASHES, "axis_scale")}, **how)


def make(task_id, runs):
    """The run of a task in `runs`, as the README's step 4 leaves it, with its card."""
    runs.mkdir(parents=True)
    (runs / "mine.json").write_text(json.dumps(card_of(task_id)), encoding="utf-8")
    make_tofu(task_id, runs / "mine/seed-0")


# ----- Scoring it -----


@functools.lru_cache(maxsize=None)
def run_benchmark():
    spec = importlib.util.spec_from_file_location("run_benchmark", ROOT / "run_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(task_id, runs) -> dict:
    """{file: what it holds} of all that scoring `runs` writes, by the command that the README gives for the task."""
    runs = Path(runs)
    out, seed = runs / "results.json", runs / "mine/seed-0"
    said = ["--task", task_id, "--runs", str(runs), "--cards", str(runs / "mine.json"), "--out", str(out)]
    aggregate.main([*said, "--limits", str(PRESS), "--frozen", str(FROZEN)])
    made = {"results": json.loads(out.read_text(encoding="utf-8"))}
    # The last step of run_benchmark.py, which writes the reports and the line of every row.
    run_benchmark().score(SimpleNamespace(task=task_id, out=seed, frozen=FROZEN, limits=PRESS))
    for path in sorted(seed.glob("pgb_*")):
        text = path.read_text(encoding="utf-8")
        made[path.name] = [json.loads(line) for line in text.splitlines()] if path.suffix == ".jsonl" else json.loads(text)
    return made


def differences(a, b, at="") -> list:
    """Every place where two files differ: in a value, a type, the last digit of a number, or the order of rows and keys."""
    if type(a) is not type(b):
        return [f"{at}: {a!r} and {b!r}"]
    if isinstance(a, dict):
        if list(a) != list(b):
            return [f"{at}: the keys {list(a)} and {list(b)}"]
        return [d for k in a for d in differences(a[k], b[k], f"{at}/{k}")]
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{at}: {len(a)} and {len(b)} entries"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{at}/{i}")]
    return [] if a == b or (a != a and b != b) else [f"{at}: {a!r} and {b!r}"]       # nan is nan


def backwards(names) -> list:
    return sorted(names, reverse=True)


def mixed(names) -> list:
    return sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())


ORDERS = pytest.mark.parametrize("order", (backwards, mixed), ids=lambda f: f.__name__)


def lay(made, runs, order=sorted) -> Path:
    """A copy of the run `made`, its files made one after another in the given order of their names. A file is copied whole, so the steps
    inside a record stay as they are."""
    for name in order([p.relative_to(made).as_posix() for p in made.rglob("*") if p.is_file()]):
        (runs / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(made / name, runs / name)
    return runs


def list_in(order, monkeypatch):
    """Every way of listing a folder gives its entries in `order`. The file system decides that order, so a test cannot count on the one
    it gets; whoever scores must not either."""
    scandir, listdir, glob, rglob, iterdir = os.scandir, os.listdir, Path.glob, Path.rglob, Path.iterdir

    class Listed(list):
        """What os.scandir returns: entries, in a with block or not."""
        __enter__, __exit__, close = lambda self: self, lambda self, *a: None, lambda self: None

    def ordered(paths, root):
        by = {p.relative_to(root).as_posix(): p for p in paths}
        return iter([by[n] for n in order(list(by))])

    def scan(path="."):
        with scandir(path) as found:
            by = {os.fsdecode(e.name): e for e in found}
        return Listed(by[n] for n in order(list(by)))

    monkeypatch.setattr(os, "scandir", scan)
    monkeypatch.setattr(os, "listdir", lambda path=".": order(listdir(path)))
    monkeypatch.setattr(Path, "glob", lambda self, *a, **kw: ordered(glob(self, *a, **kw), self))
    monkeypatch.setattr(Path, "rglob", lambda self, *a, **kw: ordered(rglob(self, *a, **kw), self))
    monkeypatch.setattr(Path, "iterdir", lambda self: ordered(iterdir(self), self))


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The run of a task, never scored in place, and what scoring a copy of it gives; made once a task."""
    @functools.lru_cache(maxsize=None)
    def of(task_id):
        folder = tmp_path_factory.mktemp(task_id)
        make(task_id, folder / "made")
        lay(folder / "made", folder / "runs")
        return folder / "made", folder / "runs", score(task_id, folder / "runs")

    return of


# ----- The run says something -----


@ALL
def test_the_run_has_successes_failures_and_a_score_with_an_interval(task_id, made):
    """Otherwise equal files would say little: nothing is refused, every row counts, and the interval comes from the bootstrap."""
    body = made(task_id)[2]["results"]
    mine = [e for e in body["results"] if e["task"] == task_id]
    assert all(e["rows_scored"] == e["rows_frozen"] and not e["refused"] for e in body["results"])
    assert sum(e["successes"] for e in mine) > 1 and all(e["interval"][0] < e["rate"] < e["interval"][1] for e in mine)
    assert len({c for e in mine for c in e["failures"]} - {results.POLICY_ERROR}) >= 2
    said = next(s for s in body["task_score"] if s["task"] == task_id)
    assert 0 < said["interval"][0] + said["interval"][1] and said["interval"][0] <= said["score"] <= said["interval"][1]
    assert 0 < said["score"] < 1


# ----- The five comparisons -----


@ALL
def test_scored_twice(task_id, made):
    _, runs, first = made(task_id)
    assert differences(first, score(task_id, runs)) == []


@ALL
@ORDERS
def test_records_made_and_listed_in_another_order(task_id, order, made, tmp_path, monkeypatch):
    source, _, first = made(task_id)
    runs = lay(source, tmp_path / "runs", order)
    list_in(order, monkeypatch)
    assert differences(first, score(task_id, runs)) == []


def in_a_process(code, hash_seed, *args) -> str:
    """What `code` prints in a Python of its own with that hash seed."""
    path = os.pathsep.join([str(ROOT / "src"), str(ROOT / "tests"), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    done = subprocess.run([sys.executable, "-c", code, *map(str, args)], env={**os.environ, "PYTHONPATH": path, "PYTHONHASHSEED": hash_seed},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


SCORE = """import json, sys
from pathlib import Path
import test_scoring_reproducible as case
Path(sys.argv[3]).write_text(json.dumps(case.score(*sys.argv[1:3])), encoding="utf-8")"""


@ALL
@pytest.mark.parametrize("hash_seed", ("0", "1"))
def test_scored_in_a_process_with_another_hash_seed(task_id, hash_seed, made, tmp_path):
    source, _, first = made(task_id)
    in_a_process(SCORE, hash_seed, task_id, lay(source, tmp_path / "runs"), tmp_path / "said.json")
    assert differences(first, json.loads((tmp_path / "said.json").read_text(encoding="utf-8"))) == []


def drawn() -> tuple:
    """The state of the global generators of random and numpy, which every draw from them changes."""
    _, key, *rest = np.random.get_state()
    return random.getstate(), key.tobytes(), rest


@pytest.fixture
def global_seed():
    """Sets the global seeds of random and numpy, and puts the state of both back afterwards."""
    was = random.getstate(), np.random.get_state()

    def seed(n):
        random.seed(n)
        np.random.seed(n)

    yield seed
    random.setstate(was[0])
    np.random.set_state(was[1])


@ALL
@pytest.mark.parametrize("seed", (0, 12345))
def test_scored_after_another_global_random_seed(task_id, seed, made, global_seed, monkeypatch):
    """The same files, and no use of the global generators at all, nor of one without a seed. The interval of a score moves in steps of a
    row, so other draws often end on the same one, and equal files alone would not show that a scorer had drawn them."""
    _, runs, first = made(task_id)
    own, asked = np.random.default_rng, []
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: asked.append(seed) or own(seed))
    global_seed(seed)
    before = drawn()
    assert differences(first, score(task_id, runs)) == []
    assert drawn() == before and None not in asked
    assert protocol.BOOTSTRAP_SEED in asked       # the bootstrap ran, and with its declared seed


@ALL
def test_scored_from_another_folder_under_another_name(task_id, made, tmp_path, monkeypatch):
    source, _, first = made(task_id)
    lay(source, tmp_path / "somebody else's computer/my runs")
    monkeypatch.chdir(tmp_path / "somebody else's computer")
    assert differences(first, score(task_id, "my runs")) == []


# ----- The comparison finds what it is there for -----


def test_the_comparison_sees_the_last_digit_the_type_and_the_order():
    rate = 1 / 3
    assert differences({"a": [rate, float("nan"), None]}, {"a": [rate, float("nan"), None]}) == []
    assert differences({"a": [rate]}, {"a": [float(np.nextafter(rate, 1))]}) == ["/a/0: 0.3333333333333333 and 0.33333333333333337"]
    for a, b in ((1, 1.0), (1, True), ([1, 2], [2, 1]), ([1], [1, 1]), ({"a": 1, "b": 2}, {"b": 2, "a": 1}), (0.0, None)):
        assert differences(a, b)


def test_a_scorer_that_reads_the_records_as_they_are_listed_is_found(made, tmp_path, monkeypatch):
    """The scorer of PG-T2 without its sorting: its rows come in the order of the folder."""
    source, _, first = made("PG-T2")
    runs = lay(source, tmp_path / "runs", backwards)
    monkeypatch.setattr(pgb_t2_report, "sorted", lambda entries, **kw: list(entries), raising=False)
    list_in(backwards, monkeypatch)
    found = differences(first, score("PG-T2", runs))
    assert any(d.startswith("/pgb_t2_episodes.jsonl/0/row_id: ") for d in found)


def test_an_interval_drawn_from_the_global_random_numbers_is_found(made, monkeypatch, global_seed):
    """The bootstrap of the score with numpy's global generator in place of its own: the interval moves, the score does not."""
    _, runs, _ = made("PG-T2")
    monkeypatch.setattr(results, "_draws", lambda shares, resamples, seed: [
        share[np.random.randint(0, len(share), size=(20, len(share)))].mean(axis=1) for share in shares])       # few, so that they differ
    # The check of the file draws once more, and would stop it.
    monkeypatch.setattr(results, "problems", lambda *a: [])
    said = []
    for seed in (0, 12345):
        global_seed(seed)
        before = drawn()
        said.append(score("PG-T2", runs))
        assert drawn() != before
    found = differences(*said)
    assert found and all("/interval/" in d.partition(":")[0] for d in found)


def test_an_order_that_follows_the_hash_seed_is_found():
    code = "import json; print(json.dumps(list({f'pg-t2-train-{i:03d}' for i in range(64)})))"
    zero, again, one = (json.loads(in_a_process(code, seed)) for seed in ("0", "0", "1"))
    assert differences(zero, again) == [] and differences(zero, one) and sorted(zero) == sorted(one)


def test_a_path_in_the_results_is_found(made, tmp_path, monkeypatch):
    source, _, _ = made("PG-T2")
    build = aggregate.build
    monkeypatch.setattr(aggregate, "build", lambda task_id, runs, *a: {**build(task_id, runs, *a), "benchmark_version": str(runs)})
    a, b = (score("PG-T2", lay(source, tmp_path / name)) for name in ("a", "b"))
    assert [d.partition(":")[0] for d in differences(a, b)] == ["/results/benchmark_version"]
