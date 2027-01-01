"""docs/finetune_public_model_tofu.md against the code: every command of ours has its file or module and its options, and the state columns of
PG-T2 and PG-T3, with and without force input, are those of the code. The options are read from the source, so no GPU, no internet, no
Warp and no LeRobot is needed. LeRobot's own options are held against the README's command. Copies of the page with one thing wrong have
to be caught by the same checks."""

import ast
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from spaceai_benchmark import aggregate, outside, protocol, release, rollout, tasks
from spaceai_benchmark.dp import convert, frames
from spaceai_benchmark.dp.policy import IMAGE_KEYS
from spaceai_benchmark.runner import lerobot_policy, n21_rows

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/spaceai_benchmark"
PAGE = (ROOT / "docs/finetune_public_model_tofu.md").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")
MODELS = {"with": "smolvla-touch", "without": "smolvla-no-touch"}
TRAINERS = {"with": "spaceai_benchmark.dp.lerobot_train", "without": "spaceai_benchmark.dp.lerobot_train_standard"}
TASKS = {"PG-T2": "pg-t2", "PG-T3": "pg-t3"}
CASES = [(task, force) for task in TASKS for force in MODELS]
# Programs that are not ours, with the options the page may give them.
OTHERS = {"git": set(), "cd": set(), "source": set(), "export": set(), "cp": set(), "grep": set(), "mkdir": {"-p"},
          "uv": {"--frozen", "--inexact", "--python", "--extra"}}
MADE = ("data/", "runs/", "outputs/", "submissions/", "demos/", "logs/", ".venv/")      # what the reader's own commands write
OPTION = re.compile(r"(?<![\w-])--[A-Za-z][\w.-]*")


def commands(text) -> list:
    """The commands of the bash blocks, each as its words."""
    blocks = re.findall(r"^```bash\n(.*?)^```", text, flags=re.S | re.M)
    lines = [line for block in blocks for line in block.replace("\\\n", " ").splitlines()]
    return [words for words in (shlex.split(line, comments=True) for line in lines) if words]


def flags(words) -> list:
    return [w.partition("=")[0] for w in words if w.startswith("-")]


def after(words, flag) -> str:
    value, = [words[i + 1] for i, w in enumerate(words) if w == flag]
    return value


def settings(words) -> dict:
    """{option: value} of a command that gives them as --option=value."""
    return dict(w[2:].split("=", 1) for w in words if w.startswith("--"))


def options(path) -> dict:
    """{option: whether it must be given} of a script's argparse calls, read from its source."""
    out = {}
    for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "add_argument":
            must = any(k.arg == "required" and isinstance(k.value, ast.Constant) and k.value.value is True for k in call.keywords)
            out.update({a.value: must for a in call.args if isinstance(a, ast.Constant) and str(a.value).startswith("--")})
    return out


# The README's training command, whichever program it starts: `lerobot-train` or our own.
README_TRAIN, = [c for c in commands(README) if any(w.startswith("--rename_map=") for w in c)]


def script_problems(environment, words) -> list:
    """What is wrong with a call of a shell script of ours: the file, the number of its arguments, the variables set for it."""
    path = ROOT / words[0]
    if not path.is_file():
        return [f"no file {words[0]}"]
    text = path.read_text(encoding="utf-8")
    want = int(re.search(r"\$# -ne (\d+)", text)[1])
    return ([] if len(words) - 1 == want else [f"{words[0]} takes {want} arguments"]) + [
        f"{words[0]} reads no {name}" for name in environment if f"${{{name}:-" not in text]


def command_problems(text) -> list:
    """What the commands of a page name that is not there."""
    out = []
    for words in commands(text):
        n = next(i for i, w in enumerate(words) if not re.match(r"[A-Z_]+=", w))
        environment, words = [w.partition("=")[0] for w in words[:n]], words[n:]
        if words[0].startswith("tools/"):
            out += script_problems(environment, words)
        elif words[0] != "python":
            have = OTHERS.get(words[0])
            out += [f"unknown program {words[0]}"] if have is None else [f"{words[0]} {f}" for f in flags(words) if f not in have]
        elif words[1:3] == ["-m", "pytest"]:
            out += [f"no file {w}" for w in words[3:] if not w.startswith("-") and not (ROOT / w).is_file()]
        else:
            module = words[1] == "-m"
            path = ROOT / "src" / (words[2].replace(".", "/") + ".py") if module else ROOT / words[1]
            if not path.is_file():
                out.append(f"no file for {words[1 + module]}")
                continue
            trains = words[1 + module] in TRAINERS.values()         # these hand every option on to LeRobot
            have = dict.fromkeys(flags(README_TRAIN), True) if trains else options(path)
            out += [f"{path.name} has no {f}" for f in flags(words[2 + module:]) if f not in have]
            out += [f"{path.name} needs {f}" for f, must in have.items() if must and f not in flags(words)]
    return out


def table(text, head) -> list:
    """The rows of the table whose first line begins with `head`, as lists of cells."""
    lines = text.partition(f"\n\n{head}")[2].split("\n\n")[0].splitlines()[2:]
    assert lines, f"no table {head}"
    return [[cell.strip() for cell in line.strip("|").split(" | ")] for line in lines]


def names(cell) -> list:
    return re.findall(r"`([^`]+)`", cell)


def column_problems(text) -> list:
    """Where the table of the state columns differs from the code: the names, their order and their count."""
    out, said = [], {(task, force): (count, names(columns)) for task, force, count, columns in table(text, "| Task | Force input |")}
    if list(said) != CASES:
        out.append(f"the table has the rows {list(said)}")
    for (task, force), (count, columns) in said.items():
        want = frames.state_names(task, touch=force == "with")
        out += [f"{task} {force}: columns {columns}"] if tuple(columns) != want else []
        out += [f"{task} {force}: count {count}"] if count != str(len(want)) else []
    return out


def test_every_command_has_its_file_and_its_options():
    assert command_problems(PAGE) == []


def test_the_state_columns_are_those_of_the_code():
    assert column_problems(PAGE) == []


@pytest.mark.parametrize("right, wrong, said", [
    ("--task PG-T2 --policy ", "--task PG-T2 --track touch --policy ", "run_benchmark.py has no --track"),
    ("--size 320 --inputs", "--resize 320 --inputs", "convert.py has no --resize"),
    ("--policy.chunk_size=16", "--policy.chunk=16", "lerobot_train.py has no --policy.chunk"),
    ("--seeds-trained 1", "", "lerobot_card.py needs --seeds-trained"),
    ("dp.lerobot_train_standard --policy", "dp.lerobot_train_vision --policy", "no file for spaceai_benchmark.dp.lerobot_train_vision"),
    ("python run_benchmark.py", "python run_tofu.py", "no file for run_tofu.py"),
    ("tools/t3_demos.sh frozen", "tools/t4_demos.sh frozen", "no file tools/t4_demos.sh"),
    ("demos/pg-t3 5000 9999", "demos/pg-t3 5000", "tools/t3_demos.sh takes 6 arguments"),
    ("CAMERAS=1 tools", "IMAGES=1 tools", "tools/b6_demos.sh reads no IMAGES")])
def test_a_command_that_is_not_there_is_caught(right, wrong, said):
    assert right in PAGE
    assert said in command_problems(PAGE.replace(right, wrong))


@pytest.mark.parametrize("right, wrong, said", [
    ("| PG-T2 | with | 5 |", "| PG-T2 | with | 6 |", "PG-T2 with: count 6"),
    ("| PG-T3 | without | 5 |", "| PG-T3 | without | 7 |", "PG-T3 without: count 7"),
    ("`limit_n`, `touch_L_n`, `touch_R_n` |", "`limit_n`, `touch_R_n`, `touch_L_n` |", "PG-T2 with: columns"),
    ("`limit_2_n`, `limit_3_n` |", "`limit_2_n` |", "PG-T3 without: columns"),
    ("| PG-T2 | without |", "| PG-T4 | without |", "the table has the rows")])
def test_a_wrong_column_or_count_is_caught(right, wrong, said):
    assert PAGE.count(right) == 1
    assert any(p.startswith(said) for p in column_problems(PAGE.replace(right, wrong)))


def test_the_training_without_force_takes_off_just_the_touch_columns():
    """`drop_touch` itself on the columns of the page. LeRobot's script is a stand-in, so this runs in a process of its own."""
    said = {(task, force): names(columns) for task, force, _, columns in table(PAGE, "| Task | Force input |")}
    code = """
import json, sys, types
import numpy as np
for name in ("lerobot", "lerobot.scripts", "lerobot.scripts.lerobot_train"):
    sys.modules[name] = types.ModuleType(name)
stock = sys.modules["lerobot.scripts"].lerobot_train = sys.modules["lerobot.scripts.lerobot_train"]
for name in ("_preprocess_dataset_batch", "save_checkpoint", "should_save_checkpoint", "update_last_checkpoint", "make_train_eval_datasets"):
    setattr(stock, name, None)
from spaceai_benchmark.dp import lerobot_train_standard as standard
names = json.loads(sys.argv[1])
key = standard.STATE_KEY
meta = types.SimpleNamespace(features={key: {"shape": (len(names),), "names": names}}, stats={key: {"mean": np.arange(len(names))}})
standard.drop_touch(types.SimpleNamespace(repo_id="set", meta=meta))
assert meta.features[key]["shape"] == (len(meta.features[key]["names"]),) == meta.stats[key]["mean"].shape
print(json.dumps(meta.features[key]["names"]))
"""
    for task in TASKS:
        done = subprocess.run([sys.executable, "-c", code, json.dumps(said[task, "with"])], capture_output=True, text=True,
                              env={"PYTHONPATH": str(ROOT / "src")})
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout) == said[task, "without"]


def in_the_slot(columns, task):
    model = SimpleNamespace(state_size=columns, config=SimpleNamespace(type="smolvla", n_action_steps=8), horizon=16, train_seed=0,
                            sha256="b" * 64)
    slot = "spaceai_benchmark.runner.lerobot_policy:from_env"
    policy = lerobot_policy.LeRobotPolicy(model, outside.Episode(task, outside.INSTRUCTIONS[task]))
    return outside.OutsidePolicy(slot, policy)


def test_the_evaluation_takes_all_four_and_gives_them_the_track_of_the_page():
    tracks = dict(zip(MODELS, next(row[1:] for row in table(PAGE, "| What | With force input |") if row[0].startswith("Track"))))
    for task, force, count, _ in table(PAGE, "| Task | Force input |"):
        policy = in_the_slot(int(count), task)
        assert policy.uses_touch == (force == "with")
        assert policy.manifest(code_commit="c")["track"] == names(tracks[force])[0]


def test_two_of_the_four_are_mixed_up_as_the_page_warns():
    count = {(task, force): int(n) for task, force, n, _ in table(PAGE, "| Task | Force input |")}
    assert "**Two of the four have 5 columns" in PAGE and count["PG-T3", "without"] == count["PG-T2", "with"] == 5
    assert in_the_slot(count["PG-T3", "without"], "PG-T2").uses_touch and not in_the_slot(count["PG-T2", "with"], "PG-T3").uses_touch
    for columns, task in ((count["PG-T2", "without"], "PG-T3"), (count["PG-T3", "with"], "PG-T2")):
        with pytest.raises(ValueError, match="state columns;"):
            in_the_slot(columns, task)


# ----- The two tasks and the two models go the same way -----


def step(task, number) -> list:
    """The commands of a step of a task."""
    text = PAGE.partition(f"**{task} step {number}. ")[2]
    assert text, f"{task} has no step {number}"
    return commands(re.split(r"^(?:\*\*PG-T\d step|## )", text, flags=re.M)[0])


def of_model(lines, force) -> list:
    """The commands that name a model, or a program only it uses; `smolvla-touch` is no part of `smolvla-no-touch`."""
    return [words for words in lines if any(MODELS[force] in w for w in words)]


def before_the_training_problems(text) -> list:
    """What is wrong with the install and with step 1 of each task: a command of ours that is not there, or one that the README does not have."""
    readme, install = commands(README), commands(text.partition("## 3. ")[2].partition("## 4. ")[0])
    out = [f"the README has no {' '.join(c)}" for c in install if c not in readme]
    said = [" ".join(c) for c in install]
    out += [f"the install has no {word}" for word in ("git clone", "--extra smolvla", "source ", "spaceai_benchmark.gpu", "export SPACEAI_BENCH_COMMIT=")
            if not any(word in c for c in said)]
    for task, low in TASKS.items():
        get = commands(text.partition(f"**{task} step 1. ")[2].partition(f"**{task} step 2. ")[0])
        out += [] if get == [["python", "-m", "spaceai_benchmark.download", f"{low}-demos", "frozen-tofu"]] else [f"{task} step 1: {get}"]
    return out


def test_the_install_and_the_data_come_before_the_training():
    assert before_the_training_problems(PAGE) == []
    assert all(f"`{low}-demos`" in README for low in TASKS.values())
    for right, wrong in ((" --extra smolvla", ""), ("export SPACEAI_BENCH_COMMIT=$(git rev-parse HEAD)\n", ""),
                         ("python -m spaceai_benchmark.download pg-t2-demos frozen-tofu\n", ""), ("pg-t3-demos frozen-tofu", "pg-t3-demos")):
        assert right in PAGE and before_the_training_problems(PAGE.replace(right, wrong)) != [], right


@pytest.mark.parametrize("task, force", CASES)
def test_the_steps_of_a_model_hand_on_the_same_folders(task, force):
    low, model = TASKS[task], MODELS[force]
    data = f"data/{convert.FROM_RELEASED[task]}_touch"
    train, = of_model(step(task, 3), force)
    given = settings(train)
    assert train[1:3] == ["-m", TRAINERS[force]]
    assert (given["dataset.root"], given["output_dir"], given["job_name"]) == (data, f"outputs/{low}/{model}", f"{low}-{model}")

    export, trial, look, run = of_model(step(task, 4), force)
    assert export == ["export", f"SPACEAI_POLICY={given['output_dir']}/checkpoints/last/pretrained_model", f"SPACEAI_POLICY_NAME={model}"]
    assert after(run, "--task") == after(trial, "--task") == task and "--rows" not in run
    assert after(run, "--policy") == after(trial, "--policy") == "spaceai_benchmark.runner.lerobot_policy:from_env"
    assert after(trial, "--rows") in rollout.task_rows(ROOT / "frozen", task) and after(trial, "--out") != after(run, "--out")
    assert look[-1] == f"{after(trial, '--out')}/{aggregate.RECORDS}/run_manifest.json"

    card, build = of_model(step(task, 5), force)[:2]
    assert (after(card, "--runs"), after(card, "--train"), after(card, "--data")) == (after(run, "--out"), given["output_dir"], data)
    assert after(run, "--out") == f"{after(build, '--runs')}/{model}/seed-{given['seed']}"
    assert after(build, "--task") == task and after(build, "--cards") == after(card, "--out")
    assert after(build, "--limits") == after(run, "--limits") == after(trial, "--limits") == release.LIMITS_FILE

    made, copy = of_model(step(task, 6), force)
    assert made[-1] == f"submissions/{model}" and copy[1:] == [after(build, "--out"), f"submissions/{model}/results_{low}.json"]
    assert ["python", "-m", "pytest", "-q", "tests/test_submissions.py"] in step(task, 6)


def test_with_and_without_force_differ_in_what_the_table_says_and_nothing_else():
    for task in TASKS:
        for number in (3, 4, 5, 6):
            one, other = (of_model([[w for w in words] for words in step(task, number) if "spaceai_benchmark.compare" not in words], force)
                          for force in MODELS)
            as_other = json.loads(json.dumps(one).replace(MODELS["with"], MODELS["without"]).replace(
                f'"{TRAINERS["with"]}"', f'"{TRAINERS["without"]}"'))
            assert one and as_other == other
    row = {what: dict(zip(MODELS, cells)) for what, *cells in table(PAGE, "| What | With force input |")}
    for force in MODELS:
        train, = of_model(step("PG-T2", 3), force)
        export, _, _, run = of_model(step("PG-T2", 4), force)
        environment = dict(w.split("=", 1) for w in export[1:])
        said = {what: names(cells[force])[0] for what, cells in row.items()}
        assert said.pop("Track in the records and the card") in protocol.TRACKS
        assert said == {"Training program": train[2], "`--output_dir`": settings(train)["output_dir"], "`--job_name`": settings(train)["job_name"],
                        "`SPACEAI_POLICY`": environment["SPACEAI_POLICY"], "`SPACEAI_POLICY_NAME`": environment["SPACEAI_POLICY_NAME"],
                        "`--out` of `run_benchmark.py`": after(run, "--out")}


def test_the_training_has_the_values_of_the_readme():
    own = ("dataset.repo_id", "dataset.root", "output_dir", "job_name")
    want = {k: v for k, v in settings(README_TRAIN).items() if k not in own}
    assert list(json.loads(want["rename_map"])) == list(IMAGE_KEYS.values())
    for task, force in CASES:
        train, = of_model(step(task, 3), force)
        assert {k: v for k, v in settings(train).items() if k not in own} == want


def test_the_runs_of_your_own_are_made_and_converted_for_the_right_task():
    lines = commands(PAGE.partition("## 7. ")[2])
    for task, low in TASKS.items():
        turn, = [c for c in lines if "spaceai_benchmark.dp.convert" in c and f"demos/{low}/runs" in c]
        assert (after(turn, "--kept"), after(turn, "--size")) == (f"demos/{low}/kept.json", str(protocol.IMAGE_HEIGHT))
        assert after(turn, "--inputs").split(",") == ["touch", "vision"]
        assert all(f"{after(turn, '--out')}/{convert.dataset_name(kind, task)}" in PAGE for kind in convert.VARIANTS)
    t2, t3 = ([w for w in c if "=" not in w] for c in lines if any(w.startswith("tools/") for w in c))
    assert Path(t2[1]).stem in tasks.PG_T2.contract.training_objects
    assert all((ROOT / t3[1] / f"{grade}.toml").is_file() for grade in n21_rows.PG_T3_GRADES)
    assert tuple(map(int, t3[-2:])) == protocol.demo_seed_band("PG-T3")
    assert all((ROOT / f).is_file() for f in (*t2[1:4], *t3[2:4]))


def test_the_counts_of_demonstrations_and_rows_are_those_of_the_code():
    for task, demos in (("PG-T2", protocol.DEMO_COUNT_PG_T2), ("PG-T3", protocol.DEMO_COUNT_PG_T3_PER_GRADE * len(n21_rows.PG_T3_GRADES))):
        text = PAGE.partition(f"**{task} step 1. ")[2]
        assert re.search(r"(\d+) demonstrations", text)[1] == str(demos)
        assert re.search(r"all (\d+) rows", text)[1] == str(len(rollout.task_rows(ROOT / "frozen", task)))


# ----- The text around the commands -----


def test_the_page_says_what_the_force_input_is():
    said, = [" ".join(p.split()) for p in PAGE.split("\n\n") if p.startswith("**Force input** here means")]
    assert "real gripper can measure it too" in said and "not the true force of the simulation" in said
    assert re.search(r"noise of ([\d.]+) N, rounds to steps of ([\d.]+) N", said).groups() == (
        str(protocol.TOUCH_NOISE_SIGMA_N), str(protocol.TOUCH_QUANTUM_N))
    assert protocol.TOUCH_DELAY_POLICY_STEPS == 1 and "one policy step late" in said


def test_the_options_paths_and_functions_named_in_the_text_are_there():
    text = re.sub(r"^```.*?^```", "", PAGE, flags=re.S | re.M)
    ours = [SRC / f for f in ("dp/convert.py", "lerobot_card.py", "aggregate.py", "runner/demos.py")] + [ROOT / "run_benchmark.py"]
    known = {f for path in ours for f in options(path)} | set(flags(README_TRAIN))
    assert [f for f in OPTION.findall(text) if f not in known] == []
    paths = {w for w in names(text) if re.fullmatch(r"[\w./-]+\.(py|sh|md|json|toml)", w) and not w.startswith(MADE)
             and w not in ("kept.json",)}
    assert len(paths) > 10 and sorted(p for p in paths if not (ROOT / p).exists() and not (SRC / p).exists()) == []
    for _, where, _ in table(PAGE, "| Step | Where |"):
        file, *functions = names(where)
        have = {n.name for n in ast.walk(ast.parse((SRC / file).read_text(encoding="utf-8"))) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        assert functions and set(functions) <= have


def test_the_messages_it_quotes_are_in_the_file_it_names():
    quoted = 0
    for _, message, where, _ in table(PAGE, "| Step | What you see |"):
        if not names(where):
            continue
        path = next(p for p in (ROOT / names(where)[0], SRC / names(where)[0]) if p.is_file())
        source, said = path.read_text(encoding="utf-8"), names(message)[0]
        if said == "has no touch_L_n, touch_R_n":           # put together from the names of the columns
            assert said.endswith(", ".join(frames.TOUCH_NAMES))
            said = "has no {', '.join(frames.TOUCH_NAMES)}"
        assert said in source, said
        quoted += 1
    assert quoted > 8


def pinned_keys() -> set:
    """The keys run_benchmark.run() holds a folder of --out to: the dict it calls `pinned`."""
    tree = ast.parse((ROOT / "run_benchmark.py").read_text(encoding="utf-8"))
    run, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run"]
    value, = [n.value for n in ast.walk(run) if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == ["pinned"]]
    return {k.value for k in value.keys}


def pin_problems(text) -> list:
    """Where the row of 'belongs to another evaluation' gives other causes than the keys the code compares."""
    row, = [r for r in table(text, "| Step | What you see |") if "belongs to another evaluation" in r[1]]
    said = set(names(row[3])) - {"--out"}
    plain = re.sub(r"`[^`]+`", "", row[3])
    out = [f"causes {sorted(said)}, the code compares {sorted(pinned_keys())}"] if said != pinned_keys() else []
    return out + (["gives the name as a cause"] if re.search(r"\bname\b", plain.replace("model name is not one of them", "")) else [])


def test_another_evaluation_is_said_for_just_the_keys_the_code_compares():
    assert "SPACEAI_POLICY_NAME" not in str(pinned_keys()) and pin_problems(PAGE) == []
    row, = [line for line in PAGE.splitlines() if "belongs to another evaluation" in line]
    for wrong in (" | another checkpoint, name or commit than the first time: a new `--out` |",
                  " | another `task` or `checkpoint_sha256` than the first time: a new `--out` |",
                  " | another `task`, `policy`, `commit`, `frozen_set_sha256`, `limits_sha256`, `mesh_sha256`, `checkpoint_sha256` or name: a new `--out` |"):
        bad = PAGE.replace(row, row.rsplit(" | ", 1)[0] + wrong)
        assert bad != PAGE and pin_problems(bad) != [], wrong
