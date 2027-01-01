"""docs/finetune_other_models_tofu.md (ACT and pi0.5 on PG-T2 and PG-T3, with and without force input; what GR00T N1.7 needs) against
LeRobot 0.7.0 and the benchmark's programs.

    python -m pytest -q tests/test_finetune_other_models_tofu.py

The commands are taken out of the bash blocks of the page, and:
(1) every training command is started in a child process through the program's real entry point, with LeRobot's `train` replaced by a
    check: the arguments are parsed into `TrainPipelineConfig` by `parser.wrap()`, `validate()` is called, and every option has to be
    taken. Every option but three has to reach the parsed config with the page's value: `--dataset.root` and `--output_dir` become
    folders under a temporary directory (their page values are checked apart, against the other commands of the step), and
    `--policy.device=cuda` may become `cpu` on a computer without a GPU. Nothing is trained or downloaded; `--policy.pretrained_path` is
    only parsed, not loaded.
(2) the commands of a model with and without force input differ only in the training program and in the names of the model, its folders
    and its job;
(3) every option of the evaluation, card and results commands is one the program has, read from its argparse calls.
Copies of the commands with one thing wrong have to fail the same checks. What the page says of a GR00T N1.7 is
reproduced with a small action head built by LeRobot's own code.

The checks that need LeRobot skip, saying why, in a Python without it; the extra `smolvla` brings LeRobot 0.7.0. The action head needs `diffusers`
too, which the extra `dp` brings.
"""

import ast
import dataclasses
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from spaceai_benchmark import aggregate, outside, protocol, release, rollout
from spaceai_benchmark.dp import frames
from spaceai_benchmark.dp.policy import IMAGE_KEYS, STATE_KEY
from spaceai_benchmark.runner import lerobot_policy, manifest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/spaceai_benchmark"
PAGE = (ROOT / "docs/finetune_other_models_tofu.md").read_text(encoding="utf-8")
FLAT = " ".join(PAGE.split())
SMOLVLA_PAGE = (ROOT / "docs/finetune_public_model_tofu.md").read_text(encoding="utf-8")
TASKS = {"PG-T2": "pg-t2", "PG-T3": "pg-t3"}
MODELS = {"act": "ACT", "pi05": "π0.5"}
FORCES = {"with": "touch", "without": "no-touch"}
TRAINERS = {"with": "spaceai_benchmark.dp.lerobot_train", "without": "spaceai_benchmark.dp.lerobot_train_standard"}
CASES = [(task, model, force) for task in TASKS for model in MODELS for force in FORCES]
SLOT = "spaceai_benchmark.runner.lerobot_policy:from_env"
OTHERS = {"git": set(), "cd": set(), "source": set(), "export": set(), "grep": set(), "uv": {"--frozen", "--python", "--extra"}}
TEMPORARY = ("--dataset.root", "--output_dir")      # put under a temporary folder for the parse

HAVE_LEROBOT = importlib.util.find_spec("lerobot") is not None
needs_lerobot = pytest.mark.skipif(
    not HAVE_LEROBOT,
    reason=f"LeRobot is not installed in {sys.executable}: run this file with a Python that has LeRobot "
           f"{protocol.DP_LEROBOT_VERSION}, which the extra `smolvla` brings")


# ----- Reading the page -----


def commands(text) -> list:
    """The commands of the bash blocks, each as its words."""
    blocks = re.findall(r"^```bash\n(.*?)^```", text, flags=re.S | re.M)
    lines = [line for block in blocks for line in block.replace("\\\n", " ").splitlines()]
    return [words for words in (shlex.split(line, comments=True) for line in lines) if words]


def settings(words) -> dict:
    return dict(w[2:].split("=", 1) for w in words if w.startswith("--") and "=" in w)


def after(words, flag) -> str:
    value, = [words[i + 1] for i, w in enumerate(words) if w == flag]
    return value


def name(model, force) -> str:
    return f"{model}-{FORCES[force]}"


def step(text, task, number, model=None) -> list:
    """The commands of a step of a task, for one model where the step is written once a model."""
    head = f"**{task} step {number}, {MODELS[model]}. " if model else f"**{task} step {number}. "
    rest = text.partition(head)[2]
    assert rest, f"the page has no {head}"
    return commands(re.split(r"^(?:\*\*PG-T\d step|## )", rest, flags=re.M)[0])


def of_model(lines, model, force) -> list:
    """The commands that name one model; `act-touch` is no part of `act-no-touch`."""
    return [words for words in lines if any(name(model, force) in w for w in words)]


def training_commands(text) -> dict:
    """{(task, model, force): (program, its arguments)} of the page's training commands, by their job name."""
    out = {}
    for words in commands(text):
        if words[:2] == ["python", "-m"] and words[2] in TRAINERS.values():
            job = settings(words)["job_name"]
            key, = [c for c in CASES if job == f"{TASKS[c[0]]}-{name(*c[1:])}"]
            assert key not in out, f"two commands train {job}"
            out[key] = (words[2], words[3:])
    return out


def options(path) -> dict:
    """{option: whether it must be given} of a program's argparse calls, read from its source."""
    out = {}
    for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "add_argument":
            must = any(k.arg == "required" and isinstance(k.value, ast.Constant) and k.value.value is True for k in call.keywords)
            out.update({a.value: must for a in call.args if isinstance(a, ast.Constant) and str(a.value).startswith("--")})
    return out


TRAINING = training_commands(PAGE)


def test_the_page_has_a_training_command_for_each_model_task_and_force_input_and_none_for_groot():
    assert sorted(TRAINING) == sorted(CASES)
    for (task, model, force), (program, args) in TRAINING.items():
        assert program == TRAINERS[force]
        assert f"--policy.type={model}" in args
    assert not [w for words in commands(PAGE) for w in words if "groot" in w.lower()], "the page gives no command for GR00T"


# ----- (1) LeRobot's parser takes every option of the training commands -----


CHECK = r'''
import importlib, json, sys, tempfile
from pathlib import Path

import lerobot
from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.scripts import lerobot_train as _lt

program, args, temporary = json.loads(sys.argv[1])
tmp = Path(tempfile.mkdtemp())
given, argv = {}, []
for arg in args:
    key, _, value = arg.partition("=")
    if key in temporary:
        value = str(tmp / key.strip("-").replace(".", "_"))
    else:
        given[key[2:]] = value
    argv.append(f"{key}={value}")
sys.argv = [program, *argv]


def lookup(cfg, dotted):
    for part in dotted.split("."):
        cfg = cfg[part] if isinstance(cfg, dict) else getattr(cfg, part)
    return cfg


def same(parsed, text):
    if isinstance(parsed, bool):
        return parsed == {"true": True, "false": False}.get(text.lower())
    if isinstance(parsed, (int, float)):
        return parsed == type(parsed)(text)
    if isinstance(parsed, dict):
        return parsed == json.loads(text)
    return str(parsed) == text or str(parsed) == f"torch.{text}"     # a torch.dtype prints as torch.bfloat16


@parser.wrap()
def check(cfg: TrainPipelineConfig):
    cfg.validate()
    landed = {}
    for key, text in given.items():
        parsed = lookup(cfg, key)
        # LeRobot switches an unavailable device to the CPU while it parses; that is this computer, not the command.
        ok = same(parsed, text) or (key == "policy.device" and parsed == "cpu")
        landed[key] = [ok, repr(parsed)]
    print("PARSED " + json.dumps({"lerobot": lerobot.__version__, "policy": cfg.policy.type, "landed": landed,
                                  "chunk": [cfg.policy.chunk_size, cfg.policy.n_action_steps]}))


_lt.train = check
importlib.import_module(program).main()
'''


def parse(program, args, tmp_path):
    script = tmp_path / "check_train_args.py"
    script.write_text(CHECK, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])),
           "HF_HUB_OFFLINE": "1"}
    return subprocess.run([sys.executable, str(script), json.dumps([program, args, TEMPORARY])], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=600)


def parsed(result) -> dict:
    lines = [line for line in result.stdout.splitlines() if line.startswith("PARSED ")]
    assert result.returncode == 0 and lines, f"LeRobot refused the command:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
    return json.loads(lines[-1][len("PARSED "):])


@needs_lerobot
@pytest.mark.parametrize("case", CASES, ids=["-".join(c) for c in CASES])
def test_lerobot_parses_the_training_command(case, tmp_path):
    program, args = TRAINING[case]
    out = parsed(parse(program, args, tmp_path))
    assert out["lerobot"] == protocol.DP_LEROBOT_VERSION, f"this Python has LeRobot {out['lerobot']}, the page is for 0.7.0"
    assert out["policy"] == case[1]
    wrong = {key: value for key, (ok, value) in out["landed"].items() if not ok}
    assert not wrong, f"options that did not reach the config with the page's value: {wrong}"
    assert len(out["landed"]) == len(args) - sum(a.split("=")[0] in TEMPORARY for a in args)
    predict, execute = out["chunk"]
    assert manifest.chunk_problem({"predict": predict, "execute": execute}) is None


def changed(args, old, new):
    return [new if a.split("=")[0] == old else a for a in args]


# One wrong thing at a time in a command of the page; each must be refused by LeRobot. The last item is a text the refusal has to give,
# where the page quotes it.
BROKEN = {
    "unknown policy option": ("act", lambda a: a + ["--policy.no_such_option=1"], None),
    "an option of pi0.5 given to ACT": ("act", lambda a: a + ["--policy.paligemma_variant=gemma_2b"], None),
    "misspelt option": ("act", lambda a: changed(a, "--save_freq", "--save_frequency=5000"), None),
    "value that is no number": ("pi05", lambda a: changed(a, "--steps", "--steps=many"), None),
    "more actions run than predicted": ("pi05", lambda a: changed(a, "--policy.n_action_steps", "--policy.n_action_steps=32"),
                                        "Couldn't instantiate class PI05Config using the given arguments"),
    "SmolVLA's rename map given to ACT": ("act", lambda a: a + [
        '--rename_map={"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'],
        "`rename_map` requires a pretrained policy checkpoint"),
    "a dtype pi0.5 does not take": ("pi05", lambda a: changed(a, "--policy.dtype", "--policy.dtype=float16"),
                                    "Couldn't instantiate class PI05Config using the given arguments"),
}


@needs_lerobot
@pytest.mark.parametrize("what", BROKEN)
def test_a_wrong_training_command_is_refused(what, tmp_path):
    model, broken, message = BROKEN[what]
    program, args = TRAINING["PG-T3", model, "without"]
    result = parse(program, broken(list(args)), tmp_path)
    assert result.returncode != 0 and "PARSED " not in result.stdout, f"{what} was accepted:\n{result.stdout[-2000:]}"
    if message:
        assert message in result.stdout + result.stderr
        assert message in PAGE, f"the page should quote {message!r}"


@needs_lerobot
def test_the_defaults_the_page_names_are_those_of_lerobot():
    from lerobot.configs import NormalizationMode
    from lerobot.datasets.compute_stats import DEFAULT_QUANTILES
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.groot.configuration_groot import GrootConfig
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    act, pi05, groot = ACTConfig(), PI05Config(), GrootConfig()
    defaults = (act.chunk_size, pi05.chunk_size, groot.chunk_size)
    assert f"{defaults[0]} steps for ACT, {defaults[1]} for π0.5, {defaults[2]} for GR00T N1.7" in FLAT
    assert all(d > protocol.CHUNK_PREDICT_MAX for d in defaults), "without the chunk options the prediction would be too long"
    assert "longer than 16 steps (`CHUNK_PREDICT_MAX`" in FLAT and protocol.CHUNK_PREDICT_MAX == 16
    assert act.n_obs_steps == pi05.n_obs_steps == 1
    assert act.pretrained_backbone_weights == "ResNet18_Weights.IMAGENET1K_V1" and act.vision_backbone == "resnet18"
    assert not [f.name for f in dataclasses.fields(ACTConfig) if "token" in f.name], "the page says ACT reads no instruction"
    assert pi05.normalization_mapping["STATE"] == pi05.normalization_mapping["ACTION"] == NormalizationMode.QUANTILES
    assert {0.01, 0.99} <= set(DEFAULT_QUANTILES)
    assert pi05.text_tokenizer_name == "google/paligemma-3b-pt-224" and f"`{pi05.text_tokenizer_name}`" in PAGE


# ----- (2) With and without force input differ in the force input and the names, nothing else -----


def force_problems(text) -> list:
    """Where the commands of a model without force input are not those with it, with the other program and the other names."""
    out = []
    train = training_commands(text)
    for task in TASKS:
        for model in MODELS:
            one, other = (train[task, model, f] for f in FORCES)
            if one[0] != TRAINERS["with"] or other[0] != TRAINERS["without"]:
                out.append(f"{task} {model}: the programs are {one[0]} and {other[0]}")
            a, b = settings(one[1]), settings(other[1])
            differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            if differ != ["job_name", "output_dir"]:
                out.append(f"{task} {model}: the training commands differ in {differ}")
            for number in (3, 4, 5):
                lines = [w for w in step(text, task, number, model) if "spaceai_benchmark.compare" not in w]
                with_force, without = (of_model(lines, model, f) for f in FORCES)
                as_other = json.loads(json.dumps(with_force).replace(name(model, "with"), name(model, "without")).replace(
                    f'"{TRAINERS["with"]}"', f'"{TRAINERS["without"]}"'))
                if not with_force or as_other != without:
                    out.append(f"{task} {model} step {number}: the commands without force input are not those with it")
    return out


def test_with_and_without_force_differ_in_the_program_and_the_names_alone():
    assert force_problems(PAGE) == []
    row = {r[0]: r[1:] for r in table(PAGE, "| What | With force input |")}
    assert [names(c)[0] for c in row["Training program"]] == list(TRAINERS.values())
    assert [names(c) for c in row["Model name, `--job_name` and folders"]] == [[name(m, f) for m in MODELS] for f in FORCES]


@pytest.mark.parametrize("right, wrong", [
    ("--seed=0 \\\n  --output_dir=outputs/pg-t3/pi05-no-touch", "--seed=1 \\\n  --output_dir=outputs/pg-t3/pi05-no-touch"),
    ("python -m spaceai_benchmark.dp.lerobot_train_standard --policy.type=act", "python -m spaceai_benchmark.dp.lerobot_train --policy.type=act"),
    ("--rows pg-t2-train-000 --out runs/try/pg-t2-act-no-touch", "--rows pg-t2-train-001 --out runs/try/pg-t2-act-no-touch"),
    ("--seeds-trained 1 --out runs/pg-t3/act-no-touch.json", "--seeds-trained 2 --out runs/pg-t3/act-no-touch.json"),
    ("--policy.dtype=bfloat16 --policy.gradient_checkpointing=true \\\n  --dataset.repo_id=local/pgt2_demos_touch --dataset.root=data/pgt2_demos_touch \\\n"
     "  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \\\n  --output_dir=outputs/pg-t2/pi05-no-touch",
     "--policy.dtype=float32 --policy.gradient_checkpointing=true \\\n  --dataset.repo_id=local/pgt2_demos_touch --dataset.root=data/pgt2_demos_touch \\\n"
     "  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \\\n  --output_dir=outputs/pg-t2/pi05-no-touch")])
def test_another_difference_is_caught(right, wrong):
    assert PAGE.count(right) >= 1
    bad = PAGE.replace(right, wrong, 1)
    assert bad != PAGE and force_problems(bad) != []


# ----- (3) The evaluation, card and results commands have the options of their programs -----


def option_problems(text) -> list:
    """What the commands of the page that are not training commands give that their program does not have, or leave out that it needs."""
    out = []
    for words in commands(text):
        if words[0] != "python":
            have = OTHERS.get(words[0])
            out += [f"unknown program {words[0]}"] if have is None else [
                f"{words[0]} {w}" for w in words if w.startswith("-") and w.partition("=")[0] not in have]
            continue
        module = words[1] == "-m"
        program = words[2] if module else words[1]
        if program in TRAINERS.values():
            continue                                    # those are LeRobot's options, parsed by LeRobot above
        path = SRC.parent / (program.replace(".", "/") + ".py") if module else ROOT / program
        if not path.is_file():
            out.append(f"no file for {program}")
            continue
        have = options(path)
        given = [w for w in words[2 + module:] if w.startswith("--")]
        out += [f"{path.name} has no {f}" for f in given if f not in have]
        out += [f"{path.name} needs {f}" for f, must in have.items() if must and f not in given]
    return out


def test_every_other_command_has_its_program_and_its_options():
    assert option_problems(PAGE) == []
    used = {w for words in commands(PAGE) for w in words[:3]}
    assert {"run_benchmark.py", "spaceai_benchmark.lerobot_card", "spaceai_benchmark.aggregate", "spaceai_benchmark.compare"} <= used


@pytest.mark.parametrize("right, wrong, said", [
    ("--task PG-T2 --policy ", "--task PG-T2 --track standard --policy ", "run_benchmark.py has no --track"),
    ("--rows pg-t3-train-000-g1", "--frozen-set frozen --rows pg-t3-train-000-g1", "run_benchmark.py has no --frozen-set"),
    ("--seeds-trained 1 ", "", "lerobot_card.py needs --seeds-trained"),
    ("--cards runs/pg-t2/act-touch.json", "--card runs/pg-t2/act-touch.json", "aggregate.py has no --card"),
    ("python run_benchmark.py", "python run_tofu.py", "no file for run_tofu.py"),
    ("python -m spaceai_benchmark.lerobot_card", "python -m spaceai_benchmark.card", "no file for spaceai_benchmark.card")])
def test_a_wrong_option_of_the_evaluation_is_caught(right, wrong, said):
    assert right in PAGE
    assert said in option_problems(PAGE.replace(right, wrong, 1))


@pytest.mark.parametrize("case", CASES, ids=["-".join(c) for c in CASES])
def test_the_steps_of_a_model_hand_on_the_same_folders(case):
    task, model, force = case
    low, n = TASKS[task], name(model, force)
    program, args = TRAINING[case]
    given = settings(args)
    assert (given["output_dir"], given["dataset.repo_id"]) == (f"outputs/{low}/{n}", f"local/{Path(given['dataset.root']).name}")
    assert given["dataset.root"] == f"data/{low.replace('-', '')}_demos_touch"

    export, trial, look, run = of_model(step(PAGE, task, 4, model), model, force)
    assert export == ["export", f"SPACEAI_POLICY={given['output_dir']}/checkpoints/last/pretrained_model", f"SPACEAI_POLICY_NAME={n}"]
    assert after(run, "--task") == after(trial, "--task") == task and "--rows" not in run
    assert after(run, "--policy") == after(trial, "--policy") == SLOT
    assert after(trial, "--rows") in rollout.task_rows(ROOT / "frozen", task) and after(trial, "--out") != after(run, "--out")
    assert look[-1] == f"{after(trial, '--out')}/{aggregate.RECORDS}/run_manifest.json"

    card, build = of_model(step(PAGE, task, 5, model), model, force)[:2]
    assert (after(card, "--runs"), after(card, "--train"), after(card, "--data")) == (after(run, "--out"), given["output_dir"],
                                                                                     given["dataset.root"])
    assert after(run, "--out") == f"{after(build, '--runs')}/{n}/seed-{given['seed']}"
    assert after(build, "--task") == task and after(build, "--cards") == after(card, "--out")
    assert after(build, "--limits") == after(run, "--limits") == after(trial, "--limits") == release.LIMITS_FILE


def test_the_card_names_the_weights_the_training_starts_from():
    for task in TASKS:
        for force in FORCES:
            act = of_model(step(PAGE, task, 5, "act"), "act", force)[0]
            pi05 = of_model(step(PAGE, task, 5, "pi05"), "pi05", force)[0]
            assert act[act.index("--weights") + 1:][:2] == ["ResNet18_Weights.IMAGENET1K_V1", ACT_BACKBONE_URL]
            start = settings(TRAINING[task, "pi05", force][1])["policy.pretrained_path"]
            assert pi05[pi05.index("--weights") + 1:][:2] == [start, f"https://huggingface.co/{start}"]


ACT_BACKBONE_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


@needs_lerobot
def test_the_url_of_the_act_backbone_is_that_of_torchvision():
    import torchvision

    assert torchvision.models.ResNet18_Weights.IMAGENET1K_V1.url == ACT_BACKBONE_URL


def in_the_slot(columns, task, model, predict, execute):
    stand_in = SimpleNamespace(state_size=columns, config=SimpleNamespace(type=model, n_action_steps=execute), horizon=predict,
                               train_seed=0, sha256="b" * 64)
    return outside.OutsidePolicy(SLOT, lerobot_policy.LeRobotPolicy(stand_in, outside.Episode(task, outside.INSTRUCTIONS[task])))


@pytest.mark.parametrize("case", CASES, ids=["-".join(c) for c in CASES])
def test_the_slot_takes_the_checkpoint_of_each_command_with_its_track_and_chunk(case):
    """A stand-in for the checkpoint each training command makes: its state columns, the chunk of the command."""
    task, model, force = case
    given = settings(TRAINING[case][1])
    columns = len(frames.state_names(task, touch=force == "with"))
    policy = in_the_slot(columns, task, model, int(given["policy.chunk_size"]), int(given["policy.n_action_steps"]))
    said = policy.manifest(code_commit="c")
    assert said["track"] == ("touch" if force == "with" else "standard") and manifest.chunk_problem(said["chunk"]) is None
    assert set(IMAGE_KEYS.values()) == {"observation.images.front", "observation.images.wrist"} and STATE_KEY == "observation.state"
    assert all(f"`{key}`" in PAGE for key in (*IMAGE_KEYS.values(), STATE_KEY))


def test_a_chunk_longer_than_the_benchmark_takes_is_refused_as_the_page_says():
    said = manifest.chunk_problem({"predict": 40, "execute": 40})
    assert said == f"chunk must satisfy 1 <= execute <= predict <= {protocol.CHUNK_PREDICT_MAX}" and f"`{said}`" in PAGE


# ----- GR00T N1.7 -----


@needs_lerobot
def test_groot_n1_7_stops_on_the_noise_the_slot_gives_it():
    """Section 6: LeRobot 0.7.0 has GR00T N1.7 alone, its native prediction is 40 steps, and its action head stops on a noise of 16."""
    import copy

    import torch
    from transformers.feature_extraction_utils import BatchFeature
    from lerobot.policies.groot import groot_n1_7
    from lerobot.policies.groot.configuration_groot import GROOT_N1_7_BASE_MODEL, normalize_groot_model_version

    assert normalize_groot_model_version("n1.7") == "n1.7" and f"`{GROOT_N1_7_BASE_MODEL}`" in PAGE
    with pytest.raises(ValueError, match="N1.5 support was removed"):
        normalize_groot_model_version("n1.5")
    native = groot_n1_7.GR00T_N1_7_DEFAULTS["action_horizon"]
    assert native == 40 > protocol.CHUNK_PREDICT_MAX and f"`action_horizon` {native}" in PAGE

    # What the slot gives a policy that takes noise: chunk_size steps of max_action_dim numbers.
    init = next(n for n in ast.walk(ast.parse((SRC / "lerobot_model.py").read_text(encoding="utf-8")))
                if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    assert "self.noise = (cfg.chunk_size, cfg.max_action_dim)" in ast.unparse(init)

    pytest.importorskip("diffusers", reason="LeRobot builds the action head of GR00T N1.7 with diffusers, which the extra `dp` brings")
    # A small action head of LeRobot's own code with the native length; only the widths are made small.
    cfg = copy.deepcopy(groot_n1_7.GR00T_N1_7_DEFAULTS)
    cfg.update(hidden_size=48, input_embedding_dim=48, backbone_embedding_dim=48, max_state_dim=8, max_action_dim=8)
    cfg["diffusion_model_cfg"].update(num_layers=2, num_attention_heads=2, attention_head_dim=24, output_dim=48)
    cfg["vl_self_attention_cfg"].update(num_layers=1, num_attention_heads=2, attention_head_dim=24)
    torch.manual_seed(0)
    head = groot_n1_7.GR00TN17ActionHead(groot_n1_7.GR00TN17Config(**cfg)).eval()
    assert head.action_horizon == native
    embodiment, seen = torch.zeros(1, dtype=torch.long), torch.randn(1, 5, 48)
    state = head.state_encoder(torch.randn(1, 1, 8), embodiment)
    backbone = BatchFeature(data={"image_mask": torch.zeros(1, 5, dtype=torch.bool), "backbone_attention_mask": torch.ones(1, 5, dtype=torch.bool)})

    def answer(steps):
        with torch.no_grad():
            return head.get_action_with_features(seen, state, embodiment, backbone, BatchFeature(data={}),
                                                 noise=torch.randn(1, steps, 8))["action_pred"]

    assert tuple(answer(native).shape) == (1, native, 8)
    with pytest.raises(RuntimeError) as stopped:
        answer(protocol.CHUNK_PREDICT_MAX)
    assert str(stopped.value) in PAGE, f"section 6 should quote {stopped.value}"


# Each link of the policy's prediction, from the policy down to the action head the test above runs: (file, class, method, the call).
NOISE_PATH = [
    ("modeling_groot.py", "GrootPolicy", "predict_action_chunk", "self._groot_model.get_action"),
    ("groot_n1_7.py", "GR00TN17", "get_action", "self.action_head.get_action"),
    ("groot_n1_7.py", "GR00TN17ActionHead", "get_action", "self.get_action_with_features"),
]


def method(source, cls, name):
    klass, = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef) and n.name == cls]
    found, = [n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == name]
    return found


def noise_problems(sources) -> list:
    """What breaks the way of the slot's noise from GrootPolicy.predict_action_chunk to the action head; sources is {file: text}."""
    problems = []
    for file, cls, name, callee in NOISE_PATH:
        calls = [c for c in ast.walk(method(sources[file], cls, name)) if isinstance(c, ast.Call) and ast.unparse(c.func) == callee]
        if not calls:
            problems.append(f"{cls}.{name} does not call {callee}")
        for call in calls:
            if not any(k.arg == "noise" and ast.unparse(k.value) == "noise" for k in call.keywords):
                problems.append(f"{cls}.{name} calls {callee} without noise=noise")
    create = method(sources["modeling_groot.py"], "GrootPolicy", "_create_groot_model")
    if "action_horizon" in ast.unparse(create):
        problems.append("GrootPolicy._create_groot_model sets the model's action_horizon")
    return problems


@needs_lerobot
def test_groot_policy_gives_the_slots_noise_unchanged_to_the_action_head_the_test_runs():
    """Section 6: only the action head is run; that the whole policy reaches it with the same noise is checked in LeRobot's source."""
    folder = Path(importlib.util.find_spec("lerobot.policies.groot").origin).parent
    sources = {file: (folder / file).read_text(encoding="utf-8") for file in ("modeling_groot.py", "groot_n1_7.py")}
    assert noise_problems(sources) == []
    doc = ast.get_docstring(method(sources["modeling_groot.py"], "GrootPolicy", "predict_action_chunk"))
    said = "shaped as the underlying model's (B, action_horizon, max_action_dim)"
    assert said in " ".join(doc.split()) and f'"{said}"' in FLAT
    for file, cls, name, callee in NOISE_PATH:
        assert f"`{callee}`" in FLAT and f"`{cls}.{name}`" in FLAT

    # The check is not blind: a policy that drops the noise, or a model made with the chunk's length, is caught.
    dropped = dict(sources, **{"groot_n1_7.py": sources["groot_n1_7.py"].replace(
        "self.action_head.get_action(backbone_outputs, action_inputs, options, noise=noise)",
        "self.action_head.get_action(backbone_outputs, action_inputs, options, noise=None)")})
    assert dropped != sources and noise_problems(dropped) == ["GR00TN17.get_action calls self.action_head.get_action without noise=noise"]
    resized = dict(sources, **{"modeling_groot.py": sources["modeling_groot.py"].replace(
        '"tune_llm": self.config.tune_llm,', '"tune_llm": self.config.tune_llm, "action_horizon": self.config.chunk_size,')})
    assert resized != sources and noise_problems(resized) == ["GrootPolicy._create_groot_model sets the model's action_horizon"]


# ----- The text around the commands -----


def test_the_page_quotes_the_cards_words_for_act_and_says_what_they_mean():
    """lerobot_card.py writes "<type> of LeRobot, fine-tuned" for every policy; the page quotes it for ACT and says what it means there."""
    build_function = method_of_module((SRC / "lerobot_card.py").read_text(encoding="utf-8"), "build")
    base, = [v for k, v in zip(card_dict(build_function).keys, card_dict(build_function).values)
             if isinstance(k, ast.Constant) and k.value == "base"]
    words = ast.unparse(base).replace('"', "'")          # Python 3.12 quotes an f-string another way than 3.10
    assert words.startswith("f'{config['type']} of LeRobot, fine-tuned;")
    assert "`act of LeRobot, fine-tuned`" in FLAT and "from a pretrained image backbone. `--weights` names the weights of that backbone" in FLAT


def method_of_module(source, name):
    found, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    return found


def card_dict(function):
    found, = [n for n in ast.walk(function) if isinstance(n, ast.Dict)
              and any(isinstance(k, ast.Constant) and k.value == "base" for k in n.keys)]
    return found


def table(text, head) -> list:
    lines = text.partition(f"\n\n{head}")[2].split("\n\n")[0].splitlines()[2:]
    assert lines, f"no table {head}"
    return [[cell.strip() for cell in line.strip("|").split(" | ")] for line in lines]


def names(cell) -> list:
    return re.findall(r"`([^`]+)`", cell)


def test_the_install_is_that_of_the_smolvla_page_and_the_extra_of_pi05():
    theirs = commands(SMOLVLA_PAGE.partition("## 3. ")[2].partition("## 4. ")[0])
    ours = commands(PAGE.partition("## 3. ")[2].partition("## 4. ")[0])
    extra = ["uv", "pip", "install", f"lerobot[pi]=={protocol.DP_LEROBOT_VERSION}"]
    assert extra in ours and [c for c in ours if c != extra] == theirs
    if HAVE_LEROBOT:
        from importlib import metadata

        assert "pi" in metadata.metadata("lerobot").get_all("Provides-Extra")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "lerobot[pi" not in pyproject and "`pi` extra of LeRobot" in PAGE


def test_the_files_and_functions_named_in_the_tables_are_there():
    lerobot_root = Path(importlib.util.find_spec("lerobot").origin).parent.parent if HAVE_LEROBOT else None
    for head in ("| Step | What you see |", "| What | Where |", "| What the slot needs | Where |"):
        for row in table(PAGE, head):
            where = names(row[2 if head.startswith("| Step") else 1])
            file, *functions = where
            ours = [p for p in (ROOT / file, SRC / file) if p.is_file()]
            if file.startswith("lerobot/"):
                if lerobot_root is None:
                    continue
                ours = [lerobot_root / file]
            assert ours and ours[0].is_file(), file
            source = ours[0].read_text(encoding="utf-8")
            tree = ast.parse(source)
            have = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | {
                t.id for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign))
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}
            assert {part for f in functions for part in f.split(".")} <= have, (file, functions)
