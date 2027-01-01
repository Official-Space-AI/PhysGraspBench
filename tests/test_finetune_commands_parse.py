"""The training commands of the SmolVLA guide, put through LeRobot's own training config parser.

docs/finetune_public_model_tofu.md (PG-T2, PG-T3, with and without force input) gives
`python -m spaceai_benchmark.dp.lerobot_train` and `python -m spaceai_benchmark.dp.lerobot_train_standard`. Each command
is run in a child process of the Python named by LEROBOT_PYTHON (one with LeRobot installed), through the program's real entry point,
but with LeRobot's `train` replaced by a check: the arguments are parsed into `TrainPipelineConfig` by `parser.wrap()` and
`TrainPipelineConfig.validate()` is called, then the process ends. No training starts, nothing is downloaded.

What is put in place of the page's values, so that nothing needs the internet or a GPU:
- `--policy.path=lerobot/smolvla_base` becomes a local folder with the `config.json` of a default `SmolVLAConfig` of the installed LeRobot.
  The Hub config of `lerobot/smolvla_base` itself is not read.
- `--dataset.root` and `--output_dir` become folders under a temporary directory (the output folder does not exist yet, as validate wants).

Every other option is passed letter for letter, and the check says that it reached the parsed config with the page's value. A command
with an option LeRobot does not have, or a value it cannot read, has to fail the same check.
"""

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = {"tofu": ROOT / "docs/finetune_public_model_tofu.md"}
PROGRAMS = ("lerobot-train", "spaceai_benchmark.dp.lerobot_train", "spaceai_benchmark.dp.lerobot_train_standard")
LEROBOT_PYTHON = os.environ.get("LEROBOT_PYTHON")
needs_lerobot = pytest.mark.skipif(
    not LEROBOT_PYTHON,
    reason="LEROBOT_PYTHON is not set: give it a Python with LeRobot 0.7.0 installed, which the extra `smolvla` brings, e.g. LEROBOT_PYTHON=$(which python)",
)

CHECK = r'''
import importlib, json, sys, tempfile
from pathlib import Path

import lerobot
from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.scripts import lerobot_train as _lt

program, args = json.loads(sys.argv[1])
tmp = Path(tempfile.mkdtemp())
base = tmp / "smolvla_base"
base.mkdir()
SmolVLAConfig()._save_pretrained(base)
put = {"--policy.path": str(base), "--dataset.root": str(tmp / "data"), "--output_dir": str(tmp / "out")}
given = {}
argv = []
for arg in args:
    key, _, value = arg.partition("=")
    if key in put:
        value = put[key]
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
    return str(parsed) == text


@parser.wrap()
def check(cfg: TrainPipelineConfig):
    cfg.validate()
    landed = {}
    for key, text in given.items():
        parsed = lookup(cfg, key)
        # LeRobot switches an unavailable device to the CPU while it parses; that is this computer, not the command.
        ok = same(parsed, text) or (key == "policy.device" and parsed == "cpu")
        landed[key] = [ok, repr(parsed)]
    print("PARSED " + json.dumps({"lerobot": lerobot.__version__, "policy": cfg.policy.type, "landed": landed}))


_lt.train = check
if program == "lerobot-train":
    _lt.main()
else:
    importlib.import_module(program).main()
'''


def bash_commands(text) -> list:
    """The commands of the bash blocks of a page, each as its words."""
    blocks = re.findall(r"^```bash\n(.*?)^```", text, flags=re.S | re.M)
    lines = [line for block in blocks for line in block.replace("\\\n", " ").splitlines()]
    return [words for words in (shlex.split(line, comments=True) for line in lines) if words]


def training(words):
    """(program, its arguments) of a training command, or None."""
    if words[0] == "lerobot-train":
        return "lerobot-train", words[1:]
    if words[:2] == ["python", "-m"] and words[2] in PROGRAMS:
        return words[2], words[3:]
    return None


COMMANDS = [(page, *found) for page, path in PAGES.items()
            for found in map(training, bash_commands(path.read_text(encoding="utf-8"))) if found]
IDS = [f"{page}-{program.rsplit('.', 1)[-1]}-{next(a for a in args if a.startswith('--job_name='))[11:]}"
       for page, program, args in COMMANDS]


def parse(program, args, tmp_path):
    script = tmp_path / "check_train_args.py"
    script.write_text(CHECK, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])),
           "HF_HUB_OFFLINE": "1"}
    return subprocess.run([LEROBOT_PYTHON, str(script), json.dumps([program, args])], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=600)


def parsed(result) -> dict:
    lines = [line for line in result.stdout.splitlines() if line.startswith("PARSED ")]
    assert result.returncode == 0 and lines, f"LeRobot refused the command:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
    return json.loads(lines[-1][len("PARSED "):])


def test_the_page_has_its_training_commands():
    """One with and one without force input for each task."""
    by_page = {page: [program for p, program, _ in COMMANDS if p == page] for page in PAGES}
    assert sorted(by_page["tofu"]) == sorted(["spaceai_benchmark.dp.lerobot_train", "spaceai_benchmark.dp.lerobot_train_standard"] * 2)


@needs_lerobot
@pytest.mark.parametrize("page, program, args", COMMANDS, ids=IDS)
def test_lerobot_parses_the_command(page, program, args, tmp_path):
    out = parsed(parse(program, args, tmp_path))
    assert out["lerobot"] == "0.7.0", f"LEROBOT_PYTHON has LeRobot {out['lerobot']}, the guide pins 0.7.0"
    assert out["policy"] == "smolvla"
    wrong = {key: value for key, (ok, value) in out["landed"].items() if not ok}
    assert not wrong, f"options that did not reach the config with the page's value: {wrong}"
    assert len(out["landed"]) == len(args) - sum(a.split("=")[0] in ("--policy.path", "--dataset.root", "--output_dir") for a in args)


def changed(args, old, new):
    return [new if a.split("=")[0] == old else a for a in args]


# One wrong thing at a time in the tofu page's command without force input; each must be refused.
BROKEN = {
    "unknown top-level option": lambda a: a + ["--no_such_option=1"],
    "unknown policy option": lambda a: a + ["--policy.no_such_option=1"],
    "unknown dataset option": lambda a: a + ["--dataset.no_such_option=1"],
    "misspelt option": lambda a: changed(a, "--save_freq", "--save_frequency=5000"),
    "value that is no number": lambda a: changed(a, "--steps", "--steps=many"),
    "more actions run than predicted": lambda a: changed(a, "--policy.n_action_steps", "--policy.n_action_steps=32"),
    "rename map that is no dict": lambda a: changed(a, "--rename_map", "--rename_map=front"),
}


@needs_lerobot
@pytest.mark.parametrize("what", BROKEN)
def test_a_wrong_command_is_refused(what, tmp_path):
    program, args = next((p, a) for page, p, a in COMMANDS if p.endswith("lerobot_train_standard"))
    result = parse(program, BROKEN[what](list(args)), tmp_path)
    assert result.returncode != 0 and "PARSED " not in result.stdout, f"{what} was accepted:\n{result.stdout[-2000:]}"


TRUNCATION = r'''
import dataclasses, inspect, json

import transformers
from lerobot.policies.smolvla import processor_smolvla
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.processor.tokenizer_processor import TokenizerProcessorStep

fields = {f.name: f.default for f in dataclasses.fields(TokenizerProcessorStep)}
print("TRUNCATION " + json.dumps({
    "max_length": SmolVLAConfig().tokenizer_max_length,
    "vlm": SmolVLAConfig().vlm_model_name,
    "truncation": fields["truncation"],
    # Neither LeRobot's tokenizer step nor SmolVLA's processor chooses a side; the tokenizer's own default then holds.
    "side_chosen_by_lerobot": "truncation_side" in fields or "truncation_side" in inspect.getsource(TokenizerProcessorStep)
                              or "truncation_side" in inspect.getsource(processor_smolvla),
    "transformers_default_side": transformers.PreTrainedTokenizerBase.truncation_side,
}))
'''


@needs_lerobot
def test_the_tofu_page_says_which_end_of_a_long_instruction_is_cut(tmp_path):
    """Section 8 of the tofu page on instructions longer than SmolVLA's token limit, against the installed LeRobot."""
    script = tmp_path / "check_truncation.py"
    script.write_text(TRUNCATION, encoding="utf-8")
    result = subprocess.run([LEROBOT_PYTHON, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600,
                            env={**os.environ, "HF_HUB_OFFLINE": "1"})
    lines = [line for line in result.stdout.splitlines() if line.startswith("TRUNCATION ")]
    assert result.returncode == 0 and lines, result.stderr[-3000:]
    got = json.loads(lines[-1][len("TRUNCATION "):])
    assert got["truncation"] is True and not got["side_chosen_by_lerobot"] and got["transformers_default_side"] == "right"
    page = " ".join(PAGES["tofu"].read_text(encoding="utf-8").split())
    assert not re.search(r"\blast \d+ tokens\b", page), "the end of a long instruction is cut, not its beginning"
    note = page[page.index("**One thing brings no message.**"):][:1200]
    for words in (f"at most {got['max_length']} tokens", "`tokenizer_max_length`", "cuts the end", got["vlm"]):
        assert words in note, f"section 8 of the tofu page lacks {words!r}"
