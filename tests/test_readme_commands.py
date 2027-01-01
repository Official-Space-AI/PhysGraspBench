"""The commands of the README name scripts, modules, options, extras and files that are here.

The sources are read, not run, so this needs no GPU, no network and no simulator. That the plain links `[text](path)` lead somewhere is
checked by test_documents.py. The options of other programs (uv, git, LeRobot) are not checked: their code is not in this repository.
"""

import ast
import re
import shlex
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")

# Names with a slash or a file ending that are rightly not in the repository, by how they begin.
NOT_HERE = {
    ".venv/": "uv sync makes it",
    "runs/": "written by the runs",
    "outputs/": "written by the training",
    "data/pgt": "demonstrations, installed by the download command",
    "submissions/": "the reader adds it with a result",
    "results_pg-t": "a results file that the reader writes",
    "lerobot/smolvla_base": "a model on Hugging Face",
    "local/": "a dataset name for LeRobot, not a folder",
    "index.json": "in the data repository, read by the download command",
    "FOLDER": "stands for a folder of the reader",
    "A.json": "stands for a results file of the reader",
    "B.json": "stands for a results file of the reader",
    "records/": "written by run_benchmark.py",
    "run_manifest.json": "written by run_benchmark.py",
}
# Modules of other packages that a command may start.
OTHER_MODULES = {"pytest": "the dev extra", "pip": "comes with Python"}
# Scripts of ours that hand every option on to a program which is not in this repository.
HANDS_ON = {
    "src/spaceai_benchmark/dp/lerobot_train.py": "LeRobot reads the options",
    "src/spaceai_benchmark/dp/lerobot_train_standard.py": "LeRobot reads the options",
}
# Options whose value is a file or a folder that has to be there. Such a value is a path also when it does not read like one: `--limits press`.
READS = {"--card", "--cards", "--checkpoint", "--data", "--dataset.root", "--from", "--frozen", "--frozen-dir", "--limits", "--mesh",
         "--n21-limits", "--runs", "--settled-dir", "--train"}
READS_ARGUMENTS = {"tools/run_report.py"}       # what stands before the options: RUN_DIR or RUN_DIR=LABEL
READS_VARIABLE = "SPACEAI_POLICY"               # the folder of a checkpoint
# Options whose value may have a slash and is nothing that has to be there.
READS_NOT = {"--out": "written", "--output_dir": "written", "--weights": "a model on Hugging Face", "--policy.path": "a model on Hugging Face",
             "--dataset.repo_id": "a dataset name for LeRobot"}

SHELL = {"", "bash", "sh", "shell", "console", "zsh"}
FENCE = re.compile(r"^[ \t]*```[ \t]*(\w*)[^\n]*\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)
INLINE = re.compile(r"`([^`\n]+)`")
# The links that test_documents.py does not see: with a title, by reference, and in HTML.
OTHER_LINK = re.compile(r"""\]\(([^)\s]+)\s+["'][^)]*\)|^\[[^\]]+\]:\s*(\S+)|<[^>]*\b(?:src|href)=["']([^"']+)["']""", re.M)
FILE = re.compile(r"[\w.*-]+\.(?:py|sh|md|toml|json|jsonl|yaml|yml|npz|csv|html|lock|cff|txt)")


class Command(NamedTuple):
    line: int
    argv: list


def plain(text) -> str:
    """Without what the reader or the shell fills in: `<name>`, `$NAME` and `$(command)` become a `*`."""
    return re.sub(r"\$\([^()\n]*\)|<[^<>\n]+>|\$\{?\w+\}?", "*", text)


def words(text) -> list:
    lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|")
    lexer.whitespace_split, lexer.commenters = True, ""
    return list(lexer)


def split(line, tokens) -> list:
    """The single commands of a line."""
    out = [[]]
    for t in tokens:
        if t and set(t) <= set(";&|"):
            out.append([])
        else:
            out[-1].append(t)
    return [Command(line, argv) for argv in out if argv]


def block_commands(first, body) -> list:
    for name, values in re.findall(r"\bfor (\w+) in ([^;\n]+)", body):     # a loop is written out: {by_touch,by_width}
        body = re.sub(rf"\$(?:{name}\b|\{{{name}\}})", "{" + ",".join(values.split()) + "}", body)
    lines = [re.sub(r"(^|\s)#.*$", "", re.sub(r"^\s*\$ ", "", x)) for x in body.split("\n")]
    out, i = [], 0
    while i < len(lines):
        end, text = i, lines[i]
        while text.endswith("\\") and end + 1 < len(lines):
            end += 1
            text = text[:-1] + " " + lines[end]
        try:
            tokens = words(plain(text))
        except ValueError:       # no shell, such as the output of a command
            tokens = plain(text).split()
        out += split(first + i, tokens)
        i = end + 1
    return out


def line_of(text, at) -> int:
    return text.count("\n", 0, at) + 1


def prose(text) -> str:
    """The text without its code blocks; every line keeps its number."""
    return FENCE.sub(lambda m: "\n" * m[0].count("\n"), text)


def inline(text) -> list:
    """The code between single backticks, as commands."""
    text = prose(text)
    return [Command(line_of(text, m.start()), plain(m[1]).split()) for m in INLINE.finditer(text)]


def in_blocks(text) -> list:
    return [c for m in FENCE.finditer(text) if m[1].lower() in SHELL for c in block_commands(line_of(text, m.start(2)), m[2])]


def started(argv):
    """What Python runs in a command, ("module" or "script", its name, the arguments), or None."""
    at = next((i for i, t in enumerate(argv) if re.fullmatch(r"(?:.*/)?python[\d.]*", t)), None)
    if at is None:
        if argv[0].endswith(".py") and (len(argv) > 1 or argv[0].startswith("./")):
            return "script", argv[0], argv[1:]
        if argv[:2] == ["uv", "run"]:
            at = 1
        else:
            return None
    rest = argv[at + 1:]
    for i, t in enumerate(rest):
        if t == "-m" and i + 1 < len(rest):
            return "module", rest[i + 1], rest[i + 2:]
        if t.endswith(".py"):
            return "script", t, rest[i + 1:]
        if not t.startswith("-"):
            return None
    return None


def python_commands(text) -> list:
    """(line, kind, name, arguments) of every command that starts Python, in blocks and in the prose."""
    return [(c.line, *run) for c in in_blocks(text) + inline(text) if (run := started(c.argv))]


def source(kind, name):
    """The file that a command runs, or None when there is none here."""
    if kind == "script":
        path = ROOT / name
        return path if path.is_file() else None
    at = ROOT / "src" / name.replace(".", "/")
    return next((p for p in (at.with_name(at.name + ".py"), at / "__main__.py") if p.is_file()), None)


def options(path) -> set:
    """The options a script gives argparse, as its source has them."""
    out = set()
    for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "add_argument":
            names = {a.value for a in call.args if isinstance(a, ast.Constant) and str(a.value).startswith("--")}
            if any(k.arg == "action" and "BooleanOptionalAction" in ast.dump(k.value) for k in call.keywords):
                names |= {"--no-" + n[2:] for n in names}
            out |= names
    return out | ({"--help"} if out else set())


def named_options(argv) -> list:
    return [t.partition("=")[0] for t in argv if re.match(r"--[A-Za-z]", t)]


# ----- What is wrong; each gives (how many were looked at, the faults) -----

def wrong_targets(text):
    """Modules and scripts that a command starts, and `module:function` names of ours."""
    n, out = 0, []
    for line, kind, name, _ in python_commands(text):
        n += 1
        if kind == "module" and (name in OTHER_MODULES or name.partition(".")[0] in sys.stdlib_module_names):
            continue
        if source(kind, name) is None:
            out.append(f"README.md:{line}: no {kind} {name}")
    for m in re.finditer(r"\b(spaceai_benchmark(?:\.\w+)*):([A-Za-z_]\w*)", text):
        n += 1
        path = source("module", m[1])
        body = ast.parse(path.read_text(encoding="utf-8")).body if path else []
        if not any(getattr(node, "name", None) == m[2] for node in body):
            out.append(f"README.md:{line_of(text, m.start())}: no {m[0]}")
    return n, out


def wrong_options(text):
    """Options that the script of their command does not have. One that stands alone in the prose must belong to some command."""
    n, out, known = 0, [], set()
    for line, kind, name, args in python_commands(text):
        path = source(kind, name)
        if path is None:          # not ours, or wrong_targets says so
            continue
        if path.relative_to(ROOT).as_posix() in HANDS_ON:
            known |= set(named_options(args))
            continue
        has = options(path)
        known |= has
        for o in named_options(args):
            n += 1
            if o not in has:
                out.append(f"README.md:{line}: {name} has no option {o}")
    known |= {o for c in in_blocks(text) if not started(c.argv) for o in named_options(c.argv)}
    for c in inline(text):
        if c.argv[0].startswith("--"):
            for o in named_options(c.argv):
                n += 1
                if o not in known:
                    out.append(f"README.md:{c.line}: no command of the README has the option {o}")
    return n, out


def wrong_extras(text):
    """Extras of this package that pyproject.toml does not have."""
    has = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    n, out = 0, []
    for c in in_blocks(text) + inline(text):
        asked = [b for a, b in zip(c.argv, c.argv[1:]) if a == "--extra"]
        asked += [t.partition("=")[2] for t in c.argv if t.startswith("--extra=")]
        for t in c.argv:
            if m := re.match(r"(?:\.|spaceai[-_]benchmark)\[([^\]]+)\]", t):
                asked += [e.strip() for e in m[1].split(",")]
        n += len(asked)
        out += [f"README.md:{c.line}: pyproject.toml has no extra {e}" for e in asked if e not in has]
    return n, out


def is_here(path, by_name=False) -> bool:
    """A path from the root, as a command opens it; `by_name` takes a file of that name in the repository's own folders as well."""
    pattern = path.rstrip("/")
    if pattern.startswith("../"):        # outside of the repository, whatever lies there on this machine
        return False
    return any(ROOT.glob(pattern)) or by_name and any(
        any((ROOT / d).rglob(pattern)) for d in ("cells", "docs", "frozen", "limits", "src", "tests", "tools"))


def reads(argv) -> set:
    """Where a command names something that it opens, whatever that looks like: (number of the word, number of its part between the `=`)."""
    run, out, option = started(argv), set(), None
    path = source(*run[:2]) if run else None
    script = path.relative_to(ROOT).as_posix() if path else None
    first = len(argv) - len(run[2]) if run else len(argv)
    for i, t in enumerate(argv):
        if re.match(r"--[A-Za-z]", t):
            option = t.partition("=")[0]
            at = (i, 1)
        elif option or i < first:
            at = (i, 0)
        elif script in READS_ARGUMENTS:
            out.add((i, 0))
            continue
        if t.startswith(READS_VARIABLE + "="):
            out.add((i, 1))
        elif option in READS:
            out.add(at)
    return out


def paths(text) -> list:
    """(line, path, by_name) of everything in code that reads like a file or a folder of the repository or is opened as one, and of the
    unusual links.

    `by_name` is true only for a file name that stands alone in the prose, such as `tofu_g2.toml`: that speaks of a file. In a command,
    or with a `./` before it, it is what gets opened, so it has to be right from the root."""
    found = []
    for c, in_prose in [(c, False) for c in in_blocks(text)] + [(c, True) for c in inline(text)]:
        opened = reads(c.argv)
        for at, part in (((i, k), p) for i, t in enumerate(c.argv) for k, p in enumerate(t.split("="))):
            loop = re.search(r"\{([^{}\s\"':]+,[^{}\s\"':]+)\}", part)
            for p in [part.replace(loop[0], v) for v in loop[1].split(",")] if loop else [part]:
                if re.fullmatch(r"[\w.*+-]+(?:/[\w.*+-]+)*/?", p) and ("/" in p or FILE.fullmatch(p) or at in opened):
                    found.append((c.line, p.removeprefix("./"), in_prose and c.argv == [p] and "/" not in p))
    text = prose(text)
    for m in OTHER_LINK.finditer(text):
        link = (m[1] or m[2] or m[3]).partition("#")[0]
        if link and not re.match(r"[a-z]+:|\.\./", link):       # ../../issues is a page of GitHub
            found.append((line_of(text, m.start()), link.removeprefix("./"), False))
    return [f for f in found if not f[1].startswith("*")]


def wrong_paths(text):
    found = [f for f in paths(text) if not f[1].startswith(tuple(NOT_HERE))]
    return len(found), [f"README.md:{line}: no {p} in the repository (if a run makes it, say so in NOT_HERE)"
                        for line, p, by_name in found if not is_here(p, by_name)]


CHECKS = [wrong_targets, wrong_options, wrong_extras, wrong_paths]


def faults(check, text) -> list:
    """What a check finds; it fails when it had nothing to look at, so that it cannot pass by seeing nothing."""
    assert python_commands(text), "found no command in the README"
    n, out = check(text)
    assert n, f"{check.__name__} found nothing to check in the README"
    print(f"{check.__name__}: {n} checked")
    return out


@pytest.mark.parametrize("check", CHECKS)
def test_the_readme_names_what_is_here(check):
    assert faults(check, README) == []


def test_no_python_command_is_overlooked():
    """A plain search finds no more commands, so a way of writing them that is not understood does not go by unseen."""
    plainly = re.findall(r"\bpython[\d.]*\s+(?:-m\s+([\w.]+)|([\w./-]+\.py))", README)
    assert Counter(a or b for a, b in plainly) - Counter(name for _, _, name, _ in python_commands(README)) == Counter()


def test_no_option_with_a_path_is_overlooked():
    """An option that has a path in the README is in READS or READS_NOT, so that its value is checked also without the folder before it."""
    new = set()
    for c in in_blocks(README):
        opened, option = reads(c.argv), None
        for i, t in enumerate(c.argv):
            if re.match(r"--[A-Za-z]", t):
                option, _, value = t.partition("=")
                at = (i, 1)
            else:
                value, at = t, (i, 0)
            if option and re.fullmatch(r"[\w.{},*+-]+(?:/[\w.{},*+-]+)+/?", value) and at not in opened and option not in READS_NOT:
                new.add(option)
    assert new == set(), "say in READS or READS_NOT what these options take"


# ----- The checks find a fault that is put into a copy -----

# A small README in the manner of the real one, so that these tests hold whatever the real one says later.
COPY = """
## Install

```bash
uv sync --frozen --python 3.12 --extra dev --extra sim --extra smolvla   # don't forget the extras
source .venv/bin/activate
python -m spaceai_benchmark.runner.run_episode --card frozen/cards/tofu_g2.toml --cameras --record-video \\
  --out runs/quick
python tools/run_report.py runs/quick="quick example" --out runs/quick.html
```

## The tasks

`--gpus 0,1` shares the rows between two GPUs; `--policy spaceai_benchmark.tofu_scripts:by_touch` needs no training.

| `limits_20261224_press.json` | the limits |
| `docs/layout.md` | every file |

```bash
python run_benchmark.py --task PG-T2 --policy fixed-width --limits limits/limits_20261224_press.json --out runs/pg-t2
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t2 --commit "$(git rev-parse HEAD)" --seeds-trained 1 \\
  --out runs/<model name>.json
for grade in g1 g2; do
  python -m spaceai_benchmark.runner.run_episode --card frozen/cards/tofu_$grade.toml --out runs/$grade
done
python -m pytest -q tests/test_submissions.py
```
"""


@pytest.mark.parametrize("check, old, new, said", [
    (wrong_paths, "--card frozen/cards/tofu_g2.toml", "--card frozen/cards/tofu_g9.toml", "frozen/cards/tofu_g9.toml"),
    # The file is there, but in another folder than the command says.
    (wrong_paths, "--card frozen/cards/tofu_g2.toml", "--card ./tofu_g2.toml", "no tofu_g2.toml"),
    (wrong_paths, "--card frozen/cards/tofu_g2.toml", "--card tofu_g2.toml", "no tofu_g2.toml"),
    (wrong_paths, "--card frozen/cards/tofu_g2.toml", "--card=tofu_g2.toml", "no tofu_g2.toml"),
    (wrong_paths, "--card frozen/cards/tofu_g2.toml", "--card cards/tofu_g2.toml", "no cards/tofu_g2.toml"),
    (wrong_paths, "--card frozen/cards/tofu_g2.toml", "--card ../frozen/cards/tofu_g2.toml", "no ../frozen/cards/tofu_g2.toml"),
    (wrong_paths, "--card frozen/cards/tofu_g2.toml", "--card data/meshes/tofu_piece.npz", "no data/meshes/tofu_piece.npz"),
    (wrong_paths, "`--gpus 0,1`", "`--limits limits_20261224_press.json`", "no limits_20261224_press.json"),
    (wrong_paths, "| `limits_20261224_press.json` |", "| `./limits_20261224_press.json` |", "no limits_20261224_press.json"),
    # A folder without the folders before it reads like any other word.
    (wrong_paths, "--limits limits/limits_20261224_press.json", "--limits press", "no press"),
    (wrong_paths, "--runs runs/pg-t2", "--runs pg-t2", "no pg-t2"),
    (wrong_paths, 'runs/quick="quick example"', 'quick="quick example"', "no quick"),
    (wrong_paths, "for grade in g1 g2", "for grade in g1 g9", "frozen/cards/tofu_g9.toml"),
    (wrong_paths, "| `docs/layout.md` |", "| `docs/no_layout.md` |", "docs/no_layout.md"),
    (wrong_paths, "| `limits_20261224_press.json` |", "| `limits_20261224_no.json` |", "limits_20261224_no.json"),
    (wrong_paths, "## The tasks", '<img src="docs/no_picture.png">', "docs/no_picture.png"),
    (wrong_paths, "tests/test_submissions.py\n```", "tests/test_no_submissions.py\n```", "tests/test_no_submissions.py"),
    (wrong_targets, "python tools/run_report.py", "python tools/no_report.py", "tools/no_report.py"),
    (wrong_targets, "python run_benchmark.py", "python run_no_benchmark.py", "run_no_benchmark.py"),
    (wrong_targets, "python -m spaceai_benchmark.lerobot_card", "python -m spaceai_benchmark.no_card", "spaceai_benchmark.no_card"),
    (wrong_targets, "tofu_scripts:by_touch", "tofu_scripts:by_nothing", "tofu_scripts:by_nothing"),
    (wrong_options, "--record-video \\\n", "--no-such-option \\\n", "--no-such-option"),
    (wrong_options, "--seeds-trained 1", "--seeds-trainde=1", "--seeds-trainde"),
    (wrong_options, "`--gpus 0,1`", "`--cards-of-gpus 0,1`", "--cards-of-gpus"),
    (wrong_extras, "--extra smolvla", "--extra no-such-extra", "no-such-extra"),
    (wrong_extras, "uv sync --frozen --python 3.12 --extra dev", 'python -m pip install -e ".[dev,no-extra]"', "no-extra"),
])
def test_a_fault_in_a_copy_is_found(check, old, new, said):
    assert faults(check, COPY) == []
    assert old in COPY
    found = faults(check, COPY.replace(old, new, 1))
    assert len(found) == 1 and said in found[0]


def test_a_fault_in_a_copy_of_the_readme_is_found():
    broken = README + "\n```bash\npython run_benchmark.py --no-such-option \\\n  --limits limits/no_such_limits.json\n```\n"
    assert len(faults(wrong_paths, broken)) == len(faults(wrong_paths, README)) + 1
    assert len(faults(wrong_options, broken)) == len(faults(wrong_options, README)) + 1


def test_a_path_of_the_readme_without_its_folder_is_found():
    """Every file that a command of the README takes from a folder of the repository, named without the folder."""
    given = {p for c in in_blocks(README) for p in c.argv if "/" in p and FILE.fullmatch(p.rpartition("/")[2]) and (ROOT / p).is_file()}
    assert given
    before = len(faults(wrong_paths, README))
    for p in given:
        broken = f"{README}\n```bash\npython run_benchmark.py --limits ./{p.rpartition('/')[2]}\n```\n"
        assert len(faults(wrong_paths, broken)) == before + 1, p


def test_every_path_of_a_command_of_the_readme_is_found_without_its_folders():
    """In turn, each path that a command of the README opens is cut to its last name. Row ids, which are no paths, are left alone."""
    cut = 0
    for m in FENCE.finditer(README):
        if m[1].lower() not in SHELL:
            continue
        for p in re.finditer(r"(?<=[ =])[\w.-]+(?:/[\w.$-]+)+(?=[\s=])", m[2]):
            before = re.search(r"(\S+?)[ =]$", m[2][:p.start()])[1]
            if before not in READS | {READS_VARIABLE}:
                continue
            name = p[0].rpartition("/")[2]
            if is_here(name):        # still right without its folders
                continue
            at = m.start(2) + p.start()
            broken = README[:at] + name + README[at + len(p[0]):]
            cut += 1
            assert len(wrong_paths(broken)[1]) > len(wrong_paths(README)[1]), f"README.md:{line_of(README, at)}: {before} {p[0]}"
    assert cut


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("text", ["", "# No command\n\nOnly words.\n", "```bash\ngit status\n```\n"])
def test_a_readme_without_commands_fails(check, text):
    with pytest.raises(AssertionError, match="found no command"):
        faults(check, text)
