"""Put new force limits, and new stiffness values when they change too, into the declaration, the cards and a limits file.

    PYTHONPATH=src python tools/set_tofu_values.py --limits 1.1 2.6 3.5 --version 20261225_benchmark
    PYTHONPATH=src python tools/set_tofu_values.py --limits 1.1 2.6 3.5 --version 20261225_benchmark \\
        --stiffness-kpa 5 10 10 --stiffness-from "set by the benchmark"

Limits alone: writes `limits/limits_<version>.json`, the tofu file before it stays. With --stiffness-kpa it also changes the
three values in `tasks.py` and writes the grade cards (from the species card) and the cell files again, so every settled start,
the frozen rows and the demonstrations have to be made again. It refuses numbers that break the hold rule:
no single force may be a pass in all grades of PG-T3. At the end it lists the lines of the documents and tests that
still give the old numbers.
"""

import argparse
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_CARD = ROOT / "src/spaceai_benchmark/data/cards/tofu.toml"    # the species card all grade cards come from
GRADES = ("G1", "G2", "G3")
OLD_WORDS = r"limits_20261224_press|\b1\.0 N|\b2\.5 N|\b3\.4 N|\b1\.7 N|\b5 kPa|\b10 kPa|\b5_?000\.0|\b10_?000\.0"


def limits_file(old: dict, values, version: str, note: str) -> dict:
    """The tofu entries of `old` with other limits, still set by the benchmark: no test is named."""
    from spaceai_benchmark import limits

    day, source = version.split("_", 1)
    out = {**old, "version": version, "source": source, "date": datetime.datetime.strptime(day, "%Y%m%d").date().isoformat(), "note": note}
    out["entries"] = [{**e, "flim_n": v} for e, v in zip(old["entries"], values)]
    assert [e["grade"] for e in out["entries"]] == list(GRADES)
    if problems := limits.validate(out, limits.file_name(version)):
        raise ValueError("; ".join(problems))
    return out


def one_force_passes(values, floor: float) -> bool:
    """Whether some hold force passes under every one of the limits: the floor of the highest is not above the lowest."""
    return floor * max(values) <= min(values)


def declare(text: str, kpa, source: str) -> str:
    """tasks.py with other stiffness values and the words on where they come from."""
    for grade, e in zip(GRADES, kpa):
        text, n = re.subn(rf'(?m)^(TOFU_{grade} = _tofu\("{grade}", "[^"]+", )[\d_.]+\)$', lambda m: f"{m[1]}{e * 1e3:_.1f})", text)
        assert n == 1, grade
    text, n = re.subn(r'(?m)^(TOFU_E_STATUS = )"[^"]*"$', lambda m: f"{m[1]}{json.dumps(source)}", text)
    assert n == 1
    return text


def old_numbers(root) -> list:
    """`file:line: text` of the documents, the code and the tests that give a value of today; the evidence keeps its numbers."""
    files = [root / "README.md", root / "CONTRIBUTING.md", root / "run_benchmark.py", *sorted(p for d in ("docs", "src", "tests", "tools") for p in (root / d).rglob("*")
             if p.suffix in (".md", ".py", ".sh") and "evidence" not in p.parts and p.name != Path(__file__).name)]
    return [f"{p.relative_to(root)}:{i}: {line.strip()[:140]}" for p in files if p.exists()
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if re.search(OLD_WORDS, line)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limits", nargs=3, type=float, required=True, metavar=GRADES, help="[N]")
    ap.add_argument("--version", required=True, help="<yyyymmdd>_<source>, the limits file's version")
    ap.add_argument("--from-limits", type=Path, default=ROOT / "limits/limits_20261224_press.json")
    ap.add_argument("--note", default="Set by the benchmark. What the numbers are: README.md, and docs/eval_protocol.md section 13.")
    ap.add_argument("--stiffness-kpa", nargs=3, type=float, metavar=GRADES)
    ap.add_argument("--stiffness-from", help="where the stiffness comes from, for the declaration and the cards")
    ap.add_argument("--base-card", type=Path, default=BASE_CARD, help="the species card tofu.toml the grade cards are written from")
    ap.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    from spaceai_benchmark import protocol

    if one_force_passes(a.limits, protocol.HOLD_FLOOR_OF_LIMIT):
        ap.error(f"one hold force passes in every grade of PG-T3: with a floor of {protocol.HOLD_FLOOR_OF_LIMIT} the lowest limit must be under "
                 f"{protocol.HOLD_FLOOR_OF_LIMIT} x the highest")
    if a.stiffness_kpa and not a.stiffness_from:
        ap.error("--stiffness-kpa needs --stiffness-from")
    new = limits_file(json.loads(a.from_limits.read_text()), a.limits, a.version, a.note)
    path = a.root / "limits" / f"limits_{a.version}.json"
    if path.exists():
        ap.error(f"{path} is there: a limits file is never changed, take another version")
    if a.stiffness_kpa:
        tasks_py = a.root / "src/spaceai_benchmark/tasks.py"
        tasks_py.write_text(declare(tasks_py.read_text(), a.stiffness_kpa, a.stiffness_from))
        # In a process of its own, which reads the changed declaration.
        subprocess.run([sys.executable, "-m", "spaceai_benchmark.freeze", "cards", str(a.base_card), "--out", str(a.root / "frozen/cards")],
                       check=True, cwd=a.root, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-m", "spaceai_benchmark.cells", "--out", str(a.root / "cells")], check=True, cwd=a.root,
                       stdout=subprocess.DEVNULL)
    head, *entries = json.dumps(new).partition('"entries": [')
    rows = ",\n".join("  " + json.dumps(e) for e in new["entries"])
    path.write_text(f"{head}\n {entries[0]}\n{rows}\n ]}}\n")
    assert json.loads(path.read_text()) == new
    print(f"wrote {path.relative_to(a.root)}" + (", tasks.py, frozen/cards and cells" if a.stiffness_kpa else ""))
    print("lines that may still give the old numbers:", *old_numbers(a.root), sep="\n")


if __name__ == "__main__":
    main()
