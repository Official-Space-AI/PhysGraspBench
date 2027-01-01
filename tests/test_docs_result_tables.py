"""The numbers in the result tables of README.md and docs/*.md are those of the files in docs/evidence/.

TABLES below says for each table which file its numbers come from: the page, the heading over the table, the table's header line, the
rows by their first cells, and for each column the field of the file. No expected number stands in this file: both sides are read, the
page's and the file's, and the file's is rounded to the digits that the page gives. How many rows or starts were tried is a number like the
others, also where the page gives it once in the header ("of 60 rows", in `counts`) or in the name of a row.

When a page changes: a table that moved needs its `page` and `heading` here, a renamed column or row its new name, a new row an entry of
its own. A table whose source is not named by the page or by the file itself is not in TABLES but in NO_FILE. A number that differs and is
known stands in KNOWN with the reason, as a strict xfail of that one cell: it fails as soon as the two agree again. The other numbers of
the cell are compared all the same.
"""

import csv
import functools
import importlib.util
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import pytest

from spaceai_benchmark import e4, stats

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "evidence"


class NumberDiffers(AssertionError):
    """The page and the file give different numbers. Only this may be a known difference."""


class MapIsStale(AssertionError):
    """TABLES names something that is not there, or a table holds something that TABLES does not name."""


# ---- the pages

# A number that is not part of a word such as PG-T3 or G2; x+1 and z-3.75 keep their sign.
NUMBER = re.compile(r"(?:(?<![\w.,])|(?<=\b[xyz]))(<\s*)?([+\-−]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?!\w)")

# How many were tried, where a header or the name of a row says it: "of 60 rows", "128 new starts", "3 pairs".
COUNT = re.compile(r"(?<!instead )\b[Oo]f (\d+)\b|\b(\d+)(?= (?:new )?(?:rows|starts|pairs?|episodes)\b)")


@dataclass(frozen=True)
class Number:
    text: str
    value: float
    digits: int
    below: bool     # "< 0.001"

    def agrees(self, other) -> bool:
        if self.below:
            return other < self.value
        return abs(other - self.value) <= 0.5 * 10 ** -self.digits + 1e-9


def numbers(cell) -> list:
    out = []
    for m in NUMBER.finditer(cell):
        below, sign, whole, part = m.groups()
        value = float(whole.replace(",", "") + (part or ""))
        out.append(Number(m.group().strip(), -value if sign in ("-", "−") else value, len(part or ".") - 1, bool(below)))
    return out


def counts_in(label) -> list:
    return [next(filter(None, m.groups())) for m in COUNT.finditer(label)]


def cells_of(line) -> tuple:
    return tuple(re.sub(r"\*\*|`", "", c).strip() for c in line.strip().strip("|").split("|"))


def tables_in(text) -> list:
    """[(heading, header, rows)] of the tables of a page, outside of code blocks."""
    out, heading, code, lines = [], "", False, text.splitlines()
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            code = not code
        if code:
            continue
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if i and re.fullmatch(r"\s*\|(\s*:?-+:?\s*\|)+\s*", line):
            rows = []
            for row in lines[i + 1:]:
                if not row.lstrip().startswith("|"):
                    break
                rows.append(cells_of(row))
            out.append((heading, cells_of(lines[i - 1]), rows))
    return out


@functools.lru_cache(None)
def page_tables(page) -> list:
    path = ROOT / page
    if not path.exists():
        raise MapIsStale(f"{page} is gone. Give its tables in TABLES ({Path(__file__).name}) the page they are on now")
    return tables_in(path.read_text(encoding="utf-8"))


# ---- the files

@functools.lru_cache(None)
def load(name):
    path = EVIDENCE / name
    if not path.exists():
        raise MapIsStale(f"docs/evidence/{name} is gone. Name the file that the table rests on now in TABLES ({Path(__file__).name})")
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    raise MapIsStale(f"docs/evidence/{name} is neither a .json nor a .csv")


def rows_of(name, **want) -> list:
    """The lines of a csv in which every named column has the given value."""
    out = [r for r in load(name) if all(r[k] == str(v) for k, v in want.items())]
    if not out:
        raise MapIsStale(f"docs/evidence/{name} has no line with {want}")
    return out


def column(rows, name) -> list:
    return [float(r[name]) for r in rows]


def result(name, model, cell, task, seed=0) -> dict:
    """One entry of `results` of a results file."""
    found = [r for r in load(name)["results"] if (r["model"], r["cell"], r["task"], r["seed"]) == (model, cell, task, seed)]
    if len(found) != 1:
        raise MapIsStale(f"docs/evidence/{name} has {len(found)} results of {model}, {task}, {cell}, seed {seed}")
    return found[0]


def seeds_of(name, model, task) -> list:
    return sorted({r["seed"] for r in load(name)["results"] if r["model"] == model and r["task"] == task})


def score(name, model, task) -> dict:
    return next(t for t in load(name)["task_score"] if t["model"] == model and t["task"] == task)


# ---- the map

@dataclass(frozen=True)
class Table:
    page: str
    heading: str
    header: tuple
    files: tuple
    rows: dict              # {first cells: {column: (field of the file, function that gives its numbers in the order of the cell)}}
    not_compared: dict = field(default_factory=dict)    # {column: why}
    counts: dict = field(default_factory=dict)          # {column: (field, function)} for the count that the header gives, "of 60 rows"
    no_source: dict = field(default_factory=dict)       # {first cells: why}, rows whose numbers are in no file

    @property
    def keys(self) -> int:
        return len(next(iter(self.rows)))

    def find(self) -> list:
        same = [(h, rows) for h, header, rows in page_tables(self.page) if header == self.header]
        here = [rows for h, rows in same if h == self.heading]
        if len(here) == 1:
            return here[0]
        elsewhere = [f"{p} under '{h}'" for p in pages() for h, header, _ in page_tables(p) if header == self.header]
        raise MapIsStale(
            f"{self.page} has {len(here)} tables with the header {' | '.join(self.header)!r} under the heading {self.heading!r}. "
            f"Tables with this header now: {', '.join(elsewhere) or 'none'}. Put the new page, heading or header into TABLES "
            f"({Path(__file__).name}), or take the table out there if the page no longer gives these numbers")

    def cell(self, key, name) -> str:
        found = [r for r in self.find() if r[:self.keys] == key]
        if len(found) != 1:
            raise MapIsStale(f"{self.page}, table under {self.heading!r}: {len(found)} rows start with {' | '.join(key)!r}. The rows are "
                             f"{[' | '.join(r[:self.keys]) for r in self.find()]}. Correct the row in TABLES ({Path(__file__).name}), "
                             "or take it out there if the page no longer gives it")
        return found[0][self.header.index(name)]


def pages() -> list:
    return ["README.md", *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").glob("*.md"))]


H = cells_of


def compare(cell, wanted, known=()) -> int:
    """How many numbers of the cell were compared with those of the file; NumberDiffers when one is another.

    `wanted` holds a number for each number of the cell. A tuple in it is several, such as the least and the most or one of each run: the
    cell gives them all, or one number that holds for every one of them. A text has to be the whole cell. The numbers at the places
    `known` are passed over.
    """
    if isinstance(wanted, str):
        if cell != wanted:
            raise NumberDiffers(f"the page says {cell!r}, the file gives {wanted!r}")
        return 0
    said = numbers(cell)
    flat = [x for w in wanted for x in (w if isinstance(w, tuple) else (w,))]
    if len(said) == len(flat):
        pairs = [(n, (x,)) for n, x in zip(said, flat)]
    elif len(said) == len(wanted):
        pairs = [(n, w if isinstance(w, tuple) else (w,)) for n, w in zip(said, wanted)]
    else:
        raise NumberDiffers(f"the page says {cell!r}, {len(said)} numbers, the file gives {len(flat)}: {flat}")
    pairs = [p for i, p in enumerate(pairs) if i not in known]
    wrong = [f"{n.text} where the file has {', '.join(f'{x:.6g}' for x in xs)}" for n, xs in pairs if not all(map(n.agrees, xs))]
    if wrong:
        raise NumberDiffers(f"the page says {cell!r}: {'; '.join(wrong)}")
    return len(pairs)


def spread(values) -> tuple:
    return min(values), max(values)


# docs/tofu_models.md

TOFU_HEADER = H("| | PG-T2 score | GA-P, of 60 rows | Starts passed under both limits, of 120 | PG-T3 score | Starts passed in all three "
                "grades, of 50 |")


def tofu_scores(folder, models, interval_of_starts) -> dict:
    t2, t3 = f"{folder}/results_pg-t2.json", f"{folder}/results_pg-t3.json"

    def scored(file, model, task):
        return lambda: [(s := score(file, model, task))["score"], *s["interval"]]

    def starts(file, model, task):
        return lambda: [x for s in score(file, model, task)["starts_passed"]
                        for x in (s["passed"], *(s["interval"] if interval_of_starts else ()))]

    said = "task_score.starts_passed: passed" + (", interval" if interval_of_starts else " of each seed")
    return {(m,): {
        "PG-T2 score": ("task_score: score, interval", scored(t2, m, "PG-T2")),
        "GA-P, of 60 rows": ("results, cell ga_p: successes of each seed",
                             lambda m=m: [result(t2, m, "ga_p", "PG-T2", s)["successes"] for s in seeds_of(t2, m, "PG-T2")]),
        "Starts passed under both limits, of 120": (said, starts(t2, m, "PG-T2")),
        "PG-T3 score": ("task_score: score, interval", scored(t3, m, "PG-T3")),
        "Starts passed in all three grades, of 50": (said, starts(t3, m, "PG-T3"))} for m in models}


def tofu_counts(folder, models) -> dict:
    """A start is one row in each of the two cells of PG-T2, and one row in each of the three grades of PG-T3."""
    t2, t3 = f"{folder}/results_pg-t2.json", f"{folder}/results_pg-t3.json"

    def scored(cells):
        return [result(t2, m, c, "PG-T2", s)["rows_scored"] for m in models for s in seeds_of(t2, m, "PG-T2") for c in cells]

    def starts(file, task):
        return [s["starts"] for m in models for s in score(file, m, task)["starts_passed"]]

    def graded():
        train = [result(t3, m, "train", "PG-T3", s) for m in models for s in seeds_of(t3, m, "PG-T3")]
        for r in train:
            if r["rows_scored"] != sum(g["rows_scored"] for g in r["grades"].values()):
                raise NumberDiffers(f"{r['model']}, seed {r['seed']}: rows_scored {r['rows_scored']} is not the sum of its grades")
        return [g["rows_scored"] for r in train for g in r["grades"].values()]

    return {"GA-P, of 60 rows": ("results, cell ga_p: rows_scored", lambda: [tuple(scored(["ga_p"]))]),
            "Starts passed under both limits, of 120": (
                "task_score.starts_passed: starts; results, cells train and train_half: rows_scored",
                lambda: [(*starts(t2, "PG-T2"), *scored(["train", "train_half"]))]),
            "Starts passed in all three grades, of 50": (
                "task_score.starts_passed: starts; results, cell train: rows_scored of each grade, and their sum",
                lambda: [(*starts(t3, "PG-T3"), *graded())])}


# The learned models: the folder of their results files, the table of their verdicts, and the headings over their tables.
LEARNED, LEARNED_ROWS = "tofu_dp_h200_20261229", "dp_tofu_rows_20261229.csv"
AT_LEARNED, AT_COMPARED = "The learned models", "With touch and without, on PG-T2"


def ga_p_rates(file, model):
    out = []
    for grade in ("G1", "G2"):
        rows = rows_of(file, cell="ga_p", grade=grade)
        passed = [int(v) for r in rows for k, v in r.items() if k.startswith(f"{model}-s")]
        out.append(sum(passed) / len(passed))
    return out


def train_rates(file, model):
    of = [result(file, model, "train", "PG-T3", s)["grades"] for s in seeds_of(file, model, "PG-T3")]
    return [sum(g[k]["successes"] for g in of) / sum(g[k]["rows_scored"] for g in of) for k in ("G1", "G2", "G3")]


@functools.lru_cache(None)
def comparison(file) -> dict:
    """tools/compare_models.py on the verdicts of the rows, as the page says its table is made."""
    spec = importlib.util.spec_from_file_location("compare_models_for_the_tables", ROOT / "tools" / "compare_models.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool.compare(load(file))


def points(d) -> list:
    return [100 * d["difference"], *(100 * x for x in d["interval"])]


def score_difference(file, seed):
    return points(comparison(file)["primary"] if seed is None else comparison(file)["per_seed"][seed])


def cell_difference(file, cell, seed):
    c = comparison(file)["per_cell"][cell]
    if seed is None:
        b = c["all_seeds"]["bootstrap"]
        return [100 * b["diff"], *(100 * x for x in b["interval"])]
    return [100 * c["per_seed"][seed]["bootstrap"]["diff"], c["per_seed"][seed]["mcnemar_p"]]


SEED_COLUMNS = {"Three seeds": None, "Seed 0": 0, "Seed 1": 1, "Seed 2": 2}
MODEL_CELLS = {"Train, whole limit": "train", "Train, half the limit": "train_half", "GA-P": "ga_p", "GA-S, not in the score": "ga_s"}


def learned_tables(folder, rows) -> list:
    page, t3 = "docs/tofu_models.md", f"{folder}/results_pg-t3.json"
    return [
        Table(page, AT_LEARNED, TOFU_HEADER, (f"{folder}/results_pg-t2.json", t3), tofu_scores(folder, ("dp-touch", "dp-vision"), False),
              counts=tofu_counts(folder, ("dp-touch", "dp-vision"))),
        Table(page, AT_LEARNED,
              H("| | PG-T2, not in the demonstrations (GA-P): G1 silken, G2 stew | PG-T3 (Train): G1 silken, G2 stew, G3 pan-fry |"),
              (rows, t3),
              {(m,): {"PG-T2, not in the demonstrations (GA-P): G1 silken, G2 stew":
                      ("share of 1 in <model>-s<seed>, cell ga_p, by grade", functools.partial(ga_p_rates, rows, m)),
                      "PG-T3 (Train): G1 silken, G2 stew, G3 pan-fry":
                      ("results, cell train: grades, successes / rows_scored", functools.partial(train_rates, t3, m))}
               for m in ("dp-touch", "dp-vision")}),
        Table(page, AT_COMPARED, H("| | Three seeds | Seed 0 | Seed 1 | Seed 2 |"), (rows,),
              {("Score",): {c: ("difference of the scores, interval", functools.partial(score_difference, rows, s)) for c, s in SEED_COLUMNS.items()},
               **{(name,): {c: ("difference of the rates, interval or McNemar p", functools.partial(cell_difference, rows, cell, s))
                            for c, s in SEED_COLUMNS.items()} for name, cell in MODEL_CELLS.items()}}),
    ]


TOFU = [
    Table("docs/tofu_models.md", "The two scripted controllers", TOFU_HEADER,
          ("tofu_scripts_h200_20261229/results_pg-t2.json", "tofu_scripts_h200_20261229/results_pg-t3.json"),
          tofu_scores("tofu_scripts_h200_20261229", ("scripted-touch", "scripted-width"), True),
          counts=tofu_counts("tofu_scripts_h200_20261229", ("scripted-touch", "scripted-width"))),
    *learned_tables(LEARNED, LEARNED_ROWS),
]


# docs/e4_robustness.md

SCRIPTS, DP = "e4_scripts_20261225.csv", "e4_dp_20261229.csv"        # the learned models on PG-T2 alone
VARIANTS = {"ke x 0.5": "ke_x0.5", "ke x 2": "ke_x2", "iterations x 2": "iter_x2"}


def part(rows, variant, force) -> list:
    """The force of every row under a variant, as a share of the given limit."""
    return [float(r[f"{force}_n_{variant}"]) / float(r["limit_n"]) for r in rows]


def moves(rows, variant, force) -> list:
    """How far a variant moves the force from its control, in % of the given limit."""
    return [100 * (a - b) for a, b in zip(part(rows, variant, force), part(rows, "control", force))]


def flips(rows, variants=None) -> int:
    return sum(r[f"verdict_{v}"] != r["verdict_control"] for r in rows for v in variants or VARIANTS.values())


def deltas(rows) -> list:
    return [max(abs(math.log10(float(r[f"peak_n_{v}"]) / float(r["peak_n_control"]))) for v in VARIANTS.values()) for r in rows]


def grade_row(file, grade, **want) -> dict:
    def rows():
        return rows_of(file, grade=grade, **want)

    share = {"Share (rule: 5 %)": ("verdict_*: changed / verdicts, in %", lambda: [100 * flips(rows()) / (3 * len(rows()))])}
    return {"Verdicts": ("verdict_*", lambda: [3 * len(rows())]),
            "Changed": ("verdict_*", lambda: [flips(rows())]), **share,
            "δ, median": ("peak_n_*", lambda: [median(deltas(rows()))]), "δ, largest": ("peak_n_*", lambda: [max(deltas(rows()))])}


def controller_row(file, task, controller, **want) -> dict:
    def rows():
        return rows_of(file, task=task, controller=controller, **want)

    def held():
        return [sum(r["verdict_control"] == "success" for r in rows()), len(rows())]

    def changed():
        return [n := flips(rows()), *([100 * n / (3 * len(rows()))] if n else [])]

    def forces(force):
        return lambda: list(spread([x for v in ("control", *VARIANTS.values()) for x in part(rows(), v, force)]))

    def most(force):
        return lambda: [max(abs(x) for v in VARIANTS.values() for x in moves(rows(), v, force))]

    out = {"Controls that succeed": ("verdict_control", held), "Verdicts": ("verdict_*", lambda: [3 * len(rows())]),
           "Changed": ("verdict_*", changed), "Hold force / given limit": ("hold_n_* / limit_n", forces("hold")),
           "Peak force / given limit": ("peak_n_* / limit_n", forces("peak"))}
    return {**out, "Hold moves by at most": ("hold_n_* / limit_n, in %", most("hold")),
            "Peak moves by at most": ("peak_n_* / limit_n, in %", most("peak"))}


def variant_row(file, variant, changed=False, **want) -> dict:
    def rows():
        return rows_of(file, **want)

    return {**({"Changed": (f"verdict_{variant}", lambda: [flips(rows(), (variant,)), len(rows())])} if changed else {}),
            "Peak force": (f"peak_n_{variant} / limit_n, in %", lambda: list(spread(moves(rows(), variant, "peak")))),
            "Hold force": (f"hold_n_{variant} / limit_n, in %", lambda: list(spread(moves(rows(), variant, "hold"))))}


def flipped_row(file, column_name, row_id, name, controller, force) -> dict:
    def two():
        (r,) = rows_of(file, row_id=row_id, controller=controller)
        if flips([r], (VARIANTS[name],)) != 1:
            raise NumberDiffers(f"the verdict of {row_id} does not change under {name}")
        return [part([r], v, force)[0] for v in ("control", VARIANTS[name])]

    return {column_name: (f"{force}_n_* / limit_n", two)}


def models_row(variant, file=DP) -> dict:
    """The success of both models on the 90 rows of PG-T2, paired by start as e4.dp_comparison does."""
    def verdicts(controller):
        return {r["row_id"]: r[f"verdict_{variant}"] == "success" for r in rows_of(file, task="PG-T2", controller=controller)}

    def both():
        touch, vision = verdicts("dp-touch"), verdicts("dp-vision")
        return [vision[k] for k in vision], [touch[k] for k in vision], [k.replace("-half-", "-") for k in vision]

    return {"dp-touch": (f"verdict_{variant}", lambda: [sum(verdicts("dp-touch").values()), len(verdicts("dp-touch"))]),
            "dp-vision": (f"verdict_{variant}", lambda: [sum(verdicts("dp-vision").values()), len(verdicts("dp-vision"))]),
            "Difference": (f"verdict_{variant}", lambda: [100 * e4.paired_touch_vs_vision(*both())[0]]),
            "95 % interval": (f"verdict_{variant}, bootstrap by start",
                              lambda: [100 * x for x in e4.paired_touch_vs_vision(*both())[1:3]])}


def difference_and_interval(variant, file) -> list:
    row = models_row(variant, file)
    return [*row["Difference"][1](), *row["95 % interval"][1]()]


E4_PAGE = "docs/e4_robustness.md"
AT_SCRIPTS, AT_DP = "Result: the two scripted controllers", "Result: the two learned models"
GRADES = H("| Grade | Verdicts | Changed | Share (rule: 5 %) | δ, median | δ, largest |")
MOVES = H("| Variant | Peak force | Hold force |")
WORDS = "words, not numbers; that the verdict changes is asked with the forces of the row"
E4 = [
    Table(E4_PAGE, AT_SCRIPTS, GRADES, (SCRIPTS,), {(g,): grade_row(SCRIPTS, g, part="check") for g in ("G1", "G2", "G3")}),
    Table(E4_PAGE, AT_SCRIPTS, H("| Task and controller | Controls that succeed | Verdicts | Changed | Hold force / given limit | "
                                 "Peak force / given limit | Hold moves by at most | Peak moves by at most |"), (SCRIPTS,),
          {(f"{t} {c}",): controller_row(SCRIPTS, t, c, part="check") for c in ("scripted-touch", "scripted-width")
           for t in ("PG-T2", "PG-T3")}),
    Table(E4_PAGE, AT_SCRIPTS, MOVES, (SCRIPTS,), {(n,): variant_row(SCRIPTS, v, part="check") for n, v in VARIANTS.items()}),
    Table(E4_PAGE, AT_SCRIPTS, H("| Variant | Changed | Peak force | Hold force |"), (SCRIPTS,),
          {(n,): variant_row(SCRIPTS, v, changed=True, part="near") for n, v in VARIANTS.items()}),
    Table(E4_PAGE, AT_SCRIPTS, H("| Row | Counted in | Variant | Peak / given limit | Verdict |"), (SCRIPTS,),
          {(row, counted, n): flipped_row(SCRIPTS, "Peak / given limit", row, n, "scripted-width", "peak")
           for row, counted, n in (("pg-t2-train-half-006", "the check", "ke x 2"), ("pg-t2-train-half-046", "added rows", "ke x 0.5"),
                                   ("pg-t2-train-half-085", "added rows", "ke x 2"))}, {"Verdict": WORDS}),
    Table(E4_PAGE, AT_DP, H("| Replays | dp-touch | dp-vision | Difference | 95 % interval |"), (DP,),
          {("control, and the records",): models_row("control", DP), **{(n,): models_row(v, DP) for n, v in VARIANTS.items()}}),
    Table("docs/tofu_models.md", AT_COMPARED, H("| Settings | `dp-touch` minus `dp-vision`, in points |"), (DP,),
          {(n,): {"dp-touch minus dp-vision, in points": (
              f"verdict_{v}, bootstrap by start", functools.partial(difference_and_interval, v, DP))}
           for n, v in {"those of the benchmark": "control", "contact half as stiff": "ke_x0.5", "contact twice as stiff": "ke_x2",
                        "twice the iterations": "iter_x2"}.items()}),
    Table(E4_PAGE, AT_DP, GRADES, (DP,), {(g,): grade_row(DP, g) for g in ("G1", "G2", "G3")}),
    Table(E4_PAGE, AT_DP, H("| Task and model | Controls that succeed | Verdicts | Changed | Hold force / given limit | "
                                "Peak force / given limit | Hold moves by at most | Peak moves by at most |"), (DP,),
          {(f"PG-T2 {c}",): controller_row(DP, "PG-T2", c) for c in ("dp-touch", "dp-vision")}),
    Table(E4_PAGE, AT_DP, H("| Row | Variant | Peak / given limit | Verdict |"), (DP,),
          {("pg-t2-ga-p-015", "ke x 0.5"): flipped_row(DP, "Peak / given limit", "pg-t2-ga-p-015", "ke x 0.5", "dp-vision", "peak")},
          {"Verdict": WORDS}),
]


# docs/pgb_t3.md and README.md

STEPS = "tofu_width_steps.csv"
STEP_VARIANTS = {"Any width": "free", "Steps, the best one picked": "nearest", "Steps, commands only rounded": "rounded"}


def steps_passed(grades, variant):
    """Starts of PG-T3 that pass as every one of the grades: a run as G2 and one as G3 are the same, so both pass at one force."""
    passed = [{r["seed"] for r in rows_of(STEPS, task="PG-T3", grade=g, variant=variant) if r["verdict"] == "success"} for g in grades]
    return [len(set.intersection(*passed))]


def starts_tried():
    return [tuple(len({r["seed"] for r in rows_of(STEPS, task="PG-T3", grade=g, variant=v)})
                  for g in ("G1", "G2", "G3") for v in STEP_VARIANTS.values())]


def score_cell(file, model, task):
    """Score and interval of a model in a results file."""
    return "task_score: score, interval", lambda: [(s := score(file, model, task))["score"], *s["interval"]]


def readme_row(task) -> dict:
    """The files are those that docs/tofu_models.md links. PG-T1 is scored from the episodes of PG-T2."""
    name = "results_pg-t3.json" if task == "PG-T3" else "results_pg-t2.json"
    learned, scripted = f"tofu_dp_h200_20261229/{name}", f"tofu_scripts_h200_20261229/{name}"
    return {"dp-touch": score_cell(learned, "dp-touch", task), "dp-vision": score_cell(learned, "dp-vision", task),
            "Scripted, feels": score_cell(scripted, "scripted-touch", task),
            "Scripted, does not feel": score_cell(scripted, "scripted-width", task)}


OTHERS = [
    Table("docs/pgb_t3.md", "With the position steps of the real gripper",
          H("| Of 30 starts | Any width | Steps, the best one picked | Steps, commands only rounded |"), (STEPS,),
          {(name,): {c: ("verdict", functools.partial(steps_passed, grades, v)) for c, v in STEP_VARIANTS.items()}
           for name, grades in {"G1 (silken)": ("G1",), "G2 (stew)": ("G2",), "G3 (pan-fry)": ("G3",),
                                "G2 and G3 held at one force that passes in both": ("G2", "G3")}.items()},
          counts={"Of 30 starts": ("seed, of each grade and variant", starts_tried)}),
    Table("README.md", "Results of our baselines", H("| Task | dp-touch | dp-vision | Scripted, feels | Scripted, does not feel |"),
          tuple(f"{d}/results_pg-t{n}.json" for d in ("tofu_dp_h200_20261229", "tofu_scripts_h200_20261229") for n in (2, 3)),
          {(f"PG-T{n}",): readme_row(f"PG-T{n}") for n in (1, 2, 3)}),
]

TABLES = [*TOFU, *E4, *OTHERS]

# Tables with measured or counted numbers that are NOT compared, because neither the page nor a file says which file of docs/evidence/
# holds them: {page: (how the header line starts, ...)}. For the reader only; no test fails by it. A table that gets a file goes to TABLES.
NO_FILE = {
    "README.md": ("Step | GPU memory | Time",),
    "docs/frozen_starts.md": ("Cell | Start settings | Candidates drawn", "Cell | Rows | Rejected | Largest shift"),
    "docs/eval_protocol.md": ("Task, grade | Runs | F_hold", "Cell | Rows | Passed | F_hold", "Check | What still differed",
                              "Run | Successes | Verdicts other", "Checked | Model (checkpoint)", "Models | Largest one-step error"),
    "docs/tofu_models.md": ("Models | Steps from a prediction",),
}

# {(page, heading, first cells, column): (which numbers of the cell, counted from 0, why the page and the file differ)}. Only a
# difference of numbers may stand here. A table that is gone or a row that has another name fails all the same.
KNOWN = {}


def tables_without_a_file() -> list:
    """Those of NO_FILE that are on their page now and not compared."""
    compared = {(t.page, t.heading, t.header) for t in TABLES}
    return [(page, heading, " | ".join(header)) for page, starts in NO_FILE.items() if (ROOT / page).exists()
            for heading, header, _ in page_tables(page)
            if (page, heading, header) not in compared and " | ".join(header).startswith(starts)]


def place(t, key, name) -> tuple:
    return t.page, t.heading, key, name


def every_cell():
    for t in TABLES:
        for key, columns in t.rows.items():
            for name in columns:
                _, why = KNOWN.get(place(t, key, name), ((), None))
                yield pytest.param(t, key, name, id=f"{t.page}-{t.header[1]}-{' '.join(key)}-{name}",
                                   marks=[pytest.mark.xfail(strict=True, raises=NumberDiffers, reason=why)] if why else [])


def check(t, key, name, known=()) -> int:
    """One cell against the file; without a key the count that the header of the column gives."""
    source, wanted = t.counts[name] if key is None else t.rows[key][name]
    if key is None:
        t.find()
        cell, row = "of " + ", ".join(counts_in(name)), "the header"
    else:
        cell, row = t.cell(key, name), f"row {' | '.join(key)!r}"
    try:
        return compare(cell, wanted(), known)
    except NumberDiffers as e:
        raise NumberDiffers(f"{t.page}, table under {t.heading!r}, {row}, column {name!r}: {e}. "
                            f"Source: {', '.join('docs/evidence/' + f for f in t.files)}, {source}") from None


@pytest.mark.parametrize("t, key, name", list(every_cell()))
def test_the_page_gives_the_number_of_the_file(t, key, name):
    check(t, key, name)


@pytest.mark.parametrize("t, name", [pytest.param(t, c, id=f"{t.page}-{t.heading[:30]}-{c}") for t in TABLES for c in t.counts])
def test_the_header_gives_the_count_of_the_file(t, name):
    check(t, None, name)


@pytest.mark.parametrize("t", TABLES, ids=lambda t: f"{t.page}-{t.header[1]}-{t.heading[:30]}")
def test_no_row_or_column_of_a_compared_table_is_left_out(t):
    rows = t.find()
    extra = [" | ".join(r[:t.keys]) for r in rows if r[:t.keys] not in t.rows and r[:t.keys] not in t.no_source]
    assert not extra, f"{t.page}, table under {t.heading!r}: rows without a source: {extra}. Add them to TABLES ({Path(__file__).name})"
    for key, columns in t.rows.items():
        left = [c for c in t.header[t.keys:] if c not in columns and c not in t.not_compared]
        assert not left, f"{t.page}, table under {t.heading!r}, row {key}: columns without a source: {left}. Add them to TABLES"
    counted = [c for c in t.header if counts_in(c)]
    assert counted == list(t.counts), (f"{t.page}, table under {t.heading!r}: the headers {counted} give a count, but `counts` in TABLES "
                                       f"has {list(t.counts)}")
    for key, columns in t.rows.items():
        left = [k for k, c in zip(key, t.header) if counts_in(k) and c not in columns]
        assert not left, f"{t.page}, table under {t.heading!r}, row {key}: {left} gives a count without a source. Add its column to the row"
    for name, why in t.not_compared.items():
        assert not any(numbers(r[t.header.index(name)]) for r in rows), f"{t.page}: the column {name!r} ({why}) now holds numbers"
    assert all((EVIDENCE / f).exists() for f in t.files), f"a file of {t.files} is gone"


def test_how_much_was_compared(capsys):
    """Says how many tables, rows and numbers agree, also when pytest is quiet. Of a cell in KNOWN the other numbers are compared here."""
    rows, agree = set(), 0
    places = {place(t, key, name) for t in TABLES for key, columns in t.rows.items() for name in columns}
    assert set(KNOWN) <= places, "KNOWN names a cell that is not in TABLES"
    for i, t in enumerate(TABLES):
        agree += sum(check(t, None, name) for name in t.counts)
        for key, columns in t.rows.items():
            for name in columns:
                agree += check(t, key, name, KNOWN.get(place(t, key, name), ((), None))[0])
            rows.add((i, key))
    differ = sum(len(which) for which, _ in KNOWN.values())
    with capsys.disabled():
        print(f"\ndocs against docs/evidence: {len(TABLES)} tables, {len(rows)} rows, {agree + differ} numbers compared: "
              f"{agree} agree, {differ} differ and are named in KNOWN. {len(tables_without_a_file())} more tables of results are not "
              "compared, no file is named for them: NO_FILE")
