"""Force limits file `limits/limits_<version>.json`: its schema, validator and the role of each limit.

Limits live apart from the rows in a versioned file, so new limits change neither the frozen rows nor their hashes
.
The version is the date and the source, such as `20261224_press`.
Each entry gives one species and grade: Flim, Fsafe, status, tested range, jig condition and the hashes of its source
records, or null.
The status decides the limit's role in scoring.
`python -m spaceai_benchmark.limits FILE...` validates files and reports every problem.
"""

import argparse
import datetime
import hashlib
import math
import re
from pathlib import Path

from . import protocol, strict_json
from .signature import is_hex64, signature

FORMAT = "physgraspbench-limits"
FORMAT_VERSION = "1.0"
VERSION_RE = re.compile(r"(\d{8})_([a-z0-9]+)")

# What a limits file may say of a limit.
STATUSES = ("Established", "Qualified", "Nominal only", "Insufficient onset range", "Unscored", "provisional")

# Roles: scored on Flim, scored at the top of the tested range, force record only.
ROLE_SCORED = "scored"
ROLE_QUALIFIED = "qualified"
ROLE_FORCE_ONLY = "force_only"
STATUS_ROLES = {
    "Established": ROLE_SCORED,
    "Nominal only": ROLE_SCORED,
    "provisional": ROLE_SCORED,
    "Qualified": ROLE_QUALIFIED,
    "Insufficient onset range": ROLE_FORCE_ONLY,
    "Unscored": ROLE_FORCE_ONLY,
}
# Statuses that must state Flim (a median was observed), and those that must not.
FLIM_REQUIRED = ("Established", "Nominal only", "provisional")
FLIM_ABSENT = ("Qualified", "Insufficient onset range")
# Nominal only: the median is inside the tested range but F_safe cannot be estimated.
FSAFE_REQUIRED = ("Established",)
FSAFE_ABSENT = ("Nominal only",)

# A limit the benchmark set itself: scored on Flim, with nothing to say of tests. It is not in STATUS_ROLES, which the scoring signature
# lists; the role a grade gets is in `scoring_sha256`, which the signature holds too.
SET_NOT_MEASURED = "Set by the benchmark, not measured"
OF_TESTS = ("fsafe_n", "tested_range_n", "n_specimens", "jig", "source_records_sha256")

# A provisional limit may leave out what the tests were (tested_range_n, jig).
TESTS_MAY_BE_LEFT_OUT = ("provisional",)

# Results files, records and demonstrations name a limits file by its sha256. Its notes may change without a change of
# its name: {signature of all it says but its notes: the sha256 that names it}. A file that
# says anything else is not found here and has its own sha256 (docs/eval_protocol.md, section 3).
NAMED_BEFORE = {
    "34e8d3641235758e4ab1a4c4995749f0d0b6505e2570e3f898c82c7ef9533be1": "f7133222149717718d99899d52cd32c1a466695276149eb9e933fdc0794a5274",    # 20261224_press
}

# The rules `scoring_limit` can score by.
SCORING_RULES = ("nominal",)
TOP_KEYS = ("format", "format_version", "version", "date", "source", "pilot", "scoring_rule", "entries")
OPTIONAL_TOP_KEYS = ("note",)
ENTRY_KEYS = ("species", "grade", "status", "flim_n", "fsafe_n", "tested_range_n", "n_specimens", "jig",
              "source_records_sha256")
OPTIONAL_ENTRY_KEYS = ("note",)


def file_name(version: str) -> str:
    return f"limits_{version}.json"


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_entry(i: int, e, problems: list):
    """Problems of one entry, appended to `problems`."""
    where = f"entries[{i}]"
    if not isinstance(e, dict):
        problems.append(f"{where}: not an object")
        return
    missing = [k for k in ENTRY_KEYS if k not in e]
    extra = [k for k in e if k not in ENTRY_KEYS + OPTIONAL_ENTRY_KEYS]
    if missing:
        problems.append(f"{where}: missing keys {missing}")
    if extra:
        problems.append(f"{where}: unknown keys {extra}")
    for k in ("species", "grade"):
        if not (isinstance(e.get(k), str) and e.get(k)):
            problems.append(f"{where}: {k} must be a nonempty string")
    status = e.get("status")
    if status == SET_NOT_MEASURED:
        if not (_number(e.get("flim_n")) and e["flim_n"] > 0):
            problems.append(f"{where}: flim_n must be a positive number")
        problems.extend(f"{where}: {k} must be null, no test gave this limit" for k in OF_TESTS if e.get(k) is not None)
        if "note" in e and not isinstance(e["note"], str):
            problems.append(f"{where}: note must be a string")
        return
    if status not in STATUSES:
        problems.append(f"{where}: status {status!r} is not one of {[*STATUSES, SET_NOT_MEASURED]}")
    flim, fsafe = e.get("flim_n"), e.get("fsafe_n")
    for k, v in (("flim_n", flim), ("fsafe_n", fsafe)):
        if v is not None and not (_number(v) and v > 0):
            problems.append(f"{where}: {k} must be a positive number or null")
    if status in FLIM_REQUIRED and flim is None:
        problems.append(f"{where}: status {status} needs flim_n")
    if status in FLIM_ABSENT and flim is not None:
        problems.append(f"{where}: status {status} has no observed median, so flim_n must be null")
    if status in FSAFE_REQUIRED and fsafe is None:
        problems.append(f"{where}: status {status} needs fsafe_n")
    if status in FSAFE_ABSENT and fsafe is not None:
        problems.append(f"{where}: status {status} cannot estimate F_safe, so fsafe_n must be null")
    if _number(flim) and _number(fsafe) and fsafe > flim:
        problems.append(f"{where}: fsafe_n {fsafe} is above flim_n {flim}")
    rng = e.get("tested_range_n")
    if rng is None:
        if status not in ("Unscored", *TESTS_MAY_BE_LEFT_OUT):
            problems.append(f"{where}: tested_range_n is needed unless the status is Unscored or provisional")
    elif not (isinstance(rng, list) and len(rng) == 2 and all(_number(v) for v in rng) and 0 <= rng[0] < rng[1]):
        problems.append(f"{where}: tested_range_n must be [low, high] with 0 <= low < high")
    elif _number(flim) and flim > rng[1]:
        # A force above the tested range fails, so a limit above it cannot be scored.
        problems.append(f"{where}: flim_n {flim} is above the tested range top {rng[1]}")
    elif _number(flim) and flim < rng[0]:
        # Flim is an observed median, so the tests must have gone down to it.
        problems.append(f"{where}: flim_n {flim} is below the tested range bottom {rng[0]}")
    n = e.get("n_specimens")
    if not (isinstance(n, int) and not isinstance(n, bool) and n >= 0):
        problems.append(f"{where}: n_specimens must be a non-negative integer")
    left_out = e.get("jig") is None and status in TESTS_MAY_BE_LEFT_OUT
    if not left_out and not (isinstance(e.get("jig"), dict) and e.get("jig")):
        problems.append(f"{where}: jig must be a nonempty object (the jig condition of the tests)")
    srcs = e.get("source_records_sha256")
    if srcs is None:
        if status in FSAFE_REQUIRED:
            problems.append(f"{where}: status {status} needs source record hashes")
    elif not isinstance(srcs, list) or not all(is_hex64(s) for s in srcs):
        problems.append(f"{where}: source_records_sha256 must be a list of lower-case sha256 hex strings, or null")
    elif not srcs and status != "Unscored":
        problems.append(f"{where}: no source record hash (null when there is none to give)")
    if "note" in e and not isinstance(e["note"], str):
        problems.append(f"{where}: note must be a string")


def validate(data, name: str = None) -> list:
    """Every problem of a limits file's content; `name` is its file name, checked against the version."""
    problems = []
    if not isinstance(data, dict):
        return ["the file is not a JSON object"]
    missing = [k for k in TOP_KEYS if k not in data]
    extra = [k for k in data if k not in TOP_KEYS + OPTIONAL_TOP_KEYS]
    if missing:
        problems.append(f"missing keys {missing}")
    if extra:
        problems.append(f"unknown keys {extra}")
    if data.get("format") != FORMAT or data.get("format_version") != FORMAT_VERSION:
        problems.append(f"format must be {FORMAT} {FORMAT_VERSION}")
    version = data.get("version")
    m = VERSION_RE.fullmatch(version) if isinstance(version, str) else None
    if m is None:
        problems.append(f"version {version!r} is not <yyyymmdd>_<source>, such as 20261224_press")
    else:
        try:
            day = datetime.datetime.strptime(m.group(1), "%Y%m%d").date()
        except ValueError:
            problems.append(f"version {version} does not start with a calendar date")
        else:
            if data.get("date") != day.isoformat():
                problems.append(f"date {data.get('date')!r} is not the version's date {day.isoformat()}")
        if data.get("source") != m.group(2):
            problems.append(f"source {data.get('source')!r} is not the version's source {m.group(2)}")
        if name is not None and name != file_name(version):
            problems.append(f"file name {name} is not {file_name(version)}")
    if not isinstance(data.get("pilot"), bool):
        problems.append("pilot must be true or false")
    if data.get("scoring_rule") not in SCORING_RULES:
        problems.append(f"scoring_rule must be one of {list(SCORING_RULES)}")
    if "note" in data and not isinstance(data["note"], str):
        problems.append("note must be a string")
    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        problems.append("entries must be a nonempty list")
        return problems
    seen = set()
    for i, e in enumerate(entries):
        check_entry(i, e, problems)
        if isinstance(e, dict):
            key = (e.get("species"), e.get("grade"))
            if key in seen:
                problems.append(f"entries[{i}]: {key[0]} {key[1]} is listed twice")
            seen.add(key)
    return problems


def validate_file(path) -> list:
    """Every problem of a limits file on disk."""
    path = Path(path)
    try:
        data = strict_json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        return [f"unreadable: {e}"]
    return validate(data, name=path.name)


def without_notes(data: dict) -> dict:
    return {**{k: v for k, v in data.items() if k != "note"},
            "entries": [{k: v for k, v in e.items() if k != "note"} for e in data["entries"]]}


def load(path) -> tuple:
    """A valid limits file's content and the sha256 that names it (NAMED_BEFORE); raises ValueError listing the problems."""
    path = Path(path)
    problems = validate_file(path)
    if problems:
        raise ValueError(f"{path.name}: " + "; ".join(problems))
    raw = path.read_bytes()
    data = strict_json.loads(raw.decode("utf-8"))
    return data, NAMED_BEFORE.get(signature(without_notes(data)), hashlib.sha256(raw).hexdigest())


def entry(data: dict, species: str, grade: str) -> dict:
    for e in data["entries"]:
        if e["species"] == species and e["grade"] == grade:
            return e
    raise KeyError(f"no limit for {species} {grade} in limits_{data['version']}")


def role(e: dict) -> str:
    """Scoring role of an entry; a limit under 3 x the minimum holding force is force-only."""
    r = ROLE_SCORED if e["status"] == SET_NOT_MEASURED else STATUS_ROLES[e["status"]]
    limit = scoring_limit_of(e, r)
    if r != ROLE_FORCE_ONLY and limit / protocol.MIN_HOLD_FORCE_N < protocol.LIMIT_TO_HOLD_MIN_RATIO:
        return ROLE_FORCE_ONLY
    return r


def scoring_limit_of(e: dict, r: str):
    if r == ROLE_SCORED:
        return e["flim_n"]
    if r == ROLE_QUALIFIED:
        return e["tested_range_n"][1]
    return None


def scoring_limit(e: dict):
    """The limit the score uses (v1.0 nominal rule): Flim, the tested-range top when qualified, None if force-only."""
    return scoring_limit_of(e, role(e))


def limit_given(e: dict) -> float:
    """The limit_n given to the policy: the scoring limit, or the top of the tested range of a force-only grade."""
    limit = scoring_limit(e)
    if limit is not None:
        return limit
    if e.get("tested_range_n") is None:
        raise ValueError(f"{e['species']} {e['grade']} has neither a scoring limit nor a tested range to give")
    return e["tested_range_n"][1]


def share_of(row) -> float:
    """The share of its grade's limit that a frozen row gives the policy and is judged on: all of it unless the row says so."""
    return float(row.get("given_share", 1.0))


def given_to_policy(data: dict, shape: str, species: str, grade: str, task_grades=(), share=1.0):
    """The `limit_n` the runner gives the policy.

    shape "one" (PG-T2): the limit of the row's own grade. shape "ascending_list_of_3" (PG-T3): the limits of the
    task's three grades in ascending order, without grade labels, the same list whatever the row's grade.
    `share` is the row's (share_of).
    """
    if shape == "one":
        return share * limit_given(entry(data, species, grade))
    if shape == "ascending_list_of_3":
        if grade not in task_grades or len(task_grades) != 3:
            raise ValueError(f"{species} {grade} is not one of the task's three grades {task_grades}")
        return sorted(share * limit_given(entry(data, species, g)) for g in task_grades)
    raise ValueError(f"unknown limit shape {shape!r}")


def scoring_sha256(data: dict, grades) -> str:
    """SHA-256 of what a score takes from the limits file for these (species, grade) pairs: the rule, and of each grade its role,
    its scoring limit and the limit given to the policy. Files that differ in anything else, such as notes, specimens or their
    name, give the same hash."""
    used = []
    for species, grade in sorted(set(grades)):
        try:
            e = entry(data, species, grade)
        except KeyError:   # its records are refused
            used.append([species, grade, None, None, None])
            continue
        limit = scoring_limit(e)
        given = None if limit is None and e.get("tested_range_n") is None else limit_given(e)
        used.append([species, grade, role(e), *(None if v is None else float(v) for v in (limit, given))])
    return signature({"scoring_rule": data["scoring_rule"], "limits": used})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spaceai_benchmark.limits",
                                 description="Validate force limits files limits_<version>.json.")
    ap.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    bad = 0
    for f in args.files:
        problems = validate_file(f)
        if problems:
            bad += 1
            print(f"{f}: {len(problems)} problems")
            for p in problems:
                print(f"  - {p}")
        else:
            print(f"{f}: valid")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
