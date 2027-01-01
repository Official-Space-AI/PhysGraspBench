#!/usr/bin/env python3
"""Carry our results files over to a version of the benchmark that has another number and the same rows, limits and signatures.

    python tools/renumber_results.py --from 1.0.0rc1             # says what it would do
    python tools/renumber_results.py --from 1.0.0rc1 --write     # does it, after the number in the package was raised

The number of the package stands in every results file and in the scoring signature. So a new number alone makes our files those of another
version, and `compare` holds no new result against them.

A file is carried over when it is, to the last letter, what this code makes under the old number: `release.problems` works out the frozen
sets, the limits, the rollout signatures, the scorers and the scoring signatures again. Then the number, the scorers and their signatures
become those of this version, and nothing else. The file says so under `renumbered`, with the sha256 of the file it was, and `before` gives that
file back byte for byte. One file that does not pass stops it with the reason, and no file is written. A signature holds the constants of a
scorer and not its code: whether the code still judges alike is for whoever raises the number to say.

No record is read and nothing is scored again.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spaceai_benchmark import __version__, release, results  # noqa: E402

FOLDERS = ("docs/evidence",)


def text_of(body) -> str:
    """A results file as the commands that make one write it."""
    return json.dumps(body, indent=2, allow_nan=False) + "\n"


def sha256(text) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def numbered(body, version, root=ROOT) -> dict:
    """The file with the number of `version`, and the scorers and scoring signatures that follow from it."""
    task_id, = body["release"]["frozen_sets"]
    scorers = release.of(task_id, str(root), version)["scorers"]
    entries = [{**e, "scorer": dict(scorers[e["task"], e["cell"]][0]), "scoring_signature": scorers[e["task"], e["cell"]][1]}
               for e in body["results"]]
    return {**body, "benchmark_version": version, "results": entries}


def before(body, root=ROOT) -> str:
    """The text of the file that a renumbered one was."""
    return text_of(numbered({k: v for k, v in body.items() if k != results.RENUMBERED}, body[results.RENUMBERED]["from"], root))


def renumber(text, old, new=__version__, root=ROOT) -> str:
    """The text of a results file of version `old` as one of version `new`; ValueError says why it cannot be one. A file that was carried
    over before goes from the file it was at first, so that it always names the version that scored it."""
    body = json.loads(text)
    if text_of(body) != text:
        raise ValueError("would not come back byte for byte: it was not written by the commands that make a results file")
    wrong = release.problems(body, root, old)
    if wrong:
        more = f" (and {len(wrong) - 3} more)" if len(wrong) > 3 else ""
        raise ValueError(f"is not what these rules make under {old}: " + "; ".join(wrong[:3]) + more)
    if results.RENUMBERED in body:
        first, was = before(body, root), body[results.RENUMBERED]
        if sha256(first) != was["file_sha256"]:
            raise ValueError(f"does not give back the file of {was['from']} that it names")
        return renumber(first, was["from"], new, root)
    out = {**numbered(body, new, root), results.RENUMBERED: {
        "from": old, "file_sha256": sha256(text),
        "why": f"Scored by {old}. The frozen rows, the limits and all else that the signatures hold are the same in {new}: only the number, and "
               "the signatures that hold it, were changed."}}
    if before(out, root) != text:
        raise ValueError("does not come back byte for byte")
    wrong = release.problems(out, root, new)
    if wrong:
        raise ValueError(f"is not one of {new} afterwards: " + "; ".join(wrong[:3]))
    return text_of(out)


def found(root=ROOT) -> dict:
    """{path: its version} of the results files of the repository."""
    out = {}
    for path in sorted(p for folder in FOLDERS for p in (Path(root) / folder).rglob("*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(body, dict) and body.get("format") == results.FORMAT:
            out[path] = body.get("benchmark_version")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--from", dest="old", required=True, metavar="VERSION", help="the number the files have now")
    p.add_argument("--write", action="store_true", help="write the files; without it nothing is changed")
    a = p.parse_args(argv)
    if a.old == __version__:
        p.exit(2, f"the package still is {__version__}: raise its number first\n")
    new, wrong, files = {}, [], found(ROOT)
    for path, version in files.items():
        if version == a.old:
            try:
                new[path] = renumber(path.read_text(encoding="utf-8"), a.old, __version__, ROOT)
            except ValueError as why:
                wrong.append(f"{path.relative_to(ROOT)}: {why}")
        else:
            print(f"left as it is, of version {version}: {path.relative_to(ROOT)}")
    if wrong or not new:
        p.exit(2, "\n".join(["Nothing was written.", *(wrong or [f"No results file of version {a.old}."])]) + "\n")
    for path, text in new.items():
        if a.write:
            path.write_text(text, encoding="utf-8")
        print(f"{'now' if a.write else 'can be'} {__version__}: {path.relative_to(ROOT)}")
    if not a.write:
        print("Nothing was written; --write does it.")


if __name__ == "__main__":
    main()
