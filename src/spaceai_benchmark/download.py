"""The released data: evaluation sets, demonstrations, baseline records and assets, checked before they are installed.

    python -m spaceai_benchmark.download --list
    python -m spaceai_benchmark.download pg-t2-demos
    python -m spaceai_benchmark.download pg-t2-demos --from /path/to/a/copy

Where the data is, at which revision and with which index is read from one file, `data/release/data.json`. The index of the data
repository, `index.json`, gives the size and sha256 of every file, where it goes and how many rows its set has. A set is
downloaded beside its place first; only when every file has its sha256 and the rows are counted does it go in. A file that is
already there and is another one is never overwritten: nothing of that set is installed. The index has to be the one the release
names; a copy given with `--from` may have another, of a later revision, and the command then says so. What that revision lacks still is
under `to_come` in the same file, and the command says that too.

`python -m spaceai_benchmark.download --index FOLDER` writes the index of a copy of the data repository from its `sets.json`.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RELEASE = Path(__file__).parent / "data" / "release" / "data.json"
FORMAT = "spaceai-benchmark-data"
INDEX, SETS = "index.json", "sets.json"
SET_KEYS = ("about", "folder", "to", "rows")        # rows: what each kind of row file of the set holds, {} for none
AT_ONCE = 8                                         # files fetched side by side, as many as huggingface_hub's snapshot_download


class DataError(ValueError):
    pass


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def size_of(files) -> str:
    """The size of files of the index, in GB, small ones in MB."""
    n = sum(f["bytes"] for f in files)
    return f"{n / 1e9:.2f} GB" if n >= 1e7 else f"{n / 1e6:.2f} MB"


def rows_of(folder, files) -> dict:
    """{"parquet": rows, "jsonl": rows} of a set's data files; those of a LeRobot dataset's `meta` folder are not data."""
    n = {}
    for f in files:
        if f.endswith(".parquet") and "meta/" not in f:
            import pyarrow.parquet as pq

            n["parquet"] = n.get("parquet", 0) + pq.ParquetFile(Path(folder) / f).metadata.num_rows
        elif f.endswith(".jsonl"):
            n["jsonl"] = n.get("jsonl", 0) + sum(bool(line.strip()) for line in open(Path(folder) / f, encoding="utf-8"))
    return n


def safe(path: str) -> str:
    """A path inside a folder, as the index may name it."""
    p = Path(path)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise DataError(f"the index names {path!r}, a path outside its folder")
    return path


def write_index(folder) -> dict:
    """index.json of a copy of the data repository: for each set of its sets.json, the files with size and sha256, and the rows."""
    folder, out = Path(folder), {}
    for name, s in json.loads((folder / SETS).read_text(encoding="utf-8")).items():
        root = folder / safe(s["folder"])
        files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        if not files:
            raise DataError(f"{name}: {root} is empty")
        out[name] = {"about": s["about"], "folder": s["folder"], "to": safe(s["to"]), "rows": rows_of(root, files),
                     "files": [{"path": f, "bytes": (root / f).stat().st_size, "sha256": sha256(root / f)} for f in files]}
    body = {"format": FORMAT, "sets": out}
    (folder / INDEX).write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    return body


class Source:
    """The data repository on Hugging Face at the pinned revision, or a copy of it in a folder."""

    def __init__(self, release: dict, folder=None):
        self.release, self.folder = release, Path(folder) if folder else None
        self.to_come = release.get("to_come", {})       # {set: what of it the revision lacks}
        if not self.folder and not (release["repo"] and release["revision"] and release["index_sha256"]):
            raise DataError("this version names no data repository; give a copy of it with --from FOLDER; give a copy of it with --from FOLDER")

    def fetch(self, path: str, into: Path) -> Path:
        """A file of the repository, put at `into`/`path`."""
        if self.folder:
            if not (self.folder / path).is_file():
                raise DataError(f"{self.folder / path} is not there: --from takes a whole copy of the data repository")
            (into / path).parent.mkdir(parents=True, exist_ok=True)
            return Path(shutil.copyfile(self.folder / path, into / path))
        try:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import RepositoryNotFoundError
            from huggingface_hub.utils import disable_progress_bars
        except ModuleNotFoundError:
            raise DataError("huggingface_hub is not installed; the extra `data` brings it (README.md, the install command)") from None
        disable_progress_bars()         # one or two lines a file would bury the count that install prints
        repo = self.release["repo"]
        try:
            return Path(hf_hub_download(repo, path, repo_type="dataset", revision=self.release["revision"], local_dir=into))
        except OSError as exc:
            # A private repository looks as if it were not there. What the library makes of a 403 speaks of the connection.
            answers = [getattr(getattr(e, "response", None), "status_code", None) for e in (exc, exc.__cause__)]
            if isinstance(exc, RepositoryNotFoundError) or 401 in answers or 403 in answers:
                raise DataError(f"no access to {repo} on Hugging Face: you are not logged in, your token is no longer valid, or your account may "
                                "not read it. Log out (hf auth logout) or log in with one that may (hf auth login), or give a copy of the data with --from FOLDER") from exc
            raise DataError(f"{path} could not be fetched from {repo}: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}. "
                            "Run the command again, it goes on where it stopped") from exc

    def index(self, into: Path) -> dict:
        path = self.fetch(INDEX, into)
        want = self.release["index_sha256"]
        if sha256(path) != want:
            if not self.folder:
                raise DataError(f"{INDEX} of {self.release['repo']} is not the one this version of the benchmark names")
            print(f"[download] the {INDEX} of {self.folder} is not the one this version of the benchmark names: the files are checked "
                  "against it, and it is not checked itself")
        body = json.loads(path.read_text(encoding="utf-8"))
        if body.get("format") != FORMAT:
            raise DataError(f"{path}: not an index of the benchmark's data")
        if sha256(path) != want:                        # another revision, which may have them
            self.to_come = {n: what for n, what in self.to_come.items() if n not in body["sets"]}
        return body


def install(source: Source, name: str, s: dict, to: Path, work: Path, log=print) -> int:
    """Put a set in its place below `to`; the number of files that were not there yet."""
    root, todo, other = to / safe(s["to"]), [], []
    safe(s["folder"])
    for f in s["files"]:
        at = root / safe(f["path"])
        if not at.exists():
            todo.append(f)
        elif at.stat().st_size != f["bytes"] or sha256(at) != f["sha256"]:
            other.append(str(at))
    if other:
        raise DataError(f"{name}: {len(other)} files are there already and are other ones, such as {other[0]}; nothing was "
                        "installed. Move them away, or install into another folder with --to")
    if not todo:
        log(f"{name}: already there, {len(s['files'])} files checked")
        return 0

    def get(f):
        path = source.fetch(f"{s['folder']}/{f['path']}", work)
        if path.stat().st_size != f["bytes"] or sha256(path) != f["sha256"]:
            raise DataError(f"{name}: {f['path']} did not arrive whole (sha256); nothing was installed, run the command again")
        return path

    held, here, said = {}, [], time.monotonic()
    log(f"{name}: {len(todo)} files to fetch, {size_of(todo)}")
    with ThreadPoolExecutor(AT_ONCE) as pool:
        jobs = {pool.submit(get, f): f for f in todo}
        try:
            for i, job in enumerate(as_completed(jobs)):
                held[jobs[job]["path"]] = job.result()
                here.append(jobs[job])
                if (i + 1) % 100 == 0 or time.monotonic() - said > 10:
                    log(f"{name}: {i + 1} of {len(todo)} files, {size_of(here)} of {size_of(todo)}")
                    said = time.monotonic()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)      # the files under way end, no other one starts
            raise
    if len(todo) == len(s["files"]) and rows_of(work / s["folder"], [f["path"] for f in todo]) != s["rows"]:
        raise DataError(f"{name}: the rows are not the {s['rows']} of the index; nothing was installed")
    for f in todo:
        at = root / f["path"]
        at.parent.mkdir(parents=True, exist_ok=True)
        if at.exists():
            raise DataError(f"{name}: {at} appeared meanwhile")
        os.replace(held[f["path"]], at)
    rows = "".join(f", {n:,} rows ({kind})" for kind, n in s["rows"].items())
    log(f"{name}: done, {len(todo)} files, {size_of(todo)}{rows}, in {root}")
    return len(todo)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m spaceai_benchmark.download", description=__doc__.split("\n\n")[0])
    p.add_argument("sets", nargs="*", help="sets to install; see --list")
    p.add_argument("--list", action="store_true", help="the sets, their size and what they are")
    p.add_argument("--from", dest="folder", help="a copy of the data repository, in place of Hugging Face")
    p.add_argument("--to", default=".", help="folder that gets them: the benchmark's own by default, run from there")
    p.add_argument("--index", metavar="FOLDER", help="write the index of a copy of the data repository")
    a = p.parse_args(argv)
    if a.index:
        body = write_index(a.index)
        print(f"{Path(a.index) / INDEX}: {len(body['sets'])} sets, sha256 {sha256(Path(a.index) / INDEX)}")
        return
    if not a.sets and not a.list:
        p.error("name the sets to install, or --list")
    to = Path(a.to)
    work = to / ".spaceai-download"
    try:
        source = Source(json.loads(RELEASE.read_text(encoding="utf-8")), a.folder)
        work.mkdir(parents=True, exist_ok=True)
        sets = source.index(work)["sets"]
        if a.list:
            for name, s in sets.items():
                print(f"{name:24} {size_of(s['files']):>10}  {s['about']}")
            for name, what in source.to_come.items():
                print(f"{name:24} {'to come':>10}  {what}")
        unknown = [n for n in a.sets if n not in sets]
        later = [f"{n} is not there yet: {source.to_come[n]}" for n in unknown if n in source.to_come]
        if later:
            raise DataError("; ".join(later) + ". Nothing was installed; --list shows the sets that are there")
        if unknown:
            raise DataError(f"no set {unknown}; there are {sorted(sets)}")
        for name in a.sets:
            install(source, name, sets[name], to, work)
            if name in source.to_come:
                print(f"{name}: not all of it is there yet, to come are {source.to_come[name]}")
        shutil.rmtree(work)          # kept when something failed, so that a second try does not fetch it all again
    except DataError as exc:
        sys.exit(f"[download] {exc}")


if __name__ == "__main__":
    main()
