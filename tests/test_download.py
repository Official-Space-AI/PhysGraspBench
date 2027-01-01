"""The download command on a small copy of the data repository: what it installs, and what it refuses."""

import json
import re
import sys
import threading
import time
import types

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from spaceai_benchmark import download as D


@pytest.fixture
def copy(tmp_path):
    root = tmp_path / "copy"
    for name in ("demos/pgt5_insert/data/chunk-000", "demos/pgt5_insert/meta/episodes", "frozen/pg-t2"):
        (root / name).mkdir(parents=True)
    pq.write_table(pa.table({"a": [1, 2, 3]}), root / "demos/pgt5_insert/data/chunk-000/file-000.parquet")
    pq.write_table(pa.table({"a": [1]}), root / "demos/pgt5_insert/meta/episodes/file-000.parquet")
    (root / "frozen/pg-t2/train.jsonl").write_text('{"row_id": 0}\n{"row_id": 1}\n')
    (root / D.SETS).write_text(json.dumps({
        "demos": {"about": "demonstrations", "folder": "demos/pgt5_insert", "to": "data/pgt5_insert"},
        "rows": {"about": "rows", "folder": "frozen/pg-t2", "to": "frozen/pg-t2"}}))
    D.write_index(root)
    return root


def run(copy, to, *sets):
    D.main([*sets, "--from", str(copy), "--to", str(to)])


def test_sets_go_where_the_index_says_and_a_second_time_nothing_changes(copy, tmp_path, capsys):
    to = tmp_path / "to"
    run(copy, to, "demos", "rows")
    assert json.loads((copy / D.INDEX).read_text())["sets"]["demos"]["rows"] == {"parquet": 3}     # not meta's
    assert pq.read_table(to / "data/pgt5_insert/data/chunk-000/file-000.parquet").num_rows == 3
    assert (to / "frozen/pg-t2/train.jsonl").read_bytes() == (copy / "frozen/pg-t2/train.jsonl").read_bytes()
    assert sorted(p.name for p in to.iterdir()) == ["data", "frozen"]
    said = capsys.readouterr().out
    assert "demos: done, 2 files, " in said and ", 3 rows (parquet), in " in said and "none" not in said
    run(copy, to, "demos")
    assert "already there" in capsys.readouterr().out


def test_another_file_in_the_place_is_kept_and_nothing_is_installed(copy, tmp_path):
    mine = tmp_path / "to/data/pgt5_insert/meta/episodes/file-000.parquet"
    mine.parent.mkdir(parents=True)
    mine.write_text("mine")
    with pytest.raises(SystemExit, match="other ones"):
        run(copy, tmp_path / "to", "demos")
    assert mine.read_text() == "mine" and not (tmp_path / "to/data/pgt5_insert/data").exists()


def test_another_file_of_the_same_size_is_another_file(copy, tmp_path):
    mine = tmp_path / "to/frozen/pg-t2/train.jsonl"
    mine.parent.mkdir(parents=True)
    mine.write_text('{"row_id": 0}\n{"row_id": 7}\n')
    with pytest.raises(SystemExit, match="1 files are there already and are other ones"):
        run(copy, tmp_path / "to", "rows")
    assert '"row_id": 7' in mine.read_text()


@pytest.mark.parametrize("where", ["to", "folder", "path"])
def test_an_index_that_names_a_place_outside_installs_nothing(copy, tmp_path, where):
    index = json.loads((copy / D.INDEX).read_text())
    s = index["sets"]["rows"]
    if where == "path":
        s["files"][0]["path"] = "../../../outside/train.jsonl"
    else:
        s[where] = "../outside"
    (copy.parent / "outside").mkdir()
    (copy.parent / "outside/train.jsonl").write_bytes((copy / "frozen/pg-t2/train.jsonl").read_bytes())
    (copy / D.INDEX).write_text(json.dumps(index))
    with pytest.raises(SystemExit, match="a path outside its folder"):
        run(copy, tmp_path / "in/to", "rows")
    assert [p.name for p in (tmp_path / "in/to").iterdir()] == [".spaceai-download"] and not (tmp_path / "in/outside").exists()


def test_a_copy_with_another_index_than_the_release_names_is_said(copy, tmp_path, monkeypatch, capsys):
    run(copy, tmp_path / "to", "rows")
    assert "not checked itself" in capsys.readouterr().out
    monkeypatch.setattr(D, "RELEASE", tmp_path / "data.json")
    (tmp_path / "data.json").write_text(json.dumps({"repo": "someone/data", "revision": "a" * 40, "index_sha256": D.sha256(copy / D.INDEX)}))
    run(copy, tmp_path / "to", "rows")
    assert "not checked itself" not in capsys.readouterr().out


def release_of(copy, tmp_path, monkeypatch, to_come):
    """The release names the copy's index, and says what is to come."""
    monkeypatch.setattr(D, "RELEASE", tmp_path / "data.json")
    (tmp_path / "data.json").write_text(json.dumps({"repo": "someone/data", "revision": "a" * 40, "index_sha256": D.sha256(copy / D.INDEX),
                                                    "to_come": to_come}))


def test_what_is_to_come_is_said(copy, tmp_path, monkeypatch, capsys):
    release_of(copy, tmp_path, monkeypatch, {"later": "7 demonstrations, added in spring", "rows": "5 more rows, added in spring"})
    with pytest.raises(SystemExit, match="later is not there yet: 7 demonstrations, added in spring. Nothing was installed"):
        run(copy, tmp_path / "to", "demos", "later")
    assert not (tmp_path / "to/data").exists()
    run(copy, tmp_path / "to", "rows", "--list")
    said = capsys.readouterr().out
    assert re.search(r"later +to come  7 demonstrations", said) and "rows: not all of it is there yet, to come are 5 more rows" in said
    (copy / "frozen/pg-t2/more.jsonl").write_text('{"row_id": 2}\n')        # a later revision, which has the rest of the rows
    D.write_index(copy)
    run(copy, tmp_path / "of-a-copy", "rows")
    assert "not all of it" not in capsys.readouterr().out


@pytest.mark.parametrize("name", json.loads(D.RELEASE.read_text()).get("to_come", {}))
def test_the_sets_that_this_release_lacks_are_said(copy, tmp_path, name):
    with pytest.raises(SystemExit, match=rf"{name} is not there yet: \d+ .*, added when the data repository becomes public"):
        run(copy, tmp_path / "to", name)


def test_a_damaged_file_stops_the_install(copy, tmp_path):
    (copy / "frozen/pg-t2/train.jsonl").write_text('{"row_id": 0}\n{"row_id": 7}\n')
    with pytest.raises(SystemExit, match="sha256"):
        run(copy, tmp_path / "to", "rows")
    assert not (tmp_path / "to/frozen").exists()


def test_a_small_set_has_a_size():
    assert [D.size_of([{"bytes": n}, {"bytes": 0}]) for n in (78140, 232_569_288, 33_982_364_880)] == ["0.08 MB", "0.23 GB", "33.98 GB"]


def test_files_are_fetched_side_by_side(copy, tmp_path, monkeypatch):
    both, fetch = threading.Barrier(2, timeout=20), D.Source.fetch

    def meet(self, path, into):
        if path != D.INDEX:
            both.wait()                 # passes only when the two files of the set are under way together
        return fetch(self, path, into)

    monkeypatch.setattr(D.Source, "fetch", meet)
    run(copy, tmp_path / "to", "demos")
    assert len([p for p in (tmp_path / "to/data").rglob("*") if p.is_file()]) == 2


def test_a_fetch_that_fails_starts_no_other_and_the_next_try_goes_on(copy, tmp_path, monkeypatch):
    for i in range(50):
        (copy / f"frozen/pg-t2/{i:02}.bin").write_bytes(bytes([i]))
    D.write_index(copy)
    asked, fetch = [], D.Source.fetch

    def cut(self, path, into):
        asked.append(path)
        if path.endswith("00.bin"):
            raise ConnectionError("the line went dead")
        time.sleep(0.02)
        return fetch(self, path, into)

    monkeypatch.setattr(D, "AT_ONCE", 1)
    monkeypatch.setattr(D.Source, "fetch", cut)
    with pytest.raises(ConnectionError, match="dead"):
        run(copy, tmp_path / "to", "rows")
    assert len(asked) < 50 and not (tmp_path / "to/frozen").exists() and (tmp_path / "to/.spaceai-download").exists()
    monkeypatch.setattr(D.Source, "fetch", fetch)
    run(copy, tmp_path / "to", "rows")
    assert len(list((tmp_path / "to/frozen/pg-t2").iterdir())) == 51


def test_the_files_are_counted_on_the_way_and_a_set_without_rows_says_nothing_of_them(copy, tmp_path, capsys):
    (copy / "frozen/pg-t2/train.jsonl").unlink()
    for i in range(200):
        (copy / f"frozen/pg-t2/{i:03}.bin").write_bytes(bytes(1000))
    D.write_index(copy)
    run(copy, tmp_path / "to", "rows")
    said = [line for line in capsys.readouterr().out.splitlines() if line.startswith("rows: ")]
    assert said == ["rows: 200 files to fetch, 0.20 MB", "rows: 100 of 200 files, 0.10 MB of 0.20 MB",
                    "rows: 200 of 200 files, 0.20 MB of 0.20 MB", f"rows: done, 200 files, 0.20 MB, in {tmp_path / 'to/frozen/pg-t2'}"]


def test_a_wrong_number_of_rows_stops_the_install(copy, tmp_path):
    index = json.loads((copy / D.INDEX).read_text())
    index["sets"]["rows"]["rows"] = {"jsonl": 3}
    (copy / D.INDEX).write_text(json.dumps(index))
    with pytest.raises(SystemExit, match="rows"):
        run(copy, tmp_path / "to", "rows")
    assert not (tmp_path / "to/frozen").exists()


@pytest.mark.parametrize("bad", ["../x", "/etc/x", "a/../../x", ""])
def test_the_index_may_not_name_a_path_outside(bad):
    with pytest.raises(D.DataError, match="outside"):
        D.safe(bad)


def test_an_unknown_set_and_a_release_without_a_repository_are_said(copy, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="no set"):
        run(copy, tmp_path / "to", "nothing")
    monkeypatch.setattr(D, "RELEASE", tmp_path / "data.json")
    (tmp_path / "data.json").write_text('{"repo": null, "revision": null, "index_sha256": null}')
    with pytest.raises(SystemExit, match="--from"):
        D.main(["demos", "--to", str(tmp_path / "to")])


def test_what_hugging_face_refuses_is_said_in_a_line(copy, tmp_path, monkeypatch):
    class NotFound(OSError):
        pass

    def answer(code):
        exc = OSError(f"{code} Client Error")
        exc.response = types.SimpleNamespace(status_code=code)
        return exc

    forbidden = OSError("Please check your connection")     # what the library makes of a 403
    forbidden.__cause__ = answer(403)
    refused = [NotFound("404 Client Error\nand a page of advice"), answer(401), forbidden]
    raised = [*refused, answer(500), OSError("no route to the host\nand a page of advice")]

    def hf_hub_download(*args, **kwargs):
        raise raised.pop(0)

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = hf_hub_download
    errors = types.ModuleType("huggingface_hub.errors")
    errors.RepositoryNotFoundError = NotFound
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    utils, quiet = types.ModuleType("huggingface_hub.utils"), []
    utils.disable_progress_bars = lambda: quiet.append(1)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    for _ in refused:
        with pytest.raises(SystemExit) as end:
            D.main(["--list", "--to", str(tmp_path / "to")])
        assert re.fullmatch(r"\[download\] no access to \S+ on Hugging Face: you are not logged in, .*hf auth logout.*hf auth login.*", end.value.code)
    assert quiet                            # no bar for each file: `install` counts them
    with pytest.raises(SystemExit, match=r"500 Client Error\. Run the command again"):
        D.main(["--list", "--to", str(tmp_path / "to")])
    with pytest.raises(SystemExit, match=r"no route to the host\. Run"):
        D.main(["--list", "--to", str(tmp_path / "to")])
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)           # as when it is not installed
    with pytest.raises(SystemExit, match="not installed"):
        D.main(["--list", "--to", str(tmp_path / "to")])
    with pytest.raises(SystemExit, match="whole copy"):
        D.main(["--list", "--from", str(tmp_path / "elsewhere"), "--to", str(tmp_path / "to")])


def test_the_index_of_the_repository_must_be_the_pinned_one(copy, tmp_path, monkeypatch):
    release = {"repo": "someone/data", "revision": "a" * 40, "index_sha256": D.sha256(copy / D.INDEX)}
    fetched = []

    def fetch(self, path, into):
        fetched.append(path)
        (into / path).parent.mkdir(parents=True, exist_ok=True)
        (into / path).write_bytes((copy / path).read_bytes())
        return into / path

    monkeypatch.setattr(D.Source, "fetch", fetch)
    assert set(D.Source(release).index(tmp_path / "a")["sets"]) == {"demos", "rows"} and fetched == [D.INDEX]
    with pytest.raises(D.DataError, match="not the one"):
        D.Source({**release, "index_sha256": "0" * 64}).index(tmp_path / "b")
