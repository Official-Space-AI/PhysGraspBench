"""The DP evaluation's rows and their split into one-GPU shards (eval_rows.py, tools/dp_eval_shard.sh)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from spaceai_benchmark import freeze, frozen
from spaceai_benchmark.dp import eval_rows, eval_runs
from spaceai_benchmark.dp.policy import checkpoint_sha256, running_sha256, sampled_sha256
from spaceai_benchmark.runner import manifest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "dp_eval_shard.sh"
COUNTS = {"train": 120, "ga_s": 60, "ga_p": 60, "train_half": 120}


def frozen_set(tmp_path, counts=COUNTS, pg_t3=None):
    """A frozen set with the PG-T2 row files, and PG-T3's when given (row_id and card_id are all the evaluation
    reads)."""
    fz = tmp_path / "frozen"
    cells = []
    for task, task_counts in (("PG-T2", counts), ("PG-T3", pg_t3 or {})):
        for cell, n in task_counts.items():
            rows = [{"row_id": f"{task.lower()}-{cell}-{i:03d}", "card_id": f"tofu_g{1 + i % 3}"} for i in range(n)]
            entry = frozen.write_rows(rows, fz / task.lower() / f"{cell}.jsonl")
            cells.append({"task": task, "cell": cell, "rows_file": entry})
    man = {"schema": freeze.FROZEN_SET_SCHEMA, "cells": sorted(cells, key=lambda c: (c["task"], c["cell"])),
           "frozen_set_sha256": "f" * 64}
    (fz / "manifest.json").write_text(json.dumps(man))
    return fz


def test_the_list_is_policy_then_declared_cell_then_row_order(tmp_path):
    rows, sha = eval_rows.rows(frozen_set(tmp_path))
    assert sha == "f" * 64 and len(rows) == 360
    assert [r["cell"] for r in rows[::60]] == ["train", "train", "ga_s", "ga_p", "train_half", "train_half"]
    items = eval_rows.entries(rows)
    assert len(items) == 720 and items[0]["policy"] == "dp-vision" and items[360]["policy"] == "dp-touch"
    assert items[1] == {"policy": "dp-vision", "task": "PG-T2", "cell": "train", "row_id": "pg-t2-train-001",
                        "card_id": "tofu_g2"}


@pytest.mark.parametrize("n", [1, 7, 24])
def test_shards_cover_every_entry_once(tmp_path, n):
    items = eval_rows.entries(eval_rows.rows(frozen_set(tmp_path))[0])
    shards = [eval_rows.shard(items, k, n) for k in range(n)]
    keys = [(e["policy"], e["row_id"]) for s in shards for e in s]
    assert sorted(keys) == sorted((e["policy"], e["row_id"]) for e in items) and len(set(keys)) == 720
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
    assert eval_rows.shard(items, n - 1, n) == items[n - 1::n]
    bundles = [eval_rows.shard(items, k, n, 30) for k in range(n)]
    assert sorted(len(b) for b in bundles) == sorted(len(range(k, 24, n)) * 30 for k in range(n))
    assert all(b[i:i + 30] == items[30 * at:30 * at + 30] for k, b in enumerate(bundles)
               for i, at in zip(range(0, 720, 30), range(k, 24, n)))
    with pytest.raises(ValueError):
        eval_rows.shard(items, n, n)


def test_a_missing_cell_a_short_cell_or_a_changed_row_file_is_refused(tmp_path):
    with pytest.raises(KeyError, match="ga_p"):
        eval_rows.rows(frozen_set(tmp_path / "a", {"train": 120, "ga_s": 60, "train_half": 120}))
    with pytest.raises(ValueError, match="59 frozen rows"):
        eval_rows.rows(frozen_set(tmp_path / "b", {**COUNTS, "ga_s": 59}))
    fz = frozen_set(tmp_path / "c")
    with open(fz / "pg-t2" / "ga_p.jsonl", "a") as fh:
        fh.write("\n")
    with pytest.raises(frozen.FrozenSetChanged):
        eval_rows.rows(fz)
    assert eval_rows.main([str(fz)]) == 2


FAKE_PY = r"""#!/bin/bash
# The real Python for the row list; a stand-in for the runner that finishes a run, fails on the rows in $FAIL_ROWS
# and hangs on the rows in $SLOW_ROWS; like the runner it says in the run's manifest which checkpoint it ran.
case $2 in spaceai_benchmark.dp.eval_*) exec {py} "$@" ;; esac
while [ $# -gt 0 ]; do
  case $1 in --out) out=$2 ;; --frozen-row) row=${{2#*#}} ;; --checkpoint) ckpt=$2 ;; --policy) policy=$2 ;; esac
  shift
done
echo "$row" >> {calls}
mkdir -p "$out"
echo "{{\"policy\": \"$policy\", \"checkpoint_sha256\": \"$(cat "$ckpt.sha256")\"}}" > "$out/run_manifest.json"
case " $FAIL_ROWS " in *" $row "*) echo boom; exit "${{FAIL_RC:-1}}" ;; esac
case " $SLOW_ROWS " in *" $row "*) sleep 30 ;; esac
[ "$row" = "$SWAP_ROW" ] && echo new > "$ckpt/config.json"
echo '{{"status": "finished"}}' > "$out/run.json"
"""


def checkpoint(tmp_path, name, weights):
    """A checkpoint folder, and its hash beside it for the stand-in runner."""
    (tmp_path / name).mkdir(exist_ok=True)
    (tmp_path / name / "config.json").write_text(weights)
    sha = checkpoint_sha256(tmp_path / name)
    (tmp_path / f"{name}.sha256").write_text(sha)
    return sha


def shard(tmp_path, k, n, dry=False, fail="", **env_extra):
    fake = tmp_path / "py.sh"
    fake.write_text(FAKE_PY.format(py=sys.executable, calls=tmp_path / "calls.txt"))
    fake.chmod(0o755)
    for f in ("tofu.npz", "limits.json"):
        (tmp_path / f).write_text("x")
    for name in ("v", "t"):
        checkpoint(tmp_path, name, name)
    env = {**os.environ, "PY": sys.executable if dry else str(fake), "SPACEAI_BENCH_COMMIT": "abc1234",
           "FROZEN": str(tmp_path / "frozen"), "MESH": str(tmp_path / "tofu.npz"),
           "LIMITS": str(tmp_path / "limits.json"), "CKPT_VISION": str(tmp_path / "v"),
           "CKPT_TOUCH": str(tmp_path / "t"), "DRY_RUN": "1" if dry else "0", "FAIL_ROWS": fail, "TOGETHER": "1",
           "SWAP_ROW": "none", **env_extra}
    return subprocess.run(["bash", str(TOOL), str(k), str(n), str(tmp_path / "out")], env=env, capture_output=True,
                          text=True)


def test_a_shard_runs_its_rows_with_the_frozen_row_arguments(tmp_path):
    frozen_set(tmp_path)
    p = shard(tmp_path, 3, 24, dry=True)
    cmds = [line.split() for line in p.stdout.splitlines() if not line.startswith("[shard")]
    assert p.returncode == 0 and len(cmds) == 30
    assert [c[c.index("--frozen-row") + 1] for c in cmds[:2]] == ["PG-T2/train#pg-t2-train-003",
                                                                  "PG-T2/train#pg-t2-train-027"]
    c = cmds[-1]
    assert c[c.index("--policy") + 1] == "dp-touch" and c[c.index("--checkpoint") + 1] == f"{tmp_path}/t"
    assert c[c.index("--card") + 1] == f"{tmp_path}/frozen/cards/tofu_g1.toml"
    assert c[c.index("--device") + 1] == "cuda:0" and "--cameras" in c and "--record-video" in c
    assert c[c.index("--out") + 1] == f"{tmp_path}/out/dp-touch-s0/runs/pg-t2-train_half-099"
    assert not (tmp_path / "out" / "shards" / "N").exists()


def test_a_shard_skips_finished_and_failed_rows_moves_a_stopped_one_and_fails_while_rows_are_left(tmp_path):
    # Shard 0 of 120: dp-vision and dp-touch on train-000, ga_s-000 and train_half-000.
    frozen_set(tmp_path)
    mine = json.dumps({"policy": "dp-vision", "checkpoint_sha256": checkpoint(tmp_path, "v", "v")})
    runs = tmp_path / "out" / "dp-vision-s0" / "runs"
    for row, f, text in (("pg-t2-train-000", "run.json", '{"status": "finished"}'), ("pg-t2-ga_s-000", "FAILED", ""),
                         ("pg-t2-train_half-000", "steps.csv", "half")):
        (runs / row).mkdir(parents=True, exist_ok=True)
        (runs / row / f).write_text(text)
        (runs / row / "run_manifest.json").write_text(mine)
    p = shard(tmp_path, 0, 120, fail="pg-t2-train-000")
    calls = (tmp_path / "calls.txt").read_text().split()
    assert calls == ["pg-t2-train_half-000", "pg-t2-train-000", "pg-t2-ga_s-000", "pg-t2-train_half-000"]
    stale = list((tmp_path / "out" / "dp-vision-s0" / "preempted").iterdir())
    assert [s.name.split("_preempted_")[0] for s in stale] == ["pg-t2-train_half-000"]
    assert (stale[0] / "steps.csv").read_text() == "half"
    assert (tmp_path / "out" / "dp-touch-s0" / "runs" / "pg-t2-train-000" / "FAILED").exists()
    assert p.returncode == 1 and "4 finished, 2 failed (0 by the policy), 0 left of 6" in p.stdout
    assert shard(tmp_path, 0, 120).returncode == 1  # the failed rows are not run again
    assert len((tmp_path / "calls.txt").read_text().split()) == 4
    other = shard(tmp_path, 0, 24)
    assert other.returncode == 3 and "holds 120" in other.stdout
    ddim = shard(tmp_path, 0, 120, SPACEAI_DP_SAMPLER="DDIM-10")  # another policy may not go on in the same folder
    assert ddim.returncode == 3 and "holds as trained" in ddim.stdout
    several = shard(tmp_path, 0, 120, SPACEAI_DP_RUNS="8")
    assert several.returncode == 3 and "/runs holds 1, this shard has 8" in several.stdout


def test_a_row_its_policy_failed_is_told_from_one_the_machine_stopped(tmp_path):
    frozen_set(tmp_path)
    p = shard(tmp_path, 0, 120, fail="pg-t2-train-000", FAIL_RC=str(manifest.POLICY_FAILED))
    assert p.returncode == 1 and "4 finished, 2 failed (2 by the policy), 0 left of 6" in p.stdout


def test_a_second_checkpoint_in_the_same_root_is_refused_and_its_own_seed_gets_its_own_folder(tmp_path):
    frozen_set(tmp_path)
    assert shard(tmp_path, 0, 120).returncode == 0
    calls = tmp_path / "calls.txt"
    ran = calls.read_text().split()
    assert len(ran) == 6 and shard(tmp_path, 0, 120).returncode == 0 and calls.read_text().split() == ran
    sha = [checkpoint(tmp_path, d, d)[:12] for d in ("v", "v2")]
    p = shard(tmp_path, 0, 120, CKPT_VISION=str(tmp_path / "v2"))
    assert p.returncode == 3 and "finished" not in p.stdout and calls.read_text().split() == ran
    assert f"is not for dp-vision {sha[1]}: it is the folder of dp-vision {sha[0]}" in p.stdout
    assert shard(tmp_path, 0, 120, dry=True, CKPT_VISION=str(tmp_path / "v2")).returncode == 3
    p = shard(tmp_path, 0, 120, CKPT_VISION=str(tmp_path / "v2"), SEED="1", POLICIES="dp-vision")
    assert p.returncode == 0 and calls.read_text().split() == ran + ran[:3]
    assert len(list((tmp_path / "out" / "dp-vision-s1" / "runs").iterdir())) == 3


def test_a_checkpoint_replaced_while_its_rows_run_is_noticed_at_the_end(tmp_path):
    frozen_set(tmp_path)
    p = shard(tmp_path, 0, 120, POLICIES="dp-vision", SWAP_ROW="pg-t2-ga_s-000")
    assert p.returncode == 3 and "it is the folder of dp-vision" in p.stdout and "finished, " not in p.stdout


def test_an_evaluation_folder_is_of_one_policy_and_checkpoint(tmp_path):
    out, runs = tmp_path / "eval", tmp_path / "eval" / "runs"
    a, b = (checkpoint(tmp_path, d, d) for d in ("a", "b"))
    assert eval_runs.problems(out, "dp-touch", a, dry_run=True) == [] and not out.exists()
    for row, sha in (("r0", a), ("r1", b)):
        (runs / row).mkdir(parents=True)
        (runs / row / "run_manifest.json").write_text(json.dumps({"policy": "dp-touch", "checkpoint_sha256": sha}))
        (runs / row / "FAILED" if row == "r1" else runs / row / "run.json").write_text("{}")
    assert eval_runs.problems(out, "dp-touch", a) == [f"r1 ran dp-touch {b[:12]}"]  # runs of before the claim, mixed
    assert not (out / eval_runs.CLAIM).exists()
    (runs / "r1" / "run_manifest.json").unlink()
    assert eval_runs.problems(out, "dp-touch", a) == ["r1 does not say which checkpoint it ran"]
    (runs / "r1" / "FAILED").unlink()
    assert eval_runs.problems(out, "dp-touch", a) == []  # r1 was stopped and is run again
    (runs / "r1" / "FAILED").touch()
    assert eval_runs.problems(out, "dp-touch", a) == []  # it failed before its manifest, in a folder that is claimed
    assert eval_runs.problems(out, "dp-touch", b) == [f"it is the folder of dp-touch {a[:12]}"]
    assert eval_runs.problems(out, "dp-vision", a) == [f"it is the folder of dp-touch {a[:12]}"]
    (tmp_path / "a" / "train_config.json").write_text(json.dumps({"seed": 1}))
    ask = ["--policy", "dp-touch", "--checkpoint", str(tmp_path / "a"), "--seed"]
    assert eval_runs.main([str(tmp_path / "s0"), *ask, "0"]) == 3
    assert eval_runs.main([str(tmp_path / "s1"), *ask, "1"]) == 0
    assert eval_runs.main([str(out), "--policy", "dp-touch", "--checkpoint", str(tmp_path / "none")]) == 2


def test_an_evaluation_folder_is_of_one_way_to_run_the_weights(tmp_path, monkeypatch):
    out, trained = tmp_path / "eval", {"noise_scheduler_type": "DDPM", "num_train_timesteps": 100}
    weights = checkpoint(tmp_path, "a", json.dumps(trained))
    sha = running_sha256(sampled_sha256(weights, trained, "DDIM", 10), 8)     # what the manifests of these runs name
    (out / "runs" / "r0").mkdir(parents=True)
    (out / "runs" / "r0" / "run_manifest.json").write_text(json.dumps({"policy": "dp-touch", "checkpoint_sha256": sha}))
    ask = [str(out), "--policy", "dp-touch", "--checkpoint", str(tmp_path / "a")]
    monkeypatch.setenv("SPACEAI_DP_RUNS", "8")
    for sampler, code in (("DDIM-10", 0), ("", 3), ("DDIM-20", 3), ("Euler-10", 2), ("DDIM-10", 0)):
        monkeypatch.setenv("SPACEAI_DP_SAMPLER", sampler)
        assert eval_runs.main(ask) == code, sampler
    monkeypatch.delenv("SPACEAI_DP_RUNS")
    assert eval_runs.main(ask) == 3 and weights != sha


def test_a_run_over_the_time_limit_is_stopped_and_marked_failed(tmp_path):
    frozen_set(tmp_path)
    p = shard(tmp_path, 0, 120, SLOW_ROWS="pg-t2-train-000", RUN_TIMEOUT_S="1")
    failed = tmp_path / "out" / "dp-vision-s0" / "runs" / "pg-t2-train-000" / "FAILED"
    assert p.returncode == 1 and failed.read_text().strip() == "124"
    assert "stopped after 1 s" in p.stdout
    assert "4 finished, 2 failed (0 by the policy), 0 left of 6" in p.stdout  # both policies


def test_baselines_follow_the_dp_runs_and_an_unknown_policy_is_refused(tmp_path):
    rows = eval_rows.rows(frozen_set(tmp_path))[0]
    names = ["dp-vision", "dp-touch", "n21-touch-threshold", "n21-fixed-width"]
    items = eval_rows.entries(rows, names)
    assert len(items) == 1440 and [items[i]["policy"] for i in (0, 360, 720, 1080)] == names
    for bad in (["dp-vision", "fixed"], ["dp-touch", "dp-touch"]):
        with pytest.raises(ValueError, match="policies must be"):
            eval_rows.entries(rows, bad)
    assert eval_rows.main([str(tmp_path / "frozen"), "--policies", "dp-vision,two-speed"]) == 2


def test_a_shard_runs_the_baselines_with_the_limits_file_and_no_checkpoint(tmp_path):
    frozen_set(tmp_path)
    p = shard(tmp_path, 5, 30, dry=True, POLICIES="dp-vision,dp-touch,n21-touch-threshold,n21-fixed-width",
              CKPT_VISION="", CKPT_TOUCH="")
    assert p.returncode != 0 and "CKPT_VISION" in p.stderr  # the DP runs still need their checkpoints
    p = shard(tmp_path, 5, 30, dry=True, POLICIES="dp-vision,dp-touch,n21-touch-threshold,n21-fixed-width")
    cmds = [line.split() for line in p.stdout.splitlines() if not line.startswith("[shard")]
    pol = [c[c.index("--policy") + 1] for c in cmds]
    assert p.returncode == 0 and len(cmds) == 48 and pol == ["dp-vision"] * 12 + ["dp-touch"] * 12 + \
        ["n21-touch-threshold"] * 12 + ["n21-fixed-width"] * 12
    base = cmds[-1]
    assert base[base.index("--n21-limits") + 1] == f"{tmp_path}/limits.json"
    assert "--checkpoint" not in base and "--limits" not in base and "--cameras" not in base
    assert "--checkpoint" in cmds[0] and "--limits" in cmds[0] and "--cameras" in cmds[0]
    p = shard(tmp_path, 5, 30, dry=True, POLICIES="n21-touch-threshold", CKPT_VISION="", CKPT_TOUCH="",
              BASELINE_VIDEO="1")
    cmds = [line.split() for line in p.stdout.splitlines() if not line.startswith("[shard")]
    assert p.returncode == 0 and len(cmds) == 12 and all("--record-video" in c for c in cmds)
    assert shard(tmp_path, 0, 30, dry=True, POLICIES="dp-vision,force-servo").returncode == 2


def test_pg_t3_lists_its_own_rows_and_an_out_root_keeps_to_one_task(tmp_path):
    fz = frozen_set(tmp_path, pg_t3={"train": 150, "ga_s": 60})
    rows, sha = eval_rows.rows(fz, "PG-T3")
    assert sha == "f" * 64 and len(rows) == 210 and {r["task"] for r in rows} == {"PG-T3"}
    assert [r["cell"] for r in rows[::150]] == ["train", "ga_s"] and rows[0]["row_id"] == "pg-t3-train-000"
    assert len(eval_rows.rows(fz)[0]) == 360  # PG-T2 is still the default
    with pytest.raises(ValueError, match="59 frozen rows"):
        eval_rows.rows(frozen_set(tmp_path / "short", pg_t3={"train": 150, "ga_s": 59}), "PG-T3")
    with pytest.raises(SystemExit):
        eval_rows.main([str(fz), "--task", "PG-T1"])
    base = {"POLICIES": "n21-touch-threshold,n21-fixed-width", "CKPT_VISION": "", "CKPT_TOUCH": ""}
    p = shard(tmp_path, 1, 30, dry=True, TASK="PG-T3", **base)
    cmds = [line.split() for line in p.stdout.splitlines() if not line.startswith("[shard")]
    rows_run = [c[c.index("--frozen-row") + 1] for c in cmds]
    assert p.returncode == 0 and len(cmds) == 14 and all(r.startswith("PG-T3/") for r in rows_run)
    assert rows_run[0] == "PG-T3/train#pg-t3-train-001" and rows_run[-1] == "PG-T3/ga_s#pg-t3-ga_s-031"
    assert [c[c.index("--policy") + 1] for c in cmds] == ["n21-touch-threshold"] * 7 + ["n21-fixed-width"] * 7
    p = shard(tmp_path, 0, 210, TASK="PG-T3", **base)
    assert p.returncode == 0 and (tmp_path / "out" / "task").read_text().strip() == "PG-T3"
    assert (tmp_path / "out" / "n21-touch-threshold-s0" / "runs" / "pg-t3-train-000" / "run.json").exists()
    other = shard(tmp_path, 0, 210, **base)  # PG-T2 in the PG-T3 out root
    assert other.returncode == 3 and "holds PG-T3" in other.stdout


FAKE_ROWS_PY = """#!/bin/bash
# As FAKE_PY, with the real run_rows around a stand-in for run_episode.
if [ "$2" = spaceai_benchmark.runner.run_rows ]; then exec {py} {stand_in}; fi
exec {py} "$@"
"""
STAND_IN = """
import os, sys, time
from pathlib import Path
from spaceai_benchmark.runner import run_rows

def run(args):
    out, row = Path(args[args.index("--out") + 1]), args[args.index("--frozen-row") + 1].split("#")[1]
    print("row", row, "process", os.getpid(), flush=True)
    os.system("echo from a child")
    out.mkdir(parents=True)
    key = f"{args[args.index('--policy') + 1]}/{row}"
    if key == os.environ.get("ERROR_ROW"): raise RuntimeError("boom")
    if key == os.environ.get("REFUSED_ROW"): sys.exit(2)
    if key == os.environ.get("KILLED_ROW"): os.kill(os.getpid(), 9)
    if key == os.environ.get("SLOW_ROW"): time.sleep(30)
    said = Path(args[args.index("--checkpoint") + 1] + ".sha256").read_text()
    (out / "run_manifest.json").write_text('{"policy": "", "checkpoint_sha256": "' + said + '"}')
    (out / "run.json").write_text('{"status": "finished"}')

sys.exit(run_rows.main(run))
"""


def test_one_process_runs_the_rows_and_a_bad_row_ends_only_its_process(tmp_path):
    frozen_set(tmp_path)
    (tmp_path / "stand_in.py").write_text(STAND_IN)
    fake = tmp_path / "rows_py.sh"
    fake.write_text(FAKE_ROWS_PY.format(py=sys.executable, stand_in=tmp_path / "stand_in.py"))
    fake.chmod(0o755)
    # Shard 0 of 40: per policy train-000, -040, -080, ga_s-000, -040, ga_p-020, train_half-000, -040, -080.
    p = shard(tmp_path, 0, 40, PY=str(fake), ONE_PROCESS="1", RUN_TIMEOUT_S="8",
              ERROR_ROW="dp-vision/pg-t2-train-080", REFUSED_ROW="dp-vision/pg-t2-ga_s-040",
              KILLED_ROW="dp-touch/pg-t2-train-000", SLOW_ROW="dp-touch/pg-t2-train-080")
    assert p.returncode == 1 and "14 finished, 4 failed (0 by the policy), 0 left of 18" in p.stdout, p.stdout + p.stderr
    out, text = tmp_path / "out", {}
    for policy in eval_rows.POLICIES:
        for log in sorted((out / f"{policy}-s0" / "logs").iterdir()):
            text[f"{policy}/{log.stem[6:]}"] = log.read_text()
    pid = {k: v.split()[3] for k, v in text.items()}
    assert len(text) == 18 and all("from a child" in v and v.count("row pg-t2") == 1 for v in text.values())
    assert "RuntimeError: boom" in text["dp-vision/train-080"]
    failed = {f"{f.parts[-4][:-3]}/{f.parent.name[6:]}": f.read_text().strip() for f in out.glob("*/runs/*/FAILED")}
    assert failed == {"dp-vision/train-080": "1", "dp-vision/ga_s-040": "2", "dp-touch/train-000": "137",
                      "dp-touch/train-080": "124"}
    order = [f"{policy}/{row}" for policy in eval_rows.POLICIES
             for row in ("train-000", "train-040", "train-080", "ga_s-000", "ga_s-040", "ga_p-020", "train_half-000",
                         "train_half-040", "train_half-080")]
    pids = [pid[k] for k in order]
    assert [a == b for a, b in zip(pids, pids[1:])] == [
        True, True, False, True, False, True, True, True, True, False, True, False, True, True, True, True, True]


FAKE_TOGETHER_PY = """#!/bin/bash
if [ "$2" = spaceai_benchmark.runner.together ]; then exec {py} {stand_in}; fi
exec {py} "$@"
"""
STAND_IN_TOGETHER = """
import os, sys
from pathlib import Path

rows = []
for line in sys.stdin:
    log, *args = line.rstrip("\\n").split("\\t")
    out, policy = Path(args[args.index("--out") + 1]), args[args.index("--policy") + 1]
    rows.append((f"{policy}/{out.name}", log, out, Path(args[args.index("--checkpoint") + 1] + ".sha256").read_text()))
print("bundle", *(row[0] for row in rows), flush=True)
for name, log, out, said in rows:
    if name == os.environ.get("KILLED_ROW"): os.kill(os.getpid(), 9)
    out.mkdir(parents=True)
    (out / "run_manifest.json").write_text('{"policy": "", "checkpoint_sha256": "' + said + '"}')
    bad = name == os.environ.get("ERROR_ROW")
    if not bad: (out / "run.json").write_text('{"status": "finished"}')
    Path(log).write_text(f"text\\nEXIT {3 * bad}\\n")
sys.exit(1)
"""


def test_rows_together_are_bundles_of_one_policy_and_every_row_keeps_its_own_end(tmp_path):
    frozen_set(tmp_path)
    (tmp_path / "stand_in.py").write_text(STAND_IN_TOGETHER)
    fake = tmp_path / "together_py.sh"
    fake.write_text(FAKE_TOGETHER_PY.format(py=sys.executable, stand_in=tmp_path / "stand_in.py"))
    fake.chmod(0o755)
    # Shard 51 of 60 holds the 7 rows from the last three of dp-vision on; the bundle of dp-touch dies in its third row.
    p = shard(tmp_path, 51, 60, PY=str(fake), TOGETHER="7", ERROR_ROW="dp-vision/pg-t2-train_half-118",
              KILLED_ROW="dp-touch/pg-t2-train-002")
    assert p.returncode == 1 and "4 finished, 3 failed (1 by the policy), 0 left of 7" in p.stdout, p.stdout + p.stderr
    out = tmp_path / "out"
    bundles = [line.split()[1:] for line in (out / "shards/51of60_together.log").read_text().splitlines()
               if line.startswith("bundle")]
    assert [len(b) for b in bundles] == [3, 4] and all(len({r.split("/")[0] for r in b}) == 1 for b in bundles)
    failed = {f"{f.parts[-4][:-3]}/{f.parent.name[6:]}": f.read_text().strip() for f in out.glob("*/runs/*/FAILED")}
    assert failed == {"dp-vision/train_half-118": "3", "dp-touch/train-002": "137", "dp-touch/train-003": "137"}
    # A split into other bundles is refused, as another N is.
    assert shard(tmp_path, 51, 60, PY=str(fake), TOGETHER="1").returncode == 3
