"""The cell launcher's plan (DRY_RUN): one command per row not yet run, rows dealt to the GPUs in turn."""

import json
import os
import subprocess
import sys
from pathlib import Path

from spaceai_benchmark.dp.policy import checkpoint_sha256

TOOL = Path(__file__).resolve().parents[1] / "tools" / "run_cell.sh"


def launch(tmp_path, checkpoint="ckpt", gpus="0,1", policy=("--policy", "dp-touch")):
    env = {**os.environ, "PY": sys.executable, "SPACEAI_BENCH_COMMIT": "abc1234", "FROZEN": str(tmp_path / "frozen"),
           "MESH": str(tmp_path / "tofu.npz"), "LIMITS": str(tmp_path / "limits.json"), "DRY_RUN": "1"}
    return subprocess.run(["bash", str(TOOL), "PG-T2/ga_p", str(tmp_path / "rows.jsonl"), str(tmp_path / "out"), gpus,
                           "--", *policy, "--checkpoint", str(tmp_path / checkpoint)],
                          env=env, capture_output=True, text=True)


def cell(tmp_path):
    """Five rows, of which one is done and one failed, both with the checkpoint `ckpt`."""
    (tmp_path / "frozen").mkdir()
    for f in ("tofu.npz", "limits.json", "ckpt/config.json", "other/config.json"):
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).write_text(f)
    rows = [{"row_id": f"pg-t2-ga_p-{i:03d}", "card_id": "tofu_g1" if i % 2 else "tofu_g2"} for i in range(5)]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for i, f, text in ((1, "run.json", json.dumps({"status": "finished"}, indent=1)), (2, "FAILED", "")):
        run = tmp_path / "out" / "runs" / f"pg-t2-ga_p-{i:03d}"
        run.mkdir(parents=True)
        (run / f).write_text(text)
        (run / "run_manifest.json").write_text(json.dumps({"policy": "dp-touch",
                                                           "checkpoint_sha256": checkpoint_sha256(tmp_path / "ckpt")}))


def test_every_row_not_yet_run_gets_one_command_on_its_gpu(tmp_path):
    cell(tmp_path)
    p = launch(tmp_path)
    cmds = [line.split() for line in p.stdout.splitlines()]
    assert p.returncode == 0
    assert [c[c.index("--frozen-row") + 1] for c in cmds] == ["PG-T2/ga_p#pg-t2-ga_p-000", "PG-T2/ga_p#pg-t2-ga_p-004",
                                                             "PG-T2/ga_p#pg-t2-ga_p-003"]
    assert [c[1] for c in cmds] == ["CUDA_VISIBLE_DEVICES=0", "CUDA_VISIBLE_DEVICES=0", "CUDA_VISIBLE_DEVICES=1"]
    c = cmds[0]
    assert c[c.index("--card") + 1] == f"{tmp_path}/frozen/cards/tofu_g2.toml"
    assert c[c.index("--start-state") + 1] == "restore" and "--cameras" in c and "--record-video" in c
    assert c[-6:] == ["--policy", "dp-touch", "--checkpoint", f"{tmp_path}/ckpt", "--out",
                      f"{tmp_path}/out/runs/pg-t2-ga_p-000"]
    assert not (tmp_path / "out" / "cell.log").exists() and not (tmp_path / "out" / "checkpoint.json").exists()


def test_the_runs_of_another_checkpoint_are_not_taken_for_its_own(tmp_path):
    cell(tmp_path)
    p = launch(tmp_path, checkpoint="other")
    assert p.returncode == 3 and "run_episode" not in p.stdout
    assert "pg-t2-ga_p-001 ran dp-touch" in p.stdout and "pg-t2-ga_p-002 ran dp-touch" in p.stdout
    assert launch(tmp_path, policy=()).returncode == 2 and launch(tmp_path, checkpoint="none").returncode == 2
