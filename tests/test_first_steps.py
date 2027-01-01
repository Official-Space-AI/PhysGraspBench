"""What stops the first commands of somebody new: no GPU, or a folder that is there already. Each is said in a line before anything is
computed or written."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from spaceai_benchmark import gpu, protocol, tasks
from spaceai_benchmark.runner import run_episode

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ["--card", "frozen/cards/tofu_g2.toml", "--mesh", "src/spaceai_benchmark/data/meshes/tofu_piece.npz", "--plan", "pgt2_full",
           "--policy", "two-speed", "--target-n", "2.0", "--limits", "limits/limits_20261224_press.json"]


def test_a_device_that_is_there_is_told_from_one_that_is_not(monkeypatch):
    monkeypatch.setattr(gpu, "found", lambda: {"cuda:0": None, "cuda:1": None})
    assert not any(gpu.why_not(d) for d in ("cuda", "cuda:0", "cuda:1", "cpu", None))
    assert gpu.why_not("cuda:3") == "no GPU cuda:3: Warp finds cuda:0, cuda:1"
    monkeypatch.setattr(gpu, "found", dict)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert "no NVIDIA GPU found with CUDA_VISIBLE_DEVICES=3. nvidia-smi" in gpu.why_not("cuda:0")
    assert gpu.why_not("cpu") is None and gpu.why_not(None) is None


def test_the_command_names_the_gpus(monkeypatch, capsys):
    pytest.importorskip("warp")
    monkeypatch.setattr(gpu, "found", lambda: {"cuda:0": SimpleNamespace(name="NVIDIA GeForce RTX 5090", total_memory=32 * 2**30)})
    gpu.main()
    assert capsys.readouterr().out == "cuda:0  NVIDIA GeForce RTX 5090, 32 GB\n"


def test_the_example_without_a_gpu_ends_in_a_line_and_leaves_no_folder(tmp_path):
    pytest.importorskip("newton")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT / "src")}
    ran = subprocess.run([sys.executable, "-m", "spaceai_benchmark.runner.run_episode", *EXAMPLE, "--device", "cuda:0", "--out",
                          str(tmp_path / "quick")], cwd=ROOT, env=env, capture_output=True, text=True)
    assert ran.returncode == 1 and "Traceback" not in ran.stderr
    assert "no NVIDIA GPU" in ran.stderr.splitlines()[-1] and "nvidia-smi" in ran.stderr.splitlines()[-1]
    assert not (tmp_path / "quick").exists()


@pytest.fixture
def ran(monkeypatch):
    """The runs that would have been computed."""
    runs = []
    monkeypatch.setattr(run_episode, "object_width_across", lambda *_: 0.03)
    monkeypatch.setattr(run_episode, "run_episode", lambda s, policy, out: runs.append(out) or {
        "evaluation_signature": "test", "start_state": {"mode": "test"}, "result": {}, "timing": {}})
    return runs


def test_a_second_run_into_the_same_folder_is_refused_before_it_starts(tmp_path, monkeypatch, capsys, ran):
    monkeypatch.chdir(ROOT)
    out = tmp_path / "quick"
    run_episode.main([*EXAMPLE, "--out", str(out)])
    assert ran == [str(out)] and out.is_dir()
    with pytest.raises(SystemExit):
        run_episode.main([*EXAMPLE, "--out", str(out)])
    assert capsys.readouterr().err.splitlines()[-1].endswith("is there already, and a run never writes over another: give --out a new folder")
    assert len(ran) == 1


def test_a_command_that_is_refused_leaves_no_folder(tmp_path, monkeypatch, ran):
    """Otherwise the same command, put right, would be refused for its folder."""
    monkeypatch.setattr(run_episode.cards, "load_card", lambda p: {"name": p})
    with pytest.raises(SystemExit):
        run_episode.main(["--card", tasks.PG_T2.contract.training_objects[0], "--mesh", "m.npz", "--plan", "pgt2_full", "--policy",
                          "force-servo", "--demo-seed", str(protocol.demo_seed_band("PG-T2")[0]), "--limits", str(tmp_path / "none.json"),
                          "--out", str(tmp_path / "o")])
    assert not ran and not (tmp_path / "o").exists()
