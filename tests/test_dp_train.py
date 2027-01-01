"""The DP training command, its launcher script and the step-count rule."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from spaceai_benchmark import protocol
from spaceai_benchmark.dp import convert, side, train

ROOT = Path(__file__).resolve().parents[1]


def test_the_two_commands_differ_only_in_the_dataset_and_the_names():
    v = train.command("vision", 0, 100_000, 64, "/d/pgt2_b6_vision", "/t/dp-vision-s0")
    t = train.command("touch", 0, 100_000, 64, "/d/pgt2_b6_touch", "/t/dp-touch-s0")
    assert all(f.startswith("--") for f in t)
    diff = [(a, b) for a, b in zip(v, t) if a != b]
    assert len(v) == len(t) and len(diff) == 4
    assert all("vision" in a and "touch" in b for a, b in diff)
    for flag in ("--policy.n_obs_steps=2", "--policy.horizon=16", "--policy.n_action_steps=1",
                 "--policy.pretrained_backbone_weights=null", "--policy.use_group_norm=true",
                 "--policy.push_to_hub=false", "--dataset.use_imagenet_stats=false", "--env_eval_freq=0",
                 "--trackio.enable=false", "--num_workers=8", "--seed=0", "--batch_size=64", "--save_freq=20000"):
        assert flag in t, flag
    assert train.job_name("touch", 0, 64) == "dp-touch-s0" and train.job_name("touch", 0, 256) == "dp-touch-s0-b256"


def dataset(root, kind, task="PG-T3", side_px=96):
    (root / "meta").mkdir(parents=True)
    name = convert.dataset_name(kind, task)
    (root / "meta" / "spaceai_source.json").write_text(json.dumps(
        {"schema": convert.SCHEMA, "variant": kind, "task": task, "dataset": name, "shared_columns_sha256": "0", "episodes": [1],
         "touch_columns_sha256": "1" * 64, "image": {"stored_hw": [side_px, side_px]}}))
    return root


@pytest.mark.parametrize("kind", ["vision", "touch"])
def test_a_set_with_the_images_of_the_cameras_is_refused_before_the_training(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(train.subprocess, "run", lambda *_, **__: pytest.fail("a training started"))
    with pytest.raises(ValueError, match=rf"are 320 x 320, .* dp-{kind} reads 96 x 96"):
        train.run(kind, dataset(tmp_path / "data", kind, side_px=320), tmp_path / "out")
    assert not (tmp_path / "out.train.json").exists()


def test_a_run_names_the_dataset_it_trains_on_and_goes_on_from_its_last_checkpoint(tmp_path, monkeypatch, capsys):
    data, out = dataset(tmp_path / "data", "vision"), tmp_path / "out"
    assert train.run("vision", data, out, dry_run=True) == 0
    assert "--dataset.repo_id=local/pgt3_demos_vision" in capsys.readouterr().out.split()

    def launched(cmd, env):
        ran.append(cmd)
        step = out / "checkpoints" / f"{20 * len(ran):06d}"
        (step / "pretrained_model").mkdir(parents=True)
        (step / "pretrained_model" / "train_config.json").write_text("{}")
        (out / "checkpoints" / "last").unlink(missing_ok=True)
        (out / "checkpoints" / "last").symlink_to(step.name)
        return subprocess.CompletedProcess(cmd, 0)

    ran = []
    monkeypatch.setattr(train.subprocess, "run", launched)
    monkeypatch.setattr(train, "gpu_name", lambda: "none")
    assert train.run("vision", data, out, steps=40) == 0
    with pytest.raises(FileExistsError):
        train.run("vision", data, out, steps=40)
    assert train.run("vision", data, out, steps=40, resume=True) == 0
    assert ran[1][-1] == "--resume=true" and "--dataset.repo_id=local/pgt3_demos_vision" in ran[0]
    rec = json.loads(train.record_path(out).read_text())
    assert rec["last_checkpoint_step"] == 40 and [p["last_checkpoint_step"] for p in rec["parts"]] == [20]


def test_the_step_count_rule():
    assert train.steps_for(0.3) == protocol.DP_MAX_STEPS
    assert train.steps_for(1.296) == 100_000
    assert train.steps_for(2.0) == 64_000          # 36 h / 2 s = 64,800, down to a thousand
    log = "\n".join(f"INFO step:{s} smpl:1 ep:0 epch:0.01 loss:0.1 grdn:1 lr:1e-4 data_s:0.010 prep_s:0.002 "
                    f"updt_s:{u:.3f} step_s:{u + 0.012:.3f} smp/s:100 mem_gb:{m:.2f}"
                    for s, u, m in (("100", 0.9, 9.0), ("200", 0.2, 10.0), ("300", 0.3, 11.0), ("400", 0.4, 10.5)))
    st = train.step_times("noise\n" + log, log_freq=100, skip=100)
    assert st["windows"] == 3 and st["updt_s"] == pytest.approx(0.3) and st["step_s"] == pytest.approx(0.312)
    assert st["data_s"] == pytest.approx(0.01) and st["mem_gb_max"] == 11.0


def test_the_launcher_refuses_an_existing_output_and_a_dataset_of_the_other_kind(tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        train.run("touch", tmp_path / "data", tmp_path / "out")
    data = tmp_path / "data" / "meta"
    data.mkdir(parents=True)
    (data / "spaceai_source.json").write_text(json.dumps({"schema": convert.SCHEMA, "variant": "vision"}))
    with pytest.raises(ValueError, match="vision dataset"):
        train.run("touch", tmp_path / "data", tmp_path / "new")
    (data / "spaceai_source.json").write_text(json.dumps({"schema": convert.SCHEMA, "variant": "touch", "image": {"stored_hw": [96, 96]}}))
    with pytest.raises(ValueError, match="no hash of the touch columns"):
        train.run("touch", tmp_path / "data", tmp_path / "new")
    assert not (tmp_path / "new").exists() and not (tmp_path / "new.train.json").exists()


def test_the_shell_launcher_prints_the_command_it_would_run(tmp_path):
    env = {**os.environ, "B": str(tmp_path), "PY": sys.executable, "DRY_RUN": "1"}
    out = subprocess.run(["bash", str(ROOT / "tools" / "dp_train.sh"), "touch", "0", "500", "256"], env=env,
                         capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == sys.executable and out[1:3] == ["-m", "spaceai_benchmark.dp.lerobot_train"]
    assert f"--dataset.root={tmp_path}/data/pgt2_b6_touch" in out
    assert f"--output_dir={tmp_path}/train/dp-touch-s0-b256" in out
    assert "--steps=500" in out and "--batch_size=256" in out and "--job_name=dp-touch-s0-b256" in out


@pytest.mark.parametrize("policy, kept", (("diffusion", True), ("smolvla", False)))
def test_a_diffusion_policy_keeps_the_side_file_of_its_dataset(tmp_path, monkeypatch, policy, kept):
    pytest.importorskip("lerobot")
    from spaceai_benchmark.dp import lerobot_train as lt

    data, at = dataset(tmp_path / "data", "vision"), tmp_path / "checkpoint"
    monkeypatch.setattr(lt, "_stock_save", lambda checkpoint_dir, **_: (checkpoint_dir / "pretrained_model").mkdir(parents=True))
    lt.save_checkpoint(at, 1, SimpleNamespace(dataset=SimpleNamespace(root=data), policy=SimpleNamespace(type=policy)))
    copy = at / "pretrained_model" / side.INPUTS_FILE
    assert copy.exists() == kept and (not kept or copy.read_bytes() == side.path_in(data).read_bytes())


@pytest.mark.skipif(importlib.util.find_spec("lerobot") is None, reason="needs lerobot (the dp extra)")
def test_lerobot_reads_the_command_as_the_recipe():
    import draccus
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

    cmd = train.command("touch", 0, 100_000, 64, "/d/pgt2_b6_touch", "/t/dp-touch-s0")
    cfg = draccus.parse(config_class=TrainPipelineConfig, args=cmd)
    p = cfg.policy
    assert isinstance(p, DiffusionConfig)
    assert (p.n_obs_steps, p.horizon, p.n_action_steps) == (2, 16, 1)
    assert p.pretrained_backbone_weights is None and p.use_group_norm is True and p.push_to_hub is False
    assert p.resize_shape is None and p.crop_shape is None and p.drop_n_last_frames == 7
    assert p.optimizer_lr == protocol.DP_LR and p.num_inference_steps is None
    assert cfg.dataset.use_imagenet_stats is False and cfg.dataset.root == "/d/pgt2_b6_touch"
    assert (cfg.batch_size, cfg.steps, cfg.seed, cfg.num_workers) == (64, 100_000, 0, 8)
    assert cfg.env_eval_freq == 0 and cfg.trackio.enable is False and cfg.eval_steps == 0
