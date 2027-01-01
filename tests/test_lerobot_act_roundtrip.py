"""LeRobot 0.7.0's ACT, trained a few steps on a tiny synthetic dataset in the form of the tofu tasks (PG-T2, PG-T3), saved, loaded
back through the benchmark's LeRobot slot and asked for actions, once with the force input and once without it.

    python tests/test_lerobot_act_roundtrip.py     # without pytest; exit 77 when it skips
    python -m pytest -q -rfEs tests/test_lerobot_act_roundtrip.py

The joins it checks: the columns of a dataset as dp/convert.py writes them, the training programs of the tofu guide
(docs/finetune_public_model_tofu.md: dp/lerobot_train.py with force input, dp/lerobot_train_standard.py without), the checkpoint they
save, lerobot_model.Model, runner/lerobot_policy.LeRobotPolicy behind outside.OutsidePolicy, and the commands the runner takes from an
answer (runner/episode.chunk_commands). Not a model: the data are random numbers, the image backbone starts without pretrained weights
and the network is trained 3 steps, so its actions mean nothing. No Newton simulation. Needs LeRobot and a CUDA GPU; skips without them.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:     # the file runs as a script without pytest
    pytest = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spaceai_benchmark import outside, protocol
from spaceai_benchmark import policy as P
from spaceai_benchmark.dp import convert, frames
from spaceai_benchmark.dp.policy import ACTION_KEY, STATE_KEY
from spaceai_benchmark.runner import episode, manifest

GUIDE = ROOT / "docs" / "finetune_public_model_tofu.md"
TASKS = ("PG-T2", "PG-T3")
CASES = [(task, touch) for task in TASKS for touch in (True, False)]
SLOT = "spaceai_benchmark.runner.lerobot_policy:from_env"
PROGRAM = {True: "spaceai_benchmark.dp.lerobot_train", False: "spaceai_benchmark.dp.lerobot_train_standard"}
STEPS, BATCH, EPISODES, FRAMES = 3, 2, 2, 20
# A small ACT; everything else is LeRobot's default. Its backbone (resnet18) starts from random weights: there is no internet.
SMALL = {"pretrained_backbone_weights": "null", "dim_model": 64, "n_heads": 2, "dim_feedforward": 128, "n_encoder_layers": 1,
         "n_decoder_layers": 1, "n_vae_encoder_layers": 1, "latent_dim": 8}


def chunk_of_guide() -> dict:
    """--policy.chunk_size and --policy.n_action_steps of the guide's training commands, which all give the same."""
    said = set(re.findall(r"--policy\.chunk_size=(\d+) --policy\.n_action_steps=(\d+)", GUIDE.read_text(encoding="utf-8")))
    assert len(said) == 1, f"{GUIDE.name} trains with {len(said)} different chunks: {said}"
    (predict, execute), = said
    return {"chunk_size": int(predict), "n_action_steps": int(execute)}


def why_skip():
    """Why this cannot run here, or None."""
    try:
        import lerobot
        import torch
    except ImportError as exc:
        return f"needs LeRobot and torch: {exc}"
    if lerobot.__version__ != protocol.DP_LEROBOT_VERSION:
        return f"written for LeRobot {protocol.DP_LEROBOT_VERSION}, found {lerobot.__version__}"
    if not torch.cuda.is_available():
        return "needs a CUDA GPU; torch sees none"
    return None


# ----- Data -----


def synthetic_state(task, rng, n):
    """State rows with every column of the task's dataset with force input, in their order: random numbers, not physics.
    The time column is the time of each policy step, and PG-T3's three given limits are ascending, as frames.state_vector wants."""
    names = frames.state_names(task, touch=True)
    rows = rng.uniform(0.0, 1.0, size=(n, len(names)))
    rows[:, names.index("sim_time_s")] = np.arange(n) / protocol.POLICY_HZ
    limits = [names.index(c) for c in names if c.startswith("limit_")]
    rows[:, limits] = np.sort(rows[:, limits], axis=1)
    return rows.astype(np.float32)


def make_dataset(root, task, seed=0):
    """A LeRobot dataset with the columns dp/convert.py writes for the set with force input, images as the evaluation shows them."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    rng = np.random.default_rng(seed)
    features = convert.features("touch", task, image_hw=frames.SOURCE_HW)
    ds = LeRobotDataset.create(repo_id=f"local/{root.name}", fps=protocol.POLICY_HZ, features=features, root=root,
                               use_videos=False, image_writer_threads=0)
    for _ in range(EPISODES):
        state = synthetic_state(task, rng, FRAMES)
        for k in range(FRAMES):
            images = {key: rng.integers(0, 256, size=features[key]["shape"], dtype=np.uint8)
                      for key in features if key.startswith("observation.images.")}
            ds.add_frame({**images, STATE_KEY: state[k], ACTION_KEY: rng.uniform(0.0, 1.0, size=(1,)).astype(np.float32),
                          "task": outside.INSTRUCTIONS[task]})
        ds.save_episode()
    ds.finalize()
    return root


# ----- Training -----

# lerobot-train in a process of its own, and the most GPU memory torch held in it.
TRAIN = """import runpy, sys, torch
sys.argv = sys.argv[1:]
try:
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
finally:
    if torch.cuda.is_available():
        print("PEAK_GPU_BYTES", torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), flush=True)
"""


def train(work, task, touch, device="cuda"):
    """Train ACT with the guide's program for the track; the checkpoint folder and the peak GPU memory (allocated, reserved) [bytes]."""
    name = f"{task.lower()}-act-{'touch' if touch else 'no-touch'}"
    data = work / "data" / convert.dataset_name("touch", task)
    if not data.exists():
        make_dataset(data, task)
    out = work / "outputs" / name
    chunk = chunk_of_guide()
    args = [PROGRAM[touch], "--policy.type=act", "--policy.push_to_hub=false", f"--policy.device={device}",
            *(f"--policy.{k}={v}" for k, v in {**chunk, **SMALL}.items()),
            f"--dataset.repo_id=local/{data.name}", f"--dataset.root={data}",
            f"--batch_size={BATCH}", f"--steps={STEPS}", f"--save_freq={STEPS}", "--num_workers=0", "--seed=0",
            f"--output_dir={out}", f"--job_name={name}"]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), *filter(None, [os.environ.get("PYTHONPATH")])]),
           "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "disabled", "HF_HOME": str(work / "hf")}
    ran = subprocess.run([sys.executable, "-c", TRAIN, *args], cwd=work, env=env, capture_output=True, text=True)
    assert ran.returncode == 0, f"{PROGRAM[touch]} failed ({ran.returncode}):\n{ran.stdout[-3000:]}\n{ran.stderr[-6000:]}"
    peak = re.findall(r"PEAK_GPU_BYTES (\d+) (\d+)", ran.stdout)
    ckpt = out / "checkpoints" / "last" / "pretrained_model"
    assert (ckpt / "config.json").is_file(), f"no checkpoint in {ckpt}: {sorted(p.name for p in out.rglob('*'))}"
    assert (out / "checkpoints" / f"{STEPS:06d}").is_dir(), "the checkpoint is not that of the last step"
    assert json.loads((ckpt / "train_config.json").read_text())["steps"] == STEPS
    return ckpt, tuple(map(int, peak[-1])) if peak else None


# ----- The slot -----


def load(ckpt, task, name):
    """The policy the runner holds for an episode of `task`, made as run_benchmark.py makes it from `--policy`."""
    from spaceai_benchmark import lerobot_model

    os.environ["SPACEAI_POLICY"], os.environ["SPACEAI_POLICY_NAME"] = str(ckpt), name
    lerobot_model.from_env.cache_clear()
    return outside.make(SLOT, task)


def observation(task, t_s, touch=True, seed=0):
    """What the runner shows a policy at one step, with images of the size it shows and the force columns or not."""
    rng = np.random.default_rng(seed)
    images = {c: rng.integers(0, 256, size=(*frames.SOURCE_HW, 3), dtype=np.uint8) for c in frames.CAMERAS}
    limit = sorted(rng.uniform(0.0, 1.0, size=len(frames.LIMIT_NAMES_PG_T3)).tolist()) if task == "PG-T3" else float(rng.uniform())
    return P.Observation(t_s=t_s, jaw_width_m=float(rng.uniform()), images=images,
                         touch=rng.uniform(0.0, 1.0, size=len(frames.TOUCH_NAMES)) if touch else None, limit_n=limit)


def roundtrip(ckpt, task, touch):
    """Load a trained checkpoint into the slot and ask it through one prediction and into the next. What it said."""
    chunk = chunk_of_guide()
    policy = load(ckpt, task, f"act-{'touch' if touch else 'no-touch'}")
    inner = policy.inner
    assert inner.model.state_size == len(frames.state_names(task, touch=touch))
    assert (policy.uses_touch, manifest.track_of(policy)) == (touch, "touch" if touch else "standard")
    made = policy.manifest(code_commit="0" * 40)
    assert made["chunk"] == {"predict": chunk["chunk_size"], "execute": protocol.CHUNK_EXECUTE,
                             "per_prediction": chunk["n_action_steps"]}, made["chunk"]
    policy.reset()
    lengths, predictions = [], []
    for step in range(chunk["n_action_steps"] + 1):
        said = policy.act(observation(task, step / protocol.POLICY_HZ, touch=True, seed=step))
        assert isinstance(said, P.Action), said
        widths = np.asarray(said.jaw_width_m, dtype=np.float64)
        assert widths.ndim == 1 and np.isfinite(widths).all(), widths
        assert episode.chunk_commands(said.jaw_width_m, protocol.CHUNK_EXECUTE) == [float(widths[0])]
        lengths.append(len(widths))
        predictions.append(len(inner.latency_ms))
    # A prediction gives n_action_steps rows, one runs at each step, and the network predicts again when none is left.
    runs = chunk["n_action_steps"]
    assert lengths == [runs - k for k in range(runs)] + [runs], lengths
    assert predictions == [1] * runs + [2], predictions
    return {"rows": lengths[0], "predictions": predictions[-1], "track": manifest.track_of(policy)}


def without_touch(ckpt, task):
    """A checkpoint trained with force input, shown an observation without the force columns. What it did: an error or an answer."""
    policy = load(ckpt, task, "act-touch")
    policy.reset()
    try:
        said = policy.act(observation(task, 0.0, touch=False))
    except Exception as exc:    # which error it is, is what is recorded
        return {"raised": type(exc).__name__, "message": str(exc).splitlines()[0][:300] if str(exc) else ""}
    return {"answered": np.asarray(said.jaw_width_m, dtype=np.float64).tolist()}


def gpu_peak():
    import torch

    return (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else None


# ----- pytest -----

if pytest is not None:
    @pytest.fixture(scope="module")
    def trained(tmp_path_factory):
        reason = why_skip()
        if reason:
            pytest.skip(reason)
        work, done = tmp_path_factory.mktemp("act_roundtrip"), {}

        def get(task, touch):
            if (task, touch) not in done:
                done[task, touch] = train(work, task, touch)[0]
            return done[task, touch]
        return get

    @pytest.mark.parametrize("task, touch", CASES, ids=[f"{t}-{'touch' if f else 'no-touch'}" for t, f in CASES])
    def test_an_act_checkpoint_trains_saves_loads_and_acts_in_the_slot(trained, task, touch):
        said = roundtrip(trained(task, touch), task, touch)
        assert said["track"] == ("touch" if touch else "standard")

    @pytest.mark.parametrize("task", TASKS)
    def test_an_act_checkpoint_with_force_input_refuses_an_observation_without_it(trained, task):
        did = without_touch(trained(task, True), task)
        assert "raised" in did, f"it answered without the force columns: {did}"


# ----- As a script -----


def main():
    reason = why_skip()
    if reason:
        print(f"SKIPPED: {reason}")
        return 77
    failed = []
    with tempfile.TemporaryDirectory(prefix="act_roundtrip_") as tmp:
        work, trained = Path(tmp), {}
        for task, touch in CASES:
            case = f"{task} {'with' if touch else 'without'} force input"
            try:
                trained[task, touch], peak = train(work, task, touch)
                said = roundtrip(trained[task, touch], task, touch)
                print(f"PASS {case}: trained {STEPS} steps, saved, loaded; {said}; training peak GPU memory "
                      f"allocated/reserved {fmt(peak)}")
            except AssertionError as exc:
                failed.append(case)
                print(f"FAIL {case}: {exc}")
        for task in TASKS:
            case = f"{task} with force input, shown no force columns"
            if (task, True) not in trained:
                failed.append(case)
                print(f"FAIL {case}: no checkpoint")
                continue
            did = without_touch(trained[task, True], task)
            ok = "raised" in did
            failed += [] if ok else [case]
            print(f"{'PASS' if ok else 'FAIL'} {case}: {json.dumps(did)}")
    print(f"peak GPU memory of this process (loading and acting), allocated/reserved: {fmt(gpu_peak())}")
    print(f"{len(failed)} failed: {failed}" if failed else "all passed")
    return 1 if failed else 0


def fmt(peak):
    return "n/a" if not peak else " / ".join(f"{b / 2**20:.0f} MiB" for b in peak)


if __name__ == "__main__":
    sys.exit(main())
