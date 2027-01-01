"""A LeRobot checkpoint that reads one observation at a time (SmolVLA, ACT and others) behind the policy slot of the benchmark:
the network and its own pre- and postprocessors. runner/lerobot_policy.py puts it into the tasks.

    SPACEAI_POLICY         the `pretrained_model` folder of the checkpoint
    SPACEAI_POLICY_NAME    its name in the records and in the model card (default: its type, such as smolvla)
    SPACEAI_POLICY_BATCH   the most observations the network answers at once (default 30); a smaller number needs less GPU memory

torch and LeRobot are imported when a checkpoint is loaded.
"""

import dataclasses
import functools
import inspect
import json
import os
from pathlib import Path

import numpy as np

from .dp import frames
from .dp.policy import ACTION_KEY, IMAGE_KEYS, STATE_KEY, checkpoint_sha256, image_tensor


@dataclasses.dataclass
class Ask:
    """One observation: {camera: uint8 [h, w, 3]}, the state columns in the order of the demonstrations, the task text, and the
    seed of the noise a policy draws for its answer."""

    images: dict
    state: np.ndarray
    instruction: str
    seed: int


class Model:
    """The checkpoint's network and processors, shared by the episodes of a run."""

    def __init__(self, checkpoint_dir, actions: int, device=None, batch=None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        # torch's own threads wait for each other at every step, so on a computer that does anything else they cost more than they bring.
        if "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(1)
        self.dir = Path(checkpoint_dir).resolve()
        if not (self.dir / "config.json").is_file():
            raise FileNotFoundError(f"{self.dir} holds no LeRobot checkpoint (config.json)")
        cfg = PreTrainedConfig.from_pretrained(self.dir)
        if cfg.n_obs_steps != 1:
            raise ValueError(f"{self.dir}: a {cfg.type} policy of {cfg.n_obs_steps} observations; the slot shows it one")
        have = tuple(cfg.output_features[ACTION_KEY].shape)
        if have != (actions,):
            raise ValueError(f"{self.dir}: gives actions of shape {have}, the task has {actions}")
        self.device = cfg.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.config, self.batch = cfg, int(batch or os.environ.get("SPACEAI_POLICY_BATCH", 30))
        self.policy = get_policy_class(cfg.type).from_pretrained(self.dir, config=cfg).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=self.dir, preprocessor_overrides={"device_processor": {"device": self.device}})
        self.sha256 = checkpoint_sha256(self.dir)
        train = self.dir / "train_config.json"
        self.train_seed = json.loads(train.read_text(encoding="utf-8")).get("seed") if train.exists() else None
        # SmolVLA and its kin take the noise they start from: each episode gets its own, and many are answered at once.
        takes_noise = "noise" in inspect.signature(self.policy.predict_action_chunk).parameters
        self.noise = (cfg.chunk_size, cfg.max_action_dim) if takes_noise and hasattr(cfg, "max_action_dim") else None

    @property
    def horizon(self) -> int:
        return int(getattr(self.config, "chunk_size", None) or self.config.horizon)

    @property
    def state_size(self):
        """How many state columns it was trained on, from the statistics saved with it; None when there are none."""
        for step in self.pre.steps:
            stats = (getattr(step, "stats", None) or {}).get(STATE_KEY) or {}
            for value in stats.values():
                if np.size(value) > 1:
                    return int(np.size(value))
        return None

    def predict(self, asks: list) -> list:
        """For each ask the predicted action rows [steps, actions], in the units of the demonstrations."""
        size = self.batch if self.noise else 1
        return [rows for i in range(0, len(asks), size) for rows in self._answer(asks[i:i + size])]

    def _answer(self, asks):
        import torch

        batch = {IMAGE_KEYS[c]: torch.stack([image_tensor(a.images[c]) for a in asks]) for c in frames.CAMERAS}
        batch[STATE_KEY] = torch.from_numpy(np.stack([np.asarray(a.state, dtype=np.float32) for a in asks]))
        batch["task"] = [a.instruction for a in asks]
        start = {} if self.noise is None else {"noise": torch.stack(
            [torch.randn(self.noise, generator=torch.Generator().manual_seed(a.seed)) for a in asks]).to(self.device)}
        gpus = [torch.device(self.device)] if self.device.startswith("cuda") else []
        with torch.inference_mode(), torch.random.fork_rng(devices=gpus):
            torch.manual_seed(asks[0].seed)
            self.policy.reset()
            chunks = self.policy.predict_action_chunk(self.pre(batch), **start)
            return [self.post(chunk).cpu().numpy().astype(np.float64) for chunk in chunks]


@functools.lru_cache(maxsize=1)
def from_env(actions: int) -> Model:
    """The checkpoint SPACEAI_POLICY names, loaded once a process."""
    if not os.environ.get("SPACEAI_POLICY"):
        raise ValueError("SPACEAI_POLICY is not set: it names the checkpoint, the folder checkpoints/last/pretrained_model of a training")
    return Model(os.environ["SPACEAI_POLICY"], actions)


def name_from_env(model) -> str:
    return os.environ.get("SPACEAI_POLICY_NAME") or model.config.type
