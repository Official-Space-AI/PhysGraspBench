"""The DP baselines in the runner: a LeRobot Diffusion Policy checkpoint behind the benchmark's Policy.

The policy builds its inputs with dp/frames.py, the functions the dataset converter used, and hands them to the
checkpoint's own pre- and post-processors, so normalization comes from the statistics saved with the weights.
It keeps the two-step observation history and, as the dataset pads the first frame of an episode, fills it with the first
observation after reset(); the episode's first frame is the policy's first call (step 90 on PG-T2 and PG-T3).

torch and LeRobot are imported here and in dp/convert.py only; the rest of the package runs without them.

The checkpoint samples as it was trained, with DDPM and all its steps. SPACEAI_DP_SAMPLER=DDIM-10 (run_episode.py) takes ten
steps of DDIM with the same weights: another policy, with its own checkpoint hash, named in the records and the model card.
So is SPACEAI_DP_RUNS=8, with which it answers eight steps from one prediction and then predicts again.
"""

import json
import os
import re
import time
from collections import deque
from pathlib import Path

import numpy as np

from .. import protocol, signature
from ..policy import Action, Policy
from . import frames, side

NAMES = {False: "dp-vision", True: "dp-touch"}       # by whether it reads the touch
IMAGE_KEYS = {"rgb.front": "observation.images.front", "rgb.wrist": "observation.images.wrist"}
STATE_KEY = "observation.state"
ACTION_KEY = "action"
SAMPLER = re.compile(r"(DDPM|DDIM)-([1-9]\d*)")


def checkpoint_sha256(checkpoint_dir) -> str:
    """One hash over every file of a pretrained_model folder: (relative path, file sha256) in path order.

    Weights, configuration and the saved normalization statistics all change it.
    """
    root = Path(checkpoint_dir)
    files = sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix())
    if not files:
        raise FileNotFoundError(f"{root} holds no checkpoint files")
    return signature.signature({"files": [[p.relative_to(root).as_posix(), frames.file_sha256(p)] for p in files]})


def sampler_of(text, trained_steps):
    """(scheduler, steps) of a sampler such as DDIM-10."""
    m = SAMPLER.fullmatch(text)
    if not m or int(m[2]) > trained_steps:
        raise ValueError(f"sampler {text!r}: DDPM or DDIM and at most {trained_steps} steps, such as DDIM-10")
    return m[1], int(m[2])


def sampled_sha256(weights_sha256, trained, scheduler, steps) -> str:
    """The hash of a policy: its checkpoint's, or, when it samples in another way than the checkpoint's configuration
    `trained` says, one over the checkpoint's hash and the sampler."""
    as_trained = (trained["noise_scheduler_type"], trained.get("num_inference_steps") or trained["num_train_timesteps"])
    if (scheduler, steps) == as_trained:
        return weights_sha256
    return signature.signature({"checkpoint_sha256": weights_sha256, "noise_scheduler": scheduler,
                                "num_inference_steps": int(steps)})


def image_tensor(img):
    """uint8 [h, w, 3] -> float32 [3, h, w] in [0, 1], as LeRobot's dataset reads a stored image (ToTensor)."""
    import torch

    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous().to(torch.float32).div(255)


def raw_batch(images96, state):
    """The unnormalized input dict of one observation: the dataset's columns, before the checkpoint's preprocessor."""
    import torch

    out = {IMAGE_KEYS[c]: image_tensor(images96[c]) for c in frames.CAMERAS}
    out[STATE_KEY] = torch.from_numpy(np.asarray(state, dtype=np.float32).copy())
    return out


def reads(checkpoint_dir, state_dim) -> tuple:
    """(task, whether it reads the touch, whether it reads the past) of a checkpoint: from the side file beside its weights, or from the
    size of its state in one made before the side file was kept there, which PG-T3's vision policy never was."""
    path = Path(checkpoint_dir) / side.INPUTS_FILE
    have = {(task, touch, past): frames.state_names(task, touch, past)
            for task in ("PG-T2", "PG-T3") for touch in (False, True) for past in (False, True)}
    if path.exists():
        names = tuple(json.loads(path.read_text()).get("state_names", ()))
        found = [k for k, v in have.items() if v == names and len(v) == state_dim]
    else:
        found = [k for k, v in have.items() if len(v) == state_dim and k != ("PG-T3", False, False) and not k[2]]
    if not found:
        raise ValueError(f"{checkpoint_dir}: a state of {state_dim} entries is neither dp-vision's nor dp-touch's")
    return found[0]


def running_sha256(sha256, runs) -> str:
    """The hash of a policy that answers `runs` steps from one prediction; with one step it is the sampled policy's own."""
    return sha256 if runs == 1 else signature.signature({"checkpoint_sha256": sha256, "runs": int(runs)})


def policy_sha256(checkpoint_dir, sampler=None, runs=1) -> str:
    """The hash the manifest of such a policy names, without loading the model."""
    sha = checkpoint_sha256(checkpoint_dir)
    if sampler:
        trained = json.loads((Path(checkpoint_dir) / "config.json").read_text())
        sha = sampled_sha256(sha, trained, *sampler_of(sampler, trained["num_train_timesteps"]))
    return running_sha256(sha, runs)


def from_env() -> dict:
    """How the environment asks for a checkpoint to be run: SPACEAI_DP_SAMPLER and SPACEAI_DP_RUNS."""
    return {"sampler": os.environ.get("SPACEAI_DP_SAMPLER") or None, "runs": int(os.environ.get("SPACEAI_DP_RUNS") or 1)}


class _Loaded:
    """The checkpoint's model and processors; kept apart so nothing torch reaches run.json."""

    def __init__(self, checkpoint_dir, device, sampler=None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors

        d = Path(checkpoint_dir)
        cfg = PreTrainedConfig.from_pretrained(d)
        if not isinstance(cfg, DiffusionConfig):
            raise ValueError(f"{d} is a {type(cfg).__name__} checkpoint, not a diffusion policy")
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        cfg.device = str(device)
        trained = vars(cfg).copy()
        if sampler:
            cfg.noise_scheduler_type, cfg.num_inference_steps = sampler_of(sampler, cfg.num_train_timesteps)
        self.device = str(device)
        self.config = cfg
        self.policy = DiffusionPolicy.from_pretrained(d, config=cfg)
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=d, preprocessor_overrides={"device_processor": {"device": self.device}})
        feats = cfg.input_features
        want = {IMAGE_KEYS[c] for c in frames.CAMERAS} | {STATE_KEY}
        if set(feats) != want:
            raise ValueError(f"{d}: inputs {sorted(feats)}, the DP baselines read {sorted(want)}")
        for key in IMAGE_KEYS.values():
            if tuple(feats[key].shape) != (3, *frames.IMAGE_HW):
                raise ValueError(f"{d}: {key} is {tuple(feats[key].shape)}, expected (3, {frames.IMAGE_HW[0]}, "
                                 f"{frames.IMAGE_HW[1]})")
        self.task, self.touch, self.past = reads(d, int(feats[STATE_KEY].shape[0]))
        if tuple(cfg.output_features[ACTION_KEY].shape) != (1,):
            raise ValueError(f"{d}: the action must be one jaw width")
        train_cfg = d / "train_config.json"
        self.train_seed = json.loads(train_cfg.read_text()).get("seed") if train_cfg.exists() else None
        self.num_inference_steps = int(self.policy.diffusion.num_inference_steps)
        self.sha256 = sampled_sha256(checkpoint_sha256(d), trained, cfg.noise_scheduler_type, self.num_inference_steps)


class DiffusionJawPolicy(Policy):
    """dp-vision or dp-touch, of PG-T2 or of PG-T3: the checkpoint says which."""

    reads_limit = True
    privileged = False
    SAMPLE_SEED = protocol.DP_SAMPLE_SEED
    # The network always answers this many observations at once, with blanks in the free places, and an episode has the same
    # place at every call. The last bits of an answer change with the size of the batch and, on some graphics cards, with the
    # place in it, but not with what is in the other places: an episode gets the same answers alone and beside any others.
    BATCH, place = 30, 0

    def __init__(self, checkpoint_dir, device=None, warm_up=True, sampler=None, runs=1):
        """`runs`: how many of the steps it predicts it answers with before it predicts again. It is asked, and sees, at every step
        whatever this is."""
        import torch

        # Same algorithms every run.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.checkpoint_dir = str(Path(checkpoint_dir).resolve())
        self._loaded = _Loaded(checkpoint_dir, device, sampler)
        cfg = self._loaded.config
        self.task, self.uses_touch = self._loaded.task, self._loaded.touch
        self.name = NAMES[self.uses_touch]
        self.train_seed = self._loaded.train_seed
        self.horizon = int(cfg.horizon)
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.n_action_steps = int(cfg.n_action_steps)
        self.runs = int(runs)
        if not 1 <= self.runs <= self.horizon - self.n_obs_steps + 1:
            raise ValueError(f"{checkpoint_dir}: cannot run {runs} steps of a prediction")
        self.checkpoint_sha256 = running_sha256(self._loaded.sha256, self.runs)
        self.normalization = {k.lower(): v.value.lower() for k, v in cfg.normalization_mapping.items()}
        self.normalization["stats"] = "dataset statistics saved in the checkpoint's processors"
        self.reset()
        if warm_up:
            self._warm_up()

    def reset(self):
        import torch

        self.latency_ms = []
        self.samples = 0
        self._seen = deque(maxlen=self.n_obs_steps)
        self._rows = []         # the states of the episode so far, without their past
        self._left = []         # predicted steps not answered yet
        self._noise = torch.Generator(self._loaded.device).manual_seed(self.SAMPLE_SEED)
        self._ahead = None      # (time, width) of the action `together` prepared

    def _check(self, obs):
        if obs.limit_n is None or np.shape(obs.limit_n) != np.shape(self._limits()):
            count = "one given limit" if self.task == "PG-T2" else "three given limits"
            raise ValueError(f"this {self.name} takes {count} ({self.task}); got {obs.limit_n!r}")
        if self.uses_touch and obs.touch is None:
            raise ValueError("dp-touch reads the touch signal: run it in the touch track")

    def _limits(self):
        """Limits of the form its task gives, for the shape and the warm-up."""
        return 1.0 if self.task == "PG-T2" else [1.0, 2.0, 3.0]

    def inputs(self, obs):
        """The observation as the dataset stores it: 96 x 96 uint8 images and the float32 state, the past left out."""
        self._check(obs)
        return frames.policy_inputs(obs.images, obs.jaw_width_m, obs.t_s, obs.limit_n,
                                    obs.touch if self.uses_touch else None)

    def seen(self, obs):
        """`inputs`, with the past of the episode for a model that reads it."""
        images, state = self.inputs(obs)
        self._rows.append(state)
        if self._loaded.past:
            state, = frames.with_past(self._rows, self.uses_touch, at=[len(self._rows) - 1])
        return images, state

    @staticmethod
    def together(policies, observations):
        """The next actions of episodes side by side. Each keeps its own history and draws its own noise, so its action does
        not depend on the others."""
        if any(p._loaded is not policies[0]._loaded for p in policies):
            raise ValueError("episodes ask together for the actions of one checkpoint")
        left = list(zip(policies, observations))
        while left:         # more than once when episodes share a place
            batch = {p.place: (p, obs) for p, obs in reversed(left)}
            DiffusionJawPolicy._ask(batch)
            left = [(p, obs) for p, obs in left if batch[p.place][0] is not p]

    @staticmethod
    def _ask(batch):
        """One batch: {place: (policy, observation)}."""
        import torch

        places, policies, observations = list(batch), *map(list, zip(*batch.values()))
        one, n = policies[0], DiffusionJawPolicy.BATCH
        loaded, net = one._loaded, one._loaded.policy.diffusion
        inputs = [raw_batch(*p.seen(obs)) for p, obs in zip(policies, observations)]
        t0 = time.perf_counter()
        with torch.inference_mode():
            seen = loaded.pre({k: torch.stack([v[k] for v in inputs]) for k in inputs[0]})
            images = torch.stack([seen[k] for k in loaded.config.image_features], dim=-4)
            for i, p in enumerate(policies):
                p._seen.append((seen[STATE_KEY][i], images[i]))
                while len(p._seen) < p.n_obs_steps:
                    p._seen.append(p._seen[-1])
            asks = [(place, p) for place, p in zip(places, policies) if not p._left]
            if asks:
                state, images = (x.new_zeros((n, one.n_obs_steps, *x.shape[1:])) for x in (seen[STATE_KEY], images))
                noise = [torch.Generator(state.device).manual_seed(0)] * n
                for place, p in asks:
                    state[place], images[place] = (torch.stack(x) for x in zip(*p._seen))
                    noise[place] = p._noise
                start = torch.cat([torch.randn((1, one.horizon, 1), dtype=state.dtype, device=state.device, generator=g)
                                   for g in noise])
                chunk = net.conditional_sample(
                    n, global_cond=net._prepare_global_conditioning({STATE_KEY: state, "observation.images": images}),
                    generator=noise, noise=start)
                now = one.n_obs_steps - 1       # the row of the predicted steps that is for this step
                rows = loaded.post(chunk[[place for place, _ in asks], now:now + one.runs].reshape(-1, 1)).reshape(len(asks), -1)
                for (_, p), row in zip(asks, rows.tolist()):
                    p._left = row
                    p.samples += 1
            widths = [p._left.pop(0) for p in policies]
        ms = (time.perf_counter() - t0) * 1e3
        for p, obs, width in zip(policies, observations, widths):
            p._ahead = (obs.t_s, width)
            p.latency_ms.append(ms)

    def act(self, obs):
        if self._ahead is None:
            self.together([self], [obs])
        (t_s, width), self._ahead = self._ahead, None
        if t_s != obs.t_s:
            raise RuntimeError(f"the action prepared for t = {t_s} s was asked at {obs.t_s} s")
        if not np.isfinite(width):
            raise FloatingPointError(f"{self.name} gave a non-finite width at t = {obs.t_s:.3f} s")
        return Action(width)

    def _warm_up(self):
        """One inference on a blank observation: a broken checkpoint stops here, before the simulation starts."""
        from ..policy import Observation

        blank = {c: np.zeros((*frames.SOURCE_HW, 3), dtype=np.uint8) for c in frames.CAMERAS}
        self.act(Observation(t_s=3.0, jaw_width_m=0.05, images=blank, touch=np.zeros(2) if self.uses_touch else None,
                             limit_n=self._limits()))
        self.reset()

    def record(self):
        """What run.json keeps of the policy: plain values only."""
        from importlib.metadata import version

        import torch

        lat = np.asarray(self.latency_ms, dtype=np.float64)
        return {
            "name": self.name, "checkpoint_dir": self.checkpoint_dir, "checkpoint_sha256": self.checkpoint_sha256,
            "train_seed": self.train_seed, "sample_seed": self.SAMPLE_SEED, "samples": int(self.samples),
            "horizon": self.horizon, "n_obs_steps": self.n_obs_steps, "n_action_steps": self.n_action_steps, "runs": self.runs,
            "past_steps": list(frames.PAST_STEPS) if self._loaded.past else None,
            "noise_scheduler": self._loaded.config.noise_scheduler_type,
            "num_inference_steps": self._loaded.num_inference_steps, "device": self._loaded.device,
            "lerobot": version("lerobot"), "torch": torch.__version__,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "batch": self.BATCH, "place": self.place,
            "latency_ms": [float(v) for v in lat],
            "latency_ms_median": float(np.median(lat)) if lat.size else None,
            "latency_ms_p95": float(np.percentile(lat, 95)) if lat.size else None,
        }
