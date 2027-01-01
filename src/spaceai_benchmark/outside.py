"""A policy from outside in the tofu tasks, `--policy module:function` of runner/run_episode.py.

The function is called once an episode with an `Episode` and returns the policy, any object with

* `describe()`: a plain dict with its `name` and whatever changes what it does, such as the sha256 of its weights. Its hash is
  the checkpoint hash of the records and of the model card;
* `reset()`, before the first step, and `act(obs)`, at every policy step: `policy.Observation` -> what to do next, or a chunk of up
  to 16, of which the runner runs the first and asks again. It is the jaw width to go to [m];
* what it reads, as attributes: `uses_cameras` (default True), `uses_touch` and `reads_limit` (default False). An input that is
  not declared is not handed over. A policy that reads touch is in the touch track;
* and, where it has them, `horizon` (steps it predicts, default 1), `runs` (steps it answers from one prediction before it predicts
  again, default 1), `train_seed` (default 0), `record()` (more for run.json) and the static `together(policies, observations)`,
  called before `act` with the episodes that are asked at the same step.
"""

import dataclasses
import importlib
import re

import numpy as np

from . import protocol, signature
from . import policy as P

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# The instruction of each task's contract (tasks.py) without its numbers; the limit is an input of its own.
INSTRUCTIONS = {
    "PG-T2": "Pick up the tofu on the plate, carry it 10 cm across the plate and set it down. Keep the force on each jaw "
             "under the given limit. Hold it with at least 60 % of that limit.",
    "PG-T3": "The tofu is one of three grades that look the same. Touch it first if you need to, then pick it up, carry it "
             "10 cm across the plate and set it down. Keep the force on each jaw under the limit of its grade. Hold it with at "
             "least 60 % of that limit.",
}


@dataclasses.dataclass(frozen=True)
class Episode:
    """What the function is told: the task, never which row it is."""

    task: str                           # PG-T2 or PG-T3
    instruction: str                    # INSTRUCTIONS
    policy_hz: int = protocol.POLICY_HZ


def is_outside(name) -> bool:
    return ":" in str(name)


class OutsidePolicy(P.Policy):
    """The policy as the runner holds it: its declarations checked, and nothing handed to it that it does not declare."""

    def __init__(self, source: str, inner):
        self.source, self.inner = source, inner
        said = inner.describe()
        if not isinstance(said, dict) or not isinstance(said.get("name"), str) or not NAME.fullmatch(said["name"]):
            raise ValueError(f"{source}: describe() must give a dict with a name of letters, digits, '.', '_', '-', got {said!r}")
        self.name, self.checkpoint_sha256 = said["name"], checkpoint_sha256(said)
        self.uses_cameras = bool(getattr(inner, "uses_cameras", True))
        self.uses_touch = bool(getattr(inner, "uses_touch", False))
        self.reads_limit = bool(getattr(inner, "reads_limit", False))
        self.horizon, self.train_seed = int(getattr(inner, "horizon", 1)), int(getattr(inner, "train_seed", 0) or 0)
        if not 1 <= self.horizon <= protocol.CHUNK_PREDICT_MAX:
            raise ValueError(f"{source}: predicts {self.horizon} steps; at most {protocol.CHUNK_PREDICT_MAX} are allowed")

    def reset(self):
        self.inner.reset()

    def shown(self, obs: P.Observation) -> P.Observation:
        return P.Observation(t_s=obs.t_s, jaw_width_m=obs.jaw_width_m, images=obs.images if self.uses_cameras else {},
                             touch=obs.touch if self.uses_touch else None, limit_n=obs.limit_n if self.reads_limit else None)

    def act(self, obs):
        """The checked answer, an `Action`."""
        said = self.inner.act(self.shown(obs))
        widths = np.asarray(getattr(said, "jaw_width_m", said), dtype=np.float64)
        if widths.ndim > 1 or not np.isfinite(widths).all():
            raise ValueError(f"{self.name} gave no jaw width at t = {obs.t_s:.3f} s: {said!r}")
        return P.Action(float(widths) if widths.ndim == 0 else widths.tolist())

    @staticmethod
    def together(policies, observations):
        kinds = {type(p.inner) for p in policies}
        ask = getattr(next(iter(kinds)), "together", None) if len(kinds) == 1 else None
        if ask is not None:
            ask([p.inner for p in policies], [p.shown(obs) for p, obs in zip(policies, observations)])

    def record(self):
        more = self.inner.record() if callable(getattr(self.inner, "record", None)) else {}
        return {**more, "outside": self.source, "name": self.name, "checkpoint_sha256": self.checkpoint_sha256,
                "describe": self.inner.describe()}

    def manifest(self, *, code_commit: str, chunk_execute: int = protocol.CHUNK_EXECUTE) -> dict:
        """Its run manifest (runner/manifest.py)."""
        from .runner import manifest

        cameras = protocol.OBS_CAMERAS if self.uses_cameras else ()
        return {
            "policy": self.name, "code_commit": code_commit, "checkpoint_sha256": self.checkpoint_sha256,
            "inputs": ["sim_time_s", "robot.gripper_width_m", *cameras,
                       *((protocol.OBS_LIMIT_KEY,) if self.reads_limit else ()), *((manifest.TOUCH_INPUT,) if self.uses_touch else ())],
            "reads_limit": self.reads_limit, "track": manifest.track_of(self), "normalization": None, "seed": self.train_seed,
            "chunk": {"predict": max(self.horizon, int(chunk_execute)), "execute": int(chunk_execute),
                      **({"per_prediction": int(self.inner.runs)} if getattr(self.inner, "runs", 1) > 1 else {})},
        }


def checkpoint_sha256(describe: dict) -> str:
    """The checkpoint hash of a policy: the signature of what it says of itself."""
    return signature.signature({"policy": describe})


def make(name: str, task: str) -> OutsidePolicy:
    """The policy `module:function` gives for the next episode of a task."""
    module, _, attr = name.partition(":")
    if not (module and attr):
        raise ValueError(f"policy {name!r} is not module:function")
    return OutsidePolicy(name, getattr(importlib.import_module(module), attr)(Episode(task, INSTRUCTIONS[task])))
