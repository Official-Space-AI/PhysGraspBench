"""A checkpoint of LeRobot in the slot of the tofu tasks (outside.py): SmolVLA, or another policy that reads one
observation at a time. The environment names it (lerobot_model.py):

    SPACEAI_POLICY=outputs/smolvla/checkpoints/last/pretrained_model python -m spaceai_benchmark.runner.run_episode \\
        --policy spaceai_benchmark.runner.lerobot_policy:from_env --cameras ...

Trained with `lerobot-train` on a task's demonstrations, a checkpoint takes their state columns and both images and gives rows of
one jaw width. The columns are the jaw width [m], the time [s], the given limit [N], three of them on PG-T3, and for a policy of the
touch track the reading of each jaw [N]; how many the checkpoint takes says whether it reads touch.

The runner asks at every step. The policy answers `n_action_steps` rows of a prediction, the number the checkpoint was trained with, one a
step, before the network predicts again. It starts each prediction of an episode from the same noise, so that neighbouring ones do not jump.

To put a policy of your own in the slot, copy this file: `from_env` is called once an episode and returns the policy.
"""

import time

from .. import lerobot_model, outside, protocol
from ..dp import frames


def state_of(obs):
    """The state columns of the demonstrations."""
    return frames.state_vector(obs.jaw_width_m, obs.t_s, obs.limit_n, obs.touch)


class LeRobotPolicy:
    """One episode of a checkpoint."""

    uses_cameras = reads_limit = True
    SAMPLE_SEED = protocol.DP_SAMPLE_SEED

    def __init__(self, model, episode: outside.Episode, name=None):
        self.model, self.instruction = model, episode.instruction
        self.name = name or model.config.type
        alone = 2 + (len(frames.LIMIT_NAMES_PG_T3) if episode.task == "PG-T3" else 1)
        if model.state_size not in (alone, alone + len(frames.TOUCH_NAMES)):
            raise ValueError(f"{self.name} takes {model.state_size} state columns; {episode.task} has {alone}, and "
                             f"{alone + len(frames.TOUCH_NAMES)} with touch")
        self.uses_touch = model.state_size > alone
        self.horizon, self.train_seed = model.horizon, model.train_seed
        self.runs = int(model.config.n_action_steps)
        if not 1 <= self.runs <= self.horizon:
            raise ValueError(f"{self.name} runs {self.runs} steps of a prediction of {self.horizon}")
        self.reset()

    def describe(self):
        return {"name": self.name, "type": self.model.config.type, "checkpoint_sha256": self.model.sha256,
                "n_action_steps": self.runs, "instruction": self.instruction, "sample_seed": self.SAMPLE_SEED}

    def record(self):
        return {"latency_ms": self.latency_ms, "batch": self.model.batch}

    def reset(self):
        self.latency_ms, self.ahead, self.left = [], None, []

    @staticmethod
    def together(policies, observations):
        """The next answers of the episodes that are asked at this step; those with none left are predicted in one batch."""
        out = [(p, obs) for p, obs in zip(policies, observations) if not len(p.left)]
        if out:
            began = time.perf_counter()
            chunks = policies[0].model.predict([
                lerobot_model.Ask(obs.images, state_of(obs), p.instruction, p.SAMPLE_SEED) for p, obs in out])
            ms = round(1e3 * (time.perf_counter() - began), 1)
            for (p, _), chunk in zip(out, chunks):
                p.left = chunk[:p.runs, 0].tolist()
                p.latency_ms.append(ms)     # one time for each prediction
        for p, obs in zip(policies, observations):
            p.ahead, p.left = (obs.t_s, p.left), p.left[1:]

    def act(self, obs):
        if self.ahead is None or self.ahead[0] != obs.t_s:
            self.together([self], [obs])
        (_, said), self.ahead = self.ahead, None
        return said


def from_env(episode):
    """A policy for the next episode of a run: the factory `--policy module:name` names."""
    model = lerobot_model.from_env(len(frames.ACTION_NAMES))
    return LeRobotPolicy(model, episode, lerobot_model.name_from_env(model))
