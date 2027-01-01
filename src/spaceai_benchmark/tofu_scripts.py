"""Two scripted controllers of the tofu tasks, run as policies from outside; neither sees an image.

`--policy spaceai_benchmark.tofu_scripts:by_touch` holds the tofu at a share of the given limit by the touch, and on PG-T3 presses it at two
small forces first to tell how firm it is. `--policy spaceai_benchmark.tofu_scripts:by_width` closes to a set width and holds it:
on PG-T2 one for each limit, on PG-T3 a single one.
Their numbers were chosen on starts that are neither in the frozen set nor among the demonstrations.
"""

import numpy as np

from . import protocol
from .runner import arm_plan, n21

STEP_M = n21.SLOW_M_S / protocol.POLICY_HZ      # the way of a step of the slow close
HOLD_OF_LIMIT = 0.7                             # between the 60 % that a hold must reach and the limit
GAIN_M_PER_N = 1.0e-4                           # of the width on the force error, a step
# PG-T3: the two presses as shares of the lowest limit, and the readings a press is held for, of which the first ones are left out.
PRESS_OF_LIMIT = (0.2, 0.55)
PRESS_STEPS, PRESS_SKIP = 11, 3
FIRM_N_PER_M = 360.0                            # force over way between the two presses from which the tofu is a firm one
SHARED = 0.35                                   # the firm grades feel alike: from 60 % of the higher limit this far up to the lower one
LAST_CLOSE = 0.5                                # of the slow close, from the second press to the hold
EASE = 0.75                                     # of the force while the tofu is set down on PG-T3, where the plate adds to it
WIDTHS_M = {"PG-T2": {1.0: 0.0163, 1.7: 0.0170, 2.5: 0.0155, 3.4: 0.0140}, "PG-T3": 0.0155}   # PG-T2 by the limit [N]; 1.0 N is the soft tofu


def phase_start_s(task: str, phase: str) -> float:
    """When a phase of the given arm path begins; the path is the same in every episode of a task."""
    frames = 0
    for name, n in arm_plan.FULL_PATH_FRAMES:
        if name == phase:
            return frames / protocol.SIM_FPS
        frames += arm_plan.CLOSE_FRAMES[task] if n is None else n
    raise ValueError(phase)


class _TwoSpeed:
    """Closes fast to 5 mm over the public width of the tofu, then slowly, and opens again when the arm has set the tofu down."""

    uses_cameras = False
    uses_touch = False
    reads_limit = True

    def __init__(self, episode):
        self.task = episode.task
        self.open_at_s, self.place_at_s = phase_start_s(self.task, "release"), phase_start_s(self.task, "place")
        self.reset()

    def reset(self):
        self.start_m = self.width_m = None
        self.fast = True

    def act(self, obs):
        if self.start_m is None:
            self.start_m = obs.jaw_width_m
        if obs.t_s >= self.open_at_s - 1e-9:
            return self.start_m
        if self.fast:
            near = n21.PUBLIC_WIDTH_M + protocol.BASELINE_FAST_MARGIN_M
            if obs.jaw_width_m > near + 1e-9:
                return near
            self.fast, self.width_m = False, obs.jaw_width_m
        self.width_m = self.slow(obs)
        return self.width_m


class ByTouch(_TwoSpeed):
    """Holds the mean of the two touch readings at its aim, closing and opening by at most the slow step."""

    uses_touch = True

    def describe(self):
        more = {"press_of_limit": list(PRESS_OF_LIMIT), "press_steps": PRESS_STEPS, "press_skip": PRESS_SKIP, "firm_n_per_m": FIRM_N_PER_M,
                "shared": SHARED, "last_close": LAST_CLOSE, "ease": EASE} if self.task == "PG-T3" else {}
        return {"name": "scripted-touch", "task": self.task, "hold_of_limit": HOLD_OF_LIMIT, "gain_m_per_n": GAIN_M_PER_N, "step_m": STEP_M, **more}

    def reset(self):
        super().reset()
        self.held, self.readings, self.presses, self.firmness = False, None, [], None

    def record(self):
        return {"presses_m_n": self.presses, "firmness_n_per_m": self.firmness}

    def aim_n(self, obs):
        limits = np.atleast_1d(obs.limit_n)
        if len(limits) == 1:
            return HOLD_OF_LIMIT * float(limits[0])
        if self.firmness is None:
            return PRESS_OF_LIMIT[len(self.presses)] * float(limits[0])
        low, high = protocol.HOLD_FLOOR_OF_LIMIT * float(limits[-1]), float(limits[1])
        aim = HOLD_OF_LIMIT * float(limits[0]) if self.firmness < FIRM_N_PER_M else low + SHARED * (high - low)
        return EASE * aim if obs.t_s >= self.place_at_s - 1e-9 else aim

    def slow(self, obs):
        force = float(np.mean(obs.touch))
        if self.readings is not None:
            return self.press(force)
        aim = self.aim_n(obs)
        if not self.held and force < aim:
            return self.width_m - (STEP_M if self.firmness is None else LAST_CLOSE * STEP_M)
        if self.task == "PG-T3" and self.firmness is None:
            self.readings = []
            return self.width_m
        self.held = True
        return self.width_m + float(np.clip(GAIN_M_PER_N * (force - aim), -STEP_M, STEP_M))

    def press(self, force):
        self.readings.append(force)
        if len(self.readings) == PRESS_STEPS:
            self.presses.append((self.width_m, float(np.mean(self.readings[PRESS_SKIP:]))))
            self.readings = None
            if len(self.presses) == 2:
                (w0, f0), (w1, f1) = self.presses
                self.firmness = (f1 - f0) / max(w0 - w1, STEP_M)
        return self.width_m


class ByWidth(_TwoSpeed):
    """Stops at the width that belongs to the limit; between two limits of the table it takes the width between them."""

    def describe(self):
        return {"name": "scripted-width", "task": self.task, "widths_m": {str(k): v for k, v in WIDTHS_M["PG-T2"].items()}
                if self.task == "PG-T2" else WIDTHS_M["PG-T3"], "step_m": STEP_M}

    def slow(self, obs):
        if self.task == "PG-T2":
            table = sorted(WIDTHS_M["PG-T2"].items())
            width = float(np.interp(float(obs.limit_n), [k for k, _ in table], [v for _, v in table]))
        else:
            width = WIDTHS_M["PG-T3"]
        return max(self.width_m - STEP_M, width)


def by_touch(episode):
    return ByTouch(episode)


def by_width(episode):
    return ByWidth(episode)
