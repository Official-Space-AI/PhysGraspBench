"""Gripper policy interface.

The arm follows a fixed, scripted plan and the policy controls only the jaw width.
Rates, ranges and the touch sensor model are in protocol.py.
"""

from dataclasses import dataclass

import numpy as np

from . import protocol


@dataclass
class Observation:
    """What the policy sees at one policy step."""

    t_s: float
    jaw_width_m: float
    images: dict            # camera name -> HxWx3 uint8
    touch: np.ndarray | None  # per-jaw touch signal, None in tracks without touch
    limit_n: float | list | None  # the given force limit: one number in PG-T2, three ascending in PG-T3, else None
    privileged: dict | None = None  # inputs a standard or touch policy may not read; only in the privileged track


@dataclass
class Action:
    """The jaw-width command of one policy step, or a chunk of up to protocol.CHUNK_PREDICT_MAX commands, one per step.

    The runner runs the first `chunk.execute` commands of a chunk (run manifest) and then asks again.
    """

    jaw_width_m: float | list


class Policy:
    """A policy maps an observation to an action and keeps no state across episodes.

    The class attributes declare what the policy reads; the runner writes them into the run manifest.
    """

    uses_touch = False      # reads `touch.jaw_force_n` (touch track)
    reads_limit = False     # uses `limit_n`; only such a policy has to run again when the limits change
    privileged = False      # reads inputs a standard or touch policy may not read (never headline)

    def reset(self):
        pass

    def act(self, obs: Observation) -> Action:
        raise NotImplementedError

    @staticmethod
    def together(policies: list, observations: list):
        """Called before `act` with all the episodes of one model that ask at this policy step, one policy object each: a
        policy that samples may prepare their actions here in one batch (runner/together.py)."""


def together(policies: list, observations: list):
    """`Policy.together` of policies of one kind; others prepare nothing."""
    if len({type(p) for p in policies}) == 1:
        type(policies[0]).together(policies, observations)


class FixedWidth(Policy):
    """Baseline: close to one jaw width and hold it."""

    def __init__(self, width_m: float):
        self.width_m = width_m

    def act(self, obs: Observation) -> Action:
        return Action(jaw_width_m=self.width_m)


class _OpensAtPhase(Policy):
    """Shared part of the scripted touch controllers: hold a width once touch reaches a target, open at a set phase.

    The runner sets `open_at_s` from the public arm plan when `open_phase` is given, and `open_width_m` to the start
    width when it is not given.
    """

    uses_touch = True

    def __init__(self, target_n, open_phase=None, open_width_m=None):
        self.target_n = float(target_n) if self.uses_touch else None
        self.open_phase = open_phase
        self.open_width_m = open_width_m
        self.open_at_s = None
        self.reset()

    def reset(self):
        self.mode = "fast"
        self.hold_width_m = None
        self.stop_t_s = None
        self.stop_touch_n = None
        self.slow_from_t_s = None

    def _touch(self, obs):
        if obs.touch is None:
            raise RuntimeError(f"{type(self).__name__} needs the touch signal")
        return float(np.max(obs.touch))

    def _open_or_hold(self, obs):
        """The action when the policy is opening or already holding, else None."""
        if self.open_at_s is not None and obs.t_s >= self.open_at_s - 1e-9:
            self.mode = "open"
            return Action(jaw_width_m=self.open_width_m)
        if self.mode == "hold":
            return Action(jaw_width_m=self.hold_width_m)
        if not self.uses_touch:
            return None
        touch = self._touch(obs)
        if touch >= self.target_n:
            # Stop where the jaw is now; the touch that stopped it is one interval and one step old.
            self.mode = "hold"
            self.hold_width_m = float(obs.jaw_width_m)
            self.stop_t_s = float(obs.t_s)
            self.stop_touch_n = touch
            return Action(jaw_width_m=self.hold_width_m)
        return None


class TwoSpeedClose(_OpensAtPhase):
    """Close at the speed cap to the object's public width plus a margin, then at a slow mean speed; hold at a touch target.

    The slow part lowers the command by `v_slow_m_s / policy_hz` every policy step.
    The runner spreads a command evenly over its policy step, so in the slow part the jaw moves at `v_slow_m_s`.
    """

    def __init__(self, public_width_m, target_n, v_slow_m_s, policy_hz, margin_m=0.005, open_phase=None,
                 open_width_m=None):
        self.public_width_m = float(public_width_m)
        self.v_slow_m_s = float(v_slow_m_s)
        self.policy_hz = float(policy_hz)
        self.margin_m = float(margin_m)
        self.command_m = None
        super().__init__(target_n, open_phase, open_width_m)

    def reset(self):
        super().reset()
        self.command_m = None

    def act(self, obs: Observation) -> Action:
        done = self._open_or_hold(obs)
        return done if done is not None else self._close(obs)

    def _close(self, obs, speed_m_s=None):
        switch_m = self.public_width_m + self.margin_m
        if self.mode == "fast":
            if obs.jaw_width_m > switch_m + 1e-9:
                return Action(jaw_width_m=switch_m)
            self.mode = "slow"
            self.slow_from_t_s = float(obs.t_s)
            self.command_m = float(obs.jaw_width_m)
        self.command_m -= (self.v_slow_m_s if speed_m_s is None else speed_m_s) / self.policy_hz
        return Action(jaw_width_m=self.command_m)


class TwoSpeedFixedWidth(TwoSpeedClose):
    """Close on the same two-speed ramp without a touch observation, floor at a public width."""

    uses_touch = False

    def __init__(self, public_width_m, width_factor, v_slow_m_s, policy_hz, margin_m, open_phase):
        self.final_width_m = public_width_m * width_factor
        super().__init__(public_width_m, None, v_slow_m_s, policy_hz, margin_m, open_phase)

    def act(self, obs):
        action = super().act(obs)
        if self.mode == "slow" and action.jaw_width_m <= self.final_width_m:
            self.hold_width_m = self.final_width_m
            self.mode = "hold"
            return Action(self.hold_width_m)
        return action


class PrivilegedForceServo(TwoSpeedClose):
    """The demonstration servo (privileged track, never headline): the two-speed close on the true jaw force, then a
    width servo that holds max(F_L, F_R) at `fraction` of the given limit until the open phase.

    It reads the true per-jaw force of the last finished policy interval (`Observation.privileged`) and the given
    limit (the smallest entry when the limit is a list). With `contact_n` it closes at `contact_speed_m_s` while that
    force is at least `contact_n`: the reading is a median over a step in which the jaws move, so the stop comes late
    and the length of a step decides how far the force goes past the target. Once there, each step moves the command by
    `gain_m_per_n` times the force error, at most the slow speed's step, so it opens when the force is above the target
    and closes below it.
    """

    uses_touch = False
    reads_limit = True
    privileged = True
    privileged_inputs = ("force.jaw_normal_n",)

    def __init__(self, public_width_m, v_slow_m_s, policy_hz, fraction, gain_m_per_n=1.0e-4, margin_m=0.005,
                 open_phase=None, open_width_m=None, contact_n=None, contact_speed_m_s=None):
        self.fraction = float(fraction)
        self.gain_m_per_n = float(gain_m_per_n)
        self.contact_n = None if contact_n is None else float(contact_n)
        self.contact_speed_m_s = None if contact_n is None else float(contact_speed_m_s)
        super().__init__(public_width_m, None, v_slow_m_s, policy_hz, margin_m, open_phase, open_width_m)

    def act(self, obs: Observation) -> Action:
        if self.open_at_s is not None and obs.t_s >= self.open_at_s - 1e-9:
            self.mode = "open"
            return Action(jaw_width_m=self.open_width_m)
        if obs.privileged is None or obs.limit_n is None:
            raise RuntimeError("PrivilegedForceServo needs the true jaw force and the given limit")
        target = self.fraction * float(np.min(obs.limit_n))
        force = float(np.max(obs.privileged["force.jaw_normal_n"]))
        if self.mode in ("fast", "slow"):
            if force < target:
                return self._close_on_contact(obs, force)
            self.mode = "servo"
            self.stop_t_s = float(obs.t_s)
            self.stop_touch_n = force
            self.command_m = float(obs.jaw_width_m)
        return self._servo(force, target)

    def _close_on_contact(self, obs, force):
        touching = self.contact_n is not None and force >= self.contact_n
        return self._close(obs, self.contact_speed_m_s if touching else None)

    def _servo(self, force, target):
        cap = self.v_slow_m_s / self.policy_hz
        self.command_m += min(max(self.gain_m_per_n * (force - target), -cap), cap)
        return Action(jaw_width_m=self.command_m)


class TouchFirstForceServo(PrivilegedForceServo):
    """PG-T3 demonstration expert (privileged track, never headline): touch the object, open, then grip for its grade.

    It closes at the slow speed, and at `contact_speed_m_s` while the true jaw force is at least `contact_n`. At
    min(`probe_n`, `probe_fraction` x the lowest given limit) it keeps the width for `probe_hold_steps` steps, opens by
    `probe_open_m`, closes again the same way and servos the true force at `fraction` x the given limit of the true
    grade. Grades that no touch can tell apart (`alike`, tuples of places in the list) are gripped at one force that passes in
    all of them: `shared` of the way from `floor` x the highest of their limits up to the lowest. From `ease_phase` on the
    target is `ease` times that. The grade, as a place in the given ascending list, is a privileged input, but it only matters once the
    second close has reached `fraction` x the lowest limit: until then every grade is handled by the same rule, so a
    policy has the touch readings of both closes to decide on.
    """

    privileged_inputs = ("force.jaw_normal_n", "object.grade_index")

    def __init__(self, public_width_m, v_slow_m_s, policy_hz, fraction, probe_n, probe_fraction, probe_open_m,
                 probe_hold_steps, contact_n, contact_speed_m_s, gain_m_per_n=1.0e-4, margin_m=0.005, open_phase=None,
                 open_width_m=None, alike=(), shared=0.5, floor=0.0, ease_phase=None, ease=1.0):
        self.alike = [list(g) for g in alike]
        self.shared, self.floor = float(shared), float(floor)
        self.ease_phase, self.ease, self.ease_at_s = ease_phase, float(ease), None      # the runner sets ease_at_s from the arm plan
        self.probe_n = float(probe_n)
        self.probe_fraction = float(probe_fraction)
        self.probe_open_m = float(probe_open_m)
        self.probe_hold_steps = int(probe_hold_steps)
        super().__init__(public_width_m, v_slow_m_s, policy_hz, fraction, gain_m_per_n, margin_m, open_phase,
                         open_width_m, contact_n, contact_speed_m_s)

    def grip_target_n(self, limits, grade):
        same = next((g for g in self.alike if grade in g), None)
        if same is None:
            return self.fraction * float(limits[grade])
        low, high = self.floor * max(float(limits[i]) for i in same), min(float(limits[i]) for i in same)
        if low > high:
            raise ValueError(f"no force passes in all of the grades {same} under the limits {limits}")
        return low + self.shared * (high - low)

    def reset(self):
        super().reset()
        self.touched = False        # the touch is over, so the next close is the grip
        self.held_steps = 0
        self.probe_t_s = None       # when the touch reached its force, with the force and the width there
        self.probe_force_n = None
        self.probe_width_m = None

    def act(self, obs: Observation) -> Action:
        if self.open_at_s is not None and obs.t_s >= self.open_at_s - 1e-9:
            self.mode = "open"
            return Action(jaw_width_m=self.open_width_m)
        priv = obs.privileged or {}
        if any(k not in priv for k in self.privileged_inputs) or np.ndim(obs.limit_n) != 1:
            raise RuntimeError("TouchFirstForceServo needs the true jaw force, the true grade and the list of limits")
        force = float(np.max(priv["force.jaw_normal_n"]))
        if self.mode == "touch":
            self.held_steps += 1
            if self.held_steps < self.probe_hold_steps:
                return Action(jaw_width_m=self.command_m)
            self.mode, self.touched = "back_off", True
            self.command_m = self.probe_width_m + self.probe_open_m
            return Action(jaw_width_m=self.command_m)
        if self.mode == "back_off":
            if obs.jaw_width_m < self.command_m - 1e-9:
                return Action(jaw_width_m=self.command_m)
            self.mode = "slow"
        if self.touched:
            target = self.grip_target_n(obs.limit_n, int(priv["object.grade_index"]))
            if self.ease_at_s is not None and obs.t_s >= self.ease_at_s - 1e-9:
                target *= self.ease
        else:
            target = min(self.probe_n, self.probe_fraction * float(np.min(obs.limit_n)))
        if self.mode in ("fast", "slow"):
            if force < target:
                return self._close_on_contact(obs, force)
            self.command_m = float(obs.jaw_width_m)
            if not self.touched:
                self.mode, self.held_steps = "touch", 0
                self.probe_t_s, self.probe_force_n, self.probe_width_m = float(obs.t_s), force, self.command_m
                return Action(jaw_width_m=self.command_m)
            self.mode, self.stop_t_s, self.stop_touch_n = "servo", float(obs.t_s), force
        return self._servo(force, target)


class TouchThreshold(_OpensAtPhase):
    """Baseline: close at the speed cap until touch reaches a target force, then hold that width."""

    def act(self, obs: Observation) -> Action:
        done = self._open_or_hold(obs)
        if done is not None:
            return done
        return Action(jaw_width_m=0.0)
