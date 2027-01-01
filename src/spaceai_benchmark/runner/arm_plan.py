"""Scripted arm plan: the pose of tool0 over time, and the phase name at each time.

The runner reads only tool0 poses; joint angles are for rendering and are not simulated.
In the benchmark the plan is solved once per start state and frozen with its hash.
Development runs build a short plan from segments, each holding or moving tool0 by a world offset with a smoothstep profile.
"""

from dataclasses import dataclass

import numpy as np

from .. import signature
from . import gripper


@dataclass(frozen=True)
class Segment:
    """One phase of the plan: its name, its length and the tool0 offset from the grasp pose at its end [m, world]."""

    phase: str
    duration_s: float
    end_offset_m: tuple


def smoothstep(u):
    """Zero velocity at both ends of a segment, so the arm does not jerk at a waypoint."""
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


class ArmPlan:
    """tool0 pose as a function of time, built from a grasp pose and a list of segments."""

    def __init__(self, name, grasp_p, grasp_q, segments, policy_start_phase, start_offset_m=(0.0, 0.0, 0.0),
                 start_yaw_rad=0.0):
        self.name = name
        self.grasp_p = np.asarray(grasp_p, dtype=float)
        self.grasp_q = np.asarray(grasp_q, dtype=float)
        self.segments = tuple(segments)
        # Where tool0 starts, as an offset from the grasp pose (zero for the plans that start at the grasp pose).
        self.start_offset_m = tuple(float(v) for v in start_offset_m)
        self.start_yaw_rad = float(start_yaw_rad)
        self.policy_start_phase = policy_start_phase
        self.t_end = np.cumsum([s.duration_s for s in self.segments])
        names = [s.phase for s in self.segments]
        if policy_start_phase not in names:
            raise ValueError(f"policy start phase {policy_start_phase!r} is not in the plan {names}")
        i = names.index(policy_start_phase)
        self.policy_start_s = float(self.t_end[i - 1]) if i > 0 else 0.0

    @property
    def duration_s(self):
        return float(self.t_end[-1])

    def _index(self, t):
        i = int(np.searchsorted(self.t_end, t, side="right"))
        return min(i, len(self.segments) - 1)

    def phase_at(self, t):
        return self.segments[self._index(t)].phase

    def phase_start_s(self, phase):
        """Start time [s] of the first segment named `phase`."""
        names = [s.phase for s in self.segments]
        i = names.index(phase)
        return float(self.t_end[i - 1]) if i > 0 else 0.0

    def tool0_at(self, t):
        """World position and quaternion (x, y, z, w) of tool0 at time `t` [s]."""
        i = self._index(t)
        t0 = float(self.t_end[i - 1]) if i > 0 else 0.0
        start = np.asarray(self.segments[i - 1].end_offset_m if i > 0 else self.start_offset_m, dtype=float)
        end = np.asarray(self.segments[i].end_offset_m, dtype=float)
        u = smoothstep((t - t0) / self.segments[i].duration_s)
        q = self.grasp_q.copy()
        if self.start_yaw_rad and i < 2:
            yaw = self.start_yaw_rad * (1.0 if i == 0 else 1.0 - u)
            q = gripper.quat_from_matrix(gripper.rot_z(yaw) @ gripper.matrix_from_quat(q))
        return self.grasp_p + start + u * (end - start), q

    def to_dict(self):
        d = {
            "name": self.name,
            "grasp_p_m": [float(v) for v in self.grasp_p],
            "grasp_q_xyzw": [float(v) for v in self.grasp_q],
            "segments": [
                {"phase": s.phase, "duration_s": float(s.duration_s), "end_offset_m": [float(v) for v in s.end_offset_m]}
                for s in self.segments
            ],
            "profile": "smoothstep",
            "policy_start_phase": self.policy_start_phase,
        }
        # Only a plan that starts away from the grasp pose records it, so the older plans keep their hashes.
        if any(self.start_offset_m):
            d["start_offset_m"] = list(self.start_offset_m)
        if self.start_yaw_rad:
            d["start_yaw_rad"] = self.start_yaw_rad
        return d

    def plan_hash(self):
        """SHA-256 of the plan's canonical form; it goes into the evaluation signature as `arm_plan_hash`."""
        return signature.signature(self.to_dict())


def prototype_plan(grasp_p, grasp_q, wait_s, close_s, lift_s, hold_s, lift_m):
    """A short development episode: wait on the plate with the jaws open, close, lift straight up, hold in the air.

    The object's settle is not part of the plan; it runs before the episode (settled.py).
    """
    up = (0.0, 0.0, float(lift_m))
    segments = [
        Segment("wait", wait_s, (0.0, 0.0, 0.0)),
        Segment("close", close_s, (0.0, 0.0, 0.0)),
        Segment("lift", lift_s, up),
        Segment("hold", hold_s, up),
    ]
    return ArmPlan("proto_close_lift_hold", grasp_p, grasp_q, segments, policy_start_phase="close")


# Frame counts of the v1.0 arm path after the grasp pose (waypoints at 60 fps).
TOUCH_FIRST_FRAMES = {"close": 232, "lift": 90, "hold": 150, "carry": 150, "place": 60, "release": 45, "retreat": 45,
                      "rest": 30}


def touch_first_plan(grasp_p, grasp_q, wait_s, lift_m=0.17, carry_m=0.10, set_down_gap_m=0.001, carry=True, fps=60):
    """The PG-T3 arm path from the grasp pose on: close 232 frames, lift, hold, and optionally carry and set down.

    Frame counts and offsets are those of the scene's waypoints; the search, approach and descend waypoints are left out
    because the arm is not simulated and they end at the grasp pose.
    The carry runs along world y, which is the closing axis here, as the scene declares it along its closing axis (base x).
    With `carry`, the path goes on: carry, set down to `set_down_gap_m` above the grasp height, stand while the policy
    opens (release), retreat up, and stand (rest), the window in which the set-down object is checked.
    """
    f = {k: v / float(fps) for k, v in TOUCH_FIRST_FRAMES.items()}
    up = (0.0, 0.0, float(lift_m))
    segments = [
        Segment("wait", wait_s, (0.0, 0.0, 0.0)),
        Segment("close", f["close"], (0.0, 0.0, 0.0)),
        Segment("lift", f["lift"], up),
        Segment("hold", f["hold"], up),
    ]
    if carry:
        over = (0.0, float(carry_m), float(lift_m))
        down = (0.0, float(carry_m), float(set_down_gap_m))
        segments += [
            Segment("carry", f["carry"], over),
            Segment("place", f["place"], down),
            Segment("release", f["release"], down),
            Segment("retreat", f["retreat"], over),
            Segment("rest", f["rest"], over),
        ]
    name = "touch_first_carry_10cm" if carry else "touch_first_lift_hold"
    return ArmPlan(name, grasp_p, grasp_q, segments, policy_start_phase="close")


# Frame counts of the v1.0 arm path, all 12 waypoints; close is per task.
FULL_PATH_FRAMES = (("search", 30), ("search", 90), ("approach", 30), ("descend", 30), ("close", None), ("lift", 90),
                    ("hold", 150), ("carry", 150), ("place", 60), ("release", 45), ("retreat", 45), ("rest", 30))
CLOSE_FRAMES = {"PG-T2": 120, "PG-T3": 232}


def full_path_plan(grasp_p, grasp_q, task="PG-T2", start_rise_m=0.30, search_rise_m=0.165, approach_m=0.17,
                   lift_m=0.17, carry_m=0.10, set_down_gap_m=0.001, fps=60, start_offset_m=None, start_yaw_rad=0.0):
    """The whole v1.0 episode path, 870 frames (14.50 s) for PG-T2 and 982 (16.37 s) for PG-T3, for timing runs.

    Frame counts and end poses are those of the scene's 12 waypoints. runner/n21.py supplies its row's kinematic start pose S. Older timing runs
    start directly above the grasp pose. The pads are far from the object until the descend, as with any S.
    The carry runs along world y, the runner's closing axis (the scene declares it along its closing axis, base x).
    The policy acts from the close, as in the other runner plans.
    """
    f = float(fps)
    if start_offset_m is None:
        start_offset_m = (0.0, 0.0, start_rise_m)
    ends = {"search": [start_offset_m, (0.0, 0.0, search_rise_m)], "approach": [(0.0, 0.0, approach_m)],
            "descend": [(0.0, 0.0, 0.0)], "close": [(0.0, 0.0, 0.0)], "lift": [(0.0, 0.0, lift_m)],
            "hold": [(0.0, 0.0, lift_m)], "carry": [(0.0, carry_m, lift_m)],
            "place": [(0.0, carry_m, set_down_gap_m)], "release": [(0.0, carry_m, set_down_gap_m)],
            "retreat": [(0.0, carry_m, lift_m)], "rest": [(0.0, carry_m, lift_m)]}
    used = {k: 0 for k in ends}
    segments = []
    for phase, frames in FULL_PATH_FRAMES:
        n = CLOSE_FRAMES[task] if frames is None else frames
        end = ends[phase][min(used[phase], len(ends[phase]) - 1)]
        used[phase] += 1
        segments.append(Segment(phase, n / f, tuple(float(v) for v in end)))
    # The first search waypoint stands at S, so the plan starts there.
    return ArmPlan(f"full_path_{task.lower().replace('-', '')}_carry_10cm", grasp_p, grasp_q, segments,
                   policy_start_phase="close", start_offset_m=start_offset_m, start_yaw_rad=start_yaw_rad)
