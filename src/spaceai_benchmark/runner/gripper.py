"""Kinematic model of the Robotiq 2F-140 pads, taken from the URDF joint chain.

The pads are posed, not simulated: tool0 pose from the arm plan, finger angle from the jaw width, pad pose from the chain.
The numbers are the joint origins of `assets/robots/ur7e_2f140/ur7e_2f140.urdf` (PhysGraspGen main, generated from BSD sources).
They are copied here so the runner does not depend on that repository; `URDF_SHA256` names the file they came from.
They and the size of the pads are those of `robotiq_2f_140_gripper_visualization/urdf/robotiq_arg2f_140_model_macro.xacro` in
ros-industrial/robotiq (BSD, two clauses), compared one by one; THIRD_PARTY_NOTICES.md has the commit.
The gripper base frame is tool0 (joint `ur7e_tool0_to_gripper` is the identity), and +z of tool0 is the approach axis.
"""

import functools
import hashlib
import json
import math

import numpy as np

# The URDF file the constants below were read from (PhysGraspGen 8cec21ed).
URDF_PATH = "assets/robots/ur7e_2f140/ur7e_2f140.urdf"

# Left finger chain, gripper base frame.
# finger_joint: origin xyz, roll; axis -x; limits 0 (open) to 0.7 rad (closed).
FINGER_JOINT_XYZ = (0.0, -0.030601, 0.054905)
FINGER_JOINT_ROLL = 2.2957963267948966
FINGER_JOINT_LIMITS_RAD = (0.0, 0.7)
# left_outer_finger_joint (fixed), in the outer knuckle frame.
OUTER_FINGER_XYZ = (0.0, 0.01821998610742, 0.0260018192872234)
# left_inner_finger_joint: origin xyz, roll; axis +x; mimic of finger_joint with multiplier 1.
INNER_FINGER_JOINT_XYZ = (0.0, 0.0817554015893473, -0.0282203446692936)
INNER_FINGER_JOINT_ROLL = -0.725
# left_inner_finger_pad_joint (fixed), in the inner finger frame.
PAD_XYZ = (0.0, 0.0457554015893473, -0.0272203446692936)
# left_inner_knuckle_joint: origin xyz, roll in the gripper base frame; axis +x; mimic of finger_joint with multiplier -1.
INNER_KNUCKLE_XYZ = (0.0, -0.0127, 0.06142)
INNER_KNUCKLE_ROLL = 2.2957963267948966
# The links other than the pads, in the order the runner adds them as kinematic bodies (C-4). Their collision meshes
# have identity origins in the URDF; the gripper base link is fixed at tool0.
FINGER_LINKS = ("robotiq_arg2f_base_link", "left_outer_knuckle", "left_outer_finger", "left_inner_knuckle",
                "left_inner_finger", "right_outer_knuckle", "right_outer_finger", "right_inner_knuckle",
                "right_inner_finger")
# Collision box of left/right_inner_finger_pad, full extents along the pad's local x, y, z.
# Local x is across the jaw (30 mm), local y is along the approach (70 mm), local z is the pad thickness (7.5 mm).
PAD_BOX_SIZE_M = (0.030, 0.070, 0.0075)
# The right chain is the left one turned by pi about z (right_outer_knuckle_joint rpy 2.2958 0 pi, axis +x, mimic -1).

# Pad-local quantities that the force fields need: the inner-face centre, its normal and the approach axis.
# Local -z points from each pad toward the other one, so the inner face centre is at -z by half the thickness
# and the inner face normal, the jaw's closing axis, is local -z.
FACE_OFFSET_LOCAL = (0.0, 0.0, -0.5 * PAD_BOX_SIZE_M[2])
FACE_NORMAL_LOCAL = (0.0, 0.0, -1.0)
APPROACH_AXIS_LOCAL = (0.0, 1.0, 0.0)
WIDTH_AXIS_LOCAL = (1.0, 0.0, 0.0)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_from_matrix(r):
    """Unit quaternion (x, y, z, w), Warp's layout, of a rotation matrix."""
    r = np.asarray(r, dtype=float)
    tr = np.trace(r)
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def matrix_from_quat(q):
    """Rotation matrix of a unit quaternion (x, y, z, w)."""
    x, y, z, w = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pad_poses_local(theta):
    """Pad centre positions and rotations in the tool0 frame, for finger angle `theta` [rad].

    Returns (p_left, R_left, p_right, R_right).
    The inner finger turns back by the same angle the knuckle turns, so the pads keep their orientation (parallel jaw).
    """
    arm = np.asarray(OUTER_FINGER_XYZ) + np.asarray(INNER_FINGER_JOINT_XYZ)
    r_knuckle = rot_x(FINGER_JOINT_ROLL - theta)
    r_pad = r_knuckle @ rot_x(INNER_FINGER_JOINT_ROLL + theta)
    p_left = np.asarray(FINGER_JOINT_XYZ) + r_knuckle @ (arm + rot_x(INNER_FINGER_JOINT_ROLL + theta) @ np.asarray(PAD_XYZ))
    flip = rot_z(math.pi)
    origin_right = np.array([FINGER_JOINT_XYZ[0], -FINGER_JOINT_XYZ[1], FINGER_JOINT_XYZ[2]])
    p_right = origin_right + flip @ (p_left - np.asarray(FINGER_JOINT_XYZ))
    return p_left, r_pad, p_right, flip @ r_pad


@functools.lru_cache(maxsize=4096)
def link_poses_local(theta):
    """Frames of the FINGER_LINKS in tool0 at finger angle `theta`: name -> (position, rotation matrix).

    Left chain: outer knuckle and inner knuckle turn by -theta about their +x from the base (finger_joint has axis -x,
    the inner knuckle mimics it with multiplier -1), the outer finger is fixed to the outer knuckle, and the inner
    finger turns back by +theta. The right chain is the left one turned by pi about z.
    """
    r_outer = rot_x(FINGER_JOINT_ROLL - theta)
    p_outer = np.asarray(FINGER_JOINT_XYZ, dtype=float)
    p_outer_finger = p_outer + r_outer @ np.asarray(OUTER_FINGER_XYZ)
    p_inner_finger = p_outer_finger + r_outer @ np.asarray(INNER_FINGER_JOINT_XYZ)
    r_inner_finger = r_outer @ rot_x(INNER_FINGER_JOINT_ROLL + theta)
    left = {"outer_knuckle": (p_outer, r_outer), "outer_finger": (p_outer_finger, r_outer),
            "inner_knuckle": (np.asarray(INNER_KNUCKLE_XYZ, dtype=float), rot_x(INNER_KNUCKLE_ROLL - theta)),
            "inner_finger": (p_inner_finger, r_inner_finger)}
    flip = rot_z(math.pi)
    out = {"robotiq_arg2f_base_link": (np.zeros(3), np.eye(3))}
    for side in ("left", "right"):
        for name, (p, r) in left.items():
            out[f"{side}_{name}"] = (p, r) if side == "left" else (flip @ p, flip @ r)
    return {name: out[name] for name in FINGER_LINKS}


def width_from_theta(theta):
    """Distance between the two pad inner faces [m] at finger angle `theta`."""
    p_l, r_l, p_r, r_r = pad_poses_local(theta)
    face_l = p_l + r_l @ np.asarray(FACE_OFFSET_LOCAL)
    face_r = p_r + r_r @ np.asarray(FACE_OFFSET_LOCAL)
    return float(face_r[1] - face_l[1])


WIDTH_OPEN_M = width_from_theta(FINGER_JOINT_LIMITS_RAD[0])
WIDTH_CLOSED_M = width_from_theta(FINGER_JOINT_LIMITS_RAD[1])


@functools.lru_cache(maxsize=4096)
def theta_from_width(width_m):
    """Finger angle [rad] that puts the pad inner faces `width_m` apart, by bisection on the monotone chain.

    Cached, because the width repeats every substep while the jaw holds a command.
    """
    lo, hi = FINGER_JOINT_LIMITS_RAD
    w = min(max(float(width_m), WIDTH_CLOSED_M), WIDTH_OPEN_M)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if width_from_theta(mid) > w:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pad_world_poses(tool0_p, tool0_q, width_m):
    """World poses (p, q xyzw) of the left and right pad bodies, for a tool0 pose and a jaw width."""
    theta = theta_from_width(width_m)
    p_l, r_l, p_r, r_r = pad_poses_local(theta)
    r_t = matrix_from_quat(tool0_q)
    p_t = np.asarray(tool0_p, dtype=float)
    out = []
    for p, r in ((p_l, r_l), (p_r, r_r)):
        out.append((p_t + r_t @ p, quat_from_matrix(r_t @ r)))
    return out


def link_world_poses(tool0_p, tool0_q, width_m):
    """World poses (p, q xyzw) of the FINGER_LINKS, in that order, for a tool0 pose and a jaw width."""
    local = link_poses_local(theta_from_width(width_m))
    r_t = matrix_from_quat(tool0_q)
    p_t = np.asarray(tool0_p, dtype=float)
    return [(p_t + r_t @ local[n][0], quat_from_matrix(r_t @ local[n][1])) for n in FINGER_LINKS]


def kinematic_world_poses(tool0_p, tool0_q, width_m):
    """The two pads, then the FINGER_LINKS: every kinematic body of the gripper, in the runner's body order."""
    return pad_world_poses(tool0_p, tool0_q, width_m) + link_world_poses(tool0_p, tool0_q, width_m)


def _quats_from_matrices(r):
    """`quat_from_matrix` of rotation matrices [..., 3, 3]. Of the two signs a tie always gives the same one."""
    (a, b, c), m = np.moveaxis(np.diagonal(r, axis1=-2, axis2=-1), -1, 0), np.moveaxis(r, (-2, -1), (0, 1))
    xy, xz, yz = m[0, 1] + m[1, 0], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1]
    wx, wy, wz = m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]
    # Each row is the quaternion times a positive number, if the row's own entry on the diagonal is not small.
    rows = np.array([[1 + a - b - c, xy, xz, wx], [xy, 1 + b - a - c, yz, wy], [xz, yz, 1 + c - a - b, wz],
                     [wx, wy, wz, 1 + a + b + c]])
    row = np.where(a + b + c > 0.0, 3, np.where((a > b) & (a > c), 0, np.where(b > c - 1e-12, 1, 2)))
    q = np.moveaxis(np.take_along_axis(rows, row[None, None], axis=0)[0], 0, -1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def kinematic_path(tool0_p, tool0_q, widths):
    """`kinematic_world_poses` for tool0 poses [n, 3], [n, 4] and widths [n], as an array [n, bodies, 7]. A policy's widths are
    new at every substep, and with a bisection for each the gripper of a row costs more host time than its physics in a
    bundle (together.py); here the finger angle is in closed form."""
    x, y, z, w = np.asarray(tool0_q, dtype=float).T
    r_t = np.moveaxis(np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]), -1, 0)

    def turned(a):
        o, i, cos, sin = np.zeros_like(a), np.ones_like(a), np.cos(a), np.sin(a)
        return np.moveaxis(np.array([[i, o, o], [o, cos, -sin], [o, sin, cos]]), -1, 0)

    joint, outer, inner = (np.asarray(v, dtype=float) for v in (FINGER_JOINT_XYZ, OUTER_FINGER_XYZ, INNER_FINGER_JOINT_XYZ))
    # The pad keeps its orientation, so its inner face stands at y = face_y + arm cos(knuckle + phase), and the jaw is open twice that.
    r_pad = rot_x(FINGER_JOINT_ROLL + INNER_FINGER_JOINT_ROLL)
    face_y = joint[1] + (r_pad @ np.add(PAD_XYZ, FACE_OFFSET_LOCAL))[1]
    _, ay, az = outer + inner
    half = 0.5 * np.clip(np.asarray(widths, dtype=float), WIDTH_CLOSED_M, WIDTH_OPEN_M)
    knuckle = np.arccos((-half - face_y) / math.hypot(ay, az)) - math.atan2(az, ay)
    r_outer, r_fixed = turned(knuckle), np.broadcast_to(r_pad, (len(half), 3, 3))
    p_finger = joint + r_outer @ outer
    p_inner = p_finger + r_outer @ inner
    left = [(p_inner + r_pad @ np.asarray(PAD_XYZ), r_fixed), (joint, r_outer), (p_finger, r_outer),
            (np.asarray(INNER_KNUCKLE_XYZ), turned(knuckle + INNER_KNUCKLE_ROLL - FINGER_JOINT_ROLL)), (p_inner, r_fixed)]
    flip = np.array([-1.0, -1.0, 1.0])      # the right side is the left one turned by pi about z
    right = [(p * flip, flip[:, None] * r) for p, r in left]
    frames = [left[0], right[0], (np.zeros(3), np.broadcast_to(np.eye(3), r_outer.shape)), *left[1:], *right[1:]]
    p = np.stack([np.broadcast_to(p, p_inner.shape) for p, _ in frames], axis=1)
    r = np.stack([r for _, r in frames], axis=1)
    return np.concatenate([np.asarray(tool0_p, dtype=float)[:, None] + p @ np.swapaxes(r_t, 1, 2),
                           _quats_from_matrices(r_t[:, None] @ r)], axis=2)


def pad_reach_below_tool0(width_m):
    """Distance [m] along the approach axis from tool0 to the pad's far end, at jaw width `width_m`."""
    p_l, _, _, _ = pad_poses_local(theta_from_width(width_m))
    return float(p_l[2] + 0.5 * PAD_BOX_SIZE_M[1])


def constants_record():
    """Every constant of this model, as stored in a run record and hashed into the evaluation signature."""
    rec = {
        "urdf_path": URDF_PATH,
        "finger_joint_xyz": FINGER_JOINT_XYZ,
        "finger_joint_roll": FINGER_JOINT_ROLL,
        "finger_joint_limits_rad": FINGER_JOINT_LIMITS_RAD,
        "outer_finger_xyz": OUTER_FINGER_XYZ,
        "inner_finger_joint_xyz": INNER_FINGER_JOINT_XYZ,
        "inner_finger_joint_roll": INNER_FINGER_JOINT_ROLL,
        "pad_xyz": PAD_XYZ,
        "pad_box_size_m": PAD_BOX_SIZE_M,
        "inner_knuckle_xyz": INNER_KNUCKLE_XYZ,
        "inner_knuckle_roll": INNER_KNUCKLE_ROLL,
        "finger_links": FINGER_LINKS,
    }
    rec["sha256"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
    return rec


# How the jaws follow a command given every policy step: evenly, so a slow close has no force peak at each step.
JAW_MOTION = "evenly until the next command"

# The motions a run can ask for, with the rule run.json records as control.hold. "even" is the protocol's
# (protocol.JAW_MOTION); "cap" is for comparisons only.
JAW_MOTIONS = {"even": JAW_MOTION, "cap": "last command until the next policy step"}


class JawRateLimiter:
    """The jaw width moves toward its command no faster than a set speed, one substep at a time."""

    def __init__(self, width_m, speed_cap_m_per_s, dt_s):
        self.width_m = float(width_m)
        self.max_step_m = float(speed_cap_m_per_s) * float(dt_s)

    def step(self, command_m, left=1, stop_m=math.inf):
        """Advance one substep toward `command_m`; return the new width and whether the cap bound.

        With `left` substeps to go until the next command the way is shared out evenly over them. Jaws wider than
        `stop_m` come back to it as fast as they can."""
        delta = min(float(command_m), float(stop_m)) - self.width_m
        most = min(self.max_step_m, max(abs(delta) / left, self.width_m - stop_m))
        limited = abs(delta) > self.max_step_m * left
        self.width_m += max(-most, min(most, delta))
        return self.width_m, limited


def clip_command(width_m):
    """Clip a jaw-width command to the stroke of the modelled gripper; return the width and whether it was clipped."""
    lo, hi = max(0.0, WIDTH_CLOSED_M), WIDTH_OPEN_M
    w = min(max(float(width_m), lo), hi)
    return w, w != float(width_m)
