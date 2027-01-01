"""The UR7e arm of the frozen arm plan: forward kinematics, closed-form inverse kinematics and the plan's gates.

The arm is not simulated: physics reads tool0 poses, and the joint values only draw the arm.
At freeze time each row's plan is solved once and stored with its hash; evaluation does not solve IK again
(`arm_path.stored_per_row`).

The design names PhysGraspGen's `solve_ik` (Newton's Levenberg-Marquardt IK with random multi-starts). The benchmark
uses the closed-form UR solution instead (Hawkins 2013, "Analytic Inverse Kinematics for the Universal Robots UR-5/UR-10
Arms"): it returns all eight solutions without seeds, so a frozen plan does not depend on a random state, and it needs
numpy only. The rules on top are PhysGraspGen's: elbow-up only (`elbow_up_margin`), every arm link clear of the cell,
and joint limits. The solution is then held continuous along the path (nearest to the previous frame).

Frames. The chain constants are the joint origins of `assets/robots/ur7e_2f140/ur7e_2f140.urdf` (PhysGraspGen main
8cec21ed, SHA-256 in `URDF_SHA256`), so `fk` is the URDF's own chain. They, the joint limits and the joint speed are those
of `config/ur7e/` and `urdf/ur_macro.xacro` in UniversalRobots/Universal_Robots_ROS2_Description (BSD, three clauses),
compared one by one; THIRD_PARTY_NOTICES.md has the commit. The robot base frame is the URDF's
`base_link` (world). The runner's frame is the base frame turned +90 deg about z, with its origin at the nominal pick
point on the plate floor (`runner_from_base`).
"""

import math

import numpy as np

from .. import scene, signature
from . import gripper, robot_meshes

URDF_SHA256 = "42e2f620b85eb029b1a459e471c6f586eb39378aad45d63ad07791d149ba1bbb"

# base_link -> tool0: (child link, xyz, rpy, revolute). The revolute joints turn about their local +z.
CHAIN = (
    ("base_link_inertia", (0.0, 0.0, 0.0), (0.0, 0.0, math.pi), False),
    ("shoulder_link", (0.0, 0.0, 0.1625), (0.0, 0.0, 0.0), True),
    ("upper_arm_link", (0.0, 0.0, 0.0), (1.570796327, 0.0, 0.0), True),
    ("forearm_link", (-0.425, 0.0, 0.0), (0.0, 0.0, 0.0), True),
    ("wrist_1_link", (-0.3922, 0.0, 0.1333), (0.0, 0.0, 0.0), True),
    ("wrist_2_link", (0.0, -0.0997, -2.044881182297852e-11), (1.570796327, 0.0, 0.0), True),
    ("wrist_3_link", (0.0, 0.0996, -2.042830148012698e-11), (1.570796326589793, math.pi, math.pi), True),
    ("flange", (0.0, 0.0, 0.0), (0.0, -math.pi / 2, -math.pi / 2), False),
    ("tool0", (0.0, 0.0, 0.0), (math.pi / 2, 0.0, math.pi / 2), False),
)
JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
# URDF limits; the elbow is limited to half a turn either way (UR's joint_limits.yaml note).
JOINT_LIMITS_RAD = ((-2 * math.pi, 2 * math.pi),) * 2 + ((-math.pi, math.pi),) + ((-2 * math.pi, 2 * math.pi),) * 3
# UR7e joint_limits.yaml: 180 deg/s on every joint.
MAX_JOINT_SPEED_RAD_S = math.pi

# UR7e DH parameters (default_kinematics.yaml; the same numbers as the URDF chain above).
D1, A2, A3, D4, D5, D6 = 0.1625, -0.425, -0.3922, 0.1333, 0.0997, 0.0996
_DH = ((D1, 0.0, math.pi / 2), (0.0, A2, 0.0), (0.0, A3, 0.0), (D4, 0.0, math.pi / 2), (D5, 0.0, -math.pi / 2),
       (D6, 0.0, 0.0))

# PhysGraspGen configs/robots/ur7.toml: the links whose clearance is checked, and the three links of the elbow test.
CLEARANCE_LINKS = ("upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link")
ELBOW_LINKS = ("upper_arm_link", "forearm_link", "wrist_1_link")
# Clearance of every vertex of those links' collision meshes from the cell's boxes [m]. PhysGraspGen checks link
# origins at 0.06 m, the forearm's ~0.045 m radius plus 0.015 m; checking the mesh itself, the margin is the 0.015 m.
CLEARANCE_M = 0.015


def _transform(xyz, rpy):
    t = np.eye(4)
    t[:3, :3] = robot_meshes.rpy_matrix(rpy)
    t[:3, 3] = xyz
    return t


def _rot_z4(a):
    t = np.eye(4)
    t[:3, :3] = gripper.rot_z(a)
    return t


_ORIGINS = tuple(_transform(xyz, rpy) for _, xyz, rpy, _ in CHAIN)


def fk(q):
    """World (base_link) transforms [4x4] of every link of the chain, by name, for joint values `q` [rad]."""
    out, t, j = {}, np.eye(4), 0
    for (name, _, _, revolute), origin in zip(CHAIN, _ORIGINS):
        t = t @ origin
        if revolute:
            t = t @ _rot_z4(q[j])
            j += 1
        out[name] = t
    return out


def _dh(i, theta):
    d, a, alpha = _DH[i]
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def fk_dh(q):
    t = np.eye(4)
    for i in range(6):
        t = t @ _dh(i, q[i])
    return t


# The URDF chain is the DH chain between two fixed frames: tool0 = L . DH(q) . R for every q.
_L = _rot_z4(math.pi)
_R = np.linalg.inv(fk_dh(np.zeros(6))) @ np.linalg.inv(_L) @ fk(np.zeros(6))["tool0"]


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def ik(tool0):
    """Every joint solution [n, 6] (angles in (-pi, pi]) that puts tool0 at the 4x4 world transform `tool0`."""
    t = np.linalg.inv(_L) @ np.asarray(tool0, dtype=float) @ np.linalg.inv(_R)
    p05 = t @ np.array([0.0, 0.0, -D6, 1.0])
    r = math.hypot(p05[0], p05[1])
    if r < abs(D4):
        return np.zeros((0, 6))
    psi, phi = math.atan2(p05[1], p05[0]), math.acos(D4 / r)
    ti = np.linalg.inv(t)
    out = []
    for th1 in (psi + phi + math.pi / 2, psi - phi + math.pi / 2):
        s1, c1 = math.sin(th1), math.cos(th1)
        c5 = (t[0, 3] * s1 - t[1, 3] * c1 - D4) / D6
        if abs(c5) > 1.0 + 1e-9:
            continue
        a5 = math.acos(max(-1.0, min(1.0, c5)))
        for th5 in (a5, -a5):
            s5 = math.sin(th5)
            if abs(s5) < 1e-9:
                th6 = 0.0  # wrist singularity: joints 4 and 6 are on one axis; any split works
            else:
                th6 = math.atan2((-ti[1, 0] * s1 + ti[1, 1] * c1) / s5, (ti[0, 0] * s1 - ti[0, 1] * c1) / s5)
            t14 = np.linalg.inv(_dh(0, th1)) @ t @ np.linalg.inv(_dh(4, th5) @ _dh(5, th6))
            p13 = (t14 @ np.array([0.0, -D4, 0.0, 1.0]))[:3]
            n = float(np.linalg.norm(p13))
            c3 = (n * n - A2 * A2 - A3 * A3) / (2.0 * A2 * A3)
            if abs(c3) > 1.0 + 1e-9:
                continue
            a3 = math.acos(max(-1.0, min(1.0, c3)))
            for th3 in (a3, -a3):
                th2 = -math.atan2(p13[1], -p13[0]) + math.asin(A3 * math.sin(th3) / n)
                t34 = np.linalg.inv(_dh(1, th2) @ _dh(2, th3)) @ t14
                th4 = math.atan2(t34[1, 0], t34[0, 0])
                out.append([_wrap(v) for v in (th1, th2, th3, th4, th5, th6)])
    return np.array(out).reshape(-1, 6)


def pose_error(q, tool0):
    """Position [m] and rotation [rad] error of tool0 at `q` against the 4x4 target."""
    got = fk(q)["tool0"]
    dr = got[:3, :3].T @ np.asarray(tool0)[:3, :3]
    angle = math.acos(max(-1.0, min(1.0, 0.5 * (np.trace(dr) - 1.0))))
    return float(np.linalg.norm(got[:3, 3] - np.asarray(tool0)[:3, 3])), angle


def elbow_up_margin(frames):
    """PhysGraspGen's elbow test: signed height [m] of the elbow above the shoulder-to-wrist line; negative is down."""
    s, e, w = (frames[n][:3, 3] for n in ELBOW_LINKS)
    dx, dy = float(w[0] - s[0]), float(w[1] - s[1])
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return 1.0
    u = (float(e[0] - s[0]) * dx + float(e[1] - s[1]) * dy) / d
    h_e, h_w = float(e[2] - s[2]), float(w[2] - s[2])
    return (d * h_e - h_w * u) / math.hypot(d, h_w)


def cell_boxes():
    """The boxes the arm must clear, in the base frame: the table, the photo box floor and its two panels.

    Design 1-0 `arm_path.ik`: "plan collision of the arm links against the table and the photo box panels".
    The table box reaches the room floor 0.80 m below its top; the mount plate under the robot base is not one of them.
    """
    out = {}
    for f in scene.FIXTURES:
        if f.name not in ("table", "photo_box_floor", "panel_back", "panel_side"):
            continue
        d = dict(f.bounds_m)
        if "top_z" in d:
            d["z"] = (d["top_z"] - 0.80, d["top_z"])
        out[f.name] = (np.array([d["x"][0], d["y"][0], d["z"][0]]), np.array([d["x"][1], d["y"][1], d["z"][1]]))
    return out


def link_clearance(frames, boxes=None):
    """Smallest distance [m] from any vertex of the clearance links' meshes to any cell box (negative inside one)."""
    boxes = boxes or cell_boxes()
    best = math.inf
    for link in CLEARANCE_LINKS:
        v, _ = robot_meshes.load(link)
        t = frames[link]
        w = v @ t[:3, :3].T + t[:3, 3]
        for lo, hi in boxes.values():
            outside = np.maximum(np.maximum(lo - w, w - hi), 0.0)
            dist = np.linalg.norm(outside, axis=1)
            inside = np.all((w > lo) & (w < hi), axis=1)
            if inside.any():
                depth = np.min(np.minimum(w - lo, hi - w), axis=1)
                dist = np.where(inside, -depth, dist)
            best = min(best, float(dist.min()))
    return best


# Runner frame <-> design base frame: runner = Rz(+90 deg) . (base - origin), origin = nominal pick point on the floor.
RUNNER_ORIGIN_IN_BASE_M = (scene.PICK_XY_M[0], scene.PICK_XY_M[1], scene.PLATE.floor_top_z_m)
_RZ90 = gripper.rot_z(math.pi / 2)


def base_from_runner(p, rot):
    """A runner-frame position and rotation matrix in the robot base frame."""
    return _RZ90.T @ np.asarray(p, dtype=float) + np.asarray(RUNNER_ORIGIN_IN_BASE_M), _RZ90.T @ np.asarray(rot)


def runner_from_base_transform():
    """4x4 transform that maps base-frame points to the runner frame (used to draw the arm)."""
    t = np.eye(4)
    t[:3, :3] = _RZ90
    t[:3, 3] = -_RZ90 @ np.asarray(RUNNER_ORIGIN_IN_BASE_M)
    return t


# The arm links the cameras draw (their collision meshes); the gripper is drawn from its own chain.
DRAWN_LINKS = ("base_link_inertia", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
               "wrist_3_link")


def runner_link_poses(q, links=DRAWN_LINKS):
    """Runner-frame poses [len(links), 7] (position, quaternion xyzw) of arm links at joint values `q`."""
    t = runner_from_base_transform()
    frames = fk(q)
    out = []
    for name in links:
        m = t @ frames[name]
        out.append([*m[:3, 3], *gripper.quat_from_matrix(m[:3, :3])])
    return np.array(out)


class PlanNotSolvable(Exception):
    """No elbow-up, collision-free, in-limit joint path follows the arm plan."""


def _in_limits(q):
    return all(lo - 1e-9 <= v <= hi + 1e-9 for v, (lo, hi) in zip(q, JOINT_LIMITS_RAD))


def _nearest(candidate, previous):
    """The 2 pi shifts of `candidate` closest to `previous`, kept inside the joint limits."""
    out = []
    for v, p, (lo, hi) in zip(candidate, previous, JOINT_LIMITS_RAD):
        best = None
        for k in (-2, -1, 0, 1, 2):
            w = v + 2.0 * math.pi * k
            if lo - 1e-9 <= w <= hi + 1e-9 and (best is None or abs(w - p) < abs(best - p)):
                best = w
        out.append(best if best is not None else v)
    return np.array(out)


# First-frame preference among the valid solutions: nearest to UR's usual working posture (elbow up, wrist down),
# with the pan taken from the solution itself. Only the five non-pan joints are compared.
REFERENCE_Q = (0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0)


def _valid(q, target, boxes, pos_tol=1e-6, rot_tol=1e-6):
    frames = fk(q)
    pe, re = pose_error(q, target)
    if pe > pos_tol or re > rot_tol or not _in_limits(q):
        return None
    margin = elbow_up_margin(frames)
    if margin <= 0.0:
        return None
    clear = link_clearance(frames, boxes)
    if clear < CLEARANCE_M:
        return None
    return margin, clear


def solve_plan(plan, fps=60):
    """Joint values per frame [n_frames + 1, 6] for an ArmPlan, with the gate values; raises PlanNotSolvable.

    Frame k is time k / fps; the last frame is the plan's end.
    """
    boxes = cell_boxes()
    n = int(round(plan.duration_s * fps))
    qs, margins, clears = [], [], []
    previous = None
    for k in range(n + 1):
        p, quat = plan.tool0_at(min(k / fps, plan.duration_s))
        pb, rb = base_from_runner(p, gripper.matrix_from_quat(quat))
        target = np.eye(4)
        target[:3, :3], target[:3, 3] = rb, pb
        ranked = []
        for cand in ik(target):
            if previous is None:
                q = _nearest(cand, cand)
                cost = float(np.sum((np.array([_wrap(a - b) for a, b in zip(q[1:], REFERENCE_Q[1:])])) ** 2))
            else:
                q = _nearest(cand, previous)
                cost = float(np.sum((q - previous) ** 2))
            ranked.append((cost, len(ranked), q))
        # The cheapest solution that passes the gates; ties keep the solution order of `ik`.
        best = None
        for cost, _, q in sorted(ranked, key=lambda c: c[:2]):
            gate = _valid(q, target, boxes)
            if gate is not None:
                best = (cost, q, gate)
                break
        if best is None:
            raise PlanNotSolvable(f"frame {k} ({plan.phase_at(k / fps)}): no elbow-up, clear, in-limit solution")
        previous = best[1]
        qs.append(best[1])
        margins.append(best[2][0])
        clears.append(best[2][1])
    q = np.array(qs)
    speed = np.abs(np.diff(q, axis=0)) * fps
    return {
        "q_rad": q,
        "fps": fps,
        "elbow_up_margin_min_m": float(min(margins)),
        "clearance_min_m": float(min(clears)),
        "max_joint_speed_rad_s": float(speed.max()) if len(speed) else 0.0,
        "max_joint_speed_joint": JOINTS[int(np.argmax(speed.max(axis=0)))] if len(speed) else None,
    }


def check_speed(solved):
    """Raise if any joint moves faster than the UR7e's 180 deg/s between two frames."""
    if solved["max_joint_speed_rad_s"] > MAX_JOINT_SPEED_RAD_S:
        raise PlanNotSolvable(f"{solved['max_joint_speed_joint']} at {solved['max_joint_speed_rad_s']:.2f} rad/s, "
                              f"over {MAX_JOINT_SPEED_RAD_S:.2f}")


def frozen_record(plan, solved):
    """The stored arm plan of one row: tool0 per frame (physics), joint values (drawing), hashes."""
    rec = {
        "arm_plan_hash": plan.plan_hash(),
        "plan": plan.to_dict(),
        "fps": solved["fps"],
        "joints": list(JOINTS),
        "q_rad": [[round(float(v), 9) for v in row] for row in solved["q_rad"]],
        "ik": "closed-form UR (Hawkins 2013), elbow-up, nearest to the previous frame",
        "urdf_sha256": URDF_SHA256,
        "mesh_sha256": dict(sorted(robot_meshes.MESH_SHA256.items())),
        "clearance_m": CLEARANCE_M,
        # Rounded like the joints, so that the file's bytes do not depend on the machine's last bits.
        "gates": {**{k: round(float(solved[k]), 9) for k in ("elbow_up_margin_min_m", "clearance_min_m",
                                                             "max_joint_speed_rad_s")},
                  "max_joint_speed_joint": solved["max_joint_speed_joint"]},
    }
    rec["arm_plan_sha256"] = signature.signature({k: v for k, v in rec.items() if k != "gates"})
    return rec
