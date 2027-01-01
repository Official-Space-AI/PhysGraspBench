"""Collision meshes of the UR7e arm and the Robotiq 2F-140, for the arm plan's clearance check and for drawing.

The STL files are the BSD-licensed collision meshes that the URDF `assets/robots/ur7e_2f140/ur7e_2f140.urdf` points to
(UR7e uses the UR5e meshes), copied with their licence files from PhysGraspGen main 3d93036a, so the benchmark does not
depend on that repository. `MESH_SHA256` pins each file; `load` refuses a file that changed.
Each link's mesh origin (xyz, rpy) is the URDF's `<collision><origin>` of that link.

The files are, byte for byte, those of two public repositories, UniversalRobots/Universal_Robots_ROS2_Description and
ros-industrial/robotiq, and the mesh origins are theirs too: `config/ur7e/visual_parameters.yaml` of the first, which is the same
as that of the UR5e, and zero in the second. THIRD_PARTY_NOTICES.md has the commits and the licences.
"""

import functools
import hashlib
import math
import struct
from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "robot"

# link name -> (file, xyz, rpy) from the URDF collision elements.
LINK_MESHES = {
    "base_link_inertia": ("ur5e/base.stl", (0.0, 0.0, 0.0), (0.0, 0.0, math.pi)),
    "shoulder_link": ("ur5e/shoulder.stl", (0.0, 0.0, 0.0), (0.0, 0.0, math.pi)),
    "upper_arm_link": ("ur5e/upperarm.stl", (0.0, 0.0, 0.138), (math.pi / 2, 0.0, -math.pi / 2)),
    "forearm_link": ("ur5e/forearm.stl", (0.0, 0.0, 0.007), (math.pi / 2, 0.0, -math.pi / 2)),
    "wrist_1_link": ("ur5e/wrist1.stl", (0.0, 0.0, -0.127), (math.pi / 2, 0.0, 0.0)),
    "wrist_2_link": ("ur5e/wrist2.stl", (0.0, 0.0, -0.0997), (0.0, 0.0, 0.0)),
    "wrist_3_link": ("ur5e/wrist3.stl", (0.0, -0.0005, -0.0989), (math.pi / 2, 0.0, 0.0)),
    "robotiq_arg2f_base_link": ("robotiq_2f140/robotiq_arg2f_base_link.stl", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "outer_knuckle": ("robotiq_2f140/robotiq_arg2f_140_outer_knuckle.stl", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "outer_finger": ("robotiq_2f140/robotiq_arg2f_140_outer_finger.stl", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "inner_knuckle": ("robotiq_2f140/robotiq_arg2f_140_inner_knuckle.stl", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "inner_finger": ("robotiq_2f140/robotiq_arg2f_140_inner_finger.stl", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
}

MESH_SHA256 = {
    "ur5e/base.stl": "9a145e0d46f2130afdf2a2e8825a00a929870c4c3d6d8e4d1adc5f04db3aac1b",
    "ur5e/shoulder.stl": "ceb92532177daa77682f5fbd628e01c2137d168f949a7a706ce1dabe9f002387",
    "ur5e/upperarm.stl": "ee893044caf00075cb55b4cf666d1f1311c7979786212a501009f33bee945209",
    "ur5e/forearm.stl": "2e7423cab807c34160ec4f770daee5e747d70e777eb01b7beeace2b8c5751816",
    "ur5e/wrist1.stl": "f8c9f9337b6fd98c75f052e96de10e14a107ddb6874ba6b904e546f8a4e4f43a",
    "ur5e/wrist2.stl": "2964a63f60ce3e3cf3ad55bcf190d7876d50e373cb64b70a57cea5885eaf3c86",
    "ur5e/wrist3.stl": "83b3666b4ae2badd54af0d2c25a921682ecbc29e849eec646c3ed55fb74c78a3",
    "robotiq_2f140/robotiq_arg2f_base_link.stl": "111e37f13a664989dd54226f80f521b32ea0b71c975282a16696b14be7cc9249",
    "robotiq_2f140/robotiq_arg2f_140_outer_knuckle.stl": "37c1779f71fb5504a5898048a36f9f4bfce0f5e7039ff1dce53808b95c229777",
    "robotiq_2f140/robotiq_arg2f_140_outer_finger.stl": "bd7da1b31b73f1aa1d61b26a582cea10f16f17396d54b8937890fa51547d26b0",
    "robotiq_2f140/robotiq_arg2f_140_inner_knuckle.stl": "d341d986aa8aca7262565c039c04fb6b4c0f2f5c93443519eb7ca9bfc67ba17c",
    "robotiq_2f140/robotiq_arg2f_140_inner_finger.stl": "043901d9c22b38d09b30d11326108ab3ef1445b4bd655ef313f94199f25f57ed",
}


class MeshChanged(Exception):
    """A robot mesh file is not the one the benchmark pinned."""


def rpy_matrix(rpy):
    """URDF fixed-axis roll, pitch, yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def read_stl(data: bytes):
    """Vertices [n, 3] and triangles [m, 3] of a binary STL, with duplicate corners merged."""
    if data[:5] == b"solid" and b"facet" in data[:400]:
        raise ValueError("ASCII STL is not used by the pinned meshes")
    (n,) = struct.unpack_from("<I", data, 80)
    if len(data) != 84 + 50 * n:
        raise ValueError(f"binary STL size {len(data)} does not match {n} triangles")
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    corners = rec["v"].reshape(-1, 3).astype(np.float64)
    verts, inverse = np.unique(corners, axis=0, return_inverse=True)
    return verts, inverse.reshape(-1, 3).astype(np.int32)


def file_sha256(rel):
    return hashlib.sha256((DIRECTORY / rel).read_bytes()).hexdigest()


@functools.lru_cache(maxsize=None)
def load(link):
    """Vertices (in the link frame, after the URDF collision origin) and triangles of one link's mesh."""
    rel, xyz, rpy = LINK_MESHES[link]
    data = (DIRECTORY / rel).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != MESH_SHA256[rel]:
        raise MeshChanged(f"{rel}: SHA-256 {got[:12]} is not the pinned {MESH_SHA256[rel][:12]}")
    verts, tris = read_stl(data)
    verts = verts @ rpy_matrix(rpy).T + np.asarray(xyz)
    return verts, tris
