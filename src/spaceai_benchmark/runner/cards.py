"""Object cards: material and contact values of one object, and its tet mesh.

A card is the TOML file of one object (`data/cards/`; those of the three tofu grades are in `frozen/cards/`).
The runner takes E, nu, density, k_damp, the particle radius and mu from the card.
Contact stiffness, damping and gap come from the protocol, not from the card's [grasp] table (one setting for every object).
"""

import hashlib
import math
from pathlib import Path

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from .. import signature

# What is compared to tell cards apart: all that load_card reads for the simulation, and the force limit a card states. No run and no score takes the
# limit from the card (the limits file has it), but a reader may. The other fields are not compared (docs/eval_protocol.md, section 3).
VALUES = ("name", "E_pa", "nu", "density_kg_m3", "k_damp", "particle_radius_m", "mu", "rot_quat_xyzw", "mesh_sha256", "flim_n")
# Rows, records, seats and demonstrations name a card by the sha256 of its file. Words in these files may change
# without a change of their name: {signature of its VALUES: the sha256 that names it}. A card that differs in one of them is not
# found here and has the sha256 of its own file (docs/eval_protocol.md, section 3).
NAMED_BEFORE = {
    "97723feb90f4b122aa5d667512d2e81a3f9e20f77cb35b4adaf4a229ac43fc6d": "398a544a63668a4a9d43cc3fc4549e68a6c84a2d89fb3d91f89354929ba3cb2c",    # tofu
    "9e72aef85e774dc8c8d85837d3e24341364a0a319ec925212ad0fe3140e3e116": "e88a95b20635c2ebd912ba777cfbd0c656cfec648fea146ce604b3742bac9936",    # tofu_g1
    "9a2126cd8de55936e3008f68e051eb63c3541e8dea18d36073922ef0d1b1ffb4": "c35fb01ceadf4de4f4871833b809e7a2952dfc4ff687c6ac07a41c61437ab05c",    # tofu_g2
    "13e0bede1fe8efbfdd146005d3d92b0ea04af7bfe1ba1367c6eb5e6a517c21d8": "7b5b101e8630ce2ad26e3ba4327b6f0a7d886affcc141a28c223def0477dc173",    # tofu_g3
}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lame(E, nu):
    """Lame parameters (k_mu, k_lambda) [Pa] from Young's modulus and Poisson's ratio, as the cards convert them."""
    return E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


def _number(path, key, value) -> float:
    """`value` as a float; the error of one that is no finite number names the file and the key."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"{path.name}: {key} is {value!r}, not a finite number")
    return number


def load_card(path):
    """Read the values the runner needs from a card file, with the SHA-256 that names the card (NAMED_BEFORE)."""
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    mat, contact, grasp, geom = raw["material"], raw["contact"], raw["grasp"], raw["geometry"]
    e_pa, nu, density, k_damp = (_number(path, f"[material].{key}", mat[key]) for key in ("E", "nu", "density", "k_damp"))
    if not 0.0 < nu < 0.5:
        raise ValueError(f"{path.name}: nu must be in (0, 0.5) for VBD")
    # The mesh hash lives in [calibration] on fitted cards and in [provisional] on literature cards.
    mesh_sha = None
    for table in ("calibration", "provisional"):
        if table in raw and "mesh_sha256" in raw[table]:
            mesh_sha = raw[table]["mesh_sha256"]
    flim_n = raw.get("force_limit", {}).get("flim_n")
    card = {
        "name": raw["name"],
        "file": path.name,
        "sha256": file_sha256(path),
        "E_pa": e_pa,
        "nu": nu,
        "density_kg_m3": density,
        "k_damp": k_damp,
        "regime": mat.get("regime", ""),
        "provenance": mat.get("provenance", ""),
        "particle_radius_m": _number(path, "[contact].particle_radius", contact["particle_radius"]),
        "mu": _number(path, "[grasp].soft_contact_mu", grasp["soft_contact_mu"]),
        "rot_quat_xyzw": [_number(path, "[geometry].rot_quat", v) for v in geom.get("rot_quat", (0.0, 0.0, 0.0, 1.0))],
        "mesh_sha256": mesh_sha,
        "flim_n": None if flim_n is None else _number(path, "[force_limit].flim_n", flim_n),
        "status": raw.get("provisional", raw.get("calibration", {})).get("status", ""),
    }
    return {**card, "sha256": NAMED_BEFORE.get(signature.signature({k: card[k] for k in VALUES}), card["sha256"])}


class MeshMismatch(Exception):
    """The tet mesh is not the one the card was made with."""


def load_mesh(path, expected_sha256):
    """Vertices [n, 3] and tet indices [m * 4] of a tet mesh npz, after checking it against the card's hash."""
    got = file_sha256(path)
    if expected_sha256 is not None and got != expected_sha256:
        raise MeshMismatch(f"{Path(path).name}: SHA-256 {got[:12]} is not the card's {expected_sha256[:12]}")
    data = np.load(path)
    verts = np.asarray(data["vertices"], dtype=np.float32)
    tets = np.asarray(data["tet_indices"], dtype=np.int32).reshape(-1)
    if tets.size % 4:
        raise ValueError(f"{Path(path).name}: tet index count {tets.size} is not a multiple of 4")
    return verts, tets, got


def rest_mesh_sha256(vertices, tets):
    """SHA-256 of the rest mesh as the runner hands it to the engine: float32 vertices, then int32 tets, little-endian.

    It changes with anything that changes the simulated shape (the file, or a per-row axis scale applied to it),
    so it is the mesh entry of the evaluation signature and of the settled-state key.
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(vertices, dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(np.asarray(tets).reshape(-1, 4), dtype="<i4").tobytes())
    return h.hexdigest()
