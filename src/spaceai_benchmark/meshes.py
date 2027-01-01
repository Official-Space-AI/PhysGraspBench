"""Registered object meshes and the rest mesh of a start-state row.

Every object of the benchmark is one registered tet mesh: an .npz file in data/meshes and a JSON manifest beside it.
The manifest pins the file's SHA-256 and states the mesh's size, what it was made from, and its rights.
A start-state row does not get a mesh file of its own.
It names a registered mesh and an axis scale, and its rest mesh is the registered mesh scaled along the mesh's own axes.
Scaling moves vertices only, so every row of an object has the same tets and the same simulation cost.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .frozen import file_sha256

AXES = ("x", "y", "z")
DATA_DIR = Path(__file__).parent / "data" / "meshes"

# Relative tolerance of the volume and extent checks on a float32 rest mesh.
# Each coordinate is rounded to float32 (relative 2**-24), and a volume is a sum of products of three coordinate differences.
# Its relative error is therefore a few times 2**-24; 16 times leaves room and is still 1,000 times below a 0.1 % scale step.
REL_TOL = 16 * 2.0**-24


class MeshChanged(Exception):
    """A mesh file or its manifest is not the registered one."""


class RestMeshError(Exception):
    """A rest mesh fails a check: wrong size, an inverted tet, or a volume or extent that does not follow the scale."""


@dataclass(frozen=True, eq=False)
class MeshAsset:
    """One registered tet mesh, checked against its manifest."""

    id: str
    path: Path
    sha256: str
    vertices: np.ndarray  # [n, 3] float32, metres, in the mesh frame
    tets: np.ndarray  # [m, 4] int32 vertex indices
    closing_axis: str  # mesh axis the gripper pads close along in the benchmark placement
    manifest: dict

    @property
    def extent_m(self) -> np.ndarray:
        return extent(self.vertices)

    @property
    def volume_m3(self) -> float:
        return float(tet_volumes(self.vertices, self.tets).sum())


def tet_volumes(vertices, tets) -> np.ndarray:
    """Signed volume of each tet [m3], in float64; positive for the orientation of the registered meshes."""
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
    a, b, c, d = (v[t[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0


def extent(vertices) -> np.ndarray:
    """Size of the axis-aligned bounding box [m] along x, y and z of the mesh frame."""
    v = np.asarray(vertices, dtype=np.float64)
    return v.max(axis=0) - v.min(axis=0)


def scale_tuple(axis_scale) -> tuple:
    """Axis scale as (sx, sy, sz), from {"x": sx, "y": sy, "z": sz} or a sequence of three numbers."""
    if isinstance(axis_scale, dict):
        if set(axis_scale) != set(AXES):
            raise ValueError(f"axis scale needs exactly the keys x, y, z, got {sorted(axis_scale)}")
        s = tuple(float(axis_scale[a]) for a in AXES)
    else:
        s = tuple(float(v) for v in axis_scale)
        if len(s) != 3:
            raise ValueError(f"axis scale needs three values, got {len(s)}")
    for a, v in zip(AXES, s):
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"axis scale {a} must be a positive finite number, got {v}")
    return s


def registered(directory=DATA_DIR) -> list:
    """Ids of the registered meshes in `directory`."""
    return sorted(p.stem for p in Path(directory).glob("*.json"))


def manifest(asset_id: str, directory=DATA_DIR) -> dict:
    """The manifest of a registered mesh, read without opening or checking its file."""
    return json.loads((Path(directory) / f"{asset_id}.json").read_text(encoding="utf-8"))


def load(asset_id: str, directory=DATA_DIR) -> MeshAsset:
    """Read a registered mesh after checking its file hash, sizes, extent and volume against the manifest."""
    directory = Path(directory)
    manifest = json.loads((directory / f"{asset_id}.json").read_text(encoding="utf-8"))
    if manifest["id"] != asset_id:
        raise MeshChanged(f"{asset_id}.json names the mesh {manifest['id']}")
    path = directory / manifest["file"]
    got = file_sha256(path)
    if got != manifest["sha256"]:
        raise MeshChanged(f"{path.name}: SHA-256 {got[:12]} is not the registered {manifest['sha256'][:12]}")
    with np.load(path) as data:
        vertices = np.asarray(data["vertices"], dtype=np.float32)
        tets = np.asarray(data["tet_indices"], dtype=np.int32).reshape(-1, 4)
    if vertices.shape != (manifest["nodes"], 3) or len(tets) != manifest["tets"]:
        raise MeshChanged(f"{path.name}: {len(vertices)} nodes and {len(tets)} tets, registered "
                          f"{manifest['nodes']} and {manifest['tets']}")
    if manifest["closing_axis"] not in AXES:
        raise MeshChanged(f"{asset_id}.json: closing axis {manifest['closing_axis']} is not one of x, y, z")
    asset = MeshAsset(asset_id, path, got, vertices, tets, manifest["closing_axis"], manifest)
    # The registered numbers are those this code measures, so any difference means the file or the code changed.
    if not np.allclose(asset.extent_m, manifest["extent_m"], rtol=1e-12, atol=0.0):
        raise MeshChanged(f"{path.name}: extent {asset.extent_m.tolist()} is not the registered {manifest['extent_m']}")
    if not math.isclose(asset.volume_m3, manifest["volume_m3"], rel_tol=1e-12):
        raise MeshChanged(f"{path.name}: volume {asset.volume_m3!r} is not the registered {manifest['volume_m3']!r}")
    if (tet_volumes(vertices, tets) <= 0.0).any():
        raise MeshChanged(f"{path.name}: the registered mesh has an inverted or flat tet")
    return asset


def rest_mesh(asset: MeshAsset, axis_scale) -> np.ndarray:
    """Vertices [n, 3] float32 of the rest mesh: the registered mesh scaled about its box centre along x, y, z.

    The tets are the asset's own, unchanged; the runner takes them from `asset.tets`.
    """
    s = np.array(scale_tuple(axis_scale), dtype=np.float64)
    v = asset.vertices.astype(np.float64)
    centre = 0.5 * (v.min(axis=0) + v.max(axis=0))
    return (centre + (v - centre) * s).astype(np.float32)


def check_rest_mesh(asset: MeshAsset, vertices, axis_scale) -> dict:
    """Check a rest mesh against its asset and scale, and return the numbers checked.

    Same vertex count as the asset (the tets are the asset's), no inverted tet,
    total volume equal to the asset volume times the product of the scales, and each extent equal to the asset extent times its scale.
    """
    s = np.array(scale_tuple(axis_scale), dtype=np.float64)
    v = np.asarray(vertices)
    if v.shape != asset.vertices.shape:
        raise RestMeshError(f"{asset.id}: rest mesh has shape {v.shape}, the asset {asset.vertices.shape}")
    if not np.isfinite(v).all():
        raise RestMeshError(f"{asset.id}: rest mesh has a non-finite coordinate")
    vol = tet_volumes(v, asset.tets)
    if (vol <= 0.0).any():
        raise RestMeshError(f"{asset.id}: {(vol <= 0.0).sum()} tets inverted or flat")
    product = float(np.prod(s))
    volume_ratio = float(vol.sum()) / asset.volume_m3
    if abs(volume_ratio / product - 1.0) > REL_TOL:
        raise RestMeshError(f"{asset.id}: volume ratio {volume_ratio!r} is not the scale product {product!r}")
    extent_ratio = extent(v) / asset.extent_m
    worst_extent = float(np.max(np.abs(extent_ratio / s - 1.0)))
    if worst_extent > REL_TOL:
        raise RestMeshError(f"{asset.id}: extent ratio {extent_ratio.tolist()} is not the scale {s.tolist()}")
    return {
        "scale_product": product,
        "volume_ratio": volume_ratio,
        "volume_rel_error": volume_ratio / product - 1.0,
        "extent_ratio": extent_ratio.tolist(),
        "extent_rel_error_max": worst_extent,
        "min_tet_volume_m3": float(vol.min()),
    }


def mass_kg(asset: MeshAsset, axis_scale, density_kg_m3: float) -> float:
    """Mass of the rest mesh: density times the asset volume times the product of the scales."""
    return float(density_kg_m3) * asset.volume_m3 * float(np.prod(scale_tuple(axis_scale)))


def width_across_m(asset: MeshAsset, axis_scale) -> float:
    """Size of the rest mesh along the axis the pads close along [m]."""
    i = AXES.index(asset.closing_axis)
    return float(asset.extent_m[i]) * scale_tuple(axis_scale)[i]


def rest_mesh_sha256(vertices, tets) -> str:
    """SHA-256 of a rest mesh as the runner hands it to the engine: float32 vertices, then int32 tets, little-endian."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(vertices, dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(tets, dtype="<i4").tobytes())
    return h.hexdigest()
