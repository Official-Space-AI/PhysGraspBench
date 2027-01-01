"""The state of an episode at every policy step, for a renderer: `render.npz` beside the run's records.

`Snapshots` keeps the deformed object's vertices and the pose of every drawn robot body in the runner frame (metres,
quaternions x, y, z, w; z = 0 is the plate floor) while the episode runs; an episode of 491 steps takes about 6 MB.
`scene_file` adds what a renderer needs beside them, read from the run folder: the bodies' meshes, the pads' box, the
cell's pieces and the measured forces, in one self-contained file.

    python -m spaceai_benchmark.runner.render_file RUN_DIR OUT.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import gripper, plate_cell, robot_meshes

FILE_NAME = "render.npz"
PADS = ("left_inner_finger_pad", "right_inner_finger_pad")


def surface_triangles(vertices, tets):
    """The faces that belong to one tet only, wound so their normals point out."""
    t = np.asarray(tets).reshape(-1, 4)
    v = np.asarray(vertices, dtype=np.float64)
    faces = np.concatenate([t[:, [1, 2, 3]], t[:, [0, 2, 3]], t[:, [0, 1, 3]], t[:, [0, 1, 2]]])
    inner = np.concatenate([t[:, 0], t[:, 1], t[:, 2], t[:, 3]])
    _, first, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    keep = np.sort(first[count == 1])
    faces, inner = faces[keep], inner[keep]
    a, b, c = (v[faces[:, i]] for i in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), v[inner] - a) > 0.0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return faces.astype(np.int32)


class Snapshots:
    """States added at the start of each policy step and once at the end."""

    def __init__(self, rest_vertices, tets, arm_links=()):
        self.rest = np.asarray(rest_vertices, dtype=np.float32)
        self.faces = surface_triangles(self.rest, tets)
        self.names = (*PADS, *gripper.FINGER_LINKS, *arm_links)
        self.t, self.vertices, self.poses, self.width = [], [], [], []

    def add(self, t_s, particles, gripper_poses, arm_poses, width_m):
        rows = [np.concatenate([p, q]) for p, q in gripper_poses]
        rows += [] if arm_poses is None else list(np.asarray(arm_poses))
        if len(rows) != len(self.names):
            raise ValueError(f"{len(rows)} body poses for {len(self.names)} bodies")
        self.t.append(float(t_s))
        self.vertices.append(np.array(particles, dtype=np.float32))      # a copy: on the CPU `particles` is the live state
        self.poses.append(np.asarray(rows, dtype=np.float64))
        self.width.append(float(width_m))

    def write(self, out_dir):
        path = Path(out_dir) / FILE_NAME
        np.savez_compressed(path, t_s=np.array(self.t), object_vertices_m=np.stack(self.vertices),
                            object_faces=self.faces, object_rest_vertices_m=self.rest,
                            body_names=np.array(self.names), body_pose_xyz_xyzw=np.stack(self.poses),
                            jaw_width_m=np.array(self.width))
        return {"path": FILE_NAME, "frames": len(self.t), "bytes": path.stat().st_size}


def mesh_key(body):
    """The robot mesh of a body, or None for a pad (a box of gripper.PAD_BOX_SIZE_M)."""
    if body in PADS:
        return None
    name = body.split("_", 1)[1] if body.startswith(("left_", "right_")) else body
    return name if name in robot_meshes.LINK_MESHES else body


def scene_file(run_dir, out_path):
    """One self-contained npz of a finished run for a renderer; returns its summary."""
    d = Path(run_dir)
    run = json.loads((d / "run.json").read_text())
    limit = run["settings"]["run"]["limit"] or {}
    out = {}
    with np.load(d / FILE_NAME, allow_pickle=False) as r, np.load(d / "fields.npz", allow_pickle=False) as f:
        out.update({k: r[k] for k in r.files})
        n = len(r["t_s"])
        force = f["force.jaw_normal_substeps_n"]
        sub = len(force) // (n - 1)
        # Frame i shows the state after i policy steps; its force is that of the last substep before it.
        ends = np.arange(1, n) * sub - 1
        out.update(force_jaw_n=np.vstack([np.zeros(2), force[ends]]),
                   phase=np.concatenate([[f["phase_names"][f["phase_index"][0]]],
                                         f["phase_names"][f["phase_index"][ends]]]),
                   substep_t_s=f["t_s"], substep_force_jaw_n=force, substep_jaw_width_m=f["width_planned_m"],
                   touch_obs_n=f["touch_obs_n"])
    for body in out["body_names"]:
        key = mesh_key(str(body))
        if key is not None:
            v, tri = robot_meshes.load(key)
            out[f"mesh/{body}/vertices_m"], out[f"mesh/{body}/triangles"] = v.astype(np.float32), tri
    out["pad_box_size_m"] = np.array(gripper.PAD_BOX_SIZE_M)
    pieces = plate_cell.pieces()
    out.update(cell_names=np.array([p.name for p in pieces]), cell_kinds=np.array([p.kind for p in pieces]),
               cell_centre_m=np.array([p.centre for p in pieces]), cell_half_m=np.array([p.half for p in pieces]),
               cell_yaw_rad=np.array([p.yaw_rad for p in pieces]))
    info = {"run": d.name, "seed": (run["settings"].get("demo_start") or {}).get("seed"),
            "object": run["settings"]["object"]["card"], "limit": limit, "result": run["result"],
            "device": run["device"]["gpu"], "code_commit": run["manifest"]["code_commit"],
            "engine": run["settings"]["engine"], "fps": run["settings"]["control"]["policy_hz"],
            "frame": "runner frame, metres, z = 0 on the plate floor; quaternions x, y, z, w"}
    out["info_json"] = np.array(json.dumps(info, default=float))
    np.savez_compressed(out_path, **out)
    return {"frames": n, "vertices": out["object_vertices_m"].shape[1], **{k: info[k] for k in ("seed", "object")}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    print(json.dumps(scene_file(a.run, a.out)))


if __name__ == "__main__":
    main()
