"""The four grasp force fields of record format 2.1, from per-substep contact sums.

The GPU sums each pad's CONTACT_F rows every substep (sim.py); this module turns the sums into the fields on the host.
The definitions:
closing axis a_j = the inner face normal of pad j, pointing from the pad toward the object;
F_j = max(0, -a_j . g_j) on the pad's net force g_j (one clamp per jaw); tangential part in the pad plane on (t1, t2);
pad_in_contact = F_j > 0.1 N; non-pad events per substep and per body or static shape with N = sum |f . n|.
"""

import numpy as np

def quat_rotate(q, v):
    """Rotate vectors v [..., 3] by unit quaternions q [..., 4] in (x, y, z, w) layout."""
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def closing_axes(pad_pose, face_offset_local, face_normal_local):
    """Inward closing axis of each jaw at each substep, [nsub, 2, 3], and the face-centre separation [nsub].

    Each jaw's axis is its own pad's inner face normal, so it does not depend on where the other pad is.
    """
    pad_pose = np.asarray(pad_pose, dtype=np.float64)
    q = pad_pose[..., 3:7]
    off = np.broadcast_to(np.asarray(face_offset_local, dtype=np.float64), pad_pose[..., :3].shape)
    centre = pad_pose[..., :3] + quat_rotate(q, off)
    sep = np.linalg.norm(centre[:, 1] - centre[:, 0], axis=1)
    n_local = np.asarray(face_normal_local, dtype=np.float64)
    a = quat_rotate(q, np.broadcast_to(n_local / np.linalg.norm(n_local), off.shape))
    return a / np.linalg.norm(a, axis=-1, keepdims=True), sep


def jaw_fields(g_jaw, pad_pose, face_offset_local, face_normal_local, t1_local, width_axis_local, threshold_n=0.1):
    """Per-jaw normal force, tangential force and the load indicator, every substep.

    g_jaw: [nsub, 2, 3] summed CONTACT_F of each pad's shapes, world frame (force on the pad).
    pad_pose: [nsub, 2, 7] pad body pose (p, q xyzw) at the same substeps.
    """
    g = np.asarray(g_jaw, dtype=np.float64)
    a, sep = closing_axes(pad_pose, face_offset_local, face_normal_local)
    q = np.asarray(pad_pose, dtype=np.float64)[..., 3:7]
    proj = np.einsum("kjc,kjc->kj", g, a)
    normal = np.maximum(0.0, -proj) + 0.0  # + 0.0 turns -0.0 into 0.0
    h = g - proj[..., None] * a
    t1 = quat_rotate(q, np.broadcast_to(np.asarray(t1_local, float), g.shape))
    along = np.einsum("kjc,kjc->kj", t1, a)
    t1 = t1 - along[..., None] * a
    n1 = np.linalg.norm(t1, axis=-1)
    # If the approach axis lines up with the closing axis (|t1 . a| > 0.99), the pad's width axis is used instead.
    bad = np.abs(along) > 0.99
    if bad.any():
        alt = quat_rotate(q, np.broadcast_to(np.asarray(width_axis_local, float), g.shape))
        alt = alt - np.einsum("kjc,kjc->kj", alt, a)[..., None] * a
        t1[bad] = alt[bad]
        n1 = np.linalg.norm(t1, axis=-1)
    t1 = t1 / n1[..., None]
    t2 = np.cross(a, t1)
    tangential = np.stack([np.einsum("kjc,kjc->kj", h, t1), np.einsum("kjc,kjc->kj", h, t2)], axis=-1)
    return {
        "force.jaw_normal_substeps_n": normal,
        "force.jaw_tangential_substeps_n": tangential,
        "contact.pad_in_contact": normal > threshold_n,
        "diag.closing_axis": a,
        "diag.face_separation_m": sep,
    }


def non_pad_events(normal_sum, slot_key, slot_name, phase_of_substep, dt):
    """contact.non_pad: one event per substep and per body or static shape that carries normal force.

    normal_sum: [nsub, nslot] sum of |f . n| over the records of each non-pad shape slot.
    slot_key: per slot, the body id (>= 0) or -1 - shape id for a static shape, so shapes of one body merge.
    """
    normal_sum = np.asarray(normal_sum, dtype=np.float64)
    keys = sorted(set(slot_key))
    events = []
    for k in np.nonzero(normal_sum.sum(axis=1) > 0.0)[0]:
        for key in keys:
            n = float(sum(normal_sum[k, s] for s in range(len(slot_key)) if slot_key[s] == key))
            if n <= 0.0:
                continue
            s0 = slot_key.index(key)
            events.append({
                "substep": int(k),
                "body_id": int(key) if key >= 0 else -1,
                "shape_id": None if key >= 0 else int(-1 - key),
                "link_name": slot_name[s0],
                "normal_force_n": n,
                "impulse_ns": n * dt,
                "phase": phase_of_substep[k],
            })
    return events
