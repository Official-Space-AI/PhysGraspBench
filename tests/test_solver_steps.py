"""Several solver steps in one recorded substep of 1/600 s: what moves and what is written, on the CPU device."""

from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import meshes, protocol

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")
if newton.__version__ != protocol.NEWTON_VERSION:
    pytest.skip(f"Newton {newton.__version__} is installed, the protocol pins {protocol.NEWTON_VERSION}",
                allow_module_level=True)

from spaceai_benchmark.runner import cards, gripper, sim  # noqa: E402

CARD = Path(__file__).parents[1] / "frozen/cards/tofu_g1.toml"
DOWN = gripper.quat_from_matrix(gripper.rot_x(np.pi))
TOOL0 = np.array([0.0, 0.0, 0.4])       # far above the tofu, so the pads touch nothing
WIDTH_M = 0.048


def stepper(steps, n=2, iterations=1):
    card = cards.load_card(CARD)
    tofu = meshes.load("tofu_piece")
    s = {"device": "cpu", "iterations": iterations, "contact_ke": protocol.CONTACT_KE_N_PER_M,
         "contact_kd": protocol.CONTACT_KD, "soft_contact_gap_m": protocol.CONTACT_GAP_M,
         "friction_epsilon_m_s": protocol.FRICTION_EPSILON_M_S, "fast_math": protocol.FAST_MATH,
         "dt_s": 1.0 / protocol.SUBSTEP_HZ, **({"solver_steps": steps} if steps > 1 else {})}
    with wp.ScopedDevice("cpu"):
        scene = sim.Scene(s, card, meshes.rest_mesh(tofu, (1.0, 1.0, 1.0)), tofu.tets.reshape(-1), kin(0.0))
        return scene, sim.Stepper(scene, n, False)


def kin(rise):
    return gripper.kinematic_world_poses(TOOL0 + [0.0, 0.0, rise], DOWN, WIDTH_M)


def rows(poses):
    return np.array([np.concatenate([p, q]) for p, q in poses])


@pytest.mark.parametrize("steps", [1, 4])
def test_the_pads_are_where_they_were_planned_and_move_evenly_between(steps):
    scene, st = stepper(steps)
    planned = np.stack([rows(kin(0.002)), rows(kin(0.004))])
    st.upload(0, planned)
    heights, times, step, solve = [rows(kin(0.0))[0, 2]], [], st._step, scene.solver.step

    def watched(s_in, s_out, left):
        step(s_in, s_out, left)
        heights.append(s_out.body_q.numpy()[scene.pad_body[0], 2])

    def timed(s_in, s_out, control, contacts, dt, **kw):
        times.append(dt)
        solve(s_in, s_out, control, contacts, dt, **kw)

    st._step, scene.solver.step = watched, timed
    st.run(2)
    assert np.diff(heights) == pytest.approx(np.full(2 * steps, 0.002 / steps), abs=2e-7)
    assert sum(times) == pytest.approx(2 / 600) and len(times) == 2 * steps
    rec = st.records()
    assert len(rec["g"]) == 2 and np.allclose(rec["pad_pose"], planned[:, :2], atol=1e-6)


def pushed(steps, forces):
    """Records of two substeps whose solver steps put forces[k] (N, inwards) on the left pad and on the plate."""
    scene, st = stepper(steps)
    st.upload(0, np.stack([rows(kin(0.0))] * 2))
    solve, k = scene.solver.step, iter(forces)
    slots = scene.slots()
    plate = slots[2].index(next(key for key, kind in zip(slots[2], slots[4]) if kind == "support"))
    plate_shape = int(np.flatnonzero(slots[0] == plate)[0])

    def step(s_in, s_out, control, contacts, dt, **kw):
        solve(s_in, s_out, control, contacts, dt, **kw)
        # The step's contact records: one on the left pad and one on the plate, each with the step's force.
        f = next(k)
        shape, normal, force = (a.numpy() for a in (contacts.soft_contact_shape, contacts.soft_contact_normal,
                                                    scene.obs.contact_f))
        axis = gripper.matrix_from_quat(s_out.body_q.numpy()[scene.pad_body[0], 3:7]) @ gripper.FACE_NORMAL_LOCAL
        for c, (sh, d) in enumerate(((scene.pad_shape[0], axis), (plate_shape, np.array([0.0, 0.0, 1.0])))):
            shape[c], normal[c] = sh, d
            force[contacts.rigid_contact_max + c, :3] = -f * d
        contacts.soft_contact_count.assign(np.array([2], dtype=np.int32))
        for a, v in ((contacts.soft_contact_shape, shape), (contacts.soft_contact_normal, normal),
                     (scene.obs.contact_f, force)):
            a.assign(v)

    scene.solver.step = step
    st.run(2)
    return st, st.records(), plate


def test_a_force_that_lasts_one_solver_step_stays_in_the_record_and_the_support_force_is_the_mean():
    spike = [0.2, 0.2, 3.0, 0.2] + [0.1, 0.4, 0.3, 0.0]
    st, rec, plate = pushed(4, spike)
    pad = np.linalg.norm(rec["g"][:, 0], axis=1)
    assert pad == pytest.approx([3.0, 0.4], rel=1e-6) and not rec["g"][:, 1].any()
    assert np.linalg.norm(st.window(0, 2)[0][:, 0], axis=1) == pytest.approx([3.0, 0.4], rel=1e-6)
    assert rec["clamped"][:, 0] == pytest.approx([3.0, 0.4], rel=1e-5)      # of the same step
    # The vector is that step's own: it points along the closing axis, no blend with the other steps.
    axis = gripper.matrix_from_quat(rec["pad_pose"][0, 0, 3:7]) @ gripper.FACE_NORMAL_LOCAL
    assert rec["g"][0, 0] == pytest.approx(-3.0 * axis, abs=1e-5)
    assert rec["normal_sum"][:, plate] == pytest.approx([0.9, 0.2], rel=1e-6)
    assert st.slot_normal(0, 2)[:, plate] == pytest.approx([0.9, 0.2], rel=1e-6)
    assert -rec["g"][:, plate, 2] == pytest.approx([0.9, 0.2], rel=1e-6)
    assert rec["active"][:, 0].tolist() == [1, 1]


@pytest.mark.parametrize("at", range(4))
def test_a_force_that_is_not_a_number_stays_in_the_record_of_its_substep(at):
    forces = [0.2, 0.2, 3.0, 0.2]
    forces[at] = np.nan
    _, rec, plate = pushed(4, [*forces, 0.1, 0.4, 0.3, 0.0])
    assert np.isnan(rec["g"][0, 0]).all() and np.isnan(rec["normal_sum"][0, [0, plate]]).all()
    assert np.linalg.norm(rec["g"][1, 0]) == pytest.approx(0.4, rel=1e-6)          # the next substep is its own


def test_one_solver_step_a_substep_is_written_as_it_is():
    _, rec, plate = pushed(1, [3.0, 0.4])
    assert np.linalg.norm(rec["g"][:, 0], axis=1) == pytest.approx([3.0, 0.4], rel=1e-6)
    assert rec["normal_sum"][:, plate] == pytest.approx([3.0, 0.4], rel=1e-6)
