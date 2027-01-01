"""Rows side by side in one model against the same rows alone, on the CPU device with a coarse solver."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark import meshes, protocol
from spaceai_benchmark.policy import FixedWidth

newton = pytest.importorskip("newton")
pytest.importorskip("warp")
if newton.__version__ != protocol.NEWTON_VERSION:
    pytest.skip(f"Newton {newton.__version__} is installed, the protocol pins {protocol.NEWTON_VERSION}",
                allow_module_level=True)

from spaceai_benchmark.runner import cards, episode, manifest, tofu_cameras, together  # noqa: E402

CARDS = Path(__file__).parents[1] / "frozen/cards"
MESH = Path(meshes.__file__).parent / "data/meshes/tofu_piece.npz"
SECONDS = 0.4


class Closes(FixedWidth):
    """Closes on the tofu; `fails_at`: the policy call that raises."""

    def __init__(self, width_m, fails_at=None):
        super().__init__(width_m)
        self.fails_at, self.calls = fails_at, 0

    def act(self, obs):
        self.calls += 1
        if self.calls == self.fails_at:
            raise RuntimeError("no answer")
        return super().act(obs)


def settings(states, card, yaw_deg, start_state="restore", seconds=SECONDS):
    policy = Closes(0.0)
    return {
        "card": str(CARDS / f"{card}.toml"), "mesh": str(MESH), "device": "cpu", "use_graph": False, "iterations": 2,
        "fps": protocol.SIM_FPS, "substeps": protocol.SUBSTEPS, "contact_ke": protocol.CONTACT_KE_N_PER_M,
        "contact_kd": protocol.CONTACT_KD, "soft_contact_gap_m": protocol.CONTACT_GAP_M,
        "friction_epsilon_m_s": protocol.FRICTION_EPSILON_M_S, "fast_math": protocol.FAST_MATH,
        "pad_threshold_n": protocol.PAD_CONTACT_THRESHOLD_N, "policy_hz": protocol.POLICY_HZ,
        "jaw_speed_cap_m_per_s": protocol.JAW_SPEED_CAP_M_PER_S, "settle_frames": 2, "start_state": start_state,
        "settled_dir": str(states), "start_row": f"{card}-{yaw_deg}", "yaw_deg": yaw_deg, "initial_width_m": None,
        "pad_clearance_m": 0.003, "plan": "proto", "wait_s": 0.0, "close_s": 0.3, "lift_s": 0.3, "hold_s": 0.1, "lift_m": 0.01,
        "max_sim_s": seconds, "manifest": manifest.builtin(policy, code_commit="c" * 40),
    }


def files(folder):
    with np.load(folder / "fields.npz") as f:
        fields = {k: f[k] for k in f.files}
    with open(folder / "steps.csv") as fh:
        return fields, list(csv.DictReader(fh)), json.loads((folder / "run.json").read_text())


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    """Two rows of other grades and placements, settled and then run alone."""
    root = tmp_path_factory.mktemp("rows")
    rows = [("tofu_g1", 0.0), ("tofu_g3", 7.0)]
    for i, (card, yaw) in enumerate(rows):
        episode.run_episode(settings(root / "states", card, yaw, "auto", 1 / 30), Closes(0.0), root / f"settle{i}")
        episode.run_episode(settings(root / "states", card, yaw), Closes(0.0), root / f"alone{i}")
    return root, rows


def jobs(rows, out, policies=None, seconds=(SECONDS, SECONDS)):
    root, some = rows
    policies = policies or [Closes(0.0) for _ in some]
    return [(settings(root / "states", *row, seconds=t), p, out / str(i)) for i, (row, p, t) in enumerate(zip(some, policies, seconds))]


def near(alone, folder, n=None):
    """The row's files hold what they hold alone, to the bit."""
    (x, steps, run), (y, steps_y, run_y) = files(alone), files(folder)
    assert x.keys() == y.keys() and run["prototype"].keys() == run_y["prototype"].keys()
    n = n or len(x["t_s"])
    assert x["contact.pad_in_contact"][:n].any()
    for k, v in x.items():
        w = y[k]
        if v.ndim and len(v) == len(x["t_s"]):
            assert v[:n].tobytes() == w[:n].tobytes(), k
        elif n == len(x["t_s"]):
            assert v.shape == w.shape, k
    assert [s["width_cmd_m"] for s in steps][:len(steps_y)] == [s["width_cmd_m"] for s in steps_y]
    return run, run_y


def test_rows_in_one_model_give_the_files_they_give_alone(rows, tmp_path):
    ended = together.run_together(jobs(rows, tmp_path))
    for i, run in enumerate(ended):
        alone, beside = near(rows[0] / f"alone{i}", tmp_path / str(i))
        assert beside["evaluation_signature"] == alone["evaluation_signature"] == run["evaluation_signature"]
        assert (beside["timing"].pop("worlds"), beside["timing"].pop("world")) == (2, i)
        assert beside["timing"].keys() == alone["timing"].keys() and beside["result"].keys() == alone["result"].keys()
        assert beside["result"]["soft_contact_max"] == alone["result"]["soft_contact_max"]


def test_rows_in_one_model_see_what_they_see_alone(rows, tmp_path, monkeypatch):
    """The same images, each drawn from a model with the shapes of one row (`tofu_cameras.DrawnCell`)."""
    root, some = rows
    cams, drawn, draw = {"cameras": True, "cam_spp": 1, "save_images": True}, [], tofu_cameras.TofuCameras.trace
    monkeypatch.setattr(tofu_cameras.TofuCameras, "trace", lambda rig, state: drawn.append(rig.model) or draw(rig, state))
    for i, row in enumerate(some):
        episode.run_episode({**settings(root / "states", *row, seconds=0.1), **cams}, Closes(0.0), tmp_path / f"alone{i}")
    shapes = {model.shape_count for model in drawn}
    together.run_together([({**s, **cams}, p, out) for s, p, out in jobs(rows, tmp_path, seconds=(0.1, 0.1))])
    assert len(drawn) > 4 and shapes == {model.shape_count for model in drawn} and len(shapes) == 1
    for i in range(len(some)):
        alone, beside = (sorted((tmp_path / name / "images").glob("*.npy")) for name in (f"alone{i}", str(i)))
        assert [f.name for f in alone] == [f.name for f in beside] and len(alone) == 2
        assert all(a.read_bytes() == b.read_bytes() and np.ptp(np.load(a)) for a, b in zip(alone, beside))


def test_a_row_that_fails_or_ends_first_leaves_the_others_alone(rows, tmp_path):
    failed, other = together.run_together(jobs(rows, tmp_path / "f", [Closes(0.0, fails_at=5), Closes(0.0)]))
    assert isinstance(failed, episode.PolicyError) and "no answer" in str(failed) and not (tmp_path / "f/0/run.json").exists()
    near(rows[0] / "alone1", tmp_path / "f/1")
    assert other["status"] == "finished"
    short, _ = together.run_together(jobs(rows, tmp_path / "s", seconds=(SECONDS - 0.1, SECONDS)))
    near(rows[0] / "alone0", tmp_path / "s/0", n=short["prototype"]["substeps"])
    near(rows[0] / "alone1", tmp_path / "s/1")


def test_a_batch_of_the_policies_that_fails_is_each_rows_failure_and_out_of_memory_is_the_machines(rows, tmp_path, monkeypatch):
    for i, (error, kind) in enumerate(((ValueError("no batch"), episode.PolicyError), (MemoryError("full"), MemoryError))):
        def fail(policies, observations, error=error):
            raise error

        monkeypatch.setattr(together.P, "together", fail)
        ended = together.run_together(jobs(rows, tmp_path / str(i), seconds=(0.1, 0.1)))
        assert [type(e) for e in ended] == [kind] * 2 and not list(tmp_path.glob("*/*/run.json"))


def test_what_one_model_cannot_do_is_refused(rows, tmp_path):
    same = Closes(0.0)
    with pytest.raises(ValueError, match="policy object of its own"):
        together.run_together(jobs(rows, tmp_path, [same, same]))
    some = jobs(rows, tmp_path)
    some[1][0]["start_state"] = "settle"
    with pytest.raises(ValueError, match="restore"):
        together.run_together(some)
    some = jobs(rows, tmp_path)
    some[1][0]["iterations"] = 3
    ended = together.run_together(some)
    assert all(isinstance(e, ValueError) and "one iterations" in str(e) for e in ended)


def test_a_run_that_lost_contacts_counts_for_no_row(rows, tmp_path, monkeypatch):
    read = together.Steppers.raw_records

    def full(self):
        self.scene.contacts.soft_contact_max = 1
        return read(self)

    monkeypatch.setattr(together.Steppers, "raw_records", full)
    ended = together.run_together(jobs(rows, tmp_path, seconds=(0.1, 0.1)))
    assert all(isinstance(e, together.Lost) for e in ended) and not list(tmp_path.glob("*/run.json"))
