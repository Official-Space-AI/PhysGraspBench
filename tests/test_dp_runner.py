"""The runner's DP branch: what a dp-vision or dp-touch run needs before the simulation starts."""

import json
from pathlib import Path

import pytest

from spaceai_benchmark import protocol
from spaceai_benchmark.dp import frames
from spaceai_benchmark.runner import demos, run_episode

from test_demos import make_demo

CARD = str(Path(__file__).resolve().parents[1] / "frozen" / "cards" / "tofu_g3.toml")


def argv(tmp_path, policy="dp-touch", checkpoint="ckpt", *extra, drop=()):
    a = ["--card", CARD, "--mesh", "m.npz", "--out", str(tmp_path / "o"), "--policy", policy, "--checkpoint",
         checkpoint, "--limits", "l.json", "--cameras", "--plan", "pgt2_full", "--demo-seed", "3", *extra]
    for flag in drop:
        i = a.index(flag)
        del a[i:i + (1 if flag == "--cameras" else 2)]
    return a


@pytest.mark.parametrize("extra, drop, word", [
    ((), ("--checkpoint",), "needs --checkpoint, --limits and --cameras"),
    ((), ("--cameras",), "needs --checkpoint, --limits and --cameras"),
    ((), ("--limits",), "needs --checkpoint, --limits and --cameras"),
    (("--chunk-execute", "8"), (), f"--chunk-execute {protocol.CHUNK_EXECUTE}"),
    (("--max-sim-s", "1.0"), (), "to the end"),
    (("--iterations", "20"), (), "protocol's solver"),
    ((), ("--demo-seed",), "starts from a frozen row (--frozen-row)"),
    (("--yaw-deg", "2"), (), "fixes placement"),
    (("--plan", "pgt3_full"), (), "on PG-T2, a demonstration row"),
    (("--plan", "proto"), (), "runs PG-T2 or PG-T3 rows"),
])
def test_a_dp_run_is_refused_before_its_checkpoint_loads(tmp_path, capsys, extra, drop, word):
    with pytest.raises(SystemExit):
        run_episode.main(argv(tmp_path, "dp-touch", "ckpt", *extra, drop=drop))
    assert word in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_a_demonstration_seed_must_be_in_the_pg_t2_band(tmp_path, capsys):
    a = argv(tmp_path)
    a[a.index("--demo-seed") + 1] = "5000"
    with pytest.raises(SystemExit):
        run_episode.main(a)
    assert "PG-T2 demonstration seed" in capsys.readouterr().err


def test_a_dp_check_on_a_demonstration_row_never_counts_as_a_demonstration(tmp_path):
    d = make_demo(tmp_path, 3)
    run = json.loads((d / "run.json").read_text())
    run["manifest"] = {"track": "touch", "policy": "dp-touch"}
    (d / "run.json").write_text(json.dumps(run))
    assert demos.accept(d)["why"] == "not made by the demonstration servo"


def test_the_checkpoint_must_be_the_policy_named_and_run_one_action_per_sample(tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from dp_tiny import make_checkpoint

    vision = make_checkpoint(tmp_path / "vision", state_dim=3)
    with pytest.raises(SystemExit):
        run_episode.main(argv(tmp_path, "dp-touch", str(vision)))
    assert "is a dp-vision checkpoint, not dp-touch" in capsys.readouterr().err
    four = make_checkpoint(tmp_path / "four", state_dim=3, n_action_steps=4)
    with pytest.raises(SystemExit):
        run_episode.main(argv(tmp_path, "dp-vision", str(four)))
    assert "runs 4 actions per sample" in capsys.readouterr().err
    names = frames.state_names("PG-T3", touch=True)
    t3 = make_checkpoint(tmp_path / "t3", state_dim=len(names), inputs={"state_names": names})
    with pytest.raises(SystemExit):
        run_episode.main(argv(tmp_path, "dp-touch", str(t3)))
    assert "was trained on PG-T3, the row is of PG-T2" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
