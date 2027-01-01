"""Camera videos of an episode (record format 2.0 video rules)."""

import hashlib
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from spaceai_benchmark.runner import n21, run_episode, video

ROOT = Path(__file__).resolve().parents[1]


def test_encoder_command_is_the_format_writers():
    cmd = video.command("ffmpeg", "out.mp4", 320, 320, 30)
    # OpenPhysGraspGen dataset/video.py @a063f2a, with its defaults crf 30, gop 2, preset 8.
    assert cmd[1:] == ["-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x320",
                       "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libsvtav1", "-pix_fmt", "yuv420p", "-crf", "30",
                       "-g", "2", "-preset", "8", "-movflags", "+faststart", "-f", "mp4", "-y", "out.mp4"]
    assert video.SETTINGS == {"codec": "av1", "pix_fmt": "yuv420p", "encoder": "libsvtav1", "crf": 30, "gop": 2,
                              "preset": 8}


def _has_svtav1():
    ff = shutil.which("ffmpeg")
    if ff is None:
        return False
    out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "libsvtav1" in out


@pytest.mark.skipif(not _has_svtav1(), reason="needs ffmpeg with libsvtav1")
def test_two_cameras_write_one_frame_per_step(tmp_path):
    # 64 x 64: libsvtav1 refuses smaller frames (16 x 16 fails with "bad parameter" in ffmpeg).
    v = video.EpisodeVideos(tmp_path / "videos", ["rgb.front", "rgb.wrist"], (64, 64), 30)
    rng = np.random.default_rng(0)
    m = {"intrinsics": np.eye(3), "world_to_camera": np.eye(4)}
    for i in range(5):
        v.write({n: rng.integers(0, 255, (64, 64, 3), dtype=np.uint8) for n in ("rgb.front", "rgb.wrist")},
                2 * (i + 1), {"rgb.front": m, "rgb.wrist": m})
    rec = v.close()
    assert rec["n_frames"] == 5 and rec["settings"]["encoder"] == "libsvtav1"
    cams = json.loads((tmp_path / rec["cameras_file"]["path"]).read_text())
    assert cams["sim_step"] == [2, 4, 6, 8, 10]
    assert np.array(cams["cameras"]["rgb.wrist"]["world_to_camera"]).shape == (5, 4, 4)
    assert rec["cameras_file"]["sha256"] == hashlib.sha256((tmp_path / rec["cameras_file"]["path"]).read_bytes()).hexdigest()
    for name, cam in (("rgb.front", "front"), ("rgb.wrist", "wrist")):
        f = rec["files"][name]
        assert f["path"] == f"videos/{cam}.mp4"
        assert f["sha256"] == hashlib.sha256((tmp_path / f["path"]).read_bytes()).hexdigest()
        if f["probe"] is not None:
            assert f["probe"]["codec_name"] == "av1" and int(f["probe"]["nb_read_packets"]) == 5
    with pytest.raises(FileExistsError):
        video.EpisodeVideos(tmp_path / "videos", ["rgb.front"], (64, 64), 30)


def test_refuses_a_wrong_image(monkeypatch, tmp_path):
    monkeypatch.setattr(video, "find_ffmpeg", lambda: "true")
    v = video.EpisodeVideos(tmp_path / "v", ["rgb.front"], (16, 16), 30)
    with pytest.raises(ValueError):
        v.write({"rgb.front": np.zeros((8, 8, 3), np.uint8)})
    with pytest.raises(ValueError):
        v.write({"rgb.wrist": np.zeros((16, 16, 3), np.uint8)})
    with pytest.raises(ValueError, match="every frame or for none"):
        v.write({"rgb.front": np.zeros((16, 16, 3), np.uint8)}, None, {"rgb.front": {}})
    v.abort()


PROBE = ["--card", "tofu_g1", "--mesh", "unused", "--plan", "pgt3_full", "--policy", n21.BASELINES[0],
         "--start-row", "legacy-probe", "--max-sim-s", ".034"]


def fake_runner(monkeypatch, result={}):
    ran = []
    monkeypatch.setattr(run_episode.cards, "load_card", lambda p: {"name": p})
    monkeypatch.setattr(run_episode, "run_episode", lambda s, policy, out: ran.append(s) or {
        "evaluation_signature": "test", "start_state": {"mode": "test"}, "result": result, "timing": {"sim_s": min(s["max_sim_s"] or 16.0, 16.0)},
        "settings": {"control": {"policy_hz": s["policy_hz"]}}, "prototype": {"arm_plan": {"segments": [{"duration_s": 15.5}, {"duration_s": 0.5}]}}})
    return ran


@pytest.mark.parametrize("flags, word", [(["--record-video"], "needs --cameras"),
                                         (["--cameras", "--record-video"], "no libsvtav1")])
def test_the_runner_refuses_a_video_it_cannot_write_before_it_starts(tmp_path, monkeypatch, capsys, flags, word):
    ran = fake_runner(monkeypatch)

    def no_encoder():
        raise RuntimeError("/usr/bin/ffmpeg has no libsvtav1 AV1 encoder")

    monkeypatch.setattr(video, "find_ffmpeg", no_encoder)
    out = tmp_path / "run"
    with pytest.raises(SystemExit):
        run_episode.main([*PROBE, "--out", str(out), *flags])
    assert word in capsys.readouterr().err
    assert not ran and not out.exists()


def test_a_run_without_videos_says_how_to_record_them(tmp_path, monkeypatch, capsys):
    ran = fake_runner(monkeypatch)
    monkeypatch.setattr(video, "find_ffmpeg", lambda: "ffmpeg")
    run_episode.main([*PROBE, "--out", str(tmp_path / "plain")])
    assert "--cameras --record-video" in capsys.readouterr().err
    run_episode.main([*PROBE, "--out", str(tmp_path / "filmed"), "--cameras", "--record-video"])
    assert "--record-video" not in capsys.readouterr().err
    assert [s["record_video"] for s in ran] == [False, True]


@pytest.mark.parametrize("seconds, result, says", [
    (".034", {}, "[run] stopped by --max-sim-s before the end of its path, so it has no verdict. What it did, on a page: "),
    ("15.9", {"placed": True}, "[run] stopped by --max-sim-s before the end of its path, so it has no verdict. What it did, on a page: "),
    ("60", {"placed": True}, "[run] finished, the object was placed. The verdict and its reason, on a page: ")])
def test_a_finished_run_names_the_command_that_judges_it(tmp_path, monkeypatch, capsys, seconds, result, says):
    """With the limits file the run had, under either name, or the page of a scripted baseline has no verdict."""
    fake_runner(monkeypatch, result)
    limits, out = str(ROOT / "limits/limits_20261224_press.json"), tmp_path / "my run"
    run_episode.main([*PROBE[:-1], seconds, "--n21-limits", limits, "--out", f"{out}/"])
    said, = [line for line in capsys.readouterr().err.splitlines() if "tools/run_report.py" in line]
    assert said.startswith(says)
    assert shlex.split(said.removeprefix(says)) == ["python", "tools/run_report.py", str(out), "--limits", limits, "--out", f"{out}.html"]


def test_step_images_keep_every_policy_step_without_loss(tmp_path):
    rng = np.random.default_rng(1)
    imgs = {n: rng.integers(0, 256, (4, 8, 6, 3), dtype=np.uint8) for n in ("rgb.front", "rgb.wrist")}
    w = video.StepImages(tmp_path / video.IMAGES_DIR, ["rgb.front", "rgb.wrist"], 4, (8, 6))
    for p in (2, 0, 3, 1):
        w.write(p, {n: imgs[n][p] for n in imgs})
    rec = w.close()
    for name, cam in (("rgb.front", "front"), ("rgb.wrist", "wrist")):
        f = rec["files"][name]
        assert f["path"] == f"images/{cam}.npy" and f["shape"] == [4, 8, 6, 3] and f["dtype"] == "uint8"
        a = np.load(tmp_path / f["path"], mmap_mode="r")
        assert a.dtype == np.uint8 and np.array_equal(a, imgs[name])
        data = (tmp_path / f["path"]).read_bytes()
        assert f["sha256"] == hashlib.sha256(data).hexdigest() and f["bytes"] == len(data)
    with pytest.raises(FileExistsError):
        video.StepImages(tmp_path / video.IMAGES_DIR, ["rgb.front"], 4, (8, 6))


def test_step_images_refuse_a_wrong_image_and_a_missing_step(tmp_path):
    w = video.StepImages(tmp_path / "i", ["rgb.front"], 3, (8, 6))
    good = np.zeros((8, 6, 3), np.uint8)
    for bad in ({"rgb.front": good.astype(np.float32)}, {"rgb.front": np.zeros((6, 8, 3), np.uint8)},
                {"rgb.wrist": good}):
        with pytest.raises(ValueError):
            w.write(0, bad)
    with pytest.raises(IndexError):
        w.write(3, {"rgb.front": good})
    w.write(0, {"rgb.front": good})
    w.write(2, {"rgb.front": good})
    with pytest.raises(RuntimeError, match="the first 1"):
        w.close()
