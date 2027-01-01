"""One MP4 per camera of an episode, encoded as record format 2.0 asks (OpenPhysGraspGen docs/dataset/format.md @a063f2a).

AV1 in MP4, 8-bit 4:2:0 (yuv420p), ffmpeg's libsvtav1 with crf 30, gop 2 and preset 8 (the format's defaults), one video
frame per rendered policy step at a constant rate, timestamps i / fps from 0. Frames are piped to ffmpeg as they are
rendered, so an episode never holds its images in memory. The ffmpeg command is the one of OpenPhysGraspGen's writer
(`dataset/video.py`), so a record built from these files states the settings it was encoded with.

Beside the videos, `cameras.json` gives each frame's recorded step and each camera's K and world-to-camera transform
(OpenCV axes) at that frame, which the record tool writes into the format 2.0 frames file.

`StepImages` keeps the policy's images without loss, one row per policy step, for training on demonstrations.
"""

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ENCODER = "libsvtav1"
CAMERAS_FILE = "cameras.json"
SETTINGS = {"codec": "av1", "pix_fmt": "yuv420p", "encoder": ENCODER, "crf": 30, "gop": 2, "preset": 8}
IMAGES_DIR = "images"


def find_ffmpeg():
    """The ffmpeg on the PATH, refused unless it lists libsvtav1 as an AV1 encoder."""
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("writing the camera videos needs ffmpeg with libsvtav1 on the PATH")
    listing = subprocess.run([path, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False).stdout
    found = [ln for ln in listing.split("------", 1)[-1].splitlines() if ln.split()[1:2] == [ENCODER]]
    if not found or not found[0].rstrip().endswith("(codec av1)"):
        raise RuntimeError(f"{path} has no {ENCODER} AV1 encoder")
    return path


def ffmpeg_version(path):
    out = subprocess.run([path, "-hide_banner", "-version"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0].strip() if out else "unknown"


def command(ffmpeg, out_path, height, width, fps):
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-an",
            "-c:v", ENCODER, "-pix_fmt", "yuv420p", "-crf", str(SETTINGS["crf"]), "-g", str(SETTINGS["gop"]),
            "-preset", str(SETTINGS["preset"]), "-movflags", "+faststart", "-f", "mp4", "-y", str(out_path)]


def probe(path):
    """Codec, pixel format, size and frame count read back with ffprobe, or None when there is no ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries",
                          "stream=codec_name,pix_fmt,width,height,nb_read_packets,r_frame_rate", "-of", "json",
                          str(path)], capture_output=True, text=True, check=False)
    try:
        streams = json.loads(out.stdout)["streams"]
    except (ValueError, KeyError):
        return {"error": out.stderr.strip()[:500]}
    return {"video_streams": len(streams), **(streams[0] if streams else {})}


class EpisodeVideos:
    """The cameras' encoders of one episode: `write` one image per camera per rendered step, then `close`."""

    def __init__(self, directory, cameras, size, fps):
        self.ffmpeg = find_ffmpeg()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.size, self.fps = tuple(size), int(fps)
        self.n_frames = 0
        self.steps, self.matrices = [], {name: {"intrinsics": [], "world_to_camera": []} for name in cameras}
        self.paths, self.procs, self.errs = {}, {}, {}
        for name in cameras:
            path = self.directory / f"{name.split('.')[-1]}.mp4"
            if path.exists():
                raise FileExistsError(f"{path} exists; an episode's videos are written once")
            # ffmpeg's messages go to a file: a full stderr pipe would block the encoder.
            self.errs[name] = tempfile.TemporaryFile()
            self.procs[name] = subprocess.Popen(command(self.ffmpeg, path, *self.size, self.fps), stdin=subprocess.PIPE,
                                                stdout=subprocess.DEVNULL, stderr=self.errs[name])
            self.paths[name] = path

    def write(self, images, sim_step=None, matrices=None):
        """One frame per camera: `images` maps each camera name to an H x W x 3 uint8 image.

        `sim_step`: the recorded step the images show; `matrices`: per camera, its `intrinsics` and `world_to_camera`
        at that step (CameraRig.matrices). Give both for every frame or for none.
        """
        if set(images) != set(self.procs):
            raise ValueError(f"expected images of {sorted(self.procs)}, got {sorted(images)}")
        given = sim_step is not None
        if given != (matrices is not None) or (self.n_frames and given != bool(self.steps)):
            raise ValueError("give the step and the camera matrices for every frame or for none")
        if given:
            if set(matrices) != set(self.procs):
                raise ValueError(f"expected camera matrices of {sorted(self.procs)}, got {sorted(matrices)}")
            self.steps.append(int(sim_step))
            for name, m in matrices.items():
                for key in ("intrinsics", "world_to_camera"):
                    self.matrices[name][key].append(np.asarray(m[key], dtype=np.float64).tolist())
        for name, proc in self.procs.items():
            img = np.ascontiguousarray(images[name], dtype=np.uint8)
            if img.shape != (*self.size, 3):
                raise ValueError(f"{name}: image {img.shape}, expected {(*self.size, 3)}")
            try:
                proc.stdin.write(img.tobytes())
            except BrokenPipeError:
                proc.wait()
                raise RuntimeError(f"ffmpeg stopped while encoding {self.paths[name]}: {self._message(name)}")
        self.n_frames += 1

    def _message(self, name):
        self.errs[name].seek(0)
        return self.errs[name].read().decode(errors="replace").strip()

    def close(self):
        """Finish every file; returns the record of the videos (settings, ffmpeg version, per camera sha256)."""
        files = {}
        for name, proc in self.procs.items():
            proc.stdin.close()
            code = proc.wait()
            message = self._message(name)
            self.errs[name].close()
            if code != 0:
                raise RuntimeError(f"ffmpeg failed on {self.paths[name]} (exit {code}): {message}")
            data = self.paths[name].read_bytes()
            files[name] = {"path": str(self.paths[name].relative_to(self.directory.parent)),
                           "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "probe": probe(self.paths[name])}
        cameras_file = None
        if self.steps:
            path = self.directory / CAMERAS_FILE
            body = {"axes": "OpenCV (x right, y down, z forward); K with pixel centres at integer coordinates; "
                            "world_to_camera maps world points to camera points; float64",
                    "sim_step": self.steps, "cameras": self.matrices}
            data = (json.dumps(body, separators=(",", ":")) + "\n").encode()
            path.write_bytes(data)
            cameras_file = {"path": str(path.relative_to(self.directory.parent)),
                            "sha256": hashlib.sha256(data).hexdigest()}
        return {"settings": dict(SETTINGS), "ffmpeg_version": ffmpeg_version(self.ffmpeg), "fps": self.fps,
                "n_frames": self.n_frames, "image_size": {"height": self.size[0], "width": self.size[1]},
                "frame_time": "video frame i is the state at the end of policy step i, t = (i + 1) / fps: the first "
                              "frame is the first positive step of the format 2.0 grid, the start state is not a frame; "
                              "the images are the policy's, with the row's sensor noise",
                "files": files, "cameras_file": cameras_file}

    def abort(self):
        for name, proc in self.procs.items():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            self.errs[name].close()


def file_sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class StepImages:
    """The policy's images without loss: per camera one uint8 .npy of shape (policy steps, H, W, 3).

    Row p is the image rendered at the start of policy step p, the one the policy reads, sensor noise included; the
    videos are lossy (AV1) and have no frame for step 0. Rows are written into a memory-mapped file as the episode
    runs, so the episode never holds its images, and `close` refuses a file with a step left unwritten.
    """

    def __init__(self, directory, cameras, n_steps, size):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.n_steps, self.size = int(n_steps), tuple(size)
        self.written = np.zeros(self.n_steps, dtype=bool)
        self.paths, self.arrays = {}, {}
        for name in cameras:
            path = self.directory / f"{name.split('.')[-1]}.npy"
            if path.exists():
                raise FileExistsError(f"{path} exists; an episode's images are written once")
            self.paths[name] = path
            self.arrays[name] = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8,
                                                          shape=(self.n_steps, *self.size, 3))

    def write(self, step, images):
        """The images of policy step `step`: camera name -> H x W x 3 uint8."""
        if set(images) != set(self.arrays):
            raise ValueError(f"expected images of {sorted(self.arrays)}, got {sorted(images)}")
        if not 0 <= step < self.n_steps:
            raise IndexError(f"policy step {step} is outside 0 to {self.n_steps - 1}")
        for name, arr in self.arrays.items():
            img = np.asarray(images[name])
            if img.dtype != np.uint8 or img.shape != (*self.size, 3):
                raise ValueError(f"{name}: image {img.dtype} {img.shape}, expected uint8 {(*self.size, 3)}")
            arr[step] = img
        self.written[step] = True

    def close(self):
        """Flush every file; returns the record of the images (row meaning, per camera path, shape, sha256)."""
        missing = np.flatnonzero(~self.written)
        if missing.size:
            raise RuntimeError(f"{missing.size} policy steps have no images, the first {int(missing[0])}")
        files = {}
        for name, arr in self.arrays.items():
            arr.flush()
            files[name] = {"path": str(self.paths[name].relative_to(self.directory.parent)), "dtype": "uint8",
                           "shape": list(arr.shape), "sha256": None, "bytes": None}
        self.arrays = {}
        for name, f in files.items():
            f["sha256"], f["bytes"] = file_sha256(self.paths[name]), self.paths[name].stat().st_size
        return {"rows": "policy step p: the image rendered at the start of step p, which the policy reads (sensor "
                        "noise included); video frame p - 1 shows the same state, AV1-encoded",
                "files": files}
