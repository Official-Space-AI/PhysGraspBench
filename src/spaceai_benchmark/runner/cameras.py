"""Front and wrist RGB cameras on Newton 1.8.0's ray-traced camera sensor.

`newton.sensors.SensorCamera` traces a bundle of camera-space rays per camera. The design's "supersample 3"
(9 rays per pixel) is the sensor's own SSAA with a 9-sample bundle (a centre ray and eight on a ring), averaged on
the GPU, so the image comes out at 320 x 320 without a host-side box average. Same ray count as a 3 x 3 grid,
different sample positions.

`CameraRig` is what every task's cameras share: poses, rays, timing, the noise of the sensor. What the pictures show, and in which
colours and light, is a task's own: tofu_cameras.py for PG-T1 to PG-T3. The arm is drawn when the run has a joint plan, posed from
that plan before each picture. Poses are the scene's, turned into the runner's frame (see `front_pose`).
"""

import math
import struct
import zlib

import numpy as np

from .. import scene as scene_spec
from . import gripper

# Design 1-0 `cameras` (rgb.front, rgb.wrist), 320 x 320 RGB; fov is vertical, the images are square.
FRONT = {"name": "rgb.front", "width": 320, "height": 320, "fov_deg": 45.0,
         "azimuth_deg": 80.0, "elevation_deg": 35.0, "standoff_m": 0.45,
         # Aim point: halfway between the grasp and the place point, 0.091 m above the plate (design target z 0.020
         # over the plate floor at -0.071, halfway between the plate and the lifted object's centre).
         "aim_height_m": 0.091}
WRIST = {"name": "rgb.wrist", "width": 320, "height": 320, "fov_deg": 70.0,
         # In the tool0 frame, xyzw (scene.py, CAMERAS).
         "offset_m": (0.075, 0.0, 0.0), "rot_quat_xyzw": (0.7010574, 0.7010574, 0.092296, 0.092296)}
# Design 1-0 lighting: one directional light with shadows, per-row azimuth in [0, 2 pi) and elevation in [55, 80] deg.
# The timing runs use one fixed draw inside that band.
LIGHT_AZIMUTH_RAD = 1.0
LIGHT_ELEVATION_DEG = 67.5


def design_to_runner(v):
    """A design-frame vector in the runner's frame.

    The design closes along base x and carries along +x; the runner closes along world y and carries along +y.
    So the runner frame is the base frame turned +90 deg about z: (x, y, z) -> (-y, x, z).
    """
    x, y, z = (float(c) for c in v)
    return np.array([-y, x, z])


def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)):
    """Camera-to-world quaternion (x, y, z, w) of a camera at `pos` looking at `target`.

    Newton's camera convention: the camera looks along its local -z, +x is image right, +y is image up.
    """
    fwd = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, dtype=float))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    return gripper.quat_from_matrix(np.column_stack([right, cam_up, -fwd]))


def front_pose(grasp_xy, carry_m, spec=FRONT):
    """World position and quaternion of the front camera, and its aim point (runner frame, plate at z = 0)."""
    az, el = math.radians(spec["azimuth_deg"]), math.radians(spec["elevation_deg"])
    off_design = spec["standoff_m"] * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    target = np.array([grasp_xy[0], grasp_xy[1] + 0.5 * carry_m, spec["aim_height_m"]])
    pos = target + design_to_runner(off_design)
    return pos, look_at_quat(pos, target), target


def wrist_pose(tool0_p, tool0_q, spec=WRIST):
    """World pose of the wrist camera: the mount offset and rotation applied in the tool0 frame."""
    r_t = gripper.matrix_from_quat(tool0_q)
    pos = np.asarray(tool0_p, dtype=float) + r_t @ np.asarray(spec["offset_m"], dtype=float)
    r = r_t @ gripper.matrix_from_quat(spec["rot_quat_xyzw"])
    return pos, gripper.quat_from_matrix(r)


# Newton's camera axes (x right, y up, looking along -z) to OpenCV's (x right, y down, z forward).
GL_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def opencv_intrinsics(spec):
    """K of a camera as format 2.0 states it: OpenCV pinhole, pixel centres at integer coordinates.

    Newton's pinhole rays (camera_utils.compute_camera_rays_pinhole, 1.8.0) go through pixel px at
    (px + 0.5) / width - 0.5 of the image, with tan(fov / 2) the half height at depth 1 and the vertical fov, so
    fx = fy = (height / 2) / tan(fov / 2) and the principal point is the image centre minus half a pixel.
    """
    f = 0.5 * spec["height"] / math.tan(0.5 * math.radians(spec["fov_deg"]))
    return np.array([[f, 0.0, 0.5 * spec["width"] - 0.5], [0.0, f, 0.5 * spec["height"] - 0.5], [0.0, 0.0, 1.0]])


def opencv_world_to_camera(pos, quat_xyzw):
    """4 x 4 world-to-camera transform in OpenCV axes, in float64, from the camera-to-world pose given to Newton."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    r_cw = gripper.matrix_from_quat(q / np.linalg.norm(q))
    r = GL_TO_OPENCV @ r_cw.T
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, -r @ np.asarray(pos, dtype=np.float64)
    return out


def light_direction(azimuth_rad=LIGHT_AZIMUTH_RAD, elevation_deg=LIGHT_ELEVATION_DEG):
    """Unit direction the light travels (pointing down), with the azimuth in the base frame."""
    el = math.radians(elevation_deg)
    d = np.array([math.cos(el) * math.cos(azimuth_rad), math.cos(el) * math.sin(azimuth_rad), -math.sin(el)])
    return design_to_runner(d)


def rgb_from_packed(color_hw):
    """(H, W) packed RGBA uint32 (byte 0 = R) -> (H, W, 3) uint8."""
    arr = np.ascontiguousarray(color_hw)
    return np.ascontiguousarray(arr.view(np.uint8).reshape(arr.shape[0], arr.shape[1], 4)[..., :3])


def png_bytes(rgb):
    """A minimal 8-bit RGB PNG of an (H, W, 3) uint8 array (without Pillow)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[i].tobytes() for i in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class CameraRig:
    """The two cameras on one `SensorCamera`; renders both at a policy step and reads the images back. A child gives the look:
    `background`, `paint`, `set_light` and `trace`.

    `spp` is the number of rays per pixel (1, or 9 for supersample 3, resolved by SSAA).
    GPU time of each render is taken with CUDA events, so it is the render's own time even though the host
    queues the render behind the simulation substeps.
    """

    both_sides = False  # draw the back of a surface too; needed for open sheets
    background = 0xFF000000     # packed ABGR: what no surface covers

    def __init__(self, scene, grasp_xy, carry_m, spp=9, shadows=True, row=None, textures=False, front=FRONT, beside=None):
        """`beside`: another rig of the same cameras, whose rays this one shares (together.py)."""
        import warp as wp

        from newton.sensors import SensorCamera

        self.light = light_direction()
        self.noise_seed = None
        if row is not None:
            swing = row["front_camera"]
            front = dict(front, azimuth_deg=front["azimuth_deg"] + math.degrees(swing["azimuth_rad"]),
                         elevation_deg=swing["elevation_deg"], standoff_m=swing["standoff_m"])
            self.light = light_direction(**row["light"])
            self.noise_seed = row["noise_seed"]
        self.wp = wp
        model = scene.model
        self.model = model
        self.device = model.device
        self.spp = int(spp)
        self.shadows = bool(shadows)
        self.textures = bool(textures)
        self.scene = scene
        self.paint()

        aa = SensorCamera.AntiAliasing.SSAA if self.spp > 1 else SensorCamera.AntiAliasing.NONE
        self.config = SensorCamera.RenderConfig(enable_shadows=self.shadows, enable_textures=self.textures,
                                                enable_backface_culling=not self.both_sides, anti_aliasing=aa)
        clear = SensorCamera.ClearData(clear_color=self.background)
        self.sensor = SensorCamera(model, default_clear_data=clear, default_render_config=self.config,
                                   load_textures=self.textures)
        self.set_light()
        self.world_indices = wp.array([0], dtype=wp.int32, device=self.device)

        self.front_p, self.front_q, self.front_target = front_pose(grasp_xy, carry_m, front)
        self.specs = (front, WRIST)
        self.rays, self.color, self.xform = {}, {}, {}
        for spec in self.specs:
            n = spec["name"]
            self.rays[n] = beside.rays[n] if beside else SensorCamera.compute_camera_rays_pinhole(
                spec["width"], spec["height"], camera_fov=math.radians(spec["fov_deg"]), sample_count=self.spp,
                device=self.device)
            self.color[n] = self.sensor.allocate_image_color(1, spec["width"], spec["height"])
            self.xform[n] = wp.zeros(1, dtype=wp.transformf, device=self.device)
        self._set_xform(FRONT["name"], self.front_p, self.front_q)
        self.render_gpu_ms = []
        self._ev = None
        if self.device.is_cuda and not beside:
            self._ev = (wp.Event(self.device, enable_timing=True), wp.Event(self.device, enable_timing=True))

    def paint(self):
        """Give the shapes and the object's surface their colours."""
        raise NotImplementedError

    def set_light(self):
        """Light the scene along `self.light`, the row's."""
        raise NotImplementedError

    def trace(self, state):
        """Trace both images into `self.color` (queued)."""
        raise NotImplementedError

    def _set_xform(self, name, p, q):
        self.xform[name].assign(np.array([[*p, *q]], dtype=np.float32))

    def set_config(self, spp, shadows):
        """Switch the rays per pixel and the shadows (the render kernel is compiled once per setting)."""
        from newton.sensors import SensorCamera

        self.spp, self.shadows = int(spp), bool(shadows)
        aa = SensorCamera.AntiAliasing.SSAA if self.spp > 1 else SensorCamera.AntiAliasing.NONE
        self.config = SensorCamera.RenderConfig(enable_shadows=self.shadows, enable_textures=self.textures,
                                                enable_backface_culling=not self.both_sides, anti_aliasing=aa)
        self.set_light()
        for spec in self.specs:
            self.rays[spec["name"]] = SensorCamera.compute_camera_rays_pinhole(
                spec["width"], spec["height"], camera_fov=math.radians(spec["fov_deg"]), sample_count=self.spp,
                device=self.device)

    def bench(self, state, tool0_p, tool0_q, settings, n):
        """Render both cameras `n` times per (spp, shadows) setting on one state; GPU and wall time per render pair.

        Wall time is per call of `render` with the read-back, after a device sync, so it includes the launches,
        the image copy to the host and the unpacking. The first render of each setting (kernel build or load) is
        timed apart.
        """
        import time

        wp = self.wp
        keep = (self.spp, self.shadows, list(self.render_gpu_ms))
        out = []
        for spp, shadows in settings:
            self.set_config(spp, shadows)
            wp.synchronize_device(self.device)
            t0 = time.perf_counter()
            self.render(state, tool0_p, tool0_q)
            first_s = time.perf_counter() - t0
            self.render_gpu_ms = []
            walls = []
            for _ in range(int(n)):
                wp.synchronize_device(self.device)
                t0 = time.perf_counter()
                self.render(state, tool0_p, tool0_q)
                walls.append(time.perf_counter() - t0)
            g = np.asarray(self.render_gpu_ms)
            w = np.asarray(walls) * 1e3
            row = {"rays_per_pixel": spp, "shadows": shadows, "n": int(n), "first_render_s": first_s,
                   "wall_ms_two_cameras_mean": float(w.mean()), "wall_ms_two_cameras_p50": float(np.median(w))}
            if g.size:
                row.update({"gpu_ms_two_cameras_mean": float(g.mean()), "gpu_ms_two_cameras_p50": float(np.median(g)),
                            "gpu_ms_two_cameras_max": float(g.max())})
            out.append(row)
        self.set_config(keep[0], keep[1])
        self.render_gpu_ms = keep[2]
        return out

    def record(self):
        """What the run record keeps about the cameras."""
        return {
            "sensor": "newton.sensors.SensorCamera (Newton 1.8.0 ray tracer)",
            "rays_per_pixel": self.spp, "anti_aliasing": "SSAA" if self.spp > 1 else "none",
            "shadows": self.shadows, "textures": self.textures,
            "cameras": [{**{k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()}} for spec in self.specs],
            "front_pos_m": self.front_p.tolist(), "front_quat_xyzw": self.front_q.tolist(),
            "front_target_m": self.front_target.tolist(),
            "light_direction": self.light.tolist(),
        }

    def arm_drawn(self):
        return ", UR7e arm from the joint plan" if self.scene.arm_body else "; no arm (no joint plan)"

    def matrices(self, tool0_p, tool0_q):
        """Per camera, K and the OpenCV world-to-camera transform at this tool0 pose (format 2.0 `camera.<camera>`)."""
        poses = {self.specs[0]["name"]: (self.front_p, self.front_q), WRIST["name"]: wrist_pose(tool0_p, tool0_q)}
        return {spec["name"]: {"intrinsics": opencv_intrinsics(spec),
                               "world_to_camera": opencv_world_to_camera(*poses[spec["name"]])} for spec in self.specs}

    def render(self, state, tool0_p, tool0_q, read_back=True, step=None, arm_q=None):
        """Render both cameras from `state` (queued after whatever is on the stream); return name -> HxWx3 uint8.

        `arm_q`: joint values of the drawn arm at this instant, if the scene has one.
        """
        wp = self.wp
        self.aim(state, tool0_p, tool0_q, arm_q)
        if self._ev is not None:
            wp.record_event(self._ev[0])
        self.model.bvh_refit_shapes(state)
        self.model.bvh_refit_particles(state)
        self.trace(state)
        if self._ev is not None:
            wp.record_event(self._ev[1])
        if not read_back:
            return None
        out = self.finish(self.read(), step)
        if self._ev is not None:
            self.render_gpu_ms.append(float(wp.get_event_elapsed_time(self._ev[0], self._ev[1])))
        return out

    def aim(self, state, tool0_p, tool0_q, arm_q=None):
        """Put the arm and the wrist camera where they are in this image."""
        if arm_q is not None:
            self.scene.set_arm(state, arm_q)
        p, q = wrist_pose(tool0_p, tool0_q)
        self._set_xform(WRIST["name"], p, q)

    def read(self):
        """The packed pixels of both images (waits for the GPU)."""
        return [self.color[spec["name"]].numpy()[0] for spec in self.specs]

    def finish(self, packed, step=None):
        """name -> HxWx3 uint8 of the pixels `read` gave, with the noise of policy step `step`."""
        out = {spec["name"]: rgb_from_packed(p) for spec, p in zip(self.specs, packed)}
        if self.noise_seed is not None and step is not None:
            for camera, spec in enumerate(scene_spec.CAMERAS):
                rgb = out[spec.name]
                rng = np.random.default_rng([self.noise_seed, step, camera])
                luma = rng.normal(0.0, spec.noise_luma_sigma_levels, size=(*rgb.shape[:2], 1))
                out[spec.name] = np.clip(np.rint(rgb + luma), 0, 255).astype(np.uint8)
        return out
