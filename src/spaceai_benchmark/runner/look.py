"""Light, colours, textures, gripper and arm of the camera pictures of PG-T1 to PG-T3 (tofu_cameras.py).

What Newton 1.8.0's ray-traced camera sensor allows, and what this uses:

- Any number of directional lights, each with its own colour. `light` sets the row's light and a weaker one without shadows.
- Rays that start anywhere. With them `trace` draws the shadow of the row's light, one outline, or a soft edge if the light is given a size.
- Ambient light from above and below (`SensorCamera.set_ambient_light`). It has no direction and knows no corners.
- Textures on every shape, primitives included: an image laid on the shape along its own axes, repeated every so many metres
  (`dress`).
- Smooth shading of meshes from normals at their corners (`mesh`).

Not possible with this sensor: reflections and gloss, see-through materials, light that bounces from surface to surface, a
picture as background (one colour only), blur of the lens.

More than one light and textures on primitives have no public function in Newton 1.8.0; `light` and `dress` set the sensor's
own arrays for it, as `SensorCamera.assign_checkerboard_material` and `create_default_light` do. The version is pinned.
"""

import dataclasses
import functools
import math

import numpy as np

SIZE_DEG = 0.0              # half angle of the main light as a surface sees it: 0 is one sharp outline, the sun has 0.27
TILE = 9                    # pixels that share out the lamp's points
SHADOW = 0.0                # what a shadowed place keeps of the main light; ambient and fill light stay, so it is grey
KEY_RGB = (0.55, 0.54, 0.52)        # linear; a little warm
FILL_RGB = (0.20, 0.205, 0.215)     # linear, no shadows; a little cool
FILL_ELEVATION_DEG = 35.0
SKY_RGB, GROUND_RGB = (0.37, 0.375, 0.385), (0.29, 0.285, 0.28)      # linear, ambient from above and from below
BACKGROUND = 0xFFC0C5C6     # packed ABGR: what no surface covers


@dataclasses.dataclass(frozen=True)
class Material:
    """`srgb` times `pattern`, an image in [0, 1] whose repeat is `size_m` on the shape; without a pattern the plain colour."""

    srgb: tuple
    pattern: str = None
    size_m: float = 0.5


MATERIALS = {
    "panel": Material((0.80, 0.81, 0.82), "powder", 0.20),           # powder-coated sheet: the robot's table and mounting plate
    "pad": Material((0.25, 0.26, 0.27)),                             # rubber pads
    "gripper": Material((0.42, 0.435, 0.46)),                        # finger links
    "gripper_base": Material((0.34, 0.35, 0.37)),
    "arm": Material((0.78, 0.79, 0.80)),
}


# ----- Patterns: made here from random numbers with fixed seeds, no outside pictures -----


def _smooth_noise(n, cells, rng):
    """[n, n] noise in about [-1, 1] that repeats at its edges, with `cells` (along rows, along columns) bumps on a side."""
    k = [np.minimum(np.arange(n), n - np.arange(n))] * 2
    f = np.exp(-0.5 * ((k[0][:, None] / (cells[0] / 2.0)) ** 2 + (k[1][None, :] / (cells[1] / 2.0)) ** 2))
    x = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * f).real
    x -= x.mean()
    return x / (2.5 * x.std())


@functools.lru_cache(maxsize=None)
def pattern(name, n=1024):
    """uint8 [n, n, 3], brightest near 1: a factor on a material's colour."""
    rng = np.random.default_rng([20261229, sum(map(ord, name))])
    if name != "powder":
        raise KeyError(name)
    x = 0.970 + 0.014 * _smooth_noise(n, (300, 300), rng)
    return np.repeat(np.clip(np.rint(255.0 * x), 0, 255).astype(np.uint8)[..., None], 3, axis=2)


# ----- Meshes -----


def split_corners(v, f, crease_deg=35.0):
    """(vertices, triangles, normals) for smooth shading: at each corner the mean normal of the triangles there that turn
    less than `crease_deg` from its own; corners are kept apart, so edges sharper than that stay edges."""
    v, f = np.asarray(v, dtype=float), np.asarray(f).reshape(-1, 3)
    p = v[f]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(n, axis=1)
    keep = area > 1.0e-14
    f, p, n, area = f[keep], p[keep], n[keep] / area[keep, None], area[keep]
    corner, face = f.reshape(-1), np.repeat(np.arange(len(f)), 3)
    order = np.argsort(corner, kind="stable")
    first = np.searchsorted(corner[order], corner)
    count = np.bincount(corner, minlength=len(v))[corner]
    mine = np.repeat(np.arange(len(corner)), count)
    other = order[np.repeat(first, count) + np.arange(len(mine)) - np.repeat(np.cumsum(count) - count, count)]
    a, b = n[face[mine]], n[face[other]]
    w = np.where(np.einsum("ij,ij->i", a, b) > math.cos(math.radians(crease_deg)), area[face[other]], 0.0)
    out = np.stack([np.bincount(mine, w * b[:, k], minlength=len(corner)) for k in range(3)], axis=1)
    return p.reshape(-1, 3), np.arange(len(corner)).reshape(-1, 3), out / np.linalg.norm(out, axis=1, keepdims=True)


def mesh(v, f, crease_deg=35.0):
    """A newton.Mesh that is only drawn, shaded smoothly (`split_corners`)."""
    import newton

    v, f, normals = split_corners(v, f, crease_deg)
    return newton.Mesh(np.asarray(v, dtype=np.float32), np.asarray(f, dtype=np.int32).reshape(-1), normals=normals.astype(np.float32),
                       compute_inertia=False)


# ----- On a camera rig -----


def _textures(rig):
    """The sensor's private render context, with textures switched on for this rig."""
    rig.textures = True
    rig.config = dataclasses.replace(rig.config, enable_textures=True)
    return rig.sensor._render_context


def dress(rig, materials: dict):
    """Give shapes of the rig's model a material: {name in MATERIALS or a Material: shape indices}. The other shapes keep
    theirs. A mesh with its own picture keeps that: give it only its colour, by a Material without a pattern."""
    import warp as wp

    from newton._src.sensors.sensor_camera_render.types import TextureData

    context, model = _textures(rig), rig.model
    colors, ids = model.shape_color.numpy(), context._shape_texture_ids.numpy()
    for material, shapes in materials.items():
        m = MATERIALS[material] if isinstance(material, str) else material
        shapes = np.atleast_1d(np.asarray(shapes, dtype=np.int64))
        colors[shapes] = m.srgb
        if m.pattern is None:
            continue
        image = pattern(m.pattern)
        data = TextureData()
        data.texture = wp.Texture2D(np.dstack([image, np.full(image.shape[:2], 255, np.uint8)]),
                                    filter_mode=wp.TextureFilterMode.LINEAR, address_mode=wp.TextureAddressMode.WRAP,
                                    normalized_coords=True, dtype=wp.uint8, num_channels=4, device=rig.device)
        data.repeat = wp.vec2f(1.0 / m.size_m, 1.0 / m.size_m)
        ids[shapes] = len(context._texture_data_source)
        context._texture_data_source.append(data)
    model.shape_color = wp.array(colors.astype(np.float32), dtype=wp.vec3, device=rig.device)
    context._texture_data = wp.array(context._texture_data_source, dtype=TextureData, device=rig.device)
    context._shape_texture_ids = wp.array(ids, dtype=wp.int32, device=rig.device)


def robot(rig):
    """The gripper's, the pads' and the arm's colours."""
    links = list(rig.scene.link_shape)
    dress(rig, {k: v for k, v in {"gripper_base": links[:1], "gripper": links[1:], "pad": list(rig.scene.pad_shape),
                                  "arm": list(rig.scene.arm_shape)}.items() if v})


def _across(d):
    """Two unit vectors across the unit vector d and each other."""
    a = np.cross(d, (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0))
    a /= np.linalg.norm(a)
    return a, np.cross(d, a)


@functools.lru_cache(maxsize=8)
def disc(n):
    """[TILE, n, 2] points on the lamp as seen from a surface: n for each pixel of a block of 3 x 3, spread evenly, and even too
    when the block is taken as one. Fixed numbers, so that the same scene gives the same picture."""
    t, i = np.arange(TILE)[:, None], np.arange(n)[None]
    order = np.array([0, 5, 7, 4, 6, 2, 8, 1, 3])[:, None]          # neighbours in the block lie far apart on the lamp
    r = np.sqrt((i + (order + 0.5) / TILE) / n)
    phi = 2.0 * math.pi * ((i * TILE + order) * 0.6180339887498949 % 1.0)
    return np.stack([r * np.cos(phi), r * np.sin(phi)], axis=2)


def light(rig, key=None, fill=None, key_rgb=KEY_RGB, fill_rgb=FILL_RGB, sky_rgb=SKY_RGB, ground_rgb=GROUND_RGB,
          size_deg=None):
    """Light the rig's scene for `trace`. The main light casts one shadow; `size_deg` (`SIZE_DEG` if None) above 0
    gives that a soft edge. `key`: the direction the main light travels, the row's `rig.light` if None. `fill`: that of the light
    without shadows; if None it comes from the other side, low. Call it again when the row's light changes."""
    import warp as wp

    from newton._src.sensors.sensor_camera_render.types import LightType

    key = np.asarray(rig.light if key is None else key, dtype=float)
    if fill is None:
        level = -key[:2] / max(np.linalg.norm(key[:2]), 1.0e-9)
        e = math.radians(FILL_ELEVATION_DEG)
        fill = np.array([*(math.cos(e) * level), -math.sin(e)])
    ways = np.stack([v / np.linalg.norm(v) for v in (key, np.asarray(fill, dtype=float))])
    n, context, dev = len(ways), rig.sensor._render_context, rig.device
    context._lights_active = wp.array([True] * n, dtype=wp.bool, device=dev)
    context._lights_type = wp.array([LightType.DIRECTIONAL] * n, dtype=wp.int32, device=dev)
    context._lights_cast_shadow = wp.array([False] * n, dtype=wp.bool, device=dev)
    context._lights_position = wp.zeros(n, dtype=wp.vec3f, device=dev)
    context._lights_orientation = wp.array(ways.astype(np.float32), dtype=wp.vec3f, device=dev)
    context._lights_color = wp.array(np.array([key_rgb, fill_rgb], dtype=np.float32), dtype=wp.vec3f, device=dev)
    rig.sensor.set_ambient_light(sky_rgb, ground_rgb)
    rig.lamp = {"key": ways[0], "fill": ways[1], "key_rgb": key_rgb, "fill_rgb": fill_rgb, "sky_rgb": sky_rgb, "ground_rgb": ground_rgb,
                "size": math.tan(math.radians(SIZE_DEG if size_deg is None else size_deg))}


# ----- The picture -----
#
# The sensor's own shadow has one outline for each light. Here each camera ray sends one ray from where it lands to the main light, as
# the sensor does; if the light has a size, to its own point of it, and the pixels of a block of 3 x 3 share out 81 points among them.
# Rays may start anywhere in Newton's sensor, so it traces these too; only the sums are done here.


def trace(rig, state):
    """Trace both images (queued) into `rig.color`."""
    import warp as wp

    plain = dataclasses.replace(rig.config, enable_shadows=False, anti_aliasing=type(rig.config.anti_aliasing).NONE)
    aim, sums, blend = _kernels()
    lamp, dev = rig.lamp, rig.device
    a, b = _across(lamp["key"])
    v = {k: wp.vec3f(*map(float, x)) for k, x in (("to", -lamp["key"]), ("a", a), ("b", b), ("from_fill", -lamp["fill"]),
                                                  *((k, lamp[k]) for k in ("key_rgb", "fill_rgb", "sky_rgb", "ground_rgb")))}
    clear = rig.sensor.default_clear_data.clear_color
    ground = wp.vec3f(*[_linear((clear >> s & 255) / 255.0) for s in (0, 8, 16)])
    for i, spec in enumerate(rig.specs):
        name, h, w, s = spec["name"], spec["height"], spec["width"], rig.spp
        m = _memory(str(dev), h, w, s)
        rays = rig.rays[name].reshape((h, w * s, 1, 2))             # each ray as a pixel of its own
        rig.sensor.update(state, rig.xform[name], rays, hdr_color_image=m["hdr"], depth_image=m["depth"], normal_image=m["normal"],
                          world_indices=rig.world_indices, render_config=plain, sync_deformables=i == 0)
        if rig.shadows:
            wp.launch(aim, dim=(h, w * s), device=dev, outputs=[m["rays"]],
                      inputs=[rays, rig.xform[name], m["depth"], m["normal"], s, v["to"], v["a"], v["b"], m["disc"], lamp["size"]])
            rig.sensor.update(state, m["still"], m["rays"], depth_image=m["blocked"], world_indices=rig.world_indices,
                              render_config=plain, sync_deformables=False)
        else:
            m["blocked"].zero_()
        wp.launch(sums, dim=(h, w), device=dev, outputs=[m["lit"], m["loss"], m["share"], m["face"]],
                  inputs=[rays, rig.xform[name], m["hdr"], m["depth"], m["normal"], m["blocked"], s, v["to"], v["from_fill"],
                          v["key_rgb"], v["fill_rgb"], v["sky_rgb"], v["ground_rgb"], ground, 1.0 - SHADOW])
        wp.launch(blend, dim=(h, w), device=dev, inputs=[m["lit"], m["loss"], m["share"], m["face"], lamp["size"] > 0.0], outputs=[rig.color[name]])


def _linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


@functools.lru_cache(maxsize=8)
def _memory(device, h, w, s):
    """What one image needs on the card between the steps. All rigs of a size share it: their images are drawn one after another."""
    import warp as wp

    def room(dtype, *shape):
        return wp.zeros(shape, dtype=dtype, device=device)

    return {"hdr": room(wp.vec3f, 1, h, w * s), "normal": room(wp.vec3f, 1, h, w * s), "depth": room(wp.float32, 1, h, w * s),
            "blocked": room(wp.float32, 1, h, w * s), "rays": room(wp.vec3f, h, w * s, 1, 2),
            "lit": room(wp.vec3f, h, w), "loss": room(wp.vec3f, h, w), "share": room(wp.float32, h, w), "face": room(wp.vec4f, h, w),
            "still": wp.array([wp.transform_identity()], dtype=wp.transformf, device=device),
            "disc": wp.array(disc(s).astype(np.float32), dtype=wp.vec2f, device=device)}


@functools.lru_cache(maxsize=1)
def _kernels():
    import warp as wp

    @wp.func
    def weight(c: wp.vec3f):
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    @wp.func
    def shown(c: wp.float32):               # linear to sRGB, cut to a byte as the sensor does
        s = wp.where(c <= 0.0031308, 12.92 * c, 1.055 * wp.pow(wp.max(c, 1.0e-6), 1.0 / 2.4) - 0.055)
        return wp.uint32(wp.clamp(s, 0.0, 1.0) * 255.0)

    @wp.kernel(enable_backward=False)
    def aim(rays: wp.array4d(dtype=wp.vec3f), pose: wp.array(dtype=wp.transformf), depth: wp.array3d(dtype=wp.float32),
            normal: wp.array3d(dtype=wp.vec3f), samples: int, to: wp.vec3f, a: wp.vec3f, b: wp.vec3f,
            points: wp.array2d(dtype=wp.vec2f), size: float, out: wp.array4d(dtype=wp.vec3f)):
        """From where each camera ray lands to its own point of the lamp. No direction, no ray: past the scene, or facing away."""
        y, j = wp.tid()
        d, n = depth[0, y, j], normal[0, y, j]
        out[y, j, 0, 1] = wp.vec3f(0.0)
        if d <= 0.0 or wp.dot(n, to) <= 0.0:
            return
        at = wp.transform_point(pose[0], rays[y, j, 0, 0]) + d * wp.transform_vector(pose[0], rays[y, j, 0, 1])
        p = size * points[(j // samples) % 3 + 3 * (y % 3), j % samples]
        out[y, j, 0, 0] = at + 1.0e-4 * n
        out[y, j, 0, 1] = wp.normalize(to + p[0] * a + p[1] * b)

    @wp.kernel(enable_backward=False)
    def sums(rays: wp.array4d(dtype=wp.vec3f), pose: wp.array(dtype=wp.transformf), hdr: wp.array3d(dtype=wp.vec3f),
             depth: wp.array3d(dtype=wp.float32), normal: wp.array3d(dtype=wp.vec3f), blocked: wp.array3d(dtype=wp.float32),
             samples: int, to: wp.vec3f, from_fill: wp.vec3f, key: wp.vec3f, fill: wp.vec3f, sky: wp.vec3f, ground: wp.vec3f,
             clear: wp.vec3f, dark: float, lit: wp.array2d(dtype=wp.vec3f), loss: wp.array2d(dtype=wp.vec3f),
             share: wp.array2d(dtype=wp.float32), face: wp.array2d(dtype=wp.vec4f)):
        """A pixel's light without shadow, what full shadow takes from it, the share of that it loses, and the plane it shows."""
        y, x = wp.tid()
        total, most, got, whole = wp.vec3f(0.0), wp.vec3f(0.0), float(0.0), float(0.0)
        plane, one = wp.vec4f(0.0), wp.bool(True)
        for i in range(samples):
            j = x * samples + i
            d, n = depth[0, y, j], normal[0, y, j]
            if d <= 0.0:
                total += clear
                one = False
                continue
            up, straight = 0.5 * (n[2] + 1.0), wp.max(0.0, wp.dot(n, to))
            of_key = straight * key
            every = up * sky + (1.0 - up) * ground + wp.max(0.0, wp.dot(n, from_fill)) * fill + of_key
            c = hdr[0, y, j]
            takes = dark * wp.vec3f(c[0] * of_key[0] / every[0], c[1] * of_key[1] / every[1], c[2] * of_key[2] / every[2])
            total += c
            most += takes
            whole += weight(takes)
            if blocked[0, y, j] > 0.0:
                got += weight(takes)
            at = wp.transform_point(pose[0], rays[y, j, 0, 0]) + d * wp.transform_vector(pose[0], rays[y, j, 0, 1])
            if i == 0:
                plane = wp.vec4f(n[0], n[1], n[2], wp.dot(n, at))
            elif n[0] * plane[0] + n[1] * plane[1] + n[2] * plane[2] < 0.97 or wp.abs(
                    plane[0] * at[0] + plane[1] * at[1] + plane[2] * at[2] - plane[3]) > 1.0e-3:
                one = False
        lit[y, x] = total / float(samples)
        loss[y, x] = most / float(samples)
        share[y, x] = wp.where(whole > 0.0, got / wp.max(whole, 1.0e-9), 0.0)
        face[y, x] = wp.where(one and whole > 0.0, plane, wp.vec4f(0.0))

    @wp.kernel(enable_backward=False)
    def blend(lit: wp.array2d(dtype=wp.vec3f), loss: wp.array2d(dtype=wp.vec3f), share: wp.array2d(dtype=wp.float32),
              face: wp.array2d(dtype=wp.vec4f), soft: wp.bool, out: wp.array3d(dtype=wp.uint32)):
        """The share of shadow, averaged over the pixels around that show the same surface, and the packed colour."""
        y, x = wp.tid()
        f = face[y, x]
        mean = float(share[y, x])
        if soft and f[0] * f[0] + f[1] * f[1] + f[2] * f[2] > 0.5:
            total, count = float(0.0), float(0.0)
            for v in range(wp.max(y - 1, 0), wp.min(y + 2, lit.shape[0])):
                for u in range(wp.max(x - 1, 0), wp.min(x + 2, lit.shape[1])):
                    g = face[v, u]
                    if f[0] * g[0] + f[1] * g[1] + f[2] * g[2] > 0.97 and wp.abs(f[3] - g[3]) < 2.0e-3:
                        total += share[v, u]
                        count += 1.0
            mean = total / count
        c = lit[y, x] - mean * loss[y, x]
        out[0, y, x] = (wp.uint32(255) << wp.uint32(24)) | (shown(c[2]) << wp.uint32(16)) | (shown(c[1]) << wp.uint32(8)) | shown(c[0])

    return aim, sums, blend

