"""Camera matrices of the frames file: K and the OpenCV world-to-camera transform match Newton's pinhole rays."""

import math

import numpy as np

from spaceai_benchmark.runner import cameras, gripper


def newton_pixel_ray(spec, px, py):
    """Camera-space direction of pixel (px, py)'s centre ray, as Newton 1.8.0's compute_camera_rays_pinhole makes it."""
    w, h = spec["width"], spec["height"]
    u, v = (px + 0.5) / w - 0.5, (py + 0.5) / h - 0.5
    t = math.tan(0.5 * math.radians(spec["fov_deg"]))
    d = np.array([u * 2.0 * t * (w / h), -v * 2.0 * t, -1.0])
    return d / np.linalg.norm(d)


def project(k, w2c, x):
    c = w2c[:3, :3] @ x + w2c[:3, 3]
    p = k @ c
    return p[:2] / p[2], c[2]


def test_a_pixel_ray_projects_back_to_its_pixel_centre():
    tool0_q = gripper.quat_from_matrix(gripper.rot_x(np.pi))
    tool0_p = np.array([0.01, -0.02, 0.30])
    for spec, (pos, quat) in ((cameras.FRONT, cameras.front_pose((0.0, 0.0), 0.10)[:2]),
                              (cameras.WRIST, cameras.wrist_pose(tool0_p, tool0_q))):
        k = cameras.opencv_intrinsics(spec)
        w2c = cameras.opencv_world_to_camera(pos, quat)
        r_cw = gripper.matrix_from_quat(quat)
        for px, py in ((0, 0), (319, 0), (0, 319), (160, 40), (319, 319)):
            x = np.asarray(pos) + r_cw @ newton_pixel_ray(spec, px, py) * 0.37
            (u, v), z = project(k, w2c, x)
            assert abs(u - px) < 1e-9 and abs(v - py) < 1e-9 and z > 0


def test_the_matrices_follow_the_format_rules():
    k = cameras.opencv_intrinsics(cameras.WRIST)
    assert k[0, 1] == 0.0 and k[1, 0] == 0.0 and list(k[2]) == [0.0, 0.0, 1.0] and k[0, 0] == k[1, 1] > 0
    assert (k[0, 2], k[1, 2]) == (159.5, 159.5)
    w2c = cameras.opencv_world_to_camera(*cameras.front_pose((0.0, 0.0), 0.10)[:2])
    r = w2c[:3, :3]
    assert list(w2c[3]) == [0.0, 0.0, 0.0, 1.0]
    assert np.abs(r @ r.T - np.eye(3)).max() < 1e-12 and abs(np.linalg.det(r) - 1.0) < 1e-12
    # The front camera looks at its aim point: the target is on the optical axis, in front.
    pos, quat, target = cameras.front_pose((0.0, 0.0), 0.10)
    (u, v), z = project(cameras.opencv_intrinsics(cameras.FRONT), w2c, target)
    assert abs(u - 159.5) < 1e-9 and abs(v - 159.5) < 1e-9 and z > 0
