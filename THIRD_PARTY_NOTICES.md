# Third-party notices

## RJ45 plug and socket (`rj45_asset.npz`)

Not in this repository: it is the set `pg-t5-asset` of the data repository, for tasks that are not in this version.

- Source: `newton/examples/assets/rj45_plug.usd` of newton-physics/newton, added in PR #1863 (commit f3d38394b,
  2026-04-02) and part of Newton 1.8.0. The file at tag v1.8.0 has sha256
  `50c95bcfb63544777f9148d548aac6f16b62f65cacbaaa9316453d579de4b4fa`.
- Licence: Apache License 2.0, the root `LICENSE.md` of that repository; the assets folder has no licence of its own.
  The text is in `licenses/newton-LICENSE.md`.
- Changes: the file is redistributed in converted form. The socket, plug and latch meshes and the cable curve were read
  from the USD and written to `rj45_asset.npz` (sha256
  `99e2c536834276ce8979ad97e8113ebc6699d03a39dcacfbb4ddda616a16ad4b`).

## UR5e meshes

- Files: `src/spaceai_benchmark/data/robot/ur5e/` (`base.stl`, `shoulder.stl`, `upperarm.stl`, `forearm.stl`, `wrist1.stl`,
  `wrist2.stl`, `wrist3.stl`), collision meshes. The benchmark uses them for the UR7e arm.
- Source: `meshes/ur5e/collision/` of UniversalRobots/Universal_Robots_ROS2_Description
  (https://github.com/UniversalRobots/Universal_Robots_ROS2_Description), last changed there in commit 3a8bfd7bcd of
  2021-01-13. The seven files are the same as those byte for byte, and so is the licence file (compared on 2026-12-29).
- Licence: BSD, three clauses. The text is in `src/spaceai_benchmark/data/robot/ur5e/LICENSE`. It names no copyright holder,
  in that repository as here. The README of that repository puts the meshes of some other models under terms of their own and
  all other content under this licence; the UR5e is not among those models.
- Changes: none. `src/spaceai_benchmark/runner/robot_meshes.py` holds the sha256 of each file.
- Values: the place of each mesh in its link (`robot_meshes.py`) and the joint origins, joint limits and joint speed of the
  UR7e (`src/spaceai_benchmark/runner/arm_ik.py`) are those of `config/ur7e/` and `urdf/ur_macro.xacro` of that repository,
  compared one by one at commit d2d53bb3dd of 2026-12-08.

## Robotiq 2F-140 meshes

- Files: `src/spaceai_benchmark/data/robot/robotiq_2f140/` (`robotiq_arg2f_base_link.stl`,
  `robotiq_arg2f_140_outer_knuckle.stl`, `robotiq_arg2f_140_outer_finger.stl`, `robotiq_arg2f_140_inner_knuckle.stl`,
  `robotiq_arg2f_140_inner_finger.stl`), collision meshes.
- Source: `robotiq_2f_140_gripper_visualization/meshes/collision/` of ros-industrial/robotiq
  (https://github.com/ros-industrial/robotiq, which now leads to https://github.com/ros-industrial-attic/robotiq), last
  changed there in commit 06416e18bc of 2019-02-01. The five files are the same as those byte for byte, and the licence file
  is the one at the root of that repository (compared on 2026-12-29).
- Licence: BSD, two clauses. Copyright (c) 2013, ROS-Industrial. The text is in
  `src/spaceai_benchmark/data/robot/robotiq_2f140/LICENSE`.
- Changes: none. `src/spaceai_benchmark/runner/robot_meshes.py` holds the sha256 of each file.
- Values: the joint origins, the limits of the finger joint and the size of the pads in
  `src/spaceai_benchmark/runner/gripper.py` are those of
  `robotiq_2f_140_gripper_visualization/urdf/robotiq_arg2f_140_model_macro.xacro` of that repository, compared one by one at
  commit 45196f6558 of 2021-05-28.

## Wood of the tofu tasks' plate

- Files: `src/spaceai_benchmark/data/tofu_look/textures.npz`, the picture of the plate in it. The other pictures in the file (tofu,
  counter, tiles, cutting board, blade) are our own, computed from random numbers.
- Source: the texture American Walnut Veneer of Poly Haven (https://polyhaven.com/a/american_walnut_veneer), the file
  `american_walnut_veneer_diff_1k.jpg` (sha256
  `10d983003bb686db4af3d35d91197fdb6144dcd15d3dcea2ef315600f51b1af5`), downloaded on 2026-12-29.
- Licence: CC0 1.0, no rights reserved. The text is in `licenses/CC0-1.0.txt`.
- Changes: a part of the photo, resized, with other colours, darker where the plate's floor meets its rim. `tools/tofu_look/textures.py`
  makes it.
