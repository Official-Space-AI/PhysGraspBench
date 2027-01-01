"""How the pictures of PG-T1 to PG-T3 look: a bright kitchen counter with a walnut plate, and a cutting board with a knife beside it.

tofu_cameras.py draws it, with the light and the colours of look.py. A policy sees the pictures, so the look's name and the hash of all of it
(`declared`) are part of the evaluation and rollout signatures. Nothing here needs a GPU or Warp.
"""

import dataclasses
from pathlib import Path

from .. import frozen, signature
from . import look

NAME = "kitchen"
LOOK_FILE = Path(__file__).resolve().parents[1] / "data" / "tofu_look" / "textures.npz"
PLATE_SPAN_M, BENCH_SPAN_M, WALL_SPAN_M = 0.27, 0.52, 0.52   # edge of the square each texture covers
TILES = 3, 2            # of the object's texture: +x, -x, +y in the lower row, -y, +z, -z above
TILE_MARGIN = 0.04
# The counter: the photo box floor the object rests beside, drawn further to the back and the left, to a low wall of tiles (runner frame, m).
# The wall is as high as the front camera sees and far enough back that its shadow never comes near the plate, wherever the light stands.
COUNTER_X, COUNTER_Y, COUNTER_THICK_M = (-0.25, 0.64), (-0.22, 0.95), 0.04
WALL_Y, WALL_TOP_Z = (-1.10, 0.95), 0.30
# A cutting board and a knife on it, on the counter beside the plate, away from the arm and from the way of the block. Nothing collides with
# them. The knife's handle is towards the plate, its point and its edge away from it.
BOARD_AT, BOARD_YAW, BOARD_SIZE_M = (0.288, 0.197), 0.065, (0.240, 0.140, 0.018)    # length (away from the front camera), width, thickness
BOARD_CORNER_M, BOARD_HOLE = 0.022, ((0.100, -0.030), 0.0095)                          # radius of the corners; the hole's centre on the board, radius
KNIFE_AT, KNIFE_YAW = (-0.004, 0.002), 0.40                                            # middle of the knife on the board, its turn from the board's length
BLADE_M, HANDLE_M = (0.120, 0.033, 0.0022), 0.094                                    # length, height and back of the blade; length of the handle
HANDLE_SRGB, STEEL_SRGB = (0.135, 0.135, 0.145), (0.80, 0.81, 0.82)

DRAWN = ("PLATE_SPAN_M", "BENCH_SPAN_M", "WALL_SPAN_M", "TILES", "TILE_MARGIN", "COUNTER_X", "COUNTER_Y", "COUNTER_THICK_M", "WALL_Y", "WALL_TOP_Z",
         "BOARD_AT", "BOARD_YAW", "BOARD_SIZE_M", "BOARD_CORNER_M", "BOARD_HOLE", "KNIFE_AT", "KNIFE_YAW", "BLADE_M", "HANDLE_M", "HANDLE_SRGB",
         "STEEL_SRGB")
LIT = ("SIZE_DEG", "SHADOW", "KEY_RGB", "FILL_RGB", "FILL_ELEVATION_DEG", "SKY_RGB", "GROUND_RGB", "BACKGROUND")
WEARS = ("panel", "gripper", "gripper_base", "pad", "arm")
# The shapes tofu_cameras.py makes from these values (tests/test_tofu_look.py holds them to it). Raise it when they change.
SHAPES = 1


def drawn() -> dict:
    """What the pictures are made of: textures, places and sizes, light and materials."""
    return {"shapes": SHAPES, "textures_sha256": frozen.file_sha256(LOOK_FILE), "places": {k.lower(): globals()[k] for k in DRAWN},
            "light": {k.lower(): getattr(look, k) for k in LIT},
            "materials": {k: dataclasses.asdict(look.MATERIALS[k]) for k in WEARS}}


def declared() -> dict:
    """The look as the signatures hold it."""
    return {"name": NAME, "sha256": signature.signature({"look": drawn()})}
