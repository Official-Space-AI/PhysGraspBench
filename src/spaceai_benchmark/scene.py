"""The scene the three tasks share: plate_cell_v1.

Layers 1 (scene), 2 (layout) and 4 (cameras and lighting), the fixed arm path, physics and settling.
Every task declaration in tasks.py points to the one SCENE object below, so a value here is stated once.
Coordinates are in the robot base frame, in metres.
Physics and control numbers are read from protocol.py, not repeated here.
"""

import math

from . import protocol
from .spec import ArmPath, Camera, Draw, Fixture, Layout, Lighting, Plate, Scene, Settle, Waypoint

# ----- Layer 2: layout -----

# Plate of PhysGraspGen plate_cell.toml lines 37-46, moved into the base frame.
PLATE = Plate(
    centre_xy_m=(0.60, -0.03),
    radius_m=0.13,
    inner_radius_m=0.115,
    floor_top_z_m=-0.071,
    rim_top_z_m=-0.066,
    bottom_z_m=-0.086,
    collision="floor cylinder (radius 0.13 m, its top is the inner floor) and 32 rim boxes",
    collides_with="object",
    look="walnut (data/tofu_look/textures.npz)",
)

# Pick point 0.05 m on -x from the plate centre; the place point is 0.10 m further on +x.
PICK_XY_M = (0.55, -0.03)
PICK_JITTER_M = 0.01
CARRY_M = 0.10
# Put-down tolerance of the place square: half side = the row's horizontal half diagonal + this.
PLACE_TOL_M = 0.02
# Workspace height: the plate floor up to 0.30 m above it; the lift is 0.17 m.
WORKSPACE_HEIGHT_M = 0.30

FIXTURES = (
    Fixture("table", (("x", (-0.42, 0.33)), ("y", (-0.65, 0.35)), ("top_z", -0.016)), "object",
            "drawn as light grey sheet; the box reaches the room floor 0.80 m below"),
    Fixture("mount_plate", (("x", (-0.15, 0.15)), ("y", (-0.15, 0.15)), ("z", (-0.016, 0.0))), "none", "scenery"),
    Fixture("photo_box_floor", (("x", (0.35, 0.86)), ("y", (-0.29, 0.22)), ("z", (-0.096, -0.086))), "object",
            "a stone counter is drawn at its height, larger than it"),
    Fixture("panel_back", (("x", (0.35, 0.86)), ("y", (-0.294, -0.29)), ("z", (-0.086, 0.414))), "none",
            "not drawn, nothing collides with it; the arm paths keep clear of it"),
    Fixture("panel_side", (("x", (0.86, 0.864)), ("y", (-0.294, 0.22)), ("z", (-0.086, 0.414))), "none",
            "not drawn, nothing collides with it; the arm paths keep clear of it"),
)

LAYOUT = Layout(
    fixtures=FIXTURES,
    plate=PLATE,
    room="drawn only: the counter, a low wall of white tiles behind it, and a cutting board with a knife beside the plate "
         "(runner/tofu_look.py)",
    surface_friction="every shape uses the object card's mu; plate_cell's per-surface mu (plate 0.50, table 0.35, "
                     "box floor 0.60) is not used",
    pick_xy_m=PICK_XY_M,
    pick_jitter_m=PICK_JITTER_M,
    support_z_m=PLATE.floor_top_z_m,
    carry_direction="+x",
    carry_m=CARRY_M,
    why_carry_direction="along the closing axis, so the front camera (+y side) sees the object pass sideways",
    place_target="square centred on the row's pick point + (0.10, 0) on the plate floor, half side = the row's "
                 "horizontal half diagonal + place_tol (nominal centre (0.65, -0.03), nominal half side 0.0352 m)",
    place_tol_m=PLACE_TOL_M,
    place_drawn=False,
    place_error_tol_m=None,
    workspace_xy="object centre inside the plate's inner circle (centre (0.60, -0.03), radius 0.115 m)",
    workspace_z_m=(PLATE.floor_top_z_m, round(PLATE.floor_top_z_m + WORKSPACE_HEIGHT_M, 6)),
    dropped="after `lifted` and before the first place waypoint, the object centre's rise is under lift_success_m "
            "for drop_confirm_frames consecutive frames",
)

# ----- Arm path -----

# G is the grasp pose of the TCP: xy at the settled object centre plus the row's lateral offset.
SEARCH_RISE_M = 0.165
LIFT_M = 0.17
SET_DOWN_GAP_M = 0.001

WAYPOINTS = (
    Waypoint("search", 30, "stand at the start pose S"),
    Waypoint("search", 90, f"observation pose G + (0, 0, {SEARCH_RISE_M})"),
    Waypoint("approach", 30, f"G + (0, 0, {LIFT_M})"),
    Waypoint("descend", 30, "G"),
    Waypoint("close", None, "stand at G; each task sets the length"),
    Waypoint("lift", 90, f"G + (0, 0, {LIFT_M})"),
    Waypoint("hold", 150, "stand"),
    Waypoint("carry", 150, f"G + ({CARRY_M}, 0, {LIFT_M})"),
    Waypoint("place", 60, f"G + ({CARRY_M}, 0, {SET_DOWN_GAP_M})"),
    Waypoint("place", 45, "stand; the policy opens the jaws"),
    Waypoint("retreat", 45, f"G + ({CARRY_M}, 0, {LIFT_M})"),
    Waypoint("retreat", 30, "stand; the rest window of the set-down object"),
)

START_POSE_DRAWS = (
    Draw("start_pose.base_radius_m", "m", 0.40, 0.58, "PhysGraspGen plate_cell pipeline start pose draw"),
    Draw("start_pose.pan_offset_rad", "rad", 0.95, 1.25,
         "same draw, pan measured from the plate centre bearing, to its +y side only: from the -y side the straight "
         "search path takes the forearm, wrist or gripper through the photo box's back panel (6 of the 10 N21 rows)"),
    Draw("start_pose.height_m", "m", 0.30, 0.40, "same draw"),
    Draw("start_pose.yaw_offset_rad", "rad", -1.5708, 1.5708, "same draw"),
)

ARM_PATH = ArmPath(
    tool0_orientation="PhysGraspGen grasp_approach_quat [1, 0, 0, 0] (xyzw) turned 90 deg about z and by the row's "
                      "approach_yaw_deg, so the closing axis is the base x axis; not turned for the yaw jitter",
    grasp_height_rule="TCP z = support + the row's pad_clearance_m + the pad tip's depth below the TCP at the row's "
                      "width across (URDF chain)",
    grasp_tcp_z_nominal_m=-0.0098,
    retarget_after_settle="the arm plan is built once, when the set is frozen, on the settled centre (xy)",
    ik="closed-form UR IK (runner/arm_ik.py) with PhysGraspGen's rules: elbow-up solutions only, joint limits, every "
       "vertex of the arm links' collision meshes 0.015 m clear of the table, the photo box floor and its panels, "
       "and the solution nearest to the previous frame; the closed form needs no seed, so a frozen plan does not "
       "depend on a random state",
    profile="tool0 moves on a straight line within a waypoint, timed by smoothstep; orientation fixed after search",
    waypoints=WAYPOINTS,
    start_pose_draws=START_POSE_DRAWS,
    min_object_clearance_m=0.277,
    stored_per_row="tool0 pose per frame (physics), joint values (drawing), the waypoints run under the policy, "
                   "arm_plan_sha256; evaluation does not solve IK again",
)

# ----- Physics and settling (numbers from protocol.py) -----

PHYSICS = (
    ("engine", (("newton", protocol.NEWTON_VERSION), ("warp-lang", protocol.WARP_VERSION))),
    ("solver", (("name", "SolverVBD"), ("iterations", protocol.SOLVER_ITERATIONS), ("fps", protocol.SIM_FPS),
                ("solver_steps_per_frame", protocol.SOLVER_STEPS_PER_FRAME),
                ("dt_s", 1.0 / (protocol.SIM_FPS * protocol.SOLVER_STEPS_PER_FRAME)),
                ("substeps", protocol.SUBSTEPS), ("material", protocol.MATERIAL_MODEL))),
    ("contact", (("ke_n_per_m", protocol.CONTACT_KE_N_PER_M), ("kd", protocol.CONTACT_KD),
                 ("mu", protocol.FRICTION_SOURCE), ("gap_m", protocol.CONTACT_GAP_M),
                 ("friction_epsilon_m_s", protocol.FRICTION_EPSILON_M_S), ("on", "model and every shape"))),
    ("self_contact", protocol.SELF_CONTACT),
    ("flags", (("fast_math", protocol.FAST_MATH), ("rigid_compliant_alm", protocol.RIGID_COMPLIANT_ALM),
               ("log_barrier", protocol.LOG_BARRIER), ("dat", protocol.DAT),
               ("full_surface_contact", protocol.FULL_SURFACE_CONTACT))),
    ("gravity_m_s2", protocol.GRAVITY_M_S2),
    ("task_overrides", "none: the three tasks use the same physics, so PG-T1 can re-score the same records"),
    ("dynamics", "no moving fixtures"),
    ("recorded", "every installed value goes to run.json settings and the rollout signature"),
)

SETTLE = Settle(
    frames=240,
    when="once per row, when the set is frozen; evaluation restores the settled state and does not settle again",
    recorded=False,
    arm_during_settle="start pose S, jaws at the start width",
    gate_com_speed_mm_s_below=1.0,
    gate_support_force_within_weight_frac=protocol.REST_FORCE_TOLERANCE,
    stored_state="particle positions and velocities after settling (float32), one file per row "
                 "frozen/state/<row_id>.npz, its sha256 in the row",
)

# ----- Layer 4: cameras and lighting -----

FRONT_TARGET_M = (0.600, -0.030, 0.020)
FRONT_AZIMUTH_DEG = 80.0
FRONT_ELEVATION_DEG = 35.0
FRONT_STANDOFF_M = 0.45
# The swing scales the standoff by 1.03 to 1.12 (PhysGraspGen plate_cell pipeline lines 19-22).
FRONT_STANDOFF_FACTORS = (1.03, 1.12)


def front_camera_position_m() -> tuple:
    """Front camera position from its target, azimuth, elevation and standoff."""
    az, el = math.radians(FRONT_AZIMUTH_DEG), math.radians(FRONT_ELEVATION_DEG)
    tx, ty, tz = FRONT_TARGET_M
    h = FRONT_STANDOFF_M * math.cos(el)
    return (round(tx + h * math.cos(az), 6), round(ty + h * math.sin(az), 6),
            round(tz + FRONT_STANDOFF_M * math.sin(el), 6))


def _fx(width, fov_deg):
    return round(0.5 * width / math.tan(math.radians(0.5 * fov_deg)), 1)


_RENDER = "30 Hz, on policy steps only, supersample 3"
_CHANNELS = "rgb uint8 sRGB; depth float32 m only for a policy that declares it in the run manifest"

CAMERAS = (
    Camera(
        name="rgb.front", sim_name="front", width=protocol.IMAGE_WIDTH, height=protocol.IMAGE_HEIGHT, fov_deg=45.0,
        fx_px=_fx(protocol.IMAGE_WIDTH, 45.0), cx_px=0.5 * protocol.IMAGE_WIDTH, cy_px=0.5 * protocol.IMAGE_HEIGHT,
        provenance="placeholder-framing, not measured on the real camera",
        mount=(("parent", "world"), ("target_m", FRONT_TARGET_M), ("azimuth_deg", FRONT_AZIMUTH_DEG),
               ("elevation_deg", FRONT_ELEVATION_DEG), ("standoff_m", FRONT_STANDOFF_M),
               ("pos_m", front_camera_position_m())),
        swing=(
            Draw("front_camera.azimuth_rad", "rad", -0.10, 0.10, "PhysGraspGen plate_cell pipeline swing"),
            Draw("front_camera.elevation_deg", "deg", 32.0, 38.0, "same swing"),
            Draw("front_camera.standoff_m", "m", round(FRONT_STANDOFF_M * FRONT_STANDOFF_FACTORS[0], 6),
                 round(FRONT_STANDOFF_M * FRONT_STANDOFF_FACTORS[1], 6),
                 "1.03 to 1.12 of the standoff, no aim jitter"),
        ),
        clipping_m=(0.0, 1000.0), render=_RENDER, channels=_CHANNELS, noise_luma_sigma_levels=1.26,
    ),
    Camera(
        name="rgb.wrist", sim_name="wrist", width=protocol.IMAGE_WIDTH, height=protocol.IMAGE_HEIGHT, fov_deg=70.0,
        fx_px=_fx(protocol.IMAGE_WIDTH, 70.0), cx_px=0.5 * protocol.IMAGE_WIDTH, cy_px=0.5 * protocol.IMAGE_HEIGHT,
        provenance="placeholder-wrist-mount-robotiq-geometry",
        mount=(("parent", "tool0"), ("offset_m", (0.075, 0.0, 0.0)),
               ("rot_quat_xyzw", (0.7010574, 0.7010574, 0.092296, 0.092296))),
        swing=(),
        clipping_m=(0.0, 1000.0), render=_RENDER, channels=_CHANNELS, noise_luma_sigma_levels=1.26,
    ),
)

LIGHTING = Lighting(
    light="one directional light with one shadow outline, and a weaker one without shadows from the other side",
    direction_draws=(
        Draw("light.azimuth_rad", "rad", 0.0, 6.2832, "PhysGraspGen camera.py draws a full turn"),
        Draw("light.elevation_deg", "deg", 55.0, 80.0, "PhysGraspGen plate_cell pipeline line 61"),
    ),
    ambient="from above and from below (runner/look.py); a shadowed place keeps it and the weaker light, so shadows are grey",
    render_settings="textures on, backface culling on, output colour space sRGB",
    object_look="tofu: warm white with a faint cloth print that moves with the surface; one texture for the three grades; not used "
                "in scoring",
    per_row_variation="light direction, front camera swing, and the object's axis scales, yaw and pick point; all "
                      "written in the row so every model sees the same values; the E scale does not show in images",
    sensitivity_sweep="not in v1.0 (v1.1, 200 rows per task)",
    unavailable=(
        ("reflections and gloss", "the Newton 1.8.0 raytracer has none"),
        ("camera intrinsics", "fixed to the images the policies were trained on; changing them is a sweep axis"),
        ("texture per grade", "the three grades share mesh, texture and colour"),
        ("distractors", "the damage limit is defined by the force on one object; the board and the knife are the same in every row, and "
                        "nothing touches them"),
    ),
)

# ----- Layer 1: scene declaration -----

SCENE = Scene(
    scene_id="plate_cell_v1",
    title="plate_cell_v1, pick on the plate and set down 10 cm across it, UR7e + 2F-140 at ur_mount",
    source="PhysGraspGen configs/scenes/plate_cell.toml @8cec21ed",
    measured_by_hand="base position, plate centre, place point T, mount plate thickness 0.016 m, rim "
                     "top -0.050 m and inner floor -0.055 m (table frame), plate radius 0.13 m",
    estimated_from_photos="plate height 0.020 m, rim width 0.015 m (so the inner radius 0.115 m), table size, mount "
                          "plate size, photo box, panel heights",
    frame="robot base frame: origin at the base centre on the mount plate top, z up; a table-frame point "
          "(x, y, z) is (0.33 - x, 0.35 - y, z - 0.016)",
    station=(
        ("name", "ur_mount"),
        ("robot_base_pose", (("xyz_m", (0.0, 0.0, 0.0)), ("yaw_deg", 0.0))),
        ("in_table_frame", (("xy_m", (0.33, 0.35)), ("mount_top_z_m", 0.016), ("yaw_deg", 180.0))),
        ("table_top_z_m", -0.016),
    ),
    embodiment=(
        ("robot", "UR7e + Robotiq 2F-140, stock pads"),
        ("arm", "not simulated; drawn from the joint values of the frozen arm plan; IK elbow-up only"),
        ("gripper_model", "kinematic_pads_2f140_urdf_chain"),
        ("finger_joint_rad", (0.0, 0.7)),
        ("width_range_m", protocol.JAW_WIDTH_RANGE_M),
        ("pads", ("left_inner_finger_pad", "right_inner_finger_pad")),
        ("pad_collision_box_m", (0.030, 0.070, 0.0075)),
        ("other_finger_links", "the other finger links and the gripper body are kinematic shapes posed by the same "
                               "chain, so contact.non_pad can be recorded"),
        ("tcp_offset_m", (0.0, 0.0, 0.177)),
        ("tcp_note", "the asset has no coupling, so the real installed TCP (0.244 m) differs; pads are placed from "
                     "tool0 through the URDF chain, so the scored force does not depend on it"),
        ("start_pose", "frame 0 of the row's arm plan (the first search waypoint)"),
    ),
    control=(("policy_hz", protocol.POLICY_HZ), ("physics_fps", protocol.SIM_FPS),
             ("substeps", protocol.SUBSTEPS), ("substep_hz", protocol.SUBSTEP_HZ)),
    layout=LAYOUT,
    arm_path=ARM_PATH,
    physics=PHYSICS,
    settle=SETTLE,
    cameras=CAMERAS,
    camera_rule="the run manifest's inputs name the cameras a policy reads; an unknown name stops the run before "
                "it starts",
    lighting=LIGHTING,
)
