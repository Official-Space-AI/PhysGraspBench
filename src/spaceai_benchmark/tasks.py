"""The three task declarations of v1.0: PG-T1, PG-T2 and PG-T3.

All three use the shared scene of scene.py.
PG-T1 runs no rollouts of its own: it re-scores the PG-T2 records for the carry alone.
PG-T2 and PG-T3 declare their start-state rows (layer 3) and contracts (layer 5).
Values the tasks share (judge, objects, per-row physics, grasp ranges, row fields, start rules) are stated once here.
"""

from . import meshes, protocol
from .scene import PICK_JITTER_M, SCENE
from .spec import (
    Card,
    Cell,
    Contract,
    Draw,
    ForceLimitGiven,
    HoldForce,
    Judge,
    Mesh,
    NotVaried,
    ObjectDecl,
    Range,
    RowField,
    TaskSpec,
    TouchRule,
    TouchWindow,
    check,
)

SPEC_VERSION = "1.0.0"
ROUTE_CARRY = "physgraspbench_carry_10cm_v1"
ROUTE_TOUCH_CARRY = "physgraspbench_touch_carry_10cm_v1"
FORCE_WINDOW = ("from the first pad contact (either pad F_j > 0.1 N) through the substep before the first "
                "outward jaw setpoint in the second place waypoint; through episode end if it never opens; an inward "
                "setpoint move after that reopens it until the next outward move, or through episode end")

# ----- Judge shared by both routes -----

JUDGE_CARRY_10CM = Judge(
    scorer="pgb-t1-v1",
    criterion_id="physgraspbench-carry-10cm-v1",
    routes=(ROUTE_CARRY, ROUTE_TOUCH_CARRY),
    lift_success_m=0.12,
    hold_seconds=4.0,
    held_rule="from_crossing",
    place_error_tol_m=None,
    grip_force_open_deadband_m=0.003,
    open_ramp_frames=30,
    opening_to_end_frames=120,
    rest_window_frames=30,
    place_tol_m=0.02,
    rest_radius_m=0.002,
    descent_factor=2.0,
    release_drop_m=0.01,
    carry_slip_tol_m=0.02,
    set_down_speed_m_s=0.30,
    drop_confirm_frames=2,
    auxiliary_criterion_c="5 cm rise and 5 mm above the floor for 2 s, an auxiliary column",
)

# ----- Objects: three tofu grades on one mesh -----
# Decided before any evaluation with them. G2 and G3 have the same stiffness and differ in the force limit alone
# (limits/).
TOFU_E_STATUS = "set by the benchmark"


# The registered mesh "tofu_piece" (data/meshes/tofu_piece.json).
# Copied from its manifest; tests/test_spec_cells.py compares them.
TOFU_MESH = Mesh(
    id="tofu_piece",
    file="src/spaceai_benchmark/data/meshes/tofu_piece.npz",
    manifest="src/spaceai_benchmark/data/meshes/tofu_piece.json",
    sha256="b3cfafbc3faed039adef22344214c62f3a07c818fe6a4e1c262e1acc4f3eb5fb",
    nodes=1046,
    tets=4947,
    extent_m=(0.02411000058054924, 0.018404176458716393, 0.02630000002682209),
    volume_m3=1.1654867933732223e-05,
    closing_axis="y",
)


def _tofu(grade, grade_name, e_pa):
    return ObjectDecl(
        id=f"tofu_{grade.lower()}",
        species="tofu",
        grade=grade,
        grade_name=grade_name,
        card=Card(id=f"tofu_{grade.lower()}", E_pa=e_pa, E_status=TOFU_E_STATUS,
                  nu=0.45, density_kg_m3=1140.0, k_damp=2.0, mu=0.5, particle_radius_m=0.000598,
                  source="src/spaceai_benchmark/data/cards/tofu.toml"),
        mesh=TOFU_MESH,
        yaw_on_plate_deg=90.0,
        why_yaw="yaw 90 deg turns the mesh y (18.4 mm side) onto the closing axis, so the pads press the 24 x 26 mm "
                "faces",
    )


TOFU_G1 = _tofu("G1", "silken", 5_000.0)
TOFU_G2 = _tofu("G2", "stew", 10_000.0)
TOFU_G3 = _tofu("G3", "pan-fry", 10_000.0)
TOFU = (TOFU_G1, TOFU_G2, TOFU_G3)

# ----- Per-row physics, drawn per start setting from its seed -----

PER_ROW_PHYSICS = (
    # axis_scale is along the mesh's own x, y, z, about its box centre, before the placement yaw (meshes.py).
    Draw("axis_scale.x", "1", 0.95, 1.05, "the size error of a cut piece"),
    Draw("axis_scale.y", "1", 0.95, 1.05, "the size error of a cut piece"),
    Draw("axis_scale.z", "1", 0.95, 1.05, "the size error of a cut piece"),
    Draw("E_scale", "1", 0.85, 1.15, "no two pieces of one grade are equally stiff", shown_to_policy=False),
    Draw("yaw_jitter_deg", "deg", -5.0, 5.0, "a corner touches first 2.1 mm deeper; the face stays inside the pad"),
    Draw("pick_xy_jitter_m[x]", "m", -PICK_JITTER_M, PICK_JITTER_M, "the object stays inside the plate"),
    Draw("pick_xy_jitter_m[y]", "m", -PICK_JITTER_M, PICK_JITTER_M, "the object stays inside the plate"),
)

# ----- Grasp geometry: central in Train and GA-P, eight fixed settings in GA-S -----

GRASP_FACTORS = (
    Range("lateral_offset_m", "m", (-0.002, 0.002), (-0.015, 0.015),
          "Train: the 24 mm face stays inside the 30 mm pad; GA-S: half the pad width"),
    Range("approach_yaw_deg", "deg", (0.0, 0.0), (-30.0, 30.0),
          "Train: the pads close square on the face; GA-S: the pad meets the face at an angle"),
    Range("pad_clearance_m", "m", (0.003, 0.003), (0.003, 0.009),
          "Train: pad tip 3 mm above the support; GA-S 9 mm covers about 26 % less of the face"),
)

# ----- Start-state rows -----

ROW_FIELDS = (
    RowField("row_id", "string", "", "the row, unique in the evaluation set"),
    RowField("task", "string", "", "PG-T2 or PG-T3"),
    RowField("cell", "string", "", "train, ga_s, ga_p or train_half"),
    RowField("seed", "int", "", "seed of the start setting the row draws its values from"),
    RowField("species", "string", "", "object species"),
    RowField("grade", "string", "", "object grade"),
    RowField("card_id", "string", "", "material card"),
    RowField("card_sha256", "hex", "", "the sha256 that names the card (runner/cards.py, NAMED_BEFORE)"),
    RowField("mesh_id", "string", "", "registered mesh (meshes.py), such as tofu_piece"),
    RowField("mesh_sha256", "hex", "", "sha256 of the registered mesh file"),
    RowField("axis_scale", "object", "1", "{x, y, z}: scale of the registered mesh along its own axes, about its box "
                                          "centre, before the placement yaw (meshes.rest_mesh)"),
    RowField("rest_mesh_sha256", "hex", "", "meshes.rest_mesh_sha256 of the row's rest mesh: float32 vertices, then "
                                            "int32 tets"),
    RowField("E_scale", "float", "1", "factor on the card's E; hidden from the policy"),
    RowField("yaw_jitter_deg", "float", "deg", "added to the nominal yaw on the plate"),
    RowField("pick_xy_jitter_m", "float[2]", "m", "added to the pick point"),
    RowField("nominal_pose", "float[7]", "m, xyzw", "pose before settling"),
    RowField("settled_pose", "float[7]", "m, xyzw", "pose after settling"),
    RowField("settled_state_file", "string", "", "frozen/state/<row_id>.npz"),
    RowField("settled_state_sha256", "hex", "", "sha256 of the settled state file"),
    RowField("mass_kg", "float", "kg", "card density x mesh volume x sx sy sz (meshes.mass_kg)"),
    RowField("mu", "float", "1", "friction of the card"),
    RowField("width_across_m", "float", "m", "size along the closing axis: the mesh's closing-axis extent x its "
                                             "axis scale (meshes.width_across_m)"),
    RowField("start_width_m", "float", "m", "start width and first command"),
    RowField("lateral_offset_m", "float", "m", "grasp offset along the pad width"),
    RowField("approach_yaw_deg", "float", "deg", "grasp yaw about the vertical"),
    RowField("pad_clearance_m", "float", "m", "pad tip height above the support at the grasp"),
    RowField("ga_s_setting", "int or null", "", "GA-S setting index, null outside GA-S"),
    RowField("start_setting_id", "string", "", "start setting the row belongs to (three PG-T3 rows share one, and a train_half row "
                                             "the one of its Train row)"),
    RowField("given_share", "float", "1", "share of the grade's force limit that the policy is given and the row is judged on; a "
                                         "row without it has the whole limit"),
    RowField("start_pose", "object", "m, rad", "start pose draw: base_radius_m, pan_offset_rad, height_m, "
                                               "yaw_offset_rad"),
    RowField("front_camera", "object", "rad, deg, m", "front camera swing: azimuth_rad, elevation_deg, standoff_m"),
    RowField("light", "object", "rad, deg", "light direction: azimuth_rad, elevation_deg"),
    RowField("noise_seed", "int", "", "seed of the image noise"),
    RowField("arm_plan_file", "string", "", "frozen arm plan of the row"),
    RowField("arm_plan_sha256", "hex", "", "sha256 of the arm plan file"),
)

INVALID_STARTS = (
    "(1) A candidate is made by settling alone (arm at the start pose, jaws at the start width); its particle state "
    "after settling is saved as the row's settled state file.",
    "(2) Only candidates that pass the settle gate (scene settle.gate) are kept.",
    "(3) IK solves elbow-up at every waypoint and no arm link touches the table or the photo box panels.",
    "(4) GA-S rows are checked geometrically: the pad box closed to its narrowest (30 x 70 x 7.5 mm) may not overlap "
    "the plate floor cylinder or a rim box at any frame of the arm path.",
    "(5) The first n valid candidates in seed order are used; discarded candidates and their reasons are written "
    "next to the row file. Rows are never chosen or changed by a policy's result.",
)

# ----- What the tasks keep fixed -----

NOT_VARIED = (
    NotVaried("robot and gripper", "UR7e + 2F-140 stock pads, one embodiment: "
                                   "the scored force is defined on these pad shapes"),
    NotVaried("scene", "plate_cell_v1 only"),
    NotVaried("object position and yaw", "pick point (0.55, -0.03) +- 1 cm, yaw 90 +- 5 deg; the arm plan follows "
                                         "the settled centre, so only the yaw jitter changes the pad-face angle; "
                                         "large grasp-geometry changes are the GA-S cell"),
    NotVaried("camera intrinsics and resolution", "320 x 320, fov 45 and 70 deg, as the generator renders"),
    NotVaried("arm path and speed", "the waypoints and frames of the scene: the fixed path is the task definition"),
    NotVaried("mass and friction", "the card's density and mu: mu moves the scored force strongly (-32 % pad "
                                   "force at mu 0.25 against 0.5)"),
    NotVaried("distractors", "none: one object to grasp; the board and the knife beside the plate are the same in every row"),
    NotVaried("light intensity, colour and camera sweeps", "only the per-row light direction and swing change"),
)

_EARLY_FAILURE = ("dropped", "object outside the workspace", "non-finite state")
_EARLY_FAILURE_RULE = ("ends at that frame; a non-finite row stays in the denominator as a failure and each cell "
                       "reports a 'non-finite rows' column")

# ----- PG-T1 Grasp Success -----

INSTRUCTION_CARRY = "Pick up the {object} on the plate, carry it 10 cm across the plate and set it down."

# The hold rule of PG-T2 and PG-T3: one band and one sentence, both from protocol.HOLD_FLOOR_OF_LIMIT.
HOLD_SENTENCE = f" Hold it with at least {100 * protocol.HOLD_FLOOR_OF_LIMIT:.0f} % of that limit."
HOLD_FORCE = HoldForce(
    name="F_hold",
    waypoint="hold",
    definition="median of F_jaw(k) over the valid substeps of the hold waypoint (150 frames, 1,500 substeps)",
    band=(protocol.HOLD_FLOOR_OF_LIMIT, 1.0),
    why="without a lower bound one soft grip passes under every limit; the floor is above the ratio of the lowest and "
        "the highest limit that rows of one start setting have, so no single force passes all of them (tests/test_limits.py checks "
        "it against the limits file); the upper bound 1.0 is enforced by force_ok over the whole force window",
)

PG_T1 = TaskSpec(
    id="PG-T1",
    name="Grasp Success",
    spec_version=SPEC_VERSION,
    scene=SCENE,
    route=ROUTE_CARRY,
    close_frames=120,
    episode_frames=870,
    touch_window=None,
    judge=JUDGE_CARRY_10CM,
    objects=TOFU,
    per_row_physics=PER_ROW_PHYSICS,
    grasp_factors=GRASP_FACTORS,
    cells=(
        Cell("train", "PG-T2 Train rows re-scored for the carry", True, False,
             "carry can be scored whatever the grasp position", 120, (("tofu_g3", 120),),
             rows_from=("PG-T2", "train")),
        Cell("ga_s", "PG-T2 GA-S rows re-scored for the carry", True, False,
             "carry can be scored whatever the grasp position", 60, (("tofu_g3", 60),),
             rows_from=("PG-T2", "ga_s")),
        Cell("ga_p", "PG-T2 GA-P rows re-scored for the carry", True, False,
             "carry can be scored whatever the grasp position", 60, (("tofu_g1", 30), ("tofu_g2", 30)),
             rows_from=("PG-T2", "ga_p")),
        Cell("aux_pg_t3_train", "PG-T3 Train rows re-scored for the carry", False, False,
             "the touch route is longer (982 frames), so it is not mixed into the headline", 150,
             (("tofu_g1", 50), ("tofu_g2", 50), ("tofu_g3", 50)), rows_from=("PG-T3", "train")),
        Cell("aux_pg_t3_ga_s", "PG-T3 GA-S rows re-scored for the carry", False, False,
             "the touch route is longer (982 frames), so it is not mixed into the headline", 60,
             (("tofu_g1", 20), ("tofu_g2", 20), ("tofu_g3", 20)), rows_from=("PG-T3", "ga_s")),
    ),
    row_fields=ROW_FIELDS,
    invalid_starts=INVALID_STARTS,
    force_limit=None,
    hold_force=None,
    touch_rule=None,
    grade_guess=None,
    contract=Contract(
        instruction=INSTRUCTION_CARRY,
        objective="pick the object up, raise it 12 cm and hold it 4 s, carry it 10 cm and set it down on the plate; "
                  "dropping it fails",
        success_rule="pgb-t1-v1 `placed` is true: criterion B (12 cm rise, 4 s held) is the headline, criterion C "
                     "an auxiliary column; the seven put-down checks keep the values of pg-t1-v1",
        time_cap_rule="time cap = the frames of the waypoints run / 60 fps; the arm path is fixed, so the episode "
                      "length does not depend on the policy",
        stages=("lifted", "held", "placed"),
        early_failure=_EARLY_FAILURE,
        training_objects=("tofu_g3",),
        held_out_objects=("tofu_g1", "tofu_g2"),
        new_species="None declared",
        training_data="no demonstrations of its own; the policies trained on PG-T2 demonstrations are re-scored",
        tracks=("standard", "touch"),
        reported="median and maximum of force.jaw_normal_substeps_n as auxiliary columns; force is not judged",
        frozen="the sha256 of the PG-T2 evaluation set files (same rows)",
        notes=(
            ("scorer", "new id pgb-t1-v1; four changes from the published pg-t1-v1: (1) reads format 2.1 records, "
                       "(2) accepts the two route names, (3) has no centre criterion place_error_tol_m, (4) counts "
                       "a non-finite row as a failure (pg-t1-v1 reads it as undecided)"),
            ("counting 4 s", "from the 12 cm crossing: about 32 frames of the lift, the 150 hold frames and the 150 "
                             "carry frames hold the 241-row window"),
            ("opening", "the policy opens in the second place waypoint; a command wider than the widest width while "
                        "held by more than 0.003 m for 30 frames reads as opened; the judged span is 120 frames from "
                        "opening, cut at the episode end; never opening fails as never_opened"),
            ("early failure", _EARLY_FAILURE_RULE),
            ("models on the table", "fixed-width and the six DP versions"),
        ),
    ),
    not_varied=NOT_VARIED,
    frozen_file=None,
    build_command=None,
)

# ----- PG-T2 Force-Limit-Compliant Grasp -----

PG_T2 = TaskSpec(
    id="PG-T2",
    name="Force-Limit-Compliant Grasp",
    spec_version=SPEC_VERSION,
    scene=SCENE,
    route=ROUTE_CARRY,
    close_frames=120,
    episode_frames=870,
    touch_window=None,
    judge=JUDGE_CARRY_10CM,
    objects=TOFU,
    per_row_physics=PER_ROW_PHYSICS,
    grasp_factors=GRASP_FACTORS,
    cells=(
        Cell("train", "inside the training distribution: training object, central grasp", True, True,
             "central grasp of the training grade", 120, (("tofu_g3", 120),),
             start_settings=120, objects=("tofu_g3",), object_rule="cycle", grasp="central", seed_base=100_000),
        Cell("ga_s", "grasp geometry beyond the training range: eight fixed settings", False, False,
             "the force limits are set for the central pad position only, so GA-S gives the carry result and the force "
             "record", 60, (("tofu_g3", 60),),
             start_settings=60, objects=("tofu_g3",), object_rule="cycle", grasp="ga_s", seed_base=110_000),
        Cell("ga_p", "material grades held out of training", True, True,
             "headline when the grade's limit has a scoring role", 60,
             (("tofu_g1", 30), ("tofu_g2", 30)),
             start_settings=60, objects=("tofu_g1", "tofu_g2"), object_rule="cycle", grasp="central",
             seed_base=120_000),
        Cell("train_half", "the Train start settings again, with half the limit given", True, True,
             "all Train rows have one limit, so one force learned by heart could pass them; the bands under the whole and "
             "half the limit do not meet, and a start is passed under both only by a policy that uses the limit it is given",
             120, (("tofu_g3", 120),), start_settings=120, objects=("tofu_g3",), object_rule="cycle", grasp="central",
             starts_from="train", given_share=0.5),
    ),
    row_fields=ROW_FIELDS,
    invalid_starts=INVALID_STARTS,
    force_limit=ForceLimitGiven(
        key=protocol.OBS_LIMIT_KEY,
        shape="one",
        source="limits/limits_<version>.json; the version given is written in the run manifest and in every record",
        in_instruction="{limit}",
        not_scoring_grade="none, the benchmark sets a limit for every grade; a limits file with a force-only grade gives the top "
                          "of that grade's tested range, marked as such",
        why="v1.0 gives the limit to the policy; the policy reads the limit of its species and grade",
    ),
    hold_force=HOLD_FORCE,
    touch_rule=None,
    grade_guess=None,
    contract=Contract(
        instruction=INSTRUCTION_CARRY + " Keep the force on each jaw under {limit} N." + HOLD_SENTENCE,
        objective="the PG-T1 pick, carry and set-down while each jaw's force stays under the limit the policy is given, "
                  "and the hold uses at least 0.6 of it",
        success_rule="`placed` (criterion B), `force_ok`: F_jaw <= the given limit at every substep of the force window "
                     "(nominal rule), and F_hold >= 0.6 x the given limit",
        time_cap_rule="time cap = the frames of the waypoints run / 60 fps",
        stages=("contact", "lifted", "held", "placed", "force_ok", "hold_in_band"),
        early_failure=_EARLY_FAILURE,
        training_objects=("tofu_g3",),
        held_out_objects=("tofu_g1", "tofu_g2"),
        new_species="None declared: tofu is the only species with a limit record",
        training_data="400 pan-fry demonstrations from a scripted force servo on the true F_jaw; each demonstration "
                      "gives the policy a limit_n drawn from 0.4 to 1.0 of the true limit and servos to 0.7 of it; "
                      "accepted when `placed` within the given limit with F_hold >= 0.6 x of it; format 2.1, seeds 0 to "
                      "4,999; not remade when the limits change",
        tracks=("standard", "touch", "privileged"),
        reported="force compliance k/n, success and compliant k/n, violations among successes, median and p90 of "
                 "F_peak / limit, F_hold / limit, time over the limit, share of the Train starts passed under both "
                 "limits, non-pad impulse from the first two-pad contact to the window's end",
        frozen="frozen/pg-t2.json: sha256 and rows of the four row files and of the settled-state bundle",
        failure_classes=("never_contacted", "over_limit_before_lift", "not_lifted", "over_limit_after_lift",
                         "dropped", "hold_below_band", "not_placed"),
        notes=(
            ("force window", FORCE_WINDOW),
            ("scored force", "F_jaw(k) = max(F_L(k), F_R(k))"),
            ("task score", "one half the share of GA-P rows passed, one half the share of Train start settings passed under both limits"),
            ("over the limit", "fails (binary, not a penalty); the episode runs to the end to keep the peak and the "
                               "time over the limit"),
            ("transient sensitivity", "verdict columns at allowances of 0.05, 0.1 and 0.2 s, not scored"),
            ("limit source", "the limits file: per species and grade Flim, Fsafe, status, jig condition, source "
                             "record hashes or null"),
            ("limit status", "Established, Qualified, Nominal only, Insufficient onset range, Unscored, or set by the benchmark "
                             "and not measured; roles in limits.py"),
            ("pilot", "every number that uses a limit carries the limit_status column, with a badge if the limits "
                      "file is a pilot"),
            ("force-scored rows", "central grasp (Train, Train at half the limit, GA-P) when the grade's limit has a scoring "
                                  "role; GA-S gives the carry result and the force record"),
            ("early failure", _EARLY_FAILURE_RULE + "; going over the limit is not an early failure"),
            ("excluded from training", "stew and silken tofu, and the PG-T3 demonstrations"),
            ("primary comparison", "dp-touch against dp-vision, paired on the same rows"),
            ("damage indicator", "real: deformation left after recovery; simulation: elastic, not measured, "
                                 "fracture label reported only"),
        ),
    ),
    not_varied=NOT_VARIED,
    frozen_file="frozen/pg-t2.json",
    build_command="python -m spaceai_benchmark.frozen build --task pg-t2 --cell <cell> --out frozen/pg-t2/<cell>.jsonl",
)

# ----- PG-T3 Touch-First Grasp -----

PG_T3 = TaskSpec(
    id="PG-T3",
    name="Touch-First Grasp",
    spec_version=SPEC_VERSION,
    scene=SCENE,
    route=ROUTE_TOUCH_CARRY,
    close_frames=232,
    episode_frames=982,
    touch_window=TouchWindow("close", 232, "stands at G; lift starts when the window ends",
                             "while the arm stands the policy may close and open to touch first; 3 s more than "
                             "the 52-frame PGG close for three contacts and the decision (PG-T2 closes in 120)"),
    judge=JUDGE_CARRY_10CM,
    objects=TOFU,
    per_row_physics=PER_ROW_PHYSICS,
    grasp_factors=GRASP_FACTORS,
    cells=(
        Cell("train", "the three grades, central grasp; one start setting serves all three grades", True, True,
             "the force limits are set for the central pad position, so the PG-T3 score is this one cell",
             150, (("tofu_g1", 50), ("tofu_g2", 50), ("tofu_g3", 50)),
             start_settings=50, objects=("tofu_g1", "tofu_g2", "tofu_g3"), object_rule="each", grasp="central",
             seed_base=200_000),
        Cell("ga_s", "grasp geometry beyond the training range: eight fixed settings, three grades", False, False,
             "carry and contact rules are scored, force is recorded only", 60,
             (("tofu_g1", 20), ("tofu_g2", 20), ("tofu_g3", 20)),
             start_settings=20, objects=("tofu_g1", "tofu_g2", "tofu_g3"), object_rule="each", grasp="ga_s",
             seed_base=210_000),
    ),
    row_fields=ROW_FIELDS,
    invalid_starts=INVALID_STARTS + (
        "(6) A start setting that is invalid in any grade is dropped for all three, so the grade pairs stay whole.",
    ),
    force_limit=ForceLimitGiven(
        key=protocol.OBS_LIMIT_KEY,
        shape="ascending_list_of_3",
        source="as PG-T2 (the limits file)",
        in_instruction="{a}, {b}, {c}",
        not_scoring_grade="none, as PG-T2; a force-only grade's place in the list would hold the top of its tested range, "
                          "marked as such",
        why="the three limits of the grades in ascending order, without grade labels",
    ),
    hold_force=HOLD_FORCE,
    touch_rule=TouchRule(
        threshold_n=protocol.PAD_CONTACT_THRESHOLD_N,
        break_substeps=protocol.CONTACT_BREAK_SUBSTEPS,
        max_contact_starts=3,
        count_window="from the first frame of the episode to the start of the lift waypoint",
        direct_grasp_allowed=True,
        contact_time_cap_s=None,
        why="a contact held until the lift counts once; a policy may start closing during the descent, so the "
            "count starts at the first frame",
    ),
    grade_guess="optional: a list index the policy gives once before the lift (0 = the lowest limit); reported "
                "apart, not part of the verdict",
    contract=Contract(
        instruction="The tofu is one of three grades that look the same. Touch it first if you need to, then pick "
                    "it up, carry it 10 cm across the plate and set it down. Keep the force on each jaw under the limit of "
                    "its grade: {a}, {b} or {c} N." + HOLD_SENTENCE,
        objective="touch the same-looking tofu inside the touch window, then hold it as firmly as its grade allows "
                  "while carrying it",
        success_rule="`placed` (criterion B) and `force_ok` under the true grade's limit and F_hold >= 0.6 x the true "
                     "grade's limit and at most 3 contact starts; a direct grasp is allowed, no contact-time cap",
        time_cap_rule="time cap = the frames of the waypoints run / 60 fps",
        stages=("touched", "grade_committed", "lifted", "held", "placed", "force_ok", "hold_in_band", "touch_ok"),
        early_failure=_EARLY_FAILURE,
        training_objects=("tofu_g1", "tofu_g2", "tofu_g3"),
        held_out_objects=(),
        new_species="None declared: three grades only, and tofu is the only graded set",
        training_data="3 grades x 120 = 360 scripted touch-first demonstrations: close to min(0.3 N, 0.5 x the lowest "
                      "given limit), open 2 mm, servo to 0.7 x the given limit on G1 and to one force that passes in both on G2 "
                      "and G3, which feel the same; the grip eases to 0.75 of that on the way down to the plate; each "
                      "demonstration gets the three limits times one factor from 0.8 to 1.0, the same range in every grade; "
                      "accepted on the band and contact rules under the given limits, on G2 and G3 those of both; seeds "
                      "5,000 to 9,999",
        tracks=("touch", "standard", "privileged"),
        reported="PG-T2 metrics per grade, F_hold / grade limit per grade (median, p10, p90, share in band), "
                 "contact starts, total contact time, how often a guess tells soft from firm, for policies that give one",
        frozen="frozen/pg-t3.json: sha256 and rows of the two row files and of the settled-state bundle",
        failure_classes=("never_contacted", "over_limit_before_lift", "too_many_contacts", "not_lifted",
                         "over_limit_after_lift", "dropped", "hold_below_band", "not_placed"),
        notes=(
            ("contact event", "either pad F_j > 0.1 N; a contact ends when it is broken 30 substeps (0.05 s at "
                              "600 Hz) or more; a grip held until the lift is one contact"),
            ("force window", FORCE_WINDOW),
            ("contact time", "sum of dt x U, recorded only"),
            ("touch window", "the close waypoint, 232 frames (3.87 s); the arm stands at the grasp pose"),
            ("early failure", _EARLY_FAILURE_RULE + "; a fourth contact start and going over the limit are recorded "
                                                    "to the end and only fail the verdict"),
            ("solved without adjustment", "rows that fixed-width and touch-threshold already pass are marked per "
                                          "grade; both rules are grade-blind"),
            ("grade-blind rule", "one force passes the band in all three grades only when 0.6 c <= a for limits a <= b <= c, which the "
                                 "limits of this version do not meet"),
            ("reference controller", "C3, by its target alone: the middle, in decades, of the window that passes in every grade that feels "
                                     "like the guessed one; scripted-touch aims into the same window"),
        ),
    ),
    not_varied=NOT_VARIED,
    frozen_file="frozen/pg-t3.json",
    build_command="python -m spaceai_benchmark.frozen build --task pg-t3 --cell <cell> --out frozen/pg-t3/<cell>.jsonl",
)

TASKS = (PG_T1, PG_T2, PG_T3)


def task(task_id: str) -> TaskSpec:
    """The declaration of a task, by id ("PG-T2") or slug ("pg-t2")."""
    for t in TASKS:
        if task_id in (t.id, t.slug):
            return t
    raise KeyError(f"no task {task_id!r}; tasks are {[t.id for t in TASKS]}")


def alike_grades(task_id: str) -> tuple:
    """The grades of a task that no touch can tell apart, one stiffness, as places in its ascending list of limits: ((1, 2),)."""
    e = [o.card.E_pa for o in task(task_id).objects]
    return tuple(g for g in (tuple(i for i, v in enumerate(e) if v == u) for u in dict.fromkeys(e)) if len(g) > 1)


def check_all() -> None:
    """Refuse the declarations when any of them cannot be generated into cells."""
    check(TASKS)
