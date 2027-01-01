"""Fixed numbers of the benchmark protocol, in one place.

Every other module reads its numbers from here, so a change is one line and changes a signature.
`PENDING` marks a value that this version does not use; a run that asks for it stops rather than guess.
Values of the scene and of the tasks are in scene.py and tasks.py; force limits are in the limits file.
"""

PENDING = None

# ----- Engine and solver -----
# Exact pins: any other release, a patch release included, is refused.
NEWTON_VERSION = "1.8.0"
WARP_VERSION = "1.19.0"

# SolverVBD solves the object only; the pads and finger links are kinematic and the arm is only drawn.
SOLVER = "VBD"
MATERIAL_MODEL = "stable_neo_hookean"
# Always passed explicitly: 60 solver steps a frame of 16 iterations each, for the tofu tasks (PG-T1, T2, T3). The step length, not the iteration count, sets the error of
# the closing force: at 10, 20, 40, 60 and 120 steps a frame the peak of demonstration 133 is 100.1, 97.7, 96.3, 95.7
# and 95.1 % of the limit, and 100 iterations change the last digit only. 16 iterations hold the plate force at rest
# within 2.3 % of the weight for the stiffest tofu of the rows . Another object needs its own check of both numbers.
SOLVER_STEPS_PER_FRAME = 60
SOLVER_ITERATIONS = 16
SIM_FPS = 60
# A substep is the unit of records, force windows and counts: 1/600 s, whatever the solver steps are. A pad's force in
# a substep is the one of the solver step with the largest, and every other force is the mean over the steps (sim.py).
SUBSTEPS = 10
SUBSTEP_HZ = SIM_FPS * SUBSTEPS
SOLVER_STEPS_PER_SUBSTEP = SOLVER_STEPS_PER_FRAME // SUBSTEPS
FAST_MATH = True
# Soft self-contact is off; it would not show in CONTACT_F anyway.
SELF_CONTACT = False
GRAVITY_M_S2 = -9.81
# At rest the plate force is within 5 % of the weight.
REST_FORCE_TOLERANCE = 0.05

# ----- Contact -----
# One contact setting, on the model and on every shape the object touches.
# 1e4 N/m lets the VBD solve converge when the jaws open.
CONTACT_KE_N_PER_M = 1.0e4
# kd 0 removes the first-contact transient at its source; the force limit is read every substep.
CONTACT_KD = 0.0
CONTACT_GAP_M = 0.01
FRICTION_EPSILON_M_S = 1.0e-3
RIGID_COMPLIANT_ALM = True
FULL_SURFACE_CONTACT = False
LOG_BARRIER = False
DAT = False
# Friction is the card's mu on soft_contact_mu and on every shape, so it has no number here.
FRICTION_SOURCE = "card_mu_on_model_and_every_shape"

# ----- Scoring configuration of the force loop -----
# Every record and results file names the hash of its VALUES (parsed TOML as sorted JSON); the file ships in data/config.
# Version 6 is the one of this benchmark. Versions 3 to 5 ship for the records that name them.
SCORING_CONFIG_FILE = "scoring_config_v6.toml"
SCORING_CONFIG_FILE_SHA256 = "ff5bf132a7d363cea41edf0bb13c11abb42253cf614d8c89edb249776fcb69fe"
SCORING_CONFIG_VALUES_SHA256 = "d51d19f0072c10aff96202e9b1f9a349ee7f932769a91585c9ccf195f33be2b5"

# ----- Scored force and records -----
# F_jaw(k) = max(F_L(k), F_R(k)), F_j(k) = max(0, -a_j(k) . g_j(k)), g_j the pad's summed CONTACT_F rows.
SCORED_FORCE = "max_over_jaws_of_compressive_pad_force"
# The closing axis a_j is the pad's inner face normal, pointing from the pad to the object.
CLOSING_AXIS = "pad_inner_face_normal"
# The compressive part is kept per jaw on the net force; the outward part is recorded apart.
COMPRESSION_CLAMP = "per_jaw_net_force"
# contact.pad_in_contact is F_j above this threshold; it also starts the force window.
PAD_CONTACT_THRESHOLD_N = 0.1
# Physical lift-off is the first substep, at or after the commanded lift, of a run of this many substeps (0.05 s)
# with no support force; the support is the cell's static shapes (plate, table, photo box floor).
LIFTOFF_ZERO_SUBSTEPS = 30
# A pad contact of PG-T3 ends when the force stays at or under the threshold this many substeps.
CONTACT_BREAK_SUBSTEPS = 30
# Max over the perturbations of |log10(perturbed peak / base peak)|, replayed actions, the peak per-jaw force over
# the force window from valid substeps only; a zero peak, a window with no valid substep or a failed run gets a flag.
PEAK_DEVIATION = "max_abs_log10_peak_ratio"
# Over-limit time allowances reported beside the score, not scored (transient sensitivity).
TRANSIENT_ALLOWANCES_S = (0.05, 0.1, 0.2)
# Pad balance: a substep is not valid when
# |F_L - F_R| > M |a| + this + mu N_support + sqrt(1 + mu^2) N_other.
PAD_BALANCE_SLACK_N = 0.1
# Smallest change of the jaw setpoint that counts as a move when the force window ends or reopens:
# above float32 rounding near 20 mm (1.9e-9 m), far below one speed-capped substep (1.7e-4 m).
SETPOINT_MOVE_M = 1.0e-7
# A "force not valid" episode stays in a cell's n as a non-success, and the rate without them is reported beside it
# (eval_protocol section 2).
FORCE_NOT_VALID_COUNTING = "in_denominator"

# ----- [compare] and [check] of the scoring configuration -----
# No rollout and no score reads these. They stay because every record and results file names the hash of the values they are part of.
DEPTH_ZERO = "press_program"
DEPTH_BIN_MM = 0.1
DEPTH_ZERO_BAND_LO_N = 0.5
DEPTH_ZERO_BAND_HI_FRAC = 0.2
DEPTH_ZERO_MIN_BAND_POINTS = 5
DEPTH_ZERO_BAND_VARIANTS = ((0.4, 0.2), (0.6, 0.2), (0.5, 0.15), (0.5, 0.25))
MATCH_FORCE_FLOOR_N = 0.5
PASS_THRESHOLD_S = 0.60

# ----- Robustness, reported apart from the score -----
ROBUST_CONTACT_KE_FACTORS = (0.5, 2.0)
# Doubled: with 60 steps a frame, half of the 16 iterations no longer hold a resting 60 kPa tofu within 5 % of its weight
# (docs/e4_robustness.md).
ROBUST_ITERATION_FACTOR = 2.0
# E4 replays each record under the variants and once unchanged as the control.
ROBUST_CONTROL_REPLAY = True
# E4 rows per headline cell, two checkpoints each, four replays each: 120 x 2 x 4 = 960. PG-T2's 60 rows of G3 are 30 start
# settings under the whole limit and the same 30 under half of it.
ROBUST_ROWS = (("PG-T2", "train", 30), ("PG-T2", "train_half", 30), ("PG-T2", "ga_p", 30), ("PG-T3", "train", 30))
ROBUST_CHECKPOINTS = ("dp-vision seed 0", "dp-touch seed 0")
# Verdict flips allowed: 2 % overall, 5 % per grade.
ROBUST_FLIP_LIMIT_ALL = 0.02
ROBUST_FLIP_LIMIT_PER_GRADE = 0.05
# Which rows: the first of each cell in frozen row order, GA-P taking as many of each grade and PG-T3 whole start
# settings, so no result can choose them (e4.select_rows).
ROBUST_ROW_RULE = "first_in_frozen_order_whole_settings_equal_grades"
# The two scripted controllers of tofu_scripts.py on each task, 960 replays (docs/e4_robustness.md). They are read by e4.py alone and are in
# no signature.
ROBUST_POLICIES_V1_0 = (("PG-T2", "scripted-touch"), ("PG-T2", "scripted-width"),
                        ("PG-T3", "scripted-touch"), ("PG-T3", "scripted-width"))
# A published dp-touch against dp-vision result keeps its sign and significance under every perturbation on the PG-T2
# rows of E4: 90 rows x 2 x 4 = 720 replays.
ROBUST_DP_POLICIES = (("PG-T2", "dp-vision"), ("PG-T2", "dp-touch"))
# The type of graphics card every published result of every task is made on, by the name its driver gives. Two types round the same
# step differently, and once pads and object touch, a row can end another way. Results of another type are marked, not refused (results.py).
DECLARED_GPU = "NVIDIA H200"
# The replays of one row run on the GPU type of its records; headline E4 runs on the declared type.
ROBUST_DEVICE = DECLARED_GPU

# ----- Policy interface -----
POLICY_HZ = 30
SUBSTEPS_PER_POLICY_STEP = SUBSTEP_HZ // POLICY_HZ
# One absolute jaw-width target; commands are clipped to this range (URDF inner pad faces).
JAW_WIDTH_RANGE_M = (0.0, 0.1285)
# The runner clips the width rate every substep and counts clips in policy_action_rate_limited.
JAW_SPEED_CAP_M_PER_S = 0.1
# The jaw goes to a command at one even speed over the policy step, under that cap (gripper.JawRateLimiter.step with
# `left`), so a slow close has no force peak at each step (docs/eval_protocol.md 6.1).
JAW_MOTION = "evenly until the next command"
# Start width and first command: min(open width, width across the closing axis + this margin).
START_WIDTH_MARGIN_M = 0.030
# A policy predicts up to 16 steps and runs the first CHUNK_EXECUTE of them before it is asked again.
CHUNK_PREDICT_MAX = 16
# 1: the rollout signature carries it, so the floors and DP must share it;
# scalar answers are asked every step anyway; DP's two-step observation history is two consecutive steps only when it
# is asked every step; and 8 unobserved steps of the slow close (1.33 mm) exceed the force margin of every grade.
CHUNK_EXECUTE = 1
# One policy response longer than this stops the run with an error and the row counts as failed.
POLICY_RESPONSE_TIMEOUT_S = 60.0
OBS_CAMERAS = ("rgb.front", "rgb.wrist")
IMAGE_HEIGHT = 320
IMAGE_WIDTH = 320
# The list that the rollout signature holds. A policy is handed less: runner/manifest.py, STANDARD_INPUTS.
OBS_STATE_KEYS = (
    "robot.gripper_width_m",
    "robot.gripper_width_cmd_m",
    "robot.arm_q",
    "robot.ee_pose",
    "robot.phase",
    "sim_time_s",
)
OBS_LIMIT_KEY = "limit_n"
# Inputs a standard or touch policy may not read; a privileged run may, and is never headline.
FORBIDDEN_INPUTS = (
    "object.*",
    "force.*",
    "contact.*",
    "stress.*",
    "deformation_gradient.F",
    "contact point lists",
    "card values",
    "grade labels",
    "row id and seed",
    "ground-truth success",
    "touch.* outside the touch track",
)
TRACKS = ("standard", "touch", "privileged")
HEADLINE_TRACKS = ("standard", "touch")

# ----- Touch sensor model -----
# touch.jaw_force_n[2]: median of F_j over the last policy interval, noise, quantization, one policy step late, no filter.
# The median stays at kd 0: one- or two-substep values at contact onset or break can remain, and it ignores up to 9.
# Noise and quantization are added after the median, so they are not the reason for it.
TOUCH_KEY = "touch.jaw_force_n"
TOUCH_STATISTIC = "median"
TOUCH_WINDOW_SUBSTEPS = SUBSTEPS_PER_POLICY_STEP
TOUCH_NOISE_SIGMA_N = 0.05
TOUCH_QUANTUM_N = 0.08
TOUCH_DELAY_POLICY_STEPS = 1

# ----- Floor baselines -----
# Two-speed close: at the speed cap to the public nominal width + 5 mm, then at v_slow.
BASELINE_FAST_MARGIN_M = 0.005
# fixed-width stops at the public nominal width times this factor.
BASELINE_FIXED_WIDTH_FACTOR = 0.95
# touch-threshold holds once the larger touch reading reaches this fraction of the (lowest given) limit.
BASELINE_TOUCH_FRACTION = 0.5
# v_slow <= overshoot x F_min / (k_max x stop delay), with a stop delay of two policy steps.
BASELINE_OVERSHOOT_FRACTION = 0.25
BASELINE_STOP_DELAY_POLICY_STEPS = 2
# k_max is the stiffest grade's jaw-direction contact stiffness. Not used in this version.
BASELINE_K_MAX_N_PER_M = PENDING
# The baselines use runner/n21.py, SLOW_M_S.
BASELINE_V_SLOW_M_S = PENDING

# ----- Evaluation set -----
# 60 rows per cell; the Train cells are larger (PG-T2 120, and the same 120 starts again under half the limit; PG-T3 150), as
# tasks.py declares.
ROWS_PER_CELL = 60
TOTAL_ROWS = 570
# Evaluation seeds start here; every task's demonstrations have a band of their own below it. Those of PG-T4 to PG-T7 are released, too;
# the code of these tasks is not in this version.
EVAL_SEED_MIN = 100_000
DEMO_SEEDS = (("PG-T2", 0, 4_999), ("PG-T3", 5_000, 9_999), ("PG-T4", 10_000, 14_999), ("PG-T5", 50_000, 54_999),
              ("PG-T6", 65_000, 68_999), ("PG-T7", 75_000, 78_999))
# PG-T2 demonstrations: the policy gets this fraction of the true limit, drawn uniformly,
# servos the true F_jaw to DEMO_SERVO_FRACTION of what it got, and a demonstration counts when it is placed without
# going over the limit it got. DEMO_COUNT_PG_T2 are kept, the same number from each band of DEMO_LIMIT_BANDS_PG_T2:
# a run with a low limit is turned down more often, and a set in plain seed order would lean to the high limits.
DEMO_LIMIT_FRACTION = (0.4, 1.0)
DEMO_LIMIT_BANDS_PG_T2 = (0.4, 0.55, 0.7, 0.85, 1.0)
DEMO_SERVO_FRACTION = 0.7
DEMO_COUNT_PG_T2 = 400
# PG-T3 demonstrations: the grade follows the seed in turn, so the first 120 accepted of each
# grade in seed order make the kept set. The touch stops at min(DEMO_PROBE_FORCE_N, DEMO_PROBE_LIMIT_FRACTION x the
# lowest given limit), then the jaws open DEMO_PROBE_OPEN_M and close again to DEMO_SERVO_FRACTION x the grade's limit.
# G2 and G3 are equally stiff, and a demonstration must not answer one feel in two ways: both are gripped at the same force, one
# that passes in both, DEMO_SHARED_TARGET of the way from the floor of the higher limit (0.6 x) up to the lower limit. From
# DEMO_EASE_PHASE on, the descent to the plate, the grip eases to DEMO_EASE_FRACTION of that: the press on the plate at the end of
# it raised the force to 1.2 times the target (docs/eval_protocol.md 3).
# A PG-T3 seed draws its factor like a PG-T2 one, and only seeds with a factor in DEMO_LIMIT_FRACTION_PG_T3 are used, in
# all three grades, so a low given limit does not tell the grade. At the set-down the pads press the tofu on the plate, and from a
# factor of 0.8 on a G1 demonstration stays inside its given limit. An evaluation gives the full limits, a factor of 1.
DEMO_COUNT_PG_T3_PER_GRADE = 120
DEMO_LIMIT_FRACTION_PG_T3 = (0.8, 1.0)
DEMO_PROBE_FORCE_N = 0.3
DEMO_PROBE_LIMIT_FRACTION = 0.5
DEMO_PROBE_OPEN_M = 0.002
DEMO_SHARED_TARGET = 0.35
DEMO_EASE_PHASE = "place"
DEMO_EASE_FRACTION = 0.75
# Above this force the jaws close at the contact speed, so the soft
# and the firm grade differ in more touch readings, and the touch is held this many policy steps to average its noise.
# The contact speed of the demonstrations of PG-T2 and PG-T3 is 5 mm/s: a grade of 10 kPa is so soft that a slower close reaches 0.6 of
# the limit only after the lift has begun (docs/eval_protocol.md 6.1).
DEMO_CONTACT_FORCE_N = 0.05
DEMO_CONTACT_SPEED_M_S = 0.005
DEMO_PROBE_HOLD_STEPS = 8
# Spacing of the cells' seed bases in tasks.py, so a cell may try at most this many candidates.
CELL_SEED_BAND = 10_000
# Training seeds of the learned baselines, dp-vision and dp-touch; any other model needs one checkpoint (results.py).
DP_SEEDS = (0, 1, 2)

# ----- DP baselines -----
DP_LEROBOT_VERSION = "0.7.0"
# Both cameras, resized 320 -> 96 by an integer box filter before training and at run time.
DP_IMAGE_HW = (96, 96)
# The state: jaw width, time and the given limit; dp-touch adds the two touch readings. The time stands in for the
# phase, which no policy may read; every PG-T2 row starts its phases at the same times.
DP_STATE_KEYS = ("robot.gripper_width_m", "sim_time_s", OBS_LIMIT_KEY)
# Two observation steps at 30 Hz and 16 predicted steps; CHUNK_EXECUTE of them run.
DP_N_OBS_STEPS = 2
DP_HORIZON = 16
# No pretrained backbone, GroupNorm: the baselines learn from the released demonstrations alone, so LeRobot's default ImageNet
# weights are off.
DP_PRETRAINED_BACKBONE = False
DP_USE_GROUP_NORM = True
# Batch 64 is the main run; 256 trains beside it as the backup, and only held-out demonstrations choose between them.
DP_BATCH = 64
DP_BATCH_BACKUP = 256
DP_LR = 1.0e-4
# Steps: 100,000, or fewer when the training budget cannot fit them at the slower policy's measured time per step;
# both policies train the same number.
DP_MAX_STEPS = 100_000
DP_TRAIN_BUDGET_H = 36.0
DP_NUM_WORKERS = 8
# The diffusion noise at run time comes from this constant seed, reset every episode; a row id or seed never reaches
# the policy.
DP_SAMPLE_SEED = 0

# ----- Force limits -----
# Minimum holding force per jaw, m g / (2 mu) at 13.3 g and mu 0.5.
MIN_HOLD_FORCE_N = 0.13
# A grade whose limit is under this multiple of the minimum holding force is force-only.
LIMIT_TO_HOLD_MIN_RATIO = 3.0
# The least holding force of PG-T2 and PG-T3, as a share of the given limit. No one force may pass all rows of one start
# setting, so it is above the ratio of the lowest and the highest of their limits (the half and the whole in PG-T2, G1 and G3 in PG-T3);
# docs/eval_protocol.md has the numbers, and tests/test_limits.py fails when the limits in use no longer allow it.
HOLD_FLOOR_OF_LIMIT = 0.6

# ----- Statistics -----
INTERVAL = "wilson"
INTERVAL_LEVEL = 0.95
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
# The bootstrap draws start settings: one draw takes all rows of that setting and all of the model's training seeds.
BOOTSTRAP_UNIT = "start_setting"
RESULT_STATUSES = ("complete", "partial", "non-headline")

# ----- Records -----
RECORD_FORMAT = "physgraspgen-public"
RECORD_FORMAT_VERSION = "2.1"
# Baseline records and evaluation data are CC BY 4.0.
RECORD_LICENSE = "CC-BY-4.0"

# ----- What only a report reads -----
# Does a simulated grade-blind fixed-force rule pass the PG-T3 band in all three grades?
PG_T3_GRADE_BLIND_RULE_PASSES = PENDING

TASK_IDS = ("PG-T1", "PG-T2", "PG-T3")


def demo_seed_band(task_id: str) -> tuple:
    """First and last demonstration seed of a task."""
    return next((lo, hi) for t, lo, hi in DEMO_SEEDS if t == task_id)


def require(name: str):
    """Return a protocol value, and stop with a clear message if it is still pending."""
    if name not in globals() or name.startswith("_") or name == "require":
        raise KeyError(f"protocol has no value {name}")
    value = globals()[name]
    if value is PENDING:
        raise RuntimeError(f"protocol value {name} is not used in this version")
    return value


def pending() -> tuple:
    """Names of the protocol values that this version does not use."""
    return tuple(k for k, v in globals().items() if k.isupper() and k != "PENDING" and v is PENDING)
