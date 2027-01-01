# Evaluation protocol

How a model is evaluated on the benchmark, section by section. The numbers live in code and are not repeated here
unless a reader needs them to follow the text: `protocol.py` (fixed numbers), `scene.py` (the shared scene), `tasks.py` (the three task
declarations) and `limits/` (the force limits). Values marked `PENDING` in `protocol.py` are not used by any run or score of this version.

The tofu force limits are 1.0 N (G1, silken tofu), 2.5 N (G2, tofu for stew) and 3.4 N (G3, tofu for pan-frying),
`limits/limits_20261224_press.json` (section 13).

## 1. Terms

| Term | Meaning |
|---|---|
| row | one frozen start state: object, grade, pose, grasp setting, settled state and arm plan |
| cell | a set of rows that tests one thing (training distribution, grasp geometry, held-out grades) |
| headline cell | a cell whose rate is reported as the task's result; the others are reported beside it |
| record | one episode in format 2.1 (`record_format.py`), the only thing a scorer reads |
| F_jaw | max(F_L, F_R) at a substep; F_j is the compressive part of the pad's summed contact force along its inner face normal |
| limit | the largest force allowed on a grade, from the limits file (section 13 for the tofu); `limit_n` is what the policy is told |
| track | standard, touch or privileged: which inputs the policy may read |
| signature | a sha256 over the settings that can change a verdict (section 8) |

## 2. Tasks and their contracts

All three tasks share one scene and one physics, so PG-T1 can re-score PG-T2 records. The arm follows a fixed,
scripted path; the policy commands only the jaw width. The time cap is the length of the path, so episode length does
not depend on the policy.

| Task | What the policy must do | Success |
|---|---|---|
| PG-T1 Grasp Success | pick the tofu up, raise it 12 cm, hold 4 s, carry it 10 cm and set it down | pgb-t1-v1 `placed` (criterion B); criterion C is an auxiliary column |
| PG-T2 Force-Limit Grasp | the PG-T1 pick and carry while each jaw stays under the limit it is given and the hold uses at least 0.6 of it; the Train starts are run twice, with the whole limit and with half of it | `placed`, `force_ok`: F_jaw <= the given limit at every substep of the force window, F_hold >= 0.6 x that limit |
| PG-T3 Touch-First Grasp | the tofu is one of three grades that look almost the same; touch it, then hold it under its limit and with at least 0.6 of it | `placed`, `force_ok` under the true grade's limit, F_hold >= 0.6 x that limit, at most 3 contact starts |

The force window runs from the first pad contact (either F_j > 0.1 N) through the substep before the first outward
jaw setpoint at put-down. If the jaw width setpoint moves inward again after the window has ended, the window reopens
until the next outward setpoint move, or through the episode end (`tasks.FORCE_WINDOW`). Going over the limit fails
the verdict but is not an early failure: the episode runs on, so the peak and the time over the limit are recorded.
Each task's contract (stages, failure classes, reported columns, training data, force window) is its `Contract` in
`tasks.py`.

**The motion verdict, criterion B** (`pgb_t1.py`, values in `tasks.JUDGE_CARRY_10CM`). PG-T2 and PG-T3 use it too.

- **Lifted:** the centre of the tofu rises 12 cm above where it lay.
- **Held:** it stays at 12 cm or more for 4 s from that moment.
- **Carried:** from the lift to the opening the tofu moves less than 2 cm in the jaws and is not dragged over the plate by more than 2 cm.
- **Placed:** the jaws open, that is, their commanded width stays more than 3 mm above the widest of the hold for 30 frames (0.5 s). At the end, at
  most 120 frames (2 s) after the opening, the whole tofu lies inside the place square. It is set down at 0.3 m/s or less, comes down no more than
  1 cm faster than twice the tool, falls 1 cm or less after the opening and is pushed 1 cm or less. Once the jaws are open nothing of the gripper
  touches it, and in the last 30 frames it moves 2 mm or less.

**Hold floor.** On a force-scored row of PG-T2 and PG-T3, F_hold, the median of F_jaw over the valid substeps of the hold
waypoint, must be at least 0.6 x the row's limit, the boundary included (`protocol.HOLD_FLOOR_OF_LIMIT`). GA-S rows only
record it.

- **What it is for.** The floor and the cell that gives half the limit (`train_half`) ask a policy to use the limit it is given. No single force may
  pass one start under both limits of PG-T2, and none may pass one start in all three grades of PG-T3. A floor above 0.5 does the first. For the
  second, the floor times the largest limit has to be more than the smallest one: 0.6 x 3.4 = 2.04 N against 1.0 N. `tests/test_limits.py` checks
  both on the limits file that ships.
- **Where one force passes two kinds of row.** Stew and pan-fry tofu have the same stiffness here and differ only in their limit
  (section 13), so a force may pass both. That is allowed:

  | Rows | Hold that passes | Shared with the row above |
  |---|---|---|
  | G1, limit 1.0 N | 0.6 to 1.0 N | |
  | G3 under half its limit, 1.7 N | 1.02 to 1.7 N | none |
  | G2, limit 2.5 N | 1.5 to 2.5 N | 1.5 to 1.7 N |
  | G3, limit 3.4 N | 2.04 to 3.4 N | 2.04 to 2.5 N |

  A policy that always grips with one force gains little from it, because a start counts only when all of its rows pass: it scores 0
  on PG-T3 and at most 25 % on PG-T2 (section 10).

**Valid substeps.** F_jaw is read only on valid substeps. A substep in the force window is not valid when the two pads
do not balance along the closing axis, that is when

|F_L − F_R| > M|a| + 0.1 N + μ·N_support + √(1 + μ²)·N_other.

- N_support is the summed normal force of the substep's `contact.non_pad` events on the support. The support is the
  cell's static shapes (`body_id` −1), which the runner reports as `plate` (floor and rim), `table` and
  `photo_box_floor`; in a grasp it is the plate floor. It can push along the closing axis only through friction.
- N_other is the summed normal force of every other event, robot links and other objects, whose direction the record
  does not give.
- So the per-contact bounds add when several contacts occur in one substep, and with no non-pad contact the
  allowance is M|a| + 0.1 N. Every `contact.non_pad` event of the substep counts, before lift-off too; the window for the reported
  impulse below does not apply here.
- μ is the card's friction coefficient, the row's `mu`: the scoring configuration has `mu = "card"`, and the runner
  puts the card's μ on the model and on every shape, so the support and the other contacts share it.
- M is the row's `mass_kg`, from the frozen row the record names (`benchmark.row_id`); it is not a record field.
- |a| is the magnitude of the object's acceleration, estimated from the record: the central second difference of
  `object.centroid` at 60 Hz, (c[s+1] − 2 c[s] + c[s−1]) x 60², given to the row's 10 substeps; the first and last
  rows take their neighbour's value. |a| bounds the closing-axis component of the same estimate, so using the
  magnitude can only keep a substep that the component would leave out, never the reverse; a contact shorter than one
  frame can still be underestimated. A substep whose allowance is not finite is not valid.

Invalid substeps are left out of `force_ok`, the peak and F_hold, and the scorer reports `force not valid` with their
count. An episode that would fail only on invalid substeps is reported `force not valid`, not a failure. Such an
episode stays in the cell's n as a non-success, and the cell's rate without these episodes is reported beside it
(`protocol.FORCE_NOT_VALID_COUNTING`).

**Non-pad contact window.** This window sets what the reported non-pad impulse covers; it does not narrow the allowance above. Robot links and other objects count from
the first two-pad contact through the first end of the force window. The support counts from physical lift-off until
the start of the place phase; the planned set-down is expected support contact. Lift-off is the first substep, at or
after the commanded lift onset, that starts a run of at least 30 substeps (0.05 s at 600 Hz) with no support force;
the commanded onset and the lag are logged beside it.

## 3. Objects, training and held-out

One species, tofu, in three grades that share mesh, texture and colour: G1 is silken tofu (E 5 kPa, limit 1.0 N), G2 tofu for stew
(10 kPa, 2.5 N) and G3 tofu for pan-frying (10 kPa, 3.4 N). PG-T1 and PG-T2 train on G3 and hold G1 and G2 out (the GA-P
cell). PG-T3 trains on all three: press the tofu, then move it with a force that is right for it. By touch a policy can tell silken
tofu from the two others. G2 and G3 feel the same, and a hold of 2.04 to 2.5 N is right for both. No single jaw width
passes all three grades of a start, so a policy has to find out which force suits the tofu. How the grades look in the images is in
[pgb_t3.md](pgb_t3.md#score).

**Training data.** The benchmark gives the demonstrations of its tasks, PG-T2 400 scripted
force-servo demonstrations (seeds 0 to 4,999; 100 with a given limit in each of 0.40 to 0.55, 0.55 to 0.70, 0.70 to 0.85 and 0.85 to 1.0
of the true one), PG-T3 3 x 120 touch-first demonstrations (seeds 5,000 to 9,999). The demonstrations of PG-T4 to PG-T7, tasks that are
not in this version, count as released demonstrations too; their seeds are in `protocol.DEMO_SEEDS`. A headline model trains on no other demonstrations of our tasks. It may
start from pretrained weights, for example an ImageNet backbone or a robot foundation model, if its model card names them
(section 12). A model trained on more demonstrations of our tasks is non-headline and reported apart, as "additional data"; that includes demonstrations
that went into the weights it started from. All other training data counts as additional data too: data of other tasks
made with our simulator, new episodes generated from the released demonstrations, and practice in our simulator, such as
reinforcement learning or corrected rollouts. Changing only the images of the released demonstrations during training (crop,
colour, noise) does not count, and neither do named weights pretrained on another benchmark's demonstrations of a
similar task. A model that uses named weights and no released demonstrations can be headline.

**What may be made from the demonstrations.** Labels read from the columns of a demonstration, such as the jaw width at the grasp, are the
demonstration itself. Changed images do not count, as said above. Everything else is additional data: rows with other values, an episode
simulated anew from the start of a demonstration, a scene that no demonstration shows. Nothing may be made from the rows in `frozen/` or from a
scene of an evaluation, not even as additional data. What is made is for training alone: in an evaluation the model reads only what its track
allows.

A model trained on the PG-T3 demonstrations, alone or beside others, is non-headline on PG-T1 and PG-T2: they hold G1
and G2, which these tasks hold out, so GA-P would no longer be tofu the model has not seen. It can be headline on PG-T3.
The PG-T2 demonstrations are all on G3 and leave all three tasks open. No other task holds out what the demonstrations of
another one show.

**How the demonstrations grip.** Both kinds close at 5 mm/s, the touch and the last step to the grip included.

- **PG-T2** gives 0.4 to 1.0 of the true limit and grips at 0.7 of what it gives.
- **PG-T3** gives 0.8 to 1.0 of the true limits, the same range in every grade, so a low limit does not tell the grade. It touches,
  opens and closes again. G1 is gripped at 0.7 of the given limit.
- **G2 and G3 are gripped at the same force,** because they feel the same and one touch must not be answered in two ways: at 35 % of
  the way from 0.6 of the G3 limit up to the G2 limit, 2.20 N under the full limits. A demonstration of either grade counts only if it
  passes under the limits of both.
- **Before the set-down the PG-T3 grip eases** to 0.75 of its force, over the descent to the plate. The pads press the tofu on the
  plate at the end of it, which raises the force by about a fifth; without the easing the peak would leave the narrow range that G2
  and G3 share. PG-T2 has room for the press and does not ease.

**Contact stiffness.** The contact ke is 1e4 N/m, at which the tofu leaves the pads without drag when the jaws open. The solver and contact settings
of the tofu tasks are in `scoring_config_v6.toml`, and every record and results file of these tasks names the hash of its values.
`friction_epsilon` is 1e-3.

**How a card and a limits file are named.** Rows, records, demonstrations and results files name a card and a limits file by its sha256. For the four
cards of the tofu and `limits_20261224_press.json` that name is fixed in `runner/cards.py` and `limits.py` (`NAMED_BEFORE`) and holds as long as
every value that a simulation or a score reads is the same; a change of wording keeps the name, and a change of a value does not. Of a card the
name, E, nu, density, damping, particle radius, friction, turn, mesh and a stated force limit are compared, and of a limits file everything but its
notes. Runs and scores take the limit from the limits file and the solver settings from the scoring configuration, whose hash every record names.
`tests/test_names_kept.py` holds the values.

## 4. Ranges and evaluation cells

Every row draws its own object scale (x 0.95 to 1.05 per axis), stiffness spread (E x 0.85 to 1.15, not shown to the
policy), yaw (+-5 deg), pick point jitter, arm start pose, front camera swing and light direction, from seed
`seed_base + i` of its cell. The draws are written in the row, so every model sees the same values.

| Task | Cell | Rows | Tests | Headline |
|---|---|---|---|---|
| PG-T2 | train | 120 | G3, central grasp | yes |
| PG-T2 | train_half | 120 | the same 120 starts, given half the limit | yes |
| PG-T2 | ga_s | 60 | G3, eight fixed grasp settings (lateral offset +-15 mm, approach yaw +-30 deg, clearance 3 or 9 mm) | no |
| PG-T2 | ga_p | 60 | G1 and G2, alternating | yes, when both grades have a scored limit |
| PG-T3 | train | 150 | 50 start settings x 3 grades | yes |
| PG-T3 | ga_s | 60 | 20 start settings x 3 grades, grasp settings as above | no |
| PG-T1 | train, ga_s, ga_p | 120, 60, 60 | the PG-T2 rows re-scored for the carry | yes |
| PG-T1 | aux_pg_t3_train, aux_pg_t3_ga_s | 150, 60 | the PG-T3 rows re-scored; longer route, kept apart | no |

## 5. Frozen start states and their hashes

The rows are frozen once (`freeze.py`, [frozen_starts.md](frozen_starts.md)): candidates are drawn in seed order, each is settled
on the plate on the GPU, and the first n that pass every rule become the cell's rows. A candidate is rejected when
the object does not come to rest (support within 5 % of the weight, centre of mass under 1 mm/s), when the arm plan
has no elbow-up IK or a link comes too close, when a closed pad would cut into the plate, or when a joint would move
faster than its limit. Rejected candidates are listed with their reason; rows are never chosen by a policy's result.

Each row stores its settled state and its arm plan as files with their sha256, and the manifest's
`frozen_set_sha256` covers the force cards and every row file. Evaluation restores the settled state and does not
settle again.

**Every row can be passed.** The controller that makes the demonstrations (`--policy force-servo`) ran all 570 rows of this set once,
without cameras, on H200 cards, 30 rows side by side. It gripped as the demonstrations do (section 3), here with the
full limits: at 0.7 of the given limit in PG-T2 and for G1 of PG-T3, and at 2.20 N for G2 and G3 of PG-T3.
A row counted as passed here when it was placed, stayed under the limit and was held with at least 0.6 of it, on `ga_s` too, where
the score does not ask for the hold.

| Cell | Rows | Passed | F_hold / given limit | Largest peak / given limit |
|---|---:|---:|---|---:|
| PG-T2 train | 120 | 120 | 0.681 to 0.691 | 0.856 |
| PG-T2 train_half | 120 | 120 | 0.679 to 0.688 | 0.870 |
| PG-T2 ga_p | 60 | 60 | 0.632 to 0.689 | 0.952 |
| PG-T2 ga_s | 60 | 60 | 0.679 to 0.699 | 0.815 |
| PG-T3 train | 150 | 150 | 0.632 to 0.871 | 0.960 |
| PG-T3 ga_s | 60 | 60 | 0.631 to 0.876 | 0.918 |

For PG-T3 the limit is that of the row's grade. The peaks are over the valid substeps; a reading of 0.991 of the limit on PG-T3 `ga_s`
was on a substep that fails the pad balance. The controller reads the true jaw force, and on PG-T3 it is told the grade, so this is no
score to compare a policy with: it shows that each row can be passed, not how hard it is.

## 6. Scene, scripted arm plan and policy interface

The scene is `plate_cell_v1`: a UR7e with a Robotiq 2F-140 over a plate on a table. Only the object is simulated
(Newton 1.8.0, SolverVBD, 60 fps x 60 solver steps of 16 iterations). Records, windows and counts use substeps of
1/600 s, 10 a frame and six solver steps each: a pad's force in a substep is that of the solver step with the largest,
and every other force is the mean over the six. The two pads and the finger links are kinematic, posed from the arm path
and the jaw width through the URDF linkage; the arm is drawn from the joint values of the row's frozen plan.

The policy runs at 30 Hz. It may read the front and wrist RGB images (320 x 320), the jaw width, the time and
`limit_n`, and it is told the task, its sentence and this rate; the touch track adds `touch.jaw_force_n`, the median of
F_j over the last policy interval with noise and quantization, one step late. It may not read object state, true
forces, contact lists, card values, grade labels, the row id or the seed. Its action is one absolute jaw-width
target, clipped to the stroke and rate-limited to 0.1 m/s. It predicts up to 16 steps and is asked
again at every step (`CHUNK_EXECUTE` 1); it may answer several of these steps from one prediction (`per_prediction`, section 12). The jaw reaches
the command evenly by the next step (6.1). Each run
declares its inputs, track and chunk in its run manifest, and the runner refuses a run whose policy reads more than its
track allows.

**A policy decides from what it is handed in its own episode, on every task, and from nothing else** besides what was fixed before the run:
its weights, normalisation and constants. It runs in the same process as the runner, so more is within its reach: the order in which the
episodes are called, the names of the log files, the runner's own data in memory, the rows in `frozen/` and, in a batch, the observations
of other episodes. It may use none of these to choose an action or to find out which row, start or grade it has. It may answer several
episodes in one batch when each answer is, but for rounding, the one it would give alone. So a policy that draws random numbers keeps a
generator for each episode: from a shared one, what it does in one episode would depend on the others. This is a rule, and the runner does
not check it.

### 6.1 How the jaw follows a command

A command arrives every 1/30 s. The jaw goes to it at one even speed over that time, the way left divided by the
substeps left before the next command, and never faster than 0.1 m/s; the next command starts from the width of that
moment (`gripper.JawRateLimiter.step` with `left`). The rule is in the rollout signature and in scoring configuration v6
(`[jaw]`).

A command is reached at the end of its step, so the force a policy reads, a median over the last step, is taken while the jaw still moves. Records
with another jaw motion have another rollout signature, and the replay, the record tool and the demonstration check refuse them.

## 7. Episode, time cap and early failure

An episode restores the row's settled state, starts the jaws at min(open width, width across + 30 mm) and runs the
task's route to its end: 870 frames (14.5 s) for PG-T1 and PG-T2, 982 for PG-T3, whose close waypoint is 232 frames
long so there is time to touch. An episode that goes wrong, by a drop or a force over the limit, runs on to its end; a non-finite row stays in the denominator as a failure. So does a row whose policy raised or gave no usable
command (`policy_error`; the runner exits with 3 and there is no record). When one call
answers several rows and raises, every row it was asked for counts as failed, except when the graphics card had no memory left:
those rows run again. Once the touch signal is not finite a policy is not asked again and its last command holds, so a policy with
touch and one without end such a row alike. A row stopped by the machine, such as a killed job, has no result yet and is run
again: `run_benchmark.py` does it at its next start, and with a smaller `--together` the rows need less memory. In its reports a row
whose policy failed is in the counts, the rates and the starts, as in the results file.

### 7.1 Rows side by side in one model

`run_benchmark.py` and `tools/dp_eval_shard.sh` run 30 rows of a policy side by side in one model, a world each
(`runner/together.py`); the first scores them too, the second splits the rows among machines. A substep costs nearly the same for
thirty small worlds as for one, and 30 divides both tasks: 360 rows of PG-T2 and 210 of PG-T3 are 19 bundles. Worlds share no contact.
Each row keeps its own card, light, image noise, history and sampling noise, and its object keeps the particle colours, so the
solving order, that it has alone.

Use a new output folder for each checkpoint. The folder of another checkpoint, or of another way to run the same weights
(`SPACEAI_DP_SAMPLER`, `SPACEAI_DP_RUNS`), is refused. Of a policy given as `module:function`, `run_benchmark.py` checks the weights that
`SPACEAI_POLICY` names and nothing else.

**A row gives the same bytes in a bundle as alone**, on one graphics card with the same library versions, as long as its policy does.
With our Diffusion Policy that was checked on eight PG-T2 rows of dp-touch, in one bundle and alone, with 100 steps of DDPM and with
ten of DDIM, on an RTX 5090 and on an H200: 8 of 8 in all four. On the H200 each of the eight was also in a bundle of 30 (DDIM), 8 of 8.
Three things make it so:

- The network of our baselines always answers a batch of 30, blanks in the free places, and a row has the same place at every
  call, its number in its cell modulo 30. The last bits of an answer change with the size of the batch and, on some cards, with
  the place in it, but not with what is in the other places.
- Contact forces are summed exactly, whatever the order of the threads.
- A row's images are drawn from a model of its own scene. Drawn from the model of all the rows, a pixel could be one level off:
  of two surfaces at the same distance the ray tracer keeps the one it finds first.

**How far a score moves by rounding alone.** Another kind of card, or another version of a library, rounds differently. The Train, GA-P and GA-S rows
of PG-T2 (240) with dp-touch, seed 0, were run six times, with every command off by up to 1e-6 m or 2e-9 m and on an RTX 5090 and an H200 (on an
earlier version of the tofu): 184 to 189 rows passed, and up to 5 verdicts differed from the first run. **So a difference of up to 5 of the 240 rows
(2.1 points) between two models on PG-T2 is within rounding.** The same number is used for PG-T3.

A record says how many rows ran together and which was which (`generation_provenance.worlds`, 1 when alone, and `world`), and the
batch its policy was asked in, where the policy names one (`policy_batch`). The batch of 30 and the fixed places are settings of our
baselines, not rules of the benchmark: a submitted policy may answer the rows of one step in a batch (`Policy.together`) or be asked row
by row (`act`). If its answers depend on the size of the batch, its rows can differ slightly from the same rows alone.

A policy of your own is given as `--policy module:function` (`outside.py`). It is told the task and its sentence, never the row, and is
shown only the inputs it declares. `run_benchmark.py --policy module:function` runs it on every row of a task, `run_episode` on one.

## 8. Records (format 2.1) and the evaluation signature

Each episode becomes one record: per step the robot, object, force and contact columns, per substep the jaw forces,
and a footer with the row, the limit given, the hashes of the mesh, settled state, arm plan and checkpoint, and two
signatures. `record_check.py` refuses a record with missing or malformed columns, nulls, wrong shapes, a footer that
does not match, or a signature that is not the release's. With `--limits` it also refuses a `limit_n` that is not
the one the limits file gives the row's grade.

The rollout signature (`rollout.py`) covers everything that decides the trajectory: the task declaration, the solver
and contact settings, the scene and arm plans, the frozen set, the gripper model, the policy interface, the reset
rule, the force cards, the sensor models and the limit given. The scoring signature covers the scorer, its constants,
the limits and the force cards. They are kept apart so a change of the force limits does not look like a change
of the rollouts: records made before a limits update can be re-scored on the CPU, unless the policy read `limit_n`.

Only what changes a rollout or a score enters a signature. Of the limits file these are the numbers: the limit given to the policy
in the rollout signature, the limits and roles of the task's grades in the scoring signature. Its name, its notes and how the limits
were found stay outside, and the results file names it for the record. Of the scoring configuration the rollout signature takes the
solver and the contact settings; the values of the force card check, such as s, change no rollout.

## 9. Scoring of each task, and when a result is refused

The scorers read only the record files, on the CPU. PG-T1 uses `pgb-t1-v1` (`pgb_t1.py`), which refuses a record
for `listing`, `unreadable`, `format`, `label`, `recorded_fps`, `columns`, `rows`, `n_steps`, `trajectory_cut`,
`task_block`, `task`, `values` or `phase_row`. Its report (`pgb_t1_report.py`) also refuses a record for `record_check`
(`record_check.py` finds a problem in it), `source` (a demonstration), `cut_short`, `row_twice`, `row_unknown`,
`frozen_row` or `scoring_config`, and the run for `checkpoint`, `track`, `rows_missing` or `rows_extra`; a run that is
scored before all of its rows are there says so (`partial`).

PG-T2 and PG-T3 use `pgb-t2-v1` and `pgb-t3-v1`. Both refuse a record by the same rules: those of `pgb-t1-v1`, and those in the table of
[pgb_t2.md](pgb_t2.md#refusals), among them a row that is there twice or differs from the frozen row, an engine that is not exactly Newton 1.8.0
and Warp 1.19.0, and another scoring configuration. The run itself is refused when it has no valid run manifest, which is also the case when the policy
lists inputs that its track does not allow, when rows are missing and no part was asked for (`--allow-partial`), or when the frozen set, the
limits file or the rollout signatures are not those of the release it is scored against. The report ends with exit code 2 when it refused anything.

## 10. Statistics: intervals and how task scores combine

Each cell reports k/n with the Wilson 95 % interval (`stats.wilson`). n counts every scored row: a non-finite row is a
failure and stays in n (section 7); a `force not valid` episode is a non-success and stays in n, with the rate
without these episodes beside it (section 2); refused records are listed apart, outside n.

**Start settings.** A start setting is the set of draws a row is built from (section 4). In PG-T2 the two Train cells
share theirs, 120 settings with one row under each limit, and every other row has its own. In PG-T3 the three grades share one, so Train is 50 settings and GA-S 20
(`start_settings` in `tasks.py`). Rows of one setting move together, so bootstrap intervals resample start settings,
taking every row of a setting and all of the model's training seeds together (10,000 resamples, seed 0,
`BOOTSTRAP_*` in `protocol.py`). A bootstrap interval is the 2.5 and 97.5 percentiles of the resampled values. When
every start setting of a cell has the same result, that interval has zero width (150 of 150 gives 100 to 100 %), so
the cell gives the Wilson interval with n = its number of start settings instead (50 of 50: 92.9 to 100 %).

**Training seeds.** A submitted model needs one checkpoint, run once on every frozen row; the number of training seeds
never makes it non-headline (the other conditions of section 12 still apply). It may bring checkpoints of more
training seeds, and then every seed that was run is reported. Its card also says how many seeds were trained in all
(`seeds_trained`), those without results included. Our learned baselines, dp-vision and dp-touch, are trained once for
each seed in `DP_SEEDS` for a version of the images ([tofu_models.md](tofu_models.md)). With other seeds they are non-headline, and a one-seed result of theirs is labelled
"preliminary, 1 seed (seed 0)". A baseline is known by the mark on its card (section 12), not by its name. A scripted
policy runs once.

With more than one seed, the rate in a cell is the mean of the per-seed rates, and each seed's k/n is reported beside
it. Every results table gives, next to the rate, how many seeds were run and how many were trained, such as "1 of 3
seeds". The Wilson and bootstrap intervals cover start settings for the checkpoints that were run. The 95 % interval of
a one-seed result therefore holds only the variation between start settings, not how much the rate would change if the
model were trained again; with more seeds that spread shows in the per-seed rates. Resampling seeds as well would draw from at most 10 combinations of
three seeds, so it is not used.

**One run, no selection.** The checkpoint is fixed before the evaluation starts. The frozen rows are not used to
choose it, nor to choose among training seeds, and a checkpoint is not run again to keep the better result. The model
card says how the checkpoint was chosen (`checkpoint_selection`, section 12). The results file holds one result per
checkpoint and cell and names the checkpoint by its sha256, but it cannot prove that choice, show that a run was
repeated or check `seeds_trained`, so these rules rest on whoever submits the model.

**One type of graphics card.** Every published result of every task is made on the NVIDIA H200 (`protocol.DECLARED_GPU`). Another type
rounds the same step differently, and once the pads and the object touch, a row can end another way. A result is therefore from one type
of card, read from its records: rows of two types are refused, and so are results of one task from two types in one file. A result made
on another type than the H200 is not refused. The results file names the type and says that it is not the declared one (`gpu`,
`gpu_as_declared`), so a policy can be scored on the card one has. To compare it with the published results, run it on the declared one.

**Cell sizes.** The rows of every cell are fixed before any model runs, and no row is added after results are seen; a
cell's size decides how small a difference it can show. There are 450 frozen starts, and the half-limit cell runs 120 of them a second time, 570 rows
in all. Cells have 60 rows. PG-T2 Train has 120, all of G3, the one grade PG-T2 force-scores in training, and `train_half` the same 120. PG-T3 Train has 150: 50 start settings x 3 grades. The PG-T1 cells re-score these rows.
Half-widths of the Wilson interval at k/n = 0.5 and 0.9:

| Rows | at 0.5 | at 0.9 |
|---|---|---|
| 60 (GA-S, GA-P, PG-T3 GA-S) | +-12.3 points | +-7.7 points |
| 120 (PG-T2 train, train_half, and the Train starts of its score) | +-8.8 | +-5.4 |
| 50 (PG-T3 train: the starts of its score, or one grade) | +-13.4 | +-8.5 |
| 30 (one grade of GA-P) | +-16.8 | +-11.1 |

A rate for one grade of GA-P is a reference column, not a result. The Wilson interval treats rows as
independent. The 150 Train rows of PG-T3 are 50 start settings, so the interval of the rate of all 150 is too narrow; read the one of
the score.

**Task score.** A task's score is the unweighted mean over its headline cells, and cells on the same start settings count as one. What a cell gives is the share of its start settings that pass in every row
they have. Where a start has one row, this is the rate of the cell. A Train start has more: in PG-T2 a row under the whole limit
(`train`) and one under half of it (`train_half`), in PG-T3 a row in each grade.

| Task | Score |
|---|---|
| PG-T2 | (rate of GA-P + share of the 120 Train starts that pass under both limits) / 2 |
| PG-T3 | share of the 50 Train starts that pass in all three grades |
| PG-T1 | mean of the rates of the headline cells |

**Why starts and not rows.** In PG-T2 the forces that pass under the whole limit fail under half of it. In PG-T3 no force passes all
three grades: one that passes G1 (silken) fails G2 (stew) and G3 (pan-fry), whose forces overlap in part. A policy that grips every
tofu with one force, whatever limit it is given, therefore never passes a Train start. It scores 0 on PG-T3 and at most 25 % on PG-T2,
for one of the two grades of GA-P. With the rates of the rows it could have 67 % on PG-T3 and 50 % on PG-T2. `tests/test_fixed_force.py`
checks these numbers on the limits file that ships. The rates of the cells, and in PG-T3
of the grades, stand beside the score with their intervals.

Both rules were fixed on Dec 24, 2026, before any evaluation with the released limits.

Which cells are headline follows the limits file in use (section 12): a force-scored cell
counts only when every grade in it has a scored limit. A task with no headline cell, or with a headline cell that is
partial, gets no score. A start that lacks one of its rows, or whose record was refused, is neither a failure nor left out of the
share: the row is missing, the cell is partial, and the score waits for it. The score's interval comes from the same bootstrap: the
start settings are resampled, and a drawn start counts once for each seed, unless a part of the score has no spread (below). Non-headline cells and runs are reported beside the score,
not in it, and tasks are not combined.

**A part of the score without spread.** The parts of a score are its cells, those on the same starts taken as one. When every start of a
part has the same result, as at 0 or 100 %, resampling its starts gives that result again every time, and the bootstrap treats the rate as
known exactly. The interval of the score is then put together from one interval of each part:

- a part without spread has the Wilson interval with n = its number of start settings, as a cell has (above); with several seeds, the mean
  of the intervals of the seeds;
- every other part has the bootstrap interval of its own share.

The parts have different starts, so they err independently of each other. Below the score, the interval reaches as far as the root of the sum
of the squares of the distances from each part's share to its lower end, divided by the number of parts, and above it in the same way with
the upper ends. This is how Zou, Huang and Zhang (2009) join the Wilson intervals of several rates. With a single part it is that part's
Wilson interval: 0 of 50 starts of PG-T3 gives 0 to 7.1 %. All rows passed gives 97.0 to 100 % on PG-T1, whose score has three parts, and 96.6
to 100 % on PG-T2 with its two. When every part has some spread, the interval is the bootstrap's, as before.

`python tools/score_interval_check.py` draws runs of policies with known rates. Where a part has no spread, the bootstrap alone held
the true score in 0 to 94 % of the runs, by the kind of policy, and this interval in 94 to 100 %. The rule changes no score and no comparison; it
only widens the intervals of scores with such a part. The interval of a difference between two models is the bootstrap's.

**Starts passed in every row.** For each seed the results give the count behind the score, `starts_passed`: the start settings that
pass in all of their rows, with the Wilson interval over the settings, 120 in PG-T2 and 50 in PG-T3.

Two models are compared on the same frozen rows, row by row, not by setting two separate intervals side by side. The
primary comparison is the difference of the two PG-T2 task scores, dp-touch minus dp-vision, with a paired bootstrap
95 % interval that resamples the start settings as the interval of a score does (10,000 resamples, seed 0). A difference of up to
about two points between two models on PG-T2 is within rounding (7.1). The differences
per cell and per seed are reported beside it. McNemar's exact p is an auxiliary: it is given per cell and per
seed, never on rows pooled over seeds, and not for PG-T3, where three rows share a start setting.

## 11. Robustness and sensitivity, reported apart from the score

**E4, solver robustness** (`e4.py`, `runner/replay.py`, `docs/e4_robustness.md`). 120 rows (`ROBUST_ROWS`): the
first 30 PG-T2 Train starts under the whole limit and under half of it, the first 15 of each grade in GA-P and the first 10
PG-T3 Train start settings with their three grades, in frozen row order, so no result chooses them. Each record of these rows is replayed open-loop: the
frozen settled state is restored and the jaw gets the record's command at every policy step, under contact
stiffness ke x 0.5 and x 2 (on the model and every shape, as in section 6), under twice the solver iterations (32),
and once unchanged as the control. The iterations are doubled, since 8 of them break the 5 % rest rule of `placed` before any grasp. The replays
run on the GPU type of their records (H200); another type is refused.
v1.0 replays the two scripted controllers of `tofu_scripts.py`, scripted-touch and scripted-width, on PG-T2 and PG-T3
(`ROBUST_POLICIES_V1_0`, 960 replays). dp-vision and dp-touch seed 0 are replayed on the 90 PG-T2 rows
(720 replays) when their comparison is published.

A verdict change is counted against the control of the same row, not the record, so device and replay error do not
read as solver sensitivity; the control's difference from the record is reported apart. The share of perturbed
verdicts that change is reported overall and per grade against 2 % and 5 % (420 G3, 150 G1 and 150 G2 verdicts in
v1.0); it does not change any score, but going over takes cells out of the headline: over 2 % overall, every PG-T2 force score and PG-T3 Train are non-headline and marked "robustness check failed"; a grade
over 5 % leaves its cells with motion and force records only. Beside it, the peak deviation δ is reported: the
largest |log10(perturbed peak / control peak)| over the three perturbations, with the peak per-jaw force over the
force window from valid substeps only (section 2), not over the whole episode. A row with a zero peak in either run,
a force window with no valid substep (no peak), or a failed perturbed run gets a flag instead of δ. A published
dp-touch against dp-vision comparison is given with the same difference under every perturbation (paired bootstrap by start
setting, section 10), and says under which of them its interval stays above 0. Open-loop
replay is a lower bound: a closed-loop policy would react to the perturbation. Over-limit time allowances of 0.05, 0.1
and 0.2 s are reported beside the PG-T2 verdict, not scored.

**Result of the scripted controllers:** the check passed, **1 of 720 verdicts changed, 0.14 %** (rule: at most 2 % of all and 5 % of a grade; 1 of 420
for G3, none of 150 for G1 and for G2). Of scripted-width alone, which often ends near a limit, 1 of 360 changed, 0.28 %. The variants moved the hold
force by at most 0.35 % of the given limit and the peak by at most 1.09 %.

**Result of dp-vision and dp-touch, seed 0,** on the 90 rows of PG-T2: **1 of 540 verdicts changed, 0.19 %** (1 of 90 for G2, none for G1 and for G3).
dp-touch minus dp-vision is +10.0 points (+1.0 to +20.0) in the control, under ke x 2 and under twice the iterations, and +8.9 (0.0 to +18.6) under
ke x 0.5: its interval stays above 0 under two of the three perturbations and reaches 0 under ke x 0.5. Every number is in
[e4_robustness.md](e4_robustness.md).

## 12. Results file and model cards

Every score of our baselines comes from a results file, such as `results_pg-t2.json` (`src/spaceai_benchmark/results.py`; the statuses `complete`,
`partial` and `non-headline`, the half-width table of section 10 and the paired comparison are also DexBench's,
[related_work.md](related_work.md)).

**Commit numbers.** The commits named in the cards and results of our baselines refer to our development repository. What ties a result to the rules,
the rows and the settings is the evaluation signature (section 8).

**Model card**, one per model: `name`, `baseline` (true only for a baseline of ours), `base`, `pretrained_weights`,
`code` (repo and commit of the code that made the model; for a baseline that is this benchmark), `inputs` (cameras, image size, state keys, touch, limit), `actions` (the text of `results.CARD_RULES`, the jaw width; a file whose card says something else is refused), `chunk`
(predict, execute, and `per_prediction` for a policy that is asked at every step but answers several from one prediction), `recipe` (lr, batch, steps, GPU, hours), `demos`, `seeds` (seed and checkpoint sha256 of each),
`seeds_trained` (how many seeds were trained in all), `checkpoint_selection`, `track`, `eval_image_digest`,
`scoring_config_hash` and `inference_latency_ms` (`median_ms`, `p95_ms` and `gpu` of the calls of the evaluation, where `gpu` also says how
many episodes a call was for, and, if it was measured, the same three under `one_at_a_time`: one episode a call with nothing else on the
GPU). Each run manifest must agree with its card (`card_vs_manifest`:
checkpoint, track, chunk, touch and limit inputs, cameras, and for a baseline the code commit). A card with the baseline
mark must name code of our repository, and the names of the baselines are kept for such cards. For a scripted policy
`recipe` and `seeds_trained` are null, and so are the three fields on a learned policy's training:

- `pretrained_weights`: name and source, with the version, of all weights the training started from; an empty list
  when it started from none.
- `demos`: `sets`, the released demonstrations, and `additional_data`, a list of every other training data. `sets` has one
  entry for each task whose demonstrations were used: `task`, `count`, `generator_sha256` and `seed_band`, the first and
  last seed, inside that task's demonstration seeds (section 3). Without released demonstrations it is an empty list.
- `checkpoint_selection`: how the checkpoint was chosen, in words, for example "last checkpoint, fixed before the
  evaluation". A model whose recipe was changed after an evaluation on the rows of the benchmark says so here, with where the change was
  chosen.

**Offline check of a Diffusion Policy** (`dp/offline_check.py`): a tool that looks for a bug in the input path on demonstrations, before the rows of
the benchmark are run. Its exit code adds up 1 for the input path, 4 for the one-step error and 8 for the spread of 16 draws. Only 1 stops an
evaluation, because it means a bug.

The rule for the spread is that every point lies below the servo's margin, as for the one-step error. The check asks for a prediction at every step
and reads its first command. An 8 comes from the last contact step before the release, where some draws already open the jaws: a release one step, 1/30 s,
early and not a squeeze. The check reads one given limit per demonstration, so it covers PG-T2; PG-T3 gives three.

**Result**, one per checkpoint and cell: successes k of n scored rows with the Wilson 95 % interval, refused records
with their word, non-finite rows (failures, kept in n), `force not valid` rows (non-successes kept in n, not failures) with the
rate without them, the count of failures by class, the successes and scored rows of every start setting (`starts`), the limit
status of every grade in the cell and whether its limits file is a pilot, the rollout signatures of the records (each must be one
of the release's for the task that made the rows, so PG-T1 cells carry PG-T2 signatures), the scoring signature, a hash over the
record hashes, and the type of graphics card the records were made on with whether it is the declared one (`gpu`, `gpu_as_declared`;
section 10). A PG-T3 result also gives the rate of each grade (`grades`).

**Release** (`release`): what the records were made with: the hash of the frozen rows of every task in the file (`frozen_sets`), the
scoring configuration, the limits file and the rollout signatures.

**Task scores** (`task_score`), one line per model and task: the score with its interval, null when a headline cell is not
complete, the status, and for each seed the starts passed in every row (section 10; null for a task whose starts have one row).

**Statuses:**

| Status | When |
|---|---|
| non-headline | privileged track, a learned baseline with other training seeds than `DP_SEEDS`, additional training data (`additional_data` on the card is not empty), on PG-T1 and PG-T2 the PG-T3 demonstrations (section 3), or a cell that is not a headline cell (declared so, or force-scored with a grade whose limit is not `scored`) |
| complete | every frozen row of the cell scored, nothing refused |
| partial | otherwise |

A model is complete on a task when every headline cell of the task is complete for each seed on its card; a submitted
model needs one (section 10). The file is complete when each baseline is complete on its tasks: scripted-width, dp-vision
and dp-touch on PG-T1 to PG-T3, scripted-touch on PG-T2 and PG-T3. A task without a headline cell holds no file back.
The task score is section 10's.

`results.problems` recomputes every rate, interval, headline flag, status and task score, and with the limits file the limit
statuses, so a file that passes holds no number it cannot show. It reads format 2.1, the current one, and 2.0. A file of
any other version is refused; build it again from its records with the current code, no episode has to run again.

A file of ours may hold one key more, `renumbered`: it was scored by the version named there (`from`), and the version it now names has the
same frozen rows, limits and signatures but for the number. `tools/renumber_results.py` changes the number and the scoring signatures that
hold it, and nothing else, and `file_sha256` is the file before that. It refuses a file whose rows, limits or signatures are not those of the
current code. A signature does not hold the code of a scorer, so the tool does not see a change there.

**Version 2.0** differs in the card alone: its `demos` are `count`, `generator_sha256`, `seed_band` and `additional_data`, one set without a
`task`. It is read as a list with that one set (`results.demo_sets`): the task is the one whose demonstration seeds hold the band, and
a count of 0 is an empty list. The PG-T3 rule of section 3 holds for it too, so a 2.0 file that calls a model trained on the PG-T3
demonstrations complete or partial on PG-T1 or PG-T2 is refused. A 2.1 file may still carry such a card; a 2.0 file may not carry `sets`. Files of
both versions need the intervals of section 10.

## 13. Reasons for the design choices

The evaluation conventions follow DexBench (RLWRLD): cells of frozen rows in hashed row files, refusals with exit
code 2, a sweep kept out of the score, model cards. What is ours is below and in [related_work.md](related_work.md).

- **A fixed arm path.** The arm is scripted and only the jaw is learned, so a result measures grip force,
  not motion planning, and every model sees the same contact geometry.
- **Kinematic pads.** A width command inside the object always reaches that width, as with a position-controlled
  gripper. Stalling of a gripper is not modelled.
- **One physics for all tasks.** PG-T1 re-scores PG-T2 records instead of running again, which halves the GPU cost
  and makes the two tasks directly comparable.
- **Settle once, restore always.** The object comes to rest once per row at freeze time; evaluation restores that
  state, so no model is judged on a different start and episodes do not pay for the settle.
- **Rows in seed order.** The first n valid candidates are taken, with every rejection listed, so the set cannot be
  tuned to a model.
- **The limit is given to the policy.** PG-T2 tests whether a policy can keep a force it is told, not whether it can
  guess the limit, so the same start is run under two limits and the hold has a floor (section 2). PG-T3 gives the
  three limits without labels, so the policy must find out which force suits the tofu (section 3).
- **The tofu grades and their limits.** The three grades are modelled on three kinds of tofu one can buy. Their stiffness and limits are task
  parameters set by the benchmark before any evaluation with them, and the same for every policy. They define the task, and are no statement about
  the force at which a given piece of real tofu breaks. Where a file says "the damage limit", it means this limit.

  | Grade | Tofu | E | Limit |
  |---|---|---:|---:|
  | G1 | silken | 5 kPa | 1.0 N |
  | G2 | for stew | 10 kPa | 2.5 N |
  | G3 | for pan-frying | 10 kPa | 3.4 N |

- **The tofu is elastic, so only the force tells of too hard a grip.** The simulated tofu goes back to its shape within 2 s of the release, to
  within 0.03 mm, even after a squeeze of 37 %. So the verdict is on the force: a run that goes over the limit fails, whatever the tofu looks like
  afterwards.
- **Two signatures.** The force limits are a versioned file of their own; keeping it out of the rollout signature lets
  old records be re-scored instead of re-run.
