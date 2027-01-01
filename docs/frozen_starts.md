# Frozen start states

`src/spaceai_benchmark/freeze.py` turns the cell declarations (`tasks.py`, `cells/`) into the frozen set: one row file per cell, the candidates it
rejected next to it, a settled state and an arm plan per row, and a manifest whose hash is the `frozen_set` part of the rollout signature. Rows are
never chosen or changed by a policy's result.

The manifest names, for each cell, the hash of the part of the declaration that decides a rollout (`spec.rollout_declaration`, part 1 of the rollout
signature). `cells/` carries the hash of the whole declaration.

## Three stages

| Stage | Where | Command | Writes |
|---|---|---|---|
| 0. Grade cards | CPU | `python -m spaceai_benchmark.freeze cards SPECIES_CARD.toml --out frozen/cards` | `frozen/cards/tofu_g{1,2,3}.toml`: the species card with the declared name and E; every other value must already equal the declaration |
| 1. Candidates | CPU, about 6 min | `python -m spaceai_benchmark.freeze plan --out frozen` | `frozen/<task>/<cell>.stage1.json` (accepted, rejected with reasons, spares) and `<cell>.settle_jobs.jsonl` |
| 2. Settles | GPU, one job per process | `python -m spaceai_benchmark.runner.run_episode --settle-job frozen/<task>/<cell>.settle_jobs.jsonl#<settle_id> --card frozen/cards/<card_id>.toml --mesh src/spaceai_benchmark/data/meshes/tofu_piece.npz --settled-dir frozen/state --out frozen/settle/<settle_id>` | `frozen/state/<settle_id>.npz`, `frozen/settle/<settle_id>/settle.json` (gate, settled pose and centre, state sha256, card sha256) |
| 3. Rows | CPU | `python -m spaceai_benchmark.frozen build` (the cell files' build command; `--task`, `--cell` for one cell) | `frozen/<task>/<cell>.jsonl`, `<cell>.rejected.jsonl`, `frozen/arm/<row_id>.json`, `frozen/manifest.json` |

Stage 3 stops with `NEED ...` and the settle ids it still needs when a cell runs past the listed spares. Then
`plan --task T --cell C --extra N` lists more spares for that cell, and stage 2 settles only the new jobs.

## Rules, and where each one runs

The declaration's invalid-start rules (1) to (6), `tasks.INVALID_STARTS`:

- Stage 1 draws candidate i from seed `seed_base + i` with `n21_rows.draw_row`. It checks the start TCP clearance, the arm plan's IK gates (3) and, for GA-S rows, the closed
  pad boxes against the plate floor and rim (4), on the nominal pick point.
- Stage 2 settles (1); the result carries the settle gate (2).
- Stage 3 runs the selection again in seed order with the settle gate and with (3) and (4) on the settled centre,
  which the frozen arm plan follows. PG-T3 drops a start setting for all three grades when one row fails (6).

Acceptance index k decides what a candidate becomes: object k mod n in a cycle cell (GA-P: G1, G2), GA-S setting
k mod 8 in a GA-S cell. A rejection therefore shifts the later rows. Stage 2 makes this cheap:

- **One settle serves every grasp setting.** During the settle the arm stands at the start pose S, at least
  `scene.ARM_PATH.min_object_clearance_m` (0.277 m) from the pick point, so the pads touch nothing.
  `freeze.row_plan` keeps S (position and orientation) independent of the grasp: the approach yaw is taken out of the
  start yaw and the search segment turns the tool into it. A frozen row's settled-state key is its settle job
  (`freeze.settle_job`: object, per-row physics, placement, start width, S), not the full row.
- **Every object of a cycle cell is settled** for every listed candidate, and `spares(n)` = max(2, 5 % of n)
  candidates past the last accepted one are settled too.
- **Candidates rejected on the CPU are settled too.** Stage 3 walks every candidate in seed order and checks it on
  its settled centre, so it needs their settles; a rejection after the settle can also move one to another k.

**A cell on the starts of another one.** PG-T2 `train_half` has no draw, no stage 1 and no settle of its own: stage 3 writes
the 120 Train rows again, under row ids of its own and with `given_share: 0.5`, the share of the limit the policy gets and
the row is scored on. The settled states and arm plans are the same files, so a policy that reads the limit is asked twice
from one start. Train is built first.

## The frozen set of this version

Frozen set `1fd35cb48617a52235bd19fef1a7c75ea1e44060706e7b0176ce3921a7495249`, complete, 570 rows, made on an NVIDIA H200 with the solver of the tofu
tasks: 60 steps a frame of 16 iterations.

| Cell | Rows | Rejected | Largest shift of the centre of mass while settling | Fastest joint of any arm plan (limit pi rad/s) |
|---|---:|---|---:|---:|
| PG-T2 train | 120 | 0 | 0.321 mm | 2.995 |
| PG-T2 train_half | 120 | the rows of train | 0.321 mm | 2.995 |
| PG-T2 ga_s | 60 | 3: a joint over its speed limit | 0.308 mm | 2.911 |
| PG-T2 ga_p | 60 | 0 | 0.602 mm | 2.648 |
| PG-T3 train | 150 | 0 | 0.604 mm | 2.753 |
| PG-T3 ga_s | 60 | 1: a joint over its speed limit | 0.565 mm | 3.138 |

- **All 546 settles passed the gate.** Plate force over weight at the end is 0.9997 to 0.9998 in every grade (the gate is 5 %). The centre of mass
  moves at most 0.0024 mm/s.
- **G2 and G3 have one E and one density**, so the settled states of the two are the same to the last bit in all 70 starts of PG-T3. Only the limit
  tells the two grades apart.

## What the files hold

A row has every field of `tasks.ROW_FIELDS`, with poses in the runner frame ([x, y, z, qx, qy, qz, qw], the
position being the centre of mass), plus `touch_seed`, `settled_centre_xy_m` (the box centre of the settled
particles, which the arm plan follows) and `gates` (the gate values of rules 2 to 4).
`settled_state_file` and `arm_plan_file` are relative to the frozen folder. The states, settle results and arm plans
are not in git (`.gitignore`) and come with `python -m spaceai_benchmark.download frozen-tofu`; the row files and the manifest hold their sha256.

When a card changes, stages 0 to 3 run again: the card hash is in each settle result, and stage 3 refuses a mismatch.

## Rollout signature

`rollout.py` builds the ten parts twice: `release_parts` from the declarations, the protocol and the frozen set, and
`run_parts` from a frozen-row run's run.json. A run under the release settings gives the same parts, so the same
signature; the record tool (`--frozen-dir`) writes it into `benchmark.rollout_signature`.

| Part | Release side | Run side |
|---|---|---|
| task_declaration | hash of `spec.rollout_declaration` | same (the row's task) |
| solver_contact | `scoring_config.solver_contact_sha256`: `[solver]` and `[contact]` of the scoring configuration | same, or the run's own settings when they differ |
| scene_and_arm_plans | plate cell record hash, arm plan set hash of the task's rows | the run's cell record; its row's plan |
| frozen_set | manifest `frozen_set_sha256` | `settings.frozen_start.set_sha256` |
| gripper | model constants, link meshes, stroke, speed cap, start margin | run.json `settings.gripper` |
| policy_interface | observation keys, cameras, image, rate, chunk execute, hold | run manifest chunk, `settings.control` |
| reset_and_termination | restore, settle frames and gate, early failure rule | `settings.settle.frames` |
| force_cards | card sha256 of the task's cards | the run's card sha256 in place of its own card |
| sensors | touch model (no seed), camera and lighting declaration hashes, name and hash of the look of the pictures (`runner/tofu_look.py`) | `settings.control.touch` without its seed, `settings.look` |
| limit_given | `limits.given_to_policy` of the card, the number alone | run.json `limit.limit_n` |

PG-T2 gives each grade its own limit, so it has one signature per grade and one more for `train_half`; PG-T3 gives every row the same ascending
list, so one. A run that is not a frozen row, was cut short, settled instead of restoring, or names another frozen set
gets no signature (`NotAReleaseRun`), and the record keeps the gap.
