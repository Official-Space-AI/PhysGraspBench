# PG-T2 scoring: pgb-t2-v1

How a PG-T2 record gets its verdict.
Code: `src/spaceai_benchmark/pgb_t2.py` (one record) and `pgb_t2_report.py` (a run). The numbers are in
`protocol.py`. The scorer reads only the record files and runs on a CPU.

```
python -m spaceai_benchmark.pgb_t2_report RUN_DIR --limits limits/limits_<version>.json \
    [--frozen frozen] [--release RELEASE.json] [--records "*.parquet"] [--allow-partial] [--out OUT_DIR]
```

The run folder holds `run_manifest.json` and the records matching `--records`. A file that fails `record_check`
is refused without taking its row, so a stray file (a frames file with the record's footer, say) cannot push the
row's record out.

Exit code 0: scored, nothing refused. Exit code 2: something was refused; `pgb_t2_report.json` names each refusal.
Exit code 1: the scorer could not run. The report's `verdicts` are the entries `results.cell_result` takes.

A row whose policy failed has no record. `run_benchmark.py` and `spaceai_benchmark.aggregate` find these rows beside the records and have
them counted as failures, class `policy_error`; the report lists them under `policy_failed`. The command above sees records only: with
`--allow-partial` its rates leave such rows out.

## Verdict

PG-T2 is PG-T1 with a force condition, scored on the same records. The motion verdict is pgb-t1-v1's, criterion B.

| Verdict | When |
|---|---|
| success | `placed`, `force_ok` on every valid substep of the force window, and F_hold at least 0.6 x the row's limit |
| fail | not `placed`, a valid substep of the window is over the limit, or F_hold is under the floor |
| force not valid | `placed`, and the limit or the floor would fail only on substeps that fail the pad balance |

The row's limit is the scoring limit x the row's `given_share`: 1 everywhere but in `train_half`, which runs the 120 Train
starts again at 0.5. The policy is given that limit and is judged by it.

* **Scored force:** F_jaw(k) = max(F_L(k), F_R(k)) from `force.jaw_normal_substeps_n`, read at every substep.
* **Force window:** from the first substep where either pad reads F_j > `PAD_CONTACT_THRESHOLD_N` through the
  substep before the jaw setpoint first moves outward, looked for from the start of the second place waypoint. An
  inward move after that reopens the window, and the next outward move closes it again. If the jaws never open, the
  window runs to the end of the record. A setpoint change counts as a move above `SETPOINT_MOVE_M`.
* **Hold floor.** F_hold is the median of F_jaw over the valid substeps of the hold waypoint (150 frames, 1,500 substeps;
  `np.median`, so the mean of the two middle values), and it passes from 0.6 x the row's limit, the boundary included
  (`protocol.HOLD_FLOOR_OF_LIMIT`; docs/eval_protocol.md, section 2). A fail on the valid
  substeps fails, whatever the others show. A hold that passes on the valid substeps but not over every hold substep, or that has
  no valid substep, is force not valid. The median over every hold substep (`hold_force_n`) is reported beside F_hold
  (`hold_force_valid_n`).
* **Jaw setpoint:** `robot.gripper_width_setpoint_m`. The runner goes to each command evenly over the policy step, which
  starts on a recorded step, so the setpoint moves from the step's first substep (`runner/episode.py`; docs/eval_protocol.md, section 6.1),
  and a move between two steps starts at the first substep of the later step. This holds when
  the setpoint is logged at the end of its step. Every record is checked: the jaw's motion is replayed from
  `robot.gripper_width_cmd_m` and the row's start width (the replay equals `runner.gripper.JawRateLimiter`, tested),
  and a record whose logged setpoint is more than 0.1 mm off gets a note, since its window could end a step early or
  late. A step early or late is off by up to 1.67 mm while the jaws move; 0.1 mm stays above the 0.035 mm between
  the runner's open width and the protocol's.
* **Failure class:** the first stage that failed: `non_finite`, `never_contacted`, `over_limit_before_lift` (first
  valid crossing before the 12 cm crossing), `not_lifted`, `over_limit_after_lift`, `dropped`, `hold_below_band`, `not_placed`.
  pgb-t1-v1's `undecided` and `not_decidable` pass through as they are. Going over the limit comes before them and before a drop: it is
  measured in the record, it fails the row by itself, and it often comes first, as a squeeze after which the object slips. The order decides
  the name of a failure only, never a verdict.

## Pad balance

A substep is not valid when

|F_L − F_R| > M·|a| + `PAD_BALANCE_SLACK_N` + μ·N_support + √(1 + μ²)·N_other

* M is the row's mass. |a| is the magnitude of the centroid acceleration, from a second central difference of
  `object.centroid` at 60 Hz. It is NaN next to a non-finite step, and a non-finite input makes the substep not valid.
* μ is the card's friction (`mu` of the frozen row). It is on every shape (`FRICTION_SOURCE`), so the support's
  friction coefficient is the card's.
* N_support is the summed `normal_force_n` of `contact.non_pad` events on static shapes (`shape_id` ≥ 0) named as
  the runner's support groups, `SUPPORT_LINKS` = `plate`, `table`, `photo_box_floor`: the plate and the scene's
  fixtures that collide with the object (`scene.py`). The support's normal is vertical, so it pushes along the
  closing axis only through friction. These are also the support for lift-off, as in the runner.
* N_other is every other non-pad contact: robot links and any other object. The record gives no direction for
  these, so the bound is √(1 + μ²)·N. A static shape with another name is counted here, and the record gets a note.

## Which rows get a force verdict

Rows of the force-scored cells (Train, GA-P) whose grade's limit role is not `force_only` (`limits.role`). They are
scored at `limits.scoring_limit`, Flim or the top of the tested range when the status is Qualified, x the row's
`given_share`. GA-S rows and force-only grades get the motion verdict, and their force and hold are still recorded against
the limit.

If a policy reads `limit_n` (the manifest's `reads_limit`, or `limit_n` among its inputs) and was given another value than
`limits.limit_given` of the scoring limits file x the row's `given_share`, its record is refused. If it doesn't read the limit, it is rescored
and the episode gets a "rescored" note.

## Refusals

| Rule | Word | Checked |
|---|---|---|
| inherited from pg-t1-v1 | its own word | `pgb_t1.score_episode` |
| 2 | `manifest`, `checkpoint` | `run_manifest.json` present and `runner.manifest.problems` empty; the record's checkpoint is the manifest's |
| 3 | `row_unknown`, `frozen_row`, `row_twice`, `rows_missing`, `rows_extra` | frozen row found (`freeze.load_frozen_row`), with every field the scorer reads, of PG-T2 and the record's cell; settled state, arm plan, mesh, rest mesh and axis scale match it; its `card_sha256` is the card file's; every frozen row once (`--allow-partial` waives missing rows). `results.cell_result` gets each row once: its scored record, otherwise its first refusal |
| 4, 7, 8 | `record_check` | `record_check.validate_table`: columns, the four force fields of format 2.1, the engine pins, the footer |
| 6 | `scoring_config`, `rollout_signature`, `force_cards`, `frozen_set`, `limits` | `scoring_config_hash` is `SCORING_CONFIG_VALUES_SHA256`; the release lists PG-T2 rollout signatures and the record's is one of them; every card file of a PG-T2 cell is in `frozen/cards/`; every row comes from one frozen set, the release's `frozen_set_sha256`; the release names the limits file scored with (version, and sha256 if it gives one) |
| 9 | `track` | the record's track is the manifest's |
| 10 | `limit_given` | as above; a row whose `given_share` is not its cell's is a `frozen_row` refusal; a grade with no limit to give (Unscored, no tested range) refuses a policy that reads the limit |
| — | `task` | a PG-T2 record on the carry route, in a PG-T2 cell |

**Scoring signature:** `signature.scoring_signature` of the scorer (`pgb-t2-v1` and the package `__version__`, as
`pgb_t1_report` reports pgb-t1-v1), `pgb_t2.judge_constants()`, `limits.scoring_sha256` (below) and a sha256 over
`{card_id: sha256}` of the card files in `frozen/cards/` for every PG-T2 cell, so it does not depend on which rows a
run scored. `judge_constants` includes the limit-role constants `limits.role` reads (`STATUS_ROLES`,
`MIN_HOLD_FORCE_N`, `LIMIT_TO_HOLD_MIN_RATIO`), since they decide which rows get a force verdict.
`limits.scoring_sha256` is the hash of the numbers a score takes from the limits file: of every grade of the task its role, its
scoring limit and the limit given to the policy. A file with the same numbers under another name or with other notes gives the
same signature; the report names the file scored with (version and sha256) beside it.

## Score

The score of PG-T2 is the mean of two halves: the rate of GA-P, and the share of the 120 Train start settings that pass under both
limits, the whole one (`train`) and half of it (`train_half`). The forces that pass under one of them fail under the other, so a
policy that grips with one force, whatever limit it is given, has nothing for that half. docs/eval_protocol.md, section 10, has the
rule, its interval, and what happens when a start lacks one of its rows.

## Reported beside the score (not scored)

Force compliance (force ok / episodes with a force verdict), success and compliant, violations among placed
episodes, F_peak / limit (median, p90; the peak is over valid window substeps), F_hold / limit (median, p10, p90 and the share of rows inside
the band), time over the limit, non-pad impulse, invalid substeps, and the successes at an allowed
excursion of 0.05, 0.1 and 0.2 s. The excursion is the longest run of over-limit readings among the valid window
substeps. Each cell also gives the limit status of its grades with the limits file's pilot mark
(`results.limit_status`), in the JSON and on the summary line. The report's `starts_passed` counts the Train starts that
pass under both limits, with the Wilson interval over the starts; the score takes this share, and the rates of the cells stand beside it.

**Non-pad impulse.** Robot links and other objects count from the first two-pad contact to the window's first
end. The support counts from physical lift-off to the first place waypoint. Lift-off is the first substep at or
after the lift waypoint that starts `LIFTOFF_ZERO_SUBSTEPS` substeps with no support force.

**Counting "force not valid"** (`protocol.FORCE_NOT_VALID_COUNTING`). These episodes stay in n as
non-successes, as `results.cell_result` counts them, and the rate without them is reported beside it. `score_run` refuses
another counting until `results.cell_result` supports it, so the two rates cannot disagree.

## With the position steps of the real gripper

The simulated gripper takes any width. A real 2F-140 moves in steps, by our model of it 0.547 mm at the widths of this task. We ran 30 new
starts, each under the whole limit and half of it, with an expert that reads the true force: with these steps it passes 59 of the 60 rows
when it picks the best step, and 56 when its commands are only rounded; without steps it passes all 60. Over PG-T2 and PG-T3 together
that is 144, 129 and 150 of 150. So the tasks can mostly be done with the steps of the real gripper ([tofu_width_steps.md](evidence/tofu_width_steps.md)).

## Notes

- **Where the window ends.** The outward move is looked for from the second place waypoint onward, so an opening that runs late into the retreat
  still ends the window.
- **The plate rim** is in the `plate` contact group and gets the support's μ·N bound. The pick point is 0.05 m from the plate centre, inside the
  0.115 m inner radius.
- **The open width** is 0.1285 m in `protocol.JAW_WIDTH_RANGE_M`; the runner clips commands to `runner.gripper.WIDTH_OPEN_M`, 0.128535 m. Scoring reads
  the logged setpoint and does not depend on it.
