# PG-T3 scoring: pgb-t3-v1

How a PG-T3 record gets its verdict and its three levels.
Code: `src/spaceai_benchmark/pgb_t3.py` (one record) and `pgb_t3_report.py` (a run). The task's numbers are
in `tasks.PG_T3` and `protocol.py`. The scorer reads only the record files and runs on a CPU.

```
python -m spaceai_benchmark.pgb_t3_report RUN_DIR --limits limits/limits_<version>.json \
    [--frozen frozen] [--release RELEASE.json] [--records "*.parquet"] \
    [--grade-blind FIXED_WIDTH/pgb_t3_episodes.jsonl TOUCH_THRESHOLD/pgb_t3_episodes.jsonl] \
    [--allow-partial] [--out OUT_DIR]
```

The run folder, the release file, the refusals and the exit codes are those of `pgb_t2_report` (docs/pgb_t2.md): both
read a run with `pgb_t2_report.scan_run`, and a record is refused by `pgb_t2.check_record`, the same rules for both
tasks. Exit code 0: scored, nothing refused. 2: something was refused. 1: the scorer could not run. The report's `verdicts` are the entries
`results.cell_result` takes; they carry the Level 3 verdict and the row's grade.

## Score

The score of PG-T3 is the share of the 50 Train start settings that pass in all three grades: G1 (silken), G2 (stew) and G3
(pan-fry). A report shows it as `starts_passed`, with the Wilson interval over the settings, and the rate of each grade beside it.
docs/eval_protocol.md, section 10, has the rule and its reason: no force passes all three grades, so a policy that grips every tofu
with one force scores 0, although it can pass two of three rows. The limits are in the limits file; section 13 there says more about them.

**No single jaw width passes the three grades of a start**, so a policy has to find out which force suits the tofu. The grades share
mesh, texture and colour, and G2 and G3 lie on the plate exactly alike. G1 is softer and sinks more under its own weight: its centre lies
0.20 to 0.30 mm lower, and its top edge 0.15 to 0.24 of a pixel lower in the front image.

**What the images tell.** On the first front image of the 360 demonstrations, a linear rule on the outline of the tofu tells G1 from the two others in
68 % of cases (95 % interval 63.3 to 72.7 %), where guessing gives 50 %, and does not tell G2 from G3 (53 %, 48.1 to 57.6 %). A policy that took the
grade from this rule and then held every tofu with the right force for it would pass about 37 % of the starts, by calculation; and one that guessed
25 %. `scripted-touch`, which feels the tofu, passed all 50 starts, and `dp-vision`, which reads the images, 1, 0 and 0 with its three seeds
([evidence](evidence/pg_t3_by_sight_20261229.md)).

One width that passes all three grades of a start would have to hold the pan-fry tofu with at least 2.04 times the highest
force on the silken one (60 % of 3.4 N against 1.0 N), which must stay under its limit from the first touch until it is set down. At the
same width it held the pan-fry tofu with at most 1.5 times the highest force on the silken one (30 starts at each of four widths, closing
at 5 mm/s). A policy that takes one width can pass single rows, but not the three grades of a start. The rates per grade are shown
beside the score.

## Verdict (Level 3)

PG-T3 is the PG-T2 carry on the touch route. The motion verdict is pgb-t1-v1's (criterion B); the force rules are
pgb-t2-v1's (force window, pad balance, hold floor) against the true grade's limit. The success rule of `tasks.PG_T3`:

| Verdict | When |
|---|---|
| success | `placed`, `force_ok` under the true grade's limit, F_hold ≥ 0.6 × that limit, and at most 3 contact starts |
| fail | any of the four fails on valid substeps |
| force not valid | everything else passes, and the force or the band would fail only on substeps that fail the pad balance |

* **Contact event.** U(k): either pad F_j(k) > `PAD_CONTACT_THRESHOLD_N` (0.1 N). A contact ends when U stays false for
  `CONTACT_BREAK_SUBSTEPS` (30, 0.05 s) or more; a shorter gap joins two runs into one contact, and a grip held until
  the lift is one contact.
* **Touch rule.** Contact starts count from the record's first substep to the substep before the lift waypoint; a
  contact that starts with the lift is not counted. At most 3; a direct grasp (one contact) is allowed. There is no
  contact-time cap; contact time (dt × the substeps with U) is reported before the lift and over the record.
* **F_hold.** The median of F_jaw = max(F_L, F_R) over the valid substeps of the hold waypoint (150 frames, 1,500
  substeps; `np.median`, so the mean of the two middle values). Protocol section 2 leaves substeps that fail the pad
  balance out of F_hold, as it leaves them out of `force_ok`. The band passes when F_hold ≥ 0.6 × the true grade's
  limit, the boundary included, as in PG-T2 (docs/eval_protocol.md, section 2). Its upper bound is `force_ok` over the whole force window, which also holds every
  touch.
* **Band validity.** As for the limit, a fail on the valid substeps fails, whatever the others show. A hold that would
  fail only on substeps that are not valid is force not valid: it passes on the valid substeps but not over every hold
  substep, or it has no valid substep. The median over every hold substep (`hold_force_n`) is
  reported beside F_hold (`hold_force_valid_n`).
* **Which rows are force-scored.** Train rows whose grade's limit role is not `force_only` (`limits.role`). GA-S rows
  and force-only grades are scored on `placed` and the touch rule; their force and band are recorded against the
  limit (`tasks.PG_T3` GA-S: "carry and contact rules are scored, force is recorded only").
* **Failure class.** One class in a fixed priority, PG-T2's order with `too_many_contacts` added (`tasks.PG_T3`
  `contract.failure_classes`): `non_finite`, `never_contacted`, `over_limit_before_lift` or `too_many_contacts`
  (whichever comes first; a tie is the over-limit), `not_lifted`, `over_limit_after_lift`, `dropped`,
  `hold_below_band`, `not_placed`. pgb-t1-v1's `undecided` and `not_decidable` take the place of the motion classes.
  Going over the limit comes before a drop, as in PG-T2 (docs/pgb_t2.md).
  The priority is not the order of the episode: a tofu held under the band and then dropped in the carry is `dropped`.
  The stages keep the rest. A fourth contact start and going over the limit are recorded to the end and only fail the
  verdict.
* **Stages.** `touched`, `grade_committed`, `lifted`, `held`, `placed`, `force_ok`, `hold_in_band`, `touch_ok`, as
  `tasks.PG_T3` lists them; `force_ok` and `hold_in_band` are null where the force is recorded only. `hold_in_band`
  needs F_hold from 0.6 to 1.0 × the limit, the bounds of the reported share in the band.

**Boundaries tested:** F_jaw exactly at the limit passes and the
next float above fails; F_hold exactly 0.6 × the limit passes, the next float below fails and the next above passes;
three contact starts pass and a fourth fails; a break of 30 substeps starts a new contact and 29 do not; a dropped
record keeps pgb-t1-v1's class. The band on the valid substeps: under the floor on them fails although the median over
every hold substep passes; passing on them and not over every substep, or a hold with no valid substep, is force not
valid.

## Levels 1 and 2

There are three levels: 1 estimation, 2 predicted window, 3 closed loop. In v1.0
the limits are given and the band's floor is a fraction of the limit, so the only estimate a policy can make is which
grade it holds: the optional `grade_guess`, a list index of the given limits (0 = the lowest) that the runner reads once,
at the start of the lift waypoint. PG-T3 does not ask for the name of the tofu. G2 and G3 have the same stiffness and yield alike,
so no touch tells them apart, and the levels count them as one: they ask whether a policy took a soft tofu for a soft one and a
firm one for a firm one.

| Level | v1.0 | Reported |
|---|---|---|
| 1. Estimation | the guess points at the limit of the true grade, or of one that feels like it | correct / all rows with a Wilson interval, accuracy among guesses, the confusion table (true index × guess, `none` for no guess), median abs(e_lim), and the skill against the class prior |
| 2. Predicted window | F*(guess), the force to aim at for the guess, is inside the true band [0.6 L, L]; e_lim = log10(F*(guess) / F*(true)) | pass / all rows with a Wilson interval, median distance of F* to the nearer end of the band in decades |
| 3. Closed loop | the verdict above | the rate |

* A row without a guess fails Levels 1 and 2. Levels 1 and 2 never change the verdict: an
  inaccurate estimate never overturns a closed-loop pass.
* **F\*, the force to aim at,** is the middle, in decades, of the window that passes in every grade that feels like the guessed one:
  √(0.6 × the highest of their limits × the lowest).

  | Guess | Window that passes | F\* |
  |---|---|---:|
  | G1 (silken) | 0.60 to 1.00 N | 0.77 N |
  | G2 (stew) or G3 (pan-fry) | 2.04 to 2.50 N, in both | 2.26 N |

  The 2.26 N come from two limits. A hold must reach 0.6 of the limit of G3, 0.6 × 3.4 = 2.04 N, and stay under the limit of G2, 2.5 N;
  the middle of the two in decades is √(2.04 × 2.5) = 2.26 N.

  `scripted-touch` aims into the same window, at 2.20 N.
* The class prior always guesses the middle of the list, a firm grade, which is right in two rows of three, so read the accuracy beside
  it: skill = (accuracy − the prior's) / (1 − the prior's). The confusion table keeps the three places as they were guessed.
* Interval coverage, interval width and interval score are not applicable: a v1.0 guess is one index, not an interval.
* With the limits that ship, Level 2 passes exactly the guesses that Level 1 counts as correct: 0.77 N is outside the bands of G2 and G3,
  and 2.26 N is outside that of G1. The two levels would part with other limits: when the force aimed at for one feel passes in the other
  too, or when no force passes in both grades that feel alike.
* Level 2 looks at the aim alone and says nothing about how well a force is held.
* The Wilson intervals of Levels 1 and 2, like those of the rates, treat rows as independent. They are not: the three grades of
  a Train start setting move together (150 rows, 50 start settings). The score's interval is over start settings, and every line
  of `pgb_t3_episodes.jsonl` carries its row's `start_setting_id`.

## Reported beside the score (not scored)

Per cell and per grade (`tasks.PG_T3` reported): the PG-T2 metrics (force compliance, violations among placed,
F_peak / limit median and p90, time over the limit, non-pad impulse), F_hold / the true grade's limit (median, p10,
p90, share in the band, over rows with a valid hold substep), the contact starts (counts of 1, 2, 3, ...), median
contact time before the lift and over the record, Levels 1 and 2, and the successes at an allowed excursion of 0.05,
0.1 and 0.2 s.

* **Solved without adjustment.** With `--grade-blind`, the episodes files of fixed-width and touch-threshold runs: a row
  either passes is marked, and every table gives its count and the verdict on the other rows.
* **One fixed force.** From the limits alone: one fixed force passes the band of every grade when max(0.6 L) ≤ min(L),
  that is 0.6 c ≤ a for limits a ≤ b ≤ c. With the limits that ship there is no such force, so no grade-blind fixed force passes
  all three grades. The bands of G2 and G3 overlap in part, and neither meets that of G1 (`tests/test_fixed_force.py`).
* **Scoring signature.** As PG-T2: the scorer (`pgb-t3-v1`, package version), `pgb_t3.judge_constants()` (pgb-t2-v1's
  constants plus the touch rule, the band, the level definitions and the failure classes), the hash of the
  numbers taken from the limits file and the PG-T3 card files.

## With the position steps of the real gripper

The simulated gripper takes any width. A real 2F-140 moves in steps, by our model of it 0.547 mm at the widths of this task, and one step
changes the force on G2 and G3 by about 0.4 N. We ran 30 new starts in all three grades with an expert that reads the true force:

| Of 30 starts | Any width | Steps, the best one picked | Steps, commands only rounded |
|---|---:|---:|---:|
| G1 (silken) | 30 | 30 | 30 |
| G2 (stew) | 30 | 26 | 13 |
| G3 (pan-fry) | 30 | 29 | 30 |
| G2 and G3 held at one force that passes in both | 30 | 25 | 13 |

Over PG-T2 and PG-T3 together the expert passes 150, 144 and 129 of 150 rows. So the tasks can mostly be done with the steps of the real
gripper, with less room on G2 and G3 ([tofu_width_steps.md](evidence/tofu_width_steps.md)).
