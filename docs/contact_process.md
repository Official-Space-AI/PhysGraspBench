# Contact process metrics of PG-T2 and PG-T3

How hard a policy pressed the tofu, and for how long it was over the force limit, for every episode of an evaluation.
Code: `tools/contact_process.py`. It reads the records that an evaluation leaves, needs no graphics card and no internet, and changes
neither the records nor the results file.

**What the numbers are**

- They are values of the simulation, and the force limits are those of the benchmark ([eval_protocol.md](eval_protocol.md), section 13).
- The table is not an official score. The scores come from `pgb_t2_report` and `pgb_t3_report` ([pgb_t2.md](pgb_t2.md),
  [pgb_t3.md](pgb_t3.md)), and this command sets no limit and no pass mark of its own.

## Run it

It needs `pyarrow` (`python -m pip install -e ".[records]"`). For the `--out` folder of `run_benchmark.py`:

```
python tools/contact_process.py runs/pg-t2/mine/seed-0 --limits limits/limits_20261224_press.json \
    --json contact.json --markdown contact.md
```

Give the limits file the rows ran with; a note says so when a policy was given other limits than those of the file. Several folders can
be given; the table has a line for each episode of each. `--frozen` names another frozen set than the repository's. The table always goes to
the standard output; `--json` and `--markdown` also write files, over one that is there.

A folder is one of these:

| Folder | What is read |
|---|---|
| the `--out` folder of `run_benchmark.py`, or its `records/` | `records/*.parquet`, and the folders of `runs/` for the rows that left no record |
| any folder of format 2.1 records | `*.parquet` in it, not in the folders below |
| a runner folder without a record | `run.json` and `fields.npz`, in it or in its `run/` |

The five test episodes run with:

```
R=tests/fixtures/records
python tools/contact_process.py $R/pgt2_g2_fixed_n21-01 $R/pgt3_drop_g1 $R/pgt3_g1_fixed_n21-01 $R/pgt3_g1_touch_n21-01 \
    $R/pgt3_success_g3 --limits $R/limits/b3_pilot/limits_20261208_b3.json --json contact.json
```

| Exit code | Meaning |
|---|---|
| 0 | every episode was measured |
| 2 | at least one was not; the message names the episode and what is wrong with it, and the other episodes are still in the table |
| 1 | the command could not run, for example for a limits file that is not valid |

## Metrics

F_jaw is the scored force of [pgb_t2.md](pgb_t2.md): the larger of the normal forces of the two jaws, max(F_L, F_R), at every substep, 600 a
second. The **force window** is the scorer's too (`pgb_t2.force_window`): from the first substep where a pad reads more than 0.1 N to the
substep before the jaws open to put the object down. The spike while the jaws open is therefore outside it. **L** is the scoring limit of
the episode's grade in the limits file times the row's `given_share`, which is 0.5 in `train_half`.

| Column | JSON name | Definition | Unit | Channels |
|---|---|---|---|---|
| Peak force | `peak_force_n` | the highest F_jaw in the window | N | force, window |
| Peak / limit | `peak_over_limit` | peak force / L | none | force, window, limit |
| Time over limit (%) | `over_limit_share` | substeps of the window with F_jaw > L / substeps of the window; a share from 0 to 1 in the JSON | % in the table | force, window, limit |
| Time over limit (s) | `over_limit_time_s` | the same substeps x 1/600 s, together and not in one stretch | s | force, window, limit |
| Median hold force | `hold_force_median_n` | the median of F_jaw over the `hold` phase, when the arm holds the object still in the air | N | force, phase |
| the same, "valid" | `peak_force_valid_n`, `peak_over_limit_valid`, `over_limit_share_valid`, `hold_force_median_valid_n` | as above, over the substeps that pass the scorer's pad balance only, in the numerator and in the denominator | as above | the above and pad balance |

The JSON also has `window_substeps` and `not_valid_substeps`, the size of the window and how much of it fails the pad balance.

| Channel | Columns of the record |
|---|---|
| force | `force.jaw_normal_substeps_n` (N) |
| window | force, `robot.gripper_width_setpoint_m` (m), `robot.waypoint` |
| phase | `robot.waypoint`, `robot.phase` |
| pad balance | force, `object.centroid` (m), `contact.non_pad` (N), and the mass and friction of the frozen row, or of `run/run.json` beside the record |
| limit | `benchmark.task_id`, `cell` and `row_id` in the footer, the grade of the frozen row or of `facts.material`, and the limits file |

A runner folder gives the force, the setpoint (`width_planned_m`) and the phase (`phase_names`, `phase_index`) from `fields.npz`.

**Which of the two to read.** The first columns show everything the pads read. When the forces of the two jaws differ by more than the
object's motion and its other contacts explain, the scorer calls the substep not valid and does not judge the limit on it: the reading
may come from the simulated contact and not from the squeeze. The "valid" columns leave these substeps out, as the scorer does. A peak
far above its valid one, as in a drop, says that the object slipped, and not surely that it was squeezed that hard. The valid hold
force is the F_hold that the scorer compares with 0.6 L.

## The outcome of an episode

Failed episodes keep their line. `Success`, `Verdict` and `Placed` are those of `pgb-t2-v1` or `pgb-t3-v1` where the scorer takes the
record. In the cells whose force is not scored (GA-S) the verdict is on the motion alone, and the force is still set against the limit.
When the scorer does not take the record, the verdict is that of the runner's dry run (`runner/n21.py`), if the `run/` folder beside the
record has the same forces, and a note says so. Otherwise it is `n/a` with the reason. `verdict_source` in the JSON names the source.
The run's release (rollout signatures, frozen set) is not checked here; the reports do that.

A row whose policy failed has no record. It is listed as a failure (`policy_error`) without metrics. A run that the computer stopped is
an error, since nothing says how it would have ended, and so is one that has a folder in `runs/` but no record. A row that never started
has no folder and no line here: compare the number of lines with the rows of the cells.

## Values that are not there

`n/a` in the table and `null` in the JSON mean that there is no value. Nothing is filled with 0.

- **An error, exit code 2:** any column of the format is missing or has another type, or a column that the metrics read is NaN or
  infinite in any row. This holds for an episode whose simulation broke down too, where the format allows NaN: its line stays, without
  metrics.
- **An error, exit code 2:** a column that the scorer reads for the outcome (`pgb_t1.COLUMNS`, for example `object.bbox_min` and
  `robot.ee_pose`) breaks the format's rule for NaN. One exception: a record that is not of a frozen set may have such a column with no
  value in any row, as the runner's first records do. Its outcome is then that of the dry run.
- **An error, exit code 2:** a row's `robot.waypoint` and `robot.phase` are not those of the arm plan at that row, since the force window
  and the hold are read from them. The plans are the task's twelve waypoints with their frames (`pgb_t1.TASKS`) and, for PG-T3, the
  runner's first route (`arm_plan.TOUCH_FIRST_FRAMES` after a wait). The phases of a runner folder are held against the plan in its
  `run.json`.
- **An error, exit code 2:** the record is not the whole episode, since a share of the time over a part of it would look like a real one.
  The footer's `n_steps` or `source_n_frames` is not the number of rows, `source_cut_at_row` is not -1, `recorded_fps` is not 60,
  `sim_step` does not run 1, 2, 3 and on, or there are fewer rows than the arm plan has and `task.stop_reason` does not say why.
  A runner folder must hold as many substeps as its arm plan lasts. The line stays, without metrics.
- **No error, with a note:** the pads never touched the object (no window), the episode ended before the hold, no hold substep passes the
  pad balance, or the grade has no scoring limit.
- **Only the "valid" columns are empty, with a note:** a runner folder without a record, or a record without a frozen row and without
  `run/run.json`.

## Left out

| Metric | Why |
|---|---|
| Highest deformation or strain | Neither the record nor `fields.npz` has a deformation, strain or stress channel. `object.bbox_min` and `bbox_max` are the box along the world axes, which also changes when the object turns, and `robot.gripper_width_m` is the opening of the jaws, not the thickness of the object. Neither stands in for it. |
| Damage rate | The simulated tofu is elastic and goes back to its shape after a squeeze, so the force against the limit is what is reported ([scope.md](scope.md)). |
| Insertion depth and others of plugging in | PG-T2 and PG-T3 insert nothing. |
