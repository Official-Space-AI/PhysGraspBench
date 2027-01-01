# The baselines of the tofu tasks

Results on the frozen rows of PG-T2 and PG-T3, what the scripted controllers are, and how the learned models were trained. The rules of the
tasks are in [pgb_t2.md](pgb_t2.md) and [pgb_t3.md](pgb_t3.md); how to train and run the learned models is in
[diffusion_policy.md](diffusion_policy.md).

## The two scripted controllers

Two scripted controllers show what the tofu tasks ask for. Neither sees an image; the arm follows the path of the task and they command
the jaws alone. `scripted-touch` reads the jaw width, the force on each jaw, the limit and the time. It holds the tofu at 0.7 of the limit,
and on PG-T3 it first presses twice to tell how firm the tofu is. `scripted-width` reads the jaw width, the limit and the time, and closes to
a set width: on PG-T2 to one for each limit, on PG-T3 to 15.5 mm whatever the grade is.

| | PG-T2 score | GA-P, of 60 rows | Starts passed under both limits, of 120 | PG-T3 score | Starts passed in all three grades, of 50 |
|---|---|---|---|---|---|
| `scripted-touch` | 1.000 (0.966 to 1.000) | 60 | 120 (0.969 to 1.000) | 1.000 (0.929 to 1.000) | 50 (0.929 to 1.000) |
| `scripted-width` | 0.104 (0.054 to 0.158) | 10 | 5 (0.018 to 0.094) | 0.000 (0.000 to 0.071) | 0 (0.000 to 0.071) |

The score of PG-T2 is the mean of the rate of GA-P and the share of the starts. In brackets are 95 % intervals: of the score by a bootstrap
over the starts, and of a share of starts after Wilson, which also stands in for the bootstrap where every start or none passes
([eval_protocol.md](eval_protocol.md), section 10). Every row ran once on an H200; the [results files](evidence/tofu_scripts_h200_20261229/)
hold the model cards.

**PG-T1** scores the episodes of PG-T2 without the question of force. The scripted numbers of PG-T1 are those of `scripted-width`, which passes
all 240 rows; `scripted-touch` passes them all too.

- `scripted-touch` is a reference: it shows that both tasks can be solved from what a policy is given. It is made for this tofu.
- `scripted-width` shows that a width alone is not enough. On the 300 rows of PG-T2 that are scored on force, the same widths went over the
  limit in 126 and held too weakly in 89.
- The numbers of both were chosen on other starts, none of them a row of the benchmark; what each width gave there is in
  [scripted_width_sweep_20261225.csv](evidence/scripted_width_sweep_20261225.csv).
- Their verdicts hardly depend on the settings of the solver: with softer and stiffer contact and with twice the iterations, 1 of 720 changed
  ([e4_robustness.md](e4_robustness.md)).

```bash
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.tofu_scripts:by_touch --limits limits/limits_20261224_press.json \
  --out runs/pg-t2/scripted-touch/seed-0
```

`by_width` is the other one, and both run PG-T3 too ([tofu_scripts.py](../src/spaceai_benchmark/tofu_scripts.py)).

## The learned models

`dp-vision` and `dp-touch` read the two images, the jaw width, the limits, the time and the past of the episode; `dp-touch` reads the force
on each jaw too. They were trained on the demonstrations of the task, 400 of PG-T2 and 360 of PG-T3, for 100,000 steps, and answer eight steps
from one prediction. Every row ran once a seed on an H200, with the last checkpoint; [results files](evidence/tofu_dp_h200_20261229/).
[diffusion_policy.md](diffusion_policy.md#data-and-training) has the commands that train them again from the demonstrations.

| | PG-T2 score | GA-P, of 60 rows | Starts passed under both limits, of 120 | PG-T3 score | Starts passed in all three grades, of 50 |
|---|---|---|---|---|---|
| `dp-touch` | 0.640 (0.575 to 0.703) | 35, 37, 43 | 74, 80, 77 | 0.407 (0.307 to 0.507) | 19, 22, 20 |
| `dp-vision` | 0.447 (0.376 to 0.517) | 24, 24, 23 | 62, 60, 58 | 0.007 (0.000 to 0.020) | 1, 0, 0 |

The scores are the means of seeds 0, 1 and 2, with 95 % intervals; the counts are those of the three seeds. The rates of the single grades,
over the three seeds:

| | PG-T2, not in the demonstrations (GA-P): G1 silken, G2 stew | PG-T3 (Train): G1 silken, G2 stew, G3 pan-fry |
|---|---|---|
| `dp-touch` | 0.33, 0.94 | 0.61, 0.91, 0.69 |
| `dp-vision` | 0.09, 0.70 | 0.26, 0.67, 0.40 |

On PG-T1, which scores the episodes of PG-T2 without the question of force, `dp-touch` has 0.972 (0.941 to 0.991) and `dp-vision`
0.981 (0.952 to 0.996). In the cell `ga_s` 57, 53, 55 and 57, 56, 57 of the 60 rows passed.

PG-T3 counts a start only when all three grades pass, so read the rates of the grades beside the score.

**How the recipe was chosen.** The past of the episode in the state and eight steps from one prediction were chosen after a first evaluation of an
earlier recipe, by a comparison on 30 other starts per task, none of them a row of the benchmark or the start of a demonstration. The table gives
the share of episodes passed on those starts, over both models and three seeds. The recipe, the seeds and the comparison below were set with an
earlier version of the camera images; the models on this page were trained with them once on the images of this version, and every one is in the
tables. Seed 0 of each model was trained on an RTX 5090, seeds 1 and 2 on an H200.

| Models | Steps from a prediction | Passed on the other starts, PG-T2 | PG-T3 |
|---|---|---|---|
| without the past | 1 | 0.594 | 0.224 |
| without the past | 8 | 0.797 | 0.526 |
| with the past | 1 | 0.614 | 0.385 |
| **with the past** | **8** | **0.775** | **0.619** |

## With touch and without, on PG-T2

`dp-touch` minus `dp-vision` in points, for the score and for each cell, paired by start ([eval_protocol.md](eval_protocol.md), section 10). In
brackets are 95 % intervals; the p are McNemar's, for each cell and seed.

| | Three seeds | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| **Score** | **+19.3 (14.3 to 24.6)** | +14.2 (7.9 to 20.8) | +19.2 (12.5 to 26.7) | +24.6 (17.1 to 32.5) |
| Train, whole limit | +18.1 (12.5 to 24.2) | +15.0, p < 0.001 | +20.0, p < 0.001 | +19.2, p < 0.001 |
| Train, half the limit | +7.2 (1.7 to 12.8) | +5.0, p 0.31 | +9.2, p 0.019 | +7.5, p 0.12 |
| GA-P | +24.4 (16.7 to 32.8) | +18.3, p < 0.001 | +21.7, p < 0.001 | +33.3, p < 0.001 |
| GA-S, not in the score | -2.8 (-6.7 to 1.1) | +0.0, p 1 | -5.0, p 0.38 | -3.3, p 0.50 |

The gain is in the cells that are scored on force. `python tools/compare_models.py compare docs/evidence/dp_tofu_rows_20261229.csv` gives the
numbers of the table from the verdicts of the rows.

**With other settings of the solver.** The commands of seed 0 of both models were played again on 90 rows of PG-T2, with softer and stiffer contact
and with twice the iterations. The difference in the share of rows passed there:

| Settings | `dp-touch` minus `dp-vision`, in points |
|---|---|
| those of the benchmark | +10.0 (1.0 to 20.0) |
| contact half as stiff | +8.9 (0.0 to 18.6) |
| contact twice as stiff | +10.0 (1.0 to 20.0) |
| twice the iterations | +10.0 (1.0 to 20.0) |

1 of 540 verdicts changed. On these 90 rows of one seed the interval reaches 0 with contact half as stiff and stays above it with the other
settings ([e4_robustness.md](e4_robustness.md)).
