# Public models on PG-T2 and PG-T3

We trained three public models on the demonstrations and ran the frozen rows with them, with the force at the fingers as an input and also
without it. These are our own runs and are listed apart from submissions; their weights and records are not part of the release. On PG-T2 GR00T N1.7
and SmolVLA score higher with force on average.

## Scores

Means over the seeds, on an NVIDIA H200, with 8 steps from one prediction. The 95 % interval covers the choice of start states, not training again.
Our Diffusion Policy also reads the past of the episode; the three public models read the present step.

| Model | Training steps | Seeds, PG-T2 / PG-T3 | PG-T2 with force | PG-T2 without | PG-T3 with force | PG-T3 without |
|---|---|---|---|---|---|---|
| Diffusion Policy ([ours](tofu_models.md)) | 100,000 | 3 / 3 | 0.640 (0.575 to 0.703) | 0.447 (0.376 to 0.517) | 0.407 (0.307 to 0.507) | 0.007 (0.000 to 0.020) |
| GR00T N1.7 | 20,000 | 5 / 3 | 0.223 (0.191 to 0.257) | 0.029 (0.018 to 0.041) | 0.007 (0.000 to 0.020) | 0.000 (0.000 to 0.071) |
| SmolVLA | 20,000 | 5 / 3 | 0.205 (0.152 to 0.261) | 0.082 (0.061 to 0.106) | 0.020 (0.000 to 0.047) | 0.000 (0.000 to 0.071) |
| ACT | 100,000 | 3 / 3 | 0.000 (0.000 to 0.034) | 0.000 (0.000 to 0.034) | 0.000 (0.000 to 0.071) | 0.000 (0.000 to 0.071) |

## With force minus without, on PG-T2

In points of 100. Both trainings of a pair have the same data, settings and seed.

| Model | Training steps | Seeds 0, 1, 2, 3, 4 | Mean (95 % interval) |
|---|---|---|---|
| GR00T N1.7 | 20,000 | +6.7, +17.5, +28.7, +25.4, +18.8 | +19.4 (16.5 to 22.3) |
| SmolVLA | 20,000 | +9.6, +15.0, +8.8, -6.7, +34.6 | +12.3 (6.8 to 18.0) |

Seeds 0 to 2 were planned, and 3 and 4 were added later. The planned three give +17.6 (14.4 to 21.0) for GR00T N1.7 and +11.1 (5.8 to 16.8) for
SmolVLA. Scores vary between training seeds.

## Rows passed

All trainings together. The first three columns make the [score](../README.md#the-tasks) of PG-T2. PG-T3 counts a Train start only when all three
grades pass, so many passed rows can still score near 0. GA-S, the demonstrated tofu at another place or angle, is in neither score.

| Model | Training steps | Force | PG-T2 Train, whole limit | Train, half limit | GA-P, other grades | GA-S | PG-T3 Train | GA-S |
|---|---|---|---|---|---|---|---|---|
| GR00T N1.7 | 20,000 | with | 430/600 | 74/600 | 104/300 | 106/300 | 95/450 | 90/180 |
| GR00T N1.7 | 20,000 | without | 115/600 | 20/600 | 16/300 | 158/300 | 82/450 | 115/180 |
| SmolVLA | 20,000 | with | 510/600 | 73/600 | 88/300 | 281/300 | 187/450 | 132/180 |
| SmolVLA | 20,000 | without | 328/600 | 85/600 | 7/300 | 298/300 | 28/450 | 108/180 |
| ACT | 100,000 | with | 62/360 | 0/360 | 0/180 | 146/180 | 74/450 | 160/180 |
| ACT | 100,000 | without | 33/360 | 0/360 | 0/180 | 165/180 | 55/450 | 160/180 |

On GA-S of PG-T2, which is not scored on force, the models without force pass more rows.

## Training

With LeRobot 0.7.0 and the recipes of its documentation, but for the notes, on the released demonstrations only: 400 of PG-T2 or 360 of PG-T3.
Every model predicts 16 steps and runs 8. Only the last checkpoint was scored.

| Model | Training steps | Batch | Starts from | Note |
|---|---|---|---|---|
| GR00T N1.7 | 20,000 | 64 | `nvidia/GR00T-N1.7-3B` 373d34e2 | Run with an adapter that gives the model the shape of its starting noise and its number of state columns ([GR00T N1.7](finetune_other_models_tofu.md#6-gr00t-n17)). The adapter is not part of this version; rules and scorers are the same |
| SmolVLA | 20,000 | 64 | `lerobot/smolvla_base` c83c3163 | Reads 48 tokens, its default, so the first 18 of PG-T3's instruction are cut off; the text is the same in every episode |
| ACT | 100,000 | 8 | ResNet-18, ImageNet | – |

## 1 step and 8 steps from a prediction

The scores above use 8 steps from one prediction for every model, as in the [README](../README.md#train-a-policy-and-score-it). The first run, SmolVLA
on PG-T3, began with 1 step, and 8 were set for all models after part of its results. Seed 0 with 1 step (a dash: no score):

| Model | Training steps | PG-T2 with force | PG-T2 without |
|---|---|---|---|
| GR00T N1.7 | 20,000 | 0.000 (0.000 to 0.034) | – |
| SmolVLA | 20,000 | 0.142 (0.092 to 0.202) | 0.004 (0.000 to 0.035) |
| ACT | 100,000 | 0.000 (0.000 to 0.034) | 0.000 (0.000 to 0.034) |

On PG-T3 every run with 1 step scored 0.000 (0.000 to 0.071).
