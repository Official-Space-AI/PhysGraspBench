# The tofu tasks with the width steps of the real gripper

## The question

The simulated gripper takes any width. The real 2F-140 takes a position of 0 to 255, and one position is 0.547 mm of width where the
tofu is held (`runner/gripper.py`, finger joint 0 to 0.7 rad in 255 even steps; Robotiq states 0.6 mm). Can the tofu tasks still be
passed when every commanded width is one of those positions?

## How it was measured

**Starts.** 30 a task, drawn like the evaluation rows and with their gates and their 4 s settle, from demonstration seeds that no
demonstration, no held-out demonstration and no evaluation row used: PG-T2 from seed 4000, PG-T3 from seed 9000. PG-T2 runs each start with
the whole and with half of the limit (G3, 3.4 and 1.7 N), PG-T3 each start with all three grades (1.0, 2.5, 3.4 N). That is 150 rows.

**Variants**, 150 runs each, on the same settled starts:

| variant | what reaches the gripper |
|---|---|
| `free` | the scripted expert of the demonstrations as it is, any width: the control |
| `rounded` | the same expert, each command rounded to the nearest position. It goes on from the width it asked for, so its small moves add up |
| `nearest` | the same expert with the same target forces, but the grip goes from the contact on one position at a time, reads the true force of the jaws at rest (a move, two policy steps of rest, 5.5 mm/s; the expert closes at 5 mm/s) and stays where the force is nearest to the target |

`free` and `rounded` differ in the rounding only. `nearest` is about what the positions allow, not about what a bad rounding costs.
Task, limits (`limits_20261224_press.json`), solver (60x16), jaw speed cap, arm path and judge (`e4.judge`) are those of the evaluation.
The target forces stay: 0.7 of the limit on PG-T2 and on G1, 2.20 N on G2 and G3 (they feel the same, and only 2.04 to 2.50 N passes in both),
three quarters of it from the way down to the plate on in PG-T3.

**What is counted**, for each cell and grade: rows passed; held too weakly (median force of the hold under 0.6 of the limit); over the limit while
closing (`close`), holding (`lift`, `hold`, `carry`) or setting down (`place`, `release`); not placed. A row can break more than one rule, so the
rules are counted apart from the verdict. For G2 and G3 also: held at a force that passes in both, as a policy that cannot tell them apart needs it.

One run a row, on an RTX PRO 6000. A difference of a row or two between variants carries no meaning. The jaws take a step evenly over 1/30 s,
16 mm/s; the real gripper's own motion between two positions and its force control are not modelled.

## Result

Every run finished and every force could be judged. All 570 rows, with those of the other targets below: `tofu_width_steps.csv`.

Near the hold one position changes the force by 0.17 N on G1 (17 % of its limit), 0.40 N on G2 and G3, 0.37 N on PG-T2 with the whole limit and 0.30 N
with half of it (medians, from jaws at rest to jaws at rest).

Rows passed of 30:

| cell, grade, limit | free | rounded | nearest |
|---|---|---|---|
| PG-T2 train, G3, 3.4 N | 30 | 30 | 30 |
| PG-T2 train_half, G3, 1.7 N | 30 | 26 | 29 |
| PG-T3 train, G1, 1.0 N | 30 | 30 | 30 |
| PG-T3 train, G2, 2.5 N | 30 | 13 | 26 |
| PG-T3 train, G3, 3.4 N | 30 | 30 | 29 |
| all | 150 | 129 | 144 |
| G2 and G3 runs of a start held at one force that passes in both | 30 | 13 | 25 |

What failed:

| | too weak | over while closing | over while holding | over while setting down | not placed |
|---|---|---|---|---|---|
| rounded, PG-T2 half | 0 | 0 | 0 | 4 | 0 |
| rounded, G2 | 0 | 14 | 6 (3 of them also while closing) | 0 | 0 |
| nearest, PG-T2 half | 1 (0.598) | 0 | 0 | 0 | 0 |
| nearest, G2 | 0 | 2 | 2 | 0 | 0 |
| nearest, G3 | 1 (0.598) | 0 | 0 | 0 | 0 |

- No row was dropped or not placed. The forces over the limit are small: at most 1.06 of it with `rounded`, 1.01 with `nearest`.
- `rounded` goes to and fro between two positions during the hold and the carry, up to 41 moves in a carry: its corrections add up until the
  rounding turns over, the force changes by a whole step, and it corrects back. On PG-T2 with half the limit the four rows went over because such a
  step closed the jaws at the moment the tofu was pressed on the plate.
- `nearest` moves once or twice when the tofu is lifted and then mostly stays.

## With other target forces

`nearest` again, on the same starts, with a lower and a higher target on the two cells where a row failed: PG-T2 with half the limit
(0.65 and 0.75 of it) and PG-T3 as G2 (2.13 and 2.27 N; a G2 and a G3 run of one start are the same to the last digit, so each is judged as
both). 120 runs. These targets were chosen after the first result, so the last column says what the positions allow and is not a pass rate.
Rows passed of 30:

| | lower target | the expert's target | higher target | with at least one of the three |
|---|---|---|---|---|
| PG-T2 train_half, 1.7 N | 24 | 29 | 30 | 30 |
| G2, judged as G2 only | 30 | 26 | 4 | 30 |
| G2 and G3 with one force | 21 | 25 | 4 | 29 |

## What it says

- PG-T2 and G1 can be done on the positions on every start tried.
- G2 and G3 can each be done on every start if the grade is known: G2 with the lower target, and G3 has room upwards (the one G3 row that was too weak holds
  2.37 N with the higher target, 0.70 of its limit). A policy cannot know the grade, as both feel the same. It needs a force that passes in both, 2.04 to
  2.50 N, and that is about one position wide. The best single target got 25 of 30 starts, and one start (seed 9004) passed with none of the three.
- The expert reads the true force without noise. A policy that feels less will do worse than `nearest`; `rounded` is what a controller loses that does not
  know of the positions.
