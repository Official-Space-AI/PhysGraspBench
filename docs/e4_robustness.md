# E4: the solver robustness check

E4 asks whether a verdict hangs on the settings of the solver ([eval_protocol.md](eval_protocol.md), section 11). Records of a policy are played
again with other contact and solver settings, and every verdict is set against that of an unchanged replay. Code: `e4.py`, `runner/replay.py`,
`tools/e4_shard.sh`.

## What is replayed

| | |
|---|---|
| Rows | 120, `protocol.ROBUST_ROWS`: PG-T2 Train 30, the same 30 starts under half the limit (`train_half`), GA-P 30 (15 per grade), PG-T3 Train 30 (10 start settings x 3 grades). `e4.select_rows` takes the first rows of each cell in frozen row order, so no result chooses them |
| Policies | the two scripted controllers (`--policies v1.0`), on both tasks: 960 replays. dp-vision and dp-touch, seed 0 (`--policies dp`), on the 90 rows of PG-T2 that their comparison needs: 720 replays |
| Variants | `control` (unchanged), `ke_x0.5` and `ke_x2` (contact ke 5e3 and 2e4 N/m around the protocol's 1e4, on the model and every shape), `iter_x2` (32 iterations a solver step instead of 16) |
| Replay | open-loop: the frozen settled state is restored and the jaw gets the record's command at every policy step (`fields.npz` `width_cmd_m`; the rate limiter is replayed first and must give the recorded setpoints exactly). No cameras, no policy |
| Device | the record's GPU type, here the NVIDIA H200; `runner/replay.py` and `tools/e4_shard.sh` refuse another |

`scripted-touch` holds the tofu by the touch signal at 0.7 of the given limit. `scripted-width` closes to a set width, so its holds and peaks lie on
both sides of the limits, which makes it the sharper test ([tofu_models.md](tofu_models.md#the-two-scripted-controllers)).

A replay folder holds what a run holds, and its run.json says which variant it is and of which record. `settings.replay` puts the variant into the
evaluation signature, so a replay never gets a release rollout signature and cannot enter a results file.

## Result: the two scripted controllers

**1 of 720 verdicts changed, 0.14 %** (rule: at most 2 %). Every row is in [e4_scripts_20261225.csv](evidence/e4_scripts_20261225.csv).

| Grade | Verdicts | Changed | Share (rule: 5 %) | δ, median | δ, largest |
|---|---|---|---|---|---|
| G1 | 150 | 0 | 0 % | 0.0006 | 0.0038 |
| G2 | 150 | 0 | 0 % | 0.0011 | 0.0024 |
| G3 | 420 | 1 | 0.24 % | 0.0011 | 0.0034 |

δ is the largest |log10(peak / control peak)| of a row over the three variants.

| Task and controller | Controls that succeed | Verdicts | Changed | Hold force / given limit | Peak force / given limit | Hold moves by at most | Peak moves by at most |
|---|---|---|---|---|---|---|---|
| PG-T2 scripted-touch | 90 of 90 | 270 | 0 | 0.630 to 0.694 | 0.825 to 0.956 | 0.15 % | 0.33 % |
| PG-T3 scripted-touch | 30 of 30 | 90 | 0 | 0.636 to 0.873 | 0.674 to 0.963 | 0.19 % | 0.27 % |
| PG-T2 scripted-width | 28 of 90 | 270 | 1 (0.37 %) | 0.322 to 0.982 | 0.546 to 1.446 | 0.24 % | 1.09 % |
| PG-T3 scripted-width | 1 of 30 | 90 | 0 | 0.385 to 1.052 | 0.608 to 1.629 | 0.35 % | 0.63 % |

The two force columns are the smallest and the largest over the controls and the variants. The two last columns are the change of a
variant against its control, in % of the given limit. Of `scripted-width` alone 1 of 360 verdicts changed, 0.28 %.

How far the forces move, in % of the given limit, smallest to largest over 240 pairs:

| Variant | Peak force | Hold force |
|---|---|---|
| ke x 0.5 | -0.76 % to -0.04 % | -0.35 % to +0.04 % |
| ke x 2 | -0.16 % to +1.09 % | -0.13 % to +0.14 % |
| iterations x 2 | -0.33 % to +0.91 % | -0.04 % to +0.23 % |

**Rows near a limit.** 53 more rows, all the others of these cells whose hold lies within 0.02 of 0.6 or of 1.0 of the given limit or whose peak lies
within 0.03 of it, were replayed too and are counted apart: 2 of 159 verdicts changed.

| Variant | Changed | Peak force | Hold force |
|---|---|---|---|
| ke x 0.5 | 1 of 53 | -1.25 % to -0.08 % | -0.46 % to -0.03 % |
| ke x 2 | 1 of 53 | +0.03 % to +0.52 % | +0.02 % to +0.15 % |
| iterations x 2 | 0 of 53 | 0.00 % to +0.22 % | -0.03 % to +0.11 % |

All three changes are `scripted-width` on G3 under half the limit, with a peak within 0.2 % of the limit:

| Row | Counted in | Variant | Peak / given limit | Verdict |
|---|---|---|---|---|
| `pg-t2-train-half-006` | the check | ke x 2 | 0.9991 to 1.0006 | success to over the limit |
| `pg-t2-train-half-046` | added rows | ke x 0.5 | 1.0018 to 0.9996 | over the limit to success |
| `pg-t2-train-half-085` | added rows | ke x 2 | 0.9992 to 1.0005 | success to over the limit |

## Result: the two learned models

**1 of 540 verdicts changed, 0.19 %** (rule: at most 2 %), on the 90 rows of PG-T2. Every row is in [e4_dp_20261229.csv](evidence/e4_dp_20261229.csv).

| Grade | Verdicts | Changed | Share (rule: 5 %) | δ, median | δ, largest |
|---|---|---|---|---|---|
| G1 | 90 | 0 | 0 % | 0.0008 | 0.0015 |
| G2 | 90 | 1 | 1.11 % | 0.0010 | 0.0026 |
| G3 | 360 | 0 | 0 % | 0.0010 | 0.0022 |

| Task and model | Controls that succeed | Verdicts | Changed | Hold force / given limit | Peak force / given limit | Hold moves by at most | Peak moves by at most |
|---|---|---|---|---|---|---|---|
| PG-T2 dp-touch | 63 of 90 | 270 | 0 | 0.422 to 0.877 | 0.647 to 1.238 | 0.18 % | 0.32 % |
| PG-T2 dp-vision | 54 of 90 | 270 | 1 (0.37 %) | 0.374 to 0.919 | 0.607 to 1.296 | 0.21 % | 0.43 % |

The one change is a row whose peak lies at the limit:

| Row | Variant | Peak / given limit | Verdict |
|---|---|---|---|
| `pg-t2-ga-p-015` | ke x 0.5 | 1.0013 to 0.9989 | over the limit to success |

**The comparison of the two.** Success rate of dp-touch minus that of dp-vision on these 90 rows of one seed, with the paired bootstrap 95 % interval
by start setting:

| Replays | dp-touch | dp-vision | Difference | 95 % interval |
|---|---|---|---|---|
| control, and the records | 63 of 90 | 54 of 90 | +10.0 points | +1.0 to +20.0 |
| ke x 0.5 | 63 of 90 | 55 of 90 | +8.9 points | 0.0 to +18.6 |
| ke x 2 | 63 of 90 | 54 of 90 | +10.0 points | +1.0 to +20.0 |
| iterations x 2 | 63 of 90 | 54 of 90 | +10.0 points | +1.0 to +20.0 |

The difference stays positive under every variant. Its interval stays above 0 under two of them and reaches 0 under ke x 0.5. The comparison over three
seeds and every row is in [tofu_models.md](tofu_models.md#with-touch-and-without-on-pg-t2).

**The replay is the record.** Every control, of the scripted controllers and of the learned models, gave the force of its record at every substep
(difference 0.0 N).

A replay repeats the commands of a run, so it measures the solver and not how a policy would react to it. No variant changes the step length.

## Why the iterations are doubled

`placed` asks that the plate carries the tofu's weight to within 5 %. With half the iterations (8) the support force of a resting G3 tofu has not
converged to that, before any grasp; with twice as many (32) the variant asks what the check is for: does a verdict change when the solver converges
further? The factor is `[robustness].iteration_factor` of the scoring configuration.

## Verdicts and the rule

`e4.judge` reads a run folder and applies section 2 of the eval protocol, with the arithmetic of pgb-t2-v1 and the runner's placement
(`result.placed`). The verdict is success, fail or force not valid. The hold force (median over valid hold substeps) must be from 0.6 of the given
limit to all of it, and PG-T3 allows at most three contact starts. The limit is the one the row gave the policy: half the grade's in `train_half`.

`e4 compare` judges the records, the controls and the perturbed replays, and reports:

- **Flips**: a perturbed verdict that differs from its control's (a perturbed replay that crashed counts as a fail). Overall against 2 %, per grade
  against 5 %, and beside them per policy. Status `pass`, `fail`, `incomplete` (some replays missing) or `mixed_devices`.
- **δ**: per row and policy, max over the perturbations of |log10(peak / control peak)|, the peak over the valid window substeps; a failed perturbed
  run, a window with no valid substep or a zero peak gets a flag. Median, p90 and max per grade and cell.
- **Replay error**: the control against its record: same verdict, peak difference, largest substep force difference.
- **DP comparison** (when dp-vision and dp-touch are replayed): success difference, 95 % paired bootstrap interval by start setting (10,000 draws,
  seed 0) and McNemar p under the record, the control and each perturbation.

## Running it

`tools/e4_shard.sh` runs the replays, one shard a GPU, with Newton 1.8.0 and Warp 1.19.0. The variables it reads are listed
at its head.

```
export SPACEAI_BENCH_COMMIT=<commit> FROZEN=<frozen set> MESH=<tofu mesh> SOURCES=PG-T2=EVAL,PG-T3=EVAL3
POLICIES=v1.0 tools/e4_shard.sh <K> 30 OUT/v1.0      # 960 replays in 30 shards, K = 0 to 29
POLICIES=dp tools/e4_shard.sh <K> 30 OUT/dp          # 720 replays
python -m spaceai_benchmark.e4 compare FROZEN --policies v1.0 --sources PG-T2=EVAL,PG-T3=EVAL3 \
    --out-root OUT/v1.0 --limits LIMITS --report e4_report.json
```

The records of a policy are read from `ROOT/<policy>-s0/runs/<row_id>/`, where `<policy>` is the name the controller gives itself: a run of
`spaceai_benchmark.tofu_scripts:by_touch` belongs under `scripted-touch-s0`, one of `by_width` under `scripted-width-s0`. A record that is
not there counts as not finished, so its replays wait.

`tools/e4_shard.sh` runs shard K of N: it pins N, the frozen set and the policy list on its first start, skips finished replays, leaves FAILED ones,
moves an unfinished folder of a stopped machine to `preempted/`, and lets a replay wait while its record has not finished. A shard started again
continues; the PG-T3 replays wait until the PG-T3 records exist, so the shards are started again then.
