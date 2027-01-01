# pgt3_g1_fixed_n21-01: PG-T3, tofu G1, fixed width (run files only)

The same row and the same settled state as `pgt3_g1_touch_n21-01`, with the fixed-width policy. F_jaw is over the G1 limit of 0.8 N from the
close on (6,102 substeps in the window, first at 2480; peak 1.648 N at 5422 in the hold; hold median 0.926 N). The tofu is placed, and
touch_ok holds with 3 contact starts. 93 substeps in the window are not valid, 92 of them over the limit, and the 6,010 valid ones over the limit
make the verdict a fail. There is no record: this fixture is for `n21.score_run`.

## Files

| File | sha256 | Bytes |
|---|---|---|
| `run/run.json` | 54233bac8483630a157c1a8a215bb00097b18b19e9186121b9e2b2cbe044480a | 11,659 |
| `run/fields.npz` | 6bdd5a816d399378b320de5674615844575b41c733b0a87e2c9d45917dd61c37 | 43,644 |

`run/run.json` is the run's own file without `device.host` and `start_state.file`. `run/fields.npz` keeps `phase_names`, `phase_index`,
`width_planned_m` and `force.jaw_normal_substeps_n`, which are all that `n21.score_run` reads. The object's mass is 0.013730622096886691 kg and
mu is 0.5.
