# pgt3_drop_g1: PG-T3, other route, tofu G1, a drop

The tofu slides out of the jaws in the carry and is not placed. Of the 2,359 substeps over the limit of 0.8 N (first at 2413 in the lift), 2,357
are not valid, among them the slip reading of 38.9 N (substep 4872, carry). The 2 valid ones are in the lift (largest 1.867 N at substep 2431) and
make the force verdict a fail. pgb_t1 refuses the record (`task_block`).

Its route is that of `pgt3_success_g3`. The policy was given no limit, so `benchmark.limit_n` is null; the 0.8 N is read from
`limits_20261208_b3.json` of `b3_pilot`. `n21.score_run` gives it the status `historical_diagnostic`.

## Files

| File | sha256 | Bytes |
|---|---|---|
| `pgt3_drop_draft.parquet` | 3ad7eb4f4eddef755d19b9d8fb37daa400b20f5ac129d8b05a657b26e7662988 | 356,202 |
| `run/run.json` | 266850c80da977883e730ffb8372511c6218195130bc2d1e01be3c90bf2a4b1e | 9,348 |
| `run/fields.npz` | 7c0df625c75b17d0fcdad24bcf898a8c0d4729ed9100d4e076caea2cc649e4b6 | 35,863 |

`run/run.json` is the run's own file without `device.host` and `start_state.file`. `run/fields.npz` keeps `phase_names`, `phase_index`,
`width_planned_m` and `force.jaw_normal_substeps_n`, which are all that `n21.score_run` reads. The object's mass is 0.013286549395502334 kg and
mu is 0.5.
