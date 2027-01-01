# pgt2_g2_fixed_n21-01: PG-T2, tofu G2, fixed width

F_jaw goes over the given limit of 1.6 N in the close (substep 2440) and stays over it through the hold, the carry and the place: 5,041
substeps in the window, peak 4.491 N at substep 2660, hold median 2.829 N. 20 substeps in the window are not valid, 15 of them over the limit,
and the 5,026 valid ones over the limit make the verdict a fail. The tofu is placed, and pgb_t1 scores it a success under B and C. The
validator finds the two gaps of a development row (`benchmark.cell`, `benchmark.rollout_signature`).

## Files

| File | sha256 | Bytes |
|---|---|---|
| `pgt2_g2_fixed_n21-01.parquet` | 621ceefaf087fc4c179917bfe45692c13f9c3d85b62514009f8c576978579ea7 | 508,458 |
| `run/run.json` | 380ce8c833cae2ea180243a013fe34355fc172dd0113e67d8d32ff2c15b39d2e | 18,252 |
| `run/fields.npz` | cd00c0db4b20732f7a8f1deca8a285ad3ad736b82f62d4283716b136989a5c2a | 72,377 |

`run/run.json` is the run's own file without `device.host` and `start_state.file`. `run/fields.npz` keeps `phase_names`, `phase_index`,
`width_planned_m` and `force.jaw_normal_substeps_n`, which are all that `n21.score_run` reads. The object's mass is 0.013730622096886691 kg and
mu is 0.5.
