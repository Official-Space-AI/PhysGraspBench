# pgt3_success_g3: PG-T3, other route, tofu G3, under the limit

F_jaw stays under the limit at every substep of the force window: peak 1.573 N (substep 6513, place) against 2.9 N. 248 substeps in the
window are not valid, all below the limit (144 in the carry, 104 in the place); the largest valid reading is 1.223 N. The tofu is placed.
F_hold is 0.663 N, under 0.5 x 2.9 N. pgb_t1 refuses the record (`task_block`).

Its route is a touch-first carry from the grasp pose (`touch_first_carry_10cm`, 9 segments, 13.47 s, 808 rows), not the 12-waypoint path of the
frozen tasks. The policy was given no limit, so `benchmark.limit_n` is null; the 2.9 N is read from
`limits_20261208_b3.json` of `b3_pilot`. `n21.score_run` gives it the status `historical_diagnostic`.

## Files

| File | sha256 | Bytes |
|---|---|---|
| `pgt3_success_draft.parquet` | 8fe049da9c44db518ca1a1fd26ab2e0dc93750642ff50a931171d8fd3c6ff99a | 404,115 |
| `run/run.json` | 7dc61be978949d756ce340688c9e487087922e34db7e5604824227bdcb885444 | 9,388 |
| `run/fields.npz` | 4dc33f942afb66f60dc8f2af743c251b41919d1568fbefd63b791f2ecafbb66a | 38,137 |

`run/run.json` is the run's own file without `device.host` and `start_state.file`. `run/fields.npz` keeps `phase_names`, `phase_index`,
`width_planned_m` and `force.jaw_normal_substeps_n`, which are all that `n21.score_run` reads. The object's mass is 0.013286549395502334 kg and
mu is 0.5.
