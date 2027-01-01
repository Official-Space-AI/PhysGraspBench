# pgt3_g1_touch_n21-01: PG-T3, tofu G1, touch threshold

An episode whose force is **not valid** under section 2 of the protocol. F_jaw goes over the G1 limit of 0.8 N on 546 substeps (first at 5255 in
the hold, peak 3.919 N at 8559 in the place), and every one of them breaks the pad balance. 614 substeps in the window are not valid in all, and
the largest valid reading is 0.733 N. The tofu is placed, F_hold is 0.350 N, under 0.5 x 0.8 N, and touch_ok holds with 3 contact starts.
pgb_t1 refuses the record (`task_block`), which has no PG-T1 task block. The validator lists 9 gaps, among them the arm joints and the object
box (NaN columns).

## Files

| File | sha256 | Bytes |
|---|---|---|
| `pgt3_g1_touch_n21-01.parquet` | ee026f3819c6bfabc367bd63de682b079a4c33872847971de88dbea8919e0dab | 447,290 |
| `run/run.json` | ec21007bece38cf02893a1356cd19914e5379cf8bc5863e55cbb62cf228c81a0 | 12,468 |
| `run/fields.npz` | 1af95b8393179e5848fe4e3791a4960fa356f372afccf86bda18bdf8e8efb74e | 42,139 |

`run/run.json` is the run's own file without `device.host` and `start_state.file`. `run/fields.npz` keeps `phase_names`, `phase_index`,
`width_planned_m` and `force.jaw_normal_substeps_n`, which are all that `n21.score_run` reads. The object's mass is 0.013730622096886691 kg and
mu is 0.5.
