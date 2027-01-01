# Rollout records for the scorer tests

Five tofu episodes of the episode runner (simulated rollouts), made to test the scorers of PG-T1, PG-T2 and PG-T3 on a CPU. They test the
scorers' code on complete records; they are not benchmark results. Each `run/run.json` is the run's own file without the keys
`device.host` and `start_state.file`; each `run/fields.npz` holds the four arrays that `n21.score_run` reads.
`manifest.json` lists every file's sha256 and the values the tests expect. `tests/test_fixture_records.py` recomputes them.

Settings: Newton 1.8.0, Warp 1.19.0, SolverVBD at 800 iterations, 60 fps x 10 substeps, contact ke 1e5 N/m, kd 0, mu 0.5,
friction_epsilon 1e-3 m/s, one H200. The limits are test values (G1 0.8 N, G2 1.6 N, G3 2.9 N).

- **Scoring config v3.** Every fixture carries `scoring_config_v3.toml` (contact ke 1e5 N/m) and is tested against it (`manifest.json`
  `recorded_under`). The benchmark itself uses v6, with other forces.
- **Closing axis.** The PG-T2 run reads F_j along each pad's inner face normal, as the protocol defines. The four PG-T3 runs read it along the
  line between the face centres, on a gripper with the pads alone.

| Fixture | Task, grade, policy | Record | What it covers |
|---|---|---|---|
| [`pgt2_g2_fixed_n21-01`](pgt2_g2_fixed_n21-01/) | PG-T2, G2, n21-fixed-width | yes, 2 validator gaps | fail over the 1.6 N limit on valid substeps (5,026), 20 not-valid substeps that do not change it; the one record pgb_t1 scores (placed) |
| [`pgt3_g1_touch_n21-01`](pgt3_g1_touch_n21-01/) | PG-T3, G1, n21-touch-threshold | yes, 9 gaps | n21 fails it on 546 over-limit substeps, and all 546 are not valid: **force not valid**, not fail. n21's F_hold 0.350 N, under 0.5 x 0.8 N |
| [`pgt3_g1_fixed_n21-01`](pgt3_g1_fixed_n21-01/) | PG-T3, G1, n21-fixed-width | no (run files only) | the touch run's partner on the same row and settled state: fail on 6,010 valid over-limit substeps |
| [`pgt3_success_g3`](pgt3_success_g3/) | PG-T3, other route, G3, two-speed close | yes, 9 gaps | the one episode under its limit at every substep (peak 1.573 N, G3 limit 2.9 N); 248 not-valid substeps below the limit; F_hold under the band |
| [`pgt3_drop_g1`](pgt3_drop_g1/) | PG-T3, other route, G1, two-speed close | yes, 9 gaps | a drop in the carry (not placed); the 38.9 N slip reading is not valid; 2 valid over-limit substeps keep the force verdict at fail |

`tests/fixtures/records/limits/` has two files that hold the same test limits; `n21.score_run` needs the one in `n21_fixture_only` for the touch run.

## Key numbers

In substeps from the start of the episode (600 per second). "Valid substeps" is the reference in the test module, read from the record alone.

| Fixture | Window | Peak F_jaw (substep, phase) | Over the limit | Not valid in the window | Over the limit and not valid | Force verdict, protocol section 2 | n21 status |
|---|---|---|---|---|---|---|---|
| pgt2_g2_fixed_n21-01 | 2222 to 7500 | 4.491 N (2660, close) | 5,041 | 20 | 15 | fail | dry_run_fail |
| pgt3_g1_touch_n21-01 | 2168 to 8620 | 3.919 N (8559, place) | 546 | 614 | 546 | force not valid | dry_run_fail |
| pgt3_g1_fixed_n21-01 | 2168 to 8620 | 1.648 N (5422, hold) | 6,102 | 93 (600 Hz files) | 92 (600 Hz files) | fail (600 Hz files) | dry_run_fail |
| pgt3_success_g3 | 660 to 6880 | 1.573 N (6513, place) | 0 | 248 | 0 | ok | historical_diagnostic |
| pgt3_drop_g1 | 640 to 6880 | 38.918 N (4872, carry) | 2,359 | 2,431 | 2,357 | fail | historical_diagnostic |

The row of pgt3_g1_fixed comes from the full files of the run, and is not used by a test.

## How to use them

- Read the `.parquet` records, as a scorer reads them. The `run/` folders serve `n21.score_run` and the provenance.
- Compare the force window, the count of not-valid substeps, the peak over valid substeps and the force verdict with
  `expected.valid_substeps` in `manifest.json`, the placement and the PG-T1 stages with `expected.pgb_t1`, and the PG-T3 hold and touch checks
  with `expected.n21.checks`. F_hold there is the median of F_jaw over all hold substeps.
- The reference takes a as the central second difference of `object.centroid` at 60 Hz, applied to all ten substeps of the row, and every
  static shape as support, bounded by mu N, as [the protocol](../../../docs/eval_protocol.md) says.
- M and mu come from `run/run.json` (`prototype.object_mass_kg`, `settings.contact.mu`) and are also in `manifest.json`.
- These records are not from frozen cells, so a scorer that asks for a frozen signature refuses them: they test that path too. To test
  the force rules, call them directly.
- The PG-T3 records have `benchmark.limit_n` null. Take the limit of the grade from `limits/` (`manifest.json` `limit_n`).

Passes, and records of frozen cells under the shipped scoring config, are made by the tests of the scorers themselves.

The records, the files in their `run/` folders and the limits files are under CC BY 4.0; the footer of each record says so too.
