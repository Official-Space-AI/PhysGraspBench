# Files

What each file and folder holds. The [README](../README.md) says how to use the benchmark.

| Path | What |
|---|---|
| `src/spaceai_benchmark/protocol.py` | Fixed numbers of the protocol in one place |
| `src/spaceai_benchmark/spec.py` | Types of a task declaration in five layers (scene, layout, start-state rows, cameras and lighting, contract), their checks and hashes |
| `src/spaceai_benchmark/signature.py` | The two signatures: rollout (everything that decides a trajectory, and the given `limit_n`) and scoring (scorer, constants, limits, force cards) |
| `src/spaceai_benchmark/scene.py` | The scene the three tasks share: `plate_cell_v1`, arm path, physics, settling, cameras and lighting |
| `src/spaceai_benchmark/tasks.py` | The three task declarations PG-T1, PG-T2 and PG-T3 |
| `src/spaceai_benchmark/cells.py` | Cell file generator: `python -m spaceai_benchmark.cells` writes `cells/` and refuses invalid declarations |
| `cells/` | Generated cell files and their manifest; edit the declaration, not these files |
| `src/spaceai_benchmark/record_format.py` | Record format 2.1: every column and footer key with type, unit, shape and meaning |
| `src/spaceai_benchmark/record_check.py` | Record validator and writer: `python -m spaceai_benchmark.record_check RECORD.parquet` |
| `src/spaceai_benchmark/frames_file.py` | Format 2.0 frames file of a record with camera videos (rgb): columns, validator and writer |
| `tools/runner_to_record.py` | One runner episode to a record, and to its frames file with `--frames-out` for a run with videos |
| `tools/renumber_results.py` | Our results files under a new version number with the same rows, limits and signatures: only the number and the signatures that hold it change, and each file says so |
| `tools/run_report.py` | One HTML file for people: each run's verdict and its reason, F_jaw against the limit, and the videos |
| `src/spaceai_benchmark/limits.py` | Force limits file `limits/limits_<version>.json`: schema, validator, scoring role of each limit |
| `src/spaceai_benchmark/frozen.py` | Frozen start-state files: rows, SHA-256 and row count, checked before use |
| `src/spaceai_benchmark/freeze.py` | Freezes the evaluation start states (candidates and CPU gates, GPU settles, rows and manifest); `docs/frozen_starts.md` |
| `frozen/` | The frozen set: grade cards, stage 1 summaries, settle job lists, row files and the manifest in git; states, settle results and arm plans come with `python -m spaceai_benchmark.download frozen-tofu` |
| `src/spaceai_benchmark/rollout.py` | The ten parts of the rollout signature, from the release and from a frozen-row run |
| `src/spaceai_benchmark/results.py` | Results file and model cards: statuses and a checker that recomputes every number |
| `src/spaceai_benchmark/pgb_t1.py` | PG-T1 scorer `pgb-t1-v1`: lifted, held and placed of one record under criteria B and C |
| `src/spaceai_benchmark/pgb_t1_report.py` | PG-T1 report of a run: rates per cell with Wilson intervals, failure classes, non-finite rows, check |
| `src/spaceai_benchmark/pgb_t2.py` | PG-T2 scorer `pgb-t2-v1`: the force window, valid substeps and the force verdict of one record, on the pgb-t1-v1 motion verdict; `docs/pgb_t2.md` |
| `src/spaceai_benchmark/pgb_t2_report.py` | PG-T2 report of a run: refusals, rates per cell with Wilson intervals, limit status, the columns reported beside the rate |
| `src/spaceai_benchmark/pgb_t3.py` | PG-T3 scorer `pgb-t3-v1`: contact starts, F_hold and its band, the Level 3 verdict and Levels 1 and 2 of one record, on the pgb-t2-v1 force rules; `docs/pgb_t3.md` |
| `src/spaceai_benchmark/pgb_t3_report.py` | PG-T3 report of a run: refusals, rates per cell and grade, the touch, band and level columns, rows the grade-blind floors already pass |
| `src/spaceai_benchmark/stats.py` | Intervals of a rate and of a score |
| `src/spaceai_benchmark/e4.py`, `runner/replay.py` | The robustness check: which records are replayed, and how they are compared |
| `src/spaceai_benchmark/tofu_scripts.py` | The two scripted policies |
| `src/spaceai_benchmark/compare.py` | Which policies of the results files can be told apart by their scores (`python -m spaceai_benchmark.compare A.json B.json`) |
| `src/spaceai_benchmark/policy.py` | Gripper policy interface: observation and jaw-width command |
| `src/spaceai_benchmark/outside.py` | The slot of the grasp tasks for policies from outside, `--policy module:function`; `docs/your_policy.md` |
| `src/spaceai_benchmark/lerobot_model.py`, `runner/lerobot_policy.py` | A LeRobot checkpoint such as SmolVLA in the slot of the tasks |
| `src/spaceai_benchmark/dp/` | The Diffusion Policy baselines: released demonstrations to training sets, training, the policy in the slot, all in `docs/diffusion_policy.md`. `dp/lerobot_train.py` is `lerobot-train` for actions of one number, `dp/lerobot_train_standard.py` the same without the touch columns |
| `run_benchmark.py` | Runs, records and scores a policy on the frozen rows of PG-T2 or PG-T3 |
| `src/spaceai_benchmark/aggregate.py`, `lerobot_card.py` | The results file of a policy on PG-T2 or PG-T3, and the model card of a LeRobot checkpoint |
| `src/spaceai_benchmark/download.py`, `data/release/data.json` | Installs the released data, checked (`python -m spaceai_benchmark.download --list`), and which data repository it is |
| `src/spaceai_benchmark/gpu.py` | Whether the simulation finds an NVIDIA GPU (`python -m spaceai_benchmark.gpu`); the runners ask it first |
| `src/spaceai_benchmark/release.py` | Whether a results file belongs to this version: its frozen rows, its limits, how its runs were made and its scorer |
| `submissions/` | Results that others submitted, one folder a model; `tests/test_submissions.py` checks them |
| `src/spaceai_benchmark/runner/` | Episode runner on Newton 1.8.0: kinematic 2F-140 pads and finger links on the scripted arm, VBD object on plate_cell_v1, format 2.1 force fields, frozen UR7e joint plans (closed-form IK), front and wrist cameras with the arm drawn, camera videos, rows side by side in one model (`together.py`) |
| `src/spaceai_benchmark/runner/tofu_look.py`, `tofu_cameras.py`, `look.py` | How the pictures of PG-T1 to PG-T3 look: the kitchen counter, the plate, the board and the knife, the tofu, the light. The name and the hash of the look are part of the signatures |
| `src/spaceai_benchmark/data/tofu_look/` | The textures of these pictures; `tools/tofu_look/textures.py` makes them, and `tools/tofu_look/redraw.py` draws the pictures of a saved run again without a simulation |
| `src/spaceai_benchmark/data/robot/` | UR5e (UR7e kinematics) and 2F-140 collision meshes, BSD licences, pinned by hash |
| `src/spaceai_benchmark/meshes.py` | Registered object meshes, and the rest mesh of a start-state row (the registered mesh scaled along its axes) |
| `src/spaceai_benchmark/data/meshes/` | Registered tet meshes, each with a JSON manifest: hash, size, how it was made, rights. PGG in these files and in the cards is PhysGraspGen, the source of the scans |
| `src/spaceai_benchmark/data/cards/` | Material card of the tofu |
| `src/spaceai_benchmark/runner/demos.py`, `tools/tofu_demo_bundle.py` | The demonstrations of PG-T2 and PG-T3: which runs count and the kept set, and the seeds still needed, many side by side (CUDA) |
| `tools/tofu_by_sight.py` | How often the silken tofu of PG-T3 can be told from the two others by its outline in the front picture |
| `tools/contact_process.py` | How hard a policy pressed the tofu of PG-T2 or PG-T3, and how long it was over the limit, for every episode of its records ([contact_process.md](contact_process.md)) |
| `docs/eval_protocol.md` | Evaluation protocol, sections 1 to 13 |
| `docs/related_work.md` | What is shared with other benchmarks, and the sources |
| `docs/frozen_starts.md` | How the start states were frozen, and what their files hold |
| `docs/pgb_t2.md` | PG-T2 scoring: the verdict, pad balance, which rows get a force verdict, refusals |
| `docs/pgb_t3.md` | PG-T3 scoring: the verdict, the touch rule and band, Levels 1 and 2 |
| `CHANGELOG.md` | What is new in each version |
| `docs/reproduce_ko.md` | The README's way from training to a results file on PG-T2, in Korean; the README decides |
| `docs/scope.md` | What this version covers, and how to read and compare its scores, on one page |
| `docs/diffusion_policy.md`, `docs/tofu_models.md` | The baselines: how the Diffusion Policy is trained and run, what the scripted policies are, and the results of both |
| `docs/e4_robustness.md` | The robustness check: records played again with other solver and contact settings |
| `docs/finetune_public_model_tofu.md` | SmolVLA fine-tuned on PG-T2 and PG-T3, with and without force input, from the install to the check of a submission |
| `docs/finetune_other_models_tofu.md` | the same for ACT and π0.5, and what GR00T N1.7 needs |
| `docs/force_input_by_model.md` | how the force input gets into SmolVLA, π0.5, GR00T N1.7 and ACT, and what happens to it on the way |
| `docs/public_models.md` | scores of SmolVLA, GR00T N1.7 and ACT on PG-T2 and PG-T3, with and without force input, and how they were trained |
| `docs/evidence/` | What the numbers of the documents rest on: results files, tables and measurements |
| `tests/` | Unit tests, CPU only |
