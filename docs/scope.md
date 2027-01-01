# Scope of version 1.0

What version 1.0 covers, and how to read and compare its scores, on one page. Each line leads to the place that has the details.

## What it tests

- **Grip force on tofu, in simulation.** The arm follows a given path and the policy sets the width of the jaws, so a score is about how a policy
  grips and not about motion planning ([eval_protocol.md](eval_protocol.md#13-reasons-for-the-design-choices), section 13). Scores are of the
  simulated tasks; results on real robots are outside this version.
- **Tofu in three grades.** Their stiffness and force limits are task parameters set by the benchmark. The tofu is modelled as elastic, so the force
  is what tells of too hard a grip. Stew and pan-fry tofu have the same stiffness and differ in their limit.
- **Force within a limit** (PG-T2) and **finding the right force by touch** (PG-T3). How the grades look in the images is in
  [pgb_t3.md](pgb_t3.md#score).
- **The gripper** is a 2F-140 that takes any width and reaches the width it is told. The tasks with the position steps of the real gripper are in
  [tofu_width_steps.md](evidence/tofu_width_steps.md).
- **The simulation waits for the policy.** The time of a prediction stands in the model card and not in the score.

## The versions of Newton and Warp

- **The published scores were made with Newton 1.8.0 and Warp 1.19.0.** `pyproject.toml` and `uv.lock` install exactly these.
- **Compare scores made with the same versions.** The settled start of every row belongs to these two versions, so a run with others is refused, and
  so is a record that names others ([eval_protocol.md](eval_protocol.md#9-scoring-of-each-task-and-when-a-result-is-refused), section 9).
- **[Newton 1.8.0](https://github.com/newton-physics/newton/releases/tag/v1.8.0)** has the compliant ALM for rigid contacts in the VBD solver, which
  this benchmark runs. PG-T1 to PG-T3 switch it on by name.
- **[Newton 1.9.0](https://github.com/newton-physics/newton/releases/tag/v1.9.0)** gives every shape a friction mode and removes `State.body_qdd`,
  `State.body_parent_f` and `Contacts.force`. Code of your own that reads them needs a change there.

## Reading and comparing scores

- **Run on one type of graphics card.** The published results are from the NVIDIA H200. On one card a row repeats to the byte, as long as the policy
  does; another type rounds differently, and a few rows can end another way. Differences of up to about two points on PG-T2 are within that
  ([eval_protocol.md](eval_protocol.md#71-rows-side-by-side-in-one-model), section 7.1).
- **An interval covers the choice of the starts.** How much a rate changes from one training to the next shows in the rates of the single seeds
  ([eval_protocol.md](eval_protocol.md#10-statistics-intervals-and-how-task-scores-combine), section 10).
- **Two policies are compared start by start.** `python -m spaceai_benchmark.compare` does it from the results files and holds its 5 % error rate
  near scores of 0 and 1 too. It compares the checkpoints that ran; to compare two ways of training, train several seeds of each.
- **Other settings of the solver.** The records of the baselines were played again with softer and stiffer contact and with twice the iterations.
  1 of 720 verdicts of the scripted policies changed and 1 of 540 of the learned ones ([e4_robustness.md](e4_robustness.md)).
