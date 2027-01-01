# Changelog

What is new in each version, and whether results of the version before still count. A results file names the version that made it, and only that
version accepts it. For another version it is built again from the records, where the rules allow it. Where nothing but the number is new,
`tools/renumber_results.py` carries it over, and the file says so.

## 1.0.0, released on Jan 1, 2027

The first public version.

- **Tasks.** PG-T1, PG-T2 and PG-T3, with tofu. The data also holds demonstrations of PG-T4 to PG-T7, strawberry packing and three tasks with
  a network cable, as a preview.
- **Frozen rows.** 360 of PG-T2 and 210 of PG-T3, in `frozen/`. PG-T1 is scored from those of PG-T2.
- **Force limits.** `limits/limits_20261224_press.json`. Set by the benchmark.
- **Scorers.** `pgb-t1-v1`, `pgb-t2-v1` and `pgb-t3-v1`.
- **Formats.** Records 2.1. Results files 2.1; those of 2.0 are read as well.
- **Physics.** Newton 1.8.0 and Warp 1.19.0. `uv.lock` holds every other package.
- **Images of the tofu tasks.** A kitchen counter, a plate and tofu with a cloth print, from a front and a wrist camera.
- **Baselines.** Two scripted policies, and a Diffusion Policy with and without touch, three seeds each.
- **Public models.** Scores of SmolVLA, GR00T N1.7 and ACT on PG-T2 and PG-T3, with and without force input, in `docs/public_models.md`.
- **LeRobot checkpoints.** The slot for a checkpoint of your own, `runner/lerobot_policy.py`, runs its `n_action_steps` from one prediction. The
  model card says so as `per_prediction`.
- **Guides.** How to fine-tune SmolVLA, ACT and π0.5 on the tofu tasks, with and without force input, and how force gets into SmolVLA, ACT, π0.5
  and GR00T N1.7.
- **Comparison.** `python -m spaceai_benchmark.compare` says which policies can be told apart by their results files.
- **Data.** Demonstrations of PG-T2 to PG-T7, in the data repository.

What the version covers: [docs/scope.md](docs/scope.md).
