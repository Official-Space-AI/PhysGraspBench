# PhysGraspBench

A benchmark for robot policies that need to feel what they do. This first version has three tasks with tofu: picking up a piece and setting it
down whole, keeping under a force limit, and finding out by touch how firmly a piece may be held. The data also
holds [demonstrations of four more tasks](#more-demonstrations-in-the-data), as a preview.
It runs in simulation, on the open physics engine [Newton](https://github.com/newton-physics/newton) 1.8.0. A policy sees two cameras, the state of
the hand and, if it wants to, the force at the fingers. Every episode starts from a frozen start state, so two policies are compared on the same
starts.

**Version 1.0.0**, the first public one. [CHANGELOG.md](CHANGELOG.md) says what changes from version to version. The Python package is called
`spaceai-benchmark`.

## Install and try it

You need Linux, or Windows with WSL2, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). [What you need](#what-you-need) says how
much GPU memory each step takes, and what works without a GPU.

```bash
git clone https://github.com/Official-Space-AI/PhysGraspBench.git
cd PhysGraspBench
uv sync --frozen --python 3.12 --extra sim --extra records --extra data
source .venv/bin/activate
python -m spaceai_benchmark.gpu       # the name of your GPU
```

When the last command names no GPU, it says in a line what to look at, and no simulation will run until it does.

One pick of a piece of tofu, with a page that shows what happened:

```bash
python -m spaceai_benchmark.runner.run_episode --card frozen/cards/tofu_g2.toml \
  --mesh src/spaceai_benchmark/data/meshes/tofu_piece.npz --device cuda:0 --plan pgt2_full --policy two-speed --target-n 2.0 \
  --v-slow 0.001 --switch-margin 0.0015 --open-phase release --limits limits/limits_20261224_press.json --cameras --record-video \
  --out runs/quick
python tools/run_report.py runs/quick="quick example" --limits limits/limits_20261224_press.json --out runs/quick.html
```

Open `runs/quick.html` in a browser: the verdict and its reason, the force of the jaws against the limit, and the videos of the front
and the wrist camera. It takes about 2 minutes on an RTX 5090. `--target-n` is the force at which this scripted policy stops closing; with
2.8 the page shows what a grip that is too firm looks like, with 1.2 one that is too loose. `--v-slow` is how fast it closes at the end, in
m/s. The videos need an ffmpeg that has the AV1 encoder `libsvtav1` (Ubuntu 24.04's has it); without one, leave out
`--cameras --record-video`. To run it again, give `--out` another folder: this command never writes over a run. This start is not one of the
benchmark's, so the page says that it is not a benchmark number.

<!-- The force and the speed of this example were chosen for the 2.5 N limit of limits_20261224_press.json:
choose them again when it changes. -->

### A first score, without training

Two scripted policies of ours run PG-T3, the task in which a policy finds out by touch how firmly it may hold. They need no
demonstrations, only the saved starts of the evaluation (0.2 GB; [Get the data](#train-a-policy-and-score-it) says from where):

```bash
python -m spaceai_benchmark.download frozen-tofu
for policy in by_touch by_width; do
  python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.tofu_scripts:$policy --no-cameras \
    --limits limits/limits_20261224_press.json --out runs/pg-t3-scripted/$policy/seed-0
done
```

`by_touch` first presses the tofu lightly twice to feel how firm it is, and then holds it by the force. `by_width` closes to the same
width whatever it has in its jaws. Each runs the 210 frozen rows and prints at the end how many passed, and from how many of the 50 starts that make
the score all three grades did. On an NVIDIA H200 that was 50 of 50 for `by_touch` and 0 of 50 for `by_width`. Without images
the 210 rows took 38 minutes with `by_touch` on a laptop with an RTX 5090. [What you need](#what-you-need) has the time with a learned model
and images.

## The tasks

| Task | What the policy does | An episode passes when |
|---|---|---|
| PG-T1 pick and place | closes the jaws on a piece of tofu; the arm's path is given | the tofu is lifted by 12 cm, stays in the jaws for 4 s and is set down 10 cm further |
| PG-T2 within a force limit | the same, with a limit in newtons given to the policy | as PG-T1, neither jaw ever presses harder than the limit, and the tofu is held with at least 60 % of it |
| PG-T3 touch first | picks one of three grades of tofu with the same shape, texture and colour; the limits of all three are given, not which one it is | as PG-T2 with the limit of the grade it is, held with at least 60 % of that limit, and with at most three contacts before the lift, the final grip included |

PG-T2 has 360 rows, episodes with a frozen start, from 240 saved starts: 120 of the starts run twice, under the whole limit and under half of it.
PG-T3 has 210 rows from 70 starts, each with all three grades. PG-T1 has no rows of its own; it is scored from the episodes of PG-T2.

A score goes from 0 to 1 and has a 95 % interval. A row that broke down counts as failed.

- **PG-T1:** the success rate, as the mean over three groups of starts.
- **PG-T2:** the mean of two numbers, the rate on the two grades that its demonstrations do not have, and the share of its 120 training starts
  from which the policy passes under the whole limit and under half of it.
- **PG-T3:** the share of its 50 training starts from which the policy passes with all three grades.

So a policy has to fit its grip to the limit and to the tofu: one fixed force scores 0 on PG-T3 and at most 0.25 on PG-T2. The rates of the
single cells and grades stand beside the score.

The full rules are in [docs/eval_protocol.md](docs/eval_protocol.md), those of a task in [docs/pgb_t2.md](docs/pgb_t2.md) and
[docs/pgb_t3.md](docs/pgb_t3.md). [docs/scope.md](docs/scope.md) says on one page what version 1.0 covers and how to read and compare its scores.

The tofu comes in three grades of the same shape, texture and colour. In the front image their outlines differ by less than a pixel
([docs/pgb_t3.md](docs/pgb_t3.md#score)):

| Grade | Stiffness (E) | Force limit | Used in |
|---|---|---|---|
| G1 silken | 5 kPa | 1.0 N | PG-T2, not in the demonstrations; PG-T3 |
| G2 stew | 10 kPa | 2.5 N | PG-T2, not in the demonstrations; PG-T3 |
| G3 pan-fry | 10 kPa | 3.4 N | PG-T2, the grade of its demonstrations; PG-T3 |

The stiffness and the force limits are task parameters set by the benchmark ([docs/eval_protocol.md](docs/eval_protocol.md), section 13). G2 and
G3 have the same stiffness and differ in their limit; a hold of 2.04 to 2.5 N passes with both.

Every one of the 570 rows of PG-T2 and PG-T3 can be passed within these limits: the controller that makes
the demonstrations, which reads the true force, passed them all ([docs/eval_protocol.md](docs/eval_protocol.md), section 5).

### More demonstrations in the data

The data also holds demonstrations of four more tasks with the same gripper, as a preview. The code that runs and scores them is not in this
version.

| Task | What the policy does | Its demonstrations | Set |
|---|---|---|---|
| PG-T4 strawberry packing | picks one of five strawberries out of a tray and sets it into the one empty place of a pack | 688, 58.6 GB | `pg-t4-demos` |
| PG-T5 plugging in | finds the socket of a network cable by touch and pushes the plug in | 400, 5.4 GB | `pg-t5-demos` |
| PG-T6 unplugging | presses the latch of the plug and draws it out of its socket | 400, 11.0 GB | `pg-t6-demos` |
| PG-T7 cable into a clip | finds a clip on the desk, a shape of our own, and presses the cable into it | 400, 11.6 GB | `pg-t7-demos` |

They are under CC BY 4.0, and their camera pictures may change in a later version. The [download command](#train-a-policy-and-score-it) gets
them like those of the tofu tasks, and they open in LeRobot in the same way.

## Results of our baselines

A Diffusion Policy with touch (`dp-touch`) and without (`dp-vision`), trained on the demonstrations of the task with three seeds, and two scripted
policies, of which one feels and one does not. Every row was run on an NVIDIA H200. The score of a task, from 0 to 1, with its 95 % interval:

| Task | `dp-touch` | `dp-vision` | Scripted, feels | Scripted, does not feel |
|---|---|---|---|---|
| PG-T1 | 0.972 (0.941 to 0.991) | 0.981 (0.952 to 0.996) | 1.000 (0.970 to 1.000) | 1.000 (0.970 to 1.000) |
| PG-T2 | 0.640 (0.575 to 0.703) | 0.447 (0.376 to 0.517) | 1.000 (0.966 to 1.000) | 0.104 (0.054 to 0.158) |
| PG-T3 | 0.407 (0.307 to 0.507) | 0.007 (0.000 to 0.020) | 1.000 (0.929 to 1.000) | 0.000 (0.000 to 0.071) |

- **The learned policies** read the same images, jaw width, limits and time. `dp-touch` also reads the force at each jaw.
- **With touch and without, on PG-T2:** [docs/tofu_models.md](docs/tofu_models.md#with-touch-and-without-on-pg-t2) compares the two start by start, for
  every cell and seed and with other settings of the solver.
- **The scripted policies are references made for this tofu.** The one that feels shows that the tasks can be solved from what a policy is given. The
  other closes to a set width: on PG-T2 one for each limit, on PG-T3 a single one.

The single cells, seeds and grades, and what the models are, stand in [docs/tofu_models.md](docs/tofu_models.md).
[docs/diffusion_policy.md](docs/diffusion_policy.md) has the commands that train the Diffusion Policy again from the demonstrations.

### Public models

Three public models, trained by us on the same demonstrations and run on the same rows, with the force as an input and without it. These are our own
runs and are listed apart from submissions. Our Diffusion Policy stands first, for comparison; it also reads the past of the episode, and the public
models read the present step.

| Model | Training steps | PG-T2 with force | PG-T2 without | PG-T3 with force | PG-T3 without |
|---|---|---|---|---|---|
| Diffusion Policy (ours) | 100,000 | 0.640 | 0.447 | 0.407 | 0.007 |
| GR00T N1.7 | 20,000 | 0.223 | 0.029 | 0.007 | 0.000 |
| SmolVLA | 20,000 | 0.205 | 0.082 | 0.020 | 0.000 |
| ACT | 100,000 | 0.000 | 0.000 | 0.000 | 0.000 |

Scores are means over 3 seeds; 5 for GR00T N1.7 and SmolVLA on PG-T2. [docs/public_models.md](docs/public_models.md) has the intervals, every pair
with and without force, and the settings. GR00T N1.7 was run with an adapter that is
[not part of this version](docs/finetune_other_models_tofu.md#6-gr00t-n17).

## Train a policy and score it

From an empty machine to a file you can submit, on the task PG-T2. The model is [SmolVLA](https://huggingface.co/lerobot/smolvla_base),
a public vision-language-action model, trained further on our demonstrations with [LeRobot](https://github.com/huggingface/lerobot)
0.7.0. PG-T3 goes the same way; [what changes](#pg-t3) is in a table below.

**1. Install** the training part too (6.4 GB on disk):

```bash
uv sync --frozen --python 3.12 --extra sim --extra records --extra data --extra smolvla
source .venv/bin/activate
python -m spaceai_benchmark.gpu       # the name of your GPU
export SPACEAI_BENCH_COMMIT=$(git rev-parse HEAD)     # the records say which code made them
```

**2. Get the data**: 400 demonstrations of the task (38.9 GB) and the saved starts of the evaluation (0.2 GB).

```bash
python -m spaceai_benchmark.download --list
python -m spaceai_benchmark.download pg-t2-demos frozen-tofu
```

They come from [Official-Space-AI/PhysGraspBench](https://huggingface.co/datasets/Official-Space-AI/PhysGraspBench) on Hugging Face and are
under CC BY 4.0. The command checks the size, the sha256 and the number of rows of what it fetched before it puts it in its place, and never
overwrites a file of yours. `--from FOLDER` takes the sets from a copy you already have, the folder that holds its `index.json`, and says so when
the copy is not of the revision that this version names.

Without a login Hugging Face limits the requests in 5 minutes, and the 1,542 small files of `frozen-tofu` can reach that limit. The command then
prints "Rate limited", waits, and goes on by itself. With a login (`hf auth login`) the limit is higher.

**3. Train.** The demonstrations are a LeRobot dataset, so any policy of LeRobot can be trained on them. The evaluation runs those that read one
observation at a time and predict at most 16 steps, such as SmolVLA and ACT. The first line starts
`lerobot-train` with one thing fixed: the action of the tofu tasks is a single number, the width of the jaws, and on that LeRobot 0.7.0 stops with
an error about sizes. Every option stays the same. SmolVLA calls its cameras by number, hence the renaming.

```bash
python -m spaceai_benchmark.dp.lerobot_train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false --policy.device=cuda \
  --policy.chunk_size=16 --policy.n_action_steps=8 \
  --dataset.repo_id=local/pgt2_demos_touch --dataset.root=data/pgt2_demos_touch \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/smolvla --job_name=smolvla
```

5,000 steps take about 18 minutes on an RTX 5090. It is a short run to see the whole way; train longer for a score. A policy may predict at
most 16 rows of actions at a time; `n_action_steps` is how many of them run before it looks again.

**4. Evaluate** the checkpoint on the 360 frozen rows, 30 side by side on one GPU, in about [70 minutes on an RTX 5090](#what-you-need):

```bash
export SPACEAI_POLICY=outputs/smolvla/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=smolvla
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t2/smolvla/seed-0
```

`--rows pg-t2-train-000` runs one row, for a try; a result takes all rows. `--gpus 0,1` shares the rows between two GPUs, and `--together 10`
runs fewer rows side by side on a GPU with little memory. Started again, the command goes on where it stopped, and runs the rows again that the
computer stopped, for example because the GPU had no memory left. Without `--gpus` it takes the first GPU that `CUDA_VISIBLE_DEVICES` leaves.

**5. Write the results file.** First the model card, which says what the model is and what it learned from; then the file, which scores
the records again and checks everything in it.

```bash
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t2/smolvla/seed-0 --train outputs/smolvla --data data/pgt2_demos_touch \
  --weights lerobot/smolvla_base https://huggingface.co/lerobot/smolvla_base --repo https://github.com/YOU/YOUR-CODE \
  --commit YOUR_COMMIT --hours 0.3 --seeds-trained 1 --out runs/pg-t2/smolvla.json
python -m spaceai_benchmark.aggregate --task PG-T2 --runs runs/pg-t2 --cards runs/pg-t2/smolvla.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t2.json
```

The file holds the score of PG-T1 too, which comes from the same episodes. That of our own models,
[`docs/evidence/tofu_dp_h200_20261229/results_pg-t2.json`](docs/evidence/tofu_dp_h200_20261229/results_pg-t2.json), shows what such a file looks like.
`--repo` and `--commit` name the code you trained with, not this benchmark, and `--hours` is how long the training took. The file says `complete`
for your model and `partial` for itself: it holds no baselines, and that is how a submission looks.

**Is one score better than another?** Give the results files, yours and another's: `python -m spaceai_benchmark.compare A.json B.json`. It lists
the policies by score, holds each against the one above it, start by start, and says whether the two can be told apart. Runs on two types of GPU
stand in two lists and are not compared. It compares the checkpoints that ran; to compare two ways of training, train several seeds of each. For one
run of each on the 50 starts of PG-T3, a difference of 15 starts or more is always enough and one of 5 or fewer never is; in between it depends on
how many starts the two do differently. With several training seeds every run is held against every run, and it takes a little more.

**A policy of your own**, trained with anything, goes into the same slot: `--policy your_module:your_function`.
[docs/your_policy.md](docs/your_policy.md) names what a policy reads and sets, with units.

**Our scripted baselines** need no training and no demonstrations, only the saved starts. [A first score, without
training](#a-first-score-without-training) has the commands for PG-T3; with `--task PG-T2` and an `--out` of its own each runs the 360 rows of
PG-T2 ([docs/tofu_models.md](docs/tofu_models.md)).

### PG-T3

The same five steps. These names change:

| | PG-T2 | PG-T3 |
|---|---|---|
| Demonstrations | 400, 38.9 GB | 360, 120 of each grade, 40.7 GB |
| Set to download | `pg-t2-demos` | `pg-t3-demos` |
| `--dataset.root` in step 3, `--data` in step 5 | `data/pgt2_demos_touch` | `data/pgt3_demos_touch` |
| `--task` in steps 4 and 5 | `PG-T2` | `PG-T3` |
| State columns | 5: jaw width, time, force limit, touch of each jaw | 7: jaw width, time, the three limits, touch of each jaw |
| Action columns | 1: jaw width | 1: jaw width |
| Rows a second | 30 | 30 |
| Frozen rows | 360, set `frozen-tofu` | 210, the same set |

Give each task folders of its own for `--output_dir`, `--runs` and `--out`, such as `runs/pg-t3`, and name the new checkpoint in
`SPACEAI_POLICY` before step 4: otherwise the one of the task before runs.

All images are 320 x 320, one from the front and one from the wrist. Both tasks can also be run without touch, on the `standard` track: train with
`python -m spaceai_benchmark.dp.lerobot_train_standard` on the same demonstrations. It leaves the two touch columns out, and the evaluation sees
from the checkpoint that it reads none.

<!-- How results are submitted: only this section and tests/test_submissions.py say it. -->
## Submit a result

Open a pull request to this repository that adds one folder, `submissions/<model name>/`, with

- the results file of every task you ran, one a task and no other JSON: `results_pg-t2.json` and `results_pg-t3.json` (PG-T1 is in both);
- `README.md`: what the model is, where its code and its weights are, and where the records of the runs can be downloaded, with the names and
  folders the run gave them: the folder `records/`, one `<row>.parquet` a row and `run_manifest.json`, and of every row whose policy failed,
  which has no record, the file `runs/<row>/FAILED`.

The repository's checks read the files: every frozen row of the task has a result, also one whose policy failed, the rates and intervals
follow from the counts, the model card is complete, and the version, the frozen rows, the limits, the way the runs were made and the
scoring are those of this repository. We score the records again before a
result is listed. To run the same checks before you open the pull request, with your folder in its place:

```bash
uv sync --frozen --inexact --python 3.12 --extra dev --extra data
python -m pytest -v tests/test_submissions.py      # names your folder: test_a_submission_is_whole[<model name>]
```

The rules, in full in sections 6, 10 and 12 of [docs/eval_protocol.md](docs/eval_protocol.md):

- A policy decides only from what it is handed in its own episode: not from which row it is, the order of the calls, or another episode.
- Fix the checkpoint before you run the frozen rows, do not choose it by them, and run it once.
- One checkpoint is enough. If you trained with several seeds, report every one you ran.
- Name all weights the training started from. A model that learned from more demonstrations of these tasks than ours, or from other
  data, is welcome too: list the data in the card (`additional_data`), and it is reported apart.
- Run all rows of a task on one type of GPU. Our own results are from the NVIDIA H200. One from another type is as welcome; its file says
  which type it was, because another type rounds differently and a few rows can end another way.

**Commit numbers.** The commits named in our model cards and results files refer to our development repository. What ties a result to the rules, the
rows and the settings it was made with is the evaluation signature in every record and results file
([docs/eval_protocol.md](docs/eval_protocol.md), section 8).

## What you need

Every task needs an NVIDIA GPU: the physics runs on CUDA.

| Step | GPU memory | Time |
|---|---|---|
| Fine-tuning SmolVLA, batch of 8 | 3.5 GB | 2 min for 1,000 steps |
| batch of 16 | 5.0 GB | 2.5 min |
| batch of 32 | 7.8 GB | 3.5 min |
| batch of 64 | 13.4 GB | 7 min |
| PG-T2 with SmolVLA, all 360 rows, 30 side by side | 3.6 GB | 71 min |
| PG-T3 with SmolVLA, all 210 rows, 30 side by side | 3.7 GB | 47 min |

The times are a guide, measured on an NVIDIA RTX 5090 with 32 GB, on Ubuntu 24.04 in WSL2, with an earlier version of the camera images and a
prediction at every step; with `n_action_steps=8`, as in the commands above, the network predicts an eighth as often. An evaluation's time is that
of the whole command. The first run of a task takes a minute more, while its kernels compile.

**On a laptop.** With an NVIDIA GPU of 8 GB you can go the whole way: train with a batch of 8 or 16, then run the frozen rows with the commands as
they are. With 16 GB a batch of 32 fits too, and one of 64 if nothing else uses the card. The times above are those of a desktop GPU.

Without an NVIDIA GPU you can still download and check the data, read and score records, write and check results files, make the report
page of a run, and run the tests:

```bash
uv sync --frozen --python 3.12 --extra dev --extra data
source .venv/bin/activate
python -m pytest -q
```

On disk: 0.7 GB for the simulation alone, 6.4 GB with the training part, and 38.9 GB for the demonstrations of PG-T2 or 40.7 GB for those of PG-T3.

## Where things are

| Path | What |
|---|---|
| `run_benchmark.py` | runs, records and scores a policy on PG-T2 or PG-T3 |
| `src/spaceai_benchmark/runner/` | the episode runner |
| `src/spaceai_benchmark/pgb_*.py` | the scorers |
| `cells/`, `frozen/`, `limits/` | the declared cells, the frozen rows and the force limits |
| `docs/eval_protocol.md` | the evaluation protocol |
| [`docs/finetune_public_model_tofu.md`](docs/finetune_public_model_tofu.md) | SmolVLA on PG-T2 and PG-T3, with and without force input: every command |
| [`docs/finetune_other_models_tofu.md`](docs/finetune_other_models_tofu.md) | the same for ACT and π0.5, and what GR00T N1.7 needs |
| [`docs/force_input_by_model.md`](docs/force_input_by_model.md) | how the force input gets into SmolVLA, π0.5, GR00T N1.7 and ACT, and what happens to it on the way |
| [`docs/public_models.md`](docs/public_models.md) | scores of SmolVLA, GR00T N1.7 and ACT on PG-T2 and PG-T3, with and without force input |
| [`docs/scope.md`](docs/scope.md) | what version 1.0 covers, and how to read and compare its scores |
| `docs/layout.md` | the files, a line each |
| [`docs/reproduce_ko.md`](docs/reproduce_ko.md) | a guide in Korean: PG-T2 from training to a results file |

## Development

```bash
uv sync --frozen --python 3.12 --extra dev --extra sim
source .venv/bin/activate
python -m pytest
```

What changed between versions is in [CHANGELOG.md](CHANGELOG.md).

See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).

## Cite

If you use the benchmark, please cite it. This DOI stands for all versions and leads to the newest one:
[10.5281/zenodo.25866553](https://doi.org/10.5281/zenodo.25866553).

```bibtex
@software{physgraspbench,
  author    = {{SpaceAI}},
  title     = {PhysGraspBench},
  year      = {2027},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25866553},
  url       = {https://github.com/Official-Space-AI/PhysGraspBench}
}
```

## Team

PhysGraspBench is made and maintained by [SpaceAI](https://www.spaceai.co.kr/). To reach us, write to official@spaceai.co.kr.

## Licence

The source code is licensed under the [Apache License 2.0](LICENSE), the data repository under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), but for the shape of the RJ45 connector, which is under the Apache License 2.0.
Bundled third-party assets carry their own notices, listed in [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and in
the asset manifests.
