# Fine-tune a public model on the tofu tasks, with and without force input: SmolVLA on PG-T2 and PG-T3

For a team that takes the public pretrained model [SmolVLA](https://huggingface.co/lerobot/smolvla_base), trains it on our
demonstrations of PG-T2 (within a force limit) or PG-T3 (touch first), once with the force input and once without it, runs the frozen
rows and hands in results files.

**Force input** here means the two touch columns, the reading of each jaw in newtons. A force sensor in each jaw of a real gripper can measure
it too. It is not the true force of the simulation, by which the rows are judged: a model of a sensor adds noise of 0.05 N, rounds to steps of
0.08 N and gives the reading one policy step late, the same in the demonstrations and in the evaluation. The force *limits* are another input: a
model without force input still gets them.

**A model without force input needs no change of the code**, on either task. Another training command leaves the two columns out, and the
evaluation sees from the checkpoint that they are missing. [Section 6](#6-without-force-input) names the places.

## 1. About the commands

`tests/test_finetune_tofu_guide.py` holds every command and option of ours and the state columns below against the code, and
`tests/test_finetune_commands_parse.py` gives the training commands to the option parser of LeRobot 0.7.0. The commands train for 5,000 steps, to see
the whole way. Our own scores of SmolVLA on both tasks, from trainings of 20,000 steps of batch 64, are in [public_models.md](public_models.md).
[What you need](../README.md#what-you-need) has times and GPU memory.

## 2. What differs with and without force input

The data, the length of the training, the seed, the frozen rows and the limits file are the same for both. These differ, here for PG-T2; for PG-T3 write
`pg-t3` for `pg-t2`:

| What | With force input | Without force input |
|---|---|---|
| Training program | `spaceai_benchmark.dp.lerobot_train` | `spaceai_benchmark.dp.lerobot_train_standard` |
| `--output_dir` | `outputs/pg-t2/smolvla-touch` | `outputs/pg-t2/smolvla-no-touch` |
| `--job_name` | `pg-t2-smolvla-touch` | `pg-t2-smolvla-no-touch` |
| `SPACEAI_POLICY` | `outputs/pg-t2/smolvla-touch/checkpoints/last/pretrained_model` | `outputs/pg-t2/smolvla-no-touch/checkpoints/last/pretrained_model` |
| `SPACEAI_POLICY_NAME` | `smolvla-touch` | `smolvla-no-touch` |
| `--out` of `run_benchmark.py` | `runs/pg-t2/smolvla-touch/seed-0` | `runs/pg-t2/smolvla-no-touch/seed-0` |
| Track in the records and the card | `touch` | `standard` |

All other options are the same, letter for letter. The track is not an option of `run_benchmark.py`: the code sets it from the number of
state columns the checkpoint was trained on. The two names are our choice; the name of a model must be the name of its folders.

**The state columns** of `observation.state`, in their order (`state_names` in `src/spaceai_benchmark/dp/frames.py`):

| Task | Force input | Count | Columns |
|---|---|---|---|
| PG-T2 | with | 5 | `jaw_width_m`, `sim_time_s`, `limit_n`, `touch_L_n`, `touch_R_n` |
| PG-T2 | without | 3 | `jaw_width_m`, `sim_time_s`, `limit_n` |
| PG-T3 | with | 7 | `jaw_width_m`, `sim_time_s`, `limit_1_n`, `limit_2_n`, `limit_3_n`, `touch_L_n`, `touch_R_n` |
| PG-T3 | without | 5 | `jaw_width_m`, `sim_time_s`, `limit_1_n`, `limit_2_n`, `limit_3_n` |

Names that end in `_m` are in meters, in `_s` in seconds, in `_n` in newtons. The action of all four is one number, `jaw_width_cmd_m`, and
all four see both cameras. [your_policy.md](your_policy.md) says what each input is.

**Two of the four have 5 columns**, and these mean different things: those of a PG-T2 checkpoint with force input and those of a PG-T3 checkpoint
without it. Always run the `export` line of a model right before its evaluation, so that a checkpoint runs on its own task.

## 3. Install, once for both tasks

Run everything on this page from the root of the repository, in one shell. A new shell needs `source` and the `export` line again.

```bash
git clone https://github.com/Official-Space-AI/PhysGraspBench.git
cd PhysGraspBench
uv sync --frozen --python 3.12 --extra sim --extra records --extra data --extra smolvla
source .venv/bin/activate
python -m spaceai_benchmark.gpu
export SPACEAI_BENCH_COMMIT=$(git rev-parse HEAD)
```

**About the training commands below.** Their values are those of the [README](../README.md#train-a-policy-and-score-it), step 3; for a score train
longer. Choose the number of steps before you see a result, the
same for both models: the checkpoint may not be chosen by the frozen rows
([eval_protocol.md](eval_protocol.md#10-statistics-intervals-and-how-task-scores-combine), section 10). Do not start `lerobot-train` itself: LeRobot
0.7.0 stops on an action of one number, and both programs below are that program with the fix. Write down how long each training took, because
step 5 asks for it.

**Download, train and evaluate with one checkout.** The download command gets the demonstrations with the images that its own checkout draws in the
evaluation. If `data/` already holds another set of that name, the command installs nothing and says so: move it away first.

## 4. PG-T2, step by step

**PG-T2 step 1. Get the data**. 400 demonstrations and the start states of the frozen rows. The same set serves both models.

```bash
python -m spaceai_benchmark.download pg-t2-demos frozen-tofu
```

**PG-T2 step 2. Convert to LeRobot format**: nothing to run. `data/pgt2_demos_touch/` is a LeRobot dataset already, with 320 x 320 images and every
state column. Only runs you made yourself need converting ([section 7](#7-from-demonstration-runs-of-your-own)).

**PG-T2 step 3. Train**.

```bash
# with force input
python -m spaceai_benchmark.dp.lerobot_train --policy.path=lerobot/smolvla_base \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --dataset.repo_id=local/pgt2_demos_touch --dataset.root=data/pgt2_demos_touch \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t2/smolvla-touch --job_name=pg-t2-smolvla-touch
# without force input
python -m spaceai_benchmark.dp.lerobot_train_standard --policy.path=lerobot/smolvla_base \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --dataset.repo_id=local/pgt2_demos_touch --dataset.root=data/pgt2_demos_touch \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t2/smolvla-no-touch --job_name=pg-t2-smolvla-no-touch
```

**PG-T2 step 4. Evaluate**. For each model one row first, into another folder, then all 360 rows once.

```bash
# with force input
export SPACEAI_POLICY=outputs/pg-t2/smolvla-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=smolvla-touch
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t2-train-000 --out runs/try/pg-t2-smolvla-touch
grep track runs/try/pg-t2-smolvla-touch/records/run_manifest.json
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t2/smolvla-touch/seed-0
# without force input
export SPACEAI_POLICY=outputs/pg-t2/smolvla-no-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=smolvla-no-touch
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t2-train-000 --out runs/try/pg-t2-smolvla-no-touch
grep track runs/try/pg-t2-smolvla-no-touch/records/run_manifest.json
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t2/smolvla-no-touch/seed-0
```

`grep` must show `touch` for the first model and `standard` for the second. Look at it, and at whether the command said that the policy
itself failed, before you spend the full run.

**PG-T2 step 5. Card and results file**. Put your own values for `--repo`, `--commit`, `--hours` and
`--seeds-trained`; `--commit` is that of your training code, not of this repository.

```bash
# with force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t2/smolvla-touch/seed-0 --train outputs/pg-t2/smolvla-touch \
  --data data/pgt2_demos_touch --weights lerobot/smolvla_base https://huggingface.co/lerobot/smolvla_base \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t2/smolvla-touch.json
python -m spaceai_benchmark.aggregate --task PG-T2 --runs runs/pg-t2 --cards runs/pg-t2/smolvla-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t2_smolvla-touch.json
# without force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t2/smolvla-no-touch/seed-0 --train outputs/pg-t2/smolvla-no-touch \
  --data data/pgt2_demos_touch --weights lerobot/smolvla_base https://huggingface.co/lerobot/smolvla_base \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t2/smolvla-no-touch.json
python -m spaceai_benchmark.aggregate --task PG-T2 --runs runs/pg-t2 --cards runs/pg-t2/smolvla-no-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t2_smolvla-no-touch.json
# both, side by side
python -m spaceai_benchmark.compare runs/results_pg-t2_smolvla-touch.json runs/results_pg-t2_smolvla-no-touch.json
```

**PG-T2 step 6. Check the submission**. Each model has a folder of its own, named as in its card. Write a `README.md`
into each first; the README of the repository says [what belongs in it](../README.md#submit-a-result).

```bash
# with force input
mkdir -p submissions/smolvla-touch
cp runs/results_pg-t2_smolvla-touch.json submissions/smolvla-touch/results_pg-t2.json
# without force input
mkdir -p submissions/smolvla-no-touch
cp runs/results_pg-t2_smolvla-no-touch.json submissions/smolvla-no-touch/results_pg-t2.json
# the check, for every folder in submissions/
uv sync --frozen --inexact --python 3.12 --extra dev --extra data
python -m pytest -q tests/test_submissions.py
```

## 5. PG-T3, step by step

**PG-T3 step 1. Get the data**. 360 demonstrations and the start states of the frozen rows. The same set serves both models.

```bash
python -m spaceai_benchmark.download pg-t3-demos frozen-tofu
```

**PG-T3 step 2. Convert to LeRobot format**: nothing to run. `data/pgt3_demos_touch/` is a LeRobot dataset already, with 320 x 320 images and every
state column. Only runs you made yourself need converting ([section 7](#7-from-demonstration-runs-of-your-own)).

**PG-T3 step 3. Train**.

```bash
# with force input
python -m spaceai_benchmark.dp.lerobot_train --policy.path=lerobot/smolvla_base \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --dataset.repo_id=local/pgt3_demos_touch --dataset.root=data/pgt3_demos_touch \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t3/smolvla-touch --job_name=pg-t3-smolvla-touch
# without force input
python -m spaceai_benchmark.dp.lerobot_train_standard --policy.path=lerobot/smolvla_base \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --dataset.repo_id=local/pgt3_demos_touch --dataset.root=data/pgt3_demos_touch \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t3/smolvla-no-touch --job_name=pg-t3-smolvla-no-touch
```

**PG-T3 step 4. Evaluate**. For each model one row first, into another folder, then all 210 rows once.

```bash
# with force input
export SPACEAI_POLICY=outputs/pg-t3/smolvla-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=smolvla-touch
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t3-train-000-g1 --out runs/try/pg-t3-smolvla-touch
grep track runs/try/pg-t3-smolvla-touch/records/run_manifest.json
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t3/smolvla-touch/seed-0
# without force input
export SPACEAI_POLICY=outputs/pg-t3/smolvla-no-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=smolvla-no-touch
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t3-train-000-g1 --out runs/try/pg-t3-smolvla-no-touch
grep track runs/try/pg-t3-smolvla-no-touch/records/run_manifest.json
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t3/smolvla-no-touch/seed-0
```

`grep` must show `touch` for the first model and `standard` for the second. Look at it, and at whether the command said that the policy
itself failed, before you spend the full run.

**PG-T3 step 5. Card and results file**. Put your own values for `--repo`, `--commit`, `--hours` and
`--seeds-trained`; `--commit` is that of your training code, not of this repository.

```bash
# with force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t3/smolvla-touch/seed-0 --train outputs/pg-t3/smolvla-touch \
  --data data/pgt3_demos_touch --weights lerobot/smolvla_base https://huggingface.co/lerobot/smolvla_base \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t3/smolvla-touch.json
python -m spaceai_benchmark.aggregate --task PG-T3 --runs runs/pg-t3 --cards runs/pg-t3/smolvla-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t3_smolvla-touch.json
# without force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t3/smolvla-no-touch/seed-0 --train outputs/pg-t3/smolvla-no-touch \
  --data data/pgt3_demos_touch --weights lerobot/smolvla_base https://huggingface.co/lerobot/smolvla_base \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t3/smolvla-no-touch.json
python -m spaceai_benchmark.aggregate --task PG-T3 --runs runs/pg-t3 --cards runs/pg-t3/smolvla-no-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t3_smolvla-no-touch.json
# both, side by side
python -m spaceai_benchmark.compare runs/results_pg-t3_smolvla-touch.json runs/results_pg-t3_smolvla-no-touch.json
```

**PG-T3 step 6. Check the submission**. Each model has a folder of its own, named as in its card. Write a `README.md`
into each first; the README of the repository says [what belongs in it](../README.md#submit-a-result).

```bash
# with force input
mkdir -p submissions/smolvla-touch
cp runs/results_pg-t3_smolvla-touch.json submissions/smolvla-touch/results_pg-t3.json
# without force input
mkdir -p submissions/smolvla-no-touch
cp runs/results_pg-t3_smolvla-no-touch.json submissions/smolvla-no-touch/results_pg-t3.json
# the check, for every folder in submissions/
uv sync --frozen --inexact --python 3.12 --extra dev --extra data
python -m pytest -q tests/test_submissions.py
```

## 6. Without force input

There is no change to make. Where each step takes care of it, from the data to the results file:

| Step | Where | What it does |
|---|---|---|
| Convert | `dp/convert.py`, `features` and `write_sets` | with `--inputs vision` writes a dataset without the two touch columns |
| Train | `dp/lerobot_train_standard.py`, `drop_touch` and `preprocess_dataset_batch` | takes both columns off the description, the statistics and every batch of a dataset that has them |
| Evaluate | `lerobot_model.py`, `state_size` | reads the number of columns from the statistics saved with the checkpoint |
| Evaluate | `runner/lerobot_policy.py`, `LeRobotPolicy` | takes a checkpoint with or without the two columns, and declares touch only for one that has them |
| Evaluate | `outside.py`, `OutsidePolicy` | hands no touch to a policy that does not declare it, and writes the track into the run manifest |
| Card | `lerobot_card.py`, `ran` | takes the track and `touch` from the run manifest |

- **What a difference means.** A run of each compares two checkpoints of one training seed. `spaceai_benchmark.compare` says whether these two
  can be told apart, not whether force input helps in general. For that, train more seeds of both and report every one.

## 7. From demonstration runs of your own

Only for a team that makes the demonstrations again; the downloaded sets are the ones to use for a submission. It needs a GPU, an ffmpeg with
`libsvtav1` and LeRobot. A model trained on more or other demonstrations than the released ones is reported apart
([eval_protocol.md](eval_protocol.md#3-objects-training-and-held-out), section 3), and `spaceai_benchmark.lerobot_card` always writes an empty
`additional_data`: list them there by hand.

**Make the runs.** The last argument of the first script is the GPU; those of the second are the first and the last seed. The first
script writes `kept.json` itself, the second does not.

```bash
# PG-T2
CAMERAS=1 tools/b6_demos.sh frozen/cards/tofu_g3.toml src/spaceai_benchmark/data/meshes/tofu_piece.npz \
  limits/limits_20261224_press.json demos/pg-t2 0
# PG-T3
tools/t3_demos.sh frozen/cards src/spaceai_benchmark/data/meshes/tofu_piece.npz \
  limits/limits_20261224_press.json demos/pg-t3 5000 9999
python -m spaceai_benchmark.runner.demos demos/pg-t3/runs/demo-* --task PG-T3 --kept demos/pg-t3/kept.json
```

**Convert them to LeRobot format.** `--size 320` keeps the images as the evaluation shows them; without it they are made 96 x 96, for our
Diffusion Policy. `data/own` keeps the PG-T3 set apart from the downloaded one, which has the same name.

```bash
# PG-T2: data/own/pgt2_b6_touch and data/own/pgt2_b6_vision
python -m spaceai_benchmark.dp.convert --kept demos/pg-t2/kept.json --runs demos/pg-t2/runs --out data/own --size 320 --inputs touch,vision
# PG-T3: data/own/pgt3_demos_touch and data/own/pgt3_demos_vision
python -m spaceai_benchmark.dp.convert --kept demos/pg-t3/kept.json --runs demos/pg-t3/runs --out data/own --size 320 --inputs touch,vision
```

In steps 3 and 5 give the new folder to `--dataset.root` and `--data`. There are two ways to a model without force input, for the same
columns:

| Dataset | Training program without force input |
|---|---|
| `..._touch` | `spaceai_benchmark.dp.lerobot_train_standard`, as in step 3 |
| `..._vision` | `spaceai_benchmark.dp.lerobot_train`; the other program stops, because there is no touch to take off |

`--source` of the same command takes a downloaded set, but only to make its images 96 x 96. SmolVLA does not need that.

## 8. Where it stops

| Step | What you see | From | What to do |
|---|---|---|---|
| 2 | `refusing to overwrite` | `dp/convert.py` | a dataset or a leftover `.partial` of that name is there: another `--out` |
| 3 | an error about sizes | LeRobot | `lerobot-train` was started itself: use the program of step 3 |
| 3 | `has no touch_L_n, touch_R_n` | `dp/lerobot_train_standard.py` | the dataset is a `..._vision` one: train with `spaceai_benchmark.dp.lerobot_train` |
| 4 | `get the frozen set with python -m spaceai_benchmark.download frozen-tofu` | `run_benchmark.py` | do that |
| 4 | `holds no LeRobot checkpoint (config.json)` | `lerobot_model.py` | `SPACEAI_POLICY` must be the folder `pretrained_model` |
| 4 | `state columns;` and two numbers | `runner/lerobot_policy.py` | the checkpoint is of another task. Not every mix-up is seen, see section 2 |
| 4 | `belongs to another evaluation: other` | `run_benchmark.py` | the folder was first used with another `task`, `policy`, `commit`, `frozen_set_sha256`, `limits_sha256`, `mesh_sha256` or `checkpoint_sha256` (the error says which). The model name is not one of them. Give a new `--out` |
| 4 | `the policy itself failed in` | `run_benchmark.py` | read the row's log in `logs/`, in the folder of `--out`. These rows count as failures and do not run again |
| 5 | `ran other weights than the training's last checkpoint` | `lerobot_card.py` | `--train` and `--runs` are of two models, or not `last` was evaluated |
| 5 | `code.repo is still the README's example` | `results.py` | give your own `--repo` |
| 5 | `Rows without a result, and a submission has one of every row:` | `aggregate.py` | run step 4 again with the same `--out`: it goes on with what is left |
| 6 | `the folder is called` | `tests/test_submissions.py` | the folder in `submissions/` must have the name in the card |

**One thing brings no message.** SmolVLA reads at most 48 tokens of an instruction (`tokenizer_max_length` in LeRobot 0.7.0), and its tokenizer cuts
from the left. PG-T3's longer instruction loses its first 18 tokens; the sentences about the force stay. It is cut alike in training and in
evaluation, with and without force input. The limits are state columns and do arrive.
