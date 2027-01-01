# Fine-tune ACT and π0.5 on the tofu tasks, with and without force input

For a team that trains [ACT](https://github.com/huggingface/lerobot) or [π0.5](https://huggingface.co/lerobot/pi05_base) on our
demonstrations of PG-T2 (within a force limit) or PG-T3 (touch first), once with the force input and once without it, and runs the frozen
rows. It goes beside [finetune_public_model_tofu.md](finetune_public_model_tofu.md), the same page for SmolVLA: the data, the two training
programs, the frozen rows, the limits file, the card and the check of a submission are those of that page, and so is what **force input**
means. This page gives the commands that differ.

| Model | LeRobot 0.7.0 policy | Starts from | Commands here |
|---|---|---|---|
| ACT | `act` | no pretrained policy; its image backbone starts from torchvision's `ResNet18_Weights.IMAGENET1K_V1`, the default of `pretrained_backbone_weights` | yes |
| π0.5 | `pi05` | `lerobot/pi05_base` | yes |
| GR00T N1.7 | `groot` | `nvidia/GR00T-N1.7-3B` | no: it needs an adapter, [section 6](#6-gr00t-n17) |

## 1. About the commands

`tests/test_finetune_other_models_tofu.py` gives every training command of this page to the option parser of LeRobot 0.7.0 and holds the evaluation,
card and results commands against our programs. The commands train for 5,000 steps, to see the whole way. Our own scores of ACT on both tasks, from
trainings of 100,000 steps of batch 8, are in [public_models.md](public_models.md).

## 2. What is the same for every model, and what is not

**The same as for SmolVLA**: `--batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0`, the dataset, and a prediction of 16
steps of which 8 are run (`--policy.chunk_size=16 --policy.n_action_steps=8`). The benchmark takes no prediction longer than 16 steps
(`CHUNK_PREDICT_MAX` in `src/spaceai_benchmark/protocol.py`, checked by `chunk_problem` in `src/spaceai_benchmark/runner/manifest.py` for the
run manifest and the card). The LeRobot 0.7.0 defaults are longer: 100 steps for ACT, 50 for π0.5, 40 for GR00T N1.7. So both options
must stay. Choose the number of steps before you see a result, the same for every model, as the SmolVLA page says.

**Not as for SmolVLA**:

- `--policy.type=act` and `--policy.type=pi05` in place of `--policy.path=...`. The policy then takes the names of its inputs from the
  dataset, `observation.images.front`, `observation.images.wrist` and `observation.state`, which are the names the evaluation gives
  (`IMAGE_KEYS` and `STATE_KEY` in `src/spaceai_benchmark/dp/policy.py`). So there is no `--rename_map`. For ACT LeRobot 0.7.0 refuses
  one: `rename_map` requires a pretrained policy checkpoint (`TrainPipelineConfig.validate` in `lerobot/configs/train.py`).
- π0.5 loads its weights from `--policy.pretrained_path=lerobot/pi05_base`.
- π0.5 is trained with `--policy.dtype=bfloat16 --policy.gradient_checkpointing=true`, to need less GPU memory. If it still does not fit, lower
  `--batch_size`, for both π0.5 models alike; the card states it.

**With and without force input**, for each model, as on the SmolVLA page: the training program, the folder and the name.

| What | With force input | Without force input |
|---|---|---|
| Training program | `spaceai_benchmark.dp.lerobot_train` | `spaceai_benchmark.dp.lerobot_train_standard` |
| Model name, `--job_name` and folders | `act-touch`, `pi05-touch` | `act-no-touch`, `pi05-no-touch` |
| Track in the records and the card | `touch` | `standard` |

The state columns of each task with and without force input are in
[section 2 of the SmolVLA page](finetune_public_model_tofu.md#2-what-differs-with-and-without-force-input). The same warning holds: a PG-T3
checkpoint without force input and a PG-T2 checkpoint with it both have 5 columns, so run the `export` line of a model right before its
evaluation.

## 3. Install, once for both tasks

The install of the [SmolVLA page](finetune_public_model_tofu.md#3-install-once-for-both-tasks) brings LeRobot 0.7.0 with ACT. π0.5
needs the `pi` extra of LeRobot as well, which the `pyproject.toml` of this repository does not name:

```bash
git clone https://github.com/Official-Space-AI/PhysGraspBench.git
cd PhysGraspBench
uv sync --frozen --python 3.12 --extra sim --extra records --extra data --extra smolvla
source .venv/bin/activate
uv pip install "lerobot[pi]==0.7.0"
python -m spaceai_benchmark.gpu
export SPACEAI_BENCH_COMMIT=$(git rev-parse HEAD)
```

π0.5 reads its instruction with the tokenizer `google/paligemma-3b-pt-224` (`text_tokenizer_name` in LeRobot 0.7.0). That repository on the
Hugging Face Hub asks you to accept its licence and to log in (`hf auth login`) before it gives the files.

## 4. PG-T2, step by step

**PG-T2 steps 1 and 2. Data**: those of the SmolVLA page, [section 4](finetune_public_model_tofu.md#4-pg-t2-step-by-step). `data/pgt2_demos_touch/` serves all four models of this section.

**PG-T2 step 3, ACT. Train**.

```bash
# with force input
python -m spaceai_benchmark.dp.lerobot_train --policy.type=act \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --dataset.repo_id=local/pgt2_demos_touch --dataset.root=data/pgt2_demos_touch \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t2/act-touch --job_name=pg-t2-act-touch
# without force input
python -m spaceai_benchmark.dp.lerobot_train_standard --policy.type=act \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --dataset.repo_id=local/pgt2_demos_touch --dataset.root=data/pgt2_demos_touch \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t2/act-no-touch --job_name=pg-t2-act-no-touch
```

**PG-T2 step 3, π0.5. Train**.

```bash
# with force input
python -m spaceai_benchmark.dp.lerobot_train --policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \
  --dataset.repo_id=local/pgt2_demos_touch --dataset.root=data/pgt2_demos_touch \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t2/pi05-touch --job_name=pg-t2-pi05-touch
# without force input
python -m spaceai_benchmark.dp.lerobot_train_standard --policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \
  --dataset.repo_id=local/pgt2_demos_touch --dataset.root=data/pgt2_demos_touch \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t2/pi05-no-touch --job_name=pg-t2-pi05-no-touch
```

**PG-T2 step 4, ACT. Evaluate**. For each model one row first, into another folder, then all rows once.

```bash
# with force input
export SPACEAI_POLICY=outputs/pg-t2/act-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=act-touch
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t2-train-000 --out runs/try/pg-t2-act-touch
grep track runs/try/pg-t2-act-touch/records/run_manifest.json
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t2/act-touch/seed-0
# without force input
export SPACEAI_POLICY=outputs/pg-t2/act-no-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=act-no-touch
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t2-train-000 --out runs/try/pg-t2-act-no-touch
grep track runs/try/pg-t2-act-no-touch/records/run_manifest.json
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t2/act-no-touch/seed-0
```

**PG-T2 step 4, π0.5. Evaluate**. For each model one row first, into another folder, then all rows once.

```bash
# with force input
export SPACEAI_POLICY=outputs/pg-t2/pi05-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=pi05-touch
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t2-train-000 --out runs/try/pg-t2-pi05-touch
grep track runs/try/pg-t2-pi05-touch/records/run_manifest.json
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t2/pi05-touch/seed-0
# without force input
export SPACEAI_POLICY=outputs/pg-t2/pi05-no-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=pi05-no-touch
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t2-train-000 --out runs/try/pg-t2-pi05-no-touch
grep track runs/try/pg-t2-pi05-no-touch/records/run_manifest.json
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t2/pi05-no-touch/seed-0
```

`grep` must show `touch` for a `...-touch` model and `standard` for a `...-no-touch` one. Look at it, and at whether the command said that the policy itself failed, before you spend the full run.

**PG-T2 step 5, ACT. Card and results file**. Put your own values for `--repo`, `--commit`, `--hours` and `--seeds-trained`; `--commit` is that of your training code, not of this repository.

```bash
# with force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t2/act-touch/seed-0 --train outputs/pg-t2/act-touch \
  --data data/pgt2_demos_touch --weights ResNet18_Weights.IMAGENET1K_V1 https://download.pytorch.org/models/resnet18-f37072fd.pth \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t2/act-touch.json
python -m spaceai_benchmark.aggregate --task PG-T2 --runs runs/pg-t2 --cards runs/pg-t2/act-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t2_act-touch.json
# without force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t2/act-no-touch/seed-0 --train outputs/pg-t2/act-no-touch \
  --data data/pgt2_demos_touch --weights ResNet18_Weights.IMAGENET1K_V1 https://download.pytorch.org/models/resnet18-f37072fd.pth \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t2/act-no-touch.json
python -m spaceai_benchmark.aggregate --task PG-T2 --runs runs/pg-t2 --cards runs/pg-t2/act-no-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t2_act-no-touch.json
# both, side by side
python -m spaceai_benchmark.compare runs/results_pg-t2_act-touch.json runs/results_pg-t2_act-no-touch.json
```

**PG-T2 step 5, π0.5. Card and results file**. Put your own values for `--repo`, `--commit`, `--hours` and `--seeds-trained`; `--commit` is that of your training code, not of this repository.

```bash
# with force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t2/pi05-touch/seed-0 --train outputs/pg-t2/pi05-touch \
  --data data/pgt2_demos_touch --weights lerobot/pi05_base https://huggingface.co/lerobot/pi05_base \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t2/pi05-touch.json
python -m spaceai_benchmark.aggregate --task PG-T2 --runs runs/pg-t2 --cards runs/pg-t2/pi05-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t2_pi05-touch.json
# without force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t2/pi05-no-touch/seed-0 --train outputs/pg-t2/pi05-no-touch \
  --data data/pgt2_demos_touch --weights lerobot/pi05_base https://huggingface.co/lerobot/pi05_base \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t2/pi05-no-touch.json
python -m spaceai_benchmark.aggregate --task PG-T2 --runs runs/pg-t2 --cards runs/pg-t2/pi05-no-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t2_pi05-no-touch.json
# both, side by side
python -m spaceai_benchmark.compare runs/results_pg-t2_pi05-touch.json runs/results_pg-t2_pi05-no-touch.json
```

**PG-T2 step 6. Check the submission**: as on the SmolVLA page, in a folder named as the card, such as `submissions/act-touch/results_pg-t2.json`.

## 5. PG-T3, step by step

**PG-T3 steps 1 and 2. Data**: those of the SmolVLA page, [section 5](finetune_public_model_tofu.md#5-pg-t3-step-by-step). `data/pgt3_demos_touch/` serves all four models of this section.

**PG-T3 step 3, ACT. Train**.

```bash
# with force input
python -m spaceai_benchmark.dp.lerobot_train --policy.type=act \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --dataset.repo_id=local/pgt3_demos_touch --dataset.root=data/pgt3_demos_touch \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t3/act-touch --job_name=pg-t3-act-touch
# without force input
python -m spaceai_benchmark.dp.lerobot_train_standard --policy.type=act \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --dataset.repo_id=local/pgt3_demos_touch --dataset.root=data/pgt3_demos_touch \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t3/act-no-touch --job_name=pg-t3-act-no-touch
```

**PG-T3 step 3, π0.5. Train**.

```bash
# with force input
python -m spaceai_benchmark.dp.lerobot_train --policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \
  --dataset.repo_id=local/pgt3_demos_touch --dataset.root=data/pgt3_demos_touch \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t3/pi05-touch --job_name=pg-t3-pi05-touch
# without force input
python -m spaceai_benchmark.dp.lerobot_train_standard --policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base \
  --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=8 \
  --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \
  --dataset.repo_id=local/pgt3_demos_touch --dataset.root=data/pgt3_demos_touch \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/pg-t3/pi05-no-touch --job_name=pg-t3-pi05-no-touch
```

**PG-T3 step 4, ACT. Evaluate**. For each model one row first, into another folder, then all rows once.

```bash
# with force input
export SPACEAI_POLICY=outputs/pg-t3/act-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=act-touch
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t3-train-000-g1 --out runs/try/pg-t3-act-touch
grep track runs/try/pg-t3-act-touch/records/run_manifest.json
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t3/act-touch/seed-0
# without force input
export SPACEAI_POLICY=outputs/pg-t3/act-no-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=act-no-touch
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t3-train-000-g1 --out runs/try/pg-t3-act-no-touch
grep track runs/try/pg-t3-act-no-touch/records/run_manifest.json
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t3/act-no-touch/seed-0
```

**PG-T3 step 4, π0.5. Evaluate**. For each model one row first, into another folder, then all rows once.

```bash
# with force input
export SPACEAI_POLICY=outputs/pg-t3/pi05-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=pi05-touch
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t3-train-000-g1 --out runs/try/pg-t3-pi05-touch
grep track runs/try/pg-t3-pi05-touch/records/run_manifest.json
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t3/pi05-touch/seed-0
# without force input
export SPACEAI_POLICY=outputs/pg-t3/pi05-no-touch/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=pi05-no-touch
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --rows pg-t3-train-000-g1 --out runs/try/pg-t3-pi05-no-touch
grep track runs/try/pg-t3-pi05-no-touch/records/run_manifest.json
python run_benchmark.py --task PG-T3 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t3/pi05-no-touch/seed-0
```

`grep` must show `touch` for a `...-touch` model and `standard` for a `...-no-touch` one. Look at it, and at whether the command said that the policy itself failed, before you spend the full run.

**PG-T3 step 5, ACT. Card and results file**. Put your own values for `--repo`, `--commit`, `--hours` and `--seeds-trained`; `--commit` is that of your training code, not of this repository.

```bash
# with force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t3/act-touch/seed-0 --train outputs/pg-t3/act-touch \
  --data data/pgt3_demos_touch --weights ResNet18_Weights.IMAGENET1K_V1 https://download.pytorch.org/models/resnet18-f37072fd.pth \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t3/act-touch.json
python -m spaceai_benchmark.aggregate --task PG-T3 --runs runs/pg-t3 --cards runs/pg-t3/act-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t3_act-touch.json
# without force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t3/act-no-touch/seed-0 --train outputs/pg-t3/act-no-touch \
  --data data/pgt3_demos_touch --weights ResNet18_Weights.IMAGENET1K_V1 https://download.pytorch.org/models/resnet18-f37072fd.pth \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t3/act-no-touch.json
python -m spaceai_benchmark.aggregate --task PG-T3 --runs runs/pg-t3 --cards runs/pg-t3/act-no-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t3_act-no-touch.json
# both, side by side
python -m spaceai_benchmark.compare runs/results_pg-t3_act-touch.json runs/results_pg-t3_act-no-touch.json
```

**PG-T3 step 5, π0.5. Card and results file**. Put your own values for `--repo`, `--commit`, `--hours` and `--seeds-trained`; `--commit` is that of your training code, not of this repository.

```bash
# with force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t3/pi05-touch/seed-0 --train outputs/pg-t3/pi05-touch \
  --data data/pgt3_demos_touch --weights lerobot/pi05_base https://huggingface.co/lerobot/pi05_base \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t3/pi05-touch.json
python -m spaceai_benchmark.aggregate --task PG-T3 --runs runs/pg-t3 --cards runs/pg-t3/pi05-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t3_pi05-touch.json
# without force input
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t3/pi05-no-touch/seed-0 --train outputs/pg-t3/pi05-no-touch \
  --data data/pgt3_demos_touch --weights lerobot/pi05_base https://huggingface.co/lerobot/pi05_base \
  --repo https://github.com/YOU/YOUR-CODE --commit YOUR_COMMIT --hours YOUR_HOURS --seeds-trained 1 --out runs/pg-t3/pi05-no-touch.json
python -m spaceai_benchmark.aggregate --task PG-T3 --runs runs/pg-t3 --cards runs/pg-t3/pi05-no-touch.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t3_pi05-no-touch.json
# both, side by side
python -m spaceai_benchmark.compare runs/results_pg-t3_pi05-touch.json runs/results_pg-t3_pi05-no-touch.json
```

**PG-T3 step 6. Check the submission**: as on the SmolVLA page, in a folder named as the card, such as `submissions/act-touch/results_pg-t3.json`.

## 6. GR00T N1.7

The evaluation of version 1.0.0 does not run GR00T N1.7. Our runs in [public_models.md](public_models.md) used an adapter that is not part of
this version. An adapter of your own has to bring together these two lengths:

| What | Where | What it says |
|---|---|---|
| Which GR00T | `lerobot/policies/groot/configuration_groot.py`, `normalize_groot_model_version` | LeRobot 0.7.0 has the policy `groot` for GR00T N1.7, base model `nvidia/GR00T-N1.7-3B` |
| Its own prediction length | `lerobot/policies/groot/groot_n1_7.py`, `GR00T_N1_7_DEFAULTS` | `action_horizon` 40; `GrootConfig` predicts and runs 40 by default |
| How it predicts | `lerobot/policies/groot/groot_n1_7.py`, `GR00TN17ActionHead.get_action_with_features` | starts from the noise it is given, and cuts each step of the denoising to its last 40 positions |
| The benchmark's limit | `src/spaceai_benchmark/protocol.py`, `CHUNK_PREDICT_MAX` | 16 at most, so `--policy.chunk_size` is 16 at most |
| The noise the slot gives | `src/spaceai_benchmark/lerobot_model.py`, `Model` | to every policy whose `predict_action_chunk` takes `noise` and whose config has `max_action_dim`: `chunk_size` steps of `max_action_dim` numbers, so 16 for GR00T |

Given noise of 16 steps, the action head of the model stops with
`RuntimeError: The size of tensor a (17) must match the size of tensor b (16) at non-singleton dimension 1`.
With `--policy.chunk_size=40` the noise fits, but a prediction of 40 steps is longer than the benchmark takes, and the card is refused with
`chunk must satisfy 1 <= execute <= predict <= 16`.

The noise goes from the policy to the action head unchanged: `GrootPolicy.predict_action_chunk` (`modeling_groot.py`) calls
`self._groot_model.get_action` with `noise=noise`, `GR00TN17.get_action` (`groot_n1_7.py`) calls `self.action_head.get_action`, and
`GR00TN17ActionHead.get_action` calls `self.get_action_with_features`. LeRobot describes it as "shaped as the underlying model's (B, action_horizon, max_action_dim)".
`GrootPolicy._create_groot_model` passes no `action_horizon`, so `--policy.chunk_size` does not change the model's own length.

So the adapter belongs in `src/spaceai_benchmark/lerobot_model.py`: give the model noise as long as its own prediction, 40 steps, and hand on the
first `chunk_size` steps of the answer.

## 7. What the evaluation needs of ACT and π0.5

| What the slot needs | Where | ACT | π0.5 |
|---|---|---|---|
| one observation at a time | `lerobot_model.py`, `Model` | `n_obs_steps` 1 by default | `n_obs_steps` 1 by default |
| an action of one number | `lerobot_model.py`, `Model` | taken from the dataset | taken from the dataset |
| the number of state columns, from the statistics saved with it | `lerobot_model.py`, `state_size` | in its normalizer step | in its normalizer step |
| a prediction of at most 16 steps, of which 1 to all are run | `runner/lerobot_policy.py`, `LeRobotPolicy` | `--policy.chunk_size=16 --policy.n_action_steps=8` | the same |
| its start noise | `lerobot_model.py`, `Model` | takes none; the slot asks it one row at a time, so its run is slower | takes noise of `chunk_size` by `max_action_dim`, the shape the slot gives |

- **π0.5 normalizes the state and the action by quantiles** (`normalization_mapping` of `PI05Config`), so it needs `q01` and `q99` in the
  statistics of the dataset. Both released datasets have them in `meta/stats.json`. LeRobot 0.7.0 writes them for every dataset it makes
  (`DEFAULT_QUANTILES` in `lerobot/datasets/compute_stats.py`), and the program without force input takes the touch columns off every
  statistic it finds.
- **ACT reads no instruction**: its config has no tokenizer. The force limits reach it as state columns, as they reach every model.
- **The card** says `act of LeRobot, fine-tuned`, the words `lerobot_card.py` writes for every policy. For ACT they mean: trained on our
  demonstrations, from a pretrained image backbone. `--weights` names the weights of that backbone.

## 8. Where it stops

The rows of [section 8 of the SmolVLA page](finetune_public_model_tofu.md#8-where-it-stops)
hold here too.

| Step | What you see | From | What to do |
|---|---|---|---|
| 3 | `rename_map` requires a pretrained policy checkpoint | `lerobot/configs/train.py` | the SmolVLA command's `--rename_map` was given to ACT: leave it out |
| 3 | `Couldn't instantiate class PI05Config using the given arguments` | `lerobot/policies/pi05/configuration_pi05.py` | the parser hides why. One cause: `--policy.n_action_steps` greater than `--policy.chunk_size`, which `PI05Config.__post_init__` refuses; another: a `--policy.dtype` other than `bfloat16` or `float32` |
| 4 | `state columns;` and two numbers | `runner/lerobot_policy.py` | the checkpoint is of another task |
| 5 | `chunk must satisfy 1 <= execute <= predict <= 16` | `runner/manifest.py` | the training predicted more than 16 steps: train again with `--policy.chunk_size=16` |
