# The reference model: Diffusion Policy

Diffusion Policy as in LeRobot 0.7.0, trained from scratch on the benchmark's demonstrations for 100,000 steps of 64 samples. There are
two on PG-T2 and two on PG-T3, `dp-vision` and `dp-touch`. Both read the two images; `dp-touch` reads forces too, and everything else is the
same. A model is of one task and one training seed; the protocol trains seeds 0, 1 and 2.

The model commands the jaws. Both also read the jaw width, the time and the given limit (PG-T3: the three limits) and the past of the episode
(below), and answer eight steps from one prediction. The results are in [tofu_models.md](tofu_models.md).

```bash
uv sync --frozen --python 3.12 --extra sim --extra records --extra data --extra dp
source .venv/bin/activate
export SPACEAI_BENCH_COMMIT=$(git rev-parse HEAD)
```

## Data and training

From the demonstrations to a trained model, here `dp-touch` on PG-T3:

```bash
python -m spaceai_benchmark.download pg-t3-demos
python -m spaceai_benchmark.dp.convert --source data/pgt3_demos_touch --out data --inputs touch
python -m spaceai_benchmark.dp.past data/pgt3_demos_touch_96 data
python -m spaceai_benchmark.dp.train run touch --data data/pgt3_demos_touch_96_past --train-root train/pg-t3 --seed 0
```

For PG-T2 write `pg-t2-demos` and `pgt2` in place of `pg-t3-demos` and `pgt3`. For `dp-vision` write `--inputs vision` and `run vision`, and
`_vision_` in the names of the sets made here; the source stays `..._touch`, which has every column. Seeds 1 and 2 are the last line again.

1. **The released set** has the images as the cameras gave them, 320 x 320, and every column.
2. **`dp.convert`** makes them 96 x 96, once, with the function the policy uses at run time, and for `dp-vision` leaves the two touch columns
   out. About 40 GB become 4 GB. The training refuses images of another size before it starts.
3. **`dp.past`** adds the past of the episode to the state: the first jaw width, and the jaw width and, for `dp-touch`, the two touch
   readings of 2, 4, 8, 16, 32 and 64 steps before. A policy is given these numbers at every step, so this is only what it could remember
   itself. The checkpoint says that it reads them, and the evaluation then fills them from what the policy was given earlier in the episode.
4. **`dp.train`** writes the run to `train/pg-t3/dp-touch-s0`, with a record of the command, the data and the hours beside it. Our 100,000
   steps took 3.1 to 3.3 hours (RTX 5090 and H200). With `SPACEAI_DP_STOP=FILE` in its environment a run ends in good order, with a checkpoint, as
   soon as that file is there, and the same command with `--resume` goes on. The last checkpoint is the one that is evaluated. It says its
   task: a row of the other one is refused.

**`dp.convert` prints two hashes when it is done**, so you can check that you have the same data. The first covers the images, the actions and
the state without touch, the second the two touch columns:

| | shared columns | touch columns |
|---|---|---|
| PG-T2 | `2341d1a0c5ab37b9680075da1f4fb0412f2c49885e7081d87034070e881351e4` | `7814d34bde93ae86a1b94618c2ff62b07be94f46ca83f9e384cd5c0e4750bb3a` |
| PG-T3 | `1bc788ebdc3dc0f942fa1496056e8283f0a9335a21192ae867cb623cdda81c95` | `204801addc2e010a1b50300de83618d3ed9f3f380e4e90add66a635c09d43208` |

They were counted over all 760 demonstrations, from the training data made for our models and from the released sets brought to 96 x 96 with
the function of `dp.convert`: both give the same. The same data and seed need not give the same weights to the last bit, so compare the rates
of the three seeds.

**The images of the two released sets were drawn on an NVIDIA RTX 5090; an evaluation draws its own, on the card it runs on.** For our results
that is an NVIDIA H200, and the two do not draw every pixel alike. Four demonstrations, two of each task, were drawn on both, 2,984 images at
each size:

- **96 x 96, what our models see:** 15 images differ, in one or two of their 9,216 pixels, by one of 255 levels.
- **320 x 320, what the released set holds:** 31 images differ, each in one of its 102,400 pixels, by up to 7 levels.

One H200 drew them all twice, and no image differed.

A set made from demonstration runs of your own, the `kept.json` and the run folders that `spaceai_benchmark.runner.demos` writes, takes
`--kept demos/pg-t3/kept.json --runs demos/pg-t3/runs` in place of `--source`. It is called `pgt3_demos_touch`, on PG-T2 `pgt2_b6_touch`.

[`dp/lerobot_train_standard.py`](../src/spaceai_benchmark/dp/lerobot_train_standard.py) is LeRobot's training script for another model
of the standard track. It takes the touch columns off a set that has them, so the model never sees them.

## Evaluation

```bash
python -m spaceai_benchmark.download frozen-tofu
export SPACEAI_DP_RUNS=8
python run_benchmark.py --task PG-T3 --policy dp-touch --checkpoint train/pg-t3/dp-touch-s0/checkpoints/last/pretrained_model \
  --limits limits/limits_20261224_press.json --out runs/pg-t3/dp-touch/seed-0
```

It runs every frozen row of the task, 30 side by side on a GPU, writes a record of each row and scores them. `--gpus 0,1` shares them among
two GPUs. Started again, it goes on with the rows that are left. `tools/dp_eval_shard.sh` does the runs only and splits them among machines.

The model is asked, and sees, at every step, and predicts 16 steps each time. Two settings in the environment of the evaluation make it
another policy with the same weights, with its own checkpoint hash and its own output folder:

- `SPACEAI_DP_RUNS=8`: it answers eight steps from one prediction, 0.27 s, before it predicts again. Our tofu baselines run this way. Their
  run manifest and card say `per_prediction` under `chunk`.
- `SPACEAI_DP_SAMPLER=DDIM-10`: it samples in ten steps of DDIM instead of the 100 of DDPM it was trained with. Its card says so.

## Model card

One card for all seeds of a model. It is refused when a training was stopped early or when the runs are of other weights.
`--seeds-trained` says how many seeds were trained in all, those without results included.

```bash
python -m spaceai_benchmark.dp.card dp-touch train/pg-t3/dp-touch-s0 runs/pg-t3/dp-touch/seed-0/runs \
  --also train/pg-t3/dp-touch-s1 runs/pg-t3/dp-touch/seed-1/runs --also train/pg-t3/dp-touch-s2 runs/pg-t3/dp-touch/seed-2/runs \
  --dataset data/pgt3_demos_touch_96_past --seeds-trained 3 --out runs/pg-t3/dp-touch.json
```

With one seed leave the two `--also` out and write `--seeds-trained 1`; its rates are then in no headline. The card says that the model is a
baseline of ours, which is right for this recipe trained again. A model of your own has another name and a card of its own
([your_policy.md](your_policy.md)).

`inference_latency_ms` is the time of the calls of the evaluation. `--models-on-gpu` adds how many models shared the GPU in it, and
`--alone` adds the time of a few rows that ran one at a time with nothing else on the GPU.

The results file is then made from the records and this card:

```bash
python -m spaceai_benchmark.aggregate --task PG-T3 --runs runs/pg-t3 --cards runs/pg-t3/dp-touch.json \
  --limits limits/limits_20261224_press.json --out results_pg-t3.json
```
