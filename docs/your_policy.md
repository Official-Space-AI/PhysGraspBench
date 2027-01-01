# A policy of your own

PG-T2 and PG-T3 have a slot for a policy from outside: `--policy module:function`. `module` is any Python module the interpreter finds, such
as a file `my_policy.py` in the folder you run from. The function is called once for every episode, with an
[`Episode`](../src/spaceai_benchmark/outside.py), which holds the task, its sentence and the policy rate, and returns the policy. PG-T1 is
scored from the episodes of PG-T2.

A checkpoint trained with [LeRobot](https://github.com/huggingface/lerobot) 0.7.0 needs no code: name it in `SPACEAI_POLICY` and use the
policy that is there, `from_env` of [`runner/lerobot_policy.py`](../src/spaceai_benchmark/runner/lerobot_policy.py). It takes any policy that
reads one observation at a time, such as SmolVLA and ACT.

**What it may use:** what it is handed in its own episode, and what was fixed before the run, such as its weights, normalisation and constants.
Not the order in which the episodes are called, the names of the log files, the runner's own data in memory, the rows in `frozen/`, or what
another episode was shown ([docs/eval_protocol.md](eval_protocol.md), section 6). Answering several episodes in one batch is fine when each
answer is, but for rounding, the one it would give alone.

**Random numbers:** a policy that draws them keeps a generator of its own in every object and seeds it in `reset`. Rows run side by side,
and from a shared generator what it does in one row would depend on the others.

## The slot

The arm follows a given path; the policy sets how wide the jaws are. It is asked 30 times a second, from the moment the jaws are in
place around the object.

```python
class Mine:
    uses_cameras = True      # an input that is not declared is not handed over
    uses_touch = False       # True puts the policy into the touch track
    reads_limit = True
    horizon = 1              # how many steps it predicts, at most 16
    runs = 1                 # how many steps it answers from one prediction before it predicts again
    train_seed = 0

    def __init__(self, episode):
        self.instruction = episode.instruction

    def describe(self):      # its name and all that changes what it does; the hash of this is its checkpoint in the records
        return {"name": "mine", "weights_sha256": "..."}

    def reset(self):         # before the first step
        ...

    def act(self, obs):      # the width to go to [m], or a list of up to 16 of them
        return 0.03


def make(episode):
    return Mine(episode)
```

| The policy reads | Unit | What it is | Column of the demonstrations |
|---|---|---|---|
| `obs.jaw_width_m` | m | the opening between the jaws | `jaw_width_m` |
| `obs.t_s` | s | time since the episode began | `sim_time_s` |
| `obs.limit_n` | N | the force that neither jaw may pass; on PG-T3 the limits of the three grades, ascending, and not which one it is | `limit_n`; PG-T3 `limit_1_n`, `limit_2_n`, `limit_3_n` |
| `obs.touch` | N | two numbers, the force on the left and the right jaw, from a model of a sensor: noise of 0.05 N, steps of 0.08 N, one policy step late | `touch_L_n`, `touch_R_n` |
| `obs.images["rgb.front"]`, `obs.images["rgb.wrist"]` | 0 to 255 | 320 x 320 x 3, `uint8`, RGB | `observation.images.front`, `observation.images.wrist` |

| The policy sets | Unit | What it is | Column |
|---|---|---|---|
| the width | m | the opening the jaws go to, 0 to 0.1285, at most 0.1 m/s; they get there evenly by the next step | `jaw_width_cmd_m` |

**When to do what.** The arm's path is fixed in time. These are the seconds since the episode began:

| The arm | PG-T2 | PG-T3 | The jaws |
|---|---|---|---|
| comes down around the tofu | 0 to 3.0 | 0 to 3.0 | wait open; the policy is first asked at the end, 3.0 s |
| stands still | 3.0 to 5.0 | 3.0 to 6.87 | close; on PG-T3 there is time to touch first |
| lifts, holds and carries | 5.0 to 11.5 | 6.87 to 13.37 | hold |
| comes down to the plate | 11.5 to 12.5 | 13.37 to 14.37 | hold |
| stands over the plate | 12.5 to 13.25 | 14.37 to 15.12 | open wide, and stay open |
| goes up and away | 13.25 to 14.5 | 15.12 to 16.37 | stay open, clear of the tofu |

What counts as set down is in [eval_protocol.md](eval_protocol.md#2-tasks-and-their-contracts), section 2.

The runner asks at every step and runs the first width of a list. An error in the policy, or an answer that is not a finite width, ends
the row, which then counts as a failure (`policy_error`); only a row that the computer stopped, for example because the GPU had no memory
left, runs again, when you start the command again. A policy may answer many
episodes in one batch: a static method `together(policies, observations)` is called with all that are asked at the same step, before
their `act`. Whatever it returns in an optional `record()` is kept in `run.json`.

Run it, all frozen rows of the task or, for a try, a few:

```bash
python run_benchmark.py --task PG-T2 --policy my_policy:make --limits limits/limits_20261224_press.json --out runs/pg-t2/mine/seed-0 \
  --rows pg-t2-train-000 pg-t2-train-001
```

The example above goes to 3 cm and stays there. It never touches the tofu, so its rows fail with `never_contacted`. The verdict of every row
with its reason is in `pgb_t2_episodes.jsonl`, in the folder of `--out`. When you change your policy, give it a new folder: the command
skips the rows that are finished, and it cannot see that your code is another one.

## The sentence of a task

The demonstrations carry the sentence that the policy is told, for models that read text.

| Task | Sentence |
|---|---|
| PG-T2 | Pick up the tofu on the plate, carry it 10 cm across the plate and set it down. Keep the force on each jaw under the given limit. Hold it with at least 60 % of that limit. |
| PG-T3 | The tofu is one of three grades that look the same. Touch it first if you need to, then pick it up, carry it 10 cm across the plate and set it down. Keep the force on each jaw under the limit of its grade. Hold it with at least 60 % of that limit. |

## The model card

The results file needs a card for every model ([docs/eval_protocol.md](eval_protocol.md), section 12). For a LeRobot checkpoint
`python -m spaceai_benchmark.lerobot_card` writes it from the training's folder and the runs. For any other model write it by hand after the one under
`models` in the results file of the same task, without its `status`: in `docs/evidence`, `tofu_dp_h200_20261229/results_pg-t2.json` and
`results_pg-t3.json`. Those of two policies with nothing learned are in `docs/evidence/tofu_scripts_h200_20261229/results_pg-t2.json`. `inputs`
names the cameras and the state your policy reads, and its `track` is `touch` or `standard`. `baseline` is false for your model, `seeds_trained`
is how many seeds of it you trained in all (null when nothing is learned), and its name is none of our baselines'. `code` is your repository and
the commit of it that made the model; the commit of the benchmark stands in the records. Its `checkpoint_sha256` is the one in
`records/run_manifest.json`, and `chunk` is copied from there too. Leave `actions` and `scoring_config_hash` as the card of the same task has
them. The results builder says what is wrong with a card, but it cannot know that a value is the example's: `base`, `code`, `chunk`,
`pretrained_weights`, `demos`, `checkpoint_selection`, `recipe` and `inference_latency_ms` are your model's own. `demos` of a model that learned
from the demonstrations of PG-T2 is

```json
{"sets": [{"task": "PG-T2", "count": 400, "seed_band": [0, 4999],
           "generator_sha256": "83128ecdd89c7ebff26d8b8be2ee324b74484c2e36bf7f232f1108f923d26c3c"}],
 "additional_data": []}
```
