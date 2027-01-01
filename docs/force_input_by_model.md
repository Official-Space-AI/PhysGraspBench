# Does the force input reach the model? SmolVLA, pi0.5, GR00T and ACT in LeRobot 0.7.0, on PG-T2 and PG-T3

For whoever compares a public model trained with force input against the same model trained without it. The commands for that are in
[finetune_public_model_tofu.md](finetune_public_model_tofu.md) (SmolVLA) and [finetune_other_models_tofu.md](finetune_other_models_tofu.md)
(ACT and pi0.5). Such a comparison means something only if the two touch columns get inside the model. This page says, for each of the four
models, how the state gets in and what happens to the force on the way.

**The force reaches all four models.** They take the whole state vector of PG-T2 and PG-T3 with
force input. Two of them change its scale on the way:

- **pi0.5** writes the state into the text prompt as whole numbers from -1 to 255. A force is only seen in steps of 1/256 of the range
  from the dataset's 1st (q01) to its 99th (q99) percentile of that column, that is (q99 - q01) / 256 in force units. Every force at or
  above q99 - (q99 - q01) / 256 becomes the same number, 255, and every force below q01 becomes the same number, -1.
- **GR00T** maps the state to [-1, 1] by the training's minimum and maximum and then clips it: a force above the largest of the training
  data reads as the largest.

## 1. How it is checked

`tests/test_force_input_by_model.py` holds the checks, with LeRobot 0.7.0. They need no GPU and no download. Each gives two states that are
equal but for `touch_L_n` and `touch_R_n` to the steps of LeRobot named below and asks whether what comes out differs. The same check on the
two states with their touch columns wiped finds no difference. The states and their statistics are made for the test.

| Model | Checked | Which part runs in the test | Which part is taken from the source code |
|---|---|---|---|
| ACT | end to end | a small ACT of random weights, saved with its pre- and postprocessor, loaded by our `lerobot_model.Model` and asked for actions as the evaluation asks; also its state projection | nothing on the way of the state |
| SmolVLA | up to the padded state | `NormalizerProcessorStep` with SmolVLA's mapping, then `SmolVLAPolicy.prepare_state` (the padding) | `state_proj` and the rest of the network |
| pi0.5 | up to the prompt | `NormalizerProcessorStep` with pi0.5's mapping, then `Pi05PrepareStateTokenizerProcessorStep`, which writes the state into the prompt | the tokenizer (`google/paligemma-3b-pt-224`) and the network |
| GR00T | up to the state encoder | `GrootN17PackInputsStep` (normalize, clip, pad), then a `CategorySpecificMLP` of random weights, the class of GR00T's state encoder | the checkpoint's own processor files and statistics, the VLM backbone and the action head |

All four are in LeRobot 0.7.0 (`lerobot/policies/act`, `smolvla`, `pi05`, `groot`; GR00T is N1.7).

## 2. The state of the tofu tasks

From `state_names` in `src/spaceai_benchmark/dp/frames.py` and `features` in `src/spaceai_benchmark/dp/convert.py`; the columns are listed in
[finetune_public_model_tofu.md](finetune_public_model_tofu.md#2-what-differs-with-and-without-force-input). The touch columns are the last
two of `observation.state` in the released sets and in every dataset that `convert.py` makes. `state_names(past=True)` puts past columns after them;
only the sets that `src/spaceai_benchmark/dp/past.py` makes for our Diffusion Policies have those, and `convert.py` refuses them:

| Task | Columns with force input | Touch columns at | Columns without force input |
|---|---|---|---|
| PG-T2 | 5 | 4th and 5th | 3 |
| PG-T3 | 7 | 6th and 7th | 5 |

Without force input `drop_touch` in `src/spaceai_benchmark/dp/lerobot_train_standard.py` takes both columns off the dataset's feature, its
statistics and every batch. At evaluation `state_size` in `src/spaceai_benchmark/lerobot_model.py` reads the number of columns from the
statistics saved with the checkpoint, and `LeRobotPolicy` in `src/spaceai_benchmark/runner/lerobot_policy.py` gives touch only to a checkpoint
that has the two columns. `Model._answer` hands the whole vector to the checkpoint's preprocessor as `observation.state`.

## 3. The four models

Paths are under `lerobot/` of LeRobot 0.7.0; `L` is the line.

| | ACT | SmolVLA | pi0.5 | GR00T |
|---|---|---|---|---|
| **(1) How the state gets in** | one token: a linear projection of the whole state into the encoder (`modeling_act.py`, `ACT.__init__` L352 `encoder_robot_state_input_proj`, `ACT.forward` L474) | zero-padded, then one token by a linear projection, after the image and language tokens (`modeling_smolvla.py`, `prepare_state` L462, `state_proj` L561, `embed_prefix` L671) | as text: each column becomes a number from -1 to 255 written into the prompt, `Task: ..., State: n n n;` (`processor_pi05.py`, `Pi05PrepareStateTokenizerProcessorStep` L44, L79, L88). With the default `use_proprioceptive_memory=False` (`configuration_pi05.py` L51) the network has no state projection (`modeling_pi05.py` L1616, `_prepare_memory_states` L1440) | zero-padded and normalized by its own pack step, then a per-embodiment two-layer MLP (`processor_groot.py`, `GrootN17PackInputsStep` L1494; `groot_n1_7.py`, `state_encoder` L493, L580) |
| **(2) Limit of the state size, and beyond it** | none; the projection takes as many columns as the dataset has | `max_state_dim` 32 (`configuration_smolvla.py` L41). `pad_vector` (`common/vla_utils.py` L116) pads with zeros and does not cut a longer state, so a longer one stops with a size error in `state_proj`. 5 and 7 fit | `max_state_dim` 32 (`configuration_pi05.py` L57) is not applied to the prompt: every column is written. The prompt is cut to `tokenizer_max_length` 200 tokens (L89) with `truncation=True` (`processor/tokenizer_processor.py` L85, L268); the state stands at the end of the prompt, so a prompt that is too long would lose the touch numbers first | `max_state_dim` 132 (`configuration_groot.py` L256); a longer state stops with an error (`configuration_groot.py` L484, `processor_groot.py` L1840). Shorter ones are zero-padded |
| **(3) Normalization; cut or binned?** | mean and std (`configuration_act.py` L91; `processor/normalize_processor.py` L352). Not clipped, not binned | mean and std (`configuration_smolvla.py` L35). Not clipped, not binned | quantiles: q01 and q99 to -1 and 1 (`configuration_pi05.py` L95; `normalize_processor.py` L389), then **256 bins** by `np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1` (L79): bin k is [q01 + k w, q01 + (k + 1) w) with w = (q99 - q01) / 256 in force units. Not clipped by the normalizer, but every value from q99 - w up gives 255 and every value below q01 gives -1 (below the first edge `digitize` gives 0, minus 1), so the extremes all read alike | LeRobot's normalizer is off (`configuration_groot.py` L269); its pack step maps by min and max to [-1, 1] and **clips** (`_min_max_norm` L1772, `clamp` L1785; `clip_outliers` from the checkpoint or True, L1163). A column with min equal to max becomes 0 (L1780). Stats: the checkpoint's for the embodiment if it has them, else the dataset's (L1156) |
| **(4) Without force input** | the projection takes 3 (PG-T2) or 5 (PG-T3) columns instead of 5 or 7; ACT is trained from scratch either way | the state is padded to 32 either way; the columns where touch would be are zero padding. The pretrained `state_proj` keeps its shape | the prompt has 3 or 5 numbers instead of 5 or 7, so it is 2 numbers shorter | the state is padded to 132 either way; the state encoder keeps its shape |
| **Does the force get in?** | **yes**: actions differ when only touch differs | **yes**, as one scaled number a column | **yes**, in the prompt, at the resolution above | **yes**, in the state encoder, clipped at the training's maximum |

## 4. What this means for the comparison with and without force

- **ACT and SmolVLA** see every force value, scaled but not cut. A single difference between two trainings is not shown by this page to come
  from the force input: seeds, training noise and the different state size (section 3, row 4) can also make one. Train each model with
  several seeds, as [eval_protocol.md](eval_protocol.md) describes for a comparison.
- **pi0.5** sees force in steps of (q99 - q01) / 256 of each touch column. Every force above q99 reads as 255 and every force below q01 as -1.
  PG-T3 has the longest instruction of the two, 55 words (`INSTRUCTIONS` in `src/spaceai_benchmark/outside.py`), and 7 numbers of state. Run
  the tokenizer on one prompt of PG-T3 before a pi0.5 comparison, to see that it stays under 200 tokens.
- **GR00T** sees force up to the largest force of its training data. A base checkpoint that holds statistics for the embodiment tag used
  normalizes with those instead of the dataset's. With `state_dropout_prob` from the checkpoint above 0, a training zeroes the whole state of
  some samples, force and limits alike (`processor_groot.py` L1849); this holds for both trainings. For its evaluation see
  [section 6 of the guide](finetune_other_models_tofu.md#6-gr00t-n17).

## 5. Run the checks

```bash
uv sync --frozen --inexact --python 3.12 --extra dev --extra smolvla
python -m pytest -q tests/test_force_input_by_model.py
```

Without LeRobot, or with another version than 0.7.0, the file is skipped and says why. Two checks hold the limits of section 3 as they are:
`test_pi05_force_is_cut_into_256_bins_and_saturates` (with `test_pi05_force_bin_width_is_one_256th_of_q01_to_q99` and
`test_pi05_force_below_q01_is_minus_one`, which hold the bin edges and the -1 below q01) and `test_groot_force_above_the_training_maximum_is_clipped`. If LeRobot changes
either, they fail.
