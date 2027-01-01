"""Does the force input of PG-T2 and PG-T3 reach the inside of SmolVLA, pi0.5, GR00T and ACT in LeRobot 0.7.0? docs/force_input_by_model.md
says what was read; this file runs the steps that need no weights, no tokenizer and no download.

Each check gives two synthetic states that are equal but for the two touch columns (`touch_L_n`, `touch_R_n`, placed where
`frames.state_names` puts them) to the steps of LeRobot through which a model takes its state, and asks whether what comes out differs.
The same check on the two states with their touch columns erased has to find no difference, so it is seen that it can fail. The states and
their statistics are made up; no value of a dataset stands here. Whether force helps a model is not asked, only whether it gets to it.
"""

import types
from pathlib import Path

import numpy as np
import pytest

lerobot = pytest.importorskip("lerobot", reason="LeRobot is not installed: these checks read its preprocessing and models")
torch = pytest.importorskip("torch", reason="torch is not installed: LeRobot needs it")

if lerobot.__version__ != "0.7.0":
    pytest.skip(f"docs/force_input_by_model.md was read from LeRobot 0.7.0, this is {lerobot.__version__}", allow_module_level=True)

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.lerobot_types import TransitionKey  # noqa: E402
from lerobot.processor import make_default_policy_processor_steps  # noqa: E402
from lerobot.processor.converters import batch_to_transition  # noqa: E402

from spaceai_benchmark import lerobot_model  # noqa: E402
from spaceai_benchmark.dp import frames  # noqa: E402
from spaceai_benchmark.dp.policy import ACTION_KEY, IMAGE_KEYS, STATE_KEY  # noqa: E402

TASKS = ("PG-T2", "PG-T3")
IMAGE_HW = (32, 32)


def touch_at(task):
    """Where the two touch columns stand in the state of a task with force input."""
    names = frames.state_names(task, touch=True)
    return [names.index(n) for n in frames.TOUCH_NAMES]


def synthetic_states(task, n=400, seed=0):
    """Made-up rows of the columns of `task` with force input: jaw width, time, the limit(s), the two touch readings."""
    rng = np.random.default_rng(seed)
    limits = np.sort(rng.uniform(2.0, 8.0, size=(n, len(frames.state_names(task, touch=False)) - 2)), axis=1)
    touch = rng.uniform(0.0, 6.0, size=(n, 2))
    return np.column_stack([rng.uniform(0.0, 0.06, n), rng.uniform(0.0, 12.0, n), limits, touch]).astype(np.float32)


def stats_of(rows):
    """Statistics as LeRobot keeps them for a dataset column (mean, std, min, max, q01, q99)."""
    t = torch.from_numpy(rows)
    return {"mean": t.mean(0), "std": t.std(0), "min": t.min(0).values, "max": t.max(0).values,
            "q01": torch.quantile(t, 0.01, dim=0), "q99": torch.quantile(t, 0.99, dim=0)}


def pair(task, low=(0.5, 0.7), high=(3.5, 4.1)):
    """Two states, equal but for the touch columns."""
    a = np.array([0.03, 4.0, *np.linspace(3.0, 7.0, len(frames.state_names(task, touch=False)) - 2), 0.0, 0.0], dtype=np.float32)
    b = a.copy()
    a[touch_at(task)], b[touch_at(task)] = low, high
    return a, b


def erased(state, task):
    """The state with its touch columns wiped, as if the force never got there."""
    out = np.array(state, copy=True)
    out[touch_at(task)] = 0.0
    return out


def differ(x, y) -> bool:
    if isinstance(x, torch.Tensor):
        return not torch.equal(x, y)
    return x != y


def features(task, cameras=True):
    state = PolicyFeature(FeatureType.STATE, (len(frames.state_names(task, touch=True)),))
    inputs = {STATE_KEY: state}
    if cameras:
        inputs.update({key: PolicyFeature(FeatureType.VISUAL, (3, *IMAGE_HW)) for key in IMAGE_KEYS.values()})
    return {"input_features": inputs, "output_features": {ACTION_KEY: PolicyFeature(FeatureType.ACTION, (1,))}}


def dataset_stats(task, cameras=True):
    out = {STATE_KEY: stats_of(synthetic_states(task)), ACTION_KEY: stats_of(synthetic_states(task)[:, :1])}
    if cameras:
        out.update({key: {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.25)} for key in IMAGE_KEYS.values()})
    return out


def normalized(cfg, task, state):
    """The state after LeRobot's NormalizerProcessorStep with the policy's own normalization mapping."""
    steps = make_default_policy_processor_steps(cfg, dataset_stats(task, cameras=False))
    t = batch_to_transition({STATE_KEY: torch.from_numpy(np.asarray(state))[None], "task": ["pick up the tofu"]})
    return steps.normalize(t)


# ---- ACT: run end to end, through the evaluation's own loader


def act_checkpoint(task, where):
    """A small ACT of random weights saved as a training saves it: config, weights, pre- and postprocessor with the statistics."""
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    cfg = ACTConfig(device="cpu", pretrained_backbone_weights=None, chunk_size=4, n_action_steps=4, dim_model=32, n_heads=2,
                    dim_feedforward=64, n_encoder_layers=1, n_decoder_layers=1, latent_dim=8, **features(task))
    torch.manual_seed(0)
    policy = ACTPolicy(cfg).eval()
    pre, post = make_pre_post_processors(cfg, dataset_stats=dataset_stats(task))
    for part in (policy, pre, post):
        part.save_pretrained(where)
    return Path(where)


@pytest.fixture(scope="module", params=TASKS)
def act_model(request, tmp_path_factory):
    task = request.param
    model = lerobot_model.Model(act_checkpoint(task, tmp_path_factory.mktemp(f"act-{task}")), actions=1, device="cpu")
    return task, model


def act_answer(model, state):
    images = {c: np.full((*IMAGE_HW, 3), 128, dtype=np.uint8) for c in frames.CAMERAS}
    return model.predict([lerobot_model.Ask(images, np.asarray(state), "pick up the tofu", 0)])[0]


def test_act_checkpoint_takes_every_state_column(act_model):
    task, model = act_model
    assert model.state_size == len(frames.state_names(task, touch=True))
    proj = model.policy.model.encoder_robot_state_input_proj
    assert proj.in_features == len(frames.state_names(task, touch=True))


def test_act_actions_differ_when_only_force_differs(act_model):
    task, model = act_model
    a, b = pair(task)
    assert not np.array_equal(act_answer(model, a), act_answer(model, b))


def test_act_actions_agree_when_force_is_erased(act_model):
    """The check above can fail: with the touch columns wiped, the two states give the same actions, and the check finds that."""
    task, model = act_model
    a, b = pair(task)
    assert np.array_equal(act_answer(model, erased(a, task)), act_answer(model, erased(b, task)))
    assert np.array_equal(act_answer(model, a), act_answer(model, a))


def test_act_state_token_differs_only_by_force(act_model):
    """The preprocessor changes the touch columns and no other, and the state projection of the encoder sees them."""
    task, model = act_model
    a, b = pair(task)

    def inside(state):
        batch = {key: torch.full((3, *IMAGE_HW), 0.5) for key in IMAGE_KEYS.values()}
        batch.update({STATE_KEY: torch.from_numpy(state), "task": "pick up the tofu"})
        s = model.pre(batch)[STATE_KEY]
        with torch.inference_mode():
            return s, model.policy.model.encoder_robot_state_input_proj(s)

    (sa, ta), (sb, tb) = inside(a), inside(b)
    changed = torch.nonzero(sa[0] != sb[0]).flatten().tolist()
    assert changed == touch_at(task)
    assert differ(ta, tb)
    assert not differ(*(inside(erased(s, task))[1] for s in (a, b)))


def test_act_without_force_has_no_force_column():
    """A training without force input (lerobot_train_standard) gives ACT a state projection of the columns without touch."""
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    for task in TASKS:
        n = len(frames.state_names(task, touch=False))
        feats = features(task)
        feats["input_features"][STATE_KEY] = PolicyFeature(FeatureType.STATE, (n,))
        cfg = ACTConfig(device="cpu", pretrained_backbone_weights=None, dim_model=32, n_heads=2, dim_feedforward=64,
                        n_encoder_layers=1, n_decoder_layers=1, latent_dim=8, **feats)
        assert ACTPolicy(cfg).model.encoder_robot_state_input_proj.in_features == n


# ---- SmolVLA: normalizer and state padding run; the projection is read from the code


@pytest.mark.parametrize("task", TASKS)
def test_smolvla_normalized_padded_state_keeps_force(task):
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    cfg = SmolVLAConfig(device="cpu", **features(task, cameras=False))
    owner = types.SimpleNamespace(config=cfg)

    def padded(state):
        return SmolVLAPolicy.prepare_state(owner, normalized(cfg, task, state)[TransitionKey.OBSERVATION])

    a, b = pair(task)
    pa, pb = padded(a), padded(b)
    n = len(frames.state_names(task, touch=True))
    assert pa.shape == (1, cfg.max_state_dim) and n <= cfg.max_state_dim
    assert torch.nonzero(pa[0] != pb[0]).flatten().tolist() == touch_at(task)
    assert torch.count_nonzero(pa[0, n:]) == 0
    assert not differ(padded(erased(a, task)), padded(erased(b, task)))


# ---- pi0.5: normalizer and the step that writes the state into the prompt run; the tokenizer is read from the code


def pi05_prompt(task, state):
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep

    cfg = PI05Config(device="cpu", **features(task, cameras=False))
    step = Pi05PrepareStateTokenizerProcessorStep(max_state_dim=cfg.max_state_dim,
                                                  include_state_in_prompt=not cfg.use_proprioceptive_memory)
    return step(normalized(cfg, task, state))[TransitionKey.COMPLEMENTARY_DATA]["task"][0]


def prompt_state(prompt):
    return [int(v) for v in prompt.split("State: ")[1].split(";")[0].split()]


@pytest.mark.parametrize("task", TASKS)
def test_pi05_prompt_state_keeps_force(task):
    a, b = pair(task)
    sa, sb = prompt_state(pi05_prompt(task, a)), prompt_state(pi05_prompt(task, b))
    assert len(sa) == len(frames.state_names(task, touch=True))
    assert [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y] == touch_at(task)
    assert pi05_prompt(task, erased(a, task)) == pi05_prompt(task, erased(b, task))


def test_pi05_force_is_cut_into_256_bins_and_saturates():
    """Not a failure but a limit the page names: forces within one bin, or both above q99, become the same number in the prompt."""
    task = "PG-T2"
    q01, q99 = (stats_of(synthetic_states(task))[k][touch_at(task)[0]].item() for k in ("q01", "q99"))
    bin_n = (q99 - q01) / 256
    a, b = pair(task, low=(q01 + 0.1 * bin_n, 1.0), high=(q01 + 0.2 * bin_n, 1.0))
    assert pi05_prompt(task, a) == pi05_prompt(task, b)
    a, b = pair(task, low=(q99 + 0.5, 1.0), high=(q99 + 5.0, 1.0))
    assert pi05_prompt(task, a) == pi05_prompt(task, b)
    assert prompt_state(pi05_prompt(task, a))[touch_at(task)[0]] == 255
    a, b = pair(task, low=(q01 - 0.5, 1.0), high=(q01 - 5.0, 1.0))
    assert pi05_prompt(task, a) == pi05_prompt(task, b)
    assert prompt_state(pi05_prompt(task, a))[touch_at(task)[0]] == -1


@pytest.mark.parametrize("k", [1, 2, 127, 128, 254, 255])
def test_pi05_force_bin_width_is_one_256th_of_q01_to_q99(k):
    """The bin edges in force units: bin k is [q01 + k*w, q01 + (k+1)*w) with w = (q99 - q01) / 256, so a force a quarter of a bin
    above an edge and a quarter below it land on k and k - 1. With a width of (q99 - q01) / 128 they would land on floor((k +- 0.25) / 2):
    one number for odd k, k/2 and k/2 - 1 for even k, never k and k - 1 (test_pi05_bin_width_check_rejects_a_128th)."""
    task = "PG-T2"
    col = touch_at(task)[0]
    q01, q99 = (stats_of(synthetic_states(task))[key][col].item() for key in ("q01", "q99"))
    w = (q99 - q01) / 256
    a, b = pair(task, low=(q01 + (k + 0.25) * w, 1.0), high=(q01 + (k - 0.25) * w, 1.0))
    assert prompt_state(pi05_prompt(task, a))[col] == k
    assert prompt_state(pi05_prompt(task, b))[col] == k - 1


@pytest.mark.parametrize("k", [1, 2, 127, 128, 254, 255])
def test_pi05_bin_width_check_rejects_a_128th(k):
    """The check above would fail if the bins were (q99 - q01) / 128 wide: the two forces then fall on floor((k +- 0.25) / 2), the same
    number for odd k and k/2, k/2 - 1 for even k, and for no k on k and k - 1."""
    edges = np.linspace(-1, 1, 129)[:-1]  # the same digitize as processor_pi05.py L79, with 128 bins over q01..q99
    w = 2.0 / 256  # one 256th of q01..q99 in the normalized units
    above, below = (int(np.digitize(-1 + (k + d) * w, edges)) - 1 for d in (0.25, -0.25))
    assert (above, below) == (((k - 1) // 2, (k - 1) // 2) if k % 2 else (k // 2, k // 2 - 1))
    assert (above, below) != (k, k - 1)


def test_page_does_not_put_a_training_difference_on_force():
    """The checks here show only that force gets to the model input. The page must not say that a difference between a training with
    force and one without can be put on the force input: seeds and training noise are not ruled out by them."""
    page = (Path(__file__).resolve().parents[1] / "docs" / "force_input_by_model.md").read_text(encoding="utf-8")
    flat = " ".join(page.split())
    assert "can be put on the force input" not in flat
    assert "is not shown by this page to come from the force input" in flat


def test_pi05_force_below_q01_is_minus_one():
    """np.digitize(...) - 1 gives -1 below the first edge (q01), so the prompt numbers run from -1 to 255, not from 0."""
    task = "PG-T2"
    col = touch_at(task)[0]
    q01, q99 = (stats_of(synthetic_states(task))[key][col].item() for key in ("q01", "q99"))
    w = (q99 - q01) / 256
    a, b = pair(task, low=(q01 - 0.25 * w, 1.0), high=(q01 + 0.25 * w, 1.0))
    assert prompt_state(pi05_prompt(task, a))[col] == -1
    assert prompt_state(pi05_prompt(task, b))[col] == 0


# ---- GR00T: its own pack step and its state encoder run; the backbone and the action head are read from the code


def groot_state(task, state):
    from lerobot.policies.groot.configuration_groot import GrootConfig
    from lerobot.policies.groot.processor_groot import GrootN17PackInputsStep

    cfg = GrootConfig(device="cpu", **features(task, cameras=False))
    step = GrootN17PackInputsStep(max_state_dim=cfg.max_state_dim, stats=dataset_stats(task, cameras=False), normalize_min_max=True,
                                  clip_outliers=True, embodiment_tag=cfg.embodiment_tag)
    t = batch_to_transition({STATE_KEY: torch.from_numpy(np.asarray(state))[None], "task": ["pick up the tofu"]})
    return cfg, step(t)[TransitionKey.OBSERVATION]["state"]


@pytest.mark.parametrize("task", TASKS)
def test_groot_packed_state_and_state_encoder_keep_force(task):
    from lerobot.policies.groot.groot_n1_7 import CategorySpecificMLP

    a, b = pair(task)
    cfg, ga = groot_state(task, a)
    _, gb = groot_state(task, b)
    n = len(frames.state_names(task, touch=True))
    assert ga.shape == (1, 1, cfg.max_state_dim)
    assert torch.nonzero(ga[0, 0] != gb[0, 0]).flatten().tolist() == touch_at(task)
    assert torch.count_nonzero(ga[0, 0, n:]) == 0
    torch.manual_seed(0)
    encoder = CategorySpecificMLP(num_categories=2, input_dim=cfg.max_state_dim, hidden_dim=16, output_dim=8)
    with torch.no_grad():
        for p in encoder.parameters():
            p.normal_(0.0, 0.1)
        ids = torch.zeros(1, dtype=torch.long)
        assert differ(encoder(ga, ids), encoder(gb, ids))
        assert not differ(encoder(groot_state(task, erased(a, task))[1], ids), encoder(groot_state(task, erased(b, task))[1], ids))


def test_groot_force_above_the_training_maximum_is_clipped():
    """Not a failure but a limit the page names: min-max to [-1, 1], then clipped, so forces above the training's maximum are one."""
    task = "PG-T2"
    top = stats_of(synthetic_states(task))["max"][touch_at(task)[0]].item()
    a, b = pair(task, low=(top + 0.5, 1.0), high=(top + 5.0, 1.0))
    assert torch.equal(groot_state(task, a)[1], groot_state(task, b)[1])
