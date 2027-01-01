"""A tiny random-weight Diffusion Policy checkpoint in the layout lerobot-train writes (pretrained_model/), for CPU
tests of the policy wrapper. The U-Net is small and the noise schedule has 5 steps; the rest is the DP recipe."""

import json

import numpy as np
import pytest

from spaceai_benchmark import protocol
from spaceai_benchmark.dp import frames, policy as dp_policy, side

STATE_LO = np.array([0.0, 0.0, 0.5] + [-0.5] * 23, dtype=np.float32)     # 26: PG-T3 with the touch and the past
STATE_HI = np.array([0.06, 14.5, 3.0] + [4.0] * 23, dtype=np.float32)


def stats(state_dim):
    """Dataset statistics in LeRobot's form: per-channel image mean and std, state and action min and max."""
    img = {"mean": np.array([0.4, 0.5, 0.6], dtype=np.float32).reshape(3, 1, 1),
           "std": np.array([0.2, 0.25, 0.3], dtype=np.float32).reshape(3, 1, 1)}
    return {dp_policy.IMAGE_KEYS["rgb.front"]: img, dp_policy.IMAGE_KEYS["rgb.wrist"]: dict(img),
            dp_policy.STATE_KEY: {"min": STATE_LO[:state_dim], "max": STATE_HI[:state_dim]},
            dp_policy.ACTION_KEY: {"min": np.array([0.0], dtype=np.float32), "max": np.array([0.06], dtype=np.float32)}}


def config(state_dim, n_action_steps=protocol.CHUNK_EXECUTE):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

    img = PolicyFeature(type=FeatureType.VISUAL, shape=(3, *frames.IMAGE_HW))
    return DiffusionConfig(
        input_features={dp_policy.IMAGE_KEYS["rgb.front"]: img, dp_policy.IMAGE_KEYS["rgb.wrist"]: img,
                        dp_policy.STATE_KEY: PolicyFeature(type=FeatureType.STATE, shape=(state_dim,))},
        output_features={dp_policy.ACTION_KEY: PolicyFeature(type=FeatureType.ACTION, shape=(1,))},
        device="cpu", push_to_hub=False, n_obs_steps=protocol.DP_N_OBS_STEPS, horizon=protocol.DP_HORIZON,
        n_action_steps=n_action_steps, pretrained_backbone_weights=None,  # protocol.DP_PRETRAINED_BACKBONE is False
        use_group_norm=protocol.DP_USE_GROUP_NORM, down_dims=(32, 64), diffusion_step_embed_dim=16,
        spatial_softmax_num_keypoints=4, num_train_timesteps=5)


def make_checkpoint(out_dir, state_dim=5, seed=0, n_action_steps=protocol.CHUNK_EXECUTE, inputs=None):
    """`inputs`: the side file of the dataset, which dp/lerobot_train.py keeps beside the weights."""
    pytest.importorskip("diffusers")     # LeRobot without its diffusion extra
    import torch
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    cfg = config(state_dim, n_action_steps)
    torch.manual_seed(seed)
    model = DiffusionPolicy(cfg)
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats(state_dim))
    out_dir.mkdir(parents=True)
    model.save_pretrained(out_dir)
    pre.save_pretrained(out_dir)
    post.save_pretrained(out_dir)
    (out_dir / "train_config.json").write_text(json.dumps({"seed": seed, "batch_size": 64, "steps": 2}))
    if inputs:
        (out_dir / side.INPUTS_FILE).write_text(json.dumps(inputs))
    return out_dir
