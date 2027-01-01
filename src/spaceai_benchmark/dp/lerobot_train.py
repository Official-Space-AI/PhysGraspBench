"""lerobot-train (LeRobot 0.7.0) with one fix so it can train a one-number action.

    python -m spaceai_benchmark.dp.lerobot_train <the lerobot-train flags>

LeRobot stores a feature of shape (1,) as a plain number, so the training batch's action arrives as (batch, horizon)
while the diffusion U-Net needs (batch, horizon, 1) and fails on the first step. This entry point puts the last axis
back just before LeRobot's own batch preprocessing; everything else is the stock training script. Inference is not
affected: the policy is called with observations only and returns (batch, 1).

Two additions leave the training itself alone. A Diffusion Policy trained on a dataset of this package keeps
that dataset's side file in every checkpoint (dp/side.py). And a run whose environment names a file in SPACEAI_DP_STOP looks for
it every STOP_EVERY steps: once it is there, the run saves a checkpoint and ends normally.
"""

import json
import logging
import os
import shutil
from pathlib import Path

from lerobot.scripts import lerobot_train as _lt

from . import side
from .policy import ACTION_KEY

STOP_ENV, STOP_EVERY = "SPACEAI_DP_STOP", 20
_stock = _lt._preprocess_dataset_batch
_stock_save = _lt.save_checkpoint
_stock_should_save = _lt.should_save_checkpoint
_stock_update_last = _lt.update_last_checkpoint
_stopping = False


def preprocess_dataset_batch(batch, camera_keys, rename_map, preprocessor):
    """LeRobot's training-batch preprocessing, after giving a (batch, horizon) action its action axis."""
    action = batch.get(ACTION_KEY)
    if action is not None and action.ndim == 2:
        batch[ACTION_KEY] = action.unsqueeze(-1)
    return _stock(batch, camera_keys, rename_map, preprocessor)


def save_checkpoint(checkpoint_dir, step, cfg, **kwargs):
    """LeRobot's checkpoint, with the dataset's side file beside the weights of a Diffusion Policy."""
    _stock_save(checkpoint_dir=checkpoint_dir, step=step, cfg=cfg, **kwargs)
    path = side.path_in(cfg.dataset.root) if cfg.dataset.root and cfg.policy.type == "diffusion" else None
    if path and path.exists() and json.loads(path.read_text()).get("schema") == side.JAWS:
        shutil.copyfile(path, Path(checkpoint_dir) / "pretrained_model" / side.INPUTS_FILE)


class Stopped(Exception):
    """The stop file was there and the checkpoint is saved."""


def should_save_checkpoint(step, save_freq, total_steps):
    """LeRobot's rule, and a save when the stop file is there."""
    global _stopping
    path = os.environ.get(STOP_ENV)
    _stopping = step < total_steps and bool(path) and step % STOP_EVERY == 0 and os.path.exists(path)
    return _stopping or _stock_should_save(step, save_freq, total_steps)


def update_last_checkpoint(checkpoint_dir):
    """The last thing a save does; a stopped run ends here."""
    _stock_update_last(checkpoint_dir)
    if _stopping:
        raise Stopped(checkpoint_dir)


_lt._preprocess_dataset_batch = preprocess_dataset_batch
_lt.save_checkpoint = save_checkpoint
_lt.should_save_checkpoint = should_save_checkpoint
_lt.update_last_checkpoint = update_last_checkpoint


def main():
    try:
        _lt.main()
    except Stopped as at:
        logging.info(f"Stopped as {os.environ[STOP_ENV]} asks, saved {at}")


if __name__ == "__main__":
    main()
