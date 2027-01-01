"""lerobot-train for the standard track of the grasp tasks: as dp/lerobot_train.py, and the model never gets the touch columns.

    python -m spaceai_benchmark.dp.lerobot_train_standard <the lerobot-train flags>

The public demonstrations have the reading of each jaw as two columns of the state. This entry point takes both off the description
of the data, off its statistics and off every batch, so the checkpoint has a state without them, and the runner sees from it that
the policy reads no touch.
"""

from . import frames
from . import lerobot_train as entry
from .policy import STATE_KEY

_stock_datasets = entry._lt.make_train_eval_datasets
_with_action_axis = entry._lt._preprocess_dataset_batch
_stay = []  # the state columns that stay, by their place; drop_touch finds them


def drop_touch(dataset):
    """Describe a dataset without the touch columns; its rows still have them until `preprocess_dataset_batch`."""
    feature = dataset.meta.features[STATE_KEY]
    names = feature["names"]
    _stay[:] = [i for i, name in enumerate(names) if name not in frames.TOUCH_NAMES]
    if len(names) - len(_stay) != len(frames.TOUCH_NAMES):
        raise ValueError(f"the state of {dataset.repo_id} has no {', '.join(frames.TOUCH_NAMES)}: {names}")
    feature.update(shape=(len(_stay),), names=[names[i] for i in _stay])
    stats = dataset.meta.stats[STATE_KEY]
    stats.update({k: v[_stay] for k, v in stats.items() if k != "count"})
    return dataset


def make_train_eval_datasets(cfg):
    return tuple(d if d is None else drop_touch(d) for d in _stock_datasets(cfg))


def preprocess_dataset_batch(batch, camera_keys, rename_map, preprocessor):
    batch[STATE_KEY] = batch[STATE_KEY][..., _stay]
    return _with_action_axis(batch, camera_keys, rename_map, preprocessor)


def main():
    entry._lt.make_train_eval_datasets = make_train_eval_datasets
    entry._lt._preprocess_dataset_batch = preprocess_dataset_batch
    entry.main()


if __name__ == "__main__":
    main()
