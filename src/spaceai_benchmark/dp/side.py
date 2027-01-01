"""The side file of a dataset, and its copy beside the weights trained on it.

dp/convert.py writes it as meta/spaceai_source.json. dp/lerobot_train.py copies it into every checkpoint, so that the policy knows its
task, its columns and the form of its action from the checkpoint alone.
"""

from pathlib import Path

SIDE_FILE = "spaceai_source.json"
INPUTS_FILE = "spaceai_inputs.json"        # as a checkpoint keeps it
JAWS = "spaceai-dp-dataset-v1"             # PG-T2 and PG-T3, where the policy moves the jaws only


def path_in(dataset) -> Path:
    return Path(dataset) / "meta" / SIDE_FILE
