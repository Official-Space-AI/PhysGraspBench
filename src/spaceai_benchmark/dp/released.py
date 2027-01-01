"""Reads a released LeRobot set episode by episode, its images resized once with `frames.resize_area`, the function the policy uses at
run time. dp/convert.py makes the sets dp-vision and dp-touch train on from it.
"""

import io
from pathlib import Path

import numpy as np

from . import frames
from .policy import ACTION_KEY, IMAGE_KEYS, STATE_KEY


def decode(cell):
    """A stored image cell ({"bytes": png}) as uint8 [h, w, 3]."""
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))


def resized(cells, size):
    """The cells resized, uint8 [n, size, size, 3]; a repeated image is not done again."""
    out, last = np.empty((len(cells), size, size, 3), dtype=np.uint8), None
    for i, c in enumerate(cells):
        out[i] = out[i - 1] if c["bytes"] == last else frames.resize_area(decode(c), (size, size))
        last = c["bytes"]
    return out


class Episode:
    """Picklable reader of one episode of the source: (state [n, all], action, {image key: [n, size, size, 3]})."""

    def __init__(self, size):
        self.size = size

    def __call__(self, where):
        import pyarrow.parquet as pq

        path, index = where
        t = pq.read_table(path, columns=[STATE_KEY, ACTION_KEY, "frame_index", *IMAGE_KEYS.values()],
                          filters=[("episode_index", "==", index)])
        if t["frame_index"].to_pylist() != list(range(len(t))):
            raise ValueError(f"{path}: the rows of episode {index} are not in order")
        flat = {k: np.array(t[k].to_pylist(), dtype=np.float32).reshape(len(t), -1) for k in (STATE_KEY, ACTION_KEY)}
        return flat[STATE_KEY], flat[ACTION_KEY], {k: resized(t[k].to_pylist(), self.size) for k in IMAGE_KEYS.values()}


def files_of(root):
    """[(data file, episode index)] of every episode, in order."""
    import pyarrow.parquet as pq

    found = {}
    for path in sorted(Path(root).glob("data/chunk-*/file-*.parquet")):
        for e in np.unique(pq.read_table(path, columns=["episode_index"])["episode_index"].to_numpy()):
            if int(e) in found:
                raise ValueError(f"{root}: episode {e} is in two files")
            found[int(e)] = str(path)
    if sorted(found) != list(range(len(found))):
        raise ValueError(f"{root}: episodes are missing")
    return [(found[e], e) for e in sorted(found)]
