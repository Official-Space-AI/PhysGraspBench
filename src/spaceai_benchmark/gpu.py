"""The NVIDIA GPU that the simulation runs on, or a line on why there is none.

    python -m spaceai_benchmark.gpu

prints the GPUs that Warp finds, and ends with an error when it finds none. The runners ask `need` before they compute or write anything.
"""

import os
import sys


def found() -> dict:
    """The NVIDIA GPUs that Warp finds, by the name that `--device` gives them."""
    import warp as wp

    return {d.alias: d for d in wp.get_cuda_devices()}


def why_not(device) -> str | None:
    """Why no run can use `device`, in a line. None when one can, or when `device` is no GPU."""
    name = str(device)
    if not name.startswith("cuda"):
        return None
    gpus = found()
    if gpus:
        return None if name in ("cuda", *gpus) else f"no GPU {name}: Warp finds {', '.join(gpus)}"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return ("no NVIDIA GPU found" + (f" with CUDA_VISIBLE_DEVICES={visible}" if visible is not None else "")
            + ". nvidia-smi says whether the driver is loaded; after an update of the driver or of the kernel, restart the computer")


def need(device="cuda:0"):
    """Ends the command when `device` is a GPU that is not there. The line is printed here: together.py keeps only the exit code."""
    why = why_not(device)
    if why:
        print(why, file=sys.stderr)
        raise SystemExit(1)


def main():
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    need()
    for name, d in found().items():
        print(f"{name}  {d.name}, {d.total_memory / 2**30:.0f} GB")


if __name__ == "__main__":
    main()
