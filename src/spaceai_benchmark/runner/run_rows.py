"""Run episodes one after another in one process, so imports, kernels and policy weights load once.

    python -m spaceai_benchmark.runner.run_rows < jobs

A job is one line, tab separated: the log file, then the arguments of `run_episode`. It runs as
`python -m spaceai_benchmark.runner.run_episode ARGUMENTS > LOG 2>&1` would, and its exit code is printed as one line.
After a job that fails the process ends, so the next row starts in a clean one (tools/dp_eval_shard.sh starts it).
"""

import gc
import os
import sys
import traceback


def run_job(log, args, main):
    """One run_episode call with everything it prints, C libraries included, in `log`; returns its exit code."""
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    for std in (1, 2):
        os.dup2(fd, std)
    os.close(fd)
    code = 0
    try:
        main(args)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
    except Exception:
        traceback.print_exc()
        code = 1
    gc.collect()  # the scene, its records and the CUDA graph go before the next row builds its own
    sys.stdout.flush()
    sys.stderr.flush()
    return code


def main(run=None) -> int:
    if run is None:
        from .run_episode import main as run
    # The jobs and the answers keep the pipes; what a row starts gets neither.
    jobs, answers = os.fdopen(os.dup(0)), os.fdopen(os.dup(1), "w")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    for line in jobs:
        log, *args = line.rstrip("\n").split("\t")
        code = run_job(log, args, run)
        print(code, file=answers, flush=True)
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
