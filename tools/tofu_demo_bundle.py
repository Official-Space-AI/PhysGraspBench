"""Tofu demonstrations many at a time in one process (runner/together.py), from settled starts made just before.

    python tools/tofu_demo_bundle.py plan --task PG-T3 --out OUT [--size 20]          the seeds still needed, a bundle a line
    python tools/tofu_demo_bundle.py run --task PG-T3 --out OUT --limits FILE --mesh NPZ [--cards frozen/cards] --seeds SEED ...

`plan` lists, for each grade (PG-T3) or band of limits (PG-T2), the first seeds in order that make up its count when none of those
without a run is turned down; called again after a round it lists what replaces the runs turned down. So no spare runs are made.
`run` settles every seed that has no settled start yet, a process each and --settles of them at a time, then runs all the seeds
side by side, writes each verdict and moves the finished folders to OUT/runs, as tools/t3_demos.sh does for a run alone. The limit is
not in the key of a settled start: with new limits and the same cards, OUT/settled may hold links to the starts of the set before.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from spaceai_benchmark import protocol
from spaceai_benchmark.runner import demos, n21_rows

PLANS = {"PG-T2": "pgt2_full", "PG-T3": "pgt3_full"}
SOLVER = f"{protocol.SOLVER_STEPS_PER_FRAME}x{protocol.SOLVER_ITERATIONS}"


def groups(task):
    """(group of a seed or None, demonstrations wanted a group)."""
    if task == "PG-T3":
        return (lambda s: n21_rows.demo_grade(s) if n21_rows.demo_seed_used(s) else None), protocol.DEMO_COUNT_PG_T3_PER_GRADE
    return n21_rows.demo_limit_band, protocol.DEMO_COUNT_PG_T2 // (len(protocol.DEMO_LIMIT_BANDS_PG_T2) - 1)


def needed(task, turned_down, count=None):
    """The seeds that make the kept set when no other run is turned down, in seed order."""
    group, want = groups(task)
    want, have, out = count or want, {}, []
    lo, hi = protocol.demo_seed_band(task)
    for s in range(lo, hi + 1):
        g = group(s)
        if g is not None and s not in turned_down and have.get(g, 0) < want:
            have[g] = have.get(g, 0) + 1
            out.append(s)
    if len(have) < (3 if task == "PG-T3" else len(protocol.DEMO_LIMIT_BANDS_PG_T2) - 1) or min(have.values()) < want:
        raise RuntimeError(f"{task}: the seeds are used up, {have}")
    return out


def run_args(task, seed, a, out, start):
    card = n21_rows.demo_grade(seed) if task == "PG-T3" else "tofu_g3"
    return ["--card", f"{a.cards}/{card}.toml", "--mesh", str(a.mesh), "--device", "cuda:0", "--plan", PLANS[task], "--policy", "force-servo",
            "--demo-seed", str(seed), "--limits", str(a.limits), "--start-state", start, "--settled-dir", str(a.out / "settled"),
            "--cameras", "--record-video", "--save-images", "--save-render", "--jaw-motion", "even", "--solver", SOLVER, "--out", str(out)]


def settle(task, seed, a, out):
    """In a process of its own: stop after the settle, whose state goes to OUT/settled. A state that is there is only checked."""
    from spaceai_benchmark.runner import run_episode
    from spaceai_benchmark.runner.episode import run_episode as run

    s, policy, folder, _ = run_episode.prepare(run_args(task, seed, a, out, "auto"))
    s.update(settle_only=True, settle_job=None)
    run(s, policy, folder)


def settle_all(seeds, a, work, at_once):
    todo, running, bad = list(seeds), {}, []
    while todo or running:
        while todo and len(running) < at_once:
            s = todo.pop(0)
            cmd = [sys.executable, __file__, "settle", "--task", a.task, "--out", str(a.out), "--limits", str(a.limits), "--mesh", str(a.mesh),
                   "--cards", str(a.cards), "--work", str(work / f"settle-{s:05d}"), "--seeds", str(s)]
            running[s] = subprocess.Popen(cmd, stdout=open(a.out / "logs" / f"settle-{s:05d}.log", "w"), stderr=subprocess.STDOUT)
        for s in [s for s, p in running.items() if p.poll() is not None]:
            if running.pop(s).returncode:
                bad.append(s)
        time.sleep(1)
    return bad


def run(a):
    from spaceai_benchmark.runner import run_episode, together

    for d in ("runs", "logs", "settled"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    seeds = [s for s in a.seeds if not (a.out / "runs" / f"demo-{s:05d}").exists()]
    if not seeds:
        return 0
    work = a.out / "work" / f"{os.uname().nodename}-{os.getpid()}"
    work.mkdir(parents=True)
    t0 = time.time()
    bad = settle_all(seeds, a, work, a.settles)
    t1, seeds = time.time(), [s for s in seeds if s not in bad]
    print(f"[bundle] {len(seeds)} settled starts in {t1 - t0:.0f} s, failed: {bad}", flush=True)
    names = [f"demo-{s:05d}" for s in seeds]
    jobs = [run_episode.prepare(run_args(a.task, s, a, work / n, "restore"))[:3] for s, n in zip(seeds, names)]
    logs = [open(a.out / "logs" / f"{n}.log", "w", buffering=1) for n in names]
    ended = together.run_together(jobs, logs) if jobs else []
    errors = [id(r) for r in ended if isinstance(r, BaseException)]
    for n, r in zip(names, ended):
        if errors.count(id(r)) > 1:     # one error that ended every run left: the card's, not theirs, so they are made again
            bad.append(n)
            continue
        if isinstance(r, BaseException) or r is None:
            (work / n / "FAILED").write_text(repr(r))
            bad.append(n)
        else:
            demos.accept_cached(work / n, SOLVER)
        os.rename(work / n, a.out / "runs" / n)
    print(f"[bundle] {len(seeds)} runs in {time.time() - t1:.0f} s, failed: {bad}", flush=True)
    return int(bool(bad))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("plan", "run", "settle"))
    ap.add_argument("--task", choices=PLANS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limits", type=Path)
    ap.add_argument("--mesh", type=Path)
    ap.add_argument("--cards", type=Path, default=Path("frozen/cards"))
    ap.add_argument("--size", type=int, default=20)
    ap.add_argument("--settles", type=int, default=4)
    ap.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args(argv)
    if a.mode == "plan":
        verdicts = demos.read_verdicts(sorted((a.out / "runs").glob("demo-*")), SOLVER)
        ran = {int(d.name[5:]) for d in (a.out / "runs").glob("demo-*")}
        todo = [s for s in needed(a.task, {v["seed"] for v in verdicts if not v["accepted"]}) if s not in ran]
        for i in range(0, len(todo), a.size):
            print(*todo[i:i + a.size])
        return 0
    if not (a.limits and a.mesh and a.seeds):
        ap.error("run needs --limits, --mesh and seeds")
    if a.mode == "settle":
        settle(a.task, a.seeds[0], a, a.work)
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
