#!/usr/bin/env python3
"""Run a policy on the frozen rows of PG-T2 or PG-T3 and score it.

    python run_benchmark.py --task PG-T2 --policy my_module:make --limits limits/limits_20261224_press.json --out runs/pg-t2/mine/seed-0

Rows run side by side in one model, `--together` of them, on every GPU of `--gpus`. The output folder gets the runs, their logs, a
format 2.1 record of each row with the run manifest beside them, and the reports of the scorers. A row whose policy raised or gave no
usable command has no record. It counts as a failure in the reports and is not run again. Started again, the command runs the rows that
have no result yet: those that were left, and those that the computer stopped, for example because the graphics card had no memory left.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from spaceai_benchmark import aggregate, freeze, frozen, limits, outside, pgb_t1_report, results, tasks  # noqa: E402
from spaceai_benchmark.dp.policy import checkpoint_sha256, from_env, policy_sha256  # noqa: E402
from spaceai_benchmark.runner.manifest import POLICY_FAILED  # noqa: E402

BUILT_IN = ("n21-fixed-width", "n21-touch-threshold", "dp-vision", "dp-touch")
SCRIPTED = "spaceai_benchmark.tofu_scripts:"    # our controllers in the slot for policies from outside; they have no weights
SHOWN = 20                                      # problems of a run that are printed


def frozen_rows(args) -> tuple:
    """The rows to run and the frozen set's hash; every file they start from is there."""
    manifest = json.loads((args.frozen / "manifest.json").read_text())
    if manifest.get("schema") != freeze.FROZEN_SET_SCHEMA:
        raise ValueError(f"{args.frozen} holds no frozen set")
    cells = {c["cell"]: c["rows_file"] for c in manifest["cells"] if c["task"] == args.task}
    if args.cell != "all" and args.cell not in cells:
        raise ValueError(f"{args.task} has no cell {args.cell}; there are {', '.join(cells)}")
    rows = [row for cell, file in cells.items() if args.cell in ("all", cell)
            for row in frozen.read_rows(args.frozen / args.task.lower() / file["file"], file)]
    unknown = set(args.rows or ()) - {row["row_id"] for row in rows}
    if unknown:
        raise ValueError(f"no such rows: {', '.join(sorted(unknown))}")
    rows = [row for row in rows if not args.rows or row["row_id"] in args.rows]
    needs_limits_of(rows, args.limits)
    for row in rows:
        for path in (args.frozen / "cards" / f"{row['card_id']}.toml", args.frozen / row["settled_state_file"],
                     args.frozen / row["arm_plan_file"]):
            if not path.is_file():
                raise ValueError(f"missing {path}: get the frozen set with python -m spaceai_benchmark.download frozen-tofu")
    return rows, manifest["frozen_set_sha256"]


def needs_limits_of(rows, path):
    """Stops when the limits file has no limit for a grade of the rows."""
    given = limits.load(path)[0]
    for species, _, grade in sorted({row["card_id"].rpartition("_") for row in rows}):
        limits.entry(given, species, grade.upper())


def row_arguments(args, row) -> list:
    """What run_episode gets for a row."""
    out = ["--frozen-row", f"{row['task']}/{row['cell']}#{row['row_id']}", "--frozen-dir", args.frozen, "--start-state", "restore",
           "--card", args.frozen / "cards" / f"{row['card_id']}.toml", "--mesh", args.mesh, "--device", "cuda:0", "--policy", args.policy,
           "--n21-limits" if args.policy.startswith("n21-") else "--limits", args.limits, "--out", args.out / "runs" / row["row_id"]]
    out += ["--checkpoint", args.checkpoint] if args.checkpoint else []
    out += ["--cameras"] if args.cameras else []
    out += ["--record-video"] if args.videos else []
    return [str(v) for v in out]


def finished(run) -> bool:
    return (run / "run.json").is_file() and json.loads((run / "run.json").read_text()).get("status") == "finished"


def exit_code(log) -> int:
    """What the log of a row that did not finish says of it (runner/together.py): POLICY_FAILED, or 1 when it does not say."""
    last = (log.read_text(errors="replace").splitlines() if log.is_file() else [""])[-1:]
    return POLICY_FAILED if last == [f"EXIT {POLICY_FAILED}"] else 1


def failed(run):
    """Why the row did not finish, from its FAILED file; None when it has none."""
    return (run / "FAILED").read_text().strip() if (run / "FAILED").is_file() else None


def has_result(run) -> bool:
    """Whether nothing is left to do for a row: it finished, or its policy failed."""
    return finished(run) or failed(run) == str(POLICY_FAILED)


def needs_gpus(gpus, env):
    """Stops when a row would find no GPU on one of `gpus`: every row would fail there, one after another."""
    for gpu in gpus:
        if not gpu:
            raise ValueError("CUDA_VISIBLE_DEVICES is empty, which hides every GPU: give it an index, or name one with --gpus")
        said = subprocess.run([sys.executable, "-m", "spaceai_benchmark.gpu"], env={**env, "CUDA_VISIBLE_DEVICES": gpu},
                              capture_output=True, text=True)
        if said.returncode:
            raise ValueError(f"GPU {gpu}: " + (said.stderr.strip() or f"exit code {said.returncode}").splitlines()[-1])


def run_rows(args, rows, env):
    """Run the rows that are left, a bundle a GPU at a time. One that its policy failed has its result; one that the computer stopped
    has none, and what there is of it is put aside."""
    left = []
    for row in rows:
        run = args.out / "runs" / row["row_id"]
        if has_result(run):
            continue
        if run.exists():
            aside = args.out / "stopped"
            aside.mkdir(exist_ok=True)
            run.rename(aside / f"{row['row_id']}-{len(list(aside.iterdir()))}")
        left.append(row)
    bundles = queue.SimpleQueue()
    for i in range(0, len(left), args.together):
        bundles.put(left[i:i + args.together])
    (args.out / "logs").mkdir(parents=True, exist_ok=True)

    def worker(gpu):
        while True:
            try:
                bundle = bundles.get_nowait()
            except queue.Empty:
                return
            print(f"GPU {gpu or 'none'}: {len(bundle)} rows from {bundle[0]['row_id']}", flush=True)
            for row in bundle:
                (args.out / "logs" / f"{row['row_id']}.log").unlink(missing_ok=True)
            jobs = "".join("\t".join([str(args.out / "logs" / f"{row['row_id']}.log"), *row_arguments(args, row)]) + "\n"
                           for row in bundle)
            with open(args.out / "logs" / f"bundle-{bundle[0]['row_id']}.log", "w") as log:
                # One CPU thread unless the caller says otherwise: more wait for each other whenever the computer does anything else.
                subprocess.run([sys.executable, "-m", "spaceai_benchmark.runner.together"], input=jobs, text=True, stdout=log, stderr=log,
                               env={"OMP_NUM_THREADS": "1", **env, "CUDA_VISIBLE_DEVICES": gpu})
            for row in bundle:
                run = args.out / "runs" / row["row_id"]
                if not finished(run):
                    run.mkdir(parents=True, exist_ok=True)
                    log = args.out / "logs" / f"{row['row_id']}.log"
                    code = exit_code(log)
                    (run / "FAILED").write_text(f"{code}\n")
                    print(f"{row['row_id']} {'failed, by its policy' if code == POLICY_FAILED else 'was stopped'}, see {log}", flush=True)

    with ThreadPoolExecutor(len(args.gpus)) as pool:
        list(pool.map(worker, args.gpus))


def export(args, rows, env) -> list:
    """The record of every finished row; what went wrong, a line each."""
    records = args.out / aggregate.RECORDS
    records.mkdir(exist_ok=True)

    def one(row):
        run, record = args.out / "runs" / row["row_id"], records / f"{row['row_id']}.parquet"
        if not finished(run):
            why = ("the policy failed, which counts as a failure" if failed(run) == str(POLICY_FAILED) else
                   "did not finish and is not in the rates; the same command runs it again")
            return f"{row['row_id']}: {why}"
        if record.exists():
            return None
        command = [sys.executable, ROOT / "tools/runner_to_record.py", run, "--settled-file", args.frozen / row["settled_state_file"],
                   "--mesh", args.mesh, "--runner-commit", args.commit, "--export-commit", args.commit, "--frozen-dir", args.frozen,
                   "--out", record]
        if args.videos:
            (args.out / "frames").mkdir(exist_ok=True)
            command += ["--frames-out", args.out / "frames" / f"{row['row_id']}.parquet"]
        with open(args.out / "logs" / f"{row['row_id']}.record.log", "w") as log:
            if subprocess.run([str(c) for c in command], stdout=log, stderr=log, env=env).returncode:
                return f"{row['row_id']}: no record, see {log.name}"
        return None

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        problems = [p for p in pool.map(one, rows) if p]
    runs = [args.out / "runs" / row["row_id"] for row in rows]
    manifests = {(run / "run_manifest.json").read_text() for run in runs
                 if finished(run) or (failed(run) == str(POLICY_FAILED) and (run / "run_manifest.json").is_file())}
    if len(manifests) != 1:
        return problems + [f"the runs have {len(manifests)} different run manifests, a score needs one"]
    (records / "run_manifest.json").write_text(manifests.pop())
    return problems


def score(args) -> dict:
    """The reports of the task's scorer and of PG-T1 on the records there are and on the rows whose policy failed, which have none."""
    records = args.out / aggregate.RECORDS
    scorer = aggregate.REPORTS[args.task]
    release = aggregate.release_block(args.task, args.frozen, args.limits)
    report, episodes = scorer.score_run(records, args.limits, args.frozen, release, allow_partial=True,
                                        failed=aggregate.failed_by_policy(args.out / aggregate.RUNS, args.task, args.frozen))
    # PG-T1 scores the carry once for a start, so the rows of a cell it does not read are left out.
    read = {c.rows_from for c in tasks.PG_T1.cells}
    other = {e["record"] for e in episodes if (args.task, e["cell"]) not in read}
    motion, motion_episodes = pgb_t1_report.score_records((p for p in sorted(records.glob("*.parquet")) if p.name not in other),
                                                          frozen_dir=args.frozen, allow_partial=True,
                                                          failed=pgb_t1_report.failed_rows(args.task, report["policy_failed"]))
    for name, body, lines in ((scorer.REPORT_FILE, report, episodes), ("pgb_t1_report.json", motion, motion_episodes)):
        (args.out / name).write_text(json.dumps(body, indent=2) + "\n")
        (args.out / name.replace("_report.json", "_episodes.jsonl")).write_text(
            "".join(json.dumps(e) + "\n" for e in (*lines, *body["policy_failed"])))
    return report


def weights_sha256(args):
    """The sha256 of the policy's weights: those of --checkpoint, with the sampler and the steps a prediction answers where the environment
    asks for others than the weights' own, or those SPACEAI_POLICY names (lerobot_model.py). None for a policy that has neither."""
    if args.checkpoint:
        return policy_sha256(args.checkpoint, **from_env())
    named = os.environ.get("SPACEAI_POLICY")
    if not named or not outside.is_outside(args.policy) or args.policy.startswith(SCRIPTED):
        return None
    return checkpoint_sha256(named)


def run(args) -> int:
    rows, set_sha = frozen_rows(args)
    if args.dry_run:
        for row in rows:
            print(" ".join(row_arguments(args, row)))
        return 0
    env = {**os.environ, "SPACEAI_BENCH_COMMIT": args.commit,
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.getcwd(), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    pinned = {"task": args.task, "policy": args.policy, "commit": args.commit, "frozen_set_sha256": set_sha,
              "limits_sha256": limits.load(args.limits)[1], "mesh_sha256": frozen.file_sha256(args.mesh),
              "checkpoint_sha256": weights_sha256(args)}
    if not all(has_result(args.out / "runs" / row["row_id"]) for row in rows):
        needs_gpus(args.gpus, env)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin = args.out / "evaluation.json"
        was = json.loads(pin.read_text()) if pin.exists() else pinned
        if was != pinned:
            other = ", ".join(sorted(k for k in {*was, *pinned} if was.get(k) != pinned.get(k)))
            raise ValueError(f"{args.out} belongs to another evaluation: other {other}. Give this one a folder of its own")
        pin.write_text(json.dumps(pinned, indent=2) + "\n")
        run_rows(args, rows, env)
        problems = export(args, rows, env)
        report = score(args)
    for r in report["run_refusals"]:
        problems.append(r["detail"])
    for r in report["refused_records"]:
        problems.append(f"{r['row_id']}: refused, {r['detail']}")
    for name, cell in report["cells"].items():
        lost = cell["failure_classes"].get(results.POLICY_ERROR)
        print(f"{args.task} {name}: {cell['successes']} successes of {cell['rows_scored']} rows scored, {cell['rows_frozen']} in the cell"
              + (f"; the policy itself failed in {lost}" if lost else ""))
    passed = report["starts_passed"]
    if passed["starts"]:
        print(f"{args.task} start settings: {passed['passed']} of {passed['starts']} Train starts pass in all of their "
              f"{passed['rows_per_start']} rows")
    episodes = aggregate.REPORTS[args.task].REPORT_FILE.replace("_report.json", "_episodes.jsonl")
    print(f"the verdict and the forces of every row are in {args.out / episodes}")
    if problems:
        print(f"{len(problems)} problems" + (f", the first {SHOWN}:" if len(problems) > SHOWN else ":"))
        print("\n".join(problems[:SHOWN]))
    return int(bool(problems))


def head() -> tuple:
    """The commit of this checkout, and what git says when it names none: a downloaded archive, or a folder of another user."""
    try:
        said = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:
        return "", "git is not installed"
    return ("", said.stderr.strip()) if said.returncode else (said.stdout.strip(), "")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--task", choices=aggregate.REPORTS, required=True)
    p.add_argument("--cell", default="all", help="one cell of the task (default: all)")
    p.add_argument("--rows", nargs="+", metavar="ROW", help="only these rows, for a try")
    p.add_argument("--policy", required=True, help=f"module:function of your own policy (docs/your_policy.md), or {', '.join(BUILT_IN)}")
    p.add_argument("--checkpoint", type=Path, help="dp-vision, dp-touch: the checkpoint folder")
    p.add_argument("--frozen", type=Path, default=ROOT / "frozen")
    p.add_argument("--limits", type=Path, required=True)
    p.add_argument("--mesh", type=Path, default=ROOT / "src/spaceai_benchmark/data/meshes/tofu_piece.npz")
    p.add_argument("--out", type=Path, required=True, help="<runs>/<model name>/seed-<training seed>")
    p.add_argument("--gpus", help="NVIDIA GPU indices, comma separated (default: the first of CUDA_VISIBLE_DEVICES, or 0)")
    p.add_argument("--together", type=int, default=30, help="rows side by side on a GPU; fewer need less memory")
    p.add_argument("--no-cameras", dest="cameras", action="store_false", help="your policy reads no images")
    p.add_argument("--videos", action="store_true", help="keep the videos of both cameras (needs ffmpeg with libsvtav1)")
    p.add_argument("--commit", help="the commit of this code, when it is not a git checkout")
    p.add_argument("--dry-run", action="store_true", help="print the arguments of every row and run nothing")
    args = p.parse_args()
    for name in ("frozen", "limits", "mesh", "out", "checkpoint"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    learned = args.policy.startswith("dp-")
    if args.policy not in BUILT_IN and not outside.is_outside(args.policy):
        p.error(f"--policy is module:function or one of {', '.join(BUILT_IN)}")
    if learned != bool(args.checkpoint):
        p.error("dp-vision and dp-touch need --checkpoint, and no other policy takes one")
    args.cameras = args.videos or learned or (args.cameras and outside.is_outside(args.policy))
    if args.gpus is None:       # a GPU that the environment hides is not ours to take
        args.gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[:1]
    else:
        args.gpus = args.gpus.split(",")
        if not all(g.isdigit() for g in args.gpus) or len(set(args.gpus)) != len(args.gpus):
            p.error("--gpus needs GPU indices, comma separated, each once")
    if not args.commit:
        args.commit, why = head()
        if not args.commit:
            p.error(f"name the commit or the release of this code with --commit, for git gives none: {why}")
    try:
        return run(args)
    except (OSError, ValueError, KeyError, frozen.FrozenSetChanged) as exc:
        print("benchmark:", exc.args[0] if isinstance(exc, KeyError) else exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
