"""An evaluation folder holds the runs of one policy and one checkpoint; asked before its rows are run or skipped.

    python -m spaceai_benchmark.dp.eval_runs OUT --policy dp-touch [--checkpoint PRETRAINED_MODEL] [--seed N] [--dry-run]

The first call writes OUT/checkpoint.json: the policy and the hash its runs carry, over its checkpoint and, where
SPACEAI_DP_SAMPLER or SPACEAI_DP_RUNS ask for another policy with these weights, over that too. Every later call must name
the same two, and so must the manifest of every run in OUT/runs. A run that ended without a manifest is refused, too, unless it
failed after checkpoint.json was written. --seed must be the checkpoint's training seed. Exit 3 with the reasons when the
folder is not this policy's, 2 when there is no such checkpoint or sampler. --dry-run compares and writes nothing.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from ..runner.manifest import FILE_NAME as MANIFEST
from .policy import from_env, policy_sha256

CLAIM = "checkpoint.json"


def claim(out_dir, mine) -> bool:
    """Write the claim unless the folder has one; True when it had. Of two jobs starting together one writes it."""
    path = Path(out_dir) / CLAIM
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{CLAIM}.{os.uname().nodename}.{os.getpid()}")
    tmp.write_text(json.dumps(mine, indent=1) + "\n")
    try:
        os.link(tmp, path)
        return False
    except FileExistsError:
        return True
    finally:
        tmp.unlink()


def run_problem(run_dir, sha, claimed):
    """Why a run folder is not a run of this checkpoint, or None; a run that was stopped is run again and passes."""
    if (run_dir / MANIFEST).is_file():
        m = json.loads((run_dir / MANIFEST).read_text())
        if m.get("checkpoint_sha256") != sha:
            return f"{run_dir.name} ran {m.get('policy')} {str(m.get('checkpoint_sha256'))[:12]}"
    elif (run_dir / "run.json").is_file() or ((run_dir / "FAILED").exists() and not claimed):
        return f"{run_dir.name} does not say which checkpoint it ran"
    return None


def problems(out_dir, policy, sha=None, dry_run=False) -> list:
    """What in the folder is not of this policy and checkpoint; claims the folder when nothing is.

    A rule baseline has no checkpoint, and the hash in its manifests is of its settings: only the claim is compared.
    """
    path, mine = Path(out_dir) / CLAIM, {"policy": policy, "checkpoint_sha256": sha}
    claimed = path.is_file()
    if claimed:
        theirs = json.loads(path.read_text())
        if theirs != mine:
            return [f"it is the folder of {theirs['policy']} {str(theirs['checkpoint_sha256'])[:12]}"]
    runs = sorted((Path(out_dir) / "runs").glob("*")) if sha else []
    out = [p for p in (run_problem(r, sha, claimed) for r in runs) if p]
    if not out and not claimed and not dry_run and claim(out_dir, mine):
        return problems(out_dir, policy, sha)
    return out


def seed_problem(checkpoint, seed):
    """Why the checkpoint is not of this training seed, or None; one without train_config.json is left to the runner."""
    config = Path(checkpoint) / "train_config.json"
    got = json.loads(config.read_text()).get("seed") if config.is_file() else seed
    return None if got == seed else f"the checkpoint was trained with seed {got}, not {seed}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--checkpoint", help="the pretrained_model folder; none for a rule baseline")
    ap.add_argument("--seed", type=int, help="the training seed the folder is for")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        sha = policy_sha256(a.checkpoint, **from_env()) if a.checkpoint else None
    except (FileNotFoundError, ValueError) as exc:
        print(f"[eval-runs] {exc}")
        return 2
    wrong = seed_problem(a.checkpoint, a.seed) if sha and a.seed is not None else None
    found = [wrong] if wrong else problems(a.out_dir, a.policy, sha, a.dry_run)
    if not found:
        return 0
    more = f" and {len(found) - 5} more" if len(found) > 5 else ""
    print(f"[eval-runs] {a.out_dir} is not for {a.policy} {(sha or '')[:12]}: {'; '.join(found[:5])}{more}")
    return 3


if __name__ == "__main__":
    sys.exit(main())
