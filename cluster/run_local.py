"""Run sweep.sh's jobs on one machine without SLURM, one run per core.

bash cluster/sweep.sh | uv run python cluster/run_local.py --jobs 8

Seed 1 of every job goes first. Finished runs are skipped and interrupted ones resume, so rerun after a crash.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def parse(line):
    """[(seed, name, flags, script)] from one 'NAME=... FLAGS="..." sbatch --array=1-5 script' line"""
    tokens = shlex.split(line)
    env = dict(t.split("=", 1) for t in tokens[: tokens.index("sbatch")])
    array = next(t for t in tokens if t.startswith("--array=")).removeprefix("--array=")
    seeds = []
    for part in array.split(","):
        low, _, high = part.partition("-")
        seeds += range(int(low), int(high or low) + 1)
    return [(seed, env["NAME"], env["FLAGS"], tokens[-1]) for seed in seeds]


def finished(run):
    """the held-out evaluation is written last, so a readable one means the run is complete"""
    try:
        json.loads(Path(f"results/{run}.json").read_text())
        return True
    except (OSError, ValueError):
        return False


def run_job(job):
    seed, name, flags, script = job
    start = time.time()
    env = {**os.environ, "NAME": name, "FLAGS": flags, "SLURM_ARRAY_TASK_ID": str(seed)}
    with open(f"logs/{name}_s{seed}.log", "a") as log:
        code = subprocess.run(["bash", script], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    return code, (time.time() - start) / 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="runs at a time")
    args = ap.parse_args()
    jobs = sorted((j for line in sys.stdin if line.strip() for j in parse(line)), key=lambda j: j[0])
    todo = [j for j in jobs if not finished(f"{j[1]}_s{j[0]}")]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already finished, {args.jobs} at a time", flush=True)
    Path("logs").mkdir(exist_ok=True)

    failed = []
    pool = ThreadPoolExecutor(args.jobs)
    futures = {pool.submit(run_job, j): f"{j[1]}_s{j[0]}" for j in todo}
    try:
        for i, future in enumerate(as_completed(futures), 1):
            run, (code, minutes) = futures[future], future.result()
            print(f"[{i}/{len(todo)}] {run} {'FAILED' if code else 'done'} after {minutes:.0f} min", flush=True)
            if code:
                failed.append(run)
    finally:
        pool.shutdown(cancel_futures=True)
    if failed:
        sys.exit("failed, see logs/<run>.log: " + " ".join(failed))


if __name__ == "__main__":
    main()
