"""Summarize runs: steps to a success threshold, held-out results, and base success p0 against learning speed.

uv run python analyze.py --runs runs --results results --out results/summary.csv

Runs are grouped by name without the trailing _s<seed>. Steps to threshold come from each run's eval.jsonl
(in-training evaluation, 120 episodes, so noisy). p0 is the held-out success_at_end of the BC policy the run
started from, under the run's shift, read from evaluate.py --bc outputs in --results.
"""

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import tyro

from envs import NOMINAL, describe, shift_of


@dataclass
class Args:
    runs: str = "runs"
    results: str = "results"
    threshold: float = 0.8
    """success_at_end that counts as restored"""
    out: Optional[str] = None
    """csv of one row per group"""
    plot: Optional[str] = None
    """png of p0 against steps to threshold; needs matplotlib"""


def read_curve(path):
    """(steps, success) sorted by step; a resumed run repeats steps, and the later line wins"""
    by_step = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            by_step[row["step"]] = row["success_at_end"]
    steps = sorted(by_step)
    return np.array(steps), np.array([by_step[s] for s in steps])


def steps_to(steps, success, threshold):
    """First evaluated step with success >= threshold, or None"""
    hit = np.flatnonzero(success >= threshold)
    return int(steps[hit[0]]) if len(hit) else None


def where(path):
    """paths compared across files; written relative to the directory the scripts ran in"""
    return str(Path(path).resolve())


def key(shift):
    return tuple(shift[k] for k in NOMINAL)


def load_results(results_dir):
    """Held-out evaluate.py rows: base[(bc path, shift)] for --bc runs, and per checkpoint path for --checkpoint"""
    base, ckpt = {}, defaultdict(dict)
    for path in Path(results_dir).glob("*.json"):
        data = json.loads(path.read_text())
        args = data.get("args", {})
        for row in data.get("results", []):
            if "success_at_end" not in row:
                continue
            shift = shift_of(row)
            if args.get("bc"):
                base[(where(args["bc"]), key(shift))] = row["success_at_end"]
            elif args.get("checkpoint"):
                ckpt[where(Path(args["checkpoint"]).parent)][key(shift)] = row
    return base, ckpt


def summarize(args):
    base, held_out = load_results(args.results)
    groups = defaultdict(list)
    for run in sorted(Path(args.runs).glob("*/eval.jsonl")):
        groups[re.sub(r"_s\d+$", "", run.parent.name)].append(run.parent)

    rows = []
    for name, dirs in groups.items():
        cfg = json.loads((dirs[0] / "args.json").read_text())
        shift = shift_of(cfg)
        hits, final, jerk, residual = [], [], [], []
        for d in dirs:
            steps, success = read_curve(d / "eval.jsonl")
            hits.append(steps_to(steps, success, args.threshold))
            row = held_out.get(where(d), {}).get(key(shift))
            if row:
                final.append(row["success_at_end"])
                jerk.append(row.get("jerk", np.nan))
                residual.append(row["residual_norm"])
        reached = [h for h in hits if h is not None]
        p0 = base.get((where(cfg["bc"]), key(shift))) if cfg.get("bc") else None
        rows.append(dict(
            group=name, shift=describe(shift), **shift, bc=cfg.get("bc"), residual_scale=cfg["residual_scale"],
            actor_warmup=cfg.get("actor_warmup"), seeds=len(dirs), p0=p0,
            reached=f"{len(reached)}/{len(dirs)}",
            # median over seeds, counting seeds that never reached the threshold as infinitely slow
            median_steps_to_threshold=float(np.median([h if h is not None else np.inf for h in hits])),
            held_out_success=np.mean(final) if final else None,
            held_out_success_std=np.std(final) if final else None,
            jerk=np.nanmean(jerk) if jerk else None,
            residual_norm=np.mean(residual) if residual else None,
        ))
    return rows


def fmt(v):
    if v is None:
        return "-"
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def main(args):
    rows = summarize(args)
    if not rows:
        raise SystemExit(f"no runs with eval.jsonl under {args.runs}")
    cols = ["group", "shift", "residual_scale", "p0", "reached", "median_steps_to_threshold",
            "held_out_success", "held_out_success_std", "jerk", "residual_norm"]
    widths = [max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(w) for c, w in zip(cols, widths)))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    if args.plot:
        import matplotlib.pyplot as plt

        pts = [r for r in rows if r["p0"] is not None]
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        for r in pts:
            y = r["median_steps_to_threshold"]
            label = f"{r['shift']}, a={r['residual_scale']:g}"
            if np.isfinite(y):
                ax.scatter(r["p0"], y, label=label)
            else:  # most seeds never reached the threshold: a vertical line at its p0
                ax.axvline(r["p0"], ls=":", color="gray", label=f"{label} (not reached)")
        ax.set_xlabel("BC success p0 under the shift")
        ax.set_ylabel(f"env steps to {args.threshold:.0%} success")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=200)


if __name__ == "__main__":
    main(tyro.cli(Args))
