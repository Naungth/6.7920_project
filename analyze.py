"""Summarize runs: steps to a success threshold, held-out results, and base success p0 against learning speed.

uv run python analyze.py --runs runs --results results --out results/summary.csv --methods results/methods.csv

--methods writes the held-out success of every method on every instance, one row per instance: the scripted
controller, BC, BC retrained on shifted demos, BC + residual PPO, and PPO from scratch with each reward. For each
PPO method, <method>_zeroshot is the policy trained at nominal deployed on the instance without further training
(experiments.sh transfer), against <method>, the policy trained on the instance.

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
    methods: Optional[str] = None
    """csv of held-out success per instance and method"""
    bc: str = "runs/bc.pt"
    """the nominal BC policy; evaluate.py --bc results for any other checkpoint count as BC on shifted demos"""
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


# method of a run group or baseline, in table and figure order
METHODS = ("scripted", "bc", "retrain", "residual", "scratch", "eng_scratch", "eng_residual")
METHOD_NAMES = dict(scripted="Scripted", bc="BC alone", retrain="BC on shifted demos", residual="BC + residual PPO",
                    scratch="PPO from scratch", eng_scratch="PPO from scratch, engineered",
                    eng_residual="BC + residual PPO, engineered")
PPO_METHODS = ("residual", "scratch", "eng_scratch", "eng_residual")


def method_of(cfg):
    """the method of a ppo.py run from its args.json: residual or scratch (sparse reward), eng_residual or
    eng_scratch (the engineered setup, recognized by its curriculum), else the reward of another from-scratch
    pilot (dense, staged, push), which tables and figures leave out"""
    if cfg.get("curriculum"):
        return "eng_residual" if cfg.get("bc") else "eng_scratch"
    if cfg.get("bc"):
        return "residual"
    reward = cfg.get("reward", "sparse")
    return "scratch" if reward == "sparse" else reward


def load_baselines(results_dir, bc):
    """baselines[method][shift key] = evaluate.py row, for the scripted controller, BC (bc) and any other BC (retrain)"""
    baselines = defaultdict(dict)
    for path in Path(results_dir).glob("*.json"):
        data = json.loads(path.read_text())
        a = data.get("args", {})
        for row in data.get("results", []):
            if a.get("scripted"):
                baselines["scripted"][key(shift_of(row))] = row
            elif a.get("bc"):
                baselines["bc" if where(a["bc"]) == where(bc) else "retrain"][key(shift_of(row))] = row
    return baselines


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
            group=name, method=method_of(cfg), shift=describe(shift), **shift, bc=cfg.get("bc"),
            residual_scale=cfg["residual_scale"], reward=cfg.get("reward", "sparse"),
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


def zero_shot(results_dir):
    """zero[(method, shift key)] = held-out success of each seed's policy trained at nominal, deployed under the
    shift without training (ablations left out)"""
    zero = defaultdict(list)
    for d, rows in load_results(results_dir)[1].items():
        config = Path(d) / "args.json"
        if Path(d).name.startswith("abl_") or not config.exists():
            continue
        cfg = json.loads(config.read_text())
        if shift_of(cfg) == NOMINAL:
            for k, row in rows.items():
                if k != key(NOMINAL):  # at nominal it is the trained policy itself
                    zero[(method_of(cfg), k)].append(row["success_at_end"])
    return zero


def method_table(args, rows):
    """One row per instance with a BC baseline, easiest first: held-out success of each method (runs: mean and std
    over seeds; ablations left out), then each PPO method trained at nominal and deployed zero-shot"""
    baselines = load_baselines(args.results, args.bc)
    zero = zero_shot(args.results)
    runs = {(r["method"], key(shift_of(r))): r for r in rows
            if not r["group"].startswith("abl_") and r["held_out_success"] is not None}
    table = []
    for k in sorted(baselines["bc"], key=lambda k: -baselines["bc"][k]["success_at_end"]):
        row = dict(instance=describe(dict(zip(NOMINAL, k))))
        for m in METHODS:
            if m in ("scripted", "bc", "retrain"):  # one evaluate.py result, not seeds
                b = baselines[m].get(k)
                row[m], row[f"{m}_std"], row[f"{m}_n"] = (b["success_at_end"], None, 1) if b else (None, None, 0)
            else:
                r = runs.get((m, k))
                row[m], row[f"{m}_std"] = (r["held_out_success"], r["held_out_success_std"]) if r else (None, None)
                row[f"{m}_n"] = r["seeds"] if r else 0
        for m in PPO_METHODS:
            z = zero.get((m, k), [])
            row[f"{m}_zeroshot"], row[f"{m}_zeroshot_std"] = (np.mean(z), np.std(z)) if z else (None, None)
            row[f"{m}_zeroshot_n"] = len(z)
        table.append(row)
    return [m for m in METHODS if any(r[m] is not None for r in table)], table


def fmt(v):
    if v is None:
        return "-"
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def main(args):
    rows = summarize(args)
    if not rows:
        raise SystemExit(f"no runs with eval.jsonl under {args.runs}")
    cols = ["group", "method", "shift", "residual_scale", "p0", "reached", "median_steps_to_threshold",
            "held_out_success", "held_out_success_std", "jerk", "residual_norm"]
    widths = [max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(w) for c, w in zip(cols, widths)))

    methods, table = method_table(args, rows)
    if table:
        print("\nheld-out success at episode end (runs: mean ± std over seeds)")
        cells = [[r["instance"]] + [("-" if r[m] is None else f"{r[m]:.3f}" +
                                     (f" ± {r[f'{m}_std']:.3f}" if r[f"{m}_std"] is not None else ""))
                                    for m in methods] for r in table]
        header = ["instance"] + list(methods)
        widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(header)]
        print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
        for c in cells:
            print("  ".join(x.ljust(w) for x, w in zip(c, widths)))
        zs = [m for m in PPO_METHODS if any(r[f"{m}_zeroshot"] is not None for r in table)]
        if zs:
            print("\nzero-shot: trained at nominal, deployed on the instance (mean ± std over seeds) / trained on it")
            cells = [[r["instance"]] + [("-" if r[f"{m}_zeroshot"] is None else
                                         f"{r[f'{m}_zeroshot']:.3f} ± {r[f'{m}_zeroshot_std']:.3f}") +
                                        ("" if r[m] is None else f" / {r[m]:.3f}") for m in zs] for r in table]
            header = ["instance"] + zs
            widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(header)]
            print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
            for c in cells:
                print("  ".join(x.ljust(w) for x, w in zip(c, widths)))
        if args.methods:
            Path(args.methods).parent.mkdir(parents=True, exist_ok=True)
            with open(args.methods, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)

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
