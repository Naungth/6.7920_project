"""Report figures from runs/ and results/; rerun after more experiments finish.

uv run python plots.py --out figures

success     held-out success of every method per instance, easy to hard
baselines   BC and scripted success per instance, easy to hard (the p0 of each instance)
curves      held-out-style learning curves per instance: residual, from scratch, BC and scripted references
p0_gain     BC success p0 against what residual PPO adds, one point per instance
jerk        motion quality per instance and method
transfer    each PPO method trained at nominal and deployed zero-shot on a shift, against trained on the shift
method      diagram of the residual policy in the control loop
pipeline    diagram of the experiment, from demos to the analysis
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tyro
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from analyze import METHOD_NAMES, METHODS, PPO_METHODS, key, load_baselines, method_of, read_curve, where
from envs import describe, shift_of

# fixed per method, never by rank. In METHODS order (bc, retrain, residual, scratch, eng_scratch, eng_residual;
# scripted is the
# gray reference) every adjacent pair passes the dataviz validator in light mode: CVD dE >= 11.8, normal-vision >= 23.8
COLOR = dict(scripted="#8a8984", bc="#00b894", retrain="#f2a600", residual="#257de0", scratch="#f47230",
             eng_scratch="#6a4ce2", eng_residual="#ee7fac")
LABEL = METHOD_NAMES
LINE = dict(residual="-", scratch="--", eng_scratch=(0, (4, 1.5, 1, 1.5)), eng_residual=(0, (1, 1)))
SHORT = dict(residual="residual", scratch="scratch", eng_scratch="eng. scratch", eng_residual="eng. residual")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


@dataclass
class Args:
    runs: str = "runs"
    results: str = "results"
    bc: str = "runs/bc.pt"
    """the nominal BC policy; evaluate.py --bc results for any other checkpoint count as BC on shifted demos"""
    out: str = "figures"
    formats: tuple[str, ...] = ("pdf", "png")


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.dpi": 220, "font.family": "DejaVu Sans",
    })


def save(fig, out, name, formats):
    for fmt in formats:
        fig.savefig(Path(out) / f"{name}.{fmt}")
    plt.close(fig)
    print(f"wrote {out}/{name}.{{{','.join(formats)}}}")


# ---------- data ----------

def load(args):
    """baselines[method][shift key] = row; runs[group] = dict(kind, shift, curves, held_out rows)"""
    baselines, held_out = load_baselines(args.results, args.bc), {}
    for path in Path(args.results).glob("*.json"):
        data = json.loads(path.read_text())
        if ckpt := data.get("args", {}).get("checkpoint"):
            for row in data.get("results", []):
                held_out[(where(Path(ckpt).parent), key(shift_of(row)))] = row

    runs = {}
    for curve in sorted(Path(args.runs).glob("*/eval.jsonl")):
        d = curve.parent
        cfg = json.loads((d / "args.json").read_text())
        group = re.sub(r"_s\d+$", "", d.name)
        shift = shift_of(cfg)
        g = runs.setdefault(group, dict(kind=method_of(cfg), shift=shift, alpha=cfg["residual_scale"],
                                        curves=[], final=[], transfer=defaultdict(list)))
        g["curves"].append(read_curve(curve))
        for (where_, k), row in held_out.items():
            if where_ == where(d):  # the run's own shift, or deployed zero-shot on another (experiments.sh transfer)
                (g["final"] if k == key(shift) else g["transfer"][k]).append(row)
    return baselines, runs


def instances(baselines):
    """shift keys with a BC baseline, easiest (highest BC success) first"""
    keys = list(baselines["bc"])
    return sorted(keys, key=lambda k: -baselines["bc"][k]["success_at_end"])


def label_of(k):
    return describe(dict(zip(shift_of({}), k)))


def main_groups(runs):
    """the residual and scratch group per instance, skipping ablations (abl_*)"""
    out = defaultdict(dict)
    for name, g in runs.items():
        if not name.startswith("abl_"):
            out[key(g["shift"])][g["kind"]] = g
    return out


# ---------- figures ----------

def spread(ys, gap):
    """label positions near ys, in the same order, at least gap apart"""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    shift = (out - np.array(ys)).mean()  # recentre, so the labels stay next to their marks
    return out - shift if shift > 0 else out


def fig_success(baselines, runs, args):
    """every method's held-out success per instance: baselines with a 95% CI, runs as mean and range over seeds"""
    ks = instances(baselines)
    groups = main_groups(runs)
    methods = [m for m in METHODS if baselines.get(m) or any(m in groups.get(k, {}) for k in ks)]
    h = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(4.6, (h * 1.15 * len(methods) + 0.2) * len(ks) * 0.75 + 0.9))
    y = np.arange(len(ks))
    for i, m in enumerate(methods):
        yy = y + (i - (len(methods) - 1) / 2) * h
        for k, yv in zip(ks, yy):
            if m in ("scripted", "bc", "retrain"):
                r = baselines[m].get(k)
                if not r:
                    continue
                v, lo, hi = r["success_at_end"], *r["ci95"]
            else:
                g = groups.get(k, {}).get(m)
                if not g or not g["final"]:
                    continue
                f = np.array([x["success_at_end"] for x in g["final"]])
                v, lo, hi = f.mean(), f.min(), f.max()
            ax.barh(yv, v, h * 0.82, color=COLOR[m], label=LABEL[m] if k == ks[0] else None)
            ax.plot([lo, hi], [yv, yv], color=INK, lw=0.6)
            ax.text(max(hi, v) + 0.012, yv, f"{v:.2f}", va="center", fontsize=5.5, color=MUTED)
    ax.set_yticks(y, [label_of(k) for k in ks])
    ax.set_ylim(len(ks) - 0.5, -0.5)
    ax.set_xlim(0, 1.1)
    ax.axvline(0.8, color=MUTED, lw=0.6, alpha=0.6)
    ax.set_xlabel("held-out success at episode end (500 episodes)")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
    fig.text(0.01, -0.02, "Whiskers: 95% CI for the scripted controller and BC (one policy); min to max over seeds for "
             "PPO (mean of 5 seeds). Gray line: 80% target. Instances sorted by BC success.", fontsize=5.5,
             color=MUTED, wrap=True)
    save(fig, args.out, "success", args.formats)


def fig_baselines(baselines, args):
    ks = instances(baselines)
    methods = [m for m in ("bc", "retrain", "scripted") if baselines[m]]
    fig, ax = plt.subplots(figsize=(3.4, (0.14 * len(methods) + 0.08) * len(ks) + 0.8))
    y = np.arange(len(ks))
    h = 0.8 / len(methods) - 0.04
    for i, m in enumerate(methods):
        rows = [baselines[m].get(k) for k in ks]
        vals = np.array([r["success_at_end"] if r else np.nan for r in rows])
        lo = np.array([r["ci95"][0] if r else np.nan for r in rows])
        hi = np.array([r["ci95"][1] if r else np.nan for r in rows])
        yy = y + (i - (len(methods) - 1) / 2) * (h + 0.04)
        ax.barh(yy, vals, h, color=COLOR[m], label=LABEL[m])
        ax.errorbar(vals, yy, xerr=[vals - lo, hi - vals], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
        for v, yv, top in zip(vals, yy, hi):
            if np.isfinite(v):
                ax.text(top + 0.015, yv, f"{v:.2f}", va="center", fontsize=6, color=MUTED)
    ax.set_yticks(y, [label_of(k) for k in ks])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("held-out success at episode end (95% CI)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(methods))
    save(fig, args.out, "baselines", args.formats)


def mean_curve(curves):
    """mean and min/max of success over seeds, on the steps every seed evaluated"""
    common = sorted(set.intersection(*(set(s.tolist()) for s, _ in curves)))
    ys = np.array([[dict(zip(s.tolist(), v))[t] for t in common] for s, v in curves])
    return np.array(common), ys.mean(0), ys.min(0), ys.max(0)


def fig_curves(baselines, runs, args):
    groups = main_groups(runs)
    ks = [k for k in instances(baselines) if k in groups] or list(groups)
    if not ks:
        return
    cols = min(3, len(ks))
    rows = -(-len(ks) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols + 0.3, 1.9 * rows + 0.5), sharey=True, squeeze=False)
    for ax, k in zip(axes.flat, ks):
        last_x, ends = 0, []
        for kind in LINE:
            g = groups[k].get(kind)
            if not g:
                continue
            x, m, lo, hi = mean_curve(g["curves"])
            x = x / 1e6
            last_x = max(last_x, x[-1])
            ax.fill_between(x, lo, hi, color=COLOR[kind], alpha=0.15, lw=0)
            ax.plot(x, m, ls=LINE[kind], color=COLOR[kind], lw=1.5)
            ends.append((x[-1], m[-1], f" {SHORT[kind]} (n={len(g['curves'])})"))
            if g["final"]:  # held-out score at the end, from evaluate.py
                f = np.mean([r["success_at_end"] for r in g["final"]])
                ax.plot(x[-1], f, "o", ms=4, color=COLOR[kind], mec="white", mew=0.8)
        for (xe, _, text), ye in zip(ends, spread([e[1] for e in ends], 0.1)):
            ax.text(xe, ye, text, color=INK, fontsize=6, va="center")
        # labels at opposite ends, so they cannot collide when the two lines coincide
        refs = [(m, ls, r["success_at_end"]) for m, ls in (("bc", "-."), ("scripted", ":"))
                if (r := baselines[m].get(k)) is not None]
        for (m, ls, v), yl in zip(refs, spread([v + 0.035 for _, _, v in refs], 0.07)):
            ax.axhline(v, ls=ls, color=COLOR[m], lw=1.1)
            # left half only, so the labels never meet the run labels at the right end of the curves
            ax.text(0.01, yl, LABEL[m], transform=ax.get_yaxis_transform(), fontsize=6, color=INK, va="center")
        ax.axhline(0.8, color=MUTED, lw=0.6, alpha=0.6)
        ax.set_title(label_of(k), color=INK)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, last_x * 1.5 or 1)
    for ax in axes.flat[len(ks):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("success at episode end")
    for ax in axes[-1]:
        ax.set_xlabel("env steps (M)")
    fig.text(0.01, -0.04, "Lines: in-training eval (separate episodes, not the held-out set; compare with their own start), "
             "mean and range over seeds.\nDots and reference lines: held-out eval (500 episodes). Gray line: 80% target.",
             fontsize=6, color=MUTED)
    fig.tight_layout()
    save(fig, args.out, "curves", args.formats)


def fig_p0_gain(baselines, runs, args):
    pts = []
    for k, g in main_groups(runs).items():
        r = g.get("residual")
        if r and r["final"] and k in baselines["bc"]:
            p0 = baselines["bc"][k]["success_at_end"]
            final = np.array([x["success_at_end"] for x in r["final"]])
            pts.append((p0, final.mean(), final.min(), final.max(), label_of(k)))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls=":")
    ax.text(0.97, 0.93, "no gain", rotation=45, ha="right", fontsize=6, color=MUTED)
    ax.axhline(0.8, color=MUTED, lw=0.6, alpha=0.6)
    pts = sorted(pts)
    for p0, m, lo, hi, name in pts:
        ax.plot([p0, p0], [lo, hi], color=COLOR["residual"], lw=1)
        ax.plot(p0, m, "o", ms=6, color=COLOR["residual"], mec="white", mew=1)
    # labels in a column right of the cluster, spread apart, with a thin leader to each point
    for (p0, m, _, _, name), yl in zip(pts, spread([p[1] for p in pts], 0.045)):
        ax.annotate(name, (p0, m), xytext=(p0 + 0.1, yl), fontsize=6, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.4, shrinkA=0, shrinkB=3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("BC success p0 under the shift")
    ax.set_ylabel("BC + residual PPO, held-out success")
    ax.set_title("Does the prior decide what the residual can recover?", color=INK)
    save(fig, args.out, "p0_gain", args.formats)


def fig_jerk(baselines, runs, args):
    ks = instances(baselines)
    groups = main_groups(runs)
    methods = [m for m in METHODS if baselines.get(m) or any(m in g for g in groups.values())]
    fig, ax = plt.subplots(figsize=(3.4, 0.3 * len(ks) + 0.8))
    for i, m in enumerate(methods):
        for j, k in enumerate(ks):
            if m in ("bc", "retrain", "scripted"):
                r = baselines[m].get(k)
                v = r and r.get("jerk")
            else:
                g = groups.get(k, {}).get(m)
                v = g and g["final"] and np.mean([x["jerk"] for x in g["final"]])
            if v:
                ax.plot(v, j + (i - (len(methods) - 1) / 2) * 0.13, "o", ms=4.5, color=COLOR[m], mec="white", mew=0.6)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLOR[m], label=LABEL[m]) for m in methods]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_yticks(range(len(ks)), [label_of(k) for k in ks])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("jerk: mean ||a(t) - 2a(t-1) + a(t-2)||, lower is smoother")
    ax.grid(axis="y", visible=False)
    save(fig, args.out, "jerk", args.formats)


# ---------- diagrams ----------

def box(ax, xy, w, h, text, face="#ffffff", edge=MUTED, bold=False, size=7.5):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=face, ec=edge, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, a, b, text=None, color=MUTED, rad=0.0, offset=(0, 0.08), ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=color, lw=1,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text, ha="center", fontsize=6.5,
                color=INK)


def fig_method(args):
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(-0.75, 4.1)
    ax.axis("off")
    blue_bg, green_bg, gray_bg = "#e6effa", "#e3f5ee", "#f2f2f0"

    box(ax, (0.1, 1.55), 1.6, 1.0, "state $s_t$\nblock, gripper,\ngoal $g$", gray_bg)
    box(ax, (2.45, 2.75), 2.3, 0.95, "BC policy $\\pi_{BC}$\n(frozen; nominal demos)", green_bg, COLOR["bc"], size=7)
    box(ax, (2.45, 0.35), 2.3, 0.95, "residual $\\pi_\\theta$\n(PPO; zero-init head)", blue_bg, COLOR["residual"], True,
        size=7)
    ax.add_patch(plt.Circle((5.65, 2.05), 0.25, fc="white", ec=MUTED, lw=1))
    ax.text(5.65, 2.05, "+", ha="center", va="center", fontsize=11, color=INK)
    box(ax, (6.45, 1.6), 1.25, 0.9, "clip to\n$[-1, 1]^4$", gray_bg)
    box(ax, (8.45, 1.35), 1.85, 1.4, "FetchPush,\nshifted dynamics\n$P_k$: friction, mass,\nnoise, delay", gray_bg,
        size=7)

    arrow(ax, (1.7, 2.3), (2.45, 3.2))
    arrow(ax, (1.7, 1.8), (2.45, 0.85))
    arrow(ax, (3.6, 2.75), (3.6, 1.3), "$a^{BC}_t$ (input)", offset=(0.55, 0), ls="--")
    arrow(ax, (4.75, 3.2), (5.5, 2.25), "$a^{BC}_t$", offset=(0.2, 0.15))
    arrow(ax, (4.75, 0.85), (5.5, 1.85), "$\\alpha\\, u_t$", offset=(0.25, -0.2))
    arrow(ax, (5.9, 2.05), (6.45, 2.05))
    arrow(ax, (7.7, 2.05), (8.45, 2.05), "$a_t$", offset=(0, 0.12))
    # feedback runs below everything: environment -> down -> left -> up into the state
    ax.plot([9.37, 9.37, 0.9], [1.35, -0.4, -0.4], color=MUTED, lw=1)
    arrow(ax, (0.9, -0.4), (0.9, 1.55))
    ax.text(5.1, -0.32, "$s_{t+1}$,  $r_t = -\\mathbb{1}[\\,\\|p^{block}_{t+1} - g\\| > 5\\,cm\\,]$", ha="center",
            fontsize=6.5, color=INK)
    ax.text(5.2, 3.95, "$a_t = \\mathrm{clip}(\\pi_{BC}(s_t) + \\alpha u_t)$,  $u_t \\sim \\pi_\\theta(\\cdot \\mid s_t, "
            "\\pi_{BC}(s_t))$.  At init $u_t \\approx 0$, so training starts at $\\pi_{BC}$.",
            ha="center", fontsize=7, color=INK)
    save(fig, args.out, "method", args.formats)


def fig_pipeline(args):
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 3.7)
    ax.axis("off")
    blue_bg, green_bg, orange_bg, gray_bg = "#e6effa", "#e3f5ee", "#fdeee7", "#f2f2f0"

    box(ax, (0.05, 2.45), 1.6, 0.9, "scripted\ncontroller", gray_bg)
    box(ax, (2.05, 2.45), 1.6, 0.9, "100 demos\nnominal", gray_bg)
    box(ax, (4.05, 2.45), 1.5, 0.9, "BC\n$\\pi_{BC}$", green_bg, COLOR["bc"])
    box(ax, (6.1, 2.45), 1.9, 0.9, "deploy on each\nshifted instance $k$", gray_bg)
    box(ax, (8.4, 2.45), 2.1, 0.9, "$p_0(k)$\nBC success", green_bg, COLOR["bc"])

    box(ax, (4.05, 1.0), 1.5, 0.95, "(iv) residual\nPPO on $P_k$", blue_bg, COLOR["residual"], True)
    box(ax, (2.05, 1.0), 1.6, 0.95, "(iii) PPO from\nscratch on $P_k$", orange_bg, COLOR["scratch"])
    box(ax, (0.05, 1.0), 1.6, 0.95, "(v) demos on $P_k$\nthen BC", gray_bg)
    box(ax, (6.1, 0.85), 1.9, 1.25, "held-out eval\n(500 episodes):\nsuccess, jerk, $\\|\\alpha u\\|$,\nsteps to 80%", gray_bg,
        size=6.8)
    box(ax, (8.4, 0.85), 2.1, 1.25, "threshold $p^*$:\nresidual suffices\nwhen $p_0 > p^*$", gray_bg, INK, True, size=7)

    arrow(ax, (1.65, 2.9), (2.05, 2.9))
    arrow(ax, (3.65, 2.9), (4.05, 2.9))
    arrow(ax, (5.55, 2.9), (6.1, 2.9))
    arrow(ax, (8.0, 2.9), (8.4, 2.9))
    arrow(ax, (4.8, 2.45), (4.8, 1.95), "frozen base", offset=(0.45, -0.05))
    arrow(ax, (5.55, 1.47), (6.1, 1.47))
    arrow(ax, (3.65, 1.0), (6.1, 1.05), rad=0.25)
    arrow(ax, (1.65, 1.0), (6.1, 0.95), rad=0.32)
    arrow(ax, (8.0, 1.47), (8.4, 1.47))
    arrow(ax, (9.45, 2.45), (9.45, 2.1))
    ax.text(5.3, 0.05, "same env-step budget and 5 seeds per method and instance; ablations: $\\alpha$ and critic "
            "warm-up on the hardest instance", ha="center", fontsize=6.5, color=MUTED)
    save(fig, args.out, "pipeline", args.formats)


def fig_transfer(baselines, runs, args):
    """per shifted instance and PPO method: the policy trained at nominal, deployed zero-shot (open marker), against
    the policy trained on the instance (filled), means over seeds; a gray tick for BC alone, also zero-shot"""
    groups = main_groups(runs)
    nominal = key(shift_of({}))
    ks = [k for k in instances(baselines) if k != nominal]
    methods = [m for m in PPO_METHODS if any(groups.get(nominal, {}).get(m, {}).get("transfer", {}).get(k)
                                             for k in ks)]
    if not methods:
        return
    h = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(4.6, h * len(methods) * len(ks) * 0.62 + 1.0))
    for j, k in enumerate(ks):
        if (b := baselines["bc"].get(k)) is not None:
            ax.plot([b["success_at_end"]] * 2, [j - 0.42, j + 0.42], color=COLOR["scripted"], lw=1.2,
                    solid_capstyle="butt", zorder=1)
        for i, m in enumerate(methods):
            y = j + (i - (len(methods) - 1) / 2) * h
            zero = groups[nominal][m]["transfer"].get(k, [])
            trained = groups.get(k, {}).get(m)
            if not zero:
                continue
            z = np.mean([r["success_at_end"] for r in zero])
            t = np.mean([r["success_at_end"] for r in trained["final"]]) if trained and trained["final"] else None
            if t is not None:
                ax.plot([z, t], [y, y], color=COLOR[m], lw=1.6, alpha=0.6, zorder=2)
                ax.plot(t, y, "o", ms=5, color=COLOR[m], mec="white", mew=0.8, zorder=4)
            ax.plot(z, y, "o", ms=5, mfc="white", mec=COLOR[m], mew=1.4, zorder=3)
            ax.text(max(z, t or 0) + 0.015, y, f"{z:.2f}" + (f" → {t:.2f}" if t is not None else ""),
                    va="center", fontsize=5.5, color=MUTED)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLOR[m], label=LABEL[m]) for m in methods]
    handles += [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.2,
                           label="open: trained at nominal, deployed here"),
                plt.Line2D([], [], marker="o", ls="", color=INK, label="filled: trained here"),
                plt.Line2D([], [], color=COLOR["scripted"], lw=1.2, label="BC alone")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    ax.set_yticks(range(len(ks)), [label_of(k) for k in ks])
    ax.set_ylim(len(ks) - 0.5, -0.5)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("held-out success at episode end (500 episodes, mean of seeds)")
    ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.02, "Labels: zero-shot → trained on the shift. The gap is what training under the shift adds "
             "over deploying the nominal policy. Instances sorted by BC success.", fontsize=5.5, color=MUTED, wrap=True)
    save(fig, args.out, "transfer", args.formats)


def main(args):
    style()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    fig_method(args)
    fig_pipeline(args)
    baselines, runs = load(args)
    if not baselines["bc"]:
        print(f"no evaluate.py --bc results in {args.results}; skipping data figures")
        return
    fig_success(baselines, runs, args)
    fig_baselines(baselines, args)
    fig_curves(baselines, runs, args)
    fig_p0_gain(baselines, runs, args)
    fig_jerk(baselines, runs, args)
    fig_transfer(baselines, runs, args)


if __name__ == "__main__":
    main(tyro.cli(Args))
