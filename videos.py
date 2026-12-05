"""Replay videos: one held-out success and one failure per method, side by side, from an experiment's results.

cd experiments/<NAME> && uv run python ../../videos.py    # writes videos/<method>.mp4 and videos/all.mp4

Episodes come from the evaluation in results/*.json and are replayed with the same seed, so each video shows an
episode that was scored. For methods with several training seeds the seed closest to the method's mean success is
shown. Preferred are successes that do not start solved (block already within 5 cm of the goal) and failures
that end over CLEAR cm from the goal; when there are none, the caption says what is shown instead.
"""

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro
from matplotlib.animation import FFMpegWriter

from analyze import METHOD_NAMES
from envs import HORIZON, NOMINAL, describe, make_envs
from evaluate import load_policy

# method: result files (glob) on the condition shown. Retrained BC only exists on shifted conditions.
SOURCES = {
    "scripted": "scripted_nominal.json",
    "bc": "bc_nominal.json",
    "retrain": "retrain_friction0.5.json",
    "residual": "res_nominal_s*.json",
    "scratch": "scratch_nominal_s*.json",
    "eng_scratch": "engscratch_nominal_s*.json",
    "eng_residual": "engres_nominal_s*.json",
}
# a closer view of the table than Fetch's default camera
CLEAR = 8  # cm
CAMERA = dict(distance=1.1, azimuth=150.0, elevation=-35.0, lookat=np.array([1.3, 0.75, 0.42]))


@dataclass
class Args:
    results: str = "results"
    out: str = "videos"
    fps: float = 12.5
    """the simulation runs at 25 steps per second; 12.5 is half speed"""
    max_tries: int = 20
    """episodes replayed per outcome before giving up on finding one that reproduces"""


def pick_run(files):
    """The result file whose success is closest to the mean over files."""
    rates = [json.loads(f.read_text())["results"][0]["success_at_end"] for f in files]
    return files[int(np.argmin(np.abs(np.array(rates) - np.mean(rates))))]


@torch.no_grad()
def replay(source, episode):
    """Frames, success at the end, and block-goal distance at the start and end of one held-out episode."""
    args, result = source["args"], source["results"][0]
    policy, wrap, _ = load_policy(args["checkpoint"], args["bc"], args["scripted"])
    shift = {k: result[k] for k in NOMINAL}
    envs = wrap(make_envs(1, parallel=False, **shift))
    sim = envs.unwrapped.envs[0].unwrapped
    sim.render_mode = "rgb_array"
    sim.mujoco_renderer.default_cam_config = CAMERA
    obs, _ = envs.reset(seed=[args["seed"] + episode])
    distance = lambda: float(np.linalg.norm(sim._utils.get_site_xpos(sim.model, sim.data, "object0") - sim.goal))
    start, frames = distance(), [sim.render()]
    for _ in range(HORIZON):
        obs, _, _, _, info = envs.step(policy(obs))
        frames.append(sim.render())
    success = bool(info["is_success"][0])
    end = distance()
    sim.mujoco_renderer.close()
    envs.close()
    return frames, success, start, end


def find(source, want, max_tries):
    """An episode the evaluation scored as `want`, replayed, that reproduces: preferably a success that does not
    start solved and a failure that ends over CLEAR cm from the goal (not a near miss). Falls back to the first
    episode that reproduces at all; the caption says so."""
    scored = source["results"][0]["episodes"]["success_at_end"]
    fallback = None
    for tries, episode in enumerate(np.flatnonzero(np.array(scored) == float(want))):
        if tries >= max_tries:
            break
        frames, success, start, end = replay(source, int(episode))
        if success != want:
            continue
        if (start > 0.05) if want else (end > CLEAR / 100):
            return int(episode), frames, start, end, ""
        fallback = fallback or (int(episode), frames, start, end, " (started solved)" if want else "")
    return fallback


def write(path, title, panels, fps):
    """panels: [(caption, frames)] played side by side; the shorter is held on its last frame."""
    hold = int(fps)  # one second on the last frame
    length = max(len(f) for _, f in panels) + hold
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.9), dpi=100)
    axes = np.atleast_1d(axes)
    fig.suptitle(title, fontsize=13)
    images, steps = [], []
    for ax, (caption, frames) in zip(axes, panels):
        images.append(ax.imshow(frames[0]))
        ax.set_title(caption, fontsize=10)
        ax.axis("off")
        steps.append(ax.text(0.02, 0.96, "", transform=ax.transAxes, color="white", fontsize=9, va="top",
                             bbox=dict(facecolor="black", alpha=0.5, pad=2, edgecolor="none")))
    fig.tight_layout()
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(path), dpi=100):
        for t in range(length):
            for image, text, (_, frames) in zip(images, steps, panels):
                image.set_data(frames[min(t, len(frames) - 1)])
                text.set_text(f"step {min(t, len(frames) - 1)}/{HORIZON}")
            writer.grab_frame()
    plt.close(fig)


def main(args):
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for method, pattern in SOURCES.items():
        files = sorted(results.glob(pattern))
        if not files:
            print(f"{method}: no {pattern} in {results}, skipped")
            continue
        file = pick_run(files)
        source = json.loads(file.read_text())
        result = source["results"][0]
        condition = describe({k: result[k] for k in NOMINAL})
        panels = []
        for want in (True, False):
            found = find(source, want, args.max_tries)
            label = "Success" if want else "Failure"
            if found is None:  # a blank panel keeps every clip the same size for all.mp4
                print(f"{method}: no {label.lower()} that reproduces in {file.name}")
                panels.append((f"{label}: none found", [np.full((480, 480, 3), 255, np.uint8)]))
                continue
            episode, frames, start, end, note = found
            panels.append((f"{label}{note}: episode {episode}, block-goal {100 * start:.0f} → {100 * end:.0f} cm",
                           frames))
        if not panels:
            continue
        title = f"{METHOD_NAMES[method]} ({condition}, {file.stem}, success {result['success_at_end']:.0%})"
        write(out / f"{method}.mp4", title, panels, args.fps)
        written.append(out / f"{method}.mp4")
        print(f"wrote {out / f'{method}.mp4'}: {', '.join(p[0] for p in panels)}")
    if written:  # every clip has the same size, so they concatenate without re-encoding
        listing = out / "all.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in written))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", str(out / "all.mp4")], check=True)
        listing.unlink()
        print(f"wrote {out / 'all.mp4'}")


if __name__ == "__main__":
    main(tyro.cli(Args))
