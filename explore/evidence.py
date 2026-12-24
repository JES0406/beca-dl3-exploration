"""Make the evidence of a saved policy: what to look at before believing its numbers.

    python -m explore.evidence runs/go2_ppo/final

Runs the policy on the 50 validation worlds, with the boxes of the phase it was
saved in, and writes to runs/<name>/evidence/<policy>/:

    median.mp4, worst.mp4   the episodes with the median and the lowest gain, seen
                            from outside, with the policy's own image in the corner
    paths.png               all paths from above, over the boxes, and where they ended
    curves.png              the learning curves, with the phase changes marked
    summary.json            the numbers
    episodes.json           every episode with its path

Training starts this by itself for every saved policy (explore/callbacks.py),
with --upload to send it on (explore/upload.py). It does not use the test worlds:
those are for the final numbers (explore/evaluate.py).
"""

import argparse
import subprocess
import sys
from pathlib import Path

import imageio
import matplotlib
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from explore.callbacks import PASS_GAIN, PASS_RATE
from explore.common import CONTROL_HZ, EPISODE_SECONDS, FULL_DENSITY, REPO
from explore.env import ExploreEnv
from explore.evaluate import EPISODES, evaluate, make_env, run_episode, seeds, summarise
from explore.runs import Policy, read_config, read_state, run_folder, write_json
from explore.world import BoxField

matplotlib.use("Agg")      # draw to files: there may be no screen
import matplotlib.pyplot as plt  # noqa: E402

VIDEO_FPS = 25
INSET = 192                # pixels: the policy's 64x64 image, enlarged 3 times
UPLOAD_MINUTES = 30        # after this an upload is given up; the next saved policy tries again

BLUE, ORANGE, RED = "#257de0", "#f47230", "#dc3c3d"
INK, SOFT, GRID, BOX = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# how an episode ended: colour, marker, words
ENDINGS = {"survived": (BLUE, "o", "reached 30 s"), "box_hit": (RED, "X", "hit a box"), "fall": (ORANGE, "v", "fell")}
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.edgecolor": BOX, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False})


def ending(episode):
    return next(name for name in ("box_hit", "fall", "survived") if episode[name])


# -- Videos ------------------------------------------------------------------------


class Film:
    """Collects the frames of one episode. Give it to run_episode as `watch`."""

    def __init__(self, title):
        self.title = title
        self.frames, self.positions = [], []

    def __call__(self, env, observation):
        self.positions.append(np.array(env.body.position[:2]))
        if (len(self.positions) - 1) % (CONTROL_HZ // VIDEO_FPS) == 0:
            self.frames.append(self._frame(env, observation))

    def _frame(self, env, observation):
        steps = len(self.positions) - 1
        second_ago = self.positions[max(0, steps - CONTROL_HZ)]
        speed = np.linalg.norm(self.positions[-1] - second_ago) * CONTROL_HZ / max(1, min(steps, CONTROL_HZ))
        lines = [self.title, f"{steps / CONTROL_HZ:4.1f} s    {self.positions[-1][0]:z5.1f} m ahead    "
                             f"{self.positions[-1][1]:+z.1f} m to the side    {speed:z.1f} m/s"]
        image = Image.fromarray(env.render())
        eye = Image.fromarray(observation["image"]).resize((INSET, INSET), Image.NEAREST)
        corner = (image.width - INSET - 8, image.height - INSET - 8)
        draw = ImageDraw.Draw(image)
        draw.rectangle([corner[0] - 2, corner[1] - 2, corner[0] + INSET + 1, corner[1] + INSET + 1], fill="white")
        image.paste(eye, corner)
        write(draw, (corner[0], corner[1] - 24), "what the policy sees")
        for i, line in enumerate(lines):
            write(draw, (10, 8 + 22 * i), line)
        return np.asarray(image)

    def save(self, path, episode):
        """Write the video; its last frame stays for 2 s with how the episode ended."""
        color, _, words = ENDINGS[ending(episode)]
        last = Image.fromarray(self.frames[-1])
        write(ImageDraw.Draw(last), (10, 60), f"{words.upper()}, {episode['gain']:z.1f} m closer to the goal", 26, color)
        imageio.mimsave(path, self.frames + [np.asarray(last)] * (2 * VIDEO_FPS), fps=VIDEO_FPS, macro_block_size=8)


def write(draw, at, text, size=17, color="black"):
    draw.text(at, text, fill="white", font=ImageFont.load_default(size=size), stroke_width=3, stroke_fill=color)


def film(policy, density, episode, title, path, env_class):
    env = make_env(policy, density, env_class=env_class, render_mode="rgb_array")
    camera = Film(title)
    again = run_episode(env, policy, episode["seed"], camera)
    env.close()
    if again != episode:
        print(f"warning: {path.name} is not the measured episode: {again['gain']:.2f} m now, {episode['gain']:.2f} m then")
    camera.save(path, again)


# -- Pictures ------------------------------------------------------------------------


def draw_paths(episodes, density, title, path):
    """On top all paths together, to see a favourite side; below, each over its own boxes, best first."""
    episodes = sorted(episodes, key=lambda episode: -episode["gain"])
    paths = [np.array(episode["path"]) for episode in episodes]
    right = max(12.0, max(p[:, 0].max() for p in paths) + 1.5)
    left = min(-1.5, min(p[:, 0].min() for p in paths) - 0.5)
    side = max(2.5, max(np.abs(p[:, 1]).max() for p in paths) + 0.5)
    columns = 5
    rows = int(np.ceil(len(episodes) / columns))

    width = 16.0
    all_height = min(width * 0.8 * 2 * side / (right - left), 4.0)
    row_height = min(width / columns * 2 * side / (right - left), 2.5) + 0.3
    figure = plt.figure(figsize=(width, 1.3 + all_height + rows * row_height), layout="constrained")
    top, below = figure.subfigures(2, 1, height_ratios=[1.3 + all_height, rows * row_height])

    axes = top.subplots()
    for episode, p in zip(episodes, paths):
        color, marker, _ = ENDINGS[ending(episode)]
        axes.plot(p[:, 0], p[:, 1], color=color, lw=1, alpha=0.6)
        axes.plot(*p[-1], marker, color=color, ms=8, mec="white", mew=1)
    axes.axhline(0, color=SOFT, lw=0.8, ls=":")
    for name, (color, marker, words) in ENDINGS.items():
        count = sum(ending(episode) == name for episode in episodes)
        axes.plot([], [], marker, color=color, ms=8, label=f"{words}: {count}")
    axes.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    axes.set(xlim=(left, right), ylim=(-side, side), aspect="equal", xlabel="m ahead (the goal is at 40)", ylabel="m to the left")
    top.suptitle(title, fontsize=13)

    grid = below.subplots(rows, columns, squeeze=False)
    for axes in grid.flat:
        axes.axis("off")
    for axes, episode, p, place in zip(grid.flat, episodes, paths, range(len(episodes), 0, -1)):
        color, marker, _ = ENDINGS[ending(episode)]
        axes.set(xlim=(left, right), ylim=(-side, side), aspect="equal")
        axes.add_patch(Rectangle((left, -side), right - left, 2 * side, fc="none", ec=BOX, lw=0.8))
        if density:
            centres, halves = BoxField(episode["seed"], density).near(((left + right) / 2, 0), np.hypot(right - left, 2 * side) / 2 + 1)
            axes.add_collection(PatchCollection([Rectangle(c - h, 2 * h, 2 * h) for c, h in zip(centres, halves)], color=SOFT, lw=0))
        axes.plot(p[:, 0], p[:, 1], color=color, lw=1.6)
        axes.plot(*p[-1], marker, color=color, ms=5, mec="white", mew=0.5)     # small: the box it hit must show
        # episodes are sorted from the best: `place` counts from the worst, as in summarise()
        name = "worst: " if place == 1 else "median: " if place == len(episodes) // 2 + 1 else ""
        axes.set_title(f"{name}{episode['gain']:z.1f} m", fontsize=9, fontweight="bold" if name else "normal", pad=2)
    figure.savefig(path, dpi=110)
    plt.close(figure)


def read_curves(run):
    """{tag: (steps, values)} from all TensorBoard files of a run, in order of step."""
    points = {}
    for folder in sorted({file.parent for file in (run / "tensorboard").glob("**/*tfevents*")}):
        events = EventAccumulator(str(folder), size_guidance={"scalars": 0})
        events.Reload()
        for tag in events.Tags()["scalars"]:
            points.setdefault(tag, []).extend((event.step, event.value) for event in events.Scalars(tag))
    return {tag: np.array(sorted(values)).T for tag, values in points.items()}


def draw_curves(curves, history, title, path):
    """history: [step, phase, density] of every change, from the policy's state."""
    panels = [
        ("Metres closer to the goal", [("episodes/gain", "", BLUE)], (PASS_GAIN, "needed to pass walk"), None),
        ("How episodes end (share)", [("episodes/survived", "reached 30 s", BLUE), ("episodes/hit", "hit a box", RED),
                                      ("episodes/fall", "fell", ORANGE)], (1 - PASS_RATE, "most falls allowed"), (0, 1.02)),
        ("Episode length (s)", [("episodes/length", "", BLUE)], None, (0, EPISODE_SECONDS * 1.03)),
        ("Boxes per m2", [("curriculum/density", "", BLUE)], (FULL_DENSITY, "full"), (0, FULL_DENSITY * 1.1)),
        ("Reward per episode", [("rollout/ep_rew_mean", "", BLUE)], None, None),
        ("Share of joints at their action limit", [("health/saturated", "", BLUE)], None, (0, None)),
    ]
    figure, grid = plt.subplots(2, 3, figsize=(15, 7.5), layout="constrained", sharex=True)
    last = max(1, history[-1][0], *(steps[-1] for steps, _ in curves.values())) / 1e6
    changes = [(step / 1e6, phase) for i, (step, phase, _) in enumerate(history) if i == 0 or history[i - 1][1] != phase]
    for axes, (name, lines, limit, y_range) in zip(grid.flat, panels):
        for tag, label, color in lines:
            if tag in curves:
                steps, values = curves[tag]
                values = values / CONTROL_HZ if tag == "episodes/length" else values
                axes.plot(steps / 1e6, values, color=color, lw=2 if len(steps) < 500 else 1, label=label,
                          marker="o" if len(steps) == 1 else None)
        if limit:
            axes.axhline(limit[0], color=SOFT, lw=0.8, ls="--")
            axes.annotate(limit[1], (1, limit[0]), xycoords=("axes fraction", "data"), ha="right", va="bottom", color=SOFT, fontsize=8)
        if y_range:
            axes.set_ylim(*y_range)
        axes.set_xlim(0, last)
        axes.set_title(name, loc="left", pad=18)
        for i, (step, phase) in enumerate(changes):
            axes.axvline(step, color=INK, lw=0.8)
            end = changes[i + 1][0] if i + 1 < len(changes) else last
            if end - step > 0.06 * last:      # too narrow for its name otherwise
                axes.annotate(phase, ((step + end) / 2, 1.01), xycoords=("data", "axes fraction"), ha="center", va="bottom", color=INK)
        if len(lines) > 1 and axes.get_legend_handles_labels()[0]:
            axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncols=len(lines), frameon=False)
    for axes in grid[-1]:
        axes.set_xlabel("million steps")
    figure.suptitle(title, fontsize=13)
    figure.savefig(path, dpi=100)
    plt.close(figure)


# -- All of it ---------------------------------------------------------------------


def make_evidence(folder, processes=2, episodes=EPISODES, env_class=ExploreEnv):
    """Returns the folder of the bundle."""
    folder = Path(folder)
    run, config, state = run_folder(folder), read_config(folder), read_state(folder)
    phase, density = state["phase"], state["density"]
    out = run / "evidence" / folder.name
    out.mkdir(parents=True, exist_ok=True)

    done = evaluate(folder, density, seeds("validation", episodes), processes=processes, env_class=env_class)
    summary = summarise(done)
    boxes = f"{density:.3f} boxes per m2" if density else "no boxes"
    title = f"{config['name']} ({folder.name}), phase {phase}, {boxes}"
    draw_paths(done, density, f"{title}: {len(done)} worlds", out / "paths.png")
    draw_curves(read_curves(run), state["curriculum"]["history"], title, out / "curves.png")
    write_json(out / "episodes.json", done)
    policy = Policy(folder)
    for name in ("median", "worst"):
        episode = next(e for e in done if e["seed"] == summary[f"{name}_seed"])
        film(policy, density, episode, f"{name} episode    {title}", out / f"{name}.mp4", env_class)
    # last: its presence says that the bundle is complete
    write_json(out / "summary.json", {"run": config, "policy": folder.name, "steps": state["steps"], "hours": state["hours"],
                                      "phase": phase, "density": density, "worlds": "validation", **summary})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, help="folder of a saved policy")
    parser.add_argument("--processes", type=int, default=2, help="worlds run at the same time")
    parser.add_argument("--upload", action="store_true", help="send the run's evidence on afterwards")
    args = parser.parse_args()
    try:
        print(f"evidence in {make_evidence(args.policy, args.processes)}", flush=True)
    finally:       # the learning curves are worth sending even if the evidence failed
        if args.upload:
            subprocess.run([sys.executable, "-m", "explore.upload", "push", run_folder(args.policy).name],
                           cwd=REPO, timeout=60 * UPLOAD_MINUTES)


if __name__ == "__main__":
    main()
