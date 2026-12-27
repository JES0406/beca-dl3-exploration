"""Measure a saved policy on 50 fixed worlds, without exploration noise.

    python -m explore.evaluate runs/go2_ppo/final                     # the test, at three densities
    python -m explore.evaluate runs/go2_ppo/checkpoints/0001000000 --worlds validation --densities half

For each density of boxes (none, half, full) the same worlds are run by:

    policy      the policy
    hidden      the same policy, but its camera does not draw the boxes
    walk        the run's own policy from the end of the walk phase, boxes hidden:
                it walks straight ahead

A policy uses its camera only where it gains more metres than both others. They
meet the same worlds, so the gains are compared world by world: the mean
difference is given with the interval that 95% of resampled sets of worlds fall
in (bootstrap). If the interval is above zero, it is more than chance.

`stepping` is the share of the feet that are where the step clock wants them while
the robot moves forwards: 100% steps, about 60% hops or slides.

`lean` is the mean angle between the torso and upright.

Use the validation worlds to choose between checkpoints. The test worlds are for
the final numbers: choosing with them would make those too good.

Results go to runs/<name>/evaluation/<policy>_<worlds>.json, every episode included.
"""

import argparse
import multiprocessing
from functools import partial
from pathlib import Path

import numpy as np

from explore.callbacks import success
from explore.common import CAMERA_HZ, CONTROL_HZ, FULL_DENSITY
from explore.env import ExploreEnv
from explore.runs import Policy, run_folder, write_json

DENSITIES = {"none": 0.0, "half": FULL_DENSITY / 2, "full": FULL_DENSITY}
EPISODES = 50
# The first seed of each set. Training draws its fields from 0 to 2**31 - 1, so it never meets these.
WORLDS = {"test": 2**31, "validation": 2**31 + 1000}


def seeds(worlds, episodes=EPISODES):
    return [WORLDS[worlds] + i for i in range(episodes)]


def run_episode(env, policy, seed, watch=None):
    """One episode; returns its final info with its seed and its path.
    watch: called as watch(env, observation) after the reset and after every step."""
    observation, _ = env.reset(seed=seed, options={"field_seed": seed})
    path = [env.body.position[:2].tolist()]
    if watch:
        watch(env, observation)
    over, steps = False, 0
    while not over:
        observation, _, terminated, truncated, info = env.step(policy.act(observation))
        over, steps = terminated or truncated, steps + 1
        if steps % (CONTROL_HZ // CAMERA_HZ) == 0 or over:
            path.append(env.body.position[:2].tolist())
        if watch:
            watch(env, observation)
    numbers = {key: float(info[key]) for key in ("gain", "lateral", "heading_error", "stepping", "lean", "length")}
    verdicts = {key: bool(info[key]) for key in ("survived", "box_hit", "fall")}
    return {"seed": seed, **numbers, **verdicts, "success": bool(success(info)),
            "path": np.round(path, 2).tolist()}


def make_env(policy, density, hide_boxes=False, env_class=ExploreEnv, **kwargs):
    return env_class(policy.config["robot"], policy.config["camera"], phase="dodge" if density else "walk",
                     density=density, hide_boxes=hide_boxes, trial=policy.config.get("trial", "none"), **kwargs)


def _start_worker(folder, density, hide_boxes, env_class):
    global _policy, _env      # one of each per process, for all its episodes
    _policy = Policy(folder)
    _env = make_env(_policy, density, hide_boxes, env_class)


def _work(seed):
    return run_episode(_env, _policy, seed)


def evaluate(folder, density, seeds, hide_boxes=False, processes=2, env_class=ExploreEnv):
    """Run the policy in `folder` on every seed; returns the episodes in that order."""
    # "spawn": a process forked from one with a graphics context cannot draw
    context = multiprocessing.get_context("spawn")
    with context.Pool(min(processes, len(seeds)), _start_worker, (str(folder), density, hide_boxes, env_class)) as pool:
        return pool.map(_work, seeds, chunksize=1)


def wilson(count, n, z=1.96):
    """95% interval of a rate, from `count` of `n` (Wilson's score interval: it
    stays inside [0, 1] and is not empty when the count is 0 or n)."""
    rate = count / n
    middle = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return [max(0.0, float(middle - half)), min(1.0, float(middle + half))]


def summarise(episodes):
    summary = {"episodes": len(episodes)}
    for key in ("gain", "lateral", "heading_error", "stepping", "lean"):
        summary[key] = float(np.mean([episode[key] for episode in episodes]))
    for key in ("success", "survived", "box_hit", "fall"):
        count = sum(episode[key] for episode in episodes)
        summary[key] = {"rate": count / len(episodes), "interval": wilson(count, len(episodes))}
    by_gain = sorted(episodes, key=lambda episode: episode["gain"])
    summary["median_seed"] = by_gain[len(by_gain) // 2]["seed"]
    summary["worst_seed"] = by_gain[0]["seed"]
    return summary


def compare(episodes, others, resamples=10_000):
    """How many metres more `episodes` gain than `others` in the same worlds."""
    assert [e["seed"] for e in episodes] == [e["seed"] for e in others]
    difference = np.array([a["gain"] - b["gain"] for a, b in zip(episodes, others)])
    picks = np.random.default_rng(0).integers(0, len(difference), (resamples, len(difference)))
    low, high = np.percentile(difference[picks].mean(axis=1), [2.5, 97.5])
    return {"difference": float(difference.mean()), "interval": [float(low), float(high)], "better": bool(low > 0)}


def measure(folder, densities, worlds, processes, walk=None, episodes=EPISODES, env_class=ExploreEnv):
    """The policy and its baselines at each density. walk: folder of the walk-phase policy."""
    run = partial(evaluate, seeds=seeds(worlds, episodes), processes=processes, env_class=env_class)
    results = {}
    for name in densities:
        density = DENSITIES[name]
        rows = {"policy": run(folder, density)}
        if density:      # without boxes there is nothing to hide
            rows["hidden"] = run(folder, density, hide_boxes=True)
            if walk:
                rows["walk"] = run(walk, density, hide_boxes=True)
        results[name] = {
            "density": density,
            "summary": {row: summarise(done) for row, done in rows.items()},
            "policy_against": {row: compare(rows["policy"], done) for row, done in rows.items() if row != "policy"},
            "episodes": rows}
    return {"policy": Path(folder).name, "walk": Path(walk).name if walk else None, "worlds": worlds, "densities": results}


def table(result):
    """The numbers as lines of text."""
    def rate(value):
        return f"{value['rate']:4.0%} ({value['interval'][0]:3.0%}-{value['interval'][1]:4.0%})"
    lines = [f"{'boxes':6}{'who':8}{'gain':>7}{'lateral':>9}{'heading':>9}{'stepping':>10}{'lean':>8}  {'success':16}{'survived':16}{'box hit':16}{'fall':16}"]
    for name, density in result["densities"].items():
        for row, s in density["summary"].items():
            lines.append(f"{name:6}{row:8}{s['gain']:6.1f}m{s['lateral']:8.2f}m{np.degrees(s['heading_error']):6.0f}deg{s['stepping']:10.0%}{np.degrees(s['lean']):5.0f}deg  "
                         + "".join(f"{rate(s[key]):16}" for key in ("success", "survived", "box_hit", "fall")))
        for row, c in density["policy_against"].items():
            lines.append(f"      policy gains {c['difference']:+.1f} m against {row} ({c['interval'][0]:+.1f} to "
                         f"{c['interval'][1]:+.1f}): {'better' if c['better'] else 'not shown to be better'}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, help="folder of a saved policy")
    parser.add_argument("--worlds", choices=WORLDS, default="test")
    parser.add_argument("--densities", nargs="+", choices=DENSITIES, default=list(DENSITIES))
    parser.add_argument("--processes", type=int, default=2, help="worlds run at the same time")
    args = parser.parse_args()

    run = run_folder(args.policy)
    walk = run / "walk_passed"
    if not walk.exists():
        walk = None
        print("this run has not passed the walk phase: no walk baseline")
    result = measure(args.policy, args.densities, args.worlds, args.processes, walk)
    print(table(result))
    path = run / "evaluation" / f"{args.policy.name}_{args.worlds}.json"
    path.parent.mkdir(exist_ok=True)
    write_json(path, result)
    print(f"written to {path}")


if __name__ == "__main__":
    main()
