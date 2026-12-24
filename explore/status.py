"""Is every run healthy? A few lines per run.

    python -m explore.status                 # all runs that are not finished
    python -m explore.status go2_ppo         # these, finished or not

Reads progress.json, which the training writes twice a minute. Rates are over the
last 50 episodes at the present phase and density (fewer right after a change),
with exploration noise; explore/evaluate.py gives the real numbers. Lines that
start with !! are warnings: look at the evidence before deciding anything.
"""

import argparse
import json
import os
import time
from datetime import datetime

from explore.common import CONTROL_HZ
from explore.runs import RUNS

SILENT = 10 * 60         # s without news
STILL = 0.1              # m/s towards the goal: slower than this is standing, if ...
LASTING = 5.0            # ... episodes last this many seconds (a robot that falls at once has another problem)
SATURATED = 0.1          # share of joints at their limit: these get no more signal from the reward
FEW = 10                 # episodes: too few to judge


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:      # it runs, as another user
        pass
    return True


def warnings(p, running, finished, now):
    """p: the content of progress.json."""
    found = []
    if not finished and not running:
        found.append("the training is not running, and its hours are not over: --resume it")
    elif not finished and now - p["time"] > SILENT:
        found.append(f"nothing new for {(now - p['time']) / 60:.0f} minutes")
    broken = [key for key, value in p.items() if value is None]
    if broken:
        return found + [f"not a number: {', '.join(broken)}. Stop it"]
    if p.get("saturated", 0) > SATURATED:
        found.append(f"{p['saturated']:.0%} of the actions are at their limit")
    if p["phase"] != "stand" and p["episodes"] >= FEW and p["length"] >= LASTING * CONTROL_HZ and p["speed"] < STILL:
        found.append(f"standing still: episodes last {p['length'] / CONTROL_HZ:.0f} s, at {p['speed']:.2f} m/s towards the goal")
    return found


def lines(run, now):
    config, p = read(run / "config.json"), read(run / "progress.json")
    what = f"{run.name}: {config['algorithm']} {config['robot']} {config['camera']}"
    if p is None:
        return [f"{what}, not started yet"]
    finished = (run / "final").exists()
    running = alive(p["pid"])

    def show(key, form="{:.0%}"):
        return "-" if p.get(key) is None else form.format(p[key])

    left = max(0.0, p["hours_total"] - p["hours"])
    text = [f"{what}, {'FINISHED' if finished else 'running' if running else 'STOPPED'}, phase {p['phase']}"
            + (f" at {p['density']:.3f} boxes per m2" if p["density"] else ""),
            f"   {p['steps'] / 1e6:.2f} M steps, {show('steps_per_second', '{:.0f}')} steps/s, "
            f"{p['hours']:.1f} h done, {left:.1f} h left",
            f"   last {p['episodes']} episodes: success {show('success')}, fall {show('fall')}, hit {show('hit')}, "
            f"gain {show('gain', '{:.1f}')} m at {show('speed', '{:.2f}')} m/s, "
            f"length {show('length', '{:.0f}')} steps, reward {show('reward', '{:.0f}')}, saturated {show('saturated')}"]
    bundles = sorted((run / "evidence").glob("*/summary.json"), key=lambda path: path.stat().st_mtime)
    if bundles:
        made = datetime.fromtimestamp(bundles[-1].stat().st_mtime)
        text.append(f"   newest evidence: {bundles[-1].parent.relative_to(run)}, {made:%d %b %H:%M}")
    upload = read(run / "upload.json")
    if upload and upload["error"]:
        text.append(f"!! the last upload failed ({upload['error'].splitlines()[0][:100]}); the next evidence tries again")
    return text + [f"!! {warning}" for warning in warnings(p, running, finished, now)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="names of runs")
    args = parser.parse_args()
    runs = [RUNS / name for name in args.runs] or sorted(
        file.parent for file in RUNS.glob("*/config.json") if not (file.parent / "final").exists())
    if not runs:
        print("no unfinished runs")
    for run in runs:
        if not (run / "config.json").exists():
            print(f"{run.name}: no such run")
            continue
        print("\n".join(lines(run, time.time())))


if __name__ == "__main__":
    main()
