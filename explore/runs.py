"""Run folders: what a training run keeps, and how to use a saved policy.

    runs/<name>/
        config.json                 the options it was started with, and the git commit
        progress.json               how it is doing, twice a minute (explore/status.py)
        tensorboard/                learning curves
        checkpoints/<steps>/        a saved policy, every so often
        stand_passed/, walk_passed/ the policy at the moment it passed a phase
        final/                      the policy when its hours were over
        evidence/<policy>/          videos, maps and numbers (explore/evidence.py)

A saved policy is a folder with model.zip, normalizer.pkl (the running mean and
spread its `state` input is scaled with) and state.json (phase, learning rate,
hours used: what a run needs to go on).

    policy = Policy("runs/go2_ppo/final")
    obs, _ = env.reset(seed=0)
    obs, *_ = env.step(policy.act(obs))
"""

import json
import os
import pickle
import shutil
import subprocess
from pathlib import Path

import torch
from stable_baselines3 import PPO, SAC

from explore.common import REPO

ALGORITHMS = {"ppo": PPO, "sac": SAC}
RUNS = REPO / "runs"


def write_json(path, content):
    """Write a new file and put it in place in one move: a reader never sees half of it."""
    path = Path(path)
    unfinished = path.with_name(path.name + ".part")
    unfinished.write_text(json.dumps(content, indent=1))
    os.replace(unfinished, path)


def git_commit():
    """The commit of the code, with "+changes" if files differ from it."""
    def git(*args):
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("+changes" if git("status", "--porcelain", "--untracked-files=no") else "")


def run_folder(policy_folder):
    """The run a saved policy belongs to: the nearest folder above with a config.json."""
    folder = Path(policy_folder).resolve()
    for candidate in (folder, *folder.parents):
        if (candidate / "config.json").exists():
            return candidate
    raise FileNotFoundError(f"no config.json in or above {policy_folder}")


def read_config(policy_folder):
    return json.loads((run_folder(policy_folder) / "config.json").read_text())


def save(folder, model, state):
    """Save a policy. The folder appears under its name only once it is complete,
    so a run killed while saving leaves no broken checkpoint."""
    folder = Path(folder)
    unfinished = folder.with_name(folder.name + ".part")
    shutil.rmtree(unfinished, ignore_errors=True)
    unfinished.mkdir(parents=True)
    model.save(unfinished / "model.zip")
    model.get_vec_normalize_env().save(str(unfinished / "normalizer.pkl"))
    write_json(unfinished / "state.json", {**state, "steps": model.num_timesteps})
    shutil.rmtree(folder, ignore_errors=True)
    unfinished.rename(folder)


def read_state(policy_folder):
    return json.loads((Path(policy_folder) / "state.json").read_text())


def saved_policies(run):
    """All complete saved policies of a run, oldest first."""
    folders = [path.parent for path in Path(run).glob("**/state.json") if not path.parent.name.endswith(".part")]
    return sorted(folders, key=lambda folder: (read_state(folder)["steps"], folder.name == "final"))


class Policy:
    """A saved policy, ready to act on what the environment returns, without
    exploration noise. Runs on the CPU: the graphics card is for training."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.config = read_config(folder)
        torch.set_num_threads(1)     # one small pass per step: more threads only get in each other's way
        # SAC would make room for its replay buffer, which acting does not need.
        small = {"buffer_size": 2} if self.config["algorithm"] == "sac" else {}
        self.model = ALGORITHMS[self.config["algorithm"]].load(self.folder / "model.zip", device="cpu", custom_objects=small)
        # A pickle runs code when it is opened: only open files that a run of yours wrote.
        with open(self.folder / "normalizer.pkl", "rb") as file:
            self.normalizer = pickle.load(file)

    def act(self, observation):
        action, _ = self.model.predict(self.normalizer.normalize_obs(observation), deterministic=True)
        return action
