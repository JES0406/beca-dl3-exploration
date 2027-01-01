"""What happens around the training loop. Stable-Baselines3 calls these at every step.

    PhaseCurriculum       stand -> walk -> dodge, on measured success
    TorsoRamp             G1: leaning costs more and more, as the robot walks
    AdaptiveLearningRate  PPO: the learning rate follows the size of each update
    RefillBuffer          SAC, resumed: no learning until the replay buffer has data again
    Sight                 SAC: does the action still depend on the image?
    Progress              rates and health to TensorBoard and to progress.json
    Keeper                saves checkpoints, starts their evidence, stops when the hours are over
"""

import math
import os
import subprocess
import sys
import time
from collections import deque

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import ConstantSchedule

from explore.common import CONTROL_HZ, FULL_DENSITY, REPO
from explore.env import WEIGHTS
from explore.runs import save, write_json

PHASES = ("stand", "walk", "dodge")
WINDOW = 50              # finished episodes a decision is based on
PASS_RATE = 0.9          # stand and walk: share of episodes without a fall
PASS_GAIN = 10.0         # m closer to the goal: the mean to pass walk, the least for a dodge success
DENSITY_LEVELS = 10      # dodge: from FULL_DENSITY / 10 to FULL_DENSITY in equal steps
MORE_BOXES, FEWER_BOXES = 0.7, 0.3     # dodge: go up a level from this success rate, down below that one


def success(info):
    """Reached the time limit without a hit or a fall, and got somewhere."""
    return info["survived"] and info["gain"] >= PASS_GAIN


class PhaseCurriculum(BaseCallback):
    """Moves to the next phase, or to another box density, when the last WINDOW
    finished episodes say so. Episodes are what is counted, so PPO and SAC are
    treated alike. After every change the count starts again from zero.

    The environment has already begun its next episode when a finished one is
    seen here, so a change takes effect one episode later, and that one
    episode, still played under the old rules, is not counted. Neither are the
    box-free episodes of the dodge phase: they say nothing about dodging."""

    def __init__(self, state=None):
        super().__init__()
        state = state or {"phase": "stand", "level": 0, "history": [[0, "stand", 0.0]]}
        self.phase = state["phase"]
        self.level = state["level"]          # of DENSITY_LEVELS, 0 before dodge
        self.history = state["history"]      # [step, phase, density] of every change
        self.episodes = deque(state.get("episodes", []), maxlen=WINDOW)    # their last infos
        self.skip_next = False

    @property
    def density(self):
        return FULL_DENSITY * self.level / DENSITY_LEVELS

    def state(self):
        return {"phase": self.phase, "level": self.level, "history": self.history, "episodes": list(self.episodes)}

    def _on_training_start(self):
        self.box_free = self._no_boxes()

    def _no_boxes(self):
        """Is the episode that has just begun a box-free one of the dodge phase?"""
        return self.phase == "dodge" and self.training_env.get_attr("pool")[0].field is None

    def _on_step(self):
        if self.locals["dones"][0]:
            info = self.locals["infos"][0]
            box_free, self.box_free = self.box_free, self._no_boxes()
            if self.skip_next:
                self.skip_next = False
            elif box_free:      # only to see that walking is not forgotten
                self.logger.record_mean("episodes/box_free_success", float(success(info)))
            else:
                self.episodes.append({key: float(info[key]) for key in ("survived", "gain", "fall", "box_hit", "length", "stepping")})
                if len(self.episodes) == WINDOW:
                    self._decide()
        return True

    def rate(self, key):
        return float(np.mean([episode[key] for episode in self.episodes]))

    def success_rate(self):
        return float(np.mean([success(episode) for episode in self.episodes]))

    def _decide(self):
        upright = 1 - self.rate("fall") >= PASS_RATE
        if self.phase == "stand" and upright:
            self._change("walk", 0)
        elif self.phase == "walk" and upright and self.rate("gain") >= PASS_GAIN:
            self._change("dodge", 1)
        elif self.phase == "dodge" and self.success_rate() >= MORE_BOXES and self.level < DENSITY_LEVELS:
            self._change("dodge", self.level + 1)
        elif self.phase == "dodge" and self.success_rate() < FEWER_BOXES and self.level > 1:
            self._change("dodge", self.level - 1)

    def _change(self, phase, level):
        self.phase, self.level = phase, level
        self.episodes.clear()
        self.skip_next = True
        self.history.append([self.num_timesteps, phase, self.density])
        self.training_env.env_method("set_phase", phase, self.density)
        print(f"step {self.num_timesteps}: phase {phase}, {self.density:.3f} boxes per m2", flush=True)


class TorsoRamp(BaseCallback):
    """For a robot with a torso that leans (G1). First walk in any way, then learn to do it
    upright: the penalty for leaning grows from FIRST to its full weight in STEPS steps.
    A step up needs at least PATIENCE episodes since the last change, and a mean gain of PASS_GAIN
    over the last WINDOW; if that mean falls below half of it, one step down. While the robot
    learns to stand, nothing changes. Not by falls: with the noise of training, a G1 that
    walks 20 m still falls in half of its episodes."""

    FIRST = -0.25
    STEPS = 6
    PATIENCE = 200

    def __init__(self, curriculum, level=0):
        super().__init__()
        self.curriculum, self.level = curriculum, level
        self.gains = deque(maxlen=WINDOW)
        self.count = 0              # episodes since the last change

    @property
    def weight(self):
        return self.FIRST + (WEIGHTS["torso"] - self.FIRST) * self.level / self.STEPS

    def _on_training_start(self):
        self.training_env.env_method("set_torso_weight", self.weight)

    def _on_step(self):
        if self.locals["dones"][0] and self.curriculum.phase != "stand":
            self.gains.append(self.locals["infos"][0]["gain"])
            self.count += 1
            if len(self.gains) == WINDOW:
                gain = np.mean(self.gains)
                if gain >= PASS_GAIN and self.count >= self.PATIENCE and self.level < self.STEPS:
                    self._change(self.level + 1)
                elif gain < PASS_GAIN / 2 and self.level > 0:
                    self._change(self.level - 1)
            self.logger.record("curriculum/torso_weight", self.weight)
        return True

    def _change(self, level):
        self.level, self.count = level, 0
        self.gains.clear()
        self.training_env.env_method("set_torso_weight", self.weight)
        print(f"step {self.num_timesteps}: torso weight {self.weight:.3f}", flush=True)


class AdaptiveLearningRate(BaseCallback):
    """PPO only. After each update, look at how far the policy moved (the KL
    divergence between the old and the new policy): above twice the target,
    divide the learning rate by 1.5; below half of it, multiply it by 1.5."""

    TARGET_KL = 0.01
    LOWEST, HIGHEST = 1e-6, 1e-3     # at 1e-5, updates came out 2 to 5 times too large after a day of training

    def __init__(self, rate):
        """rate: where to start. A resumed run must give the rate it was saved
        with: a policy tuned at 1e-5 is destroyed by one update at 3e-4."""
        super().__init__()
        self.rate = rate

    def _on_training_start(self):
        self.model.lr_schedule = ConstantSchedule(self.rate)

    def _on_rollout_start(self):
        kl = self.logger.name_to_value.get("train/approx_kl")      # of the update just done
        if kl is None:
            return
        if kl > 2 * self.TARGET_KL:
            self.rate = max(self.LOWEST, self.rate / 1.5)
        elif 0 < kl < self.TARGET_KL / 2:
            self.rate = min(self.HIGHEST, self.rate * 1.5)
        self.model.lr_schedule = ConstantSchedule(self.rate)

    def _on_step(self):
        return True


class RefillBuffer(BaseCallback):
    """SAC only, for a resumed run: the replay buffer was not saved, so it starts
    empty. The policy acts, but does not learn, until there are `steps` steps in it:
    learning from the first few would bend the networks to them."""

    def __init__(self, steps):
        super().__init__()
        self.steps = steps

    def _on_training_start(self):
        self.gradient_steps, self.model.gradient_steps = self.model.gradient_steps, 0

    def _on_step(self):
        if self.model.replay_buffer.size() >= self.steps:
            self.model.gradient_steps = self.gradient_steps
        return True


class Sight(BaseCallback):
    """SAC only. Every EVERY steps, on situations from the replay buffer, to TensorBoard:
    health/sight          how much the action changes if each situation gets the image of another:
                          0 is a blind policy. A healthy one that dodged was at 0.3 and more
    health/highest_value  the most the critics promise: more than can be earned means they run away"""

    EVERY = 5000
    SITUATIONS = 256

    def _on_step(self):
        buffer = self.model.replay_buffer
        if self.num_timesteps % self.EVERY == 0 and buffer.size() >= self.SITUATIONS:
            self.logger.record("health/sight", self.measure(buffer))
        return True

    def measure(self, buffer):
        batch = buffer.sample(self.SITUATIONS, env=self.model.get_vec_normalize_env())
        obs, actor = batch.observations, self.model.actor
        with torch.no_grad():
            action = actor(obs, deterministic=True)
            change = action - actor({**obs, "image": obs["image"].roll(1, 0)}, deterministic=True)
            self.logger.record("health/highest_value", max(q.max().item() for q in self.model.critic(obs, batch.actions)))
        return change.abs().mean().item()


class Progress(BaseCallback):
    """Writes to TensorBoard, after every finished episode, the rates over the last
    WINDOW episodes and the mean of each reward term; and all of it to
    progress.json every EVERY seconds."""

    EVERY = 30
    SATURATED = 0.99     # an action this close to its limit of 1, or beyond

    def __init__(self, folder, curriculum, keeper):
        super().__init__()
        self.folder, self.curriculum, self.keeper = folder, curriculum, keeper
        self.rewards = {}         # sum of each reward term in this episode
        self.saturated = []       # share of saturated joints, per step since the last write
        self.latest = {}
        self.written = None       # (time, steps) of the last write

    def _on_training_start(self):
        self._write()

    def _on_step(self):
        self.saturated.append(np.mean(np.abs(self.locals["actions"]) >= self.SATURATED))
        info = self.locals["infos"][0]
        for key, value in info.items():
            if key.startswith("reward/"):
                self.rewards[key] = self.rewards.get(key, 0.0) + value
        if self.locals["dones"][0]:
            self._episode(info)
        if time.monotonic() - self.written[0] >= self.EVERY:
            self._write()
        return True

    def _episode(self, info):
        curriculum = self.curriculum
        for key, value in self.rewards.items():
            self.logger.record_mean(key, value)     # sum over the episode, mean over the episodes of one dump
        self.rewards = {}
        self.latest["reward"] = float(np.mean([episode["r"] for episode in self.model.ep_info_buffer] or [info["episode"]["r"]]))
        if curriculum.episodes:
            self.latest.update(success=curriculum.success_rate(), fall=curriculum.rate("fall"), hit=curriculum.rate("box_hit"),
                               gain=curriculum.rate("gain"), length=curriculum.rate("length"),
                               survived=curriculum.rate("survived"), stepping=curriculum.rate("stepping"),
                               # m/s towards the goal: falls to 0 at once when a robot learns to stand and wait
                               speed=curriculum.rate("gain") / curriculum.rate("length") * CONTROL_HZ)
            for key in ("success", "fall", "hit", "gain", "length", "survived", "speed", "stepping"):
                self.logger.record(f"episodes/{key}", self.latest[key])
        self.logger.record_mean("episodes/lean", np.degrees(info["lean"]))
        self.logger.record("curriculum/phase", PHASES.index(curriculum.phase))
        self.logger.record("curriculum/density", curriculum.density)

    def _write(self):
        now, steps = time.monotonic(), self.num_timesteps
        if self.saturated:
            self.latest["saturated"] = float(np.mean(self.saturated))
            self.logger.record("health/saturated", self.latest["saturated"])
            self.latest["steps_per_second"] = (steps - self.written[1]) / (now - self.written[0])
            self.logger.record("health/steps_per_second", self.latest["steps_per_second"])
        self.saturated = []
        self.written = (now, steps)
        write_json(self.folder / "progress.json", {
            "time": time.time(), "pid": os.getpid(), "steps": steps,
            "hours": self.keeper.hours_used(), "hours_total": self.keeper.hours,
            "phase": self.curriculum.phase, "density": self.curriculum.density,
            "episodes": len(self.curriculum.episodes),
            # json has no NaN: a number that is not one becomes null, and status.py warns
            **{key: value if math.isfinite(value) else None for key, value in self.latest.items()}})


class Keeper(BaseCallback):
    """Saves the policy every CHECKPOINT_MINUTES and when a phase is passed, starts
    the evidence of each saved policy beside the training, and ends the training
    when its hours are over or stop() was called."""

    CHECKPOINT_MINUTES = 60

    def __init__(self, folder, hours, curriculum, learning_rate=None, hours_before=0.0, evidence=True, torso=None):
        super().__init__()
        self.folder, self.hours, self.curriculum, self.learning_rate = folder, hours, curriculum, learning_rate
        self.torso = torso
        self.hours_before = hours_before      # used by this run before it was resumed
        self.evidence = evidence
        self.phase = curriculum.phase
        self.started = self.saved = time.monotonic()
        self.stopped = False
        self.waiting = []                     # names of saved policies without evidence
        self.process = None                   # making evidence now

    def hours_used(self):
        return self.hours_before + (time.monotonic() - self.started) / 3600

    def finished(self):
        return self.hours_used() >= self.hours

    def stop(self, *_):
        """End the training at the next step (also used as a signal handler)."""
        self.stopped = True

    def _on_step(self):
        if self.curriculum.phase != self.phase:
            self.save(f"{self.phase}_passed")
            self.phase = self.curriculum.phase
        elif time.monotonic() - self.saved >= 60 * self.CHECKPOINT_MINUTES:
            self.save(f"checkpoints/{self.num_timesteps:010d}")
            self.saved = time.monotonic()
        elif self.n_calls % 100 == 0:
            self._start_evidence()
        return not (self.stopped or self.finished())

    def save(self, name):
        # When a phase has just been passed, the curriculum is already in the next one.
        # The policy belongs to the phase it learned in: its evidence is made there.
        passed = self.curriculum.phase != self.phase
        state = {"phase": self.phase, "density": 0.0 if passed else self.curriculum.density,
                 "curriculum": self.curriculum.state(), "hours": self.hours_used()}
        if self.learning_rate is not None:
            state["learning_rate"] = self.learning_rate.rate
        if self.torso is not None:
            state["torso_level"] = self.torso.level
        save(self.folder / name, self.model, state)
        print(f"step {self.model.num_timesteps}: saved {name}", flush=True)
        # An hourly checkpoint gives way to a newer one; the end of a phase never does.
        self.waiting = [other for other in self.waiting if not other.startswith("checkpoints/")] + [name]
        self._start_evidence()

    def _start_evidence(self):
        """One at a time: while evidence is being made, the others wait."""
        if not self.evidence or not self.waiting or (self.process and self.process.poll() is None):
            return
        with open(self.folder / "evidence.log", "a") as log:
            self.process = subprocess.Popen(
                ["nice", "-n", "10", sys.executable, "-m", "explore.evidence", str(self.folder / self.waiting.pop(0)), "--upload"],
                cwd=REPO, stdout=log, stderr=log, start_new_session=True)    # it survives the end of the training

    def finish_evidence(self):
        """After the training: wait until every policy in the queue has its evidence."""
        while self.evidence and (self.waiting or self.process):
            if self.process:
                self.process.wait()
                self.process = None
            self._start_evidence()
