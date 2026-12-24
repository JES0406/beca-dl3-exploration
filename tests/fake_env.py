"""A stand-in for ExploreEnv with the same spaces and info keys, and no physics:
the robot is a point that moves forward by its first action."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from explore.common import CAMERA_HZ, CONTROL_HZ, GOAL_DISTANCE

LENGTH = 40      # steps before the time limit


class FakeEnv(gym.Env):
    def __init__(self, robot="go2", camera="onboard", phase="stand", density=0.0, hide_boxes=False, render_mode=None):
        self.observation_space = spaces.Dict(
            image=spaces.Box(0, 255, (64, 64, 3), np.uint8),
            state=spaces.Box(-np.inf, np.inf, (6,), np.float32),
            goal=spaces.Box(-np.inf, np.inf, (2,), np.float32))
        self.action_space = spaces.Box(-1, 1, (4,), np.float32)
        self.hide_boxes = hide_boxes
        self.next_phase = (phase, density)
        self.fall_chance = 0.0       # per step
        self.phases_seen = []

    def set_phase(self, phase, density=0.0):
        self.next_phase = (phase, density)

    def observe(self):
        if self.t % (CONTROL_HZ // CAMERA_HZ) == 0:
            self.image = self.np_random.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        state = self.np_random.normal(size=6).astype(np.float32)
        return {"image": self.image, "state": state, "goal": np.array([0, 1 - self.x / GOAL_DISTANCE], np.float32)}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.phase, self.density = self.next_phase
        self.phases_seen.append(self.next_phase)
        self.t, self.x = 0, 0.0
        return self.observe(), {}

    def step(self, action):
        self.t += 1
        self.x += float(action[0])
        fall = bool(self.np_random.random() < self.fall_chance)
        truncated = self.t >= LENGTH and not fall
        info = {"reward/gain": float(action[0])}
        if fall or truncated:
            info.update(fall=fall, box_hit=False, gain=self.x, lateral=0.0, heading_error=0.0, length=self.t,
                        survived=truncated)
        return self.observe(), float(action[0]), fall, truncated, info
