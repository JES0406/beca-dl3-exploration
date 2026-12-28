"""A stand-in for ExploreEnv with the same spaces and info keys, and no physics:
the robot is a point that moves forward by its first two actions, a tenth of a metre each."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from explore.common import CAMERA_HZ, CONTROL_HZ, GOAL_DISTANCE
from explore.symmetry import Mirror

LENGTH = 10      # steps before the time limit


class FakeEnv(gym.Env):
    def __init__(self, robot="go2", camera="onboard", phase="stand", density=0.0, hide_boxes=False, render_mode=None, trial="none"):
        self.observation_space = spaces.Dict(
            image=spaces.Box(0, 255, (64, 64, 3), np.uint8),
            state=spaces.Box(-np.inf, np.inf, (6,), np.float32),
            goal=spaces.Box(-np.inf, np.inf, (2,), np.float32))
        self.action_space = spaces.Box(-1, 1, (4,), np.float32)
        self.mirror = Mirror(state_index=np.array([1, 0, 2, 3, 4, 5]), state_sign=np.array([1, 1, 1, -1, 1, 1]),
                             action_index=np.array([1, 0, 2, 3]), action_sign=np.array([1, 1, 1, -1]))
        self.state_floor = np.full(6, 0.1)
        self.body = SimpleNamespace(position=np.zeros(2))
        self.pool = SimpleNamespace(field=None)
        self.hide_boxes = hide_boxes
        self.next_phase = (phase, density)
        self.fall_chance = 0.0       # per step
        self.phases_seen = []

    def set_phase(self, phase, density=0.0):
        self.next_phase = (phase, density)

    def set_torso_weight(self, weight):
        self.torso_weight = weight

    def observe(self):
        if self.t % (CONTROL_HZ // CAMERA_HZ) == 0:
            self.image = self.np_random.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        state = self.np_random.normal(size=6).astype(np.float32)
        return {"image": self.image, "state": state, "goal": np.array([0, 1 - self.body.position[0] / GOAL_DISTANCE], np.float32)}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.phase, self.density = self.next_phase
        self.phases_seen.append(self.next_phase)
        # as ExploreEnv: 1 dodge episode in 5 has no boxes, unless the field is given
        given = bool(options and "field_seed" in options)
        boxes = self.phase == "dodge" and (given or self.np_random.random() > 0.2)
        self.pool.field = "a field" if boxes else None
        self.t, self.body.position = 0, np.zeros(2)
        return self.observe(), {}

    def step(self, action):
        self.t += 1
        gain = float(action[0] + action[1]) / 10
        self.body.position = self.body.position + [gain, 0]
        fall = bool(self.np_random.random() < self.fall_chance)
        truncated = self.t >= LENGTH and not fall
        info = {"reward/progress": gain}
        if fall or truncated:
            info.update(fall=fall, box_hit=False, gain=float(self.body.position[0]), lateral=0.0, heading_error=0.0, stepping=1.0, lean=0.0, length=self.t,
                        survived=truncated)
        return self.observe(), gain, fall, truncated, info

    def render(self):
        return np.full((480, 640, 3), 120, np.uint8)
