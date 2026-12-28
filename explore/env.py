"""The task as a Gymnasium environment: walk towards a far goal between boxes.

    env = ExploreEnv(robot="go2", camera="onboard", phase="dodge", density=0.1)
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

    observation  image  64x64 RGB from the robot's camera, refreshed at 10 Hz
                 state  what the robot feels of its own body, and the step clock
                 goal   direction (xi / pi, positive to the left) and distance / 40 m
    action       one joint target per joint, in [-1, 1], at 50 Hz
    episode      30 s; a box hit or a fall ends it

The reward is a sum of terms, all in WEIGHTS. What they add up to for scripted
behaviours: python -m explore.reward_table
"""

import gymnasium as gym
import mujoco
import numpy as np

from explore.common import (BOX_GROUP, CAMERA_HZ, CONTROL_HZ, EPISODE_SECONDS, GOAL_DISTANCE,
                            IMAGE_SIZE, goal_direction)
from explore.robots import ROBOTS, Body, Camera, build_spec
from explore.symmetry import Mirror
from explore.world import POOL_SIZE, BoxField, BoxPool, add_world

PHASES = ("stand", "walk", "dodge")
# Ways to get steps instead of hops, each a single change, to be compared in short runs:
#   none         the step clock and the gait term alone
#   no_symmetry  the networks do not know about the mirror
#   lift         the reward also pays for every bit a foot is lifted when the clock says so
#   swing        the clock lifts the legs, and the policy corrects the movement
TRIALS = ("none", "no_symmetry", "lift", "swing")
GOAL = np.array([GOAL_DISTANCE, 0.0])
MAX_STEPS = EPISODE_SECONDS * CONTROL_HZ
STEPS_PER_IMAGE = CONTROL_HZ // CAMERA_HZ
JOINT_NOISE = 0.1        # rad, at reset: makes episodes differ, and breaks the left-right tie of a symmetric robot
BOX_FREE_SHARE = 0.2     # of the episodes in the dodge phase, so that walking is not forgotten

# The reward of one step. The unit: a step of walking to the goal at 1 m/s earns 1,
# so 50 is one metre. Every term but the first and the last is between 0 and its weight.
WEIGHTS = {
    # The task. Paid per metre closer to the goal, up to 1 m/s; moving away costs
    # the same per metre, without limit, so that no back and forth can earn anything.
    "progress": 1.0,
    # Staying up. Small: standing for ever must be worth less than walking a metre
    # or two and then falling, or the robot never risks a step.
    "alive": 0.15,
    # How it moves. The three together never exceed `alive`: however badly it
    # moves, a robot that has not learned anything yet gains nothing by falling.
    "tilt": -0.05,
    "jerk": -0.05,
    "posture": -0.05,
    # Hopping instead of stepping: taken off the progress, for the share of the feet that are not where
    # the step clock wants them: with left and right doing the same, half of them. It is only
    # paid while moving forwards, and is less than `progress`: stepping on the spot earns nothing, and
    # moving forwards always earns something, however badly.
    "gait": -0.8,
    # Leaning the torso, for a robot whose torso moves on its base (G1; for the others, `tilt` is enough).
    # A share of what is left of the progress after the gait term, so that moving forwards still always
    # earns something. The G1 swung its torso far to each side at every step, and its camera with it.
    # At -0.25 it still leaned 25 degrees. In training it starts there and grows to this as the robot walks
    # (TorsoRamp in explore/callbacks.py): at -0.7 from the start, a clumsy first walk would not beat standing.
    "torso": -0.7,
    # Room for error around the boxes. Never more than `alive`: waiting beside a box
    # never costs, so running into it to end the episode never pays.
    "proximity": -0.15,
    # A box hit or a fall, once: as much as 0.8 m of walking. It outweighs the 0.6 m
    # that the tallest robot (G1) gains by toppling forwards. Much larger, and standing still wins.
    "end": -40.0,
}
LIFT = 0.3               # trial "lift": reward of a step with the right feet LIFT_HEIGHT up and the others down
LIFT_HEIGHT = 0.08       # m
SWING = 0.3              # rad, trial "swing": the largest bend, times the pattern below for each joint of a leg
SWING_PATTERN = {"go2": (0, 1, -2), "go2_d1": (0, 1, -2),      # hip, thigh, calf
                 "g1": (-1, 0, 0, 2, -1, 0)}                 # hip pitch, roll, yaw, knee, ankle pitch, roll
FULL_TILT = 0.5          # the tilt term is full at 30 degrees: sin(30 deg)
FREE_LEAN, FULL_LEAN = 0.1, 0.35  # sines: the torso term starts at 6 degrees, normal in a walk, and is full at 20
FULL_JERK = 1.0          # ... the jerk term when actions change by this much per step (root mean square)
FULL_POSTURE = 0.5       # ... the posture term this many rad from the default pose (root mean square)
MARGIN = 0.7             # m from the robot's centre to a box face where the proximity term starts

SWITCH = 0.05            # of a cycle, before and after a foot should land or leave: there, both are right

# The blocks of `state`, in order. Mirroring keeps, or changes the sign of, each
# component of a vector: positions and velocities change y, rotations change x and z.
VECTOR, ROTATION = np.array([1, -1, 1]), np.array([-1, 1, -1])
# The normaliser divides by the standard deviation of each input, but never by less
# than this (see SymmetricNormalize). The arm is still for a whole episode, so its
# spread is unknown for many episodes: it is left almost as it is, in rad.
STATE_FLOOR = {"gravity_body": 0.1, "velocity_body": 0.1, "angular_velocity_body": 0.1,
               "joint_position": 0.1, "joint_velocity": 1.0, "last_action": 0.1, "arm_position": 1.0,
               "clock": 0.1}

VIDEO_SIZE = (480, 640)  # height, width


def make_mirror(robot):
    joints = (robot.mirror_index, robot.mirror_sign)
    straight = np.arange(3)
    blocks = [(straight, VECTOR), (straight, VECTOR), (straight, ROTATION), joints, joints, joints,
              (robot.arm_mirror_index, robot.arm_mirror_sign),
              (np.arange(2), np.array([-1, -1]))]         # the clock: half a cycle later
    starts = np.cumsum([0] + [len(index) for index, _ in blocks])
    return Mirror(state_index=np.concatenate([start + index for start, (index, _) in zip(starts, blocks)]).astype(int),
                  state_sign=np.concatenate([sign for _, sign in blocks]),
                  action_index=robot.mirror_index, action_sign=robot.mirror_sign)


def no_mirror(states, actions):
    """A mirror that changes nothing, so that the symmetric networks are ordinary ones."""
    return Mirror(np.arange(states), np.ones(states), np.arange(actions), np.ones(actions), off=True)


class ExploreEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}

    def __init__(self, robot="go2", camera="onboard", phase="stand", density=0.0,
                 hide_boxes=False, render_mode=None, trial="none"):
        """camera: "onboard" or "chase". hide_boxes: the boxes are there, but the
        policy's camera does not draw them (a baseline). trial: one of TRIALS."""
        if trial not in TRIALS:
            raise ValueError(f"trial {trial!r} is not one of {TRIALS}")
        self.trial = trial
        self.torso_weight = WEIGHTS["torso"]
        self.robot = ROBOTS[robot]
        self.hide_boxes = hide_boxes
        self.render_mode = render_mode
        spec = build_spec(robot)
        add_world(spec, POOL_SIZE)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.physics_steps = round(1 / CONTROL_HZ / self.model.opt.timestep)
        self.body = Body(self.robot, self.model, self.data)
        self.pool = BoxPool(self.model, self.data)
        self.camera = Camera(self.robot, self.model, self.data, camera)
        self.video = None        # created on the first render()
        self.set_phase(phase, density)

        joints, arm = len(self.robot.joints), len(self.robot.arm_joints)
        sizes = {"gravity_body": 3, "velocity_body": 3, "angular_velocity_body": 3, "joint_position": joints,
                 "joint_velocity": joints, "last_action": joints, "arm_position": arm, "clock": 2}
        self.state_floor = np.concatenate([np.full(n, STATE_FLOOR[name]) for name, n in sizes.items()])
        self.mirror = no_mirror(sum(sizes.values()), joints) if trial == "no_symmetry" else make_mirror(self.robot)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (joints,), np.float32)
        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(0, 255, (IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8),
            "state": gym.spaces.Box(-np.inf, np.inf, (sum(sizes.values()),), np.float32),
            "goal": gym.spaces.Box(np.array([-1, 0], np.float32), np.array([1, np.inf], np.float32)),
        })

    def set_phase(self, phase, density=0.0):
        """From the next reset. density (boxes per m2) only counts in "dodge"."""
        if phase not in PHASES:
            raise ValueError(f"phase {phase!r} is not one of {PHASES}")
        self.next_phase, self.next_density = phase, density

    def set_torso_weight(self, weight):
        self.torso_weight = weight

    # -- Gymnasium API -----------------------------------------------------------

    def reset(self, seed=None, options=None):
        """options={"field_seed": int} puts the robot in that field; without it, the
        field is drawn, and in the dodge phase 1 episode in 5 has no boxes."""
        super().reset(seed=seed)
        self.phase, density = self.next_phase, self.next_density
        field_seed = int(self.np_random.integers(2 ** 31))
        box_free = self.np_random.random() < BOX_FREE_SHARE
        if options and "field_seed" in options:
            field_seed, box_free = options["field_seed"], False
        self.body.reset(self.np_random, JOINT_NOISE)
        self.clock = self.np_random.random()        # of a cycle
        boxes = self.phase == "dodge" and not box_free
        self.pool.set_field(BoxField(field_seed, density) if boxes else None)
        return self._begin(), {}

    def _begin(self):
        """Start counting from the robot's present pose. Returns the first observation."""
        self.pool.update(self.body.position)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.last_action = np.zeros(len(self.robot.joints))
        self.start_distance = self.distance = self._goal_distance()
        self.lateral_sum = self.heading_sum = 0.0
        self.forward_sum = self.stepping_sum = self.lean_sum = 0.0
        return self._observation()

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        self.clock = (self.clock + 1 / CONTROL_HZ / self.robot.step_seconds) % 1.0
        self._move(action)
        self.steps += 1
        hit = self.body.box_hit(self.pool.geom_ids)
        fall = self.body.fallen()
        terminated = bool(hit or fall)
        truncated = not terminated and self.steps >= MAX_STEPS

        terms = self._reward_terms(action, terminated)
        self.last_action = action
        observation = self._observation()
        self.lean_sum += self.body.lean
        self.lateral_sum += abs(self.body.position[1])
        self.heading_sum += abs(observation["goal"][0]) * np.pi
        info = {f"reward/{name}": value for name, value in terms.items()}
        if terminated or truncated:
            info.update(fall=bool(fall), box_hit=bool(hit), survived=truncated, length=self.steps,
                        gain=self.start_distance - self.distance,
                        lateral=self.lateral_sum / self.steps, heading_error=self.heading_sum / self.steps,
                        stepping=self.stepping_sum / self.forward_sum if self.forward_sum else 0.0,
                        lean=self.lean_sum / self.steps)
        return observation, float(sum(terms.values())), terminated, truncated, info

    def _move(self, action):
        self.body.apply(action, self._swing() if self.trial == "swing" else 0.0)
        self.pool.update(self.body.position)
        mujoco.mj_step(self.model, self.data, self.physics_steps)

    def render(self):
        """A frame from above and behind the robot, for videos. It always shows the boxes."""
        if self.video is None:
            self.video = mujoco.Renderer(self.model, *VIDEO_SIZE)
            self.view, self.view_options = mujoco.MjvCamera(), mujoco.MjvOption()
            self.view.distance, self.view.elevation = 3.0, -30.0
            self.view_options.geomgroup[BOX_GROUP] = 1
        x, y = self.body.position
        self.view.lookat[:] = x + 1.0, y, 0.4
        self.view.azimuth = 0.0  # always looking along +x, towards the goal
        self.video.update_scene(self.data, self.view, self.view_options)
        return self.video.render()

    def close(self):
        self.camera.close()
        if self.video is not None:
            self.video.close()

    # -- Observation ---------------------------------------------------------------

    def _observation(self):
        body = self.body
        if self.steps % STEPS_PER_IMAGE == 0:
            self.image = self.camera.image(hide_boxes=self.hide_boxes)
        x, y = body.position
        xi = goal_direction(x, y, body.yaw, GOAL)
        state = np.concatenate([body.gravity_body, body.velocity_body, body.angular_velocity_body,
                                body.joint_position, body.joint_velocity, self.last_action, body.arm_position,
                                [np.cos(2 * np.pi * self.clock), np.sin(2 * np.pi * self.clock)]])
        return {"image": self.image.copy(), "state": state.astype(np.float32),
                "goal": np.array([xi / np.pi, self._goal_distance() / GOAL_DISTANCE], np.float32)}

    def _goal_distance(self):
        return float(np.linalg.norm(GOAL - self.body.position))

    # -- Gait ------------------------------------------------------------------------

    def _feet_down(self):
        return self.body.feet_down

    def wrong_feet(self):
        """Share of the feet that are up when the step clock wants them down, or the other way round.
        A foot is up in the first half of its own cycle and down in the second.

        Why a clock at all: a robot standing straight is its own mirror image, so a symmetric
        policy can only answer with the same movement left and right: a hop. The mirror moves the
        clock by half a cycle, and no moment of the clock is its own mirror image."""
        phase = (self.clock + self.robot.foot_offsets) % 1.0
        to_switch = np.abs((phase + 0.25) % 0.5 - 0.25)        # from the nearest of 0 and 0.5
        wrong = (phase >= 0.5) != self._feet_down()
        return float(np.mean(wrong & (to_switch > SWITCH)))

    def _up(self):
        """Per foot, from the clock: 1 in the middle of its time in the air, -1 in the middle of its time on the floor."""
        return np.sin(2 * np.pi * (self.clock + self.robot.foot_offsets))

    def _leaning(self):
        """0 to 1: how far the torso leans, beyond what a normal walk needs."""
        if self.robot.torso == self.robot.base:
            return 0.0
        return float(np.clip((np.sin(self.body.lean) - FREE_LEAN) / (FULL_LEAN - FREE_LEAN), 0.0, 1.0))

    def _swing(self):
        """rad to add to each joint target: every leg bends while its foot should be up."""
        swing = np.zeros(len(self.robot.joints))       # the legs come first, in the order of the feet
        legs = SWING * np.outer(np.maximum(self._up(), 0.0), SWING_PATTERN[self.robot.name])
        swing[:legs.size] = legs.ravel()
        return swing

    def lift(self):
        """0 to 1: how high the feet are that should be up, less how high the others are. Half a lift
        earns half. Feet that go up together, left and right, earn nothing."""
        height = np.clip(self.body.foot_heights / LIFT_HEIGHT, 0.0, 1.0)
        return max(float(self._up() @ height) / (len(height) / 2), 0.0)

    # -- Reward ----------------------------------------------------------------------

    def _reward_terms(self, action, terminated):
        """This step's reward, term by term, weights included."""
        before, self.distance = self.distance, self._goal_distance()
        speed = (before - self.distance) * CONTROL_HZ      # m/s towards the goal
        forward = 0.0 if self.phase == "stand" else float(np.clip(speed, 0.0, 1.0))
        wrong = self.wrong_feet()
        self.forward_sum += forward
        self.stepping_sum += forward * (1 - wrong)
        values = {
            "progress": 0.0 if self.phase == "stand" else min(speed, 1.0),
            "alive": 1.0,
            "tilt": min(np.linalg.norm(self.body.gravity_body[:2]) / FULL_TILT, 1.0),
            "jerk": min(root_mean_square(action - self.last_action) / FULL_JERK, 1.0),
            "posture": min(root_mean_square(self.body.joint_position) / FULL_POSTURE, 1.0),
            "gait": forward * wrong,
            "torso": forward * (1 + WEIGHTS["gait"] * wrong) * self._leaning(),
            "proximity": max(1.0 - self.pool.clearance(self.body.position) / MARGIN, 0.0),
            "end": float(terminated),
        }
        terms = {name: WEIGHTS[name] * value for name, value in values.items()}
        terms["torso"] = self.torso_weight * values["torso"]
        if self.trial == "lift":
            terms["lift"] = 0.0 if self.phase == "stand" else LIFT * self.lift()
        return terms


def root_mean_square(x):
    return float(np.sqrt(np.mean(np.square(x))))
