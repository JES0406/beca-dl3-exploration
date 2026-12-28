"""The environment against its contract. Draws images: MUJOCO_GL=egl, or setup/wsl_gl.sh."""

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from explore.common import CONTROL_HZ, FULL_DENSITY
from explore.env import LIFT, LIFT_HEIGHT, MAX_STEPS, STEPS_PER_IMAGE, WEIGHTS, ExploreEnv
from explore.robots import ROBOTS
from explore.world import BoxField

ENDING = {"fall", "box_hit", "gain", "lateral", "heading_error", "stepping", "lean", "length", "survived"}


@pytest.fixture(scope="module")
def make_env():
    """Environments by their arguments, each built once."""
    envs = {}

    def make(robot="go2", camera="onboard", phase="dodge", density=FULL_DENSITY, copy=0):
        key = robot, camera, copy
        if key not in envs:
            envs[key] = ExploreEnv(robot, camera)
        envs[key].set_phase(phase, density)
        return envs[key]

    yield make
    for env in envs.values():
        env.close()


def actions(env, n, seed=0, size=0.3):
    return np.random.default_rng(seed).uniform(-size, size, (n, *env.action_space.shape)).astype(np.float32)


def same(a, b):
    return all((a[key] == b[key]).all() for key in a)


@pytest.mark.parametrize("robot", ROBOTS)
def test_gymnasium_checker(robot):
    env = ExploreEnv(robot, "chase", "dodge", FULL_DENSITY)
    check_env(env, skip_render_check=True)
    env.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_mirror_twice_is_the_identity(make_env, robot):
    env = make_env(robot)
    obs, action = env.reset(seed=0)[0], env.action_space.sample()
    assert obs["state"].shape == env.state_floor.shape
    assert same(env.mirror.observation(env.mirror.observation(obs)), obs)
    assert (env.mirror.action(env.mirror.action(action)) == action).all()
    assert (env.state_floor == env.state_floor[env.mirror.state_index]).all()
    pose, scale = env.robot.default_pose, env.robot.action_scale
    assert np.allclose(env.mirror.action(pose), pose) and (scale[env.mirror.action_index] == scale).all()


def test_reset_repeats_exactly(make_env):
    env = make_env()
    episodes = []
    for _ in range(2):
        first = env.reset(seed=3)[0]
        steps = [env.step(a) for a in actions(env, 12)]
        episodes.append((first, steps))
        env.reset(seed=4)      # something else in between
        env.step(env.action_space.sample())
    (first_a, a), (first_b, b) = episodes
    assert same(first_a, first_b)
    assert all(same(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b))


@pytest.mark.parametrize("robot", ROBOTS)
def test_seeds_differ_without_boxes(make_env, robot):
    env = make_env(robot, phase="walk")
    states = [env.reset(seed=seed)[0]["state"] for seed in range(5)]
    assert all(np.abs(a - b).max() > 0.01 for i, a in enumerate(states) for b in states[:i])


def test_field_seed_fixes_the_field_alone(make_env):
    env = make_env()
    boxes, states = [], []
    for seed in range(12):     # enough to meet the box-free episodes, if they were not off
        states.append(env.reset(seed=seed, options={"field_seed": 7})[0]["state"])
        boxes.append(env.pool.field.near((0, 0), 5)[0])
    assert all((b == boxes[0]).all() for b in boxes) and len(boxes[0]) > 3
    assert (boxes[0] == BoxField(7, FULL_DENSITY).near((0, 0), 5)[0]).all()
    assert not (states[0] == states[1]).all()


def test_phases(make_env):
    env = make_env(phase="stand", density=FULL_DENSITY)
    env.reset(seed=0)
    assert env.pool.field is None
    env.set_phase("dodge", FULL_DENSITY)
    assert env.step(np.zeros(12))[4]["reward/progress"] == 0 and env.phase == "stand"   # not before the next reset
    without = 0
    env.camera.image, image = lambda hide_boxes: np.zeros((64, 64, 3), np.uint8), env.camera.image
    for seed in range(200):
        env.reset(seed=seed)
        without += env.pool.field is None
    env.camera.image = image
    assert 20 <= without <= 60                         # 1 in 5
    env.set_phase("walk")
    env.reset(seed=0)
    assert env.pool.field is None
    with pytest.raises(ValueError):
        env.set_phase("run")


def test_image_is_drawn_ten_times_a_second(make_env, monkeypatch):
    env = make_env(phase="walk")
    drawn, image = [], env.camera.image
    monkeypatch.setattr(env.camera, "image", lambda hide_boxes: drawn.append(env.steps) or image(hide_boxes))
    held = env.reset(seed=0)[0]["image"]
    for step in range(1, 21):
        now = env.step(np.zeros(12))[0]["image"]
        if step % STEPS_PER_IMAGE:
            assert (now == held).all()
        held = now
    assert drawn == [0, 5, 10, 15, 20]


def test_hidden_boxes_are_hidden_only_from_the_image():
    env = ExploreEnv("go2", "onboard", "dodge", FULL_DENSITY, hide_boxes=True)
    hidden = env.reset(seed=0, options={"field_seed": 1})[0]
    env.hide_boxes = False
    shown = env.reset(seed=0, options={"field_seed": 1})[0]
    assert (hidden["state"] == shown["state"]).all()
    assert (hidden["image"] != shown["image"]).any(axis=-1).sum() > 50
    env.close()


# -- Reward and the end of an episode ---------------------------------------------


def place(env, x=0.0, y=0.0):
    env.data.qpos[:2] = x, y


def test_terms_add_up_and_the_ending_is_reported(make_env):
    env = make_env(phase="walk")
    env.reset(seed=0)
    for step, action in enumerate(actions(env, MAX_STEPS, size=1.0), start=1):    # wild: it falls
        _, reward, terminated, truncated, info = env.step(action)
        terms = {name: info[f"reward/{name}"] for name in WEIGHTS}
        assert np.isclose(reward, sum(terms.values()))
        for name in ("alive", "tilt", "jerk", "posture", "gait", "torso", "proximity"):
            assert 0 <= terms[name] / WEIGHTS[name] <= 1
        if terminated or truncated:
            break
        assert terms["end"] == 0 and not ENDING & info.keys()
    assert terminated and info["fall"] and not info["box_hit"] and not info["survived"]
    assert terms["end"] == WEIGHTS["end"] and info["length"] == step and ENDING <= info.keys()


def test_progress_has_a_speed_limit_forwards_only(make_env):
    env = make_env(phase="walk")
    env.reset(seed=0)
    for moved, paid in ((0.01, 0.5), (0.02, 1.0), (0.1, 1.0), (-0.01, -0.5), (-0.1, -5.0)):
        place(env)
        env.distance = env._goal_distance()
        place(env, x=moved)
        assert np.isclose(env._reward_terms(np.zeros(12), False)["progress"], paid)


@pytest.mark.parametrize("robot", ROBOTS)
def test_only_alternating_feet_please_the_step_clock(make_env, monkeypatch, robot):
    env = make_env(robot, phase="walk")
    env.reset(seed=0)
    offsets, wrong = env.robot.foot_offsets, {}
    gaits = {"step": lambda clock: (clock + offsets) % 1 >= 0.5, "late": lambda clock: (clock + offsets - 0.04) % 1 >= 0.5,
             "opposite": lambda clock: (clock + offsets) % 1 < 0.5, "slide": lambda clock: np.ones(len(offsets), bool),
             "hop": lambda clock: np.full(len(offsets), clock >= 0.5)}
    for name, feet in gaits.items():
        monkeypatch.setattr(env, "_feet_down", lambda: feet(env.clock))
        wrong[name] = 0
        for env.clock in np.arange(0.005, 1, 0.01):
            wrong[name] += env.wrong_feet() / 100
    assert wrong["step"] == wrong["late"] == 0
    assert np.isclose(wrong["opposite"], 0.8) and np.isclose(wrong["slide"], 0.4) and np.isclose(wrong["hop"], 0.4)


@pytest.mark.parametrize("robot", ("go2", "g1"))
def test_standing_straight_is_its_own_mirror_image_but_for_the_clock(make_env, monkeypatch, robot):
    """Without the clock, a symmetric policy could only answer it with a hop."""
    monkeypatch.setattr("explore.env.JOINT_NOISE", 0.0)
    env = make_env(robot, phase="walk")
    state = env.reset(seed=0)[0]["state"]
    mirrored = env.mirror.state(state)
    assert np.allclose(state[:-2], mirrored[:-2], atol=1e-6)
    assert np.isclose(np.linalg.norm(state[-2:] - mirrored[-2:]), 2)     # opposite points of the circle


@pytest.mark.parametrize("robot", ("go2", "g1"))
def test_every_bit_of_a_lift_pays_but_a_hop_does_not(monkeypatch, robot):
    env = ExploreEnv(robot, phase="walk", trial="lift")
    env.reset(seed=0)
    assert np.isclose(env.body.foot_heights.min(), 0, atol=1e-6)      # the reset puts the lowest foot on the floor
    env.clock = 0.25                                     # the first foot should be highest
    up = env.robot.foot_offsets == 0
    heights = {"step": up * LIFT_HEIGHT, "half": up * LIFT_HEIGHT / 2, "hop": np.full(len(up), LIFT_HEIGHT),
               "still": np.zeros(len(up)), "opposite": ~up * LIFT_HEIGHT}
    paid = {}
    for name, height in heights.items():
        monkeypatch.setattr(type(env.body), "foot_heights", property(lambda body: height))
        paid[name] = env.lift()
    assert np.allclose([paid[name] for name in heights], [1, 0.5, 0, 0, 0])
    monkeypatch.setattr(type(env.body), "foot_heights", property(lambda body: heights["step"]))
    assert np.isclose(env._reward_terms(np.zeros(env.action_space.shape), False)["lift"], LIFT)
    env.close()


def test_the_swing_makes_a_go2_step_without_a_policy():
    shares = {}
    for trial in ("none", "swing"):
        env = ExploreEnv("go2", phase="walk", trial=trial)
        env.camera.close()
        env.camera.image = lambda hide_boxes: np.zeros((64, 64, 3), np.uint8)
        env.reset(seed=0)
        right = []
        for _ in range(200):
            assert not env.step(np.zeros(12))[2]
            right.append(1 - env.wrong_feet())
        shares[trial] = np.mean(right[25:])
    assert shares["none"] < 0.65 and shares["swing"] > 0.85


def test_without_symmetry_the_mirror_changes_nothing():
    env = ExploreEnv("go2", phase="walk", trial="no_symmetry")
    obs, action = env.reset(seed=0)[0], env.action_space.sample()
    assert same(env.mirror.observation(obs), obs) and (env.mirror.action(action) == action).all()
    env.close()
    with pytest.raises(ValueError):
        ExploreEnv("go2", trial="hop")


def test_only_a_leaning_g1_torso_costs(make_env, monkeypatch):
    monkeypatch.setattr("explore.env.JOINT_NOISE", 0.0)
    env = make_env("g1", phase="walk")
    env.reset(seed=0)
    waist = env.model.joint("waist_roll_joint").qposadr[0]
    costs = []
    for roll in (0.0, 0.09, 0.3, -0.3):
        env.data.qpos[waist] = roll
        mujoco.mj_kinematics(env.model, env.data)
        assert np.isclose(env.body.lean, abs(roll), atol=0.01)
        for wrong, moved in ((0.0, 0.02), (1.0, 0.02), (0.0, -0.02)):
            monkeypatch.setattr(env, "wrong_feet", lambda: wrong)
            place(env)
            env.distance = env._goal_distance()
            place(env, x=moved)
            terms = env._reward_terms(np.zeros(env.action_space.shape), False)
            costs.append(-terms["torso"])
            assert moved < 0 or terms["progress"] + terms["gait"] + terms["torso"] > 0     # forwards always earns
    straight, little, right, left = np.reshape(costs, (4, 3))
    assert np.allclose(straight, 0) and np.allclose(little, 0, atol=0.02) and np.allclose(right, left, atol=0.02)
    assert 0.5 < right[0] < 0.62 and np.isclose(right[1], 0.2 * right[0]) and np.isclose(right[2], 0)
    dog = make_env("go2", phase="walk")
    dog.reset(seed=0)
    assert dog._leaning() == 0


def test_gait_costs_only_while_moving_forwards(make_env, monkeypatch):
    env = make_env(phase="walk")
    env.reset(seed=0)
    monkeypatch.setattr(env, "wrong_feet", lambda: 0.5)
    for moved, paid in ((0.01, 0.25), (0.1, 0.5), (0.0, 0.0), (-0.01, 0.0)):
        place(env)
        env.distance = env._goal_distance()
        place(env, x=moved)
        assert np.isclose(env._reward_terms(np.zeros(12), False)["gait"], paid * WEIGHTS["gait"])


def test_a_box_hit_ends_the_episode(make_env):
    env = make_env()
    env.reset(seed=0, options={"field_seed": 1})
    place(env, *env.pool.field.near((0, 0), 10)[0][0])
    env.pool.update(env.body.position)
    _, _, terminated, _, info = env.step(np.zeros(12))
    assert terminated and info["box_hit"] and info["reward/end"] == WEIGHTS["end"]
    assert info["reward/proximity"] == WEIGHTS["proximity"]        # inside the box: full


@pytest.mark.parametrize("robot", ROBOTS)
def test_standing_lasts_the_whole_episode(make_env, robot, monkeypatch):
    env = make_env(robot, phase="stand")
    monkeypatch.setattr(env.camera, "image", lambda hide_boxes: np.zeros((64, 64, 3), np.uint8))
    env.reset(seed=0)
    still = np.zeros(env.action_space.shape)
    for _ in range(MAX_STEPS):
        _, _, terminated, truncated, info = env.step(still)
        if terminated or truncated:
            break
    if robot != "g1":                   # a biped does not balance by itself
        assert truncated and info["survived"] and info["length"] == 30 * CONTROL_HZ


# -- The mirror ----------------------------------------------------------------------


class MirroredField:
    def __init__(self, field):
        self.field = field

    def near(self, xy, radius):
        centres, half_widths = self.field.near((xy[0], -xy[1]), radius)
        return centres * [1, -1], half_widths


def start_as_mirror_image(env, other):
    """Put `env` in the mirror image of the situation `other` has just been reset to."""
    env.reset(seed=0)
    qpos, body, robot = other.data.qpos.copy(), env.body, env.robot
    env.data.qpos[:7] = qpos[:7] * [1, -1, 1, 1, -1, 1, -1]
    env.data.qpos[body.joint_qpos] = qpos[body.joint_qpos][robot.mirror_index] * robot.mirror_sign
    env.data.qpos[body.arm_qpos] = qpos[body.arm_qpos][robot.arm_mirror_index] * robot.arm_mirror_sign
    env.data.ctrl[body.arm_ctrl] = env.data.qpos[body.arm_qpos]
    env.data.qvel[:] = 0
    env.clock = (other.clock + 0.5) % 1.0
    env.pool.set_field(MirroredField(other.pool.field) if other.pool.field else None)
    return env._begin()


def differing(image, other):
    """Share of clearly different pixels."""
    return (np.abs(image.astype(int) - other.astype(int)).max(axis=-1) > 30).mean()


@pytest.mark.parametrize("camera", ("onboard", "chase"))
@pytest.mark.parametrize("robot", ROBOTS)
def test_a_mirrored_episode(make_env, robot, camera):
    env, other = make_env(robot, camera), make_env(robot, camera, copy=1)
    mirror = env.mirror
    pairs = [(env.reset(seed=1, options={"field_seed": 2})[0], start_as_mirror_image(other, env))]
    for action in actions(env, 25):
        a, b = env.step(action), other.step(mirror.action(action))
        assert np.isclose(a[1], b[1], atol=1e-6) and a[2] == b[2]
        pairs.append((a[0], b[0]))
        if a[2]:
            break
    assert len(pairs) > 15
    for obs, mirrored in pairs:
        expected = mirror.observation(obs)
        assert np.allclose(mirrored["state"], expected["state"], atol=1e-4)
        assert np.allclose(mirrored["goal"], expected["goal"], atol=1e-4)
        # The renderer smooths edges a little differently on the left and on the right.
        assert differing(mirrored["image"], expected["image"]) < 0.04
        assert differing(mirrored["image"], obs["image"]) > 0.08      # without the flip


@pytest.mark.parametrize("trial", ("lift", "swing"))
def test_trials_keep_the_symmetry(trial):
    env, other = (ExploreEnv("go2", phase="walk", trial=trial) for _ in range(2))
    env.reset(seed=1)
    start_as_mirror_image(other, env)
    for action in actions(env, 25):
        a, b = env.step(action), other.step(env.mirror.action(action))
        assert np.isclose(a[1], b[1], atol=1e-5)
        assert np.allclose(b[0]["state"], env.mirror.observation(a[0])["state"], atol=1e-4)
    env.close()
    other.close()
