"""The three robots: they stand, mirror exactly, and falls and box hits are seen.

    setup/wsl_gl.sh python -m pytest tests/test_robots.py      # WSL2; elsewhere: MUJOCO_GL=egl python -m pytest ...
"""

import mujoco
import numpy as np
import pytest

from explore.common import BOX_BIT, BOX_GROUP, BOX_HEIGHT, CONTROL_HZ
from explore.robots import ROBOTS, Body, Camera, build_spec

NAMES = list(ROBOTS)
BOX = 0.2      # m, half width of the test box


def add_box(spec, name="box0"):
    """A box as docs/design.md describes it, parked under the floor."""
    body = spec.worldbody.add_body(name=name, mocap=True, pos=[0, 0, -10])
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[BOX, BOX, BOX_HEIGHT / 2],
                  contype=0, conaffinity=BOX_BIT, group=BOX_GROUP, rgba=[0.8, 0.1, 0.1, 1])


def build(name):
    """(model, data, body, box geoms) of one robot and one box."""
    spec = build_spec(name)
    add_box(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data, Body(ROBOTS[name], model, data), {model.geom("box0").id}


@pytest.fixture(scope="module", params=NAMES)
def world(request):
    return build(request.param)


@pytest.fixture(scope="module")
def arm_world():
    return build("go2_d1")


def reset(world, seed=0, joint_noise=0.0):
    world[2].reset(np.random.default_rng(seed), joint_noise)


def step(world, action, steps=1):
    model, data, body, _ = world
    for _ in range(steps):
        body.apply(action)
        mujoco.mj_step(model, data, round(1 / CONTROL_HZ / model.opt.timestep))


def zero(world):
    return np.zeros(len(world[2].robot.joints))


# -- The model -----------------------------------------------------------------

def test_layout(world):
    model, data, body, _ = world
    names = list(body.robot.joints + body.robot.arm_joints)
    assert model.nu == len(names) == model.njnt - 1
    assert [model.actuator(i).name for i in range(model.nu)] == names
    assert [model.joint(model.actuator_trnid[i, 0]).name for i in range(model.nu)] == names
    steps = 1 / CONTROL_HZ / model.opt.timestep
    assert np.isclose(steps, round(steps))
    # In BOX_GROUP there is nothing but boxes.
    assert [model.geom(g).name for g in range(model.ngeom) if model.geom_group[g] == BOX_GROUP] == ["box0"]


@pytest.mark.parametrize("seed", range(3))
def test_quadrupeds_stand_ten_seconds(world, seed):
    """The G1 cannot: with the soft joints that let it learn to walk, it topples after
    about 1.0 s without control. Standing is what the first training phase teaches."""
    reset(world, seed, joint_noise=0.05 * (seed > 0))
    body = world[2]
    if body.robot.name == "g1":
        pytest.skip("the G1 only stands with a policy")
    for _ in range(10 * CONTROL_HZ):
        step(world, zero(world))
        assert not body.fallen()
    assert body.feet_down.all()
    assert np.linalg.norm(body.position) < 0.15
    assert np.abs(world[1].qvel).max() < 0.05


@pytest.mark.parametrize("deviation", [0.37, 1.0])
def test_random_actions_do_not_blow_up(world, deviation):
    model, data, body, _ = world
    rng = np.random.default_rng(0)
    for seed in range(20):
        reset(world, seed, 0.05)
        for _ in range(100):
            step(world, rng.normal(0, deviation, len(zero(world))))
            assert np.abs(data.qvel).max() < 40
            if body.fallen():
                break
    assert data.warning.number.sum() == 0


def test_actions_move_the_targets(world):
    model, data, body, _ = world
    robot = body.robot
    reset(world)
    body.apply(np.full(len(robot.joints), 0.1))
    np.testing.assert_allclose(data.ctrl[body.joint_ctrl], robot.default_pose + 0.1 * robot.action_scale)
    body.apply(np.full(len(robot.joints), 50.0))      # clipped to 1, and to the joints' ranges
    assert np.all(data.ctrl[body.joint_ctrl] <= robot.default_pose + robot.action_scale + 1e-9)
    assert np.all(data.ctrl <= model.actuator_ctrlrange[:, 1])


def test_state_is_in_the_body_frame(world):
    model, data, body, _ = world
    reset(world)
    data.qpos[3:7] = [np.cos(0.5), 0, 0, np.sin(0.5)]       # turned 1 rad to the left
    data.qvel[:6] = [np.cos(1), np.sin(1), 0, 0, 0, 0.3]    # going where it looks
    assert np.isclose(body.yaw, 1)
    np.testing.assert_allclose(body.velocity_body, [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(body.gravity_body, [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(body.angular_velocity_body, [0, 0, 0.3])
    data.qpos[3:7] = [np.cos(0.1), 0, np.sin(0.1), 0]       # nose down by 0.2 rad
    np.testing.assert_allclose(body.gravity_body, [np.sin(0.2), 0, -np.cos(0.2)], atol=1e-12)


# -- The mirror ----------------------------------------------------------------

def mirror_joints(robot, values):
    n = len(robot.joints)
    legs, arm = values[:n], values[n:]
    return np.concatenate([legs[robot.mirror_index] * robot.mirror_sign,
                           arm[robot.arm_mirror_index] * robot.arm_mirror_sign])


def mirror_state(robot, qpos, qvel):
    """The state seen in a mirror standing on the plane y = 0."""
    base = qpos[:7] * [1, -1, 1, 1, -1, 1, -1]
    speed = qvel[:6] * [1, -1, 1, -1, 1, -1]        # rotation is a pseudovector
    return (np.concatenate([base, mirror_joints(robot, qpos[7:])]),
            np.concatenate([speed, mirror_joints(robot, qvel[6:])]))


def test_mirror_maps(world):
    robot = world[2].robot
    np.testing.assert_array_equal(robot.default_pose[robot.mirror_index] * robot.mirror_sign, robot.default_pose)
    np.testing.assert_array_equal(robot.action_scale[robot.mirror_index], robot.action_scale)
    values = np.random.default_rng(0).normal(size=len(robot.joints + robot.arm_joints))
    np.testing.assert_array_equal(mirror_joints(robot, mirror_joints(robot, values)), values)


def mirrored_run(world, seed, steps):
    """Random actions from a random state, next to the same in the mirror. Returns
    the largest difference after each step, and the number of contacts seen."""
    model, data, body, _ = world
    robot = body.robot
    rng = np.random.default_rng(seed)
    body.reset(rng, 0.1)
    data.qpos[:2] = rng.uniform(-1, 1, 2)
    turn = rng.uniform(-np.pi, np.pi) / 2                    # any heading
    data.qpos[3:7] = [np.cos(turn), 0, 0, np.sin(turn)]
    data.qvel[:] = rng.normal(0, 0.3, model.nv)
    data.qacc_warmstart[:] = 0
    twin = mujoco.MjData(model)
    twin.qpos[:], twin.qvel[:] = mirror_state(robot, data.qpos, data.qvel)
    twin.ctrl[:] = mirror_joints(robot, data.ctrl)
    twin_body = Body(robot, model, twin)
    differences, contacts = [], 0
    for _ in range(steps):
        action = rng.uniform(-1, 1, len(robot.joints))
        step((model, data, body, None), action)
        step((model, twin, twin_body, None), action[robot.mirror_index] * robot.mirror_sign)
        qpos, qvel = mirror_state(robot, data.qpos, data.qvel)
        qpos[3:7] *= np.sign(qpos[3:7] @ twin.qpos[3:7])     # q and -q are the same rotation
        differences.append(max(np.abs(qpos - twin.qpos).max(), np.abs(qvel - twin.qvel).max()))
        contacts += data.ncon
        assert body.fallen() == twin_body.fallen()
        if body.fallen():
            break
    return np.array(differences), contacts


def test_mirrored_physics(world):
    """The networks are built on this. Rounding errors grow with every contact, so
    a whole run is held to a looser bound than its first step."""
    runs = [mirrored_run(world, seed, steps=25) for seed in range(20)]
    first = [differences[0] for differences, _ in runs]
    longest = [differences.max() for differences, _ in runs]
    print(f"\n{world[2].robot.name}: first step {max(first):.1e}, "
          f"25 steps median {np.median(longest):.1e}, worst {max(longest):.1e}")
    assert sum(contacts for _, contacts in runs) > 100
    assert max(first) < 1e-10
    assert np.median(longest) < 1e-8


def test_a_wrong_mirror_is_caught(world):
    """The test above has teeth: one wrong sign and the runs separate at once."""
    sign = world[2].robot.mirror_sign
    sign[0] *= -1
    try:
        assert mirrored_run(world, 0, steps=1)[0][0] > 1e-3
    finally:
        sign[0] *= -1


# -- The arm -------------------------------------------------------------------

class GivenPose:
    """Stands in for a random generator: hands out one arm pose, then no more."""

    def __init__(self, pose):
        self.poses = iter([pose])

    def uniform(self, low, high, size=None):
        return next(self.poses) if size is None else np.zeros(size)


def test_arm_poses_are_random_free_and_symmetric(arm_world):
    model, data, body, _ = arm_world
    rng = np.random.default_rng(0)
    poses = []
    for _ in range(3000):
        body.reset(rng, 0.0)
        assert not np.isin(data.contact.geom, body.arm_geoms).any()
        poses.append(body.arm_position)
    poses = np.array(poses)
    assert np.all(poses.std(axis=0) > 0.3)
    # Joints that turn sideways are as often left as right ...
    sideways = body.robot.arm_mirror_sign < 0
    error = poses.std(axis=0) / np.sqrt(len(poses))
    assert np.all(np.abs(poses.mean(axis=0))[sideways] < 4 * error[sideways])
    # ... and the mirror image of an allowed pose is allowed.
    for pose in poses[:200]:
        mirrored = pose * body.robot.arm_mirror_sign
        body.reset(GivenPose(mirrored), 0.0)      # StopIteration if the pose were refused
        np.testing.assert_array_equal(body.arm_position, mirrored)


def test_same_seed_same_reset(arm_world):
    data = arm_world[1]
    reset(arm_world, 5, 0.1)
    first = data.qpos.copy()
    reset(arm_world, 5, 0.1)
    np.testing.assert_array_equal(data.qpos, first)


def test_arm_is_held_while_the_legs_move(arm_world):
    model, data, body, _ = arm_world
    rng = np.random.default_rng(1)
    for seed in range(20):
        reset(arm_world, seed, 0.05)
        pose = body.arm_position
        for _ in range(100):
            step(arm_world, rng.uniform(-1, 1, 12))
            if body.fallen():
                break
            assert np.abs(body.arm_position - pose).max() < 0.1
            assert not np.isin(data.contact.geom, body.arm_geoms).any()


# -- Falls ---------------------------------------------------------------------

def test_too_low_and_tipped(world):
    model, data, body, _ = world
    reset(world)
    assert not body.fallen()
    data.qpos[2] = body.robot.fall_height - 0.01
    assert body.fallen()
    reset(world)
    data.qpos[2] = 3.0
    for angle, fallen in ((0.7, False), (0.9, True), (np.pi, True)):
        for axis in (1, 2):
            data.qpos[3:7] = 0
            data.qpos[3], data.qpos[3 + axis] = np.cos(angle / 2), np.sin(angle / 2)
            mujoco.mj_forward(model, data)
            assert body.fallen() == fallen


@pytest.mark.parametrize("name, part, pose", [
    ("go2", "FL_calf", {"FL_thigh_joint": 2.6, "FL_calf_joint": -2.7}),
    ("go2", "RR_calf", {"RR_thigh_joint": 2.6, "RR_calf_joint": -2.7}),
    ("g1", "left_hand", {"left_shoulder_pitch_joint": 0.0, "left_elbow_joint": 1.5}),
    ("go2_d1", "d1_finger_L", {"d1_Joint2": 1.5, "d1_Joint3": 1.4}),
])
def test_one_part_on_the_floor_is_a_fall(name, part, pose):
    """The robot is level and high enough: only the contact can give the fall away."""
    model, data, body, _ = build(name)
    body.reset(np.random.default_rng(0), 0.0)
    data.qpos[body.arm_qpos] = 0
    for joint, value in pose.items():
        data.joint(joint).qpos[0] = value
    mujoco.mj_forward(model, data)
    geoms = [g for g in body.not_feet if model.geom_group[g] == 3
             and (model.geom(g).name.startswith(part) or model.body(model.geom_bodyid[g]).name == part)]

    def gap():
        return min(mujoco.mj_geomDistance(model, data, body.floor, g, 10.0, None) for g in geoms)

    for wanted, touching in ((-0.002, True), (0.02, False)):
        data.qpos[2] += wanted - gap()
        mujoco.mj_forward(model, data)
        assert body._touches(set(geoms), {body.floor}) == touching
        if touching:
            assert body.fallen()


def test_dropped_on_its_side_is_a_fall(world):
    model, data, body, _ = world
    reset(world)
    data.qpos[2] += 0.2
    data.qpos[3:7] = [np.cos(0.7), np.sin(0.7), 0, 0]
    step(world, zero(world), 50)
    assert body.fallen()
    assert body._touches(body.not_feet, {body.floor})


# -- Box hits ------------------------------------------------------------------

def test_every_part_can_hit_a_box(world):
    """Push the box into each collision geom of the robot in turn."""
    model, data, body, box = world
    reset(world)
    assert not body.box_hit(box)
    for g in [g for g in body.geoms if model.geom_group[g] == 3]:
        data.mocap_pos[0] = data.geom_xpos[g] + [0.95 * BOX, 0, 0]
        mujoco.mj_forward(model, data)
        assert body._touches({g}, box), model.geom(g).name or g
        assert body.box_hit(box)
    data.mocap_pos[0] = [0, 0, -10]
    mujoco.mj_forward(model, data)
    assert not body.box_hit(box)


def test_collision_shapes_cover_what_you_see(world):
    """A box pushed in from any side hits before it is 3 cm into the visible robot."""
    model, data, body, box = world
    reset(world)
    points = []
    for g in body.geoms:
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            start, count = model.mesh_vertadr[model.geom_dataid[g]], model.mesh_vertnum[model.geom_dataid[g]]
            points.append(model.mesh_vert[start:start + count] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    points = np.concatenate(points)
    points = points[points[:, 2] < BOX_HEIGHT]
    for axis in (0, 1):
        for side in (-1, 1):
            edge = (side * points[:, axis]).max()
            tip = points[(side * points[:, axis]).argmax()]
            for depth, hit in ((-0.03, False), (0.03, True)):
                position = np.array([tip[0], tip[1], BOX_HEIGHT / 2])
                position[axis] = side * (edge + BOX - depth)
                data.mocap_pos[0] = position
                mujoco.mj_forward(model, data)
                assert body.box_hit(box) == hit, (axis, side, depth)
    data.mocap_pos[0] = [0, 0, -10]


def test_box_does_not_touch_the_floor(world):
    model, data, body, box = world
    reset(world)
    data.mocap_pos[0] = [5, 0, BOX_HEIGHT / 2 - 0.1]
    mujoco.mj_forward(model, data)
    assert not np.isin(data.contact.geom, list(box)).any()
    data.mocap_pos[0] = [0, 0, -10]


# -- Cameras -------------------------------------------------------------------

@pytest.mark.parametrize("setup", ["onboard", "chase"])
@pytest.mark.parametrize("name", NAMES)
def test_mirrored_scene_gives_the_flipped_image(name, setup):
    robot = ROBOTS[name]
    spec = build_spec(name)
    for i in range(6):
        add_box(spec, f"box{i}")
    model = spec.compile()
    data = mujoco.MjData(model)
    body, camera = Body(robot, model, data), Camera(robot, model, data, setup)
    rng = np.random.default_rng(3)
    try:
        for _ in range(3):
            body.reset(rng, 0.2)
            turn, lean = rng.uniform(-0.3, 0.3, 2)
            data.qpos[1] = rng.uniform(-1, 1)
            data.qpos[3:7] = np.array([np.cos(turn), lean, 0, np.sin(turn)]) / np.hypot(1, lean)
            data.mocap_pos[:] = np.column_stack([rng.uniform(1.2, 6, 6), rng.uniform(-3, 3, 6), np.full(6, 0.6)])
            picture = camera.image().astype(int)
            hidden = camera.image(hide_boxes=True).astype(int)
            assert picture.shape == (64, 64, 3)
            assert np.mean(np.abs(picture - hidden).max(axis=2) > 30) > 0.01      # boxes seen, and left out
            data.qpos[:], _ = mirror_state(robot, data.qpos, data.qvel)
            data.mocap_pos[:, 1] *= -1
            mirrored = camera.image().astype(int)
            wrong = np.abs(picture[:, ::-1] - mirrored).max(axis=2)
            print(f"\n{name} {setup}: mean difference {wrong.mean():.2f} of 255, {np.mean(wrong > 40):.2%} pixels off by 40")
            # Not zero: smoothed edges differ (the graphics card samples each pixel at four
            # lopsided points), and the visible meshes are not perfect mirror images.
            assert wrong.mean() < 2.5
            assert np.mean(wrong > 40) < 0.03
            assert np.abs(picture - mirrored).max(axis=2).mean() > 3 * wrong.mean()     # the flip matters
    finally:
        camera.close()


def test_chase_camera_follows_yaw_not_roll(world):
    model, data, body, _ = world
    camera = Camera(body.robot, model, data, "chase", size=16)

    def view():
        camera.image()
        eye = camera.renderer.scene.camera[0]
        return np.array(eye.pos), np.array(eye.forward)

    try:
        reset(world)
        position, forward = view()
        assert position[2] > BOX_HEIGHT and abs(position[1]) < 0.05 and forward[1] == 0
        data.qpos[3:7] = [np.cos(0.2), np.sin(0.2), 0, 0]        # roll
        np.testing.assert_allclose(view()[1], forward, atol=1e-6)
        data.qpos[3:7] = [np.cos(0.5), 0, 0, np.sin(0.5)]        # 1 rad to the left
        turned = view()[1]
        assert np.isclose(np.arctan2(turned[1], turned[0]), 1, atol=1e-6)
    finally:
        camera.close()
