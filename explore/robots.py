"""The three robots behind one description: build the model, move it, judge it.

    import mujoco, numpy as np
    from explore.robots import ROBOTS, Body, Camera, build_spec
    model = build_spec("go2").compile()
    data = mujoco.MjData(model)
    body = Body(ROBOTS["go2"], model, data)
    body.reset(np.random.default_rng(0), joint_noise=0.05)
    body.apply(np.zeros(12))                 # hold the default pose
    mujoco.mj_step(model, data)

The models come from external/ and are patched in memory when they are loaded:
- one position actuator (PD control) per joint
- the left half is made the exact mirror image of the right half. The files
  differ by up to 2 mm and a few % of a link's inertia; without this the
  mirror maps below would only be roughly true
- every collision geom can touch the boxes
- one scene for all: grey floor, light from above, sky

See them all: explore/show_robots.py.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from explore.cameras import Camera, add_onboard_camera  # noqa: F401  (Camera is part of this module's interface)
from explore.common import BOX_BIT, EXTERNAL

# s, whole steps per action. The G1's is the one its file is tuned for, and the one it has
# learned to walk with. The quadrupeds are calm at 0.01 too, but MuJoCo asks for contacts
# (0.02 s) to last more than two steps.
TIME_STEP = {"go2": 0.005, "g1": 0.004, "go2_d1": 0.005}
ACTION_SCALE = 0.5       # rad of joint target per unit of action, every joint
MAX_TILT = 0.8           # rad from upright; beyond it the robot has fallen
MIRROR = np.array([1.0, -1.0, 1.0])     # the mirror image of a point: y changes sign

# Quadruped legs: PD gains and the torque limits of the real motors. The G1 keeps the gains
# of its file (75; ankles and wrists 20), which it has learned to walk with.
LEG_KP, LEG_KD = 50.0, 2.0
LEG_TORQUE = {"hip": 23.7, "thigh": 23.7, "calf": 45.4}
TRUNK_HALF_WIDTH = 0.095  # m. The files' trunk box is 0.047, half of what you see, and boxes would sink into it

# D1 arm: it is a load, not something the policy moves, so its servos are made
# strong enough to hold any pose while the legs shake it. (With the real 4.9 Nm
# a stretched arm uses 90% of the torque for its own weight.)
ARM_KP = (200, 200, 200, 80, 80, 80)
ARM_KD = (10, 10, 10, 2.5, 2.5, 2.5)
ARM_TORQUE = 30.0
ARM_CLEARANCE = 0.10     # m above the centre of the trunk: 1 cm over its top, where no leg can reach


@dataclass(frozen=True)
class Robot:
    name: str
    joints: tuple[str, ...]        # the joints the policy moves, in action order
    default_pose: np.ndarray       # rad, same order
    action_scale: np.ndarray       # rad of joint target per unit of action
    arm_joints: tuple[str, ...]    # held still
    base: str                      # name of the base body
    torso: str                     # name of the body that must stay upright: the base, if there is nothing above it
    fall_height: float             # m; base below this is a fall
    mirror_index: np.ndarray       # joint i of the mirrored robot is joint mirror_index[i] ...
    mirror_sign: np.ndarray        # ... times mirror_sign[i]
    arm_mirror_index: np.ndarray
    arm_mirror_sign: np.ndarray
    step_seconds: float            # one full cycle of the step clock
    foot_offsets: np.ndarray       # where in the cycle each foot starts its swing, 0 to 1, in the order of _FEET


def _twin(name):
    """The name of the same part on the other side; the name itself on the centre plane."""
    for a, b in (("left_", "right_"), ("FL", "FR"), ("RL", "RR"), ("d1_finger_L", "d1_finger_R")):
        if name.startswith(a):
            return b + name[len(a):]
        if name.startswith(b):
            return a + name[len(b):]
    return name


def _robot(name, joints, default_pose, base, fall_height, turns_sideways, step_seconds, foot_offsets,
           arm_joints=(), arm_turns_sideways=(), torso=None):
    """turns_sideways: words in the names of the joints that turn about x or z (roll
    and yaw). Those change sign in the mirror; joints about y (pitch) do not."""
    return Robot(
        name=name, joints=joints, default_pose=np.array(default_pose, dtype=float),
        action_scale=np.full(len(joints), ACTION_SCALE),
        arm_joints=arm_joints, base=base, torso=torso or base, fall_height=fall_height,
        mirror_index=np.array([joints.index(_twin(joint)) for joint in joints]),
        mirror_sign=np.array([-1.0 if any(word in joint for word in turns_sideways) else 1.0 for joint in joints]),
        arm_mirror_index=np.arange(len(arm_joints)),
        arm_mirror_sign=np.array([-1.0 if joint in arm_turns_sideways else 1.0 for joint in arm_joints]),
        step_seconds=step_seconds, foot_offsets=np.array(foot_offsets))


_LEG_JOINTS = tuple(f"{leg}_{part}_joint" for leg in ("FL", "FR", "RL", "RR") for part in ("hip", "thigh", "calf"))
_CROUCH = (0, 0.9, -1.8) * 4
_G1_JOINTS = tuple(
    [f"{side}_{part}_joint" for side in ("left", "right")
     for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + [f"{side}_{part}_joint" for side in ("left", "right")
       for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                    "wrist_roll", "wrist_pitch", "wrist_yaw")])
# Unitree's own standing pose for the G1 (unitree_rl_lab, FixStand).
_G1_STAND = (-0.1, 0, 0, 0.3, -0.2, 0) * 2 + (0, 0, 0) + (0, 0.25, 0, 0.97, 0.15, 0, 0) + (0, -0.25, 0, 0.97, -0.15, 0, 0)

# The gaits. Mirrored feet are half a cycle apart: that is what makes a step, and not a hop,
# the mirror image of itself half a cycle later (see ExploreEnv.wrong_feet).
_LEFT_RIGHT = 0.8, (0, 0.5)              # s; left, right. The cycle the G1 walked with before
_TROT = 0.5, (0, 0.5, 0.5, 0)            # s; FL with RR, then FR with RL

ROBOTS = {
    "go2": _robot("go2", _LEG_JOINTS, _CROUCH, "base", 0.15, ("hip",), *_TROT),
    "g1": _robot("g1", _G1_JOINTS, _G1_STAND, "pelvis", 0.45, ("roll", "yaw"), *_LEFT_RIGHT, torso="torso_link"),
    # The gripper is rigid: it is no use here, and its light, stiff fingers need a small time step.
    "go2_d1": _robot("go2_d1", _LEG_JOINTS, _CROUCH, "base_link", 0.15, ("hip",), *_TROT,
                     arm_joints=tuple(f"d1_Joint{i}" for i in range(1, 7)),
                     arm_turns_sideways=("d1_Joint1", "d1_Joint4", "d1_Joint6")),
}

_FILES = {
    "go2": "mujoco_menagerie/unitree_go2/go2.xml",
    "g1": "mujoco_menagerie/unitree_g1/scene_mjx.xml",   # the scene: it lists the pairs of geoms that collide
    "go2_d1": "go2_d1/Go2_D1_mjcf/go2-d1.xml",
}
# The geoms of each foot. Anything else on the floor is a fall.
_LEG_FEET = (("FL",), ("FR",), ("RL",), ("RR",))
_FEET = {
    "go2": _LEG_FEET,
    "g1": tuple(tuple(f"{side}_foot{part}_collision" for part in ("_box", "1", "2", "3")) for side in ("left", "right")),
    "go2_d1": _LEG_FEET,
}


# -- Building the model --------------------------------------------------------

def build_spec(name) -> mujoco.MjSpec:
    """The robot on a floor, ready for add_world() and compile()."""
    robot = ROBOTS[name]
    spec = mujoco.MjSpec.from_file(str(EXTERNAL / _FILES[name]))
    for old in [*spec.keys, *spec.sensors, *spec.lights, *spec.cameras]:
        spec.delete(old)
    if robot.arm_joints:
        _simplify_arm(spec)
    _make_symmetric(spec)
    if name == "g1":
        # The one foot capsule that is not the mirror image of its twin (1 mm).
        spec.geom("left_foot1_collision").fromto = [0.1, -0.026, -0.025, 0.05, -0.026, -0.025]
    else:
        _patch_quadruped(spec, robot)

    for geom in spec.geoms:
        if geom.classname.name != "visual" and geom.group >= 3:
            geom.group = 3              # one G1 geom sits in BOX_GROUP
            geom.contype |= BOX_BIT

    spec.option.timestep = TIME_STEP[name]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations, spec.option.ls_iterations = 20, 20
    _add_scene(spec)
    add_onboard_camera(spec, name)
    pose = [*robot.default_pose, *np.zeros(len(robot.arm_joints))]
    spec.add_key(name="home", qpos=[0, 0, 1, 1, 0, 0, 0, *pose], ctrl=pose)
    height = _standing_height(robot, spec.compile())
    spec.key("home").qpos = [0, 0, height, 1, 0, 0, 0, *pose]
    return spec


def _simplify_arm(spec):
    """Rigid gripper; one box per link instead of a lopsided mesh. Each box is the
    smallest that holds the mesh and its mirror image."""
    model = spec.compile()
    data = mujoco.MjData(model)         # all joints at 0: every link frame is parallel to the world
    mujoco.mj_kinematics(model, data)
    corners = {}                        # body name -> lowest and highest corner, world frame
    meshes = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_group[g] == 3]
    for g in meshes:
        start, count = (getattr(model, f"mesh_vert{x}")[model.geom_dataid[g]] for x in ("adr", "num"))
        points = model.mesh_vert[start:start + count] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        corners[model.body(model.geom_bodyid[g]).name] = points.min(axis=0), points.max(axis=0)
    for name, (low, high) in corners.items():
        other_low, other_high = corners[_twin(name)]
        low = np.minimum(low, [other_low[0], -other_high[1], other_low[2]])
        high = np.maximum(high, [other_high[0], -other_low[1], other_high[2]])
        body = spec.body(name)
        # _make_symmetric will put the link frames on the centre plane, the fingers' at +-y.
        frame = data.body(name).xpos.copy()
        frame[1] = body.pos[1] if _twin(name) != name else 0.0
        for geom in body.geoms:
            if geom.group == 3:
                geom.type, geom.meshname = mujoco.mjtGeom.mjGEOM_BOX, ""
                geom.pos, geom.size, geom.quat = (low + high) / 2 - frame, (high - low) / 2, [1, 0, 0, 0]
            else:
                geom.pos = geom.pos + data.body(name).xpos - frame
    for item in [*spec.equalities, spec.actuator("d1_J6"), spec.joint("d1_Joint_L"), spec.joint("d1_Joint_R")]:
        spec.delete(item)


def _make_symmetric(spec):
    """Give each pair of links the mean of one and the mirror image of the other:
    position, mass, centre of mass, inertia. A centre link is its own pair."""
    model = spec.compile()

    def inertia(body):                  # 3x3, in the axes of the link
        axes = np.zeros(9)
        mujoco.mju_quat2Mat(axes, model.body_iquat[body])
        axes = axes.reshape(3, 3)
        return axes @ np.diag(model.body_inertia[body]) @ axes.T

    flip = np.diag(MIRROR)
    for body in spec.bodies[1:]:
        a, b = model.body(body.name).id, model.body(_twin(body.name)).id
        body.pos = (model.body_pos[a] + MIRROR * model.body_pos[b]) / 2
        body.mass = (model.body_mass[a] + model.body_mass[b]) / 2
        body.ipos = (model.body_ipos[a] + MIRROR * model.body_ipos[b]) / 2
        moments, axes = np.linalg.eigh((inertia(a) + flip @ inertia(b) @ flip) / 2)
        axes[:, 0] *= np.sign(np.linalg.det(axes))      # a rotation, not a reflection
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, axes.flatten())
        body.fullinertia = np.full(6, np.nan)           # not used: inertia and iquat say it all
        body.inertia, body.iquat, body.explicitinertial = moments, quat, True


def _patch_quadruped(spec, robot):
    """Position actuators instead of torque motors, and the same legs and feet
    with and without the arm."""
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    gains = [(joint, LEG_KP, LEG_KD, LEG_TORQUE[joint.split("_")[1]]) for joint in robot.joints]
    gains += [(joint, kp, kd, ARM_TORQUE) for joint, kp, kd in zip(robot.arm_joints, ARM_KP, ARM_KD)]
    for name, kp, kd, torque in gains:
        joint = spec.joint(name)
        joint.actfrclimited = False                     # the limit is the actuator's
        actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=kp, kv=kd)
        actuator.ctrllimited, actuator.ctrlrange = True, joint.range
        actuator.forcelimited, actuator.forcerange = True, [-torque, torque]
    for name in robot.joints:
        spec.joint(name).damping = 0.1
    for foot in ("FL", "FR", "RL", "RR"):
        geom = spec.geom(foot)
        geom.friction, geom.solimp = [0.8, 0.02, 0.01], [0.9, 0.95, 0.001, 0.5, 2]      # the Go2 file's soft feet sink 2 cm
    trunk = next(geom for geom in spec.body(robot.base).geoms if geom.type == mujoco.mjtGeom.mjGEOM_BOX)
    trunk.size[1] = TRUNK_HALF_WIDTH
    # The front left shin cylinder is 1 mm thinner than the other three.
    left, right = (next(g for g in spec.body(f"{leg}_calf").geoms if g.type == mujoco.mjtGeom.mjGEOM_CYLINDER)
                   for leg in ("FL", "FR"))
    left.pos, left.size, left.quat = right.pos, right.size, right.quat


def _add_scene(spec):
    """Floor, light and sky. All of it is its own mirror image in the plane y = 0."""
    spec.visual.global_.offwidth = spec.visual.global_.offheight = 1024
    spec.stat.extent = 1.0              # m: the unit of the near and far drawing limits
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
    spec.visual.headlight.specular = [0, 0, 0]
    spec.visual.rgba.haze = [0.8, 0.88, 0.95, 1]     # the horizon, as the sky just above it
    for old in [spec.material("groundplane"), *spec.textures]:     # the G1 scene's own floor and sky
        if old is not None:
            spec.delete(old)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.45, 0.65, 0.85], rgb2=[0.8, 0.88, 0.95], width=128, height=768)
    spec.add_texture(name="tiles", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.42, 0.44, 0.46], rgb2=[0.5, 0.52, 0.54], width=256, height=256)
    textures = [""] * mujoco.mjtTextureRole.mjNTEXROLE
    textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    spec.add_material(name="tiles", textures=textures, texuniform=True, texrepeat=[0.5, 0.5])  # 2 m tiles
    floor = spec.geom("floor") or spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE)
    floor.size, floor.material = [0, 0, 0.05], "tiles"
    floor.pos = [0, 1, 0]               # a row of tiles is centred on y = 0
    # Straight down and without shadows: the same picture whichever way the robot turns.
    spec.worldbody.add_light(pos=[0, 0, 10], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                             diffuse=[0.5, 0.5, 0.5], specular=[0, 0, 0], castshadow=False)


def _standing_height(robot, model):
    """Base height at which the lowest foot of the home pose touches the floor."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_kinematics(model, data)
    return data.qpos[2] - _foot_gap(robot, model, data)


def _foot_gap(robot, model, data):
    floor = model.geom("floor").id
    return min(mujoco.mj_geomDistance(model, data, floor, model.geom(name).id, 10.0, None)
               for foot in _FEET[robot.name] for name in foot)


# -- Moving and judging it -----------------------------------------------------

class Body:
    """A robot inside a compiled model: reads its state, moves it, judges contacts."""

    def __init__(self, robot: Robot, model, data):
        self.robot, self.model, self.data = robot, model, data
        self.joint_qpos = np.array([model.joint(name).qposadr[0] for name in robot.joints])
        self.joint_qvel = np.array([model.joint(name).dofadr[0] for name in robot.joints])
        self.arm_qpos = np.array([model.joint(name).qposadr[0] for name in robot.arm_joints], dtype=int)
        self.arm_range = np.array([model.joint(name).range for name in robot.arm_joints]).reshape(-1, 2)
        self.joint_ctrl = np.array([model.actuator(name).id for name in robot.joints])
        self.arm_ctrl = np.array([model.actuator(name).id for name in robot.arm_joints], dtype=int)
        self.target_low, self.target_high = model.actuator_ctrlrange[self.joint_ctrl].T
        self.home = model.key("home").id

        base = model.body(robot.base).id
        self.torso = model.body(robot.torso).id
        self.floor = model.geom("floor").id
        self.geoms = {g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == base}
        self.feet = [{model.geom(name).id for name in foot} for foot in _FEET[robot.name]]
        self.not_feet = self.geoms - set().union(*self.feet)
        # The links that move with the arm's joints, for the choice of arm poses.
        arm_bodies = {b for b in range(model.nbody) if model.body(b).name.startswith(("d1_link", "d1_finger"))}
        self.arm_geoms = np.array([g for g in sorted(self.geoms)
                                   if model.geom_bodyid[g] in arm_bodies and model.geom_contype[g]], dtype=int)

    def reset(self, rng, joint_noise: float) -> None:
        """Home pose at the origin facing +x, each joint off by up to joint_noise rad, a random arm pose."""
        model, data = self.model, self.data
        mujoco.mj_resetDataKeyframe(model, data, self.home)
        if len(self.arm_qpos):
            self._draw_arm_pose(rng)
        data.qpos[self.joint_qpos] += rng.uniform(-joint_noise, joint_noise, len(self.joint_qpos))
        mujoco.mj_kinematics(model, data)
        data.qpos[2] -= _foot_gap(self.robot, model, data)      # the lowest foot on the floor
        mujoco.mj_forward(model, data)

    def _draw_arm_pose(self, rng):
        """Any pose the joints allow that keeps the whole arm above the back and
        clear of itself. The rule is the same left and right, and so are the poses."""
        model, data = self.model, self.data
        while True:
            data.qpos[self.arm_qpos] = rng.uniform(*self.arm_range.T)
            mujoco.mj_kinematics(model, data)
            up = np.abs(data.geom_xmat[self.arm_geoms].reshape(-1, 3, 3)[:, 2])
            lowest = data.geom_xpos[self.arm_geoms, 2] - np.sum(up * model.geom_size[self.arm_geoms], axis=1)
            if lowest.min() < data.qpos[2] + ARM_CLEARANCE:
                continue
            mujoco.mj_comPos(model, data)       # mj_collision needs it
            mujoco.mj_collision(model, data)
            if not np.isin(data.contact.geom, self.arm_geoms).any():
                break
        data.ctrl[self.arm_ctrl] = data.qpos[self.arm_qpos]

    def apply(self, action, swing=0.0) -> None:
        """Turn an action in [-1, 1] into joint targets. The arm keeps its own.
        swing: rad added to the target of each joint."""
        target = self.robot.default_pose + self.robot.action_scale * np.clip(action, -1.0, 1.0) + swing
        self.data.ctrl[self.joint_ctrl] = np.clip(target, self.target_low, self.target_high)

    # -- Contacts --

    def _touches(self, geoms, others) -> bool:
        return any((a in geoms and b in others) or (b in geoms and a in others)
                   for a, b in self.data.contact.geom.tolist())

    def fallen(self) -> bool:
        """Any part but the feet on the floor, too low, or tipped."""
        tilt = np.arccos(np.clip(-self.gravity_body[2], -1.0, 1.0))
        return bool(self.height < self.robot.fall_height or tilt > MAX_TILT
                    or self._touches(self.not_feet, {self.floor}))

    def box_hit(self, box_geoms) -> bool:
        """Any part of the robot, feet and arm included, against one of these geoms."""
        return self._touches(self.geoms, box_geoms)

    @property
    def feet_down(self) -> np.ndarray:
        return np.array([self._touches(foot, {self.floor}) for foot in self.feet])

    @property
    def lean(self) -> float:
        """rad between the torso and upright, in any direction."""
        return float(np.arccos(np.clip(self.data.xmat[self.torso, 8], -1.0, 1.0)))

    @property
    def foot_heights(self) -> np.ndarray:
        """m from the floor to the lowest point of each foot."""
        return np.array([min(mujoco.mj_geomDistance(self.model, self.data, self.floor, geom, 1.0, None) for geom in foot)
                         for foot in self.feet])

    # -- State. Read from qpos and qvel, which are up to date right after mj_step --

    @property
    def _rotation(self):
        """Body frame -> world, 3x3."""
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix, self.data.qpos[3:7])
        return matrix.reshape(3, 3)

    @property
    def position(self) -> np.ndarray:
        return self.data.qpos[:2].copy()

    @property
    def height(self) -> float:
        return float(self.data.qpos[2])

    @property
    def yaw(self) -> float:
        rotation = self._rotation
        return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    @property
    def velocity_body(self) -> np.ndarray:
        return self._rotation.T @ self.data.qvel[:3]

    @property
    def angular_velocity_body(self) -> np.ndarray:
        return self.data.qvel[3:6].copy()       # MuJoCo keeps it in the body frame

    @property
    def gravity_body(self) -> np.ndarray:
        """Which way is down, seen from the robot: (0, 0, -1) when upright."""
        return -self._rotation[2]

    @property
    def joint_position(self) -> np.ndarray:
        return self.data.qpos[self.joint_qpos] - self.robot.default_pose

    @property
    def joint_velocity(self) -> np.ndarray:
        return self.data.qvel[self.joint_qvel]

    @property
    def arm_position(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos]
