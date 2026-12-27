# Design: the parts and the contract between them

Code for students to read: small files, plain names, a docstring at the top of
each file that says what it does and how to run it. No option that nothing uses.

## The task

A robot starts at the origin facing +x. A goal stands 40 m ahead, too far to
reach in a 30 s episode. Boxes stand everywhere except around the start. The robot
must get as close to the goal as it can without touching a box or falling.

- Joint targets at 50 Hz (`CONTROL_HZ`), held by PD position control.
- The image is rendered at 10 Hz (`CAMERA_HZ`) and held in between.
- One environment per training run.

Frames: x forward, y left, z up. SI units, radians.

## Files

| file | owner | what |
|---|---|---|
| `explore/common.py` | shared | constants and `goal_direction` |
| `explore/world.py`, `bench_world.py` | world | the endless box field, the moving pool of boxes, the goal pillar; its speed |
| `explore/robots.py`, `cameras.py`, `show_robots.py` | robots | the three robots behind one description; cameras; falls and hits; pictures of it all |
| `explore/env.py`, `reward_table.py` | task | the Gymnasium environment: observation, reward, phases; what scripted behaviours earn |
| `explore/symmetry.py` | task | the left-right mirror, and networks that respect it |
| `explore/buffer.py`, `runs.py`, `callbacks.py`, `train.py` | tooling | training |
| `explore/evaluate.py`, `evidence.py`, `upload.py`, `status.py`, `bench_train.py` | tooling | measuring, videos, upload, status, training speed |

A file is edited only by its owner. A change to this contract is made here first.

## world.py

```python
class BoxField:
    """Where the boxes are: an endless field fixed by (seed, density)."""
    def __init__(self, seed: int, density: float): ...      # density in boxes per m2, 0..FULL_DENSITY
    def near(self, xy, radius) -> tuple[np.ndarray, np.ndarray]: ...
        # centres (n, 2) and half widths (n,), sorted by distance; the same boxes whatever the path taken

def add_world(spec: mujoco.MjSpec, pool: int) -> None:
    """Add `pool` mocap boxes (bodies and geoms "box0"...) and the goal pillar
    (body "goal", no collision), before compiling."""

class BoxPool:
    """Keeps the nearest boxes of a field in the model's pool; the rest wait under the floor."""
    def __init__(self, model, data): ...
    def set_field(self, field: BoxField | None) -> None: ...  # None: no boxes
    def update(self, xy) -> None: ...                         # call when the robot has moved
    def clearance(self, xy) -> float: ...                     # m from xy to the nearest box face, inf without boxes
    geom_ids: set[int]
```

Box collision: box geoms have `contype=0, conaffinity=BOX_BIT`. Robot collision
geoms get `contype |= BOX_BIT`, so boxes touch robots and nothing else.
Boxes are in geom group `BOX_GROUP`, so a camera can be told not to draw them
(the "hidden boxes" baseline). MuJoCo does not draw that group by default: set
`geomgroup[BOX_GROUP] = 1` in the `MjvOption`.

A reset of the MuJoCo data sends the boxes under the floor. After `Body.reset`:
`pool.update(xy)`, then `mj_forward`. In a normal step: `update`, then `mj_step`.

## robots.py

```python
@dataclass(frozen=True)
class Robot:
    name: str                      # "go2", "g1", "go2_d1"
    joints: tuple[str, ...]        # the joints the policy moves, in action order
    default_pose: np.ndarray       # rad, same order
    action_scale: np.ndarray       # rad of joint target per unit of action
    arm_joints: tuple[str, ...]    # held still; empty except go2_d1
    base: str                      # name of the base body
    torso: str                     # name of the body that must stay upright
    fall_height: float             # m; base below this is a fall
    mirror_index: np.ndarray       # joint i of the mirrored robot is joint mirror_index[i] ...
    mirror_sign: np.ndarray        # ... times mirror_sign[i]
    arm_mirror_index: np.ndarray; arm_mirror_sign: np.ndarray
    step_seconds: float            # one full cycle of the step clock
    foot_offsets: np.ndarray       # where in the cycle each foot starts its swing

ROBOTS: dict[str, Robot]

def build_spec(name) -> mujoco.MjSpec
    # floor "floor", light, robot with position actuators (one per joint, in the
    # order joints + arm_joints), one time step that divides 1/CONTROL_HZ,
    # collision geoms ready for the boxes; keyframe "home"

class Body:
    """A robot inside a compiled model: reads its state, moves it, judges contacts."""
    def __init__(self, robot: Robot, model, data): ...
    def reset(self, rng, joint_noise: float) -> None      # home pose at the origin facing +x, random joint offsets, random arm pose
    def apply(self, action) -> None                       # action in [-1, 1] to actuator targets
    def fallen(self) -> bool                              # any part but the feet on the floor, too low, or tipped
    def box_hit(self, box_geoms) -> bool
    feet_down: np.ndarray                                 # bool per foot
    position (x, y), height, yaw, velocity_body (3,), angular_velocity_body (3,), gravity_body (3,)
    joint_position (relative to default_pose), joint_velocity, arm_position

class Camera:
    """The policy's eye: setup is "onboard" or "chase"."""
    def __init__(self, robot, model, data, setup, size=IMAGE_SIZE): ...
    def image(self, hide_boxes=False) -> np.ndarray       # (size, size, 3) uint8; refreshes body and box positions itself
    def close(self) -> None
```

Both cameras lie on the robot's centre plane. The chase camera follows position
and yaw, not roll and pitch, and is above `BOX_HEIGHT`.

## env.py

```python
class ExploreEnv(gym.Env):
    def __init__(self, robot="go2", camera="onboard", phase="stand", density=0.0,
                 hide_boxes=False, render_mode=None, trial="none"): ...   # trial: a way to get steps, see TRIALS
    def set_phase(self, phase, density=0.0): ...          # "stand", "walk", "dodge"; from the next reset
    observation_space: Dict(image: (64, 64, 3) uint8, state: (n,) float32, goal: (2,) float32)
    action_space: Box(-1, 1, (len(robot.joints),))
    mirror: symmetry.Mirror
    pool: world.BoxPool           # pool.field is None in an episode without boxes
    body: robots.Body             # body.position: where the robot is
    state_floor: np.ndarray       # smallest standard deviation the normaliser divides by, per input
```

`goal` = (xi / pi, distance / GOAL_DISTANCE), xi from `common.goal_direction`. It is
never normalised. `state` is: gravity_body, velocity_body, angular_velocity_body,
joint_position, joint_velocity, last action, arm_position, step clock (cosine, sine).

The step clock turns once per `Robot.step_seconds` and starts anywhere. The mirror moves it by
half a cycle, so a symmetric policy can step left, right; without it, it can only hop. The
`gait` reward pays less for metres made with the feet against the clock.

`info` at the end of an episode: `fall`, `box_hit` (bools), `gain` (m closer to the
goal), `lateral` (mean |y|), `heading_error` (mean |xi|), `stepping` (share of feet that follow the clock), `lean` (mean angle of the torso from upright, rad), `length` (steps),
`survived` (reached the time limit). Every step: `reward/<term>` for each term.

`reset(seed=s)` fixes everything: field, joint offsets, arm pose.
`reset(options={"field_seed": int})` fixes the field alone, and makes sure the
episode has boxes. It only acts in the dodge phase, where the density is used
exactly as given.

## symmetry.py

```python
@dataclass(frozen=True)
class Mirror:
    state_index; state_sign; action_index; action_sign    # numpy arrays
    def observation(self, obs) -> dict      # numpy or torch, any batch shape: flips the image left-right, goal[0] -> -goal[0]
    def action(self, action)

class SymmetricPPOPolicy(MultiInputActorCriticPolicy)     # policy_kwargs: mirror=...
class SymmetricSACPolicy(sac MultiInputPolicy)

class SymmetricNormalize(VecNormalize)                    # `state` only; statistics of each batch and its mirror
    # SymmetricNormalize(VecTransposeImage(DummyVecEnv([...])), env.mirror, env.state_floor), in this order
```

pi(g s) = g pi(s), V(g s) = V(s), Q(g s, g a) = Q(s, a), exactly, for any weights;
action noise is equal for mirrored joints.

## Phases

| phase | boxes | reward for getting closer | passes when |
|---|---|---|---|
| stand | none | off | 90% of episodes without a fall |
| walk | none | on | 90% without a fall and mean gain of 10 m or more |
| dodge | density from low to `FULL_DENSITY`; 1 in 5 episodes box-free | on | never: runs to the end of the budget |

A phase is never skipped or forced.
