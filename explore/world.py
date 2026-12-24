"""The world: an endless field of boxes, the moving pool that shows it, the goal pillar.

The field has no edge, but the physics only needs the boxes near the robot. So
the model holds a fixed number of boxes (the pool), and as the robot moves, boxes
that fall more than POOL_RADIUS behind are reused for the ones coming up ahead.

    spec = ...                               # floor and robot
    add_world(spec, POOL_SIZE)
    model = spec.compile(); data = mujoco.MjData(model)
    pool = BoxPool(model, data)
    pool.set_field(BoxField(seed=0, density=0.17))
    pool.update(robot_xy)                    # every control step, before mj_step
    pool.clearance(robot_xy)                 # m to the nearest box face

Boxes are in geom group BOX_GROUP, which MuJoCo does not draw by default: set
`geomgroup[BOX_GROUP] = 1` in the MjvOption to see them.

Speed and a video of the pool at work: python -m explore.bench_world
"""

import mujoco
import numpy as np

from explore.common import (BOX_BIT, BOX_GROUP, BOX_HALF_WIDTH, BOX_HEIGHT, BOX_SPACING,
                            FREE_RADIUS, FULL_DENSITY, GOAL_DISTANCE)

CELL = 4.0               # m, side of the squares the field is generated in; must be >= BOX_SPACING
POOL_RADIUS = 10.0       # m: every box with its centre this close to the robot is in the model
# At full density a 10 m disc holds 53 boxes on average, with a standard deviation of
# 4.2, and at most 76 in ten million discs. BoxPool raises an error if 100 is ever passed.
POOL_SIZE = 100
UNDER_THE_FLOOR = -10.0  # m, height where unused boxes wait

BOX_RGBA = (0.8, 0.1, 0.1, 1)     # red
GOAL_RGBA = (1.0, 0.8, 0.0, 1)    # yellow
GOAL_WIDTH, GOAL_HEIGHT = 3.0, 12.0
VIEW_DISTANCE = 100.0             # m: cameras must draw at least this far, to see the goal from anywhere


class BoxField:
    """Where the boxes are: an endless field fixed by (seed, density).

    1. Scatter candidate points at random, each with a random priority.
    2. Keep a candidate if no other within BOX_SPACING has a higher priority.

    This is a Matern type II process. Whether a box stands somewhere depends only
    on the candidates within BOX_SPACING of it, so the field is the same in
    whatever order it is explored, and no direction is special. Its density is
    known exactly: with c candidates per m2 and disc area A = pi BOX_SPACING^2, a
    candidate of priority p (0 to 1) survives with probability exp(-c A (1 - p)),
    and averaging over p gives density = (1 - exp(-c A)) / A. We solve it for c.
    """

    def __init__(self, seed: int, density: float):
        if not 0 <= density <= FULL_DENSITY:
            raise ValueError(f"density {density} is not between 0 and {FULL_DENSITY}")
        self.seed, self.density = int(seed), float(density)
        area = np.pi * BOX_SPACING ** 2
        self.candidates_per_m2 = -np.log(1 - self.density * area) / area
        self._candidates = {}    # cell -> its candidates, one row (x, y, half width, priority) each
        self._boxes = {}         # cell -> the ones that became boxes, rows (x, y, half width)

    def near(self, xy, radius) -> tuple[np.ndarray, np.ndarray]:
        """Centres (n, 2) and half widths (n,) of the boxes whose centre is within
        `radius` of xy, nearest first."""
        xy = np.asarray(xy, dtype=float)
        low = np.floor((xy - radius) / CELL).astype(int)
        high = np.floor((xy + radius) / CELL).astype(int)
        boxes = np.concatenate([self._boxes_in(i, j) for i in range(low[0], high[0] + 1)
                                for j in range(low[1], high[1] + 1)])
        distance = np.hypot(boxes[:, 0] - xy[0], boxes[:, 1] - xy[1])
        order = np.argsort(distance)
        boxes = boxes[order[distance[order] <= radius]]
        return boxes[:, :2], boxes[:, 2]

    def _candidates_in(self, i, j):
        if (i, j) not in self._candidates:
            # Each cell has its own generator, so it does not matter which is asked first.
            # SeedSequence takes no negative numbers: % turns cell -1 into 2**32 - 1.
            rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i % 2**32, j % 2**32)))
            n = rng.poisson(self.candidates_per_m2 * CELL ** 2)
            self._candidates[i, j] = np.column_stack([
                rng.uniform(i * CELL, (i + 1) * CELL, n), rng.uniform(j * CELL, (j + 1) * CELL, n),
                rng.uniform(*BOX_HALF_WIDTH, n), rng.uniform(0, 1, n)])
        return self._candidates[i, j]

    def _boxes_in(self, i, j):
        if (i, j) not in self._boxes:
            own = self._candidates_in(i, j)
            around = np.concatenate([self._candidates_in(i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
            distance = np.hypot(own[:, None, 0] - around[:, 0], own[:, None, 1] - around[:, 1])
            beaten = ((distance < BOX_SPACING) & (around[:, 3] > own[:, None, 3])).any(axis=1)
            at_start = np.hypot(own[:, 0], own[:, 1]) < FREE_RADIUS
            self._boxes[i, j] = own[~beaten & ~at_start, :3]
        return self._boxes[i, j]


def add_world(spec: mujoco.MjSpec, pool: int) -> None:
    """Add `pool` mocap boxes (bodies and geoms "box0"...) and the goal pillar
    (body "goal", no collision), before compiling."""
    for i in range(pool):
        body = spec.worldbody.add_body(name=f"box{i}", mocap=True, pos=[0, 0, UNDER_THE_FLOOR])
        # Compiled at the largest width: MuJoCo's precomputed bounds then hold for any width.
        body.add_geom(name=f"box{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[BOX_HALF_WIDTH[1], BOX_HALF_WIDTH[1], BOX_HEIGHT / 2],
                      rgba=BOX_RGBA, contype=0, conaffinity=BOX_BIT, group=BOX_GROUP)
    goal = spec.worldbody.add_body(name="goal", pos=[GOAL_DISTANCE, 0, GOAL_HEIGHT / 2])
    goal.add_geom(name="goal", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[GOAL_WIDTH / 2, GOAL_HEIGHT / 2, 0],
                  rgba=GOAL_RGBA, contype=0, conaffinity=0)
    # MuJoCo measures the cameras' near and far limits in units of the scene's size,
    # which it takes from the model unless told. With a goal 40 m away that would hide
    # everything closer than about 0.2 m to a camera, so fix the size at 1 m.
    if not spec.stat.extent > 0:      # NaN when not set
        spec.stat.extent = 1.0
    spec.visual.map.zfar = max(spec.visual.map.zfar, VIEW_DISTANCE / spec.stat.extent)


class BoxPool:
    """Keeps the nearest boxes of a field in the model's pool; the rest wait under the floor.

    A box keeps its place in the pool from when it comes within POOL_RADIUS until it
    leaves, so nothing changes near the robot."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        names = [model.geom(g).name for g in range(model.ngeom)]
        self.geoms = np.array([g for g, name in enumerate(names) if name.startswith("box") and name[3:].isdigit()],
                              dtype=int)
        self.geom_ids = {int(g) for g in self.geoms}
        self.mocap = model.body_mocapid[model.geom_bodyid[self.geoms]]
        self.set_field(None)

    def set_field(self, field: BoxField | None) -> None:
        """Change the field and show the boxes around the start. None: no boxes."""
        self.field = field
        self.slots = {}                                       # box centre (x, y) -> place in the pool
        self.unused = list(range(len(self.geoms)))
        self.model.geom_rgba[self.geoms, 3] = 0               # transparent: MuJoCo skips it when drawing
        self.positions = np.tile([0.0, 0.0, UNDER_THE_FLOOR], (len(self.geoms), 1))
        self.half_widths = np.zeros(len(self.geoms))
        self.update((0.0, 0.0))

    def update(self, xy) -> None:
        """Show every box within POOL_RADIUS of xy. Call it when the robot has moved,
        and after mj_resetData, which sends the boxes back under the floor. The boxes
        move at the next mj_step or mj_forward."""
        if self.field is not None:
            centres, half_widths = self.field.near(xy, POOL_RADIUS)
            if len(centres) > len(self.geoms):
                raise RuntimeError(f"{len(centres)} boxes within {POOL_RADIUS} m of {tuple(xy)}, "
                                   f"but the pool has {len(self.geoms)}: raise the pool size")
            near = dict(zip(map(tuple, centres.tolist()), half_widths))
            for centre in self.slots.keys() - near.keys():    # gone out of range
                slot = self.slots.pop(centre)
                self.unused.append(slot)
                self.positions[slot] = 0, 0, UNDER_THE_FLOOR
                self.model.geom_rgba[self.geoms[slot], 3] = 0
            for centre, half in near.items():
                if centre not in self.slots:                  # come into range
                    slot = self.slots[centre] = self.unused.pop()
                    self.positions[slot] = *centre, BOX_HEIGHT / 2
                    self.half_widths[slot] = half
                    self.model.geom_size[self.geoms[slot], :2] = half
                    self.model.geom_rgba[self.geoms[slot], 3] = 1
        self.data.mocap_pos[self.mocap] = self.positions

    def clearance(self, xy) -> float:
        """Horizontal distance (m) from xy to the nearest box face, 0 inside a box and
        inf without boxes. Give it the xy of the last update, or close to it: it only
        knows the boxes in the pool."""
        if not self.slots:
            return np.inf
        used = list(self.slots.values())
        outside = np.abs(np.asarray(xy) - self.positions[used, :2]) - self.half_widths[used, None]
        return float(np.linalg.norm(np.maximum(outside, 0), axis=1).min())
