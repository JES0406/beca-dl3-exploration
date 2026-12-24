import mujoco
import numpy as np
import pytest

from explore.common import (BOX_BIT, BOX_GROUP, BOX_HALF_WIDTH, BOX_SPACING, FREE_RADIUS,
                            FULL_DENSITY, GOAL_DISTANCE)
from explore.world import POOL_RADIUS, POOL_SIZE, BoxField, BoxPool, add_world


def make_world(pool=POOL_SIZE):
    """A floor, two balls that fall on it (one has BOX_BIT, the other has not), boxes and goal."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1])
    for name, contype in ("robot", 1 | BOX_BIT), ("ghost", 1):
        body = spec.worldbody.add_body(name=name, pos=[0, 0, 0.5])
        body.add_freejoint()
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.2, 0, 0], contype=contype, conaffinity=0)
    add_world(spec, pool)
    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data, BoxPool(model, data)


def touching(model, data):
    return {frozenset((model.geom(c.geom1).name, model.geom(c.geom2).name)) for c in data.contact}


def pair_offsets(centres):
    """The vectors between every two boxes."""
    offsets = centres[:, None] - centres[None]
    return offsets[~np.eye(len(centres), dtype=bool)]


# -- the field ---------------------------------------------------------------

def test_same_seed_same_field():
    for a, b in zip(BoxField(3, 0.1).near((5, 5), 15), BoxField(3, 0.1).near((5, 5), 15)):
        assert np.array_equal(a, b)
    assert not np.array_equal(BoxField(3, 0.1).near((5, 5), 15)[0], BoxField(4, 0.1).near((5, 5), 15)[0])


def test_same_boxes_whatever_the_path():
    direct, wandering = BoxField(7, FULL_DENSITY), BoxField(7, FULL_DENSITY)
    for xy in np.random.default_rng(0).uniform(-40, 40, (200, 2)):
        wandering.near(xy, 5)
    for a, b in zip(direct.near((10, -5), 20), wandering.near((10, -5), 20)):
        assert np.array_equal(a, b)


def test_near_is_sorted_and_complete():
    field = BoxField(1, FULL_DENSITY)
    everything = field.near((0, 0), 40)[0]
    centres, half_widths = field.near((6, -9), 12)
    distance = np.linalg.norm(centres - (6, -9), axis=1)
    assert (np.diff(distance) >= 0).all() and distance.max() <= 12
    assert len(centres) == len(half_widths) == (np.linalg.norm(everything - (6, -9), axis=1) <= 12).sum()


def test_spacing_free_start_and_widths():
    for seed in range(30):
        centres, half_widths = BoxField(seed, FULL_DENSITY).near((0, 0), 25)
        assert np.linalg.norm(pair_offsets(centres), axis=1).min() >= BOX_SPACING
        assert np.linalg.norm(centres, axis=1).min() >= FREE_RADIUS
        assert half_widths.min() >= BOX_HALF_WIDTH[0] and half_widths.max() <= BOX_HALF_WIDTH[1]


@pytest.mark.parametrize("density", [FULL_DENSITY, FULL_DENSITY / 2])
def test_density_is_what_was_asked(density):
    counts = [len(BoxField(seed, density).near((200, 0), 60)[0]) for seed in range(20)]
    assert np.isclose(np.mean(counts) / (np.pi * 60 ** 2), density, rtol=0.05)


def test_density_limits():
    assert len(BoxField(0, 0).near((0, 0), 30)[0]) == 0
    for density in (-0.01, FULL_DENSITY + 0.01):
        with pytest.raises(ValueError):
            BoxField(0, density)


def test_no_grid_and_no_favourite_direction():
    centres = np.concatenate([BoxField(seed, FULL_DENSITY).near((0, 0), 60)[0] for seed in range(20)])
    n = len(centres)                                              # about 38,000
    # Left and right of the robot's line, within 4 standard deviations of a fair coin.
    assert abs((centres[:, 1] > 0).sum() - n / 2) < 4 * np.sqrt(n) / 2
    # Position modulo 1, 2, ... m is uniform: no trace of a grid of any of these sizes.
    for size in (1, 2, 3, 4, 8):
        shares = [np.histogram(centres[:, axis] % size, bins=8, range=(0, size))[0] / n for axis in (0, 1)]
        assert np.allclose(shares, 1 / 8, atol=0.01)
    # Neighbours are found equally often in every direction.
    angles = []
    for seed in range(20):
        offsets = pair_offsets(BoxField(seed, FULL_DENSITY).near((200, 0), 40)[0])
        offsets = offsets[np.linalg.norm(offsets, axis=1) < 2.5]
        angles.append(np.arctan2(offsets[:, 1], offsets[:, 0]))
    angles = np.concatenate(angles)
    assert np.allclose(np.histogram(angles, bins=8, range=(-np.pi, np.pi))[0] / len(angles), 1 / 8, atol=0.01)


# -- the pool ----------------------------------------------------------------

def test_pool_always_holds_every_box_in_range():
    model, data, pool = make_world()
    for seed in range(5):
        field = BoxField(seed, FULL_DENSITY)
        pool.set_field(field)
        xy, heading, before = np.zeros(2), 0.0, None
        rng = np.random.default_rng(seed)
        for _ in range(400):                                      # a random walk of 40 m
            pool.update(xy)
            mujoco.mj_kinematics(model, data)
            centres, half_widths = field.near(xy, POOL_RADIUS)
            up = data.geom_xpos[pool.geoms, 2] > 0
            shown = np.column_stack([data.geom_xpos[pool.geoms, :2], model.geom_size[pool.geoms, 0]])
            wanted = np.column_stack([centres, half_widths])
            assert np.array_equal(model.geom_rgba[pool.geoms, 3], up)     # the others are not drawn
            assert np.allclose(sorted(shown[up].tolist()), sorted(wanted.tolist()))
            assert np.allclose(data.geom_xpos[pool.geoms, 2] - model.geom_size[pool.geoms, 2], np.where(up, 0, -10.6))
            if before is not None:                                # only boxes at the edge come and go
                moved = (shown != before).any(axis=1)
                for boxes in shown[moved & up], before[moved & was_up]:
                    assert (np.linalg.norm(boxes[:, :2] - xy, axis=1) > POOL_RADIUS - 0.2).all()
            before, was_up = shown, up
            heading += rng.normal(0, 0.2)
            xy = xy + 0.1 * np.array([np.cos(heading), np.sin(heading)])


def test_pool_too_small_is_an_error():
    _, _, pool = make_world(pool=10)
    with pytest.raises(RuntimeError, match="raise the pool size"):
        pool.set_field(BoxField(0, FULL_DENSITY))


def test_boxes_come_back_after_a_reset_and_go_away_with_no_field():
    model, data, pool = make_world()
    pool.set_field(BoxField(0, FULL_DENSITY))
    placed = data.mocap_pos.copy()
    assert (placed[:, 2] > 0).any()
    mujoco.mj_resetData(model, data)
    pool.update((0, 0))
    assert np.array_equal(data.mocap_pos, placed)
    pool.set_field(None)
    assert (data.mocap_pos[:, 2] < 0).all() and pool.clearance((0, 0)) == np.inf


def test_clearance():
    _, _, pool = make_world()
    field = BoxField(0, FULL_DENSITY)
    pool.set_field(field)
    centres, half_widths = field.near((0, 0), 5)
    for (x, y), half in zip(centres, half_widths):
        assert pool.clearance((x, y)) == 0
        assert np.isclose(pool.clearance((x + half + 0.1, y)), 0.1)      # spacing keeps other boxes farther


def test_boxes_touch_only_geoms_with_the_box_bit():
    model, data, pool = make_world()
    field = BoxField(0, FULL_DENSITY)
    pool.set_field(field)
    x, y = field.near((0, 0), 5)[0][0]
    for body in "robot", "ghost":
        data.joint(model.body(body).jntadr[0]).qpos[:3] = x, y, 0.15     # inside a box and in the floor
    mujoco.mj_forward(model, data)
    pairs = touching(model, data)
    boxes = {model.geom(g).name for g in pool.geom_ids}
    assert {pair - boxes for pair in pairs if pair & boxes} == {frozenset({"robot"})}
    assert {frozenset({"robot", "floor"}), frozenset({"ghost", "floor"})} <= pairs
    assert len(pool.geom_ids) == POOL_SIZE
    assert (model.geom_group[pool.geoms] == BOX_GROUP).all()


def test_goal_pillar():
    model, data, _ = make_world()
    mujoco.mj_forward(model, data)
    goal = model.geom("goal")
    assert np.allclose(data.geom("goal").xpos, (GOAL_DISTANCE, 0, 6))    # stands on the floor
    assert np.allclose(goal.size[:2], (1.5, 6)) and goal.type == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert goal.contype == 0 and goal.conaffinity == 0
    # In sight from anywhere an episode can lead, without hiding what is next to the camera.
    assert model.stat.extent * model.vis.map.zfar > 90 and model.stat.extent * model.vis.map.znear < 0.05
