import numpy as np

from explore.common import goal_direction


def test_sign_and_size():
    assert goal_direction(0, 0, 0, (40, 0)) == 0
    assert np.isclose(goal_direction(0, 0, 0, (0, 5)), np.pi / 2)       # left
    assert np.isclose(goal_direction(0, 0, 0, (0, -5)), -np.pi / 2)     # right
    assert np.isclose(goal_direction(0, 0, 0.3, (40, 0)), -0.3)


def test_is_the_angle_everywhere():
    for theta in np.radians(np.arange(-179, 180)):
        assert np.isclose(goal_direction(0, 0, 0, (np.cos(theta), np.sin(theta))), theta)


def test_mirror_changes_the_sign():
    rng = np.random.default_rng(0)
    for x, y, yaw in rng.uniform(-3, 3, (100, 3)):
        assert np.isclose(goal_direction(x, y, yaw, (40, 0)), -goal_direction(x, -y, -yaw, (40, 0)))


def test_directly_behind_is_finite():
    assert np.isclose(abs(goal_direction(0, 0, np.pi, (40, 0))), np.pi)
