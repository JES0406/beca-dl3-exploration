"""The reward must pay for walking to the goal, never for standing still or ending early."""

import pytest

from explore.callbacks import TorsoRamp
from explore.reward_table import SCRIPTS, broken_rules, measure
from explore.robots import ROBOTS


@pytest.mark.parametrize("phase", SCRIPTS)
@pytest.mark.parametrize("robot", ROBOTS)
def test_the_right_behaviour_pays(robot, phase):
    rows = measure(robot, phase)
    assert broken_rules(robot, phase, rows) == []
    if phase != "stand":
        best = max(rows, key=lambda name: rows[name][0][0.995])
        assert best == {"walk": "forwards 1.0 m/s, stepping", "dodge": "dodge at 1.0 m/s, stepping"}[phase]


def test_a_clumsy_first_walk_pays_before_the_torso_ramp():
    weight = TorsoRamp.FIRST
    assert broken_rules("g1", "walk", measure("g1", "walk", weight), weight) == []
