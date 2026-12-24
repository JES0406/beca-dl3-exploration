"""Numbers every part shares, and the direction of the goal.

    from explore.common import goal_direction
    goal_direction(x=0, y=0, yaw=0.3, goal=(40, 0))   # -0.3: the goal is to the right
"""

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXTERNAL = REPO / "external"     # robot models, downloaded by setup/setup.sh

CONTROL_HZ = 50          # the policy sets joint targets 50 times per second
CAMERA_HZ = 10           # the image is refreshed 10 times per second and held in between
IMAGE_SIZE = 64          # pixels, square
EPISODE_SECONDS = 30
GOAL_DISTANCE = 40.0     # m straight ahead of the start: out of reach in one episode

BOX_HEIGHT = 1.2         # m: too tall to step over
BOX_HALF_WIDTH = (0.15, 0.25)
BOX_SPACING = 1.25       # m between centres: gaps of at least 0.75 m side to side, 0.54 m corner to corner
FREE_RADIUS = 1.5        # m around the start without box centres
FULL_DENSITY = 0.17      # boxes per m2
BOX_BIT = 2              # collision bit: boxes touch robots and nothing else
BOX_GROUP = 4            # geom group of the boxes, so that a camera can leave them out


def goal_direction(x, y, yaw, goal):
    """Signed geodesic distance on the circle of directions, from straight ahead
    to the goal: in [-pi, pi], positive when the goal is to the left.

    With theta the angle to the goal, t = sin(theta) / (1 + cos(theta)) is its
    stereographic coordinate, projected from "directly behind". The circle's
    metric in t is 4 / (1 + t^2)^2 dt^2, so the arc from 0 to t is 2 arctan(t).
    atan2 computes the same and also works directly behind, where t is infinite."""
    dx, dy = goal[0] - x, goal[1] - y
    distance = np.hypot(dx, dy)
    if distance < 1e-9:      # on the goal: no direction
        return 0.0
    cos = (dx * np.cos(yaw) + dy * np.sin(yaw)) / distance
    sin = (dy * np.cos(yaw) - dx * np.sin(yaw)) / distance
    return float(2 * np.arctan2(sin, 1 + cos))
