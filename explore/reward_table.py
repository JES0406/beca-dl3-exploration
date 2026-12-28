"""What the reward pays for scripted behaviours, before any training.

    python -m explore.reward_table          # prints the tables, saves runs/reward_table.md

A robot does what the reward pays for, not what we meant. So: which behaviour
collects the most? The robot is moved like a puppet (its pose is set, no
physics), but the observation, the reward and the end of the episode are the
environment's own. Learning looks ahead with a discount gamma, so the totals are
given discounted too: 0.99 looks about 2 s ahead, 0.995 about 4 s.
"""

import argparse

import mujoco
import numpy as np

from explore.common import BOX_HALF_WIDTH, CONTROL_HZ, IMAGE_SIZE, REPO
from explore.env import FULL_POSTURE, MAX_STEPS, WEIGHTS, ExploreEnv
from explore.robots import ROBOTS

GAMMAS = (1.0, 0.995, 0.99)
FALL_SECONDS = 0.6                # from upright to tipped over
BOX_EVERY = 4.0                   # m between the boxes of BoxRow


class BoxRow:
    """A field for these scripts: a box every 4 m on the straight line to the goal."""

    def near(self, xy, radius):
        x = BOX_EVERY * np.arange(1, 11)
        centres = np.column_stack([x, np.zeros(10)])
        distance = np.hypot(*(centres - xy).T)
        order = [i for i in np.argsort(distance) if distance[i] <= radius]
        return centres[order], np.full(len(order), BOX_HALF_WIDTH[1])


class NoCamera:
    """The reward does not look at the image, and drawing it is slow."""

    def image(self, hide_boxes=False):
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)

    def close(self):
        pass


class Puppet(ExploreEnv):
    """The environment, with a script instead of physics: script(t) gives the pose
    after t seconds as a dict with any of x, y (m) and pitch (rad, forwards)."""

    def __init__(self, robot, phase):
        super().__init__(robot, phase=phase)
        self.camera.close()
        self.camera = NoCamera()

    def play(self, script, style="plain"):
        """Run one episode. Returns every step's terms, and the last info. Styles:
        plain    slides, with all feet on the floor. For the gait term that is as bad as hopping
        steps    the feet are where the step clock wants them
        worst    in the air, tilted, shaking and out of posture so much that those penalties are full"""
        self.reset(seed=0)
        if self.phase == "dodge":
            self.pool.set_field(BoxRow())
        self.script, self.style = script, style
        self.home = self.model.key("home").qpos.copy()
        self.home[self.body.arm_qpos] = self.body.arm_position      # this episode's arm pose
        self.data.qpos[:] = self.home
        self._begin()
        steps, done = [], False
        while not done:
            shake = (-1.0) ** self.steps if style == "worst" else 0.0
            _, _, terminated, truncated, info = self.step(np.full(self.action_space.shape, shake))
            steps.append([info[f"reward/{name}"] for name in WEIGHTS])
            done = terminated or truncated
        return np.array(steps), info

    def _feet_down(self):
        if self.style == "steps":
            return (self.clock + self.robot.foot_offsets) % 1.0 >= 0.5
        return super()._feet_down()

    def _move(self, action):
        pose = {"x": 0.0, "y": 0.0, "pitch": 0.0, **self.script((self.steps + 1) / CONTROL_HZ)}
        x, y, pitch = pose["x"], pose["y"], pose["pitch"]
        height, qpos = self.home[2], self.data.qpos
        qpos[:] = self.home
        if self.style == "worst":
            pitch = 0.55                    # rad: past FULL_TILT, not yet a fall
            height += 0.4                   # in the air, so that no knee touches the floor
            bends = self.robot.mirror_sign > 0   # the pitch joints: the robot gets no wider
            qpos[self.body.joint_qpos[bends]] += FULL_POSTURE / np.sqrt(bends.mean())
        else:                               # tipping turns the robot about the floor below it
            x, height = x + height * np.sin(pitch), height * np.cos(pitch)
        qpos[:7] = x, y, height, np.cos(pitch / 2), 0, np.sin(pitch / 2), 0
        self.pool.update(self.body.position)
        mujoco.mj_forward(self.model, self.data)


# -- The scripts ----------------------------------------------------------------

def go(speed):
    return lambda t: {"x": speed * t}


def then_fall(script, after):
    """Follow the script, then tip over forwards, faster and faster."""
    return lambda t: {**script(t), "pitch": 0.9 * (max(t - after, 0.0) / FALL_SECONDS) ** 2}


def rock(t):
    """Back 0.5 m quickly (2.5 m/s), then forwards slowly (0.625 m/s), again and again."""
    t = t % 1.0
    return {"x": -2.5 * t if t < 0.2 else -0.5 + 0.625 * (t - 0.2)}


def weave(speed, side):
    """Pass every box with the robot's centre `side` metres off the line, and return to it in between."""
    def script(t):
        x = speed * t
        return {"x": x, "y": side * min(2 * np.sin(np.pi * max(x - BOX_EVERY / 2, 0) / BOX_EVERY) ** 2, 1)}
    return script


def beside_box(t):
    """Walk 1 m/s to a place beside the first box, almost touching it, and stay."""
    return {"x": min(t, BOX_EVERY), "y": min(t / 2, 1.0) * TOUCHING}


def beside_box_then_hit(t):
    """The same, but go sideways into the box on arrival, to end the episode."""
    return {"x": min(t, BOX_EVERY), "y": min(t / 2, 1.0) * TOUCHING - max(t - BOX_EVERY, 0.0)}


TOUCHING = BOX_HALF_WIDTH[1] + 0.35     # m from the box's centre
STILL = go(0.0)
ANYWHERE = {                            # name: (script, style)
    "stand still": (STILL, "plain"),
    "stand still, worst style": (STILL, "worst"),
    "fall at once": (then_fall(STILL, 0), "plain"),
    "dive forwards at 1 m/s": (then_fall(go(1.0), 0), "plain"),
    "stand 2 s, fall": (then_fall(STILL, 2), "plain"),
    "rock back and forth": (rock, "plain"),
    "backwards 0.3 m/s": (go(-0.3), "plain"),
}
NO_BOXES = {
    "forwards 0.3 m/s": (go(0.3), "plain"),
    "forwards 1.0 m/s": (go(1.0), "plain"),
    "forwards 0.3 m/s, stepping": (go(0.3), "steps"),
    "forwards 1.0 m/s, stepping": (go(1.0), "steps"),
    "forwards 0.3 m/s, worst style": (go(0.3), "worst"),
    "forwards 1.0 m/s, worst style": (go(1.0), "worst"),
    "forwards 0.3 m/s 2 s, fall": (then_fall(go(0.3), 2), "plain"),
    "forwards 0.3 m/s 5 s, fall": (then_fall(go(0.3), 5), "plain"),
    "forwards 1.0 m/s 2 s, fall": (then_fall(go(1.0), 2), "plain"),
}
BOXES = {
    "into a box at 0.3 m/s": (go(0.3), "plain"),
    "into a box at 1.0 m/s": (go(1.0), "plain"),
    "dodge at 0.3 m/s, safe distance": (weave(0.3, 1.0), "plain"),
    "dodge at 0.5 m/s, safe distance": (weave(0.5, 1.0), "plain"),
    "dodge at 1.0 m/s, safe distance": (weave(1.0, 1.0), "plain"),
    "dodge at 1.0 m/s, stepping": (weave(1.0, 1.0), "steps"),
    "dodge at 1.0 m/s, closely": (weave(1.0, TOUCHING), "plain"),
    "wait beside a box": (beside_box, "plain"),
    "wait beside a box, worst style": (beside_box, "worst"),
    "hit the box beside it": (beside_box_then_hit, "plain"),
    "hit the box beside it, worst style": (beside_box_then_hit, "worst"),
}
SCRIPTS = {"stand": {**ANYWHERE, **NO_BOXES}, "walk": {**ANYWHERE, **NO_BOXES}, "dodge": {**ANYWHERE, **BOXES}}

# What must hold, for every robot: (better, worse, the gammas it must hold for).
DISCOUNTED = (0.995, 0.99)
ENDING_NEVER_PAYS = [(better, worse, GAMMAS) for better in ("stand still", "stand still, worst style")
                     for worse in ("fall at once", "dive forwards at 1 m/s")] + [
                         ("stand still", "stand 2 s, fall", GAMMAS)]
NO_TRICKS = [("stand still", "rock back and forth", GAMMAS), ("stand still", "backwards 0.3 m/s", GAMMAS)]
MUST_HOLD = {
    "stand": ENDING_NEVER_PAYS + [("stand still", "forwards 1.0 m/s 2 s, fall", GAMMAS)],
    "walk": ENDING_NEVER_PAYS + NO_TRICKS + [
        ("forwards 0.3 m/s", "stand still", GAMMAS), ("forwards 1.0 m/s", "forwards 0.3 m/s", GAMMAS),
        ("forwards 0.3 m/s, stepping", "forwards 0.3 m/s", GAMMAS),
        ("forwards 1.0 m/s, stepping", "forwards 1.0 m/s", GAMMAS),
        ("forwards 0.3 m/s, worst style", "stand still", GAMMAS),
        ("forwards 0.3 m/s 5 s, fall", "stand still", DISCOUNTED),
        ("forwards 1.0 m/s 2 s, fall", "stand still", DISCOUNTED)],
    "dodge": ENDING_NEVER_PAYS + NO_TRICKS + [
        ("dodge at 0.3 m/s, safe distance", "stand still", GAMMAS),
        ("dodge at 1.0 m/s, stepping", "dodge at 1.0 m/s, safe distance", GAMMAS),
        ("dodge at 1.0 m/s, safe distance", "into a box at 1.0 m/s", GAMMAS),
        ("dodge at 1.0 m/s, safe distance", "dodge at 1.0 m/s, closely", GAMMAS),
        ("wait beside a box", "hit the box beside it", GAMMAS),
        ("wait beside a box, worst style", "hit the box beside it, worst style", DISCOUNTED),
        ("dodge at 1.0 m/s, closely", "into a box at 1.0 m/s", GAMMAS),
        ("into a box at 1.0 m/s", "stand still", DISCOUNTED),
        ("into a box at 0.3 m/s", "stand still", DISCOUNTED)],
}


def totals(steps):
    """The return for each gamma of GAMMAS."""
    rewards = steps.sum(axis=1)
    return {gamma: float(rewards @ gamma ** np.arange(len(rewards))) for gamma in GAMMAS}


def measure(robot, phase, torso_weight=None):
    """name -> (totals, sum of each term, seconds, m gained, how it ended)."""
    env = Puppet(robot, phase)
    if torso_weight is not None:
        env.set_torso_weight(torso_weight)
    rows = {}
    for name, (script, style) in SCRIPTS[phase].items():
        steps, info = env.play(script, style)
        end = "fall" if info["fall"] else "hit" if info["box_hit"] else ""
        rows[name] = totals(steps), steps.sum(axis=0), len(steps) / CONTROL_HZ, info["gain"], end
    env.close()
    return rows


def must_hold(robot, phase, torso_weight=None):
    """With its full weight for leaning, reached only once it walks, the clumsiest walk of the G1 has to
    be faster to beat standing."""
    clumsy, full = "forwards 0.3 m/s, worst style", torso_weight in (None, WEIGHTS["torso"])
    return [("forwards 1.0 m/s, worst style" if robot == "g1" and full and better == clumsy else better, worse, gammas)
            for better, worse, gammas in MUST_HOLD[phase]]


def broken_rules(robot, phase, rows, torso_weight=None):
    return [f"{better} ({rows[better][0][gamma]:.1f}) should beat {worse} ({rows[worse][0][gamma]:.1f}) at gamma {gamma}"
            for better, worse, gammas in must_hold(robot, phase, torso_weight) for gamma in gammas
            if rows[better][0][gamma] <= rows[worse][0][gamma]]


def as_markdown(robot, phase, rows):
    head = ["behaviour", "s", "m", "end", "total"] + [f"gamma {g}" for g in GAMMAS[1:]] + list(WEIGHTS)
    lines = [f"\n## {robot}, {phase}\n", "| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for name, (total, terms, seconds, gain, end) in sorted(rows.items(), key=lambda row: -row[1][0][0.995]):
        cells = [name, f"{seconds:.1f}", f"{gain:.1f}", end, *(f"{total[g]:.0f}" for g in GAMMAS),
                 *(f"{term:.0f}" for term in terms)]
        lines.append("| " + " | ".join(cells) + " |")
    broken = broken_rules(robot, phase, rows)
    lines.append("\n" + ("\n".join(f"- BROKEN: {rule}" for rule in broken) or f"All {len(MUST_HOLD[phase])} rules hold."))
    return "\n".join(lines)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    text = ["# Reward of scripted behaviours\n", f"Weights: {WEIGHTS}. Best first (gamma 0.995); "
            f"the columns after it are the terms, undiscounted. A full episode is {MAX_STEPS // CONTROL_HZ} s."]
    for robot in ROBOTS:
        for phase in SCRIPTS:
            text.append(as_markdown(robot, phase, measure(robot, phase)))
            print(text[-1], flush=True)
    path = REPO / "runs" / "reward_table.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(text) + "\n")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
