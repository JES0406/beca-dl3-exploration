"""How many steps per second does real training make on this machine?

    python -m explore.bench_train --robot go2 --camera onboard            # PPO and SAC alone
    python -m explore.bench_train --robot g1 --camera chase --side-by-side 1 2 4

Runs the real training loop (environment, camera, networks, updates) in the
dodge phase at full density, and throws the result away. With N side by side, the
number that matters is steps/s per run: hours x 3600 x that is what a run gets.

PPO is timed over whole rounds of collecting and learning. They are shorter than
in training (ROLLOUT steps), with the same number of updates per step. An untrained robot
falls soon, so there are more resets here than later in training.
"""

import argparse
import multiprocessing
import time

from stable_baselines3.common.callbacks import BaseCallback

from explore.common import FULL_DENSITY
from explore.env import ExploreEnv
from explore.robots import ROBOTS
from explore.train import FOREVER, make_model

ROLLOUT = 1024
WARM_UP = 300            # SAC: steps before learning starts
SMALLER = {"ppo": {"n_steps": ROLLOUT}, "sac": {"buffer_size": 50_000, "learning_starts": WARM_UP}}
FIRST = {"ppo": ROLLOUT, "sac": WARM_UP + 20}      # steps to skip: after them the loop is in its rhythm


class Clock(BaseCallback):
    """Times whole rounds of collecting and learning, for at least `seconds`."""

    def __init__(self, first, seconds, barrier):
        super().__init__()
        self.first, self.seconds, self.barrier = first, seconds, barrier
        self.start = self.speed = None

    def _on_rollout_start(self):     # the learning of the round before is over
        if self.start is None and self.num_timesteps >= self.first:
            self.barrier.wait(timeout=300)      # all runs are measured at the same time
            self.start = (time.perf_counter(), self.num_timesteps)
        elif self.start and time.perf_counter() - self.start[0] >= self.seconds:
            self.speed = (self.num_timesteps - self.start[1]) / (time.perf_counter() - self.start[0])

    def _on_step(self):
        return self.speed is None


def measure(algorithm, robot, camera, seconds, barrier, results):
    env = ExploreEnv(robot, camera, phase="dodge", density=FULL_DENSITY)
    clock = Clock(FIRST[algorithm], seconds, barrier)
    make_model(algorithm, env, **SMALLER[algorithm]).learn(FOREVER, clock)
    env.close()
    results.put(clock.speed)


def side_by_side(count, *what):
    context = multiprocessing.get_context("spawn")
    barrier, results = context.Barrier(count), context.Queue()
    processes = [context.Process(target=measure, args=(*what, barrier, results)) for _ in range(count)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    if any(process.exitcode for process in processes):
        raise SystemExit("a run of the benchmark failed, see above")
    return [results.get() for _ in processes]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=ROBOTS, default="go2")
    parser.add_argument("--camera", choices=("onboard", "chase"), default="onboard")
    parser.add_argument("--side-by-side", type=int, nargs="+", default=[1], metavar="N")
    parser.add_argument("--seconds", type=float, default=30, help="of measuring per row; starting up comes on top")
    args = parser.parse_args()

    print(f"{args.robot}, {args.camera} camera\n{'':10}{'runs':>5}{'steps/s per run':>17}{'all runs':>10}{'M steps in 24 h, per run':>27}")
    for algorithm in ("ppo", "sac"):
        for count in args.side_by_side:
            speeds = side_by_side(count, algorithm, args.robot, args.camera, args.seconds)
            mean = sum(speeds) / count
            print(f"{algorithm:10}{count:>5}{mean:>17.0f}{sum(speeds):>10.0f}{mean * 86400 / 1e6:>27.1f}", flush=True)


if __name__ == "__main__":
    main()
