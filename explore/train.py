"""Train one robot with one camera, with PPO or SAC. Everything goes to runs/<name>/.

    python -m explore.train ppo --robot go2 --camera onboard --name go2_ppo --hours 0.1     # a trial
    python -m explore.train sac --robot go2 --camera onboard --name go2_sac --hours 24 --approved
    python -m explore.train sac --name go2_sac --resume            # after a crash, a reboot or Ctrl-C
    python -m explore.train ppo --robot g1 --name g1_b --start-from runs/g1_a/stand_passed ...     # a new run, not from zero
    python -m explore.status                                       # how is it going?
    tensorboard --logdir runs

A run of more than 10 minutes needs --approved: a person has looked at the
cameras, the reward and the settings first.

One environment per run. The phases follow measured success (explore/callbacks.py);
the run ends when its hours are over, whatever phase it is in. The hours count
the training of all its parts, not the time between a crash and --resume.

Resuming. The policy, the optimisers, the normaliser, the phase and the learning
rate continue from the newest saved policy, so at most an hour is lost. SAC's
replay buffer is not saved (it is about 3 GB, and saving it every hour would
write 70 GB a day). A resumed SAC run therefore first plays REFILL steps with
its policy without learning, and then learns from those and later steps only:
what it saw before the stop is gone. Expect its curves to dip for a while.
"""

import argparse
import os
import signal
from pathlib import Path

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

from explore.buffer import FrameReplayBuffer
from explore.callbacks import AdaptiveLearningRate, Keeper, PhaseCurriculum, Progress, RefillBuffer, Sight, TorsoRamp
from explore.common import REPO
from explore.env import TRIALS, ExploreEnv
from explore.robots import ROBOTS
from explore.runs import ALGORITHMS, RUNS, git_commit, read_config, read_state, saved_policies, write_json
from explore.symmetry import SymmetricNormalize, SymmetricPPOPolicy, SymmetricSACPolicy

FREE_HOURS = 10 / 60     # longer than this needs --approved
REFILL = 10_000          # SAC: steps in the buffer before learning starts, or starts again
FOREVER = 10**12         # steps: the hours end a run, not a number of steps

SETTINGS = {
    "ppo": dict(
        # One robot gives one long story per update. 8192 steps are 164 s: about
        # 5 full episodes, or 80 falls of 2 s. Shorter, and an update would follow the luck of one episode.
        n_steps=8192,
        batch_size=512,          # 16 minibatches per pass: large enough for a steady gradient from neighbouring steps
        n_epochs=5,              # data is scarce with one robot; the adaptive rate keeps 5 passes from going too far
        learning_rate=3e-4,      # only the start: AdaptiveLearningRate takes over
        gamma=0.995,             # looks about 200 steps = 4 s ahead: at 0.99, running into a box at 1 m/s pays more
                                 # than going round it at half the speed
        gae_lambda=0.95,         # usual value for walking robots
        clip_range=0.2,          # usual value
        ent_coef=0.0,            # actions are clipped to [-1, 1]: a bonus for noise makes it grow past the limits for free
        max_grad_norm=1.0,       # usual value for walking robots
        policy_kwargs=dict(
            net_arch=[256, 256],         # after the image network; the state has fewer than 110 numbers
            activation_fn=torch.nn.ELU,  # usual for walking robots: smooth joint targets
            log_std_init=-1.0,           # noise of 0.37: the default, 1, has a third of the actions beyond the limits
        ),
    ),
    "sac": dict(
        buffer_size=1_000_000,   # 5.5 hours of walking; about 3 GB (explore/buffer.py)
        learning_starts=REFILL,  # random steps first, so that the first updates see more than one fall
        batch_size=256,          # usual value
        learning_rate=3e-4,      # usual value; SAC has no KL to adapt it to
        gamma=0.995,             # as PPO, so that both want the same thing
        tau=0.005,               # usual value
        train_freq=1,            # learn after every step ...
        gradient_steps=1,        # ... once: the usual ratio of SAC
        ent_coef="auto_0.1",     # found automatically, but from 0.1 instead of 1: a step's reward is 1.15 at most
        policy_kwargs=dict(
            net_arch=[256, 256],
            critic_norm=True,    # keeps the critics from running away (explore/symmetry.py)
            shared_eye=True,     # keeps the actor from going blind (explore/symmetry.py)
        ),
    ),
}


def wrap(env, normalizer=None):
    """The environment as SB3 wants it. Images are turned to channels-first before
    the normaliser, because SAC stores what the normaliser received.
    normalizer: file of a saved one, to go on with its statistics."""
    venv = VecTransposeImage(DummyVecEnv([lambda: Monitor(env)]))
    if normalizer:
        return SymmetricNormalize.load(str(normalizer), venv)
    return SymmetricNormalize(venv, env.unwrapped.mirror, env.unwrapped.state_floor, norm_reward=False)


def make_model(algorithm, env, seed=0, **changes):
    """A new model on ExploreEnv `env`. changes: settings to use instead of SETTINGS."""
    settings = {**SETTINGS[algorithm], **changes}
    settings["policy_kwargs"] = {**settings["policy_kwargs"], "mirror": env.unwrapped.mirror}
    if algorithm == "sac":
        return SAC(SymmetricSACPolicy, wrap(env), seed=seed, replay_buffer_class=FrameReplayBuffer, **settings)
    return PPO(SymmetricPPOPolicy, wrap(env), seed=seed, **settings)


def train(config, resume=False, evidence=True, env_class=ExploreEnv, **changes):
    """Train a run until its hours are over or it is told to stop; returns its folder."""
    folder = RUNS / config["name"]
    algorithm = config["algorithm"]
    folder.mkdir(parents=True, exist_ok=True)
    state, latest = {}, None
    start = config.get("start_from")
    if resume:
        saved = saved_policies(folder)
        if not saved:
            raise SystemExit(f"{folder} has no saved policy to resume: delete it and start again")
        latest = saved[-1]
        state = read_state(latest)
        print(f"resuming {latest} at step {state['steps']}", flush=True)
    elif start:         # a new run that goes on from another run's policy: its steps count on, its hours do not
        latest = REPO / start
        state = {**read_state(latest), "hours": 0.0}
        print(f"starting from {latest} at step {state['steps']}", flush=True)
    curriculum = PhaseCurriculum(state.get("curriculum"))
    env = env_class(config["robot"], config["camera"], phase=curriculum.phase, density=curriculum.density,
                    trial=config.get("trial", "none"))

    if latest:
        model = ALGORITHMS[algorithm].load(latest / "model.zip", env=wrap(env, latest / "normalizer.pkl"))
        model.set_random_seed(config["seed"] + state["steps"])   # not the worlds of the first part again
    else:
        model = make_model(algorithm, env, config["seed"], **changes)
    write_json(folder / "config.json", config)
    model.tensorboard_log = str(folder / "tensorboard")

    rate = AdaptiveLearningRate(state["learning_rate"] if latest else model.learning_rate) if algorithm == "ppo" else None
    robot = ROBOTS[config["robot"]]
    torso = TorsoRamp(curriculum, state.get("torso_level", 0)) if robot.torso != robot.base else None
    keeper = Keeper(folder, config["hours"], curriculum, rate, state.get("hours", 0.0), evidence, torso)
    callbacks = [curriculum, Progress(folder, curriculum, keeper), keeper] + ([torso] if torso else [])
    if algorithm == "ppo":
        callbacks.append(rate)
    else:
        callbacks.append(Sight())
        if latest:
            callbacks.append(RefillBuffer(REFILL))

    # `kill` and Ctrl-C save the policy before ending
    before = {number: signal.signal(number, keeper.stop) for number in (signal.SIGTERM, signal.SIGINT)}
    model.learn(FOREVER, CallbackList(callbacks), log_interval=1 if algorithm == "ppo" else 10,
                tb_log_name=algorithm, reset_num_timesteps=not latest)
    for number, handler in before.items():
        signal.signal(number, handler)
    keeper.save("final" if keeper.finished() else f"checkpoints/{model.num_timesteps:010d}")
    env.close()
    keeper.finish_evidence()
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("algorithm", choices=ALGORITHMS)
    parser.add_argument("--name", required=True, help="run folder under runs/")
    parser.add_argument("--robot", choices=ROBOTS, default="go2")
    parser.add_argument("--camera", choices=("onboard", "chase"), default="onboard")
    parser.add_argument("--hours", type=float, help="training time, all parts of the run together (default: 10 minutes)")
    parser.add_argument("--trial", choices=TRIALS, default="none", help="a way to get steps instead of hops (explore/env.py)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-from", help="folder of a saved policy to go on from, of the same algorithm, robot and camera")
    parser.add_argument("--approved", action="store_true", help="a person approved this setup: may run longer than 10 minutes")
    parser.add_argument("--resume", action="store_true", help="go on with runs/<name>, with the robot and camera it began with")
    args = parser.parse_args()

    folder = RUNS / args.name
    if args.resume:
        config = read_config(folder)
        if config["algorithm"] != args.algorithm:
            raise SystemExit(f"{args.name} is a {config['algorithm']} run")
        if args.hours:      # an approval holds for the hours it was given for, or fewer
            config["approved"] = args.approved or (config["approved"] and args.hours <= config["hours"])
            config["hours"] = args.hours
    else:
        if folder.exists():
            raise SystemExit(f"{folder} exists: choose another --name, or --resume it")
        config = dict(algorithm=args.algorithm, name=args.name, robot=args.robot, camera=args.camera, trial=args.trial, seed=args.seed,
                      hours=args.hours or FREE_HOURS, approved=args.approved, commit=git_commit())
        if args.start_from:
            source = read_config(args.start_from)
            for key in ("algorithm", "robot", "camera", "trial"):
                if source[key] != config[key]:
                    raise SystemExit(f"{args.start_from} has {key} {source[key]}, not {config[key]}")
            config["start_from"] = os.path.relpath(Path(args.start_from).resolve(), REPO)
    if config["hours"] > FREE_HOURS and not config["approved"]:
        raise SystemExit("longer than 10 minutes: a person has to approve the setup first, then add --approved")
    train(config, args.resume)


if __name__ == "__main__":
    main()
