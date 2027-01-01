"""Short runs of the whole training loop on the fake environment."""

import json
import os
import signal
import subprocess
import sys

import numpy as np
import pytest
import torch

from explore import callbacks, runs, train
from explore.common import REPO
from explore.evidence import read_curves
from explore.runs import Policy, read_state, saved_policies
from fake_env import FakeEnv

SMALL = {"ppo": dict(n_steps=128, batch_size=64, n_epochs=2), "sac": dict(buffer_size=2000, learning_starts=50, batch_size=16)}


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(train, "REFILL", 100)
    monkeypatch.setattr(callbacks.Progress, "EVERY", 0.5)


def config(algorithm, seconds):
    return dict(algorithm=algorithm, name="x", robot="go2", camera="onboard", seed=0, hours=seconds / 3600, approved=False, commit="")


def run(algorithm, seconds, **kwargs):
    settings = {} if kwargs.get("resume") else SMALL[algorithm]
    return train.train(config(algorithm, seconds), evidence=False, env_class=FakeEnv, **settings, **kwargs)


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_train_stop_resume(algorithm, monkeypatch):
    monkeypatch.setattr(callbacks, "WINDOW", 5)
    seconds = {"ppo": 5, "sac": 12}[algorithm]       # SAC makes about 30 steps per second on a laptop
    folder = run(algorithm, seconds)
    state = read_state(folder / "final")
    # the fake robot never falls, and stands: it passes the first phase only
    assert state["curriculum"]["phase"] == "walk"
    assert (folder / "stand_passed" / "model.zip").exists()
    passed = read_state(folder / "stand_passed")
    assert passed["phase"] == "stand" and passed["curriculum"]["phase"] == "walk"     # learned in one, goes on in the other
    assert state["hours"] * 3600 >= seconds
    progress = json.loads((folder / "progress.json").read_text())
    assert progress["phase"] == "walk" and progress["steps"] > 0 and progress["fall"] == 0
    assert progress["steps_per_second"] > 0
    curves = read_curves(folder)
    assert {"episodes/gain", "curriculum/phase", "health/saturated", "reward/progress", "rollout/ep_rew_mean"} <= curves.keys()

    before = Policy(folder / "final")
    if algorithm == "ppo":      # a rate that no default gives
        state["learning_rate"] = 2.5e-5
        (folder / "final" / "state.json").write_text(json.dumps(state))
        monkeypatch.setattr(callbacks.AdaptiveLearningRate, "_on_rollout_start", lambda self: None)
    seen = {}
    learn = runs.ALGORITHMS[algorithm].learn

    def look(model, *args, **kwargs):
        seen["same"] = all(torch.equal(a.cpu(), b) for a, b in
                           zip(model.policy.state_dict().values(), before.model.policy.state_dict().values()))
        seen["steps"] = model.num_timesteps
        seen["mean"] = model.get_vec_normalize_env().obs_rms["state"].mean.copy()
        seen["phase"] = model.get_env().get_attr("next_phase")[0]
        result = learn(model, *args, **kwargs)
        seen["rate"] = model.lr_schedule(0.5)
        return result

    monkeypatch.setattr(runs.ALGORITHMS[algorithm], "learn", look)
    run(algorithm, seconds + 4, resume=True)
    assert seen["same"] and seen["steps"] == state["steps"] and seen["phase"] == ("walk", 0.0)
    assert np.array_equal(seen["mean"], before.normalizer.obs_rms["state"].mean)
    if algorithm == "ppo":
        assert seen["rate"] == 2.5e-5
    after = read_state(folder / "final")
    assert after["steps"] > state["steps"] and after["hours"] * 3600 >= seconds + 4
    assert after["curriculum"]["history"] == state["curriculum"]["history"]


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_very_short_episodes_are_all_counted(algorithm, monkeypatch):
    """An untrained robot falls at once: many episodes per rollout, some of one step."""
    monkeypatch.setattr(callbacks, "WINDOW", 10**6)
    env = FakeEnv()
    env.fall_chance = 0.6
    curriculum = callbacks.PhaseCurriculum()
    train.make_model(algorithm, env, **SMALL[algorithm]).learn(256, curriculum)
    lengths = [episode["length"] for episode in curriculum.episodes]
    assert len(lengths) == len(env.phases_seen) - 1 > 100      # every reset but the first ended an episode
    assert sum(lengths) + env.t == 256 and min(lengths) == 1
    assert curriculum.rate("fall") > 0.9 and curriculum.phase == "stand"


def test_a_kill_saves_a_checkpoint(monkeypatch):
    from stable_baselines3 import PPO
    learn = PPO.learn

    def killed(model, steps, callback, **kwargs):
        callback.callbacks[0]._on_rollout_end = lambda: os.kill(os.getpid(), signal.SIGTERM)
        return learn(model, steps, callback, **kwargs)

    monkeypatch.setattr(PPO, "learn", killed)
    folder = run("ppo", 60)
    assert not (folder / "final").exists()
    assert len(saved_policies(folder)) == 1
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


def test_saved_policy_acts_as_the_model():
    env = FakeEnv()
    model = train.make_model("ppo", env, **SMALL["ppo"])
    model.learn(256)
    (runs.RUNS / "x").mkdir()
    runs.write_json(runs.RUNS / "x/config.json", config("ppo", 1))
    runs.save(runs.RUNS / "x/final", model, {})
    policy = Policy(runs.RUNS / "x/final")
    observation, _ = env.reset(seed=1)
    batch = {key: value[None] for key, value in observation.items()}
    batch = model.get_vec_normalize_env().normalize_obs({**batch, "image": batch["image"].transpose(0, 3, 1, 2)})
    assert np.allclose(policy.act(observation), model.predict(batch, deterministic=True)[0][0], atol=1e-4)
    mirrored = env.mirror.observation(observation)       # and it keeps the symmetry, normaliser included
    assert np.allclose(policy.act(mirrored), env.mirror.action(policy.act(observation)), atol=1e-4)


@pytest.mark.parametrize("hours, approved, refused", [("24", False, True), ("0.17", False, True), ("0.1", False, False), ("24", True, False)])
def test_long_runs_need_approval(monkeypatch, hours, approved, refused):
    started = []
    monkeypatch.setattr(train, "train", lambda *args: started.append(args))
    monkeypatch.setattr(sys, "argv", ["train", "ppo", "--name", "y", "--hours", hours] + ["--approved"] * approved)
    if refused:
        with pytest.raises(SystemExit, match="approve"):
            train.main()
    else:
        train.main()
    assert bool(started) != refused


def test_resuming_for_longer_needs_approval(monkeypatch):
    (runs.RUNS / "x").mkdir()
    runs.write_json(runs.RUNS / "x/config.json", config("ppo", 60))
    monkeypatch.setattr(train, "train", lambda *args: pytest.fail("started"))
    monkeypatch.setattr(sys, "argv", ["train", "ppo", "--name", "x", "--resume", "--hours", "24"])
    with pytest.raises(SystemExit, match="approve"):
        train.main()


def test_commit_is_recorded():
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert runs.git_commit().startswith(commit) and len(commit) == 40


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_a_new_run_can_start_from_a_saved_policy(algorithm, monkeypatch, tmp_path):
    monkeypatch.setattr(callbacks, "WINDOW", 5)
    first = run(algorithm, {"ppo": 5, "sac": 12}[algorithm])
    start = first / "stand_passed"
    steps, before = read_state(start)["steps"], Policy(start)
    seen = {}
    learn = runs.ALGORITHMS[algorithm].learn

    def look(model, *args, **kwargs):
        seen["same"] = all(torch.equal(a.cpu(), b) for a, b in
                           zip(model.policy.state_dict().values(), before.model.policy.state_dict().values()))
        return learn(model, *args, **kwargs)

    monkeypatch.setattr(runs.ALGORITHMS[algorithm], "learn", look)
    settings = {**config(algorithm, 3), "name": "y", "seed": 1, "start_from": os.path.relpath(start, REPO)}
    second = train.train(settings, evidence=False, env_class=FakeEnv)
    state = read_state(second / "final")
    assert seen["same"]
    assert state["steps"] > steps and state["hours"] * 3600 < 5        # the steps count on, the hours do not
    assert state["curriculum"]["phase"] == "walk"
    assert read_state(first / "final")["steps"] != state["steps"]      # the first run is left as it was


def test_start_from_must_match(monkeypatch, tmp_path):
    source = tmp_path / "a"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({**config("ppo", 1), "trial": "none"}))
    monkeypatch.setattr(sys, "argv", ["train", "ppo", "--name", "b", "--robot", "g1", "--start-from", str(source)])
    with pytest.raises(SystemExit, match="robot"):
        train.main()


def test_sac_trains_with_a_normalised_critic():
    model = train.make_model("sac", FakeEnv("go2", "onboard"), buffer_size=100)
    assert sum(isinstance(m, torch.nn.LayerNorm) for m in model.critic_target.modules()) == 5


def test_target_critics_cannot_run_away():
    env = FakeEnv("go2", "onboard")
    model = train.make_model("sac", env, buffer_size=100)
    for saved in (False, True):
        if saved:       # the limit is also there after loading
            model.save(runs.RUNS / "m.zip")
            model = runs.ALGORITHMS["sac"].load(runs.RUNS / "m.zip", device="cpu")
        policy = model.policy
        with torch.no_grad():
            for network in (policy.critic, policy.critic_target):
                for q in network.q_networks:
                    q[-1].bias += 1e5
        obs = {key: torch.as_tensor(space.sample()[None]).to(model.device).float() for key, space in model.observation_space.spaces.items()}
        action = torch.zeros(1, *model.action_space.shape, device=model.device)
        assert all((q == policy.VALUE_LIMIT).all() for q in policy.critic_target(obs, action))
        assert all((q > 1e4).all() for q in policy.critic(obs, action))      # those that learn are free: a cut has no gradient


def test_the_torso_level_is_saved(monkeypatch):
    settings = {**config("ppo", 2), "robot": "g1"}
    folder = train.train(settings, evidence=False, env_class=FakeEnv, **SMALL["ppo"])
    state = read_state(folder / "final")
    assert state["torso_level"] == 0
    state["torso_level"] = 4
    (folder / "final" / "state.json").write_text(json.dumps(state))
    again = train.train({**settings, "hours": 5 / 3600}, resume=True, evidence=False, env_class=FakeEnv)
    assert read_state(again / "final")["torso_level"] in (3, 4)      # 3 if the fake robot stopped walking


def test_a_blind_policy_is_noticed():
    model = train.make_model("sac", FakeEnv("go2", "onboard"), buffer_size=600, learning_starts=300)
    sight = callbacks.Sight()
    model.learn(320, sight)
    assert sight.measure(model.replay_buffer) > 1e-5
    with torch.no_grad():       # its layer after the image never fires again
        model.actor.features_extractor.extractors["image"].own[1].bias -= 100
    assert sight.measure(model.replay_buffer) == 0


def test_sac_writes_its_sight_to_tensorboard(monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    monkeypatch.setattr(callbacks.Sight, "EVERY", 50)
    monkeypatch.setattr(callbacks.Sight, "SITUATIONS", 16)
    folder = train.train(config("sac", 2), evidence=False, env_class=FakeEnv, **SMALL["sac"])
    events = EventAccumulator(str(next(folder.glob("tensorboard/*"))))
    events.Reload()
    assert {"health/sight", "health/highest_value"} <= set(events.Tags()["scalars"])
