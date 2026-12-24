"""FrameReplayBuffer must return exactly what SB3's own DictReplayBuffer returns."""

import numpy as np
import pytest
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import DictReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecTransposeImage

from explore import buffer
from explore.buffer import FrameReplayBuffer
from fake_env import FakeEnv


def same(a, b):
    for x, y in zip(a, b):
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            assert all(x[key].dtype == y[key].dtype and torch.equal(x[key], y[key]) for key in x)
        elif x is None:      # `discounts`, only used with n-step returns
            assert y is None
        else:
            assert x.dtype == y.dtype and torch.equal(x, y)


def fill(size, steps, fall_chance, normalize=False):
    """Two buffers fed with the same steps, stored the way SB3's SAC stores them."""
    env = FakeEnv()
    env.fall_chance = fall_chance
    venv = VecTransposeImage(DummyVecEnv([lambda: env]))
    if normalize:
        venv = VecNormalize(venv, norm_obs_keys=["state"], norm_reward=False)
    kwargs = dict(learning_starts=10**9, buffer_size=size, device="cpu", seed=3)
    ours = SAC("MultiInputPolicy", venv, replay_buffer_class=FrameReplayBuffer, **kwargs)
    theirs = DictReplayBuffer(size, venv.observation_space, venv.action_space, device="cpu",
                              handle_timeout_termination=True)
    add = ours.replay_buffer.add

    def add_to_both(*args):
        theirs.add(*args)
        add(*args)
        assert_same_everywhere(ours.replay_buffer, theirs, venv if normalize else None)

    ours.replay_buffer.add = add_to_both
    ours.learn(steps)
    return ours.replay_buffer, theirs


def assert_same_everywhere(ours, theirs, env):
    every = np.arange(theirs.size())
    same(ours._get_samples(every, env), theirs._get_samples(every, env))


@pytest.mark.parametrize("fall_chance", [0.0, 0.1, 0.7])     # time limits only, a mix, episodes of one step
@pytest.mark.parametrize("normalize", [False, True])
def test_same_samples_at_every_step(monkeypatch, fall_chance, normalize):
    monkeypatch.setattr(buffer, "CHUNK", 8)     # small, so that the store grows and is used again
    ours, theirs = fill(size=53, steps=400, fall_chance=fall_chance, normalize=normalize)   # goes round 7 times
    assert ours.full and theirs.full
    if fall_chance == 0:
        assert theirs.timeouts.any()
    else:
        assert (theirs.dones * (1 - theirs.timeouts)).any()
    for seed in range(20):      # sample() itself draws the same steps
        np.random.seed(seed)
        a = ours.sample(32)
        np.random.seed(seed)
        same(a, theirs.sample(32))


def test_frames_are_freed(monkeypatch):
    monkeypatch.setattr(buffer, "CHUNK", 8)
    ours, _ = fill(size=50, steps=1000, fall_chance=0.05)
    used = {*ours.image_at, *ours.next_image_at}
    assert len(used) + len(ours.free) == 8 * len(ours.chunks)
    assert not used & set(ours.free)


def test_identical_images_across_an_episode_end():
    """A black camera gives equal frames in a row: they share one place, and stay right."""
    space, action = FakeEnv().observation_space, FakeEnv().action_space
    ours, theirs = (cls(4, space, action, device="cpu") for cls in (FrameReplayBuffer, DictReplayBuffer))
    for t in range(15):
        obs, next_obs = ({"image": np.full((1, 64, 64, 3), value, np.uint8), "state": np.full((1, 6), t, np.float32),
                          "goal": np.zeros((1, 2), np.float32)} for value in (t // 6, (t + 1) // 6))
        for b in (ours, theirs):
            b.add(obs, next_obs, np.zeros((1, 4)), np.array([t]), np.array([t % 3 == 2]), [{}])
        assert_same_everywhere(ours, theirs, None)


def test_memory_per_million_steps():
    """Full episodes at 50 Hz with a 10 Hz camera."""
    env = FakeEnv()
    ours = FrameReplayBuffer(4 * buffer.CHUNK, env.observation_space, env.action_space, device="cpu")
    rng = np.random.default_rng(0)
    obs = None
    for t in range(ours.buffer_size):
        if t % 5 == 0:
            image = rng.integers(0, 256, (1, 64, 64, 3), dtype=np.uint8)
        next_obs = {"image": image, "state": np.zeros((1, 6), np.float32), "goal": np.zeros((1, 2), np.float32)}
        ours.add(obs or next_obs, next_obs, np.zeros((1, 4)), np.zeros(1), np.zeros(1), [{}])
        obs = next_obs
    gigabytes = 12288 * (len({*ours.image_at, *ours.next_image_at}) / ours.buffer_size) * 1e6 / 1e9
    assert gigabytes < 2.6
