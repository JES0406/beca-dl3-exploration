"""The mirror, the symmetric networks and the symmetric normaliser."""

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

from explore.symmetry import Mirror, SymmetricNormalize, SymmetricPPOPolicy, SymmetricSACPolicy

# A made-up robot: actions 0 and 1 are a left-right pair of roll joints (they
# swap and change sign), 2 and 3 a pair of knees (swap only), 4 a waist (sign only).
MIRROR = Mirror(state_index=np.array([0, 1, 3, 2, 4]), state_sign=np.array([1, -1, 1, 1, 1]),
                action_index=np.array([1, 0, 3, 2, 4]), action_sign=np.array([-1, -1, 1, 1, -1]))


class RandomEnv(gym.Env):
    """Random observations and rewards; input 4 of the state is constant."""
    observation_space = gym.spaces.Dict({
        "image": gym.spaces.Box(0, 255, (64, 64, 3), np.uint8),
        "state": gym.spaces.Box(-np.inf, np.inf, (5,), np.float32),
        "goal": gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)})
    action_space = gym.spaces.Box(-1, 1, (5,), np.float32)

    def observe(self):
        state = self.np_random.normal(1.0, 2.0, 5).astype(np.float32)
        state[4] = 0.5
        return {"image": self.np_random.integers(0, 256, (64, 64, 3), np.uint8), "state": state,
                "goal": self.np_random.uniform(-1, 1, 2).astype(np.float32)}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self.observe(), {}

    def step(self, action):
        self.steps += 1
        return self.observe(), float(self.np_random.normal()), self.steps % 10 == 0, False, {}


def batch(n=16, seed=0):
    env = RandomEnv()
    env.reset(seed=seed)
    observations = [env.observe() for _ in range(n)]
    return {key: np.stack([o[key] for o in observations]) for key in observations[0]}


def scramble(policy):
    """Random changes to all weights: the symmetry may not depend on a small last layer."""
    torch.manual_seed(1)
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(0.3 * torch.randn_like(p) if p.dim() < 2 else 0.02 * torch.randn_like(p))


def make(algorithm, env=None, critic_norm=True, shared_eye=True):
    env = env or DummyVecEnv([RandomEnv])
    if algorithm is PPO:
        return PPO(SymmetricPPOPolicy, env, policy_kwargs={"mirror": MIRROR}, n_steps=32, batch_size=16,
                   n_epochs=2, device="cpu", seed=0)
    return SAC(SymmetricSACPolicy, env, policy_kwargs={"mirror": MIRROR, "critic_norm": critic_norm, "shared_eye": shared_eye}, buffer_size=200, learning_starts=20,
               batch_size=16, device="cpu", seed=0)


def tensors(policy, obs):
    return policy.obs_to_tensor(obs)[0]


def close(a, b):
    return torch.allclose(a, b, atol=1e-4, rtol=1e-4)


def test_mirror_twice_is_the_identity():
    obs = batch()
    for x in (obs, {k: torch.as_tensor(v) for k, v in obs.items()}, {k: v[0] for k, v in obs.items()}):
        twice = MIRROR.observation(MIRROR.observation(x))
        assert all((twice[k] == x[k]).all() for k in x)


def test_mirror_flips_the_width_of_both_image_layouts():
    obs = batch()
    channels_first = {**obs, "image": np.moveaxis(obs["image"], -1, 1)}
    last, first = MIRROR.observation(obs)["image"], MIRROR.observation(channels_first)["image"]
    assert (last == obs["image"][:, :, ::-1]).all()
    assert (np.moveaxis(first, 1, -1) == last).all()


@pytest.mark.parametrize("algorithm", [PPO, SAC])
def test_predict_is_equivariant(algorithm):
    model = make(algorithm)
    scramble(model.policy)
    obs = batch()
    action = model.predict(obs, deterministic=True)[0]
    mirrored = model.predict(MIRROR.observation(obs), deterministic=True)[0]
    assert np.abs(action).max() > 0.05 and np.std(action, axis=0).min() > 1e-3   # not trivially zero or constant
    assert np.allclose(mirrored, MIRROR.action(action), atol=1e-4)


def test_ppo_values_and_probabilities():
    policy = make(PPO).policy
    scramble(policy)
    obs, mirrored = tensors(policy, batch()), tensors(policy, MIRROR.observation(batch()))
    values = policy.predict_values(obs)
    assert values.shape == (16, 1) and values.std() > 1e-3
    assert close(values, policy.predict_values(mirrored))

    std = policy.get_distribution(obs).distribution.stddev
    assert close(std, std[:, MIRROR.action_index]) and not close(std[:, 0], std[:, 2])

    actions, forward_values, log_prob = policy.forward(obs)
    assert actions.shape == (16, 5) and log_prob.shape == (16,)
    assert close(forward_values, values)
    again = policy.evaluate_actions(obs, actions)
    assert close(again[0], values) and close(again[1], log_prob) and again[2].shape == (16,)
    other = policy.evaluate_actions(mirrored, MIRROR.action(actions))
    assert close(other[0], values) and close(other[1], log_prob)


def test_sac_critics_and_noise():
    policy = make(SAC).policy
    scramble(policy)
    obs, mirrored = tensors(policy, batch()), tensors(policy, MIRROR.observation(batch()))
    actions = torch.rand(16, 5) * 2 - 1
    for critic in (policy.critic, policy.critic_target):
        q, q_mirrored = critic(obs, actions), critic(mirrored, MIRROR.action(actions))
        assert len(q) == 2 and q[0].shape == (16, 1) and q[0].std() > 1e-3
        assert close(q[0], q_mirrored[0]) and close(q[1], q_mirrored[1])
        assert close(critic.q1_forward(obs, actions), q[0])
        assert not close(q[0], critic(obs, MIRROR.action(actions))[0])   # it does look at the action
    _, log_std, _ = policy.actor.get_action_dist_params(obs)
    _, log_std_mirrored, _ = policy.actor.get_action_dist_params(mirrored)
    assert log_std.std(dim=0).min() > 1e-3                                # it depends on the state
    assert close(log_std_mirrored, log_std[:, MIRROR.action_index])


@pytest.mark.parametrize("algorithm", [PPO, SAC])
def test_training_and_saving_keep_the_symmetry(algorithm, tmp_path):
    model = make(algorithm)
    model.learn(64)
    obs = batch()
    action = model.predict(obs, deterministic=True)[0]
    assert np.allclose(model.predict(MIRROR.observation(obs), deterministic=True)[0], MIRROR.action(action), atol=1e-4)
    model.save(tmp_path / "model")
    loaded = algorithm.load(tmp_path / "model", device="cpu")
    assert np.allclose(loaded.predict(obs, deterministic=True)[0], action, atol=1e-6)
    model.policy.save(tmp_path / "policy")
    policy = type(model.policy).load(tmp_path / "policy", device="cpu")
    assert np.allclose(policy.predict(obs, deterministic=True)[0], action, atol=1e-6)


def test_sde_is_refused():
    for algorithm, policy in ((PPO, SymmetricPPOPolicy), (SAC, SymmetricSACPolicy)):
        with pytest.raises(ValueError):
            algorithm(policy, DummyVecEnv([RandomEnv]), policy_kwargs={"mirror": MIRROR}, use_sde=True, device="cpu",
                      **({"buffer_size": 200} if algorithm is SAC else {}))


def normalizer(floor=0.1):
    return SymmetricNormalize(VecTransposeImage(DummyVecEnv([RandomEnv])), MIRROR, floor, norm_reward=False)


def test_normaliser_is_symmetric_and_touches_only_the_state():
    env = normalizer()
    env.seed(0)
    env.reset()
    for _ in range(50):
        env.step([np.zeros(5)])
    raw = batch()
    assert not np.allclose(env.obs_rms["state"].mean, 0, atol=0.1)
    normalized = env.normalize_obs(raw)
    assert (normalized["image"] == raw["image"]).all() and (normalized["goal"] == raw["goal"]).all()
    assert not np.allclose(normalized["state"], raw["state"], atol=0.1)
    mirrored = env.normalize_obs(MIRROR.observation(raw))
    assert np.allclose(mirrored["state"], MIRROR.state(normalized["state"]), atol=1e-5)
    assert np.allclose(env.unnormalize_obs(normalized)["state"], raw["state"], atol=1e-4)


def test_an_input_that_never_moved_does_not_blow_up():
    env = normalizer()
    env.reset()
    for _ in range(500):
        env.step([np.zeros(5)])
    assert env.obs_rms["state"].var[4] < 1e-3
    raw = batch()
    raw["state"][:, 4] = 0.6                       # 0.1 away from the only value ever seen
    assert np.abs(env.normalize_obs(raw)["state"][:, 4]).max() < 1.1


def test_normaliser_refuses_an_unequal_floor():
    with pytest.raises(ValueError):
        normalizer(floor=[0.1, 0.1, 0.1, 0.2, 0.1])


def test_normaliser_saves_and_loads(tmp_path):
    env = normalizer()
    env.reset()
    for _ in range(20):
        env.step([np.zeros(5)])
    env.save(tmp_path / "normalizer.pkl")
    loaded = SymmetricNormalize.load(tmp_path / "normalizer.pkl", VecTransposeImage(DummyVecEnv([RandomEnv])))
    assert isinstance(loaded, SymmetricNormalize)
    assert (loaded.normalize_obs(batch())["state"] == env.normalize_obs(batch())["state"]).all()
    loaded.reset()
    loaded.step([np.zeros(5)])


@pytest.mark.parametrize("algorithm", [PPO, SAC])
def test_normaliser_and_policy_together(algorithm):
    env = normalizer()
    model = make(algorithm, env)
    model.learn(64)
    obs = batch()
    action = model.predict(env.normalize_obs(obs), deterministic=True)[0]
    mirrored = model.predict(env.normalize_obs(MIRROR.observation(obs)), deterministic=True)[0]
    assert np.allclose(mirrored, MIRROR.action(action), atol=1e-4)


def values_after_scaling(critic_norm, scale):
    """Values of a new critic before and after all its hidden fully connected layers grow by `scale`."""
    model = make(SAC, critic_norm=critic_norm)
    obs = tensors(model.policy, batch())
    actions = torch.rand(16, 5) * 2 - 1
    with torch.no_grad():
        before = torch.cat(model.critic(obs, actions), 1)
        layers = [m for m in model.critic.modules() if isinstance(m, torch.nn.Linear) and m.out_features > 1]
        assert len(layers) == 5       # one after the images, two in each of the two critics
        for layer in layers:
            layer.weight *= scale
            layer.bias *= scale
        return before, torch.cat(model.critic(obs, actions), 1)


def test_a_normalised_critic_does_not_grow_with_its_weights():
    before, after = values_after_scaling(True, 30.0)
    assert torch.allclose(before, after, atol=1e-2)
    before, after = values_after_scaling(False, 30.0)
    assert (after - before).abs().max() > 10


def test_the_normalised_critic_is_learned_copied_and_saved(tmp_path):
    model = make(SAC)
    norms = [m for m in model.critic.modules() if isinstance(m, torch.nn.LayerNorm)]
    assert len(norms) == 5
    learned = {id(p) for group in model.critic.optimizer.param_groups for p in group["params"]}
    assert all(id(p) in learned for norm in norms for p in norm.parameters())
    start = norms[0].weight.detach().clone()
    model.learn(60)
    assert not torch.equal(start, norms[0].weight)
    model.save(tmp_path / "model.zip")
    loaded = SAC.load(tmp_path / "model.zip", device="cpu")
    for name in ("critic", "critic_target"):
        ours, theirs = getattr(model, name).state_dict(), getattr(loaded, name).state_dict()
        assert ours.keys() == theirs.keys() and all(torch.equal(ours[k], theirs[k]) for k in ours)


def conv_layers(critic):
    return [p for m in critic.modules() if isinstance(m, torch.nn.Conv2d) for p in m.parameters()]


def test_the_actor_sees_through_the_critics_eye():
    model = make(SAC)
    obs, actor, critic = tensors(model.policy, batch()), model.actor, model.critic
    assert not any(isinstance(m, torch.nn.Conv2d) for m in actor.modules())      # none of its own to lose
    act = lambda: actor.get_action_dist_params(obs)[0]
    before = act()
    with torch.no_grad():
        for p in conv_layers(critic):
            p.mul_(-1.0)
    assert not torch.allclose(before, act())                                     # it is the critic's eye, not a copy
    before, blind = act(), {**obs, "image": torch.zeros_like(obs["image"])}
    assert not torch.allclose(before, actor.get_action_dist_params(blind)[0])


def test_only_the_critic_trains_the_shared_eye():
    model = make(SAC)
    obs, eye = tensors(model.policy, batch()), conv_layers(model.critic)
    assert len(eye) == 6
    model.actor.get_action_dist_params(obs)[0].square().sum().backward()
    assert all(p.grad is None for p in eye)
    assert all(p.grad is not None for p in model.actor.features_extractor.parameters())
    ids = lambda optimizer: {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert not ids(model.actor.optimizer) & {id(p) for p in model.critic.parameters()}
    assert ids(model.actor.optimizer) == {id(p) for p in model.actor.parameters()}
    assert {id(p) for p in eye} <= ids(model.critic.optimizer)
    start = [p.detach().clone() for p in eye]
    model.learn(60)
    assert all(not torch.equal(a, b) for a, b in zip(start, eye))


def test_the_shared_eye_survives_saving_and_training_goes_on(tmp_path):
    model = make(SAC)
    model.learn(40)
    model.save(tmp_path / "model.zip")
    loaded = SAC.load(tmp_path / "model.zip", env=model.get_env(), device="cpu")
    obs = batch()
    assert np.allclose(model.predict(obs, deterministic=True)[0], loaded.predict(obs, deterministic=True)[0], atol=1e-6)
    eye = conv_layers(loaded.critic)
    assert loaded.actor.features_extractor.extractors["image"].eye[0] is loaded.critic.features_extractor.extractors["image"].cnn
    start = eye[0].detach().clone()
    loaded.learn(40)
    assert not torch.equal(start, eye[0])


def test_policies_from_before_the_shared_eye_still_work(tmp_path):
    model = make(SAC, shared_eye=False)
    assert sum(isinstance(m, torch.nn.Conv2d) for m in model.actor.modules()) == 3
    model.save(tmp_path / "model.zip")
    obs = batch()
    assert np.allclose(SAC.load(tmp_path / "model.zip", device="cpu").predict(obs, deterministic=True)[0], model.predict(obs, deterministic=True)[0], atol=1e-6)
