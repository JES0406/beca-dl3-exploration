"""The left-right mirror, and networks that respect it for any weights.

Robots, boxes and goal look the same in a mirror. So the best action in a
mirrored situation is the mirrored action, and both situations are worth the
same. Writing g for the mirror:

    pi(g s) = g pi(s)        V(g s) = V(s)        Q(g s, g a) = Q(s, a)

The networks below do not have to learn this. Each one is run on the situation
and on its mirror image (one batch of double size), and the two answers are averaged:

    pi(s) = (f(s) + g f(g s)) / 2    V(s) = (v(s) + v(g s)) / 2    Q the same way as V

    model = PPO(SymmetricPPOPolicy, env, policy_kwargs={"mirror": mirror})
    model = SAC(SymmetricSACPolicy, env, policy_kwargs={"mirror": mirror})

The normaliser in front of the network must respect the mirror too:

    env = SymmetricNormalize(VecTransposeImage(env), mirror, floor)

VecTransposeImage goes inside: SAC stores the observations from before the
normaliser and needs their images with the channels first already.
"""

from dataclasses import dataclass

import numpy as np
import torch
from stable_baselines3.common.policies import ContinuousCritic, MultiInputActorCriticPolicy
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.sac.policies import Actor
from stable_baselines3.sac.policies import MultiInputPolicy as SACMultiInputPolicy


def _reorder(x, index, sign):
    """Entry i of the result is x[index[i]] * sign[i], for numpy or torch."""
    if isinstance(x, torch.Tensor):
        index = torch.as_tensor(index, device=x.device)
        sign = torch.as_tensor(sign, device=x.device, dtype=x.dtype)
    else:
        sign = np.asarray(sign, dtype=x.dtype)
    return x[..., index] * sign


@dataclass(frozen=True, eq=False)
class Mirror:
    """Entry i of a mirrored vector is entry index[i] of the vector, times sign[i].
    Mirroring twice changes nothing."""
    state_index: np.ndarray
    state_sign: np.ndarray
    action_index: np.ndarray
    action_sign: np.ndarray
    off: bool = False            # leave images and goal alone too: with identity maps, no symmetry at all

    def observation(self, obs):
        """The mirrored observation. Images may have their channels last (as the
        environment gives them) or first (as SB3 feeds them to a network)."""
        if self.off:
            return obs
        image, goal = obs["image"], obs["goal"]
        # Images are square: if the last two axes are equal, the last one is the width.
        width = -1 if image.shape[-1] == image.shape[-2] else -2
        flip = torch.flip if isinstance(image, torch.Tensor) else np.flip
        return {**obs,
                "image": flip(image, (width,)),
                "state": self.state(obs["state"]),
                "goal": _reorder(goal, np.array([0, 1]), np.array([-1, 1]))}

    def state(self, state):
        return _reorder(state, self.state_index, self.state_sign)

    def action(self, action):
        return _reorder(action, self.action_index, self.action_sign)

    # The two halves of a doubled batch: the situations, then their mirror images.

    def double(self, obs):
        mirrored = self.observation(obs)
        return {key: torch.cat([obs[key], mirrored[key]]) for key in obs}

    def average_actions(self, actions):
        plain, mirrored = actions.chunk(2)
        return (plain + self.action(mirrored)) / 2

    def average_spread(self, log_std):
        """The noise of mirrored joints: they swap places, but a spread has no sign."""
        plain, mirrored = log_std.chunk(2)
        return (plain + mirrored[..., torch.as_tensor(self.action_index, device=log_std.device)]) / 2


def average_values(values):
    plain, mirrored = values.chunk(2)
    return (plain + mirrored) / 2


# -- PPO -----------------------------------------------------------------------


class SymmetricPPOPolicy(MultiInputActorCriticPolicy):
    """SB3's policy, given a doubled batch. Action means are averaged in
    _get_action_dist_from_latent, which every path to an action goes through."""

    def __init__(self, *args, mirror, **kwargs):
        if kwargs.get("use_sde"):
            raise ValueError("state-dependent exploration (use_sde) would break the symmetry")
        self.mirror = mirror
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "mirror": self.mirror}

    def _get_action_dist_from_latent(self, latent_pi):
        mean = self.mirror.average_actions(self.action_net(latent_pi))
        log_std = self.mirror.average_spread(torch.stack([self.log_std, self.log_std]))[0]
        return self.action_dist.proba_distribution(mean, log_std)

    def forward(self, obs, deterministic=False):
        actions, values, log_prob = super().forward(self.mirror.double(obs), deterministic)
        return actions, average_values(values), log_prob

    def evaluate_actions(self, obs, actions):
        values, log_prob, entropy = super().evaluate_actions(self.mirror.double(obs), actions)
        return average_values(values), log_prob, entropy

    def get_distribution(self, obs):
        return super().get_distribution(self.mirror.double(obs))

    def predict_values(self, obs):
        return average_values(super().predict_values(self.mirror.double(obs)))


# -- SAC -----------------------------------------------------------------------


class SymmetricActor(Actor):
    def __init__(self, *args, mirror, **kwargs):
        if kwargs.get("use_sde"):
            raise ValueError("state-dependent exploration (use_sde) would break the symmetry")
        self.mirror = mirror
        super().__init__(*args, **kwargs)

    def get_action_dist_params(self, obs):
        """Mean (before the tanh, which keeps the symmetry: it is odd) and log std."""
        mean, log_std, extra = super().get_action_dist_params(self.mirror.double(obs))
        return self.mirror.average_actions(mean), self.mirror.average_spread(log_std), extra


def add_layer_norm(network):
    """Put a LayerNorm between every fully connected layer of `network` and the ReLU after it."""
    for parent in list(network.modules()):
        if not isinstance(parent, torch.nn.Sequential):
            continue
        layers = []
        for layer, after in zip(parent, [*parent[1:], None]):
            layers.append(layer)
            if isinstance(layer, torch.nn.Linear) and isinstance(after, torch.nn.ReLU):
                layers.append(torch.nn.LayerNorm(layer.out_features))
        for i, layer in enumerate(layers):
            parent.add_module(str(i), layer)     # replaces what had this number


class SymmetricCritic(ContinuousCritic):
    limit = None      # answers are cut to -limit ... limit, if given

    def __init__(self, *args, mirror, norm=False, **kwargs):
        """norm: LayerNorm in all fully connected layers, also the one after the images."""
        self.mirror = mirror
        super().__init__(*args, **kwargs)
        if norm:
            if self.share_features_extractor:
                raise ValueError("a normalised critic needs an image network of its own")
            add_layer_norm(self)

    def forward(self, obs, actions):
        both = torch.cat([actions, self.mirror.action(actions)])
        values = tuple(average_values(q) for q in super().forward(self.mirror.double(obs), both))
        return values if self.limit is None else tuple(q.clamp(-self.limit, self.limit) for q in values)

    def q1_forward(self, obs, actions):
        both = torch.cat([actions, self.mirror.action(actions)])
        return average_values(super().q1_forward(self.mirror.double(obs), both))


class SharedEye(torch.nn.Module):
    """The actor's view of the image: the critic's convolutions, then a layer of its own.
    The critic alone trains the convolutions; here they are only looked through."""

    def __init__(self, convolutions, features, size):
        super().__init__()
        self.eye = [convolutions]      # in a list, so that they do not count as the actor's own
        self.own = torch.nn.Sequential(torch.nn.Linear(features, size), torch.nn.LayerNorm(size), torch.nn.ReLU())

    def forward(self, image):
        with torch.no_grad():
            seen = self.eye[0](image)
        return self.own(seen)


class SymmetricSACPolicy(SACMultiInputPolicy):
    """SB3's policy with a symmetric actor and critics (the target critics too:
    they are built by the same make_critic).

    The target critics cannot answer beyond +-VALUE_LIMIT. The critics learn from them, so
    without a limit an error can feed itself: in one run the values went from 150 to 100,000
    within an hour and the robot forgot how to walk.

    critic_norm: LayerNorm in the critics. In another run their weights grew without end (from
    22 to 640 in 8.7 million steps), their errors with them, and they led the actor astray.
    With it, the size of a hidden layer's weights no longer changes what the critic says.

    shared_eye: the actor looks through the critic's convolutions (SharedEye), as in SAC-AE
    (arXiv 1910.01741) and DrQ (2004.13649). With convolutions of its own, in one run their last
    layer died while the robot learned to stand and walk, when the image is of no use yet: no unit
    ever fired again, no gradient could bring it back, and the robot never saw a box.

    Both are off unless asked for, so that policies saved before them still load."""

    VALUE_LIMIT = 300.0     # a step earns at most 1.15, so at gamma 0.995 no state is worth more than 230, plus the entropy

    def __init__(self, *args, mirror, critic_norm=False, shared_eye=False, **kwargs):
        self.mirror, self.critic_norm, self.shared_eye = mirror, critic_norm, shared_eye
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.critic_target.limit = self.VALUE_LIMIT
        if self.shared_eye:
            theirs, ours = self.critic.features_extractor.extractors["image"], self.actor.features_extractor.extractors
            layer = ours["image"].linear[0]
            ours["image"] = SharedEye(theirs.cnn, layer.in_features, layer.out_features).to(self.device)
            self.actor.optimizer = self.optimizer_class(self.actor.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "mirror": self.mirror, "critic_norm": self.critic_norm, "shared_eye": self.shared_eye}

    def make_actor(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return SymmetricActor(mirror=self.mirror, **kwargs).to(self.device)

    def make_critic(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return SymmetricCritic(mirror=self.mirror, norm=self.critic_norm, **kwargs).to(self.device)


# -- The normaliser --------------------------------------------------------------


class SymmetricMeanStd(RunningMeanStd):
    """Running mean and variance of the states seen and of their mirror images."""

    def __init__(self, shape, mirror):
        super().__init__(shape=shape)
        self.mirror = mirror

    def update(self, states):
        super().update(np.concatenate([states, self.mirror.state(states)]))


class SymmetricNormalize(VecNormalize):
    """Normalises `state` only: (state - mean) / max(std, floor).

    floor: the smallest standard deviation to divide by, one number per input.
    An input that has hardly moved so far has a tiny standard deviation;
    without a floor, its first real movement would arrive as a huge number.
    Save and load as any VecNormalize: normalizer.save(path), SymmetricNormalize.load(path, env)."""

    def __init__(self, venv, mirror, floor, **kwargs):
        super().__init__(venv, norm_obs_keys=["state"], **kwargs)
        shape = self.observation_space["state"].shape
        self.floor = np.broadcast_to(np.asarray(floor, dtype=float), shape).copy()
        if not np.allclose(self.floor, self.floor[mirror.state_index]):
            raise ValueError("mirrored inputs need the same floor")
        self.obs_rms = {"state": SymmetricMeanStd(shape, mirror)}

    def _scale(self, rms):
        return np.maximum(np.sqrt(rms.var), self.floor)

    def _normalize_obs(self, obs, obs_rms):
        return np.clip((obs - obs_rms.mean) / self._scale(obs_rms), -self.clip_obs, self.clip_obs)

    def _unnormalize_obs(self, obs, obs_rms):
        return obs * self._scale(obs_rms) + obs_rms.mean
