"""The training tools on the real environment: a few hundred steps of a Go2. Needs rendering."""

import numpy as np
import pytest
from stable_baselines3.common.buffers import DictReplayBuffer

from explore import runs, train
from explore.common import FULL_DENSITY
from explore.env import ExploreEnv
from explore.evaluate import evaluate, run_episode, seeds
from test_buffer import assert_same_everywhere

SMALL = {"ppo": dict(n_steps=128, batch_size=64, n_epochs=1), "sac": dict(buffer_size=150, learning_starts=250, batch_size=16)}


@pytest.fixture(scope="module", params=["ppo", "sac"])
def policy(request, tmp_path_factory):
    env = ExploreEnv("go2", "onboard", phase="dodge", density=FULL_DENSITY)
    model = train.make_model(request.param, env, **SMALL[request.param])
    if request.param == "sac":      # every step also goes to SB3's own buffer, and both must agree
        ours, venv = model.replay_buffer, model.get_vec_normalize_env()
        theirs = DictReplayBuffer(150, venv.observation_space, venv.action_space, device=ours.device)
        add = ours.add
        ours.add = lambda *args: (add(*args), theirs.add(*args))
    model.learn(256)
    if request.param == "sac":
        assert ours.full
        assert_same_everywhere(ours, theirs, venv)
        frames = len({*ours.image_at, *ours.next_image_at})
        assert frames < 150 / 2     # SB3 keeps 300 images for these 150 steps
        del ours.add
    env.close()
    run = tmp_path_factory.mktemp("runs") / "x"
    run.mkdir()
    runs.write_json(run / "config.json", dict(algorithm=request.param, name="x", robot="go2", camera="onboard"))
    runs.save(run / "final", model, {})
    return run / "final"


class Short:
    """A policy that throws the robot over, so that episodes are short."""

    def __init__(self, policy):
        self.policy = policy

    def act(self, observation):
        return np.sign(self.policy.act(observation))


def test_an_episode_can_be_played_again(policy):
    """The videos show the measured episode only if the same seed gives the same episode."""
    first, again = (run_episode(ExploreEnv("go2", "onboard", "dodge", FULL_DENSITY), Short(runs.Policy(policy)), 2**31 + 7)
                    for _ in range(2))
    assert first == again
    assert first["fall"] or first["box_hit"] or first["survived"]


def test_a_saved_policy_is_evaluated(policy):
    [episode] = evaluate(policy, FULL_DENSITY, seeds("validation", 1), hide_boxes=True, processes=1)
    assert episode["length"] <= 1500 and len(episode["path"]) >= 2
