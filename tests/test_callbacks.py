from types import SimpleNamespace

import numpy as np
import pytest

from explore import callbacks
from explore.callbacks import AdaptiveLearningRate, PhaseCurriculum, RefillBuffer, TorsoRamp
from explore.common import FULL_DENSITY


class Training:
    """Plays finished episodes to a curriculum, as SB3 would."""

    def __init__(self, curriculum):
        self.curriculum, self.field, self.asked = curriculum, "a field", []
        self.free = []
        logger = SimpleNamespace(record_mean=lambda key, value: self.free.append(value))
        venv = SimpleNamespace(env_method=lambda name, *args: self.asked.append((name, *args)),
                               get_attr=lambda name: [SimpleNamespace(field=self.field)])
        curriculum.model = SimpleNamespace(logger=logger, get_env=lambda: venv)
        curriculum._on_training_start()

    def episodes(self, count, next_field="a field", **info):
        info = {"survived": True, "fall": False, "box_hit": False, "gain": 0.0, "length": 1500, "stepping": 1.0, **info}
        for _ in range(count):
            self.field = next_field
            self.curriculum.num_timesteps += 1500
            self.curriculum.locals = {"dones": [True], "infos": [info]}
            assert self.curriculum._on_step()


FALL = dict(survived=False, fall=True)


def test_from_stand_to_walk_to_dodge():
    c = PhaseCurriculum()
    t = Training(c)
    t.episodes(49)
    assert c.phase == "stand"               # not before 50 episodes
    t.episodes(1)
    assert c.phase == "walk" and t.asked == [("set_phase", "walk", 0)]
    t.episodes(200)
    assert c.phase == "walk"                # never falls, goes nowhere
    t.episodes(200, gain=9.9)
    assert c.phase == "walk"
    t.episodes(10, gain=20)
    assert c.phase == "dodge" and c.level == 1
    assert t.asked[-1] == ("set_phase", "dodge", pytest.approx(FULL_DENSITY / 10))
    assert [phase for _, phase, _ in c.history] == ["stand", "walk", "dodge"]


def test_falls_hold_a_phase_back():
    c = PhaseCurriculum()
    t = Training(c)
    for _ in range(100):                    # 1 fall in 5: never 90%
        t.episodes(4)
        t.episodes(1, **FALL)
    assert c.phase == "stand"


def dodging(level=5):
    c = PhaseCurriculum({"phase": "dodge", "level": level, "history": [[0, "dodge", 0.0]]})
    return c, Training(c)


def test_density_follows_success():
    c, t = dodging()
    t.episodes(50, gain=20)
    assert c.level == 6
    t.episodes(51, gain=1)                  # standing still is no success
    assert c.level == 5
    for _ in range(30):
        t.episodes(1, gain=20)
        t.episodes(1, box_hit=True, survived=False)
    assert c.level == 5                     # half: stays
    t.episodes(2000, gain=20)
    assert c.level == 10 and c.density == pytest.approx(FULL_DENSITY)
    t.episodes(5000, box_hit=True, survived=False)
    assert c.level == 1 and c.phase == "dodge"      # never back to walk


def test_the_episode_under_the_old_rules_is_not_counted():
    c = PhaseCurriculum()
    t = Training(c)
    t.episodes(50)
    t.episodes(1, **FALL)
    assert len(c.episodes) == 0
    t.episodes(1)
    assert len(c.episodes) == 1


def test_box_free_episodes_are_not_counted():
    c, t = dodging()
    t.episodes(1, next_field=None, gain=20)
    assert len(c.episodes) == 1             # had boxes; the next one has none
    t.episodes(1, gain=20)
    assert len(c.episodes) == 1 and t.free == [1.0]
    t.episodes(1, gain=20)
    assert len(c.episodes) == 2


def test_state_comes_back():
    c, t = dodging()
    t.episodes(30, gain=20)
    again = PhaseCurriculum(c.state())
    assert again.state() == c.state()
    Training(again).episodes(20, gain=20)
    assert again.level == 6


def test_learning_rate_follows_kl():
    rate = AdaptiveLearningRate(1e-4)
    values = {}
    rate.model = SimpleNamespace(logger=SimpleNamespace(name_to_value=values), lr_schedule=lambda _: 3e-4)
    rate._on_training_start()
    assert rate.model.lr_schedule(1.0) == 1e-4          # the given rate, not the model's own
    rate._on_rollout_start()
    assert rate.rate == 1e-4                            # no update yet
    for kl, expected in ((0.05, 1e-4 / 1.5), (0.01, 1e-4 / 1.5), (0.001, 1e-4)):
        values["train/approx_kl"] = kl
        rate._on_rollout_start()
        assert rate.rate == pytest.approx(expected) == rate.model.lr_schedule(0.5)
    values["train/approx_kl"] = 1.0
    for _ in range(50):
        rate._on_rollout_start()
    assert rate.rate == AdaptiveLearningRate.LOWEST


def test_no_learning_until_the_buffer_has_data():
    size = SimpleNamespace(n=0)
    model = SimpleNamespace(gradient_steps=1, replay_buffer=SimpleNamespace(size=lambda: size.n))
    refill = RefillBuffer(100)
    refill.model = model
    refill._on_training_start()
    size.n = 99
    refill._on_step()
    assert model.gradient_steps == 0
    size.n = 100
    refill._on_step()
    assert model.gradient_steps == 1


def test_evidence_queue(monkeypatch, tmp_path):
    started = []

    class Process:
        code = None

        def __init__(self, command, **_):
            started.append(command[-2].split("/")[-1])

        def poll(self):
            return Process.code

    monkeypatch.setattr(callbacks.subprocess, "Popen", Process)
    monkeypatch.setattr(callbacks, "save", lambda *args: None)
    keeper = callbacks.Keeper(tmp_path, 1, PhaseCurriculum())
    keeper.model = SimpleNamespace(num_timesteps=0)
    for name in ("checkpoints/1", "checkpoints/2", "stand_passed", "checkpoints/3", "checkpoints/4"):
        keeper.save(name)
    assert started == ["1"]                 # one at a time
    Process.code = 0
    for _ in range(5):
        keeper._start_evidence()
    assert started == ["1", "stand_passed", "4"]


def ramp(phase="walk", level=0):
    r = TorsoRamp(SimpleNamespace(phase=phase), level)
    asked = []
    venv = SimpleNamespace(env_method=lambda name, *args: asked.append((name, *args)))
    r.model = SimpleNamespace(logger=SimpleNamespace(record=lambda *_: None), get_env=lambda: venv)
    r._on_training_start()

    def play(count, gain):
        for _ in range(count):
            r.locals = {"dones": [True], "infos": [{"gain": gain}]}
            assert r._on_step()
    return r, asked, play


def test_torso_penalty_grows_as_the_robot_walks():
    r, asked, play = ramp()
    assert asked == [("set_torso_weight", -0.25)]
    play(500, 9.0)
    assert r.level == 0                             # does not walk well enough
    play(17, 12.0)                                  # now the mean of the last 50 is 10
    assert r.level == 1 and asked[-1] == ("set_torso_weight", pytest.approx(-0.325))
    play(199, 12.0)
    assert r.level == 1                             # not before 200 episodes
    play(1 + 200 * 10, 12.0)
    assert r.level == r.STEPS and asked[-1] == ("set_torso_weight", pytest.approx(-0.7))
    play(35, 2.0)
    assert r.level == r.STEPS                       # the mean of the last 50 is still 5
    play(1, 2.0)
    assert r.level == r.STEPS - 1                   # it forgot how to walk: one step back
    play(5000, 2.0)
    assert r.level == 0


def test_torso_penalty_waits_for_standing_and_comes_back():
    r, asked, play = ramp(phase="stand")
    play(1000, 20.0)
    assert r.level == 0
    r, asked, play = ramp(level=3)                  # a resumed run
    assert asked == [("set_torso_weight", pytest.approx(-0.475))]
