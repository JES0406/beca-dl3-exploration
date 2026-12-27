import numpy as np
import pytest

from explore import evidence, runs
from explore.callbacks import PhaseCurriculum
from explore.evaluate import WORLDS, compare, evaluate, measure, seeds, summarise, table, wilson
from explore.train import make_model
from fake_env import FakeEnv


@pytest.fixture(scope="module")
def policy(tmp_path_factory):
    """An untrained policy in a run folder, saved in the dodge phase."""
    run = tmp_path_factory.mktemp("runs") / "x"
    run.mkdir()
    runs.write_json(run / "config.json", dict(algorithm="ppo", name="x", robot="go2", camera="onboard"))
    curriculum = PhaseCurriculum({"phase": "dodge", "level": 5, "history": [[0, "stand", 0.0], [100, "dodge", 0.085]]})
    runs.save(run / "final", make_model("ppo", FakeEnv(), n_steps=64, batch_size=64),
              {"phase": "dodge", "density": 0.085, "curriculum": curriculum.state(), "hours": 1.0})
    return run / "final"


def test_wilson():
    low, high = wilson(40, 50)
    assert (round(low, 3), round(high, 3)) == (0.67, 0.888)      # as in the tables of the literature
    assert wilson(0, 50)[0] == 0 and wilson(0, 50)[1] == pytest.approx(0.0713, abs=1e-3)
    assert wilson(50, 50)[1] == pytest.approx(1)


def episode(seed, gain, **ending):
    return {"seed": seed, "gain": gain, "lateral": 0.0, "heading_error": 0.0, "stepping": 1.0, "lean": 0.0, "success": False, "survived": False,
            "box_hit": False, "fall": False, **ending}


def test_summary_picks_median_and_worst():
    gains = [5, 1, 9, 3, 7]
    s = summarise([episode(i, gain, box_hit=i < 2) for i, gain in enumerate(gains)])
    assert s["median_seed"] == 0 and s["worst_seed"] == 1
    assert s["gain"] == 5 and s["box_hit"]["rate"] == 0.4


def test_comparison_is_paired():
    rng = np.random.default_rng(0)
    worlds = rng.uniform(0, 30, 50)           # worlds differ much more than the policies do
    better = [episode(i, g + 1 + rng.normal(0, 0.5)) for i, g in enumerate(worlds)]
    same = [episode(i, g + rng.normal(0, 0.5)) for i, g in enumerate(worlds)]
    base = [episode(i, g) for i, g in enumerate(worlds)]
    assert compare(better, base)["better"] and compare(better, base)["difference"] == pytest.approx(1, abs=0.3)
    assert not compare(same, base)["better"]
    with pytest.raises(AssertionError):
        compare(better, base[::-1])


def test_world_sets_never_meet():
    test, validation = seeds("test"), seeds("validation")
    assert len(set(test)) == 50 and not set(test) & set(validation)
    assert min(WORLDS.values()) >= 2**31      # above what training draws


def test_same_result_with_any_number_of_processes(policy):
    one = evaluate(policy, 0.085, seeds("test", 6), processes=1, env_class=FakeEnv)
    assert one == evaluate(policy, 0.085, seeds("test", 6), processes=3, env_class=FakeEnv)
    assert [e["seed"] for e in one] == seeds("test", 6)
    assert len(one[0]["path"]) == 1 + one[0]["length"] // 5


def test_measure_has_the_baselines(policy):
    result = measure(policy, ["none", "half"], "test", 2, walk=policy, episodes=4, env_class=FakeEnv)
    assert result["densities"]["none"]["summary"].keys() == {"policy"}
    assert result["densities"]["half"]["policy_against"].keys() == {"hidden", "walk"}
    assert "not shown to be better" in table(result)


def test_evidence_bundle(policy):
    out = evidence.make_evidence(policy, processes=2, episodes=4, env_class=FakeEnv)
    assert {file.name for file in out.iterdir()} == {"median.mp4", "worst.mp4", "paths.png", "curves.png", "summary.json", "episodes.json"}
