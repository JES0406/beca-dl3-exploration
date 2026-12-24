import json
import os
import sys
import time
from types import SimpleNamespace

import pytest

from explore import runs, status, upload

TOKEN = "hf_not_a_real_token"


class FakeClient:
    """Stands for huggingface_hub.HfApi. Nothing here talks to the network."""
    private, broken, sent = True, False, None

    def __init__(self, token):
        assert token == TOKEN

    def dataset_info(self, repo):
        return SimpleNamespace(private=self.private)

    def upload_folder(self, folder_path, path_in_repo, **_):
        if self.broken:
            raise ConnectionError(f"cannot send with {TOKEN}")
        FakeClient.sent = path_in_repo, {str(f.relative_to(folder_path)): f.read_text() for f in
                                         sorted(upload.Path(folder_path).rglob("*")) if f.is_file()}

    def snapshot_download(self, repo, local_dir, allow_patterns, **_):
        FakeClient.pulled = local_dir, allow_patterns


@pytest.fixture
def run(tmp_path, monkeypatch):
    for module in (upload, status):
        monkeypatch.setattr(module, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(upload, "PLACES", (tmp_path / "repo", tmp_path / "above", tmp_path / "home"))
    monkeypatch.setattr(upload, "HfApi", FakeClient)
    monkeypatch.setattr(FakeClient, "sent", None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_REPO", raising=False)
    for name in ("repo", "above", "home"):
        (tmp_path / name).mkdir()
    run = tmp_path / "runs" / "x"
    for name, content in {"evidence/final/summary.json": "{}", "checkpoints/1/model.zip": "weights", "evidence.log": "log",
                          "tensorboard/ppo_1/events.out.tfevents.1.machine.2.0": "curve"}.items():
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_text(content)
    runs.write_json(run / "config.json", dict(algorithm="ppo", name="x", robot="go2", camera="onboard"))
    return run


def settings_file(folder, repo="user/name", mode=0o600):
    file = folder / ".env.dl3"
    file.write_text(f"HF_TOKEN={TOKEN}\nHF_REPO={repo}\n")
    file.chmod(mode)


def call(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["upload", *args])
    upload.main()


def test_where_the_settings_come_from(run, tmp_path, monkeypatch, capsys):
    with pytest.raises(RuntimeError):
        upload.read_settings()
    settings_file(tmp_path / "home", "user/home")
    assert upload.read_settings() == [TOKEN, "user/home"]
    settings_file(tmp_path / "above", "user/above")
    assert upload.read_settings() == [TOKEN, "user/above"]
    assert "warning" not in capsys.readouterr().out
    settings_file(tmp_path / "repo", "user/repo", mode=0o640)
    assert upload.read_settings() == [TOKEN, "user/repo"]
    out = capsys.readouterr().out
    assert "chmod 600" in out and TOKEN not in out
    monkeypatch.setenv("HF_REPO", "user/environment")
    assert upload.read_settings() == [TOKEN, "user/environment"]


def test_push(run, tmp_path, monkeypatch):
    settings_file(tmp_path / "home")
    call(monkeypatch, "push", "x")
    name, files = FakeClient.sent
    assert name == "x"
    assert files.keys() == {"config.json", "evidence/final/summary.json", "tensorboard/events.out.tfevents.0"}
    assert json.loads((run / "upload.json").read_text())["error"] is None


def test_push_refuses_a_public_dataset(run, tmp_path, monkeypatch):
    settings_file(tmp_path / "home")
    monkeypatch.setattr(FakeClient, "private", False)
    with pytest.raises(SystemExit, match="not private"):
        call(monkeypatch, "push", "x")
    assert FakeClient.sent is None


def test_a_failure_is_noted_without_the_token(run, tmp_path, monkeypatch, capsys):
    settings_file(tmp_path / "home")
    monkeypatch.setattr(FakeClient, "broken", True)
    with pytest.raises(SystemExit) as failure:
        call(monkeypatch, "push", "x")
    noted = (run / "upload.json").read_text()
    assert "cannot send" in noted and TOKEN not in noted + str(failure.value) + capsys.readouterr().out
    monkeypatch.setattr(FakeClient, "broken", False)
    call(monkeypatch, "push", "x")               # the next one sends it all
    assert "evidence/final/summary.json" in FakeClient.sent[1]


def test_pull(run, tmp_path, monkeypatch):
    settings_file(tmp_path / "home")
    call(monkeypatch, "pull", "x")
    assert FakeClient.pulled == (tmp_path / "runs", ["x/*"])


HEALTHY = dict(pid=os.getpid(), steps=2_000_000, hours=5.0, hours_total=24.0, phase="walk", density=0.0, episodes=50,
               success=0.9, fall=0.05, hit=0.0, gain=14.0, speed=0.5, length=1400.0, reward=600.0, saturated=0.01, steps_per_second=110.0)


@pytest.mark.parametrize("change, warning", [
    ({}, None),
    ({"speed": 0.01}, "standing still"),
    ({"speed": 0.01, "phase": "stand"}, None),            # standing is the task there
    ({"speed": 0.01, "length": 60.0}, None),              # it falls: something else
    ({"saturated": 0.3}, "at their limit"),
    ({"age": 1200}, "nothing new for 20 minutes"),
    ({"pid": 2**22 + 1}, "not running"),                # above the highest process number
    ({"reward": None}, "not a number: reward"),
])
def test_warnings(run, change, warning):
    runs.write_json(run / "progress.json", {"time": time.time() - change.get("age", 0), **HEALTHY, **change})
    text = status.lines(run, time.time())
    assert "19.0 h left" in text[1]
    found = [line for line in text if line.startswith("!!")]
    assert len(found) == (warning is not None)
    if warning:
        assert warning in found[0]


def test_a_finished_run_is_not_a_dead_one(run):
    (run / "final").mkdir()
    runs.write_json(run / "progress.json", {**HEALTHY, "time": 0, "pid": 2**22 + 1})
    text = status.lines(run, time.time())
    assert "FINISHED" in text[0] and not [line for line in text if line.startswith("!!")]
