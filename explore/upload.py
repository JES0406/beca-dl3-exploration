"""Copy the evidence of a run to a private Hugging Face dataset, and get it back elsewhere.

    python -m explore.upload push go2_ppo      # on the training machine; training does it by itself
    python -m explore.upload pull go2_ppo      # on any other machine: into runs/go2_ppo/

What travels: evidence, evaluations, TensorBoard files, config.json and
progress.json. Not the policies.

The access token and the name of the dataset are read from a file `.env.dl3`,
looked for in this repository, in the folder above it and in the home folder:

    HF_TOKEN=...
    HF_REPO=user/name

or from environment variables with those names, which win. Make the file with
`chmod 600`, use a token that can reach that one dataset only, and never type the
token on a command line, where other users of the machine can see it.

push refuses a dataset that is not private. It sends everything the dataset does
not have yet, so what a failed upload left behind goes with the next one. It runs
in its own process, after the evidence: a failure is written to upload.json, which
explore/status.py shows, and cannot reach the training.
"""

import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import disable_progress_bars

from explore.common import REPO
from explore.runs import RUNS, write_json

PLACES = (REPO, REPO.parent, Path.home())      # where .env.dl3 is looked for, in this order


def read_settings():
    """(token, dataset name), or an error that says what is missing. Never print the first."""
    found = {}
    file = next((place / ".env.dl3" for place in PLACES if (place / ".env.dl3").is_file()), None)
    if file:
        if file.stat().st_mode & 0o077:
            print(f"warning: other users can read {file}: chmod 600 it")
        for line in file.read_text().splitlines():
            key, equals, value = line.strip().partition("=")
            if equals:
                found[key.strip()] = value.strip().strip("'\"")
    settings = [os.environ.get(key) or found.get(key) for key in ("HF_TOKEN", "HF_REPO")]
    if not all(settings):
        raise RuntimeError("HF_TOKEN and HF_REPO are needed, in .env.dl3 or in the environment")
    return settings


def collect(run, folder):
    """Copy what travels to `folder`. A copy, because the training goes on writing
    to its files, and an upload fails if a file changes under it."""
    for name in ("evidence", "evaluation"):
        if (run / name).is_dir():
            shutil.copytree(run / name, folder / name, ignore=shutil.ignore_patterns("*.part"))
    for name in ("config.json", "progress.json"):
        if (run / name).exists():
            shutil.copy(run / name, folder / name)
    (folder / "tensorboard").mkdir()
    for i, file in enumerate(sorted((run / "tensorboard").glob("**/*tfevents*"))):
        shutil.copy(file, folder / "tensorboard" / f"events.out.tfevents.{i}")    # its own name holds the machine's


def push(run, repo, client):
    if client.dataset_info(repo).private is not True:
        raise RuntimeError("the dataset is not private: nothing was uploaded")
    with tempfile.TemporaryDirectory() as folder:
        collect(run, Path(folder))
        client.upload_folder(repo_id=repo, repo_type="dataset", folder_path=folder, path_in_repo=run.name,
                             commit_message=f"{run.name}: evidence")


def pull(name, repo, client):
    client.snapshot_download(repo, repo_type="dataset", local_dir=RUNS, allow_patterns=[f"{name}/*"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("direction", choices=("push", "pull"))
    parser.add_argument("run", help="name of the run, the folder under runs/")
    args = parser.parse_args()
    run = RUNS / args.run
    if args.direction == "push" and not (run / "config.json").exists():
        raise SystemExit(f"{run} is not a run")

    disable_progress_bars()
    token, error = None, None
    try:
        token, repo = read_settings()
        client = HfApi(token=token)
        if args.direction == "push":
            push(run, repo, client)
        else:
            pull(args.run, repo, client)
    except Exception as problem:      # whatever it is: say it, without the token
        error = f"{type(problem).__name__}: {problem}"
        if token:
            error = error.replace(token, "***")
    if args.direction == "push":
        write_json(run / "upload.json", {"time": time.time(), "error": error})
    if error:
        raise SystemExit(f"{args.direction} failed: {error}")
    print(f"{args.direction} of {args.run} done")


if __name__ == "__main__":
    main()
