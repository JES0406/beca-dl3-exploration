#!/usr/bin/env bash
# Set up one machine. No sudo needed.
#
#   ./setup/setup.sh models    # download the robot models into external/
#   ./setup/setup.sh python    # conda env "beca-mujoco"
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
EXT="$ROOT/external"

clone_at() { # url dir commit
  [ -d "$2" ] || git clone -q --filter=blob:none "$1" "$2"
  git -C "$2" checkout -q "$3"
}

case "${1:-}" in
  models)
    mkdir -p "$EXT/go2_d1" && cd "$EXT"
    clone_at https://github.com/google-deepmind/mujoco_menagerie   mujoco_menagerie          8161bba264d7
    clone_at https://github.com/unitreerobotics/unitree_mujoco     unitree_mujoco            1eb6642e3f3f
    clone_at https://github.com/2Nitrogen/unitree_d1_sdk_extension unitree_d1_sdk_extension  dadc7a660390
    unzip -oq unitree_d1_sdk_extension/robot_model/Go2_D1_mjcf.zip -d go2_d1
    # go2-d1.xml looks for the Go2 leg meshes in ../go2/assets
    ln -sfn ../unitree_mujoco/unitree_robots/go2 go2_d1/go2
    echo "models ready in $EXT"
    ;;
  python)
    PY="$HOME/miniconda3/envs/beca-mujoco/bin/python"   # full path: `python` may be a shell function
    [ -x "$PY" ] || conda create -y -n beca-mujoco python=3.11
    "$PY" -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
    "$PY" -m pip install -r "$ROOT/setup/requirements.txt"
    "$PY" -c "import torch, mujoco; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mujoco', mujoco.__version__)"
    ;;
  *) sed -n '2,5p' "$0"; exit 1 ;;
esac
