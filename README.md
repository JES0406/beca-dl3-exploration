# Autonomous exploration with DRL

Legged robots in MuJoCo that keep going forward through a field of boxes, seeing
only a 64x64 camera image, their own body and the direction of a far goal.
Trained with PPO and SAC (Stable-Baselines3), one network from pixels to joints.

Robots: Unitree Go2, Unitree G1, Unitree Go2 with a D1 arm. Cameras: onboard, or
a chase camera behind and above.

**Status: under construction. Nothing is trained yet.**

## Install

```bash
./setup/setup.sh models   # download the robot models (they are not in this repo)
./setup/setup.sh python   # conda env "beca-mujoco"
```

The Go2+D1 model has no licence upstream, so it is downloaded and patched on your
machine and never redistributed here.

## Read in this order

`docs/design.md` says what each file does and how the parts fit together.
