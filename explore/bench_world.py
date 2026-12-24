"""How fast the box field is, and a video of the moving pool to judge by eye.

    python -m explore.bench_world          # about a minute, needs a GPU for rendering
    setup/wsl_gl.sh python -m explore.bench_world      # under WSL2

Prints a table that compares the moving pool with having every box of a 20 m disc
in the model at once. The robot is a ball pushed along a straight line, so the
times are those of the world alone; it passes through the boxes in its way.
Writes runs/bench_world/pool.mp4 (seen from above), pool.png and onboard.png.
"""

import time

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from explore.common import BOX_BIT, BOX_GROUP, CONTROL_HZ, FULL_DENSITY, IMAGE_SIZE, REPO
from explore.world import POOL_RADIUS, POOL_SIZE, BoxField, BoxPool, add_world

OUT = REPO / "runs" / "bench_world"
TIME_STEP = 0.005
SUBSTEPS = round(1 / CONTROL_HZ / TIME_STEP)
STEPS = 1500                       # control steps per timing: 30 s of simulation
SPEED = 1.0                        # m/s
START = -15.0                      # m, so that the ball stays inside the 20 m disc
IMAGES = 40                        # images per timing
FIELD = BoxField(0, FULL_DENSITY)


def make_world(boxes):
    spec = mujoco.MjSpec()
    spec.option.timestep = TIME_STEP
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], rgba=[0.5, 0.5, 0.5, 1])
    spec.worldbody.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, 0, 10], dir=[0.3, 0, -1])
    ball = spec.worldbody.add_body(name="ball", pos=[START, 0, 0.3])
    ball.add_freejoint()
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.3, 0, 0], contype=1 | BOX_BIT, conaffinity=0)
    ball.add_camera(name="eye", pos=[0.3, 0, 0.2], xyaxes=[0, -1, 0, 0, 0, 1], fovy=70)
    add_world(spec, boxes)
    model = spec.compile()
    return model, mujoco.MjData(model)


def push(data, step):
    """Put the ball where it should be by now, moving forward."""
    data.qpos[:] = START + SPEED * step / CONTROL_HZ, 0, 0.3, 1, 0, 0, 0
    data.qvel[:] = SPEED, 0, 0, 0, 0, 0


def measure(name, boxes, field=None, moving=False):
    """Time the physics and the rendering; `moving` uses the pool, else the boxes stay put."""
    model, data = make_world(boxes)
    pool = BoxPool(model, data)
    if moving:
        pool.set_field(field)
    elif field is not None:
        centres, half_widths = field.near((0, 0), 20)
        model.geom_size[pool.geoms, :2] = half_widths[:, None]
        data.mocap_pos[pool.mocap, :2] = centres
        data.mocap_pos[pool.mocap, 2] = model.geom_size[pool.geoms, 2]
        model.geom_rgba[pool.geoms, 3] = 1

    start = time.perf_counter()
    for step in range(STEPS):
        push(data, step)
        if moving:
            pool.update(data.qpos[:2])
        mujoco.mj_step(model, data, SUBSTEPS)
    steps_per_second = STEPS / (time.perf_counter() - start)

    options = mujoco.MjvOption()
    options.geomgroup[BOX_GROUP] = 1
    with mujoco.Renderer(model, IMAGE_SIZE, IMAGE_SIZE) as renderer:
        times = []
        for step in np.linspace(0, STEPS, IMAGES, dtype=int):
            push(data, step)
            if moving:
                pool.update(data.qpos[:2])
            mujoco.mj_forward(model, data)
            start = time.perf_counter()
            renderer.update_scene(data, camera="eye", scene_option=options)
            renderer.render()
            times.append(time.perf_counter() - start)
    print(f"{name:34s}{boxes:6d}{steps_per_second:16,.0f}{1000 * np.median(times):18.1f}", flush=True)


def onboard_picture():
    """What a camera on the ball sees at the start."""
    model, data = make_world(POOL_SIZE)
    pool = BoxPool(model, data)
    pool.set_field(FIELD)
    data.qpos[0] = 0
    mujoco.mj_forward(model, data)
    options = mujoco.MjvOption()
    options.geomgroup[BOX_GROUP] = 1
    with mujoco.Renderer(model, 480, 480) as renderer:
        renderer.update_scene(data, camera="eye", scene_option=options)
        imageio.imwrite(OUT / "onboard.png", renderer.render())


def video():
    """From above: the endless field in grey, the boxes the model holds in red. Red
    boxes must appear and vanish on the circle only, exactly on the grey ones."""
    model, data = make_world(POOL_SIZE)
    pool = BoxPool(model, data)
    pool.set_field(FIELD)
    figure, axes = plt.subplots(figsize=(10, 6.4), dpi=80)
    for (x, y), half in zip(*FIELD.near((15, 0), 35)):
        axes.add_patch(plt.Rectangle((x - half, y - half), 2 * half, 2 * half, fill=False, edgecolor="0.6"))
    red = [axes.add_patch(plt.Rectangle((0, 0), 0, 0, color=(0.8, 0.1, 0.1))) for _ in pool.geoms]
    circle = axes.add_patch(plt.Circle((0, 0), POOL_RADIUS, fill=False, color="tab:blue"))
    trail, = axes.plot([], [], color="black")
    marker, = axes.plot([], [], "o", color="black")
    axes.set(xlim=(-11, 41), ylim=(-15, 15), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    figure.tight_layout()

    path = np.linspace(0, 30, 200)
    path = np.column_stack([path, 4 * np.sin(path / 5)])
    with imageio.get_writer(OUT / "pool.mp4", fps=20, macro_block_size=1) as writer:
        for i, xy in enumerate(path):
            pool.update(xy)
            mujoco.mj_forward(model, data)
            for patch, geom in zip(red, pool.geoms):     # drawn from the model, not from the field
                half = model.geom_size[geom, 0]
                patch.set_bounds(*(data.geom_xpos[geom, :2] - half), 2 * half, 2 * half)
                patch.set_visible(data.geom_xpos[geom, 2] > 0)
            circle.center = xy
            trail.set_data(*path[:i + 1].T)
            marker.set_data([xy[0]], [xy[1]])
            axes.set_title(f"{len(pool.slots)} of {len(pool.geoms)} boxes in use, clearance {pool.clearance(xy):.2f} m")
            figure.canvas.draw()
            frame = np.asarray(figure.canvas.buffer_rgba())[..., :3]
            writer.append_data(frame)
            if i == len(path) // 2:
                imageio.imwrite(OUT / "pool.png", frame)
    plt.close(figure)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'':34s}{'boxes':>6s}{'control steps/s':>16s}{'64x64 image (ms)':>18s}")
    measure("no boxes", 0)
    measure("every box of a 20 m disc", len(FIELD.near((0, 0), 20)[0]), FIELD)
    measure("moving pool", POOL_SIZE, FIELD, moving=True)
    onboard_picture()
    video()
    print(f"pictures and video in {OUT}")
