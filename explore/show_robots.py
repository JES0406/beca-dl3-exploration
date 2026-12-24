"""Pictures of the three robots for a human to judge. Everything goes to runs/robots/.

    setup/wsl_gl.sh python -m explore.show_robots       # WSL2; elsewhere: MUJOCO_GL=egl python -m ...

    cameras.png            what each robot sees with each camera, as the policy gets it and sharp
    arm_poses.png          eight random poses of the arm
    <robot>_fall.mp4       the robot is pushed over; the verdict of Body is written on the frame
    <robot>_hit.mp4        a box slides into the robot, which holds its default pose
    verdicts.png           the frame of the verdict from each of those clips
"""

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from explore.common import CONTROL_HZ, FULL_DENSITY, IMAGE_SIZE, REPO
from explore.robots import ROBOTS, Body, Camera, build_spec
from explore.world import POOL_SIZE, BoxField, BoxPool, add_world

FOLDER = REPO / "runs" / "robots"
SHARP = 512              # px
FIELD_SEED = 5
CLIP_FPS = 25
BOX_SPEED = 0.6          # m/s
ARM_AHEAD_SEED = 36      # an arm pose that reaches ahead, so that the arm is what meets the box


def write(picture, text, color=(255, 255, 255)):
    """The picture with a line of text on a dark band at the top."""
    image = Image.fromarray(picture)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 30], fill=(0, 0, 0))
    draw.text((8, 4), text, fill=color, font=ImageFont.load_default(18))
    return np.array(image)


def load(name):
    spec = build_spec(name)
    add_world(spec, POOL_SIZE)
    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data, Body(ROBOTS[name], model, data), BoxPool(model, data)


def hold(model, data, body, seconds):
    for _ in range(round(seconds * CONTROL_HZ)):
        body.apply(np.zeros(len(body.robot.joints)))
        mujoco.mj_step(model, data, round(1 / CONTROL_HZ / model.opt.timestep))


def camera_sheet():
    rows = []
    for name, robot in ROBOTS.items():
        model, data, body, pool = load(name)
        body.reset(np.random.default_rng(2), 0.0)
        pool.set_field(BoxField(FIELD_SEED, FULL_DENSITY))
        hold(model, data, body, 0.2)       # without a policy the G1 topples after 1 s
        row = []
        for setup in ("onboard", "chase"):
            for size in (IMAGE_SIZE, SHARP):
                camera = Camera(robot, model, data, setup, size)
                picture = Image.fromarray(camera.image()).resize((SHARP, SHARP), Image.NEAREST)
                camera.close()
                row.append(write(np.array(picture), f"{name}, {setup}, {size} x {size}"))
        rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(FOLDER / "cameras.png")


def watcher(distance, azimuth, elevation, height):
    """A camera for people, beside the robot."""
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    camera.lookat[2] = height
    return camera


def photo(renderer, model, data, camera):
    options = mujoco.MjvOption()
    options.geomgroup[:] = 1
    options.geomgroup[3] = 0                 # no collision shapes
    options.sitegroup[:] = 0
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    renderer.update_scene(data, camera, options)
    return renderer.render().copy()


def arm_sheet():
    model, data, body, _ = load("go2_d1")
    renderer = mujoco.Renderer(model, 400, 400)
    pictures = []
    for seed in range(8):
        body.reset(np.random.default_rng(seed), 0.0)
        picture = photo(renderer, model, data, watcher(1.0, 130, -20, 0.45))
        pictures.append(write(picture, f"arm pose, seed {seed}"))
    renderer.close()
    Image.fromarray(np.vstack([np.hstack(pictures[:4]), np.hstack(pictures[4:])])).save(FOLDER / "arm_poses.png")


def verdict_of(body, box_geoms):
    """What Body says, and why, for the text on the frame. Empty while all is well."""
    model, geoms = body.model, body.data.contact.geom.tolist()

    def parts(others):
        touching = {g for pair in geoms for g in pair if set(pair) & others} & body.geoms
        return ", ".join(sorted({model.body(model.geom_bodyid[g]).name for g in touching}))

    if body.fallen():
        on_floor = parts({body.floor}) if body._touches(body.not_feet, {body.floor}) else ""
        return "FALL: " + (f"{on_floor} on the floor" if on_floor else "tipped or too low")
    return f"BOX HIT: {parts(box_geoms)}" if body.box_hit(box_geoms) else ""


def clip(name, kind):
    """Shove the robot, or slide a box into it. The first verdict of Body stays on
    the frame, where training would end the episode; the clip runs on for a second."""
    model, data, body, pool = load(name)
    body.reset(np.random.default_rng(ARM_AHEAD_SEED), 0.0)
    if kind == "hit":
        box = pool.geoms[0]
        model.geom_rgba[box, 3] = 1
        data.mocap_pos[pool.mocap[0]] = [1.0, 0, model.geom_size[box, 2]]
    renderer = mujoco.Renderer(model, 480, 640)
    camera = watcher(1.8, 100, -10, 0.7) if name == "g1" else watcher(1.2, 100, -10, 0.4)
    camera.lookat[0] = 0.2
    frames, verdict, end = [], "", 5 * CONTROL_HZ
    first = None
    i = 0
    while i < end:
        if kind == "hit" and not verdict:
            data.mocap_pos[pool.mocap[0], 0] -= BOX_SPEED / CONTROL_HZ
        elif kind == "fall" and 0.2 <= i / CONTROL_HZ < 0.4:
            data.qvel[1] += 0.3 if name != "g1" else 0.1     # shoved to its left
        hold(model, data, body, 1 / CONTROL_HZ)
        if not verdict:
            verdict = verdict_of(body, pool.geom_ids)
            if verdict:
                verdict, end = f"{verdict}, at {i / CONTROL_HZ:.2f} s", i + CONTROL_HZ
                first = len(frames)
        if i % (CONTROL_HZ // CLIP_FPS) == 0 or first == len(frames):
            color = (255, 90, 90) if verdict else (255, 255, 255)
            frames.append(write(photo(renderer, model, data, camera), f"{name}   {verdict or 'ok'}", color))
        i += 1
    renderer.close()
    imageio.mimsave(FOLDER / f"{name}_{kind}.mp4", frames, fps=CLIP_FPS)
    print(f"{name} {kind}: {verdict or 'nothing happened'}")
    return frames[-1 if first is None else first]


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    camera_sheet()
    arm_sheet()
    last = [[clip(name, kind) for name in ROBOTS] for kind in ("fall", "hit")]
    Image.fromarray(np.vstack([np.hstack(row) for row in last])).save(FOLDER / "verdicts.png")
    print("saved in", FOLDER)
