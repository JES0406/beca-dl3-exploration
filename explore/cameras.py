"""The policy's eye: a camera on the robot, or one that follows behind and above.

    camera = Camera(ROBOTS["go2"], model, data, "chase")
    picture = camera.image()                     # (64, 64, 3) uint8
    picture = camera.image(hide_boxes=True)      # the same without the boxes

Both lie on the robot's centre plane, so the picture of a mirrored scene is the
flipped picture. To render without a screen: MUJOCO_GL=egl, or setup/wsl_gl.sh under WSL2.
"""

import mujoco
import numpy as np

from explore.common import BOX_GROUP, IMAGE_SIZE

FIELD_OF_VIEW = 90.0     # deg, both cameras: 45 to each side

# Onboard: the body it is fixed to, where (m, y = 0 always), and how far down it looks (deg).
ONBOARD = {
    "go2": ("base", (0.34, 0, 0.03), 5.0),
    "go2_d1": ("base_link", (0.34, 0, 0.03), 5.0),
    "g1": ("torso_link", (0.0576, 0, 0.43), 25.0),
}

# Chase: behind the base and above the floor (m), and how far down it looks (deg).
CHASE_BACK = 1.2
CHASE_HEIGHT = 2.2
CHASE_PITCH = 30.0


def add_onboard_camera(spec, name):
    """Add the camera "onboard" to the robot, before compiling."""
    body, position, pitch = ONBOARD[name]
    down, ahead = np.sin(np.radians(pitch)), np.cos(np.radians(pitch))
    camera = spec.body(body).add_camera(name="onboard", pos=position, fovy=FIELD_OF_VIEW)
    # Image right is -y; image up leans forward by the pitch.
    camera.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    camera.alt.xyaxes = [0, -1, 0, down, 0, ahead]
    spec.visual.global_.fovy = FIELD_OF_VIEW     # what the chase camera uses


class Camera:
    """setup is "onboard" or "chase"."""

    def __init__(self, robot, model, data, setup, size=IMAGE_SIZE):
        self.model, self.data = model, data
        self.renderer = mujoco.Renderer(model, size, size)
        self.options = mujoco.MjvOption()        # draws geom groups 0 to 2: not the collision shapes
        self.options.sitegroup[:] = 0
        self.follow = setup == "chase"
        if self.follow:
            self.camera = mujoco.MjvCamera()     # a free camera, moved by hand in image()
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.camera.distance = 1.0
            self.camera.elevation = -CHASE_PITCH
        elif setup == "onboard":
            self.camera = "onboard"
        else:
            raise ValueError(f"unknown camera setup {setup!r}")

    def image(self, hide_boxes=False) -> np.ndarray:
        mujoco.mj_kinematics(self.model, self.data)     # boxes and links where they are now
        mujoco.mj_camlight(self.model, self.data)
        if self.follow:
            self._move_behind()
        self.options.geomgroup[BOX_GROUP] = not hide_boxes
        self.renderer.update_scene(self.data, self.camera, self.options)
        return self.renderer.render()

    def _move_behind(self):
        """Position and yaw of the base only: a camera that rolled and pitched
        with the robot would swing the whole picture. MuJoCo wants the point the
        camera looks at, here `distance` = 1 m along its line of sight."""
        x, y = self.data.qpos[:2]
        w, i, j, k = self.data.qpos[3:7]
        yaw = np.arctan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))
        pitch = np.radians(CHASE_PITCH)
        ahead = np.cos(pitch) - CHASE_BACK
        self.camera.lookat[:] = x + ahead * np.cos(yaw), y + ahead * np.sin(yaw), CHASE_HEIGHT - np.sin(pitch)
        self.camera.azimuth = np.degrees(yaw)

    def close(self):
        self.renderer.close()
