"""Live flight and obstacle editing in the native MuJoCo viewer."""

import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import glfw
import mujoco
from mujoco import viewer
import numpy as np

from .environment import EDITOR_HALF_SIZE, MAX_OBSTACLES
from .proximity import surface_returns
from .scenery import PALETTE

IDENTITY = np.eye(3).ravel()
PREVIEW = np.array([1.0, 0.46, 0.12, 0.38])
ROUTE_COLOR = np.array([0.18, 0.78, 0.94, 0.55])
MOVEMENT = {
    glfw.KEY_W: (0, 0.2, 0), glfw.KEY_S: (0, -0.2, 0),
    glfw.KEY_A: (-0.2, 0, 0), glfw.KEY_D: (0.2, 0, 0),
    glfw.KEY_Q: (0, 0, -0.2), glfw.KEY_E: (0, 0, 0.2),
}


def launch(env, callback=None):
    window = viewer.launch_passive(
        env.model, env.data, key_callback=callback, show_left_ui=False, show_right_ui=False,
    )
    with window.lock():
        window.cam.lookat[:] = (0, 0.6, 0.8)
        window.cam.distance = 8.3
        window.cam.azimuth = 115
        window.cam.elevation = -31
    return window


def marker(scene, kind, position, size, rgba, label=""):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.asarray(size, dtype=float),
                       np.asarray(position, dtype=float), IDENTITY, rgba)
    if label:
        geom.label = label
    scene.ngeom += 1
    return geom


def overlay_geometry(window, env, cursor=None, lidar=False):
    scene = window.user_scn
    scene.ngeom = 0
    if env.route_status == "blocked":
        route = []
    elif env.reactive:
        route = [env.plant.state.payload_position, env.target]
    else:
        route = [env.lift_goal, *env.route, env.destination]
    for start, end in zip(route, route[1:]):
        geom = marker(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, start, (0, 0, 0), ROUTE_COLOR)
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, start, end)
    marker(scene, mujoco.mjtGeom.mjGEOM_SPHERE, env.target, (0.075, 0, 0), ROUTE_COLOR)
    if env.decentralized and env.phase == "transport" and env.route_status != "blocked":
        for i, nav in enumerate(env.navigators):
            offset = env.active_formation[i] if env.reactive else env.formation[i] * [nav.scale, nav.scale, 1]
            point = nav.reference + offset
            rgba = np.array([*map(float, PALETTE[i % len(PALETTE)].split()), 0.75])
            marker(scene, mujoco.mjtGeom.mjGEOM_SPHERE, point, (0.042, 0, 0), rgba)
    for label, point in (("A", env.scene.a), ("B", env.scene.b)):
        marker(scene, mujoco.mjtGeom.mjGEOM_LABEL, np.asarray(point) + [0, 0, 0.13],
               (0, 0, 0), ROUTE_COLOR, label)
    if cursor is not None:
        marker(scene, mujoco.mjtGeom.mjGEOM_BOX, cursor, EDITOR_HALF_SIZE, PREVIEW)
    if lidar:
        for position in env.plant.state.positions:
            for normal, distance in surface_returns(position, env.obstacle_boxes):
                if scene.ngeom >= scene.maxgeom:
                    return
                color = PREVIEW if distance < 0.5 else ROUTE_COLOR
                beam = marker(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, position, (0, 0, 0), color)
                mujoco.mjv_connector(beam, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.008,
                                     position, position - distance * normal)


def show(window, env, left, right, cursor=None, follow=False, lidar=False):
    with window.lock():
        if follow:
            window.cam.lookat[:] = env.plant.state.payload_position + [0, 0, 0.4]
        overlay_geometry(window, env, cursor, lidar)
    window.set_texts((None, None, left, right))
    window.sync()


class Sandbox:
    def __init__(self, env, seed, policy=None, layout=Path("runs/layout.json")):
        self.env = env
        self.seed = seed
        self.policy = policy
        self.layout = layout
        self.cursor = np.array([0.0, 1.65, EDITOR_HALF_SIZE[2]])
        self.keys = SimpleQueue()
        self.editing = False
        self.paused = False
        self.follow = False
        self.lidar = False
        self.status = ""
        self.obs = env.reset(seed)

    def controls(self):
        while True:
            try:
                key = self.keys.get_nowait()
            except Empty:
                return
            self.handle(key)

    def handle(self, key):
        env = self.env
        if key == glfw.KEY_F:
            self.editing = not self.editing
            self.paused = self.editing or bool(env.reason)
        elif key == glfw.KEY_SPACE and not self.editing and not env.reason:
            self.paused = not self.paused
        elif key == glfw.KEY_R:
            self.obs = env.reset(self.seed)
            self.status = ""
            self.paused = self.editing
        elif key == glfw.KEY_C:
            self.follow = not self.follow
        elif key == glfw.KEY_L:
            self.lidar = not self.lidar
        elif self.editing and key in MOVEMENT:
            lower = np.asarray(env.scene.bounds_min) + EDITOR_HALF_SIZE
            lower[2] = max(lower[2], EDITOR_HALF_SIZE[2])
            upper = np.asarray(env.scene.bounds_max) - EDITOR_HALF_SIZE
            self.cursor = np.clip(self.cursor + MOVEMENT[key], lower, upper)
        elif self.editing and key == glfw.KEY_ENTER:
            if len(env.extra_obstacles) < MAX_OBSTACLES:
                env.set_obstacles([*env.extra_obstacles, self.cursor])
            else:
                self.status = f"Limit: {MAX_OBSTACLES} blocks"
        elif self.editing and key in (glfw.KEY_BACKSPACE, glfw.KEY_DELETE) and len(env.extra_obstacles):
            nearest = np.argmin(np.linalg.norm(env.extra_obstacles - self.cursor, axis=1))
            env.set_obstacles(np.delete(env.extra_obstacles, nearest, axis=0))
        elif self.editing and key == glfw.KEY_P:
            try:
                self.layout.parent.mkdir(parents=True, exist_ok=True)
                config = dict(env.scene.config, extra_obstacles=env.extra_obstacles.tolist())
                self.layout.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
                self.status = f"Saved {self.layout}"
            except OSError as error:
                self.status = str(error)

    def tick(self):
        if self.paused or self.env.reason:
            return
        action = self.env.zero_action if self.policy is None else self.policy.act(self.obs)[0]
        self.obs, _, _ = self.env.step(action)

    def run(self):
        env = self.env
        with launch(env, self.keys.put) as window:
            while window.is_running():
                start = time.perf_counter()
                with window.lock():
                    followed = self.follow
                    self.controls()
                    self.tick()
                    if self.follow != followed:
                        window.cam.distance = 3.6 if self.follow else 8.3
                        if not self.follow:
                            window.cam.lookat[:] = (0, 0.6, 0.8)
                mode = "EDITOR" if self.editing else "PAUSED" if self.paused else "LIVE"
                row = f"{mode} / {env.reason or env.phase.upper()} / {env.plant.t:05.2f}s"
                delays = "/".join(f"{d * env.scene.control_dt * 1000:.0f}" for d in env.delays)
                left = (f"CARGO FLIGHT\n{row}\nRoute: {env.route_status}\n"
                        f"Link delay: {delays} ms\n"
                        + (self.status or f"Cable contacts: {env.rope_contacts}"))
                if env.decentralized and not self.editing:
                    left += "\n" + " | ".join(
                        f"{i + 1}:{nav.formation if env.reactive else nav.status}"
                        for i, nav in enumerate(env.navigators)
                    )
                if env.guard:
                    flags = ",".join(str(i + 1) for i in np.flatnonzero(env.safety_active)) or "-"
                    left += (f"\nNearest wall: {min(env.wall_ranges):.2f} m"
                             f"\nNearest drone: {min(env.peer_ranges):.2f} m"
                             f"\nSafety active: {flags}")
                right = ("WASD move  Q/E height\nEnter place  Backspace remove  P save\nF return to flight"
                         if self.editing else "F editor  Space pause\nR restart  C follow  L lidar")
                show(window, env, left, right, self.cursor if self.editing else None, self.follow, self.lidar)
                time.sleep(max(0, env.scene.control_dt - (time.perf_counter() - start)))
