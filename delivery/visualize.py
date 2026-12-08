"""Export an isometric animation of a recorded delivery."""

import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from .environment import EDITOR_HALF_SIZE


def render(recording, output):
    data = json.loads(recording.read_text(encoding="utf-8"))
    scene = data["scene"]
    frames = data["frames"]
    if not frames:
        raise ValueError(f"No recorded frames in {recording}")
    figure = plt.figure(figsize=(7.2, 4.8), dpi=80)
    ax = figure.add_subplot(projection="3d")
    positions = np.asarray([f["payload"] for f in frames])
    all_drones = np.asarray([f["drones"] for f in frames]).reshape(-1, 3)
    center, size = np.asarray(scene["obstacle_center"]), np.asarray(scene["obstacle_half_size"])
    route = np.asarray([scene["a"], *scene.get("waypoints", []), scene["b"]])
    points = np.vstack((positions, all_drones, route, center - size, center + size))
    for block in scene.get("extra_obstacles", []):
        points = np.vstack((points, np.subtract(block, EDITOR_HALF_SIZE),
                            np.add(block, EDITOR_HALF_SIZE)))
    low, high = points.min(axis=0) - 0.4, points.max(axis=0) + 0.4
    low[2] = min(0, points[:, 2].min())
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
           xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    ax.set_box_aspect(high - low)
    ax.view_init(elev=27, azim=-63)
    half = scene["support_half_width"]
    for name in ("a", "b"):
        x, y, top = scene[name]
        ax.bar3d(x - half, y - half, 0, 2 * half, 2 * half, top, color="#3182bd", alpha=0.7)
        ax.text(x, y, top + 0.05, name.upper(), color="#17466a")
    ax.bar3d(*(center - size), *(2 * size), color="#d95f0e", alpha=0.55)
    for block in scene.get("extra_obstacles", []):
        ax.bar3d(*np.subtract(block, EDITOR_HALF_SIZE), *(2 * np.asarray(EDITOR_HALF_SIZE)),
                 color="#d95f0e", alpha=0.55)
    planned, = ax.plot(*route.T, color="#aaaaaa", linestyle="--", linewidth=1)
    trail, = ax.plot([], [], [], color="#20855b", linewidth=2)
    load, = ax.plot([], [], [], marker="o", linestyle="", color="#20855b", markersize=7)
    drones, = ax.plot([], [], [], marker="^", linestyle="", color="#243b63", markersize=8)
    cables = [ax.plot([], [], [], color="#555555", linewidth=1)[0] for _ in frames[0]["drones"]]
    title = ax.set_title("")

    def update(index):
        frame = frames[index]
        cargo = positions[index]
        vehicles = np.asarray(frame["drones"])
        trail.set_data_3d(*positions[:index + 1].T)
        load.set_data_3d(*cargo[None, :].T)
        drones.set_data_3d(*vehicles.T)
        paths = frame.get("cable_nodes") or [np.stack((cargo, vehicle)) for vehicle in vehicles]
        for cable, nodes in zip(cables, paths, strict=True):
            cable.set_data_3d(*np.asarray(nodes).T)
        if "route" in frame:
            points = np.asarray([scene["a"], *frame["route"], scene["b"]])
            if scene.get("reactive_navigation"):
                points = np.asarray([cargo, frame["target"]])
            if frame.get("route_status") == "blocked":
                points = np.empty((0, 3))
            planned.set_data_3d(*points.T)
        title.set_text(f"{frame['phase']}   {frame['t']:.2f} s")
        return [planned, trail, load, drones, title, *cables]

    stride = max(1, round(0.1 / scene["control_dt"]))
    indices = sorted(set((*range(0, len(frames), stride), len(frames) - 1)))
    output.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(figure, update, frames=indices)
    try:
        animation.save(output, writer=PillowWriter(fps=1 / (stride * scene["control_dt"])))
    finally:
        plt.close(figure)
