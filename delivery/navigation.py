"""Visibility-graph rerouting for the shared load and its formation."""

import heapq
from itertools import product

import numpy as np


def segment_hits_box(start, end, low, high):
    entry, exit_ = 0.0, 1.0
    for a, b, lo, hi in zip(start, end, low, high, strict=True):
        delta = b - a
        if abs(delta) < 1e-10:
            if a < lo or a > hi:
                return False
            continue
        first, last = sorted(((lo - a) / delta, (hi - a) / delta))
        entry, exit_ = max(entry, first), min(exit_, last)
        if entry > exit_:
            return False
    return True


def detour(start, goal, obstacles, clearance, bounds):
    """Return waypoints at the goal altitude or None when no corridor fits."""
    low, high = (np.asarray(bound)[:2] for bound in bounds)
    if np.any(np.asarray([start[:2], goal[:2]]) < low) or np.any(
            np.asarray([start[:2], goal[:2]]) > high):
        return None
    boxes = [(lo[:2] - clearance, hi[:2] + clearance) for lo, hi in obstacles]
    points = [np.asarray(start[:2]), np.asarray(goal[:2])]
    for lo, hi in boxes:
        for corner in product(*zip(lo - 0.04, hi + 0.04, strict=True)):
            if np.all(corner >= low) and np.all(corner <= high):
                points.append(np.asarray(corner))
    neighbors = [[] for _ in points]
    for i, point in enumerate(points):
        for j in range(i):
            other = points[j]
            if any(segment_hits_box(point, other, lo, hi) for lo, hi in boxes):
                continue
            cost = np.linalg.norm(point - other)
            neighbors[i].append((cost, j))
            neighbors[j].append((cost, i))
    best = [np.inf] * len(points)
    best[0] = 0
    parent = {}
    pending = [(0.0, 0)]
    while pending:
        cost, i = heapq.heappop(pending)
        if cost > best[i]:
            continue
        if i == 1:
            path = []
            while i:
                path.append([*points[i], goal[2]])
                i = parent[i]
            return np.asarray(path[::-1])
        for distance, j in neighbors[i]:
            total = cost + distance
            if total < best[j]:
                best[j] = total
                parent[j] = i
                heapq.heappush(pending, (total, j))
    return None


def scan(origin, yaw, obstacles, load_height, count, limit=3.0):
    """Horizontal rays through the altitude band occupied by the suspension."""
    angles = yaw + np.arange(count) * (2 * np.pi / count)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    nearest = np.full(count, limit)
    for low, high in obstacles:
        if high[2] < min(load_height, origin[2]) or low[2] > max(load_height, origin[2]):
            continue
        parallel = np.abs(rays) < 1e-10
        outside = (origin[:2] < low[:2]) | (origin[:2] > high[:2])
        divisor = np.where(parallel, 1, rays)
        a = (low[:2] - origin[:2]) / divisor
        b = (high[:2] - origin[:2]) / divisor
        enter = np.maximum(0, np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1))
        leave = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
        valid = (enter <= leave) & ~(parallel & outside).any(axis=1)
        nearest = np.where(valid, np.minimum(nearest, enter), nearest)
    return nearest / limit


class LocalNavigator:
    """One aircraft's route, reference and view of nearby obstacle envelopes."""

    def __init__(self, reference, scale=1.0):
        self.reference = reference.copy()
        self.route = np.empty((0, 3))
        self.index = 0
        self.scale = scale
        self.status = "nominal"
        self.signature = None

    @property
    def done(self):
        return self.index >= len(self.route)

    def target(self, destination):
        if not len(self.route):
            return destination
        return self.route[min(self.index, len(self.route) - 1)]

    def plan(self, sensor_position, load, destination, boxes, bounds, radius, compact_scale, cruising_z,
             cable_length):
        visible = [(lo, hi) for lo, hi in boxes
                   if np.linalg.norm(np.clip(sensor_position, lo, hi) - sensor_position) <= 5.0]
        signature = tuple(tuple(np.r_[lo, hi]) for lo, hi in visible)
        if signature == self.signature:
            return
        self.signature = signature
        # Map coordinates are offsets from the shared load, as perceived at planning time.
        obstacles = [(lo - load, hi - load) for lo, hi in visible]
        limits = [np.asarray(border) - load for border in bounds]
        base = max(cruising_z, load[2])
        goal = destination - load
        best = None
        heights = {base}
        heights.update(hi[2] + 0.27 for _, hi in visible if hi[2] <= 1.8 and hi[2] + 0.27 > base)
        for height in sorted(heights):
            if height + cable_length + 0.16 > bounds[1][2]:
                continue
            start_at_height = np.array([0, 0, height - load[2]])
            end_at_height = np.array([*goal[:2], start_at_height[2]])
            lofted = height > cruising_z + 0.05
            for scale in dict.fromkeys((1.0, compact_scale)):
                clearance = scale * radius + 0.39
                vertical = [(lo - [clearance, clearance, 0.1], hi + [clearance, clearance, 0.2])
                            for lo, hi in obstacles]
                if any(segment_hits_box(np.zeros(3), start_at_height, lo, hi)
                       or segment_hits_box(goal, end_at_height, lo, hi) for lo, hi in vertical):
                    continue
                # The load and cables have to clear the top before the lateral crossing.
                active = [(lo, hi) for lo, hi in obstacles if hi[2] + 0.23 >= start_at_height[2]]
                xy_bounds = limits[0] + clearance, limits[1] - clearance
                path = detour(start_at_height, end_at_height, active, clearance, xy_bounds)
                if path is None:
                    continue
                if start_at_height[2] > 0.10:
                    path = np.vstack((start_at_height, path))
                length = np.linalg.norm(np.diff(np.vstack((np.zeros(3), path)), axis=0), axis=1).sum()
                cost = length + 0.65 * (height - base) + 1.8 * (1 - scale)
                status = "overflight" if lofted else "compact" if scale < 1 else "rerouted"
                if best is None or cost < best[0]:
                    best = cost, path + load, scale, status
        if best is None:
            self.status = "blocked"
            return
        _, self.route, self.scale, self.status = best
        self.index = 0
        self.reference = load.copy()

    def advance(self, load, target, rate, dt):
        delta = target - self.reference
        self.reference += delta * min(1.0, rate * dt / max(np.linalg.norm(delta), 1e-12))
        if not self.done and np.linalg.norm(self.route[self.index] - load) < 0.10:
            self.index += 1
