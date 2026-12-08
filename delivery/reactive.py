"""Short-range navigation without a stored route or access to other agents' plans."""

import numpy as np

from .navigation import segment_hits_box


class ReactiveNavigator:
    LOOKAHEAD = 2.15
    LINE_WIDTH = 0.39

    def __init__(self, origin, destination, bounds, cable_length):
        self.reference = origin.copy()
        self.next_goal = origin.copy()
        direction = destination[:2] - origin[:2]
        forward = direction / np.linalg.norm(direction)
        self.axes = np.array([forward, [-forward[1], forward[0]]])
        self.destination = destination
        self.bounds = bounds
        self.cable_length = cable_length
        self.side = 0
        self.bypassing = None
        self.altitude = None
        self.status = "nominal"
        self.formation = "ring"
        self.scale = 1.0
        self.done = False

    @property
    def route(self):
        # A single local goal for telemetry. There are no queued waypoints.
        return self.next_goal[None, :]

    def target(self, destination):
        return self.next_goal

    def _local_boxes(self, observer, load, boxes):
        result = []
        for low, high in boxes:
            if np.linalg.norm(np.clip(observer, low, high) - observer) > 4.0:
                continue
            x, y = zip(low[:2], high[:2])
            corners = np.array([(a, b) for a in x for b in y])
            projected = (corners - load[:2]) @ self.axes.T
            result.append((projected.min(axis=0), projected.max(axis=0), high[2]))
        return result

    def _world(self, load, local, height):
        return np.r_[load[:2] + local @ self.axes, height]

    def _set(self, load, local, height, status, shape):
        length = np.linalg.norm(local)
        local = local * min(1.0, self.LOOKAHEAD / max(length, 1e-8))
        self.next_goal = self._world(load, local, height)
        self.status = status
        self.formation = shape

    def update(self, observer, load, boxes, cruise):
        goal = (self.destination[:2] - load[:2]) @ self.axes.T
        altitude = self.altitude if self.altitude is not None else cruise
        sensed = self._local_boxes(observer, load, boxes)
        self.done = False
        self.side = 0
        if any(np.all(goal >= low - 0.3) and np.all(goal <= high + 0.3)
               and top >= self.destination[2] - 0.05 for low, high, top in sensed):
            self._set(load, np.zeros(2), load[2], "blocked", "ring")
            return
        if np.linalg.norm(goal) < 0.14 and abs(load[2] - altitude) < 0.16:
            self.done = True
        ahead = goal * min(1.0, self.LOOKAHEAD / max(np.linalg.norm(goal), 1e-8))
        obstacles = [(lo, hi, top) for lo, hi, top in sensed if top + 0.23 >= load[2]]
        if self.altitude is not None and load[2] < altitude - 0.09:
            self._set(load, np.zeros(2), altitude, "overflight", "ring")
            return
        broad = 1.05
        straight = [box for box in obstacles
                    if segment_hits_box(np.zeros(2), ahead, box[0] - broad, box[1] + broad)]
        if self.bypassing is not None:
            # Keep the chosen side only while this obstacle is beside or ahead of the load.
            side, center = self.bypassing
            relative = (center - load[:2]) @ self.axes.T
            nearby = [box for box in obstacles
                      if np.all(relative >= box[0] - 0.02) and np.all(relative <= box[1] + 0.02)]
            if nearby and nearby[0][1][0] > -1.32:
                original = nearby[0]
                command = self._bypass_step(goal, original, side)
                neighbors = [box for box in obstacles if box is not original]
                if not any(segment_hits_box(np.zeros(2), command, lo - [0.55, 0.54], hi + [0.55, 0.54])
                           for lo, hi, _ in neighbors):
                    self.side = side
                    self._set(load, command, altitude, "bypass", "curve")
                    return
            self.bypassing = None
        if not straight:
            if self.formation == "line" and any(
                lo[0] < 0 and hi[0] > -1.42 and lo[1] < broad and hi[1] > -broad
                for lo, hi, _ in obstacles
            ):
                self._set(load, ahead, altitude, "narrow", "line")
                return
            self._set(load, ahead, altitude, "overflight" if self.altitude else "clear", "ring")
            return
        narrow = [box for box in straight if segment_hits_box(
            np.zeros(2), ahead, box[0] - [1.32, self.LINE_WIDTH], box[1] + [1.32, self.LINE_WIDTH],
        )]
        if not narrow:
            self._set(load, ahead, altitude, "narrow", "line")
            return
        low, high, top = min(narrow, key=lambda box: box[0][0])
        raised = max(altitude, top + 0.29)
        if (top <= 1.8 and raised + self.cable_length + 0.16 < self.bounds[1][2]
                and low[0] > 0.75):
            self.altitude = raised
            self._set(load, np.zeros(2), raised, "overflight", "ring")
            return
        options = [(-1, low[1] - 0.85), (1, high[1] + 0.85)]
        feasible = []
        for side, offset in options:
            lateral = np.array([0, offset])
            point = self._world(load, lateral, altitude)
            if np.any(point[:2] < np.asarray(self.bounds[0][:2]) + 0.50) or np.any(
                    point[:2] > np.asarray(self.bounds[1][:2]) - 0.50):
                continue
            if any(segment_hits_box(np.zeros(2), lateral, lo - [0.40, 0.34], hi + [0.40, 0.34])
                   for lo, hi, _ in obstacles):
                continue
            # Reject a side if another wall already closes the nearby exit.
            exit_probe = lateral + [min(self.LOOKAHEAD, max(high[0], 0)) + 0.65, 0]
            if any(segment_hits_box(lateral, exit_probe, lo - [0.55, 0.55], hi + [0.55, 0.55])
                   for lo, hi, _ in obstacles):
                continue
            feasible.append((abs(offset - goal[1]) + (0.25 if side < 0 else 0), side))
        if not feasible:
            self._set(load, np.zeros(2), load[2], "blocked", "ring")
            return
        side = min(feasible)[1]
        self.bypassing = side, load[:2] + ((low + high) / 2) @ self.axes
        self.side = side
        self._set(load, self._bypass_step(goal, (low, high, top), side), altitude, "bypass", "curve")

    def _bypass_step(self, goal, box, side):
        low, high, _ = box
        offset = high[1] + 0.85 if side > 0 else low[1] - 0.85
        forward = 0.0 if side * offset > 0.10 else min(max(goal[0], 0), 0.85)
        return np.array([forward, offset])

    def advance(self, load, target, rate, dt):
        delta = target - self.reference
        self.reference += delta * min(1.0, rate * dt / max(np.linalg.norm(delta), 1e-12))
