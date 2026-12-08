"""Mission rules over Udaan's point-mass shared-load MuJoCo model."""

from dataclasses import dataclass
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from udaan.models.multi_quad_cspayload import MultiQuadCsPayloadMujoco
from udaan.utils.assets.xml_model_generator import multi_quad_cspayload

from .policy import ACTION_SIZE, EDGE_SIZE, SELF_SIZE
from .cables import Cables, add_cables
from .navigation import LocalNavigator, detour, scan, segment_hits_box
from .reactive import ReactiveNavigator
from .proximity import protect
from .scenery import decorate, style_arena

CONTACT_DT = 0.005
MAX_OBSTACLES = 16
EDITOR_HALF_SIZE = (0.25, 0.25, 0.85)
HIDDEN_OBSTACLE = (100.0, 100.0, -100.0)


@dataclass(frozen=True)
class Scene:
    config: dict

    @property
    def agents(self):
        # Recordings and MLP checkpoints from the original MVP have three agents.
        return self.config.get("agents", 3)

    @property
    def obstacle_rays(self):
        return self.config.get("obstacle_rays", 0)

    def __getattr__(self, key):
        if key in self.config:
            return self.config[key]
        raise AttributeError(key)


def xyz(values):
    return " ".join(map(str, values))


class MissionModel(MultiQuadCsPayloadMujoco):
    def __init__(self, scene):
        self.scene = scene
        # Udaan loads the generated model during construction. No persistent asset is needed.
        with TemporaryDirectory() as directory:
            self.xml_path = Path(directory) / "delivery.xml"
            super().__init__(
                num_quadrotors=scene.agents, payload_mass=scene.payload_mass, dt=CONTACT_DT,
                formation_radius=scene.formation_radius, cable_lengths=[scene.cable_length] * scene.agents,
                physics_rate_hz=800, attitude_rate_hz=200,
            )

    def _ensure_xml(self, num_quadrotors, cable_length, payload_mass, quad_mass,
                    formation_radius, spawn_height):
        multi_quad_cspayload(
            num_quadrotors=num_quadrotors, cable_length=cable_length,
            payload_mass=payload_mass, quad_mass=quad_mass, formation_radius=formation_radius,
            spawn_height=spawn_height, filename=str(self.xml_path), verbose=False,
        )
        tree = ET.parse(self.xml_path)
        root = tree.getroot()
        world = root.find("worldbody")
        style_arena(self.xml_path.with_name("scene.xml"))
        decorate(root, world, num_quadrotors, self.scene)
        links = self.scene.config.get("cable_links", 0)
        if links:
            add_cables(root, world, num_quadrotors, links, cable_length)
        for name in ("a", "b"):
            x, y, top = getattr(self.scene, name)
            half = self.scene.support_half_width
            ET.SubElement(world, "geom", name=f"support_{name}", type="box",
                          pos=xyz([x, y, top / 2]), size=xyz([half, half, top / 2]),
                          rgba="0.10 0.26 0.35 1" if name == "a" else "0.12 0.34 0.25 1")
        ET.SubElement(world, "geom", name="obstacle", type="box",
                      pos=xyz(self.scene.obstacle_center), size=xyz(self.scene.obstacle_half_size),
                      rgba="0.57 0.24 0.13 1", conaffinity="3")
        for i in range(MAX_OBSTACLES):
            body = ET.SubElement(world, "body", name=f"editor_{i}", mocap="true",
                                 pos=xyz(HIDDEN_OBSTACLE))
            ET.SubElement(body, "geom", name=f"editor_box_{i}", type="box",
                          size=xyz(EDITOR_HALF_SIZE), rgba="0.87 0.32 0.12 1", conaffinity="3")
        tree.write(self.xml_path)
        return str(self.xml_path)


class Delivery:
    def __init__(self, scene, mode):
        if mode not in ("control", "polar"):
            raise ValueError(f"Unknown observation mode {mode}")
        self.scene = scene
        self.mode = mode
        self.agents = scene.agents
        if not isinstance(self.agents, int) or self.agents < 2:
            raise ValueError("The scene needs at least two agents")
        self.edge_end = SELF_SIZE + EDGE_SIZE * (self.agents - 1)
        self.obs_size = self.edge_end + scene.obstacle_rays
        self.zero_action = np.zeros((self.agents, ACTION_SIZE))
        self.substeps = round(scene.control_dt / CONTACT_DT)
        if self.substeps < 1 or not np.isclose(self.substeps * CONTACT_DT, scene.control_dt):
            raise ValueError("control_dt must be a positive multiple of 0.005 seconds")
        self.reactive = scene.config.get("reactive_navigation", False)
        if not self.reactive and not scene.config.get("waypoints"):
            raise ValueError("The legacy route must contain at least one waypoint")
        self.plant = MissionModel(scene)
        self.model = self.plant._mjMdl.model
        self.data = self.plant._mjMdl.data
        self.cables = Cables(self.model, self.data, self.agents, scene.config.get("cable_links", 0))
        self.support_a = self.model.geom("support_a").id
        self.support_b = self.model.geom("support_b").id
        self.payload = self.plant._payload_body_id
        self.payload_geom = self.model.body_geomadr[self.payload]
        radius = self.model.geom_size[self.payload_geom, 0]
        self.origin = np.array(scene.a) + [0, 0, radius]
        self.destination = np.array(scene.b) + [0, 0, radius]
        self.route = np.asarray(scene.config.get("waypoints", []))
        height = scene.config.get("cruise_height") if self.reactive else self.route[0, 2]
        if height is None and len(self.route):
            height = self.route[0, 2]
        if height is None or not np.isfinite(height) or height <= self.origin[2]:
            raise ValueError("Set cruise_height above the initial height of the load")
        self.lift_goal = np.array([*self.origin[:2], height])
        self.delays = scene.config.get("command_delay_steps", [0] * self.agents)
        if len(self.delays) != self.agents or any(type(d) is not int or d < 0 for d in self.delays):
            raise ValueError("Provide one nonnegative integer command_delay_steps value per agent")
        self.adaptive = scene.config.get("adaptive_route", False)
        self.decentralized = scene.config.get("decentralized_navigation", False)
        if self.reactive and not self.decentralized:
            raise ValueError("Reactive navigation requires decentralized_navigation")
        self.body_frame = scene.config.get("observation_frame") == "body"
        self.guard = scene.config.get("proximity_guard", self.reactive)
        self.independent_clocks = scene.config.get("independent_clocks", self.reactive)
        self.route_status = "nominal"
        self.obstacle_lo = np.subtract(scene.obstacle_center, scene.obstacle_half_size)
        self.obstacle_hi = np.add(scene.obstacle_center, scene.obstacle_half_size)
        self.obstacle_ids = [self.model.body(f"editor_{i}").mocapid[0] for i in range(MAX_OBSTACLES)]
        self.set_obstacles(scene.config.get("extra_obstacles", []))

    def set_obstacles(self, centers):
        centers = np.asarray(centers, dtype=float)
        if centers.size == 0:
            centers = np.empty((0, 3))
        if (centers.ndim != 2 or centers.shape[1] != 3 or len(centers) > MAX_OBSTACLES
                or not np.isfinite(centers).all()):
            raise ValueError(f"Expected up to {MAX_OBSTACLES} finite XYZ obstacle centers")
        self.extra_obstacles = centers.copy()
        self.obstacle_boxes = [(self.obstacle_lo, self.obstacle_hi)]
        self.obstacle_boxes.extend((c - EDITOR_HALF_SIZE, c + EDITOR_HALF_SIZE) for c in centers)
        self._position_obstacles()
        if self.adaptive and hasattr(self, "phase") and not self.reason:
            self._plan_route()

    def _plan_route(self):
        if self.decentralized:
            self._plan_local_routes()
            return
        self.route = np.asarray(self.scene.waypoints)
        self.route_status = "nominal"
        if not self.adaptive:
            return
        if not len(self.extra_obstacles) and self.phase == "lift":
            return
        start = self.lift_goal if self.phase == "lift" else self.plant.state.payload_position
        goal = np.array([*self.destination[:2], self.lift_goal[2]])
        clearance = self.scene.formation_radius + 0.48
        low = np.asarray(self.scene.bounds_min) + clearance
        high = np.asarray(self.scene.bounds_max) - clearance
        route = detour(start, goal, self.obstacle_boxes, clearance, (low, high))
        if route is None:
            self.route_status = "blocked"
            self.reference = start.copy() if self.phase != "lift" else self.reference.copy()
            return
        self.route = route
        self.waypoint = 0
        self.route_status = "rerouted"
        if self.phase != "lift":
            self.phase = "transport"
            self.reference = start.copy()
            self.hold = 0

    def _plan_local_routes(self, scheduled=False):
        if self.phase == "land":
            # Landing can be interrupted by a scene edit and retried via a new approach.
            self.phase = "transport"
            self.hold = 0
        state = self.plant.state
        if self.reactive:
            if self.phase != "lift":
                tick = round(self.plant.t / self.scene.control_dt)
                for i, (nav, position) in enumerate(zip(self.navigators, state.positions, strict=True)):
                    if scheduled and self.independent_clocks and (tick + self.clock_offsets[i]) % self.clock_periods[i]:
                        continue
                    nav.update(position, state.payload_position, self.obstacle_boxes, self.lift_goal[2])
            self._route_summary()
            return
        start = self.lift_goal if self.phase == "lift" else state.payload_position
        for nav, position in zip(self.navigators, state.positions, strict=True):
            nav.plan(position, start, self.destination, self.obstacle_boxes,
                     (self.scene.bounds_min, self.scene.bounds_max), self.scene.formation_radius,
                     self.minimum_formation_scale, self.lift_goal[2], self.scene.cable_length)
        self._route_summary()

    def _route_summary(self):
        statuses = {nav.status for nav in self.navigators}
        self.route_status = next(status for status in (
            "blocked", "overflight", "narrow", "bypass", "compact", "rerouted", "clear", "nominal",
        )
                                 if status in statuses)
        # The viewer shows one agent's plan. This value never drives the other agents.
        self.route = self.navigators[0].route

    def _position_obstacles(self):
        ids = self.obstacle_ids
        self.data.mocap_pos[ids] = HIDDEN_OBSTACLE
        self.data.mocap_pos[ids[:len(self.extra_obstacles)]] = self.extra_obstacles
        mujoco.mj_forward(self.model, self.data)

    def cable_hits_obstacle(self, start, end):
        if segment_hits_box(start, end, self.obstacle_lo, self.obstacle_hi):
            return True
        for center in self.extra_obstacles:
            if segment_hits_box(start, end, center - EDITOR_HALF_SIZE, center + EDITOR_HALF_SIZE):
                return True
        return False

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        offset = np.r_[rng.uniform(-self.scene.spawn_jitter, self.scene.spawn_jitter, 2), 0]
        self.plant.reset(payload_position=self.origin + offset)
        state = self.plant.state
        self.cables.align(state.positions, state.payload_position)
        self._position_obstacles()
        self.formation = np.asarray(self.plant.state.positions) - self.plant.state.payload_position
        span = np.min(np.linalg.norm(self.formation[:, :2] -
                                     np.roll(self.formation[:, :2], 1, axis=0), axis=1))
        self.minimum_formation_scale = min(1.0, max(0.82, 0.54 / max(span, 1e-6)))
        self.phase, self.waypoint = "lift", 0
        self.hold = 0
        self.cleared_a = False
        self.reason = ""
        self.reference = self.origin.copy()
        self.rope_contacts = 0
        self.formation_scale = 1.0
        self.wall_ranges = np.full(self.agents, 1.2)
        self.peer_ranges = np.zeros(self.agents)
        self.safety_active = np.zeros(self.agents, dtype=bool)
        self.clock_periods = 2 + np.arange(self.agents) % 3
        self.clock_offsets = rng.integers(0, self.clock_periods)
        self.disturbance_phase = rng.uniform(0, 2 * np.pi, (self.agents, 3))
        self.disturbance_rate = rng.uniform(1.7, 3.9, (self.agents, 3))
        self.cable_scales = np.ones(self.agents)
        self.rope_contact_agents = np.zeros(self.agents, dtype=bool)
        if self.reactive:
            self.navigators = [
                ReactiveNavigator(self.origin, self.destination, (self.scene.bounds_min, self.scene.bounds_max),
                                  self.scene.cable_length) for _ in range(self.agents)
            ]
            axes = self.navigators[0].axes
            order = np.argsort(self.formation[:, :2] @ axes[0], kind="stable")
            self.line_slots = np.empty(self.agents)
            self.line_slots[order] = (np.arange(self.agents) - (self.agents - 1) / 2) * 0.55
            if np.max(np.abs(self.line_slots)) >= self.scene.cable_length:
                raise ValueError("Cable length is too short for the line formation")
            self.active_formation = self.formation.copy()
        else:
            self.navigators = [LocalNavigator(self.reference) for _ in range(self.agents)]
        self._plan_route()
        if self.guard:
            _, self.wall_ranges, self.peer_ranges, _ = protect(
                self.zero_action, np.asarray(state.positions), np.asarray(state.velocities),
                self.obstacle_boxes, self.scene.config.get("wall_distance", 0.33),
                self.scene.config.get("peer_distance", 0.52),
            )
        self.agent_goals = self.current_goals()
        self.mailboxes = [
            deque((self.reference.copy(), self.zero_action[i].copy(), self.agent_goals[i].copy())
                  for _ in range(delay))
            for i, delay in enumerate(self.delays)
        ]
        return self.observe()

    @property
    def target(self):
        if self.route_status == "blocked":
            return self.reference
        if self.phase == "lift":
            return self.lift_goal
        if self.phase == "transport":
            if self.decentralized:
                return self.navigators[0].target(self.destination)
            return self.route[self.waypoint]
        return self.destination

    def current_goals(self):
        if self.decentralized and self.phase == "transport":
            return np.asarray([nav.target(self.destination) for nav in self.navigators])
        return np.repeat(self.target[None, :], self.agents, axis=0)

    def observe(self):
        state = self.plant.state
        positions = np.asarray(state.positions)
        obs = np.zeros((self.agents, self.obs_size))
        for i in range(self.agents):
            rotation = self.data.xmat[self.plant._quad_body_id[i]].reshape(3, 3)
            load_offset = positions[i] - state.payload_position
            velocity = state.velocities[i]
            load_velocity = state.payload_velocity
            goal = self.agent_goals[i] - state.payload_position
            attitude = rotation[:, 2]
            if self.body_frame:
                load_offset = load_offset @ rotation
                velocity = velocity @ rotation
                load_velocity = load_velocity @ rotation
                goal = goal @ rotation
                attitude = -rotation[2, :]  # Gravity direction measured in the body frame.
            obs[i, :18] = np.concatenate((
                load_offset / self.scene.cable_length,
                velocity / 2,
                attitude,
                self.data.qvel[self.plant._quad_qveladr[i] + 3:self.plant._quad_qveladr[i] + 6] / 5,
                load_velocity / 2,
                goal / 4,
            ))
            if self.mode == "polar":
                vectors = (positions[np.arange(self.agents) != i] - positions[i]) @ rotation
                ranges = np.linalg.norm(vectors, axis=1)
                order = np.argsort(ranges, kind="stable")
                x, y, z = vectors[order].T
                obs[i, SELF_SIZE:self.edge_end] = np.column_stack((
                    ranges[order] / 4, np.arctan2(y, x) / np.pi,
                    np.arctan2(z, np.hypot(x, y)) / (np.pi / 2),
                )).ravel()
            if self.scene.obstacle_rays:
                yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
                obs[i, self.edge_end:] = scan(positions[i], yaw, self.obstacle_boxes,
                                             state.payload_position[2], self.scene.obstacle_rays)
        return obs.clip(-5, 5)

    def thrust(self, action, references):
        state = self.plant.state
        offsets = self.formation.copy()
        planned_scales = np.asarray([nav.scale for nav in self.navigators])
        scales = np.minimum(planned_scales, self.cable_scales)
        if not self.decentralized:
            scales[:] = self.formation_scale
        if self.reactive:
            offsets = self.active_formation.copy()
            offsets[:, :2] *= self.cable_scales[:, None]
        elif self.decentralized:
            # A narrower ring puts the same-length cables closer to vertical.
            radial_squared = np.sum(offsets[:, :2] ** 2, axis=1)
            offsets[:, 2] = np.sqrt(offsets[:, 2] ** 2 + radial_squared * (1 - planned_scales**2))
        if not self.reactive:
            offsets[:, :2] *= 1.08 * scales[:, None]
        target = references + offsets
        if self.phase == "land":
            target[:, 2] -= 0.15
        accel = 5 * (target - state.positions) - 3.8 * np.asarray(state.velocities)
        if self.body_frame:
            rotations = self.data.xmat[self.plant._quad_body_id].reshape(-1, 3, 3)
            action = np.einsum("bij,bj->bi", rotations, action)
        accel += self.scene.residual_acceleration * action
        if self.guard:
            accel, self.wall_ranges, self.peer_ranges, self.safety_active = protect(
                accel, np.asarray(state.positions), np.asarray(state.velocities), self.obstacle_boxes,
                self.scene.config.get("wall_distance", 0.33), self.scene.config.get("peer_distance", 0.52),
            )
        accel = accel.clip(-4, 4)
        accel[:, 2] += 9.81
        if self.phase != "land":
            accel[:, 2] += self.scene.payload_mass * 9.81 / (self.agents * self.plant.masses)
        return accel * self.plant.masses[:, None]

    def update_formation(self):
        desired = self.formation.copy()
        for i, nav in enumerate(self.navigators):
            if nav.formation == "ring":
                desired[i, :2] *= 1.08
                continue
            along = self.line_slots[i]
            fraction = along / max(np.max(np.abs(self.line_slots)), 0.01)
            lateral = 0.29 * nav.side * (1 - fraction**2) if nav.formation == "curve" else 0
            desired[i, :2] = np.array([along, lateral]) @ nav.axes
            desired[i, 2] = np.sqrt(self.scene.cable_length**2 - along**2 - lateral**2)
        delta = desired - self.active_formation
        limit = 0.42 * self.scene.control_dt
        self.active_formation += delta * np.minimum(
            1, limit / np.maximum(np.linalg.norm(delta, axis=1), 1e-8),
        )[:, None]
        return np.linalg.norm(delta, axis=1)

    def contacts(self):
        on_a = on_b = False
        self.rope_contacts = 0
        self.rope_contact_agents[:] = False
        for contact in self.data.contact:
            # MuJoCo also exposes contacts inside the collision margin.
            if contact.dist > 0:
                continue
            g1, g2 = contact.geom
            owner = self.cables.geom_owner.get(g1, self.cables.geom_owner.get(g2))
            if owner is not None:
                self.rope_contacts += 1
                self.rope_contact_agents[owner] = True
                continue
            pair = {int(g1), int(g2)}
            if pair == {self.payload_geom, self.support_a} and not self.cleared_a:
                on_a = True
            elif pair == {self.payload_geom, self.support_b} and self.phase == "land":
                on_b = True
            else:
                return on_a, on_b, "collision"
        return on_a, on_b, ""

    def step(self, action):
        if self.reason:
            raise RuntimeError("Reset the completed episode before stepping again")
        action = np.asarray(action)
        if action.shape != self.zero_action.shape or not np.isfinite(action).all() or np.max(np.abs(action)) > 1:
            raise ValueError("Expected three finite acceleration commands in [-1, 1] per agent")
        state = self.plant.state
        interval = 3 if self.reactive else 10
        tick = round(self.plant.t / self.scene.control_dt)
        if self.decentralized and self.phase == "transport" and (
                self.reactive and self.independent_clocks or tick % interval == 0):
            self._plan_local_routes(scheduled=True)
        if self.route_status == "blocked":
            self.reason = "blocked_route"
            return self.observe(), -5.0, {
                "reason": self.reason, "seconds": self.plant.t, "phase": self.phase,
                "reward": {"progress": 0.0, "success": 0.0, "failure": -5.0, "rope_contact": 0.0},
            }
        goal = self.target.copy()
        before = np.linalg.norm(goal - state.payload_position)
        difference = goal - self.reference
        distance = np.linalg.norm(difference)
        rate = 0.45 if self.phase != "land" else 0.28
        self.reference += difference * min(1.0, rate * self.scene.control_dt / max(distance, 1e-12))
        goals = self.current_goals()
        formation_error = self.update_formation() if self.reactive else np.zeros(self.agents)
        if self.decentralized:
            for nav, individual_goal, error in zip(self.navigators, goals, formation_error, strict=True):
                speed = min(rate, 0.12) if error > 0.15 else rate
                nav.advance(state.payload_position, individual_goal, speed, self.scene.control_dt)
        command = []
        for i, queue in enumerate(self.mailboxes):
            reference = self.navigators[i].reference if self.decentralized else self.reference
            queue.append((reference.copy(), action[i].copy(), goals[i]))
            command.append(queue.popleft())
        refs, delayed_actions, goals = map(np.asarray, zip(*command))
        self.agent_goals = goals
        force = self.thrust(delayed_actions, refs)
        disturbance = self.scene.config.get("local_disturbance", 0.24 if self.reactive else 0)
        if disturbance:
            self.data.xfrc_applied[self.plant._quad_body_id, :3] = (
                disturbance * np.sin(self.disturbance_phase + self.plant.t * self.disturbance_rate)
                * self.plant.masses[:, None]
            )
        rope_contact_steps = 0
        snagged = np.zeros(self.agents, dtype=bool)
        for _ in range(self.substeps):
            try:
                self.plant.step(force)
            except RuntimeError:
                self.reason = "invalid_state"
                break
            # Refresh positions and contacts at the integrated pose.
            mujoco.mj_forward(self.model, self.data)
            positions = np.vstack((state.positions, state.payload_position))
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                self.reason = "invalid_state"
                break
            if ((positions < self.scene.bounds_min) | (positions > self.scene.bounds_max)).any():
                self.reason = "bounds"
                break
            on_a, on_b, self.reason = self.contacts()
            rope_contact_steps += bool(self.rope_contacts)
            snagged |= self.rope_contact_agents
            if self.reason:
                break
            if not on_a and state.payload_position[2] > self.origin[2] + 0.015:
                self.cleared_a = True
            if not self.cables.links and any(self.cable_hits_obstacle(state.payload_position, end)
                   for end in state.positions):
                self.reason = "cable_obstacle"
                break
            settled = (
                on_b
                and np.linalg.norm((state.payload_position - self.destination)[:2]) <= self.scene.landing_radius
                and np.linalg.norm(state.payload_velocity) <= self.scene.landing_speed
            )
            self.hold = self.hold + 1 if settled else 0
            if self.hold * CONTACT_DT >= self.scene.hold_seconds:
                self.reason = "success"
                break
            if self.plant.t >= self.scene.timeout:
                self.reason = "timeout"
                break
        after = np.linalg.norm(goal - state.payload_position)
        if self.cables.links:
            self.cable_scales = np.clip(self.cable_scales + np.where(snagged, -0.025, 0.01),
                                        self.minimum_formation_scale, 1)
            # Give a snagged rope some slack while preserving rotor separation.
            if rope_contact_steps:
                self.formation_scale = max(self.minimum_formation_scale, self.formation_scale - 0.025)
            else:
                self.formation_scale = min(1.0, self.formation_scale + 0.01)
        if not self.reason:
            if self.phase == "lift" and self.cleared_a and after <= self.scene.waypoint_tolerance:
                self.phase = "transport"
                if self.reactive:
                    self._plan_local_routes()
            elif (self.decentralized and self.phase == "transport"
                  and all(nav.done for nav in self.navigators)):
                self.phase = "land"
            elif not self.decentralized and self.phase == "transport" and after <= (
                    0.12 if self.route_status == "rerouted" else self.scene.waypoint_tolerance):
                self.waypoint += 1
                if self.waypoint == len(self.route):
                    self.phase = "land"
        terms = {
            "progress": float(2 * (before - after)) if self.reason != "invalid_state" else 0.0,
            "success": 10.0 if self.reason == "success" else 0.0,
            "failure": -5.0 if self.reason and self.reason != "success" else 0.0,
            "rope_contact": -0.02 * rope_contact_steps / self.substeps,
        }
        # A zero-latency agent sees the updated phase target on the next call.
        immediate = np.asarray(self.delays) == 0
        self.agent_goals[immediate] = self.current_goals()[immediate]
        obs = (np.zeros((self.agents, self.obs_size))
               if self.reason == "invalid_state" else self.observe())
        return obs, sum(terms.values()), {
            "reason": self.reason, "seconds": self.plant.t, "phase": self.phase, "reward": terms,
        }

    def frame(self):
        state = self.plant.state
        return {
            "t": self.plant.t, "phase": self.phase, "target": self.target.tolist(),
            "payload": state.payload_position.tolist(), "drones": np.asarray(state.positions).tolist(),
            "cable_tension_n": self.cables.forces() if self.cables.links else self.plant.cable_tensions().tolist(),
            "cable_nodes": [[*self.data.xpos[row].tolist(), state.payload_position.tolist()]
                            for row in self.cables.bodies],
            "rope_contacts": self.rope_contacts, "route_status": self.route_status,
            "route": [] if self.route_status == "blocked" else self.route.tolist(),
            "agent_routes": [nav.status for nav in self.navigators] if self.decentralized else [],
            "agent_formations": [nav.formation for nav in self.navigators] if self.reactive else [],
            "wall_ranges_m": self.wall_ranges.tolist(), "safety_active": self.safety_active.tolist(),
            "peer_ranges_m": self.peer_ranges.tolist(),
            "formation_scales": (np.minimum([nav.scale for nav in self.navigators], self.cable_scales).tolist()
                                 if self.decentralized else [self.formation_scale] * self.agents),
        }
