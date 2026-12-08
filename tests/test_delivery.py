import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np

from delivery.environment import Delivery, Scene, segment_hits_box
from delivery.policy import Policy
from delivery.navigation import LocalNavigator
from delivery.reactive import ReactiveNavigator
from delivery.proximity import protect


class DeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads((Path(__file__).resolve().parents[1] / "scene.json").read_text())
        cls.scene = Scene(dict(config, reactive_navigation=False, proximity_guard=False, independent_clocks=False,
                               local_disturbance=0,
                               waypoints=[[-1.6, 1.65, 1.05], [1.6, 1.65, 1.05], [2.4, 0, 1.05]]))

    def setUp(self):
        self.env = Delivery(self.scene, "control")
        self.obs = self.env.reset(9000)

    def relocate(self, destination):
        env = self.env
        shift = destination - env.plant.state.payload_position
        for adr in (*env.plant._quad_qposadr, env.plant._payload_qposadr):
            env.data.qpos[adr:adr + 3] += shift
        env.data.qvel[:] = 0
        mujoco.mj_forward(env.model, env.data)
        env.plant._query_latest_state()
        env.reference = destination.copy()
        for nav, mailbox in zip(env.navigators, env.mailboxes, strict=True):
            nav.reference = destination.copy()
            for i, (_, action, goal) in enumerate(mailbox):
                mailbox[i] = (destination.copy(), action, goal)

    def test_allowed_launch_contact_and_repeatable_reset(self):
        _, _, info = self.env.step(self.env.zero_action)
        self.assertEqual(info["reason"], "")
        np.testing.assert_array_equal(self.obs, self.env.reset(9000))

    def test_local_observations(self):
        env = self.env
        polar = Delivery(self.scene, "polar")
        self.assertEqual(self.obs.shape, (5, 38))
        self.assertTrue(np.all(self.obs[:, 18:30] == 0))
        polar_obs = polar.reset(9000)
        np.testing.assert_array_equal(self.obs[:, :18], polar_obs[:, :18])
        self.assertTrue(np.all(polar_obs[:, [18, 21, 24, 27]] > 0))
        env.plant.state.positions[1][0] += 0.1
        np.testing.assert_array_equal(env.observe()[0], self.obs[0])
        policy = Policy(np.random.default_rng(42), obstacle_rays=8)
        np.testing.assert_allclose(policy.act(polar_obs)[0][0], policy.act(polar_obs[:1])[0][0])
        permuted = polar_obs.copy()
        permuted[:, 18:30] = polar_obs[:, 18:30].reshape(5, 4, 3)[:, ::-1].reshape(5, 12)
        np.testing.assert_allclose(policy.act(polar_obs)[0], policy.act(permuted)[0])

    def test_graph_messages_receive_ppo_gradient(self):
        rng = np.random.default_rng(13)
        policy = Policy(rng)
        obs = rng.normal(size=(64, 30))
        _, raw, value, logp = policy.act(obs, rng)
        before = policy.weights[4].copy()
        losses = policy.update(obs, raw, logp, rng.normal(size=64), value + 1, rng)
        self.assertTrue(np.isfinite(losses).all())
        self.assertFalse(np.array_equal(before, policy.weights[4]))

    def test_sandbox_place_save_reset_and_remove(self):
        import glfw
        from delivery.viewer import Sandbox

        with TemporaryDirectory() as directory:
            path = Path(directory) / "layout.json"
            sandbox = Sandbox(self.env, 9000, layout=path)
            sandbox.handle(glfw.KEY_F)
            sandbox.handle(glfw.KEY_W)
            sandbox.handle(glfw.KEY_ENTER)
            sandbox.handle(glfw.KEY_P)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["extra_obstacles"], [sandbox.cursor.tolist()])
            sandbox.handle(glfw.KEY_R)
            np.testing.assert_allclose(self.env.data.mocap_pos[0], sandbox.cursor)
            sandbox.handle(glfw.KEY_BACKSPACE)
            self.assertEqual(len(self.env.extra_obstacles), 0)
            self.assertGreater(self.env.data.mocap_pos[0, 0], 10)

    def test_placed_box_has_physical_contacts(self):
        env = Delivery(Scene(dict(self.scene.config, adaptive_route=False)), "control")
        env.reset(9000)
        env.set_obstacles([env.origin + [0.2, 0, 0]])
        _, _, info = env.step(env.zero_action)
        self.assertEqual(info["reason"], "collision")

    def test_articulated_cable_bends_on_contact(self):
        env = Delivery(Scene(dict(self.scene.config, adaptive_route=False)), "control")
        env.reset(9000)
        cargo = env.plant.state.payload_position.copy()
        env.set_obstacles([cargo + [0.41, 0, 0.47 - 0.85]])
        _, _, info = env.step(env.zero_action)
        self.assertEqual(info["reason"], "")
        self.assertLess(info["reward"]["rope_contact"], 0)
        self.assertLess(env.formation_scale, 1)
        path = np.asarray(env.frame()["cable_nodes"][0])
        axis = path[-1] - path[0]
        bend = np.linalg.norm(np.cross(path[1:-1] - path[0], axis), axis=1) / np.linalg.norm(axis)
        self.assertGreater(bend.max(), 0.01)

    def test_new_box_changes_route_and_sensor_inputs(self):
        previous = self.env.route.copy()
        self.env.set_obstacles([[0, previous[0, 1], 0.85]])
        self.assertEqual(self.env.route_status, "rerouted")
        self.assertFalse(np.array_equal(previous, self.env.route))
        self.assertFalse(np.array_equal(self.obs[:, -8:], self.env.observe()[:, -8:]))
        self.env.set_obstacles([self.env.destination])
        _, _, info = self.env.step(self.env.zero_action)
        self.assertEqual(info["reason"], "blocked_route")
        self.assertEqual(info["seconds"], 0)

    def test_body_observation_is_invariant_to_world_yaw(self):
        env = Delivery(Scene(dict(self.scene.config, obstacle_rays=0)), "polar")
        initial = env.reset(9000)
        angle = np.pi / 2
        yaw = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        for offset in (*env.plant._quad_qposadr, env.plant._payload_qposadr):
            env.data.qpos[offset:offset + 3] = yaw @ env.data.qpos[offset:offset + 3]
        for offset in env.plant._quad_qposadr:
            env.data.qpos[offset + 3:offset + 7] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
        env.agent_goals = env.agent_goals @ yaw.T
        mujoco.mj_forward(env.model, env.data)
        env.plant._query_latest_state()
        np.testing.assert_allclose(env.observe(), initial, atol=1e-10)

    def test_narrow_gap_uses_compact_formation(self):
        start = np.array([-2.4, 0, 1.05])
        destination = np.array([2.4, 0, 0.35])
        nav = LocalNavigator(start)
        boxes = [(np.array([-0.25, 0.95, 0]), np.array([0.25, 4, 2.4])),
                 (np.array([-0.25, -4, 0]), np.array([0.25, -0.95, 2.4]))]
        nav.plan(start, start, destination, boxes, ([-5, -4, 0], [5, 4, 4]), 0.66, 0.82, 1.05, 1.0)
        self.assertEqual(nav.status, "compact")
        self.assertEqual(nav.scale, 0.82)

    def test_compaction_preserves_cable_vertical_reach(self):
        env = self.env
        references = np.repeat(env.origin[None, :], env.agents, axis=0)
        for nav in env.navigators:
            nav.scale = 1.0
        nominal = env.thrust(env.zero_action, references)
        for nav in env.navigators:
            nav.scale = env.minimum_formation_scale
        compact = env.thrust(env.zero_action, references)
        self.assertTrue(np.all(compact[:, 2] > nominal[:, 2]))

    def test_reactive_formation_changes_with_new_local_obstacle(self):
        load = np.array([-2.4, 0, 1.05])
        nav = ReactiveNavigator(load, np.array([2.4, 0, 0.35]), ([-5, -4, 0], [5, 4, 4]), 1.2)
        nav.update(load, load, [], 1.05)
        self.assertEqual(nav.formation, "ring")
        self.assertLessEqual(np.linalg.norm(nav.target(None) - load), nav.LOOKAHEAD)
        narrow = [(np.array([-0.25, 0.95, 0]), np.array([0.25, 4, 2.4])),
                  (np.array([-0.25, -4, 0]), np.array([0.25, -0.95, 2.4]))]
        nav.update(load, load, narrow, 1.05)
        self.assertEqual(nav.formation, "line")
        central = [(np.array([-0.45, -0.55, 0]), np.array([0.45, 0.55, 2.0]))]
        nav.update(load, load, central, 1.05)
        self.assertEqual(nav.formation, "curve")
        self.assertEqual(len(nav.route), 1)

    def test_reactive_agents_update_for_different_local_views(self):
        load = np.array([-2.4, 0, 1.05])
        goal = np.array([2.4, 0, 0.35])
        wall = [(np.array([-0.45, -0.55, 0]), np.array([0.45, 0.55, 2.0]))]
        for observer, expected in ((load, "curve"), (np.array([-7, 0, 1]), "ring")):
            nav = ReactiveNavigator(load, goal, ([-5, -4, 0], [5, 4, 4]), 1.2)
            nav.update(observer, load, wall, 1.05)
            self.assertEqual(nav.formation, expected)

    def test_reactive_delivery_after_obstacle_appears(self):
        config = dict(self.scene.config, reactive_navigation=True, proximity_guard=True,
                      independent_clocks=True, local_disturbance=0.24, obstacle_center=[0, 3.2, 1.0])
        env = Delivery(Scene(config), "control")
        env.reset(9000)
        self.assertTrue(all(nav.status == "nominal" for nav in env.navigators))
        observed = set()
        for i in range(900):
            if i == 72:
                self.assertEqual(env.phase, "transport")
                env.set_obstacles([[0, 0, 0.85]])
            _, _, info = env.step(env.zero_action)
            observed.update(nav.status for nav in env.navigators)
            if info["reason"]:
                break
        self.assertIn("clear", observed)
        self.assertIn("overflight", observed)
        self.assertEqual(info["reason"], "success")

    def test_local_guard_brakes_before_wall(self):
        boxes = [(np.array([0, -1, 0]), np.array([1, 1, 2]))]
        acceleration = np.array([[1.0, 0, 0], [0, 0, 0]])
        drone_positions = np.array([[-0.36, 0, 1], [-2, 0, 1]])
        drone_velocities = np.array([[0.7, 0, 0], [0, 0, 0]])
        guarded, walls, _, active = protect(acceleration, drone_positions, drone_velocities, boxes, 0.33, 0.52)
        self.assertAlmostEqual(walls[0], 0.36)
        self.assertTrue(active[0])
        self.assertLess(guarded[0, 0], 0)
        np.testing.assert_array_equal(guarded[1], acceleration[1])

    def test_local_guard_brakes_both_approaching_drones(self):
        positions = np.array([[-0.27, 0, 1], [0.27, 0, 1]])
        velocities = np.array([[0.4, 0, 0], [-0.4, 0, 0]])
        guarded, _, peers, active = protect(velocities, positions, velocities, [], 0.33, 0.52)
        np.testing.assert_allclose(peers, [0.54, 0.54])
        self.assertTrue(active.all())
        self.assertLess(guarded[0, 0], 0)
        self.assertGreater(guarded[1, 0], 0)

    def test_local_plans_depend_on_own_sensor_range(self):
        load = np.array([-2.4, 0, 1.05])
        destination = np.array([2.4, 0, 0.35])
        box = (np.array([-0.35, -2.2, 0]), np.array([0.35, 2.2, 1.7]))
        for position, expected in ((load, "overflight"), (np.array([-7, 0, 1]), "rerouted")):
            nav = LocalNavigator(load)
            nav.plan(position, load, destination, [box], ([-5, -4, 0], [5, 4, 4]),
                     0.66, 0.82, 1.05, 1.0)
            self.assertEqual(nav.status, expected)

    def test_new_goal_reaches_agents_after_configured_delay(self):
        goal = self.env.target.copy()
        self.env.lift_goal = goal + [0, 0, 0.1]
        self.env.step(self.env.zero_action)
        np.testing.assert_array_equal(self.env.agent_goals, np.repeat(goal[None], 5, axis=0))
        self.env.step(self.env.zero_action)
        np.testing.assert_array_equal(self.env.agent_goals[0], self.env.lift_goal)
        np.testing.assert_array_equal(self.env.agent_goals[1:], np.repeat(goal[None], 4, axis=0))

    def test_delivery_after_barrier_added_in_flight(self):
        env = self.env
        for i in range(900):
            if i == 115:
                self.assertEqual(env.phase, "transport")
                env.set_obstacles([[0, 1.65, 0.85]])
                self.assertEqual(env.route_status, "rerouted")
            _, _, info = env.step(env.zero_action)
            if info["reason"]:
                break
        self.assertEqual(info["reason"], "success")

    def test_obstacle_collision(self):
        self.relocate(np.asarray(self.scene.obstacle_center))
        _, reward, info = self.env.step(self.env.zero_action)
        self.assertEqual(info["reason"], "collision")
        self.assertLess(reward, 0)

    def test_early_b_contact(self):
        self.relocate(self.env.destination)
        _, _, info = self.env.step(self.env.zero_action)
        self.assertEqual(info["reason"], "collision")

    def test_return_to_a_after_liftoff(self):
        self.relocate(self.env.origin + [0, 0, 0.1])
        self.env.step(self.env.zero_action)
        self.assertTrue(self.env.cleared_a)
        self.relocate(self.env.origin - [0, 0, 0.003])
        _, _, info = self.env.step(self.env.zero_action)
        self.assertEqual(info["reason"], "collision")

    def test_collision_precedes_success(self):
        env = self.env
        env.phase = "land"
        self.relocate(env.destination)
        env.hold = 99
        adr = env.plant._quad_qposadr[0]
        env.data.qpos[adr:adr + 3] = self.scene.obstacle_center
        mujoco.mj_forward(env.model, env.data)
        env.plant._query_latest_state()
        _, reward, info = env.step(env.zero_action)
        self.assertEqual(info["reason"], "collision")
        self.assertLess(reward, 0)

    def test_landing_requires_hold_and_radius(self):
        env = self.env
        env.phase = "land"
        self.relocate(env.destination + [0.2, 0, 0])
        _, _, info = env.step(env.zero_action)
        self.assertEqual(info["reason"], "")
        self.assertEqual(env.hold, 0)
        self.relocate(env.destination)
        for _ in range(9):
            _, _, info = env.step(env.zero_action)
            self.assertEqual(info["reason"], "")
        for _ in range(80):
            _, _, info = env.step(env.zero_action)
            if info["reason"]:
                break
        self.assertEqual(info["reason"], "success")

    def test_timeout(self):
        env = Delivery(Scene(dict(self.scene.config, timeout=0.1)), "control")
        env.reset(42)
        env.step(env.zero_action)
        _, _, info = env.step(env.zero_action)
        self.assertEqual(info["reason"], "timeout")

    def test_cable_geometry(self):
        self.assertTrue(segment_hits_box([-2, 0, 0], [2, 0, 0], [-1] * 3, [1] * 3))
        self.assertFalse(segment_hits_box([-2, 2, 0], [2, 2, 0], [-1] * 3, [1] * 3))


if __name__ == "__main__":
    unittest.main()
