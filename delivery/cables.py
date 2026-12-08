"""MuJoCo chains with contact geometry and an articulated attachment."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def add_cables(root, world, agents, links, length):
    root.remove(root.find("tendon"))
    equality = ET.SubElement(root, "equality")
    segment = length / links
    for i in range(agents):
        body = world.find(f"body[@name='quad{i}']")
        for j in range(links):
            name = f"rope_{i}_{j}"
            body = ET.SubElement(body, "body", name=name,
                                 pos=f"0 0 {-segment if j else 0}")
            ET.SubElement(body, "joint", name=name, type="ball", damping="0.000015")
            ET.SubElement(body, "geom", name=name, type="capsule", size="0.007",
                          fromto=f"0 0 0 0 0 {-segment}", mass="0.0025",
                          rgba="0.82 0.90 1 1", contype="2", conaffinity="0")
        ET.SubElement(body, "site", name=f"rope_tip_{i}", pos=f"0 0 {-segment}", size="0.001")
        ET.SubElement(equality, "connect", name=f"rope_anchor_{i}",
                      site1=f"rope_tip_{i}", site2="end2", solref="0.005 1")


class Cables:
    def __init__(self, model, data, agents, links):
        self.data = data
        self.links = links
        names = [[f"rope_{i}_{j}" for j in range(links)] for i in range(agents)]
        self.joints = [model.joint(row[0]).qposadr[0] for row in names] if links else []
        self.geom_owner = {model.geom(name).id: i for i, row in enumerate(names) for name in row}
        self.anchor_ids = [model.equality(f"rope_anchor_{i}").id for i in range(agents)] if links else []
        self.bodies = [[model.body(name).id for name in row] for row in names] if links else []

    def align(self, positions, payload):
        for adr, position in zip(self.joints, positions, strict=bool(self.links)):
            direction = payload - position
            direction /= np.linalg.norm(direction)
            # Rotation from local -Z to the initial taut cable direction.
            quat = np.array([1 - direction[2], direction[1], -direction[0], 0])
            self.data.qpos[adr:adr + 4] = quat / np.linalg.norm(quat)

    def forces(self):
        data = self.data
        rows = data.efc_type[:data.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        ids = data.efc_id[:data.nefc][rows]
        force = data.efc_force[:data.nefc][rows]
        return [float(np.linalg.norm(force[ids == i])) for i in self.anchor_ids]
