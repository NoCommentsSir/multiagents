"""MJCF visual details with zero mass and no collision participation."""

import xml.etree.ElementTree as ET

PALETTE = ("0.10 0.77 1", "0.26 0.95 0.68", "0.98 0.61 0.20", "0.77 0.50 1", "0.98 0.38 0.53")


def cosmetic(body, kind, pos, size, rgba, **attributes):
    ET.SubElement(body, "geom", type=kind, pos=pos, size=size, rgba=rgba, mass="0",
                  contype="0", conaffinity="0", **attributes)


def style_arena(path):
    tree = ET.parse(path)
    root = tree.getroot()
    root.find("visual/rgba").set("haze", "0.12 0.18 0.26 1")
    root.find("visual/map").set("haze", "0.24")
    sky = root.find("asset/texture[@type='skybox']")
    sky.attrib.update(builtin="gradient", rgb1="0.13 0.22 0.33", rgb2="0.02 0.04 0.08")
    ground = root.find("asset/texture[@name='texplane']")
    ground.attrib.update(rgb1="0.10 0.15 0.21", rgb2="0.13 0.19 0.26", markrgb="0.26 0.34 0.42")
    arena = root.find("worldbody")
    for light in arena.findall("light"):
        light.set("diffuse", "0.20 0.25 0.32")
    tree.write(path)


def decorate(root, world, agents, scene):
    assets = root.find("asset")
    if assets is None:
        assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "material", name="delivery_emissive", emission="0.6",
                  shininess="0.75", specular="0.65")
    ET.SubElement(world, "light", pos="-2 -3 5", dir="0.3 0.4 -1", diffuse="0.65 0.72 0.82",
                  directional="true", castshadow="true")
    ET.SubElement(world, "light", pos="3 4 4", dir="-0.5 -0.5 -1", diffuse="0.4 0.35 0.29",
                  directional="true", castshadow="false")
    for i in range(agents):
        body = world.find(f"body[@name='quad{i}']")
        color = PALETTE[i % len(PALETTE)]
        for geom in body.findall("geom"):
            geom.set("rgba", "0.06 0.09 0.13 1")
            if "_prop_" not in geom.get("name", ""):
                continue
            geom.set("rgba", color + " 0.22")
            x, y, _ = geom.get("pos").split()
            cosmetic(body, "cylinder", f"{x} {y} 0.015", "0.027 0.015", "0.09 0.13 0.18 1")
            cosmetic(body, "cylinder", f"{x} {y} 0.032", "0.017 0.006", color + " 1",
                     material="delivery_emissive")
            cosmetic(body, "box", f"{x} {y} 0.026", "0.080 0.009 0.002", "0.30 0.38 0.45 0.75")
        cosmetic(body, "ellipsoid", "0 0 0.022", "0.099 0.061 0.031", "0.12 0.19 0.25 1")
        cosmetic(body, "box", "0.025 0 0.047", "0.043 0.016 0.005", color + " 1",
                 material="delivery_emissive")
    payload = world.find("body[@name='pyld']")
    payload.find("geom").set("rgba", "0.17 0.26 0.30 1")
    cosmetic(payload, "box", "0 0 0", "0.047 0.047 0.047", "0.95 0.56 0.12 1")
    cosmetic(payload, "box", "0 0 0.048", "0.038 0.009 0.002", "0.12 0.16 0.19 1")
    for tendon in root.findall("tendon/spatial"):
        tendon.set("rgba", "0.78 0.87 0.98 1")
        tendon.set("width", "0.006")
    for point, tint in ((scene.a, "0.10 0.70 1 1"), (scene.b, "0.18 1 0.65 1")):
        x, y, z = point
        edge = scene.support_half_width * 0.82
        for side in (-1, 1):
            cosmetic(world, "box", f"{x + side * edge} {y} {z + 0.003}",
                     f"0.013 {edge} 0.003", tint, material="delivery_emissive")
            cosmetic(world, "box", f"{x} {y + side * edge} {z + 0.003}",
                     f"{edge} 0.013 0.003", tint, material="delivery_emissive")
        for side in (-1, 1):
            cosmetic(world, "box", f"{x + side * 0.055} {y} {z + 0.004}",
                     "0.009 0.083 0.003", tint)
        cosmetic(world, "box", f"{x} {y} {z + 0.004}", "0.055 0.009 0.003", tint)
