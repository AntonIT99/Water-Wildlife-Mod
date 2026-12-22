"""Writes the development-only prototype fish: a mesh body with triangle fins, cube eyes and a
high-resolution texture, in the format Blockbench's Meshy plugin exports.

It exists to prove the model pipeline. Real species are modelled in Blockbench.

    python tools/make_prototype_fish.py [--pixels 256]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parent.parent / "common/src/main/resources/assets/waterwildlife"
NAME = "prototype_fish"

# A perch of 30 cm: 4.8 units of 1/16 block. The head points to -Z, as in Blockbench.
LENGTH = 4.8
CENTRE_Y = 1.6
TAIL_START = 0.66  # share of the body where the tail bone takes over
# share of length, half height, half width
PROFILE = [(0.0, 0.10, 0.08), (0.06, 0.26, 0.17), (0.15, 0.44, 0.27), (0.28, 0.62, 0.34), (0.42, 0.66, 0.34),
           (0.54, 0.58, 0.29), (TAIL_START, 0.43, 0.21), (0.75, 0.30, 0.14), (0.82, 0.21, 0.09)]
SIDES = 8
BODY_UV = (0.0, 0.75, 0.0, 0.75)  # u0, u1, v0, v1 counted from the top of the picture


def z_at(share):
    return -LENGTH / 2 + share * LENGTH


class Mesh:
    """Collects polygons given in Blockbench space, outward faces counter-clockwise."""

    def __init__(self):
        self.positions, self.uvs, self.polys = [], [], []

    def add(self, points, uvs):
        poly = []
        for (x, y, z), (u, v) in zip(points, uvs):
            poly.append([len(self.positions), 0, len(self.uvs)])
            self.positions.append([round(-x, 4), round(y, 4), round(z, 4)])
            self.uvs.append([round(u, 5), round(1 - v, 5)])
        while len(poly) < 4:
            poly.append(poly[0])
        self.polys.append(poly)

    def json(self):
        return {"normalized_uvs": True, "positions": self.positions, "normals": [[0, 1, 0]], "uvs": self.uvs, "polys": self.polys}


def body_uv(y, z):
    u0, u1, v0, v1 = BODY_UV
    top = CENTRE_Y + 0.7
    return u0 + (z + LENGTH / 2) / LENGTH / 0.82 * (u1 - u0), v0 + (top - y) / 1.4 * (v1 - v0)


def ring(share, height, width):
    angles = np.linspace(0, 2 * np.pi, SIDES, endpoint=False) + np.pi / SIDES
    return [(width * np.cos(a), CENTRE_Y + height * np.sin(a), z_at(share)) for a in angles]


def add_body(mesh, profile, closed_front):
    rings = [ring(*section) for section in profile]
    for front, back in zip(rings, rings[1:]):
        for i in range(SIDES):
            j = (i + 1) % SIDES
            points = [front[i], front[j], back[j], back[i]]
            mesh.add(points, [body_uv(y, z) for _, y, z in points])
    caps = [(rings[0], 1), (rings[-1], -1)] if closed_front else [(rings[-1], -1)]
    for points, direction in caps:
        centre = (0.0, CENTRE_Y, points[0][2])
        for i in range(SIDES):
            triangle = [centre, points[(i + 1) % SIDES], points[i]][::direction]
            mesh.add(triangle, [body_uv(y, z) for _, y, z in triangle])


def add_fin(mesh, outline, box, spread=0.0, side=1):
    """A flat fin as a triangle fan; box is its rectangle on the texture (u0, u1, v0, v1)."""
    ys, zs = [p[0] for p in outline], [p[1] for p in outline]
    u0, u1, v0, v1 = box
    points, uvs = [], []
    for y, z in outline:
        away = (max(ys) - y) / (max(ys) - min(ys))
        points.append((side * spread * (1 + 2 * away) if spread else 0.0, CENTRE_Y + y, z))
        uvs.append((u0 + (z - min(zs)) / (max(zs) - min(zs)) * (u1 - u0), v0 + away * (v1 - v0)))
    for i in range(1, len(points) - 1):
        mesh.add([points[0], points[i], points[i + 1]], [uvs[0], uvs[i], uvs[i + 1]])


def geometry(width, height):
    body, tail = Mesh(), Mesh()
    split = next(i for i, section in enumerate(PROFILE) if section[0] == TAIL_START)
    add_body(body, PROFILE[:split + 1], True)
    add_body(tail, PROFILE[split:], False)
    add_fin(body, [(0.55, z_at(0.26)), (1.05, z_at(0.32)), (0.95, z_at(0.45)), (0.50, z_at(0.56))], (0.0, 0.36, 0.76, 0.99))
    add_fin(body, [(0.50, z_at(0.57)), (0.85, z_at(0.60)), (0.62, z_at(0.72)), (0.36, z_at(0.71))], (0.37, 0.55, 0.76, 0.99))
    add_fin(body, [(-0.45, z_at(0.58)), (-0.36, z_at(0.68)), (-0.72, z_at(0.71)), (-0.82, z_at(0.63))], (0.56, 0.74, 0.76, 0.99))
    for side in (1, -1):
        add_fin(body, [(-0.45, z_at(0.27)), (-0.52, z_at(0.33)), (-0.90, z_at(0.39)), (-0.80, z_at(0.33))], (0.56, 0.74, 0.76, 0.99), 0.12, side)
        add_fin(body, [(-0.08, z_at(0.25)), (-0.24, z_at(0.25)), (-0.42, z_at(0.37)), (-0.20, z_at(0.40))], (0.37, 0.55, 0.76, 0.99), 0.28, side)
    add_fin(tail, [(0.0, z_at(0.93)), (0.62, z_at(1.0)), (0.55, z_at(0.93)), (0.16, z_at(0.80)), (-0.16, z_at(0.80)), (-0.55, z_at(0.93)), (-0.62, z_at(1.0))],
            (0.77, 0.99, 0.01, 0.47))

    eye = {"uv": [0.80 * width, 0.55 * height], "uv_size": [0.12 * width, 0.12 * width]}
    eyes = [{"origin": [x, CENTRE_Y + 0.06, z_at(0.10)], "size": [0.05, 0.2, 0.2], "uv": {face: eye for face in ("north", "south", "east", "west", "up", "down")}}
            for x in (0.19, -0.24)]
    return {"format_version": "1.12.0", "minecraft:geometry": [{
        "description": {"identifier": f"geometry.{NAME}", "texture_width": width, "texture_height": height,
                        "visible_bounds_width": 1, "visible_bounds_height": 1, "visible_bounds_offset": [0, 0.1, 0]},
        "bones": [
            {"name": "body", "pivot": [0, CENTRE_Y, 0], "cubes": eyes, "poly_mesh": body.json()},
            {"name": "tail", "parent": "body", "pivot": [0, CENTRE_Y, round(z_at(TAIL_START), 4)], "poly_mesh": tail.json()},
        ]}]}


def animation():
    def sway(degrees):
        return {"rotation": {"0.0": [0, -degrees, 0], "0.35": [0, degrees, 0], "0.7": [0, -degrees, 0]}}
    return {"format_version": "1.8.0", "animations": {f"animation.{NAME}.swim": {
        "loop": True, "animation_length": 0.7, "bones": {"body": sway(-3), "tail": sway(18)}}}}


def texture(width, height):
    rng = np.random.default_rng(7)
    v, u = np.mgrid[0:height, 0:width]
    u, v = (u + 0.5) / width, (v + 0.5) / height
    picture = np.zeros((height, width, 4))

    # Body: olive back to pale belly, dark bars from the back down, overlapping scales.
    along, down = u / 0.75, v / 0.75
    body = (along < 1) & (down < 1)
    stops = [0.0, 0.25, 0.55, 0.8, 1.0]
    colours = np.array([[58, 66, 30], [104, 116, 48], [166, 160, 78], [222, 208, 158], [240, 232, 208]])
    base = np.stack([np.interp(down, stops, colours[:, c]) for c in range(3)], -1)
    bars = np.clip(1.6 * np.cos((along - 0.27) * 2 * np.pi / 0.115 + 1.2 * down) - 0.7, 0, 1)
    bars *= np.clip((0.78 - down) / 0.25, 0, 1) * (along > 0.24)
    base *= (1 - 0.62 * bars)[..., None]
    rows = height * 0.75 / 22
    row = np.floor(v * height / rows)
    cx = (u * width / rows + 0.5 * (row % 2)) % 1 - 0.5
    cy = (v * height / rows) % 1 - 0.5
    scales = np.clip(1.15 - 0.9 * np.hypot(cx + 0.35, cy), 0.6, 1.12)
    base *= np.where(along > 0.24, scales, 1.0)[..., None]
    gill = np.abs(np.hypot((along - 0.12) * 1.6, (down - 0.52) * 0.7) - 0.19) < 0.012
    base[gill & (along > 0.12)] *= 0.6
    picture[body, :3] = base[body]
    picture[body, 3] = 255

    # Fins: rays of colour, ragged edges cut out by alpha.
    def fin(box, colour, rays, spot=False):
        u0, u1, v0, v1 = box
        inside = (u >= u0) & (u < u1) & (v >= v0) & (v < v1)
        x, y = (u - u0) / (u1 - u0), (v - v0) / (v1 - v0)
        ray = 0.78 + 0.3 * np.cos(x * rays * 2 * np.pi) ** 2
        picture[inside, :3] = (np.array(colour) * ray[..., None])[inside]
        picture[inside, 3] = 255
        if spot:
            picture[inside & (np.hypot(x - 0.85, (y - 0.6) * 0.8) < 0.13), :3] = [28, 28, 24]
    fin((0.0, 0.365, 0.755, 1.0), [120, 122, 78], 14, True)
    fin((0.365, 0.555, 0.755, 1.0), [158, 146, 86], 9)
    fin((0.555, 0.755, 0.755, 1.0), [226, 92, 38], 8)
    fin((0.765, 1.0, 0.0, 0.48), [214, 104, 48], 9)

    # Eye: golden iris, black pupil, one highlight.
    ex, ey = (u - 0.86) / 0.06, (v * height / width - 0.55 * height / width - 0.06) / 0.06
    radius, eye = np.hypot(ex, ey), (np.abs(ex) <= 1.05) & (np.abs(ey) <= 1.05)
    picture[eye] = [70, 72, 36, 255]
    picture[eye & (radius < 0.92)] = [206, 160, 52, 255]
    picture[eye & (radius < 0.52)] = [12, 12, 14, 255]
    picture[eye & (np.hypot(ex + 0.25, ey + 0.3) < 0.16)] = [245, 245, 240, 255]

    grain = rng.normal(1.0, 0.035, (height, width, 1))
    picture[..., :3] = np.clip(picture[..., :3] * grain, 0, 255)
    return Image.fromarray(picture.astype(np.uint8), "RGBA")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", type=int, default=256, help="texture width; the height is half of it")
    pixels = parser.parse_args().pixels
    write(ASSETS / f"geo/entity/{NAME}.geo.json", geometry(pixels, pixels // 2))
    write(ASSETS / f"animations/entity/{NAME}.animation.json", animation())
    target = ASSETS / f"textures/entity/{NAME}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    texture(pixels, pixels // 2).save(target)
