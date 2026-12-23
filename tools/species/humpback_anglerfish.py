"""Humpback anglerfish, the black seadevil (Melanocetus johnsonii): model, both textures and animations.

    python tools/species/humpback_anglerfish.py            writes the four asset files
    python tools/species/humpback_anglerfish.py --layout   writes textures that show the layout instead

A fish of 10 cm total length at real size: 16 units to the block, so 1.6 units from the chin to the edge of the
tail fin. Everything below is given in centimetres of that fish and scaled at the very end: `d` behind the chin,
`y` above the lowest point of the belly, `x` to the side.

The female follows a photograph of a living one taken from the side, compared with specimens beside a ruler and
with exact drawings: body height 57 % of the length, cleft of the mouth 33 % long and steeper than 60 degrees,
eye at 27 % and 3 % wide, dorsal fin from 60 to 81 %, tail stalk 13 %, lure 27 %. Rays: dorsal 14, anal 4, caudal 8.

The male is another animal: slender, without a lure, with huge nostrils and a small mouth with hooks at its tips. He
never grows on to a female in this genus. His shape follows Pietsch's descriptions, as there is no photograph. He
hangs on bones of his own (`body_male` and so on) with a texture of his own. His jaw belongs to his body: hers turns
about the corner of her huge mouth, far from where his is.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "humpback_anglerfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 28        # texels per centimetre of this fish
EYE_DENSITY = 44
SCALE = 0.16        # units per centimetre
LENGTH = 10.0
FLOOR = 0.05 / SCALE  # the belly is this far above the ground of the hitbox


def z(d):
    return np.asarray(d, float) - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape of the female.

# Half rings (d, y, x) of eight points: middle of the back (0), ridge of the forehead (1), level of the eye (2), cheek
# and flank (3), level of the corner of the mouth (4), side of the throat (5), edge of the belly (6), its middle (7).
# The foremost ring is the rim of the open mouth, a plane that leans only 25 degrees from the vertical; the rings
# behind it straighten up little by little.
RINGS = [
    [(1.50, 4.40, 0.00), (1.57, 4.24, 0.78), (1.88, 3.56, 1.34), (2.34, 2.56, 1.66), (2.90, 1.35, 1.80), (3.00, 0.66, 1.62), (3.10, 0.24, 0.92), (3.15, 0.09, 0.00)],
    [(1.52, 4.72, 0.00), (1.60, 4.60, 0.92), (1.98, 3.84, 1.58), (2.52, 2.76, 1.93), (3.14, 1.52, 2.02), (3.28, 0.68, 1.72), (3.34, 0.16, 0.98), (3.38, 0.03, 0.00)],
    [(2.20, 5.12, 0.00), (2.22, 5.30, 0.80), (2.60, 4.38, 1.66), (3.02, 3.06, 2.16), (3.62, 1.72, 2.16), (3.70, 0.74, 1.80), (3.72, 0.18, 1.02), (3.74, 0.00, 0.00)],
    [(3.10, 5.56, 0.00), (3.10, 5.66, 0.84), (3.36, 4.82, 1.72), (3.72, 3.36, 2.26), (4.12, 1.92, 2.14), (4.16, 0.92, 1.74), (4.16, 0.34, 0.98), (4.16, 0.14, 0.00)],
    [(4.05, 5.70, 0.00), (4.05, 5.60, 0.84), (4.20, 4.84, 1.62), (4.46, 3.52, 2.08), (4.78, 2.20, 1.94), (4.80, 1.26, 1.50), (4.78, 0.72, 0.84), (4.76, 0.54, 0.00)],
    [(5.05, 5.46, 0.00), (5.05, 5.32, 0.68), (5.12, 4.66, 1.28), (5.28, 3.56, 1.64), (5.48, 2.46, 1.52), (5.50, 1.72, 1.14), (5.50, 1.28, 0.62), (5.50, 1.14, 0.00)],
    [(6.00, 5.06, 0.00), (6.00, 4.94, 0.46), (6.02, 4.42, 0.90), (6.08, 3.54, 1.16), (6.14, 2.70, 1.06), (6.16, 2.12, 0.78), (6.16, 1.78, 0.42), (6.16, 1.66, 0.00)],
    [(6.80, 4.62, 0.00), (6.80, 4.52, 0.26), (6.80, 4.08, 0.60), (6.82, 3.40, 0.80), (6.84, 2.78, 0.72), (6.84, 2.36, 0.52), (6.84, 2.12, 0.28), (6.84, 2.04, 0.00)],
    [(7.50, 4.14, 0.00), (7.50, 4.06, 0.18), (7.50, 3.74, 0.42), (7.50, 3.24, 0.55), (7.50, 2.80, 0.50), (7.50, 2.52, 0.36), (7.50, 2.36, 0.18), (7.50, 2.30, 0.00)],
    [(8.36, 3.76, 0.00), (8.40, 3.70, 0.01), (8.46, 3.46, 0.03), (8.50, 3.10, 0.03), (8.48, 2.78, 0.03), (8.44, 2.58, 0.02), (8.38, 2.46, 0.01), (8.34, 2.42, 0.00)],
]
MOUTH_CORNER, FIRST_REAR, FIRST_TAIL = 4, 6, 8
AXIS = 3.10  # height of the tail stalk

# The lower jaw, a trough in front of the mouth, out of which the tongue bulges: ridge of the tongue (0), upper edge of the lip (1), its outer edge (2),
# side of the chin (3), its lower edge (4), middle of the chin (5). Ring 0 is the profile on the plane of symmetry, the
# last ring lies inside the throat, where it turns when the mouth opens.
JAW = [
    [(1.00, 3.62, 0.00), (0.62, 3.92, 0.00), (0.40, 3.88, 0.00), (0.08, 3.42, 0.00), (0.00, 2.86, 0.00), (0.12, 2.30, 0.00)],
    [(1.56, 3.74, 0.00), (0.78, 3.70, 0.84), (0.60, 3.64, 0.98), (0.32, 3.10, 1.08), (0.30, 2.24, 0.86), (0.46, 1.62, 0.00)],
    [(2.12, 2.98, 0.00), (1.42, 3.00, 1.42), (1.28, 2.88, 1.57), (1.02, 2.28, 1.66), (1.04, 1.38, 1.28), (1.16, 0.84, 0.00)],
    [(2.66, 1.98, 0.00), (2.16, 2.16, 1.66), (2.07, 2.02, 1.80), (1.94, 1.44, 1.84), (2.02, 0.72, 1.44), (2.18, 0.28, 0.00)],
    [(3.20, 1.30, 0.00), (2.95, 1.36, 1.66), (3.00, 1.22, 1.72), (3.24, 0.95, 1.62), (3.40, 0.50, 1.20), (3.50, 0.18, 0.00)],
]
JAW_PIVOT = (0.0, 1.30, z(2.95))

UPPER_WAY = np.array([0.0, -0.417, -0.909])    # the way the teeth of the upper jaw point (x, y, z)
LOWER_WAY = np.array([0.0, 0.70, 0.71])
UPPER_TEETH = (0.82, 0.86, 0.80, 0.58, 0.26)    # room for the teeth at each point of the rim
LOWER_TEETH = (0.94, 0.98, 0.84, 0.60, 0.22)

EYE = dict(at=(1.79, 4.02, 2.70), normal=(0.90, 0.24, -0.36), radius=0.175)
LURE = [(4.98, 1.92), (5.72, 1.42), (6.28, 0.78), (6.52, 0.16)]     # (y, d): from the forehead up and over the mouth
STALK = (0.10, 0.075, 0.06, 0.06)
BULB = [(0.0, 0.07), (0.27, 0.225), (0.46, 0.150)]          # distance from its base, radius
PECTORAL = dict(at=(1.55, 3.62, 5.05), way=(0.46, 0.24, 0.85), lobe=0.92)
JOINT = {"rear": 6.00, "tail": 7.50, "caudal_fin": 8.35}

LAYOUT = {"skin": (3, 3), "jaw": (240, 3), "caudal": (361, 3), "dorsal": (419, 3), "anal": (419, 66), "pectoral": (470, 66), "lobe": (438, 102), "eye": (470, 130),
          "upper_teeth": (242, 158), "lower_teeth": (242, 189), "inner_teeth": (242, 222), "stalk": (361, 118), "bulb": (361, 130), "glow": (393, 130), "mouth": (372, 160)}
LINING = (40, 40)   # texels of the lining of the mouth: round the mouth, and from the rim into the throat
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.25 * 2 * EYE_DENSITY)) + 2


def grid(rings):
    """Rings of (d, y, x) as an array of points (x, y, z)."""
    table = np.asarray(rings, float)
    return np.stack([table[..., 2], table[..., 1], z(table[..., 0])], axis=-1)


class Skin:
    """Half rings and where they lie on the texture. The rings lean, and the front of the head looks forward, so neither a
    side view nor an unrolled girth would do: the net of rings is laid flat like cloth, keeping every distance as well as
    it can. Points before `skip` are no skin and have no place there."""

    def __init__(self, rings, corner, skip=0, rounds=3000):
        self.rings = np.asarray(rings, float)
        p = self.rings
        n, m = p.shape[:2]
        steps = np.linalg.norm(np.diff(p, axis=1), axis=2)
        arc = np.concatenate([np.zeros((n, 1)), np.cumsum(steps, axis=1)], axis=1)
        self.girth = arc / arc[:, -1:]
        flat = np.stack([p[..., 2], arc - arc[:, m // 2:m // 2 + 1] - p[:, m // 2:m // 2 + 1, 1]], axis=-1)
        index = np.arange(n * m).reshape(n, m)
        links = np.concatenate([np.stack([a.ravel(), b.ravel()], axis=1) for a, b in (
            (index[1:], index[:-1]), (index[:, 1:], index[:, :-1]), (index[1:, 1:], index[:-1, :-1]), (index[1:, :-1], index[:-1, 1:]))])
        a, b = links.T
        rest = np.linalg.norm(p.reshape(-1, 3)[a] - p.reshape(-1, 3)[b], axis=1)
        keep = (rest > 1e-6) & (a % m >= skip) & (b % m >= skip)
        a, b, rest = a[keep], b[keep], rest[keep]
        flat = flat.reshape(-1, 2).copy()
        for _ in range(rounds):
            way = flat[a] - flat[b]
            long = np.maximum(np.linalg.norm(way, axis=1), 1e-9)
            push = 0.12 * ((rest - long) / long)[:, None] * way
            np.add.at(flat, a, push)
            np.add.at(flat, b, -push)
        flat = flat.reshape(n, m, 2) * DENSITY
        self.flat = flat - flat[:, skip:].min(axis=(0, 1)) + corner

    def attrs(self, i, k):
        x, y, at = self.rings[i, k]
        return x, y, at + LENGTH / 2, k, i, self.girth[i, k]

    def quads(self, segments, points=None):
        """(segment, first point, side, corners in space, places on the texture, attributes) of each quad between the rings
        listed in `segments`, over all points round the girth or only those named."""
        points = range(self.rings.shape[1]) if points is None else points
        for a, b in zip(segments, segments[1:]):
            for k, m in zip(points, points[1:]):
                corners = [(a, k), (b, k), (b, m), (a, m)]
                for side in (1, -1):
                    yield a, k, side, [self.rings[c] * (side, 1, 1) for c in corners], [self.flat[c] for c in corners], [self.attrs(*c) for c in corners]


def add_quad(mesh, points, uvs, inside, **more):
    """A quad is drawn as two triangles along the diagonal from its first corner: choose the one that bulges outwards."""
    p = np.asarray(points, float)
    away = np.asarray(inside, float)
    if len(p) == 4 and np.linalg.norm((p[1] + p[3]) / 2 - away) > np.linalg.norm((p[0] + p[2]) / 2 - away) + 1e-6:
        turned = [1, 2, 3, 0]
        points, uvs = [points[i] for i in turned], [uvs[i] for i in turned]
        if more.get("attrs") is not None:
            more["attrs"] = [more["attrs"][i] for i in turned]
    mesh.add(points, uvs, inside=inside, **more)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fan_rays(bases, centre, turns, reach):
    """Rays from the given bases to tips that lie round a centre at the given angles (degrees) and distances."""
    return [(b, (centre[0] + r * np.cos(np.radians(t)), centre[1] + r * np.sin(np.radians(t)))) for b, t, r in zip(bases, turns, reach)]


def fins():
    """The fins of the female in their own planes: (d, y) on the midline."""
    share = np.linspace(0, 1, 14)
    bases = np.stack([6.02 + 2.08 * share, np.interp(6.02 + 2.08 * share, [6.0, 6.8, 7.5, 8.35], [5.02, 4.58, 4.10, 3.76])], axis=1)
    turns, reach = np.interp(share, [0, 0.5, 1], [66, 50, 26]), np.interp(share, [0, 0.12, 0.35, 0.7, 1], [0.66, 0.98, 1.22, 1.18, 0.86])
    dorsal = [(b, b + r * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))])) for b, t, r in zip(bases, turns, reach)]
    share = np.linspace(0, 1, 4)
    bases = np.stack([7.28 + 0.66 * share, np.interp(7.28 + 0.66 * share, [6.84, 7.5, 8.35], [2.04, 2.30, 2.42])], axis=1)
    anal = [(b, b + r * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))])) for b, t, r in zip(bases, (-46, -36, -26, -16), (0.80, 0.98, 0.96, 0.78))]
    # Eight strong rays, tips free. The middle ones reach furthest.
    s = np.linspace(-1, 1, 8)
    caudal = fan_rays([(8.36 - 0.05 * abs(a), AXIS - 0.02 + 0.56 * a) for a in s], (7.72, AXIS), 41 * s, 2.28 - 0.10 * (1 - np.abs(s)) ** 2 - 0.04 * np.abs(s))
    share = np.linspace(0, 1, 18)
    pectoral = fan_rays([(0.0, q) for q in np.linspace(0.38, -0.38, 18)], (-0.30, 0), np.linspace(64, -66, 18),
                        np.interp(share, [0, 0.2, 0.5, 0.8, 1], [1.02, 1.30, 1.42, 1.30, 0.98]))
    return {"dorsal": Fin(dorsal, [0, 2, 6, 10, 13], pad=0.04, embed=0.22), "anal": Fin(anal[::-1], [0, 1, 3], pad=0.04, embed=0.22),
            "caudal": Fin(caudal, [0, 2, 5, 7], pad=0.05, embed=0.22), "pectoral": Fin(pectoral, [0, 5, 12, 17], pad=0.03, embed=0.10)}


def lining_uv(share, depth):
    x, y = LAYOUT["mouth"]
    return x + 1 + share * (LINING[0] - 2), y + 1 + depth * (LINING[1] - 2)


def add_lining(mesh, skin, deep=True):
    """The dark cave behind the rim of the upper jaw. From afar a plain sheet across it does."""
    rim = skin.rings[0, :MOUTH_CORNER + 1]
    share = np.linspace(0, 1, MOUTH_CORNER + 1)
    centre = np.array([0, 2.85, rim[:, 2].mean()])
    back = (rim - centre) * (0.62, 0.62, 0.5) + centre + (0, -0.15, 1.35)
    if deep:
        for k in range(MOUTH_CORNER):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (rim[k], rim[k + 1], back[k + 1], back[k])],
                         [lining_uv(share[k], 0), lining_uv(share[k + 1], 0), lining_uv(share[k + 1], 0.7), lining_uv(share[k], 0.7)],
                         outward=centre - rim[k:k + 2].mean(axis=0) * (side, 1, 1) + (0, 0, 0.2), island="mouth")
        corners = [rim[-1], back[-1], back[-1] * (-1, 1, 1), rim[-1] * (-1, 1, 1)]
        mesh.add(corners, [lining_uv(0, 0.3), lining_uv(0, 0.8), lining_uv(1, 0.8), lining_uv(1, 0.3)], outward=(0, 1, 0), island="mouth")
    sheet = back if deep else rim * (0.98, 1, 1) + (0, 0, 0.1)
    for k in range(MOUTH_CORNER):
        corners = [sheet[k], sheet[k + 1], sheet[k + 1] * (-1, 1, 1), sheet[k] * (-1, 1, 1)]
        low, high = (0.75, 0.98) if deep else (0.45, 0.6)
        mesh.add(corners, [lining_uv(0.5, low), lining_uv(0.2, high), lining_uv(0.8, high), lining_uv(0.5, low)], outward=(0, 0, -1), island="mouth")


def add_teeth(mesh, island, rim, way, room, inward=0.0, size=1.0, points=None, mirrored=False):
    """Teeth painted on a strip that stands on the rim of a jaw and follows its bow. `room` is the height of the strip."""
    rim = np.asarray(rim, float)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rim, axis=0), axis=1))])
    middle = np.array([0, rim[:, 1].mean(), rim[:, 2].mean()])
    base = rim + inward * np.array([unit((middle - p) * (1, 1, 1)) for p in rim])
    x, y = LAYOUT[island]
    points = range(len(rim)) if points is None else points
    for a, b in zip(points, points[1:]):
        for side in (1, -1):
            quad, uvs, attrs = [], [], []
            for i, height in ((a, -0.06), (b, -0.06), (b, room[b]), (a, room[a])):
                lean = np.array([-0.16 * base[i, 0] / 1.7, 0, 0]) * max(height, 0)
                quad.append((base[i] + way * height * size + lean) * (side, 1, 1))
                uvs.append((x + 1 + arc[i] * DENSITY, y + 1 + (0.06 + height) * DENSITY))
                attrs.append((arc[i], height))
            mesh.add(quad, uvs, outward=(way + np.array([0, 0, -0.4])) * (side, 1, 1) + (0, 0, -0.3), island=island, attrs=attrs, mirrored=mirrored or side < 0)


def dome(mesh, at, normal, radius, height, density, corner, sides, island="eye", inner=0.72, flat=False):
    """A low round eye on both sides of the head. `flat` leaves only one square face."""
    normal, at = unit(normal), np.asarray(at, float)
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    corner = np.asarray(corner, float)

    def point(r, angle, h):
        a, b = r * np.cos(angle), r * np.sin(angle)
        return at + a * back + b * up + h * normal, corner + density * np.array([a, -b]), (a, b)
    angles = 2 * np.pi * (np.arange(sides) + 0.5) / sides
    outer, top = [point(radius, a, -0.05) for a in angles], [point(radius * inner, a, height) for a in angles]
    if flat:
        rings = [[point(radius * 0.95, a, height) for a in np.radians([45, 135, 225, 315])]]
    else:
        rings = [[outer[i], outer[(i + 1) % sides], top[(i + 1) % sides], top[i]] for i in range(sides)]
        rings += [[top[i] for i in quad] for quad in ({4: ((0, 1, 2, 3),), 6: ((0, 1, 2, 3), (0, 3, 4, 5))}[sides])]
    for ring in rings:
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            mesh.add([p * flip for p, _, _ in ring], [uv for _, uv, _ in ring], outward=normal * flip, island=island, attrs=[a for _, _, a in ring], mirrored=side < 0 or flat)


def add_lure(stalk, glow, far=False):
    """The stalk is a tube of three sides; the bulb is six-sided and a little flat."""
    path = np.array([(0, y, z(d)) for y, d in LURE])
    x, y = LAYOUT["stalk"]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    use = [0, 1, 3] if far else range(len(path))
    if far:     # no bulb behind the light: the stalk reaches up to it
        path[-1] += unit(path[-1] - path[-2]) * BULB[1][0]

    def round_(i, j):
        way = unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)])
        lift = np.cross(way, (1.0, 0, 0))
        angle = np.radians(90 + 120 * j)
        return path[i] + STALK[i] * (1.3 if far else 1) * (np.cos(angle) * np.array([1.0, 0, 0]) + np.sin(angle) * lift)
    for a, b in zip(use, list(use)[1:]):
        for j in range(3):
            stalk.add([round_(a, j), round_(b, j), round_(b, j + 1), round_(a, j + 1)], [(x + arc[a] * DENSITY, y + 1), (x + min(arc[b], 2.45) * DENSITY, y + 1), (x + min(arc[b], 2.45) * DENSITY, y + 7), (x + arc[a] * DENSITY, y + 7)],
                      inside=(path[a] + path[b]) / 2, island="stalk", mirrored=far)
    way = unit(path[-1] - path[-2])
    lift = np.cross(way, (1.0, 0, 0))
    lift = lift if lift[1] > 0 else -lift

    def ring(i, j):
        s, r = BULB[i]
        angle = np.radians(60 * j)
        return path[-1] + way * s + r * (0.82 * np.cos(angle) * np.array([1.0, 0, 0]) + np.sin(angle) * lift)
    bx, by = LAYOUT["bulb"]
    gx, gy = LAYOUT["glow"]
    for j in range(6):
        middle = path[-1] + way * 0.2
        u = [2 + 4 * k for k in (j, j + 1)]
        if not far:
            stalk.add([ring(0, j), ring(0, j + 1), ring(1, j + 1), ring(1, j)], [(bx + u[0], by + 1), (bx + u[1], by + 1), (bx + u[1], by + 9), (bx + u[0], by + 9)], inside=middle, island="bulb")
        glow.add([ring(1, j), ring(1, j + 1), ring(2, j + 1), ring(2, j)], [(gx + u[0], gy + 1), (gx + u[1], gy + 1), (gx + u[1], gy + 7), (gx + u[0], gy + 7)], inside=middle, island="glow")
    for quad in ((0, 1, 2, 3), (0, 3, 4, 5)):
        glow.add([ring(2, j) for j in quad], [(gx + 14 + 4 * np.cos(np.radians(60 * j)), gy + 13 - 4 * np.sin(np.radians(60 * j))) for j in quad], outward=way, island="glow")


def pectoral_frame():
    way = unit(PECTORAL["way"])
    x, y, d = PECTORAL["at"]
    up = unit(np.array([-0.10, 1.0, -0.12]) - way * np.dot(way, (-0.10, 1.0, -0.12)))
    return np.array([x, y, float(z(d))]), way, up, np.cross(up, way)


def add_pectoral(mesh, fin, left, lobe=True, mirrored=False):
    """A round fan on a short fleshy arm."""
    at, way, up, out = pectoral_frame()
    out = out if out[0] > 0 else -out
    flip = np.array([-1.0 if left else 1.0, 1, 1])
    end = at + way * PECTORAL["lobe"]
    if lobe:
        near = [at + up * 0.56, at + out * 0.24, at - up * 0.60, at - out * 0.24]
        tip = [end + up * 0.40, end + out * 0.07, end - up * 0.40, end - out * 0.07]
        x, y = LAYOUT["lobe"]
        for i in range(4):
            j, above = (i + 1) % 4, i in (0, 3)
            v = (0, 14) if i in (0, 2) else (14, 28)
            points = [near[i], tip[i], tip[j], near[j]]
            uvs = [(x + 1, y + 1 + v[0]), (x + 27, y + 1 + v[0]), (x + 27, y + 1 + v[1]), (x + 1, y + 1 + v[1])]
            attrs = [(0, v[0] / 28), (1, v[0] / 28), (1, v[1] / 28), (0, v[1] / 28)]
            mesh.add([p * flip for p in points], uvs, inside=(at + way * 0.4) * flip, island="lobe", attrs=attrs, mirrored=left or i > 1)
    fin.add_to(mesh, end, way, up, DENSITY, LAYOUT["pectoral"], "pectoral", out, mirror=left, mirrored=left or mirrored)


def sleeve(mesh, skin, ring, points, reach):
    """Skin inside a joint, moving with the hind part: it fills the gap that opens when the joint bends."""
    edge = skin.rings[ring]
    centre = np.array([0, edge[:, 1].mean(), edge[:, 2].mean()])
    front = (edge - centre) * (0.98, 0.99, 1) + centre - (0, 0, reach)
    for k, m in zip(points, points[1:]):
        for side in (1, -1):
            mesh.add([p * (side, 1, 1) for p in (front[k], edge[k], edge[m], front[m])], [skin.flat[ring, k] - (reach * DENSITY, 0), skin.flat[ring, k], skin.flat[ring, m], skin.flat[ring, m] - (reach * DENSITY, 0)],
                     inside=centre, island="skin", mirrored=True)


def core(skin, a, b, points):
    """A point inside the body to look away from; at the front of the head it lies further back."""
    height = float(np.mean([(skin.rings[i, :, 1].min() + skin.rings[i, :, 1].max()) / 2 for i in (a, b)]))
    return 0.0, height, float(np.mean([p[2] for p in points])) + (0.9 if a < 2 else 0.2)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 2.9, 0))
    body = model.bone("body", "root", (0, 2.9, z(4.2)))
    rear = model.bone("rear", "body", (0, 3.35, z(JOINT["rear"])))
    tail = model.bone("tail", "rear", (0, 3.2, z(JOINT["tail"])))
    caudal = model.bone("caudal_fin", "tail", (0, AXIS, z(JOINT["caudal_fin"])))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    dorsal = model.bone("dorsal_fin_2", "rear", (0, 4.7, z(6.4)))
    anal = model.bone("anal_fin", "rear", (0, 2.2, z(7.3)))
    at = pectoral_frame()[0]
    pectorals = [model.bone(f"pectoral_{side}", "body", at * (sign, 1, 1)) for side, sign in (("left", -1), ("right", 1))]
    lure = model.bone("lure", "body", (0, LURE[0][0], z(LURE[0][1])))
    glow = model.bone("lure_glow", "lure", (0, LURE[-1][0], z(LURE[-1][1])))

    skin = Skin(grid(RINGS), LAYOUT["skin"])
    for mesh, first, last in ((body, 0, FIRST_REAR), (rear, FIRST_REAR, FIRST_TAIL), (tail, FIRST_TAIL, len(RINGS) - 1)):
        for a, k, side, points, uvs, attrs in skin.quads(range(first, last + 1)):
            add_quad(mesh, points, uvs, core(skin, a, a + 1, points), island="skin", attrs=attrs, mirrored=side < 0)
    sleeve(rear, skin, FIRST_REAR, range(8), 0.42)
    sleeve(tail, skin, FIRST_TAIL, range(8), 0.28)
    add_lining(body, skin)

    chin = Skin(grid(JAW), LAYOUT["jaw"], skip=1)
    for a, k, side, points, uvs, attrs in chin.quads(range(len(JAW))):
        if k == 0:
            depth = [0.35 + 0.08 * attr[4] for attr in attrs]
            jaw.add(points, [lining_uv(0.5 + 0.4 * (attr[3]), s) for attr, s in zip(attrs, depth)], outward=(0, 1, 0.6), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for p in points])) * 0.5 + 0.9, float(np.mean([p[2] for p in points])) + 0.8)
            add_quad(jaw, points, uvs, inside, island="jaw", attrs=attrs, mirrored=side < 0)

    upper, lower = skin.rings[0, :MOUTH_CORNER + 1] * (0.97, 1, 1), chin.rings[:, 1]
    add_teeth(body, "upper_teeth", upper, UPPER_WAY, UPPER_TEETH)
    add_teeth(jaw, "lower_teeth", lower, LOWER_WAY, LOWER_TEETH, inward=0.04)
    add_teeth(body, "inner_teeth", upper, UPPER_WAY, UPPER_TEETH, inward=0.24, size=0.75, points=(0, 1, 2, 3))
    add_teeth(jaw, "inner_teeth", lower, LOWER_WAY, UPPER_TEETH, inward=0.28, size=0.75, points=(0, 1, 2, 3), mirrored=True)

    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2
    place = np.array([EYE["at"][0], EYE["at"][1], float(z(EYE["at"][2]))])
    dome(body, place, EYE["normal"], EYE["radius"] * 1.2, 0.11, EYE_DENSITY, eye_corner, 6)
    add_lure(lure, glow)

    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, mesh in (("dorsal", dorsal), ("anal", anal), ("caudal", caudal)):
        parts[name].add_to(mesh, corner=LAYOUT[name], island=name, **midline)
    for mesh, left in zip(pectorals, (True, False)):
        add_pectoral(mesh, parts["pectoral"], left)

    # From afar: fewer rings and points of the same skin, the same teeth and fins.
    for name, rings_ in (("body", (0, 1, 3, 4, FIRST_REAR)), ("rear", (FIRST_REAR, FIRST_TAIL)), ("tail", (FIRST_TAIL, len(RINGS) - 1))):
        far = model.far[name] = Mesh()
        for a, k, side, points, uvs, _ in skin.quads(rings_, (0, 1, 3, 4, 6, 7)):
            add_quad(far, points, uvs, core(skin, a, a, points), island="skin", mirrored=True)
    add_lining(model.far["body"], skin, deep=False)
    far_jaw = model.far["jaw"] = Mesh()
    for a, k, side, points, _, _ in chin.quads((0, 1, 3, 4), (0, 1)):    # the dark tongue closes the view through the mouth
        far_jaw.add(points, [lining_uv(0.5, 0.5), lining_uv(0.6, 0.5), lining_uv(0.6, 0.7), lining_uv(0.5, 0.7)], outward=(0, 1, 0.6), island="mouth")
    for a, k, side, points, uvs, _ in chin.quads((0, 1, 3, 4), (1, 3, 5)):
        add_quad(far_jaw, points, uvs, (0, 2.2, float(np.mean([p[2] for p in points])) + 0.8), island="jaw", mirrored=True)
    add_teeth(model.far["body"], "upper_teeth", upper, UPPER_WAY, UPPER_TEETH, points=(0, 1, 2, 4), mirrored=True)
    add_teeth(far_jaw, "lower_teeth", lower, LOWER_WAY, LOWER_TEETH, inward=0.04, points=(0, 1, 2, 3), mirrored=True)
    dome(model.far["body"], place, EYE["normal"], EYE["radius"] * 1.2, 0.11, EYE_DENSITY, eye_corner, 6, flat=True)
    model.far["lure"] = Mesh()
    add_lure(model.far["lure"], Mesh(), far=True)
    for mesh, left, side in zip(pectorals, (True, False), ("left", "right")):
        add_pectoral(model.far.setdefault(f"pectoral_{side}", Mesh()), parts["pectoral"], left, lobe=False, mirrored=True)

    male_parts = build_male(model)
    finish(model)
    return model, parts, male_parts


def finish(model):
    """From centimetres to units, with the belly just above the ground."""
    def place(p):
        x, y, at = p
        return float(x) * SCALE, (float(y) + FLOOR) * SCALE, float(at) * SCALE
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    for mesh in [bone.mesh for bone in model.bones.values()] + list(model.far.values()) + list(model.male.values()):
        for face in mesh.faces:
            face.points = [place(p) for p in face.points]


# ---------------------------------------------------------------------------------------------
# Shape of the male, at the same length.

MALE_AXIS = 3.05    # he swims at the height of her middle, which is the middle of the box the game gives them both
# d, height, half width, height of the middle above the axis
MALE = [(0.22, 0.52, 0.30, -0.02), (1.00, 1.30, 0.70, 0.02), (1.85, 2.02, 0.98, 0.04), (2.95, 2.64, 1.18, 0.02), (4.30, 3.00, 1.28, 0.00),
        (6.00, 2.56, 0.98, 0.02), (7.50, 1.46, 0.50, 0.02), (8.42, 1.04, 0.035, 0.02)]
MALE_GIRTH = [(0.0, 0.50), (0.56, 0.42), (0.94, 0.14), (0.96, -0.14), (0.60, -0.41), (0.0, -0.50)]     # share of the half width and of the height
MALE_REAR, MALE_TAIL = 5, 6
MALE_EYE = dict(at=(0.93, 3.28, 1.86), normal=(0.95, 0.12, -0.30), radius=0.40)
MALE_LAYOUT = {"skin": (3, 3), "caudal": (250, 3), "dorsal": (320, 3), "anal": (320, 60), "pectoral": (400, 3), "eye": (250, 110), "teeth": (300, 110), "nostril": (340, 110)}
MALE_EYE_SIZE = int(np.ceil(MALE_EYE["radius"] * 1.12 * 2 * EYE_DENSITY)) + 2


def male_fins():
    share = np.linspace(0, 1, 14)
    bases = np.stack([6.35 + 1.65 * share, MALE_AXIS + np.interp(6.35 + 1.65 * share, [6.0, 7.5, 8.42], [1.28, 0.73, 0.52])], axis=1)
    turns, reach = np.interp(share, [0, 1], [58, 26]), np.interp(share, [0, 0.15, 0.4, 0.7, 1], [0.46, 0.74, 0.92, 0.88, 0.66])
    dorsal = [(b, b + r * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))])) for b, t, r in zip(bases, turns, reach)]
    share = np.linspace(0, 1, 4)
    bases = np.stack([7.30 + 0.62 * share, MALE_AXIS - np.interp(7.30 + 0.62 * share, [6.0, 7.5, 8.42], [1.24, 0.71, 0.50])], axis=1)
    anal = [(b, b + r * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))])) for b, t, r in zip(bases, (-50, -40, -30, -20), (0.62, 0.78, 0.78, 0.62))]
    s = np.linspace(-1, 1, 8)
    caudal = fan_rays([(8.34 - 0.04 * abs(a), MALE_AXIS + 0.02 + 0.42 * a) for a in s], (7.70, MALE_AXIS), 36 * s, 2.30 - 0.10 * (1 - np.abs(s)) ** 2 - 0.04 * np.abs(s))
    share = np.linspace(0, 1, 15)
    pectoral = fan_rays([(0.0, q) for q in np.linspace(0.30, -0.30, 15)], (-0.30, 0), np.linspace(54, -56, 15), np.interp(share, [0, 0.2, 0.5, 0.8, 1], [0.92, 1.16, 1.28, 1.16, 0.90]))
    return {"dorsal": Fin(dorsal, [0, 4, 9, 13], pad=0.04, embed=0.22), "anal": Fin(anal[::-1], [0, 3], pad=0.04, embed=0.22),
            "caudal": Fin(caudal, [0, 2, 5, 7], pad=0.05, embed=0.22), "pectoral": Fin(pectoral, [0, 7, 14], pad=0.03, embed=0.25)}


def build_male(model):
    model.male.update({name: Mesh() for name in model.bones if name != "root"})
    male = model.male
    rings_ = np.array([[(fx * w, MALE_AXIS + mid + fy * h, float(z(d))) for fx, fy in MALE_GIRTH] for d, h, w, mid in MALE])
    rings_[0, 1:5, 0] = 0.28    # the blunt end of the snout is a plain square, which one face closes
    rings_[0, [0, 5], 1] = rings_[0, [1, 4], 1]
    # the brow over the big eyes, and the snout blown up by the organs of smell
    rings_[1, 1] += (0.16, 0.02, 0)
    rings_[1, 2] += (0.06, 0.06, 0)
    rings_[2, 1] += (0.10, 0.04, 0)
    rings_[2, 2] += (-0.06, 0.05, 0)
    skin = Skin(rings_, MALE_LAYOUT["skin"])
    for name, first, last in (("body", 0, MALE_REAR), ("rear", MALE_REAR, MALE_TAIL), ("tail", MALE_TAIL, len(MALE) - 1)):
        for a, k, side, points, uvs, attrs in skin.quads(range(first, last + 1)):
            add_quad(male[name], points, uvs, (0, MALE_AXIS, float(np.mean([p[2] for p in points])) + 0.2), island="skin", attrs=attrs, mirrored=side < 0)
    sleeve(male["rear"], skin, MALE_REAR, range(6), 0.36)
    sleeve(male["tail"], skin, MALE_TAIL, range(6), 0.22)
    front = skin.rings[0]
    male["body"].add([front[1], front[4], front[4] * (-1, 1, 1), front[1] * (-1, 1, 1)], [skin.flat[0, i] + (1.0, 0) for i in (1, 4, 4, 1)],
                     outward=(0, 0, -1), island="skin", mirrored=True)
    corner = np.array(MALE_LAYOUT["eye"]) + MALE_EYE_SIZE / 2
    x, y, d = MALE_EYE["at"]
    dome(male["body"], (x, y, float(z(d))), MALE_EYE["normal"], MALE_EYE["radius"] * 1.08, 0.20, EYE_DENSITY, corner, 6, inner=0.78)
    # The denticular bones: hooks at the tips of both jaws, on a small sheet on each side of the midline.
    tx, ty = MALE_LAYOUT["teeth"]
    size = 0.60
    sheet = [(0, 0), (1, 0), (1, 1), (0, 1)]
    uvs = [(tx + 1 + s * 26, ty + 1 + t * 26) for s, t in sheet]
    for side in (1, -1):
        male["body"].add([(side * (0.08 + 0.10 * s), MALE_AXIS + 0.27 - size * t, float(z(0.0)) + size * s) for s, t in sheet], uvs, outward=(side, 0, 0), island="teeth",
                         attrs=sheet, mirrored=side < 0)
    parts = male_fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(male[bone], corner=MALE_LAYOUT[name], island=name, **midline)
    way = unit((0.62, 0.02, 0.78))
    up = np.array([0, 1.0, 0])
    for side in ("left", "right"):
        parts["pectoral"].add_to(male[f"pectoral_{side}"], (1.16, MALE_AXIS + 0.05, float(z(4.95))), way, up, DENSITY, MALE_LAYOUT["pectoral"], "pectoral", np.cross(way, up) * (1 if np.cross(way, up)[0] > 0 else -1),
                                 mirror=side == "left", mirrored=side == "left")
    return parts


# ---------------------------------------------------------------------------------------------
# Textures. Nearly black fish: the form is painted lighter than it would appear, because the flanks get the least light in
# the game, and a plain black fish would be a hole in the picture.

DEEP, DARK, SKIN, LIGHT, PALE = (20, 15, 22), (43, 32, 45), (74, 57, 76), (106, 84, 110), (144, 121, 148)
RAY, WEB, WEB_EDGE = (46, 33, 44), (140, 148, 182), (184, 196, 224)
GLASS, GUM = (232, 228, 218), (74, 44, 52)


def line(a, b, points, half, soft):
    """Strength 0..1 of a line."""
    return step(half + soft, half, paintkit.polyline_distance(a, b, points)[0])


def marbling(a, b, seed=0):
    """A fine net of paler skin, as on wrinkled velvet: strength 0..1."""
    warp = 0.7 * (noise(a * 2.4, b * 2.4, seed) - 0.5)
    fine = np.abs(noise(a * 3.6 + warp * 3, b * 6.2 + warp * 3, seed + 1) - 0.5)
    small = np.abs(noise(a * 8.0, b * 10.0, seed + 2) - 0.5)
    return 0.7 * step(0.11, 0.02, fine) + 0.4 * step(0.08, 0.01, small)


def specks(a, b, cell, seed, size, share=0.5):
    """Single pale pores, irregularly spread: strength 0..1."""
    ix, iy = np.floor(a / cell), np.floor(b / cell)
    r = [paintkit.cell_random(ix, iy, seed + i) for i in range(3)]
    away = np.maximum(np.abs(a - (ix + 0.2 + 0.6 * r[0]) * cell), np.abs(b - (iy + 0.2 + 0.6 * r[1]) * cell))
    return (away < size) * (r[2] < share)


def flat_places():
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return (xs + 0.5) / DENSITY, (ys + 0.5) / DENSITY


def paint_skin(a):
    x, y, d, k, ring, t = (a[..., i] for i in range(6))
    fx, fy = flat_places()
    colour = ramp(k + 0.7 * (noise(fx * 1.6, fy * 1.6, 3) - 0.5), [0, 1, 2, 3, 4, 5.4, 7], [DARK, LIGHT, SKIN, LIGHT, SKIN, DARK, (44, 33, 43)])
    cloud = noise(fx * 1.1 + 4, fy * 1.1, 11) * 0.6 + noise(fx * 2.6, fy * 2.6, 12) * 0.4
    colour = mix(colour, DARK, 0.55 * step(0.50, 0.68, cloud))
    colour = mix(colour, LIGHT, 0.45 * step(0.46, 0.32, cloud))
    colour = mix(colour, PALE, 0.42 * marbling(fx, fy) * np.interp(k, [0, 1, 3, 5, 7], [0.5, 1, 1, 0.7, 0.4]) * step(7.8, 6.2, d + 0 * x))

    # The head: hollow of the forehead between two ridges, brow over the eye, and the folds that run from the corner of the mouth up to the gill.
    colour = mix(colour, DEEP, 0.55 * step(0.52, 0.10, x) * step(1.7, 2.0, d) * step(3.6, 2.6, d) * (k < 1.2))
    colour = mix(colour, PALE, 0.45 * line(d, y, [(2.0, 4.72), (2.60, 4.62), (3.30, 4.98)], 0.03, 0.16) * (k > 1))
    colour = mix(colour, DEEP, 0.50 * line(d, y, [(2.15, 3.55), (2.62, 3.62), (3.10, 3.95)], 0.02, 0.16) * (k > 1))
    fold = [(3.10, 1.62), (3.72, 2.30), (3.98, 3.20), (3.86, 4.15), (3.70, 4.70)]
    colour = mix(colour, DEEP, 0.62 * line(d, y, fold, 0.02, 0.17))
    colour = mix(colour, PALE, 0.50 * line(d - 0.20, y, fold, 0.03, 0.15))
    lower = [(3.50, 1.00), (4.35, 1.75), (4.75, 2.60)]
    colour = mix(colour, DEEP, 0.45 * line(d, y, lower, 0.02, 0.16) * (k > 3))
    colour = mix(colour, PALE, 0.32 * line(d - 0.18, y + 0.05, lower, 0.02, 0.14) * (k > 3))

    # Below and behind the arm of the pectoral lies the opening of the gills, a dark slit.
    colour = mix(colour, DEEP, 0.55 * step(1.05, 0.45, np.hypot((d - 5.15) * 0.9, y - 3.45)))
    colour = mix(colour, (10, 8, 12), 0.90 * line(d, y, [(5.06, 3.06), (5.22, 2.80), (5.44, 2.68)], 0.025, 0.09) * (k > 2))
    colour = mix(colour, PALE, 0.40 * line(d, y, [(4.94, 2.94), (5.14, 2.62), (5.52, 2.47)], 0.03, 0.08) * (k > 2))

    # Lip of the upper jaw: a paler roll, darker behind it and inside.
    lip = (k <= MOUTH_CORNER + 0.5)
    colour = mix(colour, (108, 84, 100), 0.80 * lip * step(0.85, 0.55, ring) * step(4.5, 3.9, k))
    colour = mix(colour, DEEP, 0.55 * lip * step(0.72, 0.95, ring) * step(1.35, 1.05, ring) * step(4.5, 3.9, k))
    colour = mix(colour, GUM, 0.7 * lip * step(0.22, 0.05, ring))

    # Pores of the lateral line: rows of small pale dots over the head and along the flank.
    for row, gap in (([(1.75, 4.35), (2.10, 3.45), (2.75, 2.30), (3.40, 1.50)], 0.17), ([(2.95, 4.42), (3.45, 4.30), (4.30, 4.62), (5.40, 4.20), (6.60, 3.75), (8.0, 3.25)], 0.055),
                     ([(2.6, 3.2), (3.3, 2.75), (3.75, 1.9)], 0.13)):
        far, where = paintkit.polyline_distance(d, y, row)
        colour = mix(colour, (176, 160, 176), 0.75 * (far < 0.032) * (np.abs((where / gap) % 1 - 0.5) < 0.12 / 1.4) * (k > 1))
    colour = mix(colour, (150, 134, 152), 0.60 * specks(fx, fy, 0.62, 31, 0.021, 0.36) * step(5.6, 4.4, d))

    # nostril, on a small pale wart before the eye
    colour = mix(colour, (142, 120, 138), 0.85 * step(0.13, 0.08, np.hypot(d - 2.02, y - 4.20)) * (k > 1))
    colour = mix(colour, DEEP, 0.9 * (np.hypot(d - 2.02, y - 4.20) < 0.045) * (k > 1))
    colour = mix(colour, DEEP, 0.45 * step(0.42, 0.22, np.hypot(d - EYE["at"][2], y - EYE["at"][1])) * (k > 1))

    # Tail stalk: darker towards the fin, streaked by the muscles that move the rays.
    streak = np.abs(noise(fx * 1.2, fy * 7.0, 41) - 0.5)
    colour = mix(colour, DARK, 0.45 * step(6.4, 8.2, d))
    colour = mix(colour, LIGHT, 0.40 * step(0.12, 0.03, streak) * step(6.0, 7.0, d))
    return colour


def paint_jaw(a):
    x, y, d, k, ring, t = (a[..., i] for i in range(6))
    fx, fy = flat_places()
    colour = ramp(k + 0.4 * (noise(fx * 1.6, fy * 1.6, 5) - 0.5), [1, 1.5, 2.0, 2.4, 3.0, 4.0, 5.0], [GUM, (108, 84, 100), (104, 80, 98), DARK, (106, 84, 104), (74, 57, 73), DARK])
    colour = mix(colour, PALE, 0.42 * marbling(fx, fy, 60) * step(2.2, 2.7, k))
    cloud = noise(fx * 1.5, fy * 1.5, 15)
    colour = mix(colour, DARK, 0.45 * step(0.55, 0.75, cloud) * step(2.0, 2.6, k))
    colour = mix(colour, (150, 134, 152), 0.60 * specks(fx, fy, 0.40, 33, 0.021, 0.40) * (k > 2.4))
    colour = mix(colour, (150, 130, 158), 0.40 * step(1.9, 0.4, ring) * step(2.3, 3.0, k) * step(5.4, 4.0, k))  # the chin is the palest part
    return mix(colour, DARK, 0.5 * step(2.7, 3.4, ring))


def paint_teeth(arc, height, seed, gap, room):
    """Slender spikes of unequal length, a little curved, glassy and paler towards the tip."""
    colour, alpha = np.zeros(arc.shape + (3,)), np.zeros(arc.shape, bool)
    at, index = 0.21, 0
    end = arc.max() - 0.05 if arc.size else 0
    while at < end:
        r = [float(paintkit.cell_random(index, 0, seed + i)) for i in range(4)]
        room_here = float(np.interp(at, *room))
        long = room_here * ((0.80 + 0.18 * r[0]) if r[1] > 0.52 or index == 0 else (0.34 + 0.28 * r[0]))
        half = 0.040 + 0.075 * long
        share = np.clip(height / long, 0, 1)
        middle = at + (r[2] - 0.45) * 0.22 * long * share ** 1.8
        off = arc - middle
        inside = (np.abs(off) <= np.maximum(half * (1 - share ** 1.6), 0.018)) & (height < long)
        tone = ramp(share, [0, 0.22, 0.7, 1], [(120, 96, 100), (196, 188, 186), GLASS, (246, 250, 252)])
        tone = mix(tone, (150, 146, 160), 0.55 * (off > 0.30 * half) * step(0.95, 0.5, share))
        fresh = inside & ~alpha
        colour[fresh] = tone[fresh]
        alpha |= inside
        at += gap * (0.75 + 0.6 * r[3]) * (0.6 + 0.4 * room_here / max(room[1]))
        index += 1
    gum = height < 0.035
    colour[gum & ~alpha] = GUM
    return colour, alpha | gum


def paint_eye(a):
    """A tiny eye, pale blue-white, with a dark pupil under a milky lens and a rim of clear skin."""
    p, q = a[..., 0] / EYE["radius"], a[..., 1] / EYE["radius"]
    r = np.hypot(p, q)
    colour = ramp(r, [0, 0.30, 0.44, 0.52, 0.80, 0.95, 1.1], [(60, 78, 116), (44, 56, 88), (52, 64, 96), (176, 196, 226), (150, 168, 204), (92, 92, 122), DEEP])
    colour = np.where((np.maximum(np.abs(p + 0.22), np.abs(q - 0.26)) < 0.16)[..., None], (240, 248, 255), colour)
    return colour, r <= 1.19


def outline(p, q, fin):
    """Whether points lie inside the fan of a fin: its rays cross when drawn out beyond it."""
    edge = np.concatenate([fin.inner, fin.outer[fin.columns][::-1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(edge, np.roll(edge, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_fin(p, q, fin, thick, notch, skin=0.30, look=(RAY, WEB, WEB_EDGE, SKIN), seed=80):
    """Strong dark rays that stand free at their tips, with thin clear skin between them, notched at the edge."""
    ray, web, edge, flesh = look
    m = paintkit.FinMap(p, q, fin.rays)
    colour = ramp(m.along, [0.0, 0.45, 1.0], [mix(np.array(web, float), flesh, 0.5), web, edge])
    colour *= (1 + 0.22 * (noise(m.position * 23, m.along * 5, seed) - 0.5))[..., None]
    colour = mix(colour, np.array(web, float) * 0.80, 0.5 * step(0.28, 0.08, np.minimum(m.across, 1 - m.across)) * step(1.0, 0.3, m.along))
    width = np.interp(m.along, [0, 0.6, 1.0], [thick * 1.25, thick, thick * 0.62])
    on_ray = m.ray < width
    colour = np.where(on_ray[..., None], ramp(m.along, [0, 0.6, 1], [np.array(ray) * 1.0, ray, np.array(ray) * 1.45]), colour)
    colour = np.where((on_ray & (m.ray < width * 0.4))[..., None], np.array(ray) * 1.5, colour)
    colour = mix(colour, flesh, step(skin, skin * 0.45, m.along))
    limit = 1.0 - notch * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.7
    return colour, ((m.inside & (m.along <= limit)) | (on_ray & (m.along < 1.02) & (m.ray < width))) & outline(p, q, fin)


def stamp(colour, alpha, faces, name, painter, bleed=0):
    mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
    result = painter(attrs)
    tone, solid = result if isinstance(result, tuple) else (result, mask)
    if bleed:
        layer = np.zeros_like(colour)
        layer[mask] = tone[mask]
        tone, wide = paintkit.bleed(layer, mask, bleed)
        fresh = wide & ~alpha
        colour[fresh | mask], alpha[fresh | mask] = tone[fresh | mask], True
    else:
        colour[mask], alpha[mask] = tone[mask], solid[mask]


def stamp_fin(colour, alpha, faces, name, fin, **more):
    def painter(attrs):
        tone, solid = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
        mask = paintkit.bake(faces, name, WIDTH, HEIGHT)[0]
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        tone[box], solid[box] = paint_fin(attrs[box][..., 0], attrs[box][..., 1], fin, **more)
        return tone, solid
    stamp(colour, alpha, faces, name, painter)


def paint_female(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    stamp(colour, alpha, faces, "skin", paint_skin, bleed=3)
    stamp(colour, alpha, faces, "jaw", paint_jaw, bleed=3)

    def lobe(a):
        along, v = a[..., 0], a[..., 1]
        fx, fy = flat_places()
        tone = ramp(v, [0, 0.25, 0.5, 0.75, 1], [SKIN, LIGHT, (100, 79, 100), LIGHT, SKIN])
        tone = mix(tone, PALE, 0.4 * marbling(fx, fy, 70))
        return mix(tone, DARK, 0.6 * step(0.35, 0.0, along))
    stamp(colour, alpha, faces, "lobe", lobe, bleed=1)

    def rim_of(points):
        return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    upper = rim_of(grid(RINGS)[0, :MOUTH_CORNER + 1] * (0.97, 1, 1))
    lower = rim_of(grid(JAW)[:, 1])
    for island, arc, room, seed, gap in (("upper_teeth", upper, UPPER_TEETH, 200, 0.37), ("lower_teeth", lower, LOWER_TEETH, 300, 0.40), ("inner_teeth", upper, UPPER_TEETH, 400, 0.44)):
        stamp(colour, alpha, faces, island, lambda a: paint_teeth(a[..., 0], a[..., 1], seed, gap, (arc, room)))

    x, y = LAYOUT["mouth"]
    v, u = np.mgrid[0:LINING[1], 0:LINING[0]] / (LINING[0] - 1)
    inside = ramp(v + 0.12 * (noise(u * 7, v * 5, 90) - 0.5), [0, 0.12, 0.4, 1], [(84, 50, 58), (52, 32, 40), (28, 18, 25), (12, 9, 13)])
    colour[y:y + LINING[1], x:x + LINING[0]], alpha[y:y + LINING[1], x:x + LINING[0]] = inside, True

    stamp(colour, alpha, faces, "eye", paint_eye)
    x, y = LAYOUT["stalk"]
    along, across = np.meshgrid(np.linspace(0, 1, 72), np.linspace(0, 1, 8))
    tone = ramp(along, [0, 0.12, 0.5, 1], [LIGHT, (140, 108, 122), (182, 146, 154), (150, 114, 130)])
    tone *= (1 + 0.16 * (noise(along * 22, across * 2, 91) - 0.5))[..., None]
    colour[y:y + 8, x:x + 72], alpha[y:y + 8, x:x + 72] = tone, True
    x, y = LAYOUT["bulb"]
    along = np.repeat(np.linspace(0, 1, 11)[:, None], 28, axis=1)
    tone = ramp(along, [0, 0.35, 0.8, 1], [(104, 78, 96), (70, 50, 70), (58, 48, 74), (84, 104, 136)])
    colour[y:y + 11, x:x + 28], alpha[y:y + 11, x:x + 28] = tone, True
    x, y = LAYOUT["glow"]
    py, px = np.mgrid[0:20, 0:28]
    side = ramp(py, [0, 2, 4.5, 8], [(62, 138, 158), (96, 190, 208), (170, 230, 246), (214, 246, 255)])
    cap = ramp(np.hypot(px + 0.5 - 14, py + 0.5 - 13), [0, 1.6, 4], [(255, 255, 255), (240, 252, 255), (206, 242, 255)])
    colour[y:y + 20, x:x + 28], alpha[y:y + 20, x:x + 28] = np.where((py < 8)[..., None], side, cap), True

    for name, thick, notch in (("dorsal", 0.034, 0.22), ("anal", 0.038, 0.32), ("caudal", 0.056, 0.24), ("pectoral", 0.028, 0.10)):
        look = (RAY, WEB, WEB_EDGE, SKIN) if name != "pectoral" else ((40, 29, 39), (82, 68, 86), (124, 116, 138), LIGHT)
        stamp_fin(colour, alpha, faces, name, parts[name], thick=thick, notch=notch, look=look, skin=0.24)
    return colour, alpha


# --- the male

M_DARK, M_SKIN, M_LIGHT, M_PALE = (32, 24, 24), (68, 52, 48), (100, 79, 71), (146, 120, 105)
NOSTRIL = (0.98, 3.36)


def paint_male_skin(a):
    x, y, d, k, ring, t = (a[..., i] for i in range(6))
    fx, fy = flat_places()
    colour = ramp(k + 0.6 * (noise(fx * 1.5, fy * 1.5, 3) - 0.5), [0, 1, 2, 3, 4, 5], [M_DARK, M_LIGHT, (88, 69, 62), M_LIGHT, (82, 64, 58), M_DARK])
    cloud = noise(fx * 1.4 + 4, fy * 1.4, 13)
    colour = mix(colour, M_DARK, 0.45 * step(0.52, 0.74, cloud))
    # muscle segments shine through the thin skin of the hind body
    bend = d + 0.55 * np.abs(y - MALE_AXIS)
    colour = mix(colour, M_PALE, 0.22 * step(0.10, 0.03, np.abs((bend / 0.42) % 1 - 0.5)) * step(3.4, 4.6, d) * step(8.2, 7.4, d) * step(0.4, 1.0, k) * step(4.6, 3.8, k))
    colour = mix(colour, M_DARK, 0.45 * line(d, y, [(3.4, MALE_AXIS + 0.12), (8.2, MALE_AXIS + 0.02)], 0.02, 0.05))
    # paler and thinner at the snout
    colour = mix(colour, M_PALE, 0.62 * step(1.9, 0.6, d))
    colour = mix(colour, M_PALE, 0.40 * step(0.13, 0.03, np.abs(np.hypot(d - MALE_EYE["at"][2], y - MALE_EYE["at"][1]) - 0.55)) * (k > 0.8) * (k < 4))
    # the great nostril: two openings with a pale bridge, in a swollen pale rim
    nx, ny = (d - NOSTRIL[0]) / 0.33, (y - NOSTRIL[1]) / 0.27
    r = np.hypot(nx, ny)
    on = (k > 0.7) & (k < 3.2)
    colour = mix(colour, (176, 148, 128), 0.90 * on * step(1.35, 1.05, r))
    colour = mix(colour, (20, 13, 15), 1.0 * on * (r < 0.92) * (np.abs(nx + 0.34 - 0.10 * ny) > 0.13))
    # small mouth: a line from the tip to below the nostril
    cleft = [(0.2, MALE_AXIS - 0.03), (0.80, MALE_AXIS - 0.16), (1.36, MALE_AXIS - 0.44)]
    colour = mix(colour, (170, 140, 122), 0.55 * line(d, y, [(p, q + 0.09) for p, q in cleft], 0.03, 0.05) * (k > 1.5))
    colour = mix(colour, (16, 10, 12), 0.95 * line(d, y, cleft, 0.030, 0.03) * (k > 1.5))
    # opening of the gills, under the pectoral
    colour = mix(colour, M_DARK, 0.7 * line(d, y, [(4.55, 3.75), (4.70, 3.1), (5.05, 2.55)], 0.03, 0.14))
    colour = mix(colour, (14, 10, 12), 0.9 * line(d, y, [(4.80, 2.70), (5.15, 2.42)], 0.045, 0.04))
    colour = mix(colour, M_PALE, 0.4 * line(d, y, [(4.36, 3.75), (4.50, 3.0), (4.86, 2.45)], 0.03, 0.10))
    return mix(colour, (190, 170, 158), 0.5 * specks(fx, fy, 0.62, 35, 0.021, 0.35))


def paint_male_eye(a):
    """Large and bowl-shaped: a wide pupil in a narrow silvery iris."""
    p, q = a[..., 0] / MALE_EYE["radius"], a[..., 1] / MALE_EYE["radius"]
    r = np.hypot(p, q)
    colour = ramp(r, [0, 0.52, 0.54, 0.62, 0.70, 0.78, 1.1], [(26, 34, 54), (14, 17, 28), (150, 164, 184), (112, 122, 142), (62, 58, 66), (44, 36, 40), M_SKIN])
    colour = mix(colour, (70, 92, 132), 0.65 * (r < 0.52) * step(0.0, -0.42, q))
    colour = np.where((np.maximum(np.abs(p + 0.20), np.abs(q - 0.22)) < 0.10)[..., None], (236, 244, 252), colour)
    return colour, r <= 1.07


def paint_male_teeth(a):
    """Hooks on the denticular bones at the tips of both jaws: two rows above, two below, curved back into the mouth."""
    s, t = a[..., 0], a[..., 1]
    colour, alpha = np.zeros(s.shape + (3,)), np.zeros(s.shape, bool)
    bone = np.minimum(paintkit.polyline_distance(s, t, [(0.55, 0.18), (0.24, 0.26)])[0], paintkit.polyline_distance(s, t, [(0.55, 0.84), (0.26, 0.76)])[0])
    colour[bone < 0.07], alpha[bone < 0.07] = (150, 122, 108), True
    for path in ([(0.24, 0.27), (0.08, 0.32), (0.10, 0.50)], [(0.38, 0.27), (0.25, 0.36), (0.27, 0.50)],
                 [(0.28, 0.75), (0.13, 0.70), (0.18, 0.56)], [(0.42, 0.76), (0.34, 0.68), (0.36, 0.57)]):
        far, where = paintkit.polyline_distance(s, t, path)
        hook = far < np.interp(where, [0, 1], [0.055, 0.030])
        colour[hook], alpha[hook] = ramp(where, [0, 1], [(190, 172, 160), (244, 240, 230)])[hook], True
    return colour, alpha


def paint_male(model, parts):
    faces = [face for mesh in model.male.values() for face in mesh.faces]
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    stamp(colour, alpha, faces, "skin", paint_male_skin, bleed=3)
    stamp(colour, alpha, faces, "eye", paint_male_eye)
    stamp(colour, alpha, faces, "teeth", paint_male_teeth)
    look = ((54, 40, 38), (104, 96, 104), (140, 138, 150), M_SKIN)
    for name, thick, notch in (("dorsal", 0.036, 0.24), ("anal", 0.040, 0.30), ("caudal", 0.052, 0.24), ("pectoral", 0.028, 0.12)):
        stamp_fin(colour, alpha, faces, name, parts[name], thick=thick, notch=notch, look=look, skin=0.16)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hanging in the water for minutes: hardly anything moves but the pectorals and the lure, which jerks once.
    idle = animkit.Clip(5.0, 100)
    idle.rotate("body", lambda phase: (1.2 * sine(phase, 1), 0, 1.0 * sine(phase, 1, 90)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 40), 0))
    idle.rotate("jaw", lambda phase: (1.5 + 1.5 * sine(phase, 2), 0, 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 50)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * 13 * sine(phase, 3, l), s * 6 * sine(phase, 3, l + 90)))
    animkit.yaw_wave(idle, [("rear", 1.2, 0), ("tail", 2.2, 50), ("caudal_fin", 3.5, 100)])

    def twitch(phase, at, cycles, width):
        near = np.clip(1 - np.abs(phase - at) / width, 0, 1)
        return near * np.sin(2 * np.pi * cycles * (phase - at) / (2 * width))
    idle.rotate("lure", lambda phase: (5 * sine(phase, 1, 60) + 12 * twitch(phase, 0.62, 3, 0.07), 0, 6 * sine(phase, 2, 20)))
    idle.rotate("lure_glow", lambda phase: (5 * sine(phase, 1, 120) + 14 * twitch(phase, 0.63, 3, 0.07), 0, 0))
    clips["idle"] = idle

    # A lump that is rowed along by its tail, one slow beat a second.
    swim = animkit.Clip(1.0, 24)
    swim.rotate("body", lambda phase: (0, -1.8 * sine(phase), 0.8 * sine(phase, 1, 60)))
    animkit.yaw_wave(swim, [("rear", 7.0, 25), ("tail", 11.0, 70), ("caudal_fin", 17.0, 125)])
    swim.rotate("dorsal_fin_2", lambda phase: (0, 0, 4 * sine(phase, 1, 100)))
    swim.rotate("anal_fin", lambda phase: (0, 0, -5 * sine(phase, 1, 110)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 10 * sine(phase, 1, l)), s * 4 * sine(phase, 1, l + 90)))
    swim.rotate("lure", lambda phase: (-6 + 2.5 * sine(phase, 1, 60), 0, 4 * sine(phase, 1, 90)))
    clips["swim"] = swim

    # As fast as so round a fish can: four strong beats a second, pectorals laid back, the lure streaming over the forehead.
    dart = animkit.Clip(0.25, 12)
    dart.rotate("body", lambda phase: (0, -4.0 * sine(phase), 1.5 * sine(phase, 1, 60)))
    animkit.yaw_wave(dart, [("rear", 13.0, 25), ("tail", 17.0, 70), ("caudal_fin", 20.0, 125)])
    dart.rotate("dorsal_fin_2", lambda phase: (0, 0, 5 * sine(phase, 1, 100)))
    dart.hold("dorsal_fin_2", "scale", (1, 0.82, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
    dart.rotate("lure", lambda phase: (-34 + 3 * sine(phase), 0, 3 * sine(phase, 1, 90)))
    clips["dart"] = dart

    # Out of the water, on its left side: a heavy lump whose tail slaps three times, then it lies gasping.
    flop = animkit.Clip(2.0, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.45) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.145 + 0.05 * max(0.0, -curl(phase)) + 0.02 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 3), ("rear", -11), ("tail", -16), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -30, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 16 - 14 * max(0.0, curl(phase)), 0))
    flop.rotate("lure", lambda phase: (0, 0, 10 + 6 * curl(phase)))
    clips["flop"] = flop

    # The cave of a mouth, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (46, 0, 0))
    clips["gape"] = gape
    return clips


def layout_picture(faces):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    squares = 0.7 + 0.3 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * squares[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces):
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, female_fins, his_fins = build()
    his_faces = [face for mesh in fish.male.values() for face in mesh.faces]
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, male {len(his_faces)}")
    if args.layout:
        for group in (fish.faces(), his_faces):
            for island in sorted({face.island for face in group}):
                corners = np.concatenate([face.uvs for face in group if face.island == island])
                print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish.faces())
        check_layout(his_faces)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    pictures = [layout_picture(fish.faces()), layout_picture(his_faces)] if args.layout else [paint_female(fish, female_fins), paint_male(fish, his_fins)]
    for file, picture in zip((NAME, f"{NAME}_male"), pictures):
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *picture)
