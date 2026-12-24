"""Giant oarfish (Regalecus glesne): model, texture and animations.

    python tools/species/giant_oarfish.py            writes the three asset files
    python tools/species/giant_oarfish.py --layout   writes a texture that shows the layout instead

An animal of 300 cm total length at real size: 16 units to the block, so 48 units from the snout to the tips of the
last rays of the tail. Lengths below are `d`, units behind the snout; heights are `v`, units above the axis, which runs
through the middle of the trunk. The proportions are measured on a living animal photographed from the side: head 1.3
times as long as the body is deep, eye a third of that depth, the crest standing on the corner between the steep, hollow
forehead and the back, the belly fins about a head's length and a quarter behind the snout. The body is 1/16 of the length
deep and 0.29 times as wide as deep.

The oarfish holds its body stiff and is pushed along by waves in the dorsal fin, so that fin is cut into fourteen
pieces, two on each part of the body, which tilt one after another.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "giant_oarfish"
WIDTH, HEIGHT = 512, 512
LENGTH = 48.0
DENSITY = 27        # texels per unit on the trunk and the fins: a texel is 2.3 mm of fish
HEAD_DENSITY = 40
EYE_DENSITY = 46


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def path(angle, length, count=61):
    """A curve in the plane of symmetry: `angle(share)` is its rise above the horizontal in degrees. Returns the
    distances along it, the points as (back, up) and the rise at each."""
    s = np.linspace(0, length, count)
    rise = np.radians(angle(s / length))
    steps = np.stack([np.cos(rise), np.sin(rise)], axis=1)
    points = np.concatenate([[[0.0, 0.0]], np.cumsum((steps[1:] + steps[:-1]) / 2 * np.diff(s)[:, None], axis=0)])
    return s, points, rise


# ---------------------------------------------------------------------------------------------
# Shape.

BONES = ("body", "trunk", "trunk_2", "trunk_3", "rear", "rear_2", "tail", "caudal_fin")
JOINTS = (8.5, 15.0, 21.5, 28.0, 34.0, 40.0, 46.5)
BODY_END = 47.0

# The belly fins, the "oars": one ray each, 18 % of the length.
OAR = dict(d=5.0, x=0.13, length=8.6, out=0.17, half=0.30)
OAR_PATH = path(lambda s: -np.interp(s, [0, 0.25, 0.6, 1.0], [52, 32, 19, 6]), OAR["length"])
AXIS = 1.42 - OAR_PATH[1][:, 1].min() + 0.29     # the tips of the oars hang down to 0

# Back, belly and half width by the distance from the snout.
BACK = [(0.0, -0.26), (0.25, 0.10), (0.55, 0.42), (0.85, 0.88), (1.08, 1.42), (1.45, 1.49), (2.4, 1.50), (8.5, 1.50), (15.0, 1.44), (21.5, 1.32),
        (28.0, 1.14), (34.0, 0.92), (40.0, 0.66), (46.0, 0.32), (BODY_END, 0.12)]
BELLY = [(0.0, -0.98), (0.25, -1.32), (0.55, -1.44), (0.85, -1.47), (1.45, -1.49), (5.0, -1.50), (8.5, -1.50), (15.0, -1.43), (21.5, -1.29),
         (28.0, -1.10), (34.0, -0.88), (40.0, -0.63), (46.0, -0.30), (BODY_END, -0.12)]
HALF = [(0.0, 0.14), (0.25, 0.23), (0.55, 0.30), (0.85, 0.35), (1.08, 0.385), (1.45, 0.41), (2.3, 0.455), (3.1, 0.49), (3.80, 0.50), (3.92, 0.40),
        (5.0, 0.43), (11.0, 0.43), (21.5, 0.375), (28.0, 0.32), (34.0, 0.255), (40.0, 0.18), (46.0, 0.085), (BODY_END, 0.0)]
STATIONS = (0.0, 0.25, 0.55, 0.85, 1.08, 1.45, 2.3, 3.1, 3.80, 3.92, 5.0, 8.5, 11.75, 15.0, 18.25, 21.5, 24.75, 28.0, 31.0, 34.0, 37.0, 40.0, 43.25, 46.5, BODY_END)
GILL = STATIONS.index(3.80)

# A half ring: how far down each point lies and how far out. The sides are flat, the belly runs into an edge.
DOWN = np.array([0.0, 0.045, 0.23, 0.47, 0.72, 0.92, 1.0])
OUT = np.array([0.0, 0.50, 0.92, 1.0, 0.82, 0.42, 0.0])
ANCHOR = 3
# The rear edge of the gill cover is round: how far each point of that ring lies behind the station.
GILL_EDGE = np.array([-0.75, -0.62, -0.12, 0.20, 0.12, -0.35, -0.60])


def curve(table, d):
    return np.interp(d, *np.array(table).T)


def section(d):
    top, bottom = curve(BACK, d), curve(BELLY, d)
    share = np.interp(d, [2.3, 3.80, 3.92, 5.0], [0, 1, 1, 0])
    return np.stack([OUT * curve(HALF, d), AXIS + top + DOWN * (bottom - top), z(d) + share * GILL_EDGE], axis=1)


RINGS = [section(d) for d in STATIONS]
FIRST = [STATIONS.index(joint) for joint in JOINTS]

# Where each part lies on the texture: its top left corner.
LAYOUT = {"head": (3, 3), "eye": (180, 3), "pectoral": (236, 3), "caudal": (270, 3), "tail": (318, 3), "oar": (180, 62), "crest": (180, 84),
          "trunk": (3, 156), "rear": (3, 252), "dorsal_1": (3, 336), "dorsal_2": (3, 380), "dorsal_3": (3, 424)}
PARTS = {"head": (0, GILL + 1, HEAD_DENSITY), "trunk": (GILL + 1, FIRST[2], DENSITY), "rear": (FIRST[2], FIRST[5], DENSITY), "tail": (FIRST[5], len(STATIONS) - 1, DENSITY)}


class SplitLoft(Loft):
    """A skin that lies on the texture in several pieces. The ring between two of them has a place in each."""

    def __init__(self):
        super().__init__(RINGS, 1.0, anchor=ANCHOR)
        self.pieces = {}
        for name, (first, last, density) in PARTS.items():
            flat = np.stack(self.flat[first:last + 1]) * density
            self.pieces[name] = dict(enumerate(flat - flat.reshape(-1, 2).min(axis=0) + LAYOUT[name], start=first))

    def piece(self, segment):
        return next(name for name, (first, last, _) in PARTS.items() if first <= segment < last)


# The low part of the dorsal fin: fourteen pieces, two on each part of the trunk.
FRINGE = (1.95, 5.0, 8.5, 11.75, 15.0, 18.25, 21.5, 24.75, 28.0, 31.0, 34.0, 37.0, 40.0, 43.25, 46.6)
FRINGE_BONES = len(FRINGE) - 1
FRINGE_ROWS = {"dorsal_1": (0, 5), "dorsal_2": (5, 10), "dorsal_3": (10, 14)}
FRINGE_LAP, FRINGE_ROOT = 0.10, 0.22


def fringe_height(d):
    return np.interp(d, [1.9, 3.5, 5.0, 24.0, 40.0, 46.6], [1.00, 1.08, 1.14, 1.10, 0.76, 0.32])


# The crest: two sheets side by side, each with six rays, unrolled along its middle line. Per ray: place across the
# sheet at the root and at the end, and its length.
CREST = dict(d=1.50, length=9.6)
CREST_RAYS = [(0.40, 0.98, 9.45), (0.26, 0.62, 9.1), (0.12, 0.24, 8.4), (-0.04, -0.12, 7.5), (-0.20, -0.50, 6.4), (-0.36, -0.86, 5.2)]
CREST_CUTS = np.linspace(0, CREST["length"], 7)


def crest_reach(s):
    """Half the width of a sheet of the crest."""
    return np.interp(s, [0.0, 1.0, 5.0, CREST["length"]], [0.50, 0.58, 0.92, 1.16])


def surface(d, y):
    """Half width of the head at a place, for the parts that stand on it."""
    ring = section(d)
    return np.interp(-y, -ring[:, 1], ring[:, 0])


EYE = dict(d=1.64, y=AXIS + 0.22, radius=0.50)
EYE_RIM = 1.12
EYE_SIDES = 10

# Pectoral fin, in its own plane: p along it, q across.
_ANGLES = np.radians(np.linspace(58, 2, 7))
PECTORAL_RAYS = [((0.02 + 0.03 * i, 0.16 - 0.055 * i), (0.02 + 0.03 * i + reach * np.cos(a), 0.16 - 0.055 * i + reach * np.sin(a)))
                 for i, (a, reach) in enumerate(zip(_ANGLES, (0.74, 0.88, 0.92, 0.86, 0.74, 0.60, 0.44)))]


def rot_x(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rot_y(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def back_at(d):
    """Height of the back, straight between the rings as the skin is."""
    return np.interp(d, STATIONS, [ring[0, 1] for ring in (np.stack([OUT * 0, AXIS + curve(BACK, s) + 0 * OUT], axis=1) for s in STATIONS)])


def fringe_owner(i):
    middle = (FRINGE[i] + FRINGE[i + 1]) / 2
    return BONES[sum(middle >= joint for joint in JOINTS)]


def oar_points(side, planes=(0, 1), cuts=(0.0, 1.3, 3.0, 5.2, 7.2, 8.6)):
    """The ribbons of one oar: two, crossed, so that the ray is there from every direction."""
    s, points, rise = OAR_PATH
    for plane in planes:
        rows = []
        for cut in cuts:
            back, up = np.interp(cut, s, points[:, 0]), np.interp(cut, s, points[:, 1])
            angle = np.interp(cut, s, rise)
            middle = np.array([side * (OAR["x"] + OAR["out"] * cut * (1 - 0.35 * cut / OAR["length"])), AXIS + curve(BELLY, OAR["d"]) + 0.08 + up, z(OAR["d"]) + back])
            across = np.array([0, np.cos(angle), -np.sin(angle)]) if plane == 0 else np.array([side, 0, 0])
            rows.append((cut, middle, across * OAR["half"]))
        for (a, p, m), (b, q, n) in zip(rows, rows[1:]):
            yield [p - m, q - n, q + n, p + m], [(a, -OAR["half"]), (b, -OAR["half"]), (b, OAR["half"]), (a, OAR["half"])]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    trunk = [model.bone("body", "root", (0, AXIS, z(JOINTS[0])))]
    for name, parent, joint in zip(BONES[1:], BONES, JOINTS):
        trunk.append(model.bone(name, parent, (0, AXIS, z(joint))))
    body = trunk[0]

    loft = SplitLoft()
    left = np.array([-1, 1, 1])
    for i, k, side, points, _, attrs in loft.quads():
        name = loft.piece(i)
        flat = loft.pieces[name]
        inside = (0.0, float(np.mean([RINGS[i][:, 1].mean(), RINGS[i + 1][:, 1].mean()])), float(np.mean([p[2] for p in points])))
        # the last short piece of the body, behind the joint of the tail fin, goes with that fin
        trunk[sum(i >= first for first in FIRST)].add(points, [flat[a][b] for a, b in ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))], inside=inside,
                                                      island=name, attrs=attrs, mirrored=side < 0)
    # The blunt front of the lips.
    tip, flat = RINGS[0], loft.pieces["head"][0] + (0.6, 0)
    for k in range(len(DOWN) - 1):
        corners = [(tip[k], k), (tip[k + 1], k + 1), (tip[k + 1] * left, k + 1), (tip[k] * left, k)]
        body.add([p for p, _ in corners], [flat[j] for _, j in corners], outward=(0, 0, -1), island="head", mirrored=True)

    # A sleeve inside each joint, moving with the hind part, fills the gap that opens when the body bends.
    for index, mesh in zip(FIRST[:-1], trunk[1:]):
        name = loft.piece(index)
        ring, flat = RINGS[index], loft.pieces[name][index]
        centre = np.array([0, AXIS, ring[0, 2]])
        reach = 0.12 + 0.5 * ring[:, 0].max()
        front = (ring - centre) * (0.80, 0.965, 1) + centre - (0, 0, reach)
        behind = np.array([reach * PARTS[name][2], 0])
        for k in range(len(DOWN) - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [flat[k] + behind, flat[k], flat[k + 1], flat[k + 1] + behind], inside=centre, island=name, mirrored=True)

    # Eyes: large, flat domes.
    e, r = 0.3, EYE["radius"]
    slope_z = (surface(EYE["d"] + e, EYE["y"]) - surface(EYE["d"] - e, EYE["y"])) / (2 * e)
    slope_y = (surface(EYE["d"], EYE["y"] + e) - surface(EYE["d"], EYE["y"] - e)) / (2 * e)
    normal = unit((1, -slope_y, -slope_z))
    spot = np.array([surface(EYE["d"], EYE["y"]), EYE["y"], z(EYE["d"])])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    corner = np.array(LAYOUT["eye"]) + r * EYE_RIM * EYE_DENSITY + 1

    def eye_point(reach, angle, rise):
        a, b = reach * np.cos(angle), reach * np.sin(angle)
        return spot + a * back + b * up + rise * normal, corner + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians((np.arange(EYE_SIDES) + 0.5) * 360 / EYE_SIDES)
    outer, inner = [eye_point(r * EYE_RIM, a, -0.05) for a in angles], [eye_point(r * 0.74, a, 0.085) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % EYE_SIDES], inner[(j + 1) % EYE_SIDES], inner[j]] for j in range(EYE_SIDES)]
        faces += [[inner[j] for j in quad] for quad in ((9, 0, 1, 2), (8, 9, 2, 3), (7, 8, 3, 4), (6, 7, 4, 5))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The crest.
    crest = model.bone("crest", "body", (0, AXIS + 1.42, z(CREST["d"])))
    px, py = LAYOUT["crest"]
    widest = crest_reach(CREST["length"])
    for side, lean, size, more in ((1, 0, 1.0, {}), (-1, -8, 0.93, dict(mirrored=True))):
        s, points, rise = path(lambda share: np.interp(share, [0, 0.2, 0.55, 1.0], [84, 66, 40, 17]) + lean * share ** 0.5, CREST["length"] * size)
        rows = []
        for cut in CREST_CUTS:
            at = cut * size
            middle = np.array([side * (0.05 + 0.42 * np.sin(np.pi * 0.85 * cut / CREST["length"])), AXIS + 1.34 + np.interp(at, s, points[:, 1]), z(CREST["d"]) + np.interp(at, s, points[:, 0])])
            angle = np.interp(at, s, rise)
            rows.append((cut, middle, np.array([0, np.cos(angle), -np.sin(angle)]) * crest_reach(cut)))
        for (a, p, m), (b, q, n) in zip(rows, rows[1:]):
            attrs = [(a, crest_reach(a)), (b, crest_reach(b)), (b, -crest_reach(b)), (a, -crest_reach(a))]
            crest.add([p + m, q + n, q - n, p - m], [(px + u * DENSITY, py + (widest - v) * DENSITY) for u, v in attrs], outward=(side, 0, 0), island="crest", attrs=attrs, **more)

    # The long low part of the dorsal fin.
    for name, (first, last) in FRINGE_ROWS.items():
        px, py = LAYOUT[name]
        for i in range(first, last):
            a, b = FRINGE[i], FRINGE[i + 1]
            mesh = model.bone(f"dorsal_fin_{i + 1}", fringe_owner(i), (0, AXIS + curve(BACK, (a + b) / 2) - 0.03, z((a + b) / 2)))
            points, uvs, attrs = [], [], []
            for d, h in ((a - FRINGE_LAP, 0), (b + FRINGE_LAP, 0), (b + FRINGE_LAP, 1), (a - FRINGE_LAP, 1)):
                high = -FRINGE_ROOT if h == 0 else fringe_height(d) + 0.04
                points.append((0.0, back_at(d) + high, z(d)))
                uvs.append((px + (d - FRINGE[first] + FRINGE_LAP) * DENSITY, py + (1.24 - high) * DENSITY))
                attrs.append((d, high))
            mesh.add(points, uvs, outward=(1, 0, 0), island=name, attrs=attrs)

    # The oars.
    px, py = LAYOUT["oar"]
    for side, name in ((-1, "left"), (1, "right")):
        mesh = model.bone(f"pelvic_{name}", "body", (side * OAR["x"], AXIS + curve(BELLY, OAR["d"]) + 0.08, z(OAR["d"])))
        for index, (points, attrs) in enumerate(oar_points(side)):
            mesh.add(points, [(px + s * DENSITY, py + (OAR["half"] - o) * DENSITY) for s, o in attrs], outward=(side, 1, 0), island="oar", attrs=attrs,
                     mirrored=side < 0 or index >= 5)

    # Pectoral fins, small, held out and up behind the gill cover.
    fin = Fin(PECTORAL_RAYS, [0, 3, 6], pad=0.03, embed=0.10)
    base = np.array([curve(HALF, 4.2) * 0.86, AXIS - 0.62, z(4.12)])
    along, across = unit((0.52, 0.05, 0.85)), unit((0.16, 1, -0.10))
    across = unit(across - along * np.dot(along, across))
    for side, name in ((-1, "left"), (1, "right")):
        mesh = model.bone(f"pectoral_{name}", "body", base * (side, 1, 1))
        fin.add_to(mesh, base, along, across, DENSITY, LAYOUT["pectoral"], "pectoral", (1, 0, -0.5), mirror=side < 0, mirrored=side < 0)

    # What is left of the tail fin: a few short free rays.
    px, py = LAYOUT["caudal"]
    corners = [(46.6, 0.45), (LENGTH, 0.45), (LENGTH, -0.45), (46.6, -0.45)]
    model.mesh("caudal_fin").add([(0, AXIS + v, z(d)) for d, v in corners], [(px + (d - 46.6) * DENSITY, py + (0.45 - v) * DENSITY) for d, v in corners],
                                 outward=(1, 0, 0), island="caudal", attrs=corners)

    # From afar.
    whole = FarLoft(loft)
    ends = [0, *FIRST, len(STATIONS) - 1]
    eye = [eye_point(r * 1.05, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])]
    for name, near in (("pelvic_left", -1), ("pelvic_right", 1)):
        far = Mesh()
        px, py = LAYOUT["oar"]
        for points, attrs in oar_points(near, planes=(0,), cuts=(0.0, 3.0, 8.6)):
            far.add(points, [(px + s * DENSITY, py + (OAR["half"] - o) * DENSITY) for s, o in attrs], outward=(near, 1, 0), island="oar", mirrored=True)
        model.far[name] = far
    whole.far_skin(model, {name: (a, b) for name, a, b in zip(BONES, ends, ends[1:])}, eye)
    return model


class FarLoft:
    """The simple skin that is seen from afar. The texture of the skin lies in several pieces, which `Model.add_far`
    does not know, so it is called once for each piece."""

    def __init__(self, loft):
        self.loft = loft

    def far_skin(self, model, stretches, eye):
        done = {}
        for name, (first, last, _) in PARTS.items():
            part = {bone: (max(a, first), min(b, last)) for bone, (a, b) in stretches.items() if a < last and b > first}
            piece = Loft(self.loft.rings, 1.0, anchor=ANCHOR)
            piece.flat = [self.loft.pieces[name].get(i, np.zeros((len(DOWN), 2))) for i in range(len(self.loft.rings))]
            model.add_far(piece, np.zeros(2), part, mouth=0, lip=ANCHOR, eye=eye if name == "head" else [], keep=("caudal",) if name == "tail" else (), tolerance=FAR_TOLERANCE)
            for bone in part:
                # `add_far` starts each bone anew; the front part of the fish shows two pieces of the texture
                model.far[bone].faces = done.get(bone, []) + model.far[bone].faces
                done[bone] = list(model.far[bone].faces)


FAR_TOLERANCE = 0.0026

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

INK, CRIMSON = (40, 50, 92), (244, 60, 76)
RIDGES = (0.27, 0.40, 0.54, 0.68)       # lengthwise ridges, by the share of the girth


def marks():
    """The bars of the front half: long wavy ones across the upper flank, short ones on the back between them, and dashes
    low on the flank. All run backwards on their way down. Each is a line of (d, share of the girth) with its half width."""
    lines = []
    chance = lambda i, seed: cell_random(i, 0, seed)
    for i in range(14):
        d, t = 4.80 + 1.72 * i + 0.75 * (chance(i, 1) - 0.5), 0.17 + 0.05 * chance(i, 2)
        long = (0.36 if i % 3 != 1 else 0.17) * (0.85 + 0.3 * chance(i, 3)) * np.interp(i, [0, 8, 13], [1, 0.85, 0.45])
        kink = 0.20 * (chance(i, 4) - 0.3)
        way = np.linspace(0, 1, 9)
        lines.append((list(zip(d + 0.62 * way + kink * np.sin(way * 2 * np.pi), t + long * way)), 0.088))
        lines.append(([(d + 0.80, 0.115), (d + 0.98, 0.185 + 0.03 * chance(i, 5))], 0.062))
        if i < 12 and i % 4 != 2:
            low = 0.58 + 0.10 * chance(i, 6)
            lines.append(([(d + 0.35, low), (d + 0.46 + 0.10 * chance(i, 8), low + 0.045), (d + 0.66, low + 0.08 + 0.06 * chance(i, 7))], 0.080))
        if i < 10 and i % 2:
            lines.append(([(d + 0.9, 0.79), (d + 1.08, 0.855)], 0.065))
    return lines


def bars(d, t, girth):
    """Strength 0..1 of the bars, with edges a little ragged."""
    best = np.zeros(np.shape(d))
    ragged = 0.030 * (noise(d * 7, t * girth * 7, 11) - 0.5)
    for line, half in marks():
        away, _ = polyline_distance(d, t * girth, [(a, b * 3.25) for a, b in line])
        best = np.maximum(best, step(half + 0.022, half - 0.022, away + ragged))
    return best


def dashes(d, t):
    """Behind the middle the marks break up into rows of small lengthwise spots, which fade."""
    best = np.zeros(np.shape(d))
    for row, share in enumerate((0.20, 0.335, 0.47, 0.61)):
        u = d / 1.05 + 0.37 * row
        cell = np.floor(u)
        at, wide = 0.5 + 0.3 * (cell_random(cell, row, 21) - 0.5), 0.20 + 0.10 * cell_random(cell, row, 22)
        best = np.maximum(best, step(1.15, 0.75, np.hypot((u - cell - at) / wide, (t - share) / 0.034)))
    return best * np.interp(d, [15, 24, 34, 45], [0.0, 0.50, 0.34, 0.10])


def silver(d, t, y):
    """Bright silver with a blue shimmer: steel blue along the back, nearly white on the flank, bluish at the belly edge."""
    colour = ramp(t, [0.0, 0.09, 0.20, 0.36, 0.60, 0.80, 0.93, 1.0],
                  [(126, 132, 180), (138, 162, 210), (190, 212, 244), (216, 235, 253), (222, 239, 253), (212, 230, 253), (200, 216, 250), (184, 200, 242)])
    sheen = noise(d * 0.55, t * 2.2, 5)
    colour = mix(colour, (156, 196, 253), 0.45 * step(0.52, 0.85, sheen))
    colour = mix(colour, (232, 218, 250), 0.45 * step(0.46, 0.14, sheen) * step(0.10, 0.3, t))
    # it fades to a plainer grey blue towards the tail
    return mix(colour, (184, 204, 244), 0.30 * step(26, 46, d))


def skin(d, t, y):
    girth = np.interp(d, [4, 15, 28, 40, 47], [3.25, 3.1, 2.45, 1.45, 0.35])
    colour = silver(d, t, y)
    # Ridges with rows of small bumps: a pale crest, a soft shadow below it.
    strength = np.interp(d, [3.9, 5.5, 34, 44], [0.0, 1.0, 0.8, 0.0])
    for share in RIDGES:
        away = (t - share) * girth
        colour = mix(colour, (240, 249, 254), 0.55 * strength * step(0.055, 0.025, np.abs(away)))
        colour = mix(colour, (146, 172, 224), 0.36 * strength * step(0.055, 0.025, np.abs(away - 0.085)))
    row = t * girth / 0.15
    bump = np.hypot((d / 0.17 + 0.5 * (np.floor(row) % 2)) % 1 - 0.5, row % 1 - 0.5)
    colour = mix(colour, (246, 250, 254), 0.30 * step(0.40, 0.18, bump) * step(0.10, 0.18, t) * step(0.92, 0.80, t) * strength)
    colour = mix(colour, (92, 104, 150), dashes(d, t))
    colour = mix(colour, INK, 0.90 * bars(d, t, girth) * step(4.1, 4.5, d + 2.2 * step(0.35, 0.10, t)))
    # the red of the dorsal fin tints its root
    return mix(colour, (206, 92, 112), 0.55 * step(0.055, 0.01, t))


def paint_skin(attrs):
    d, y, t = attrs[..., 2] + LENGTH / 2, attrs[..., 1], attrs[..., 5]
    ring = attrs[..., 4]
    colour = skin(d, t, y)
    # shadow behind the gill cover
    return colour * (1 - 0.22 * step(GILL + 1.40, GILL + 1.0, ring))[..., None]


def smooth(points, count=5):
    """More points on a line, bent softly through the given ones."""
    p = np.asarray(points, float)
    p = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    t = np.arange(count)[:, None] / count
    pieces = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3) for a, b, c, e in zip(p, p[1:], p[2:], p[3:])]
    return [tuple(q) for q in np.concatenate([*pieces, p[-2:-1]])]


MOUTH = smooth([(-0.05, -0.36), (0.15, -0.55), (0.31, -0.84), (0.38, -1.14)])


def paint_head(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = d + LENGTH / 2, y - AXIS
    colour = silver(d + 2, t, y)
    # bluish, dusky on the forehead and the snout
    forehead = np.interp(d, *np.array(BACK).T) - v
    colour = mix(colour, (128, 152, 204), 0.50 * step(3.6, 1.6, d))
    colour = mix(colour, (74, 88, 136), 0.74 * step(0.62, 0.10, forehead) * step(2.3, 1.2, d))
    colour = mix(colour, (84, 98, 146), 0.55 * step(0.62, 0.15, d))

    # the plate of the upper jaw, a broad blade behind the mouth
    plate, _ = polyline_distance(d, v, smooth([(0.30, -0.24), (0.57, -0.58), (0.72, -1.02)]))
    colour = mix(colour, (62, 74, 118), 0.75 * step(0.285, 0.255, plate))
    colour = mix(colour, (186, 202, 230), 0.92 * step(0.235, 0.205, plate))
    colour = mix(colour, (146, 166, 208), 0.55 * step(0.10, 0.04, plate))
    # the mouth: a steep cleft behind the lower jaw, which closes upwards
    cleft, _ = polyline_distance(d, v, MOUTH)
    colour = mix(colour, (176, 150, 178), 0.55 * step(0.14, 0.07, cleft))
    colour = mix(colour, (26, 26, 46), 0.95 * step(0.055, 0.030, cleft))
    colour = mix(colour, (84, 96, 140), 0.55 * step(0.05, 0.02, np.abs(v + 1.18 + 0.10 * d)) * step(0.45, 0.6, d) * step(2.6, 2.2, d))

    # edge of the preopercle, the gill cover and the wavy marks on it
    crease, _ = polyline_distance(d, v, smooth([(2.62, 0.62), (2.44, 0.18), (2.46, -0.30), (2.24, -0.72), (1.72, -1.02), (1.20, -1.14)]))
    colour = mix(colour, (236, 242, 250), 0.60 * step(0.16, 0.05, crease))
    colour = mix(colour, INK, 0.80 * step(0.052, 0.024, crease))
    for line, half in (([(3.16, 0.78), (3.08, 0.52), (3.22, 0.28), (3.18, 0.02), (3.34, -0.16)], 0.066),
                       ([(2.72, 1.02), (2.94, 0.86), (3.02, 0.72)], 0.055),
                       ([(2.86, -0.60), (3.06, -0.70), (3.14, -0.90)], 0.055),
                       ([(1.95, 1.20), (2.16, 0.98), (2.22, 0.84)], 0.055)):
        away, _ = polyline_distance(d, v, smooth(line))
        colour = mix(colour, INK, 0.85 * step(half + 0.018, half - 0.018, away))
    rays, _ = polyline_distance(d, v, [(2.62, -0.25), (3.75, -0.22)])
    colour = mix(colour, (246, 250, 254), 0.45 * step(0.05, 0.02, rays) * (ring < GILL - 0.1))
    # rim and shadow of the gill cover
    colour = mix(colour, (244, 248, 252), 0.55 * step(GILL - 0.20, GILL - 0.10, ring) * (ring < GILL) * step(0.12, 0.25, t))
    colour = mix(colour, (50, 54, 86), 0.78 * (ring >= GILL) * step(0.06, 0.2, t))
    # the socket
    lid = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (60, 72, 116), 0.72 * step(1.36, 1.14, lid))
    # nostril
    colour = mix(colour, (40, 46, 78), 0.8 * step(0.08, 0.045, np.hypot(d - 0.86, v - 0.36)))
    return colour


def paint_eye(attrs):
    """A silver iris with a blue rim round a black pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    away = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(238, 244, 250), (222, 232, 244), (170, 188, 220)])
    colour = mix(colour, (132, 158, 208), 0.75 * step(0.70, 0.84, away))
    colour = mix(colour, (36, 44, 78), step(0.90, 1.00, away))
    colour = mix(colour, (120, 140, 184), 0.8 * step(0.50, 0.45, away))
    colour = mix(colour, (10, 12, 22), step(0.44, 0.38, away))
    colour = np.where((np.maximum(np.abs(a + 0.16), np.abs(b - 0.17)) < 0.085)[..., None], (240, 246, 252), colour)
    return colour, away <= 1.2


def paint_fringe(attrs):
    """Crimson, paler to the edge, on fine rays that lean backwards and stand out a little beyond the membrane."""
    d, h = attrs[..., 0], attrs[..., 1]
    share = np.clip(h / fringe_height(d), 0, 2)
    gap = 0.26
    lane = (d - 0.42 * np.maximum(h, 0)) / gap
    ray = np.abs(lane - np.round(lane)) * gap
    colour = ramp(share, [0.0, 0.25, 0.70, 1.0], [(224, 46, 66), CRIMSON, (253, 104, 116), (253, 164, 168)])
    colour = mix(colour, (253, 188, 186), 0.40 * step(0.065, 0.025, ray))
    colour = mix(colour, (206, 34, 58), 0.22 * step(0.065, 0.11, ray) * step(0.9, 0.5, share))
    colour *= (1 + 0.14 * (noise(d * 0.6, share * 1.5, 41) - 0.5))[..., None]
    limit = 0.90 + 0.10 * step(0.075, 0.03, ray) - 0.05 * cell_random(np.round(lane), 0, 42)
    return colour, share <= limit


def paint_crest(attrs):
    """Free rays, joined by skin only at the root, each with small flags of skin, the last one at its tip."""
    s, o = attrs[..., 0], attrs[..., 1]
    colour, alpha = np.zeros((*s.shape, 3)), np.zeros(s.shape, bool)
    red = ramp(s, [0.0, 1.2, 5.0, 9.5], [(232, 48, 66), (248, 62, 76), (253, 92, 100), (253, 122, 118)])
    # skin at the root
    front = np.interp(s, [0, 9.6], [CREST_RAYS[0][0], CREST_RAYS[0][1]])
    rear = np.interp(s, [0, 9.6], [CREST_RAYS[-1][0], CREST_RAYS[-1][1]])
    web = (s < 1.5 + 0.35 * np.abs(((o - rear) / (front - rear) * 5) % 1 - 0.5)) & (o <= front) & (o >= rear)
    colour[web], alpha[web] = mix(red, (196, 34, 60), 0.45)[web], True
    for i, (root, end, length) in enumerate(CREST_RAYS):
        share = np.clip(s / length, 0, 1)
        line = root + (end - root) * share ** 0.8 + 0.05 * np.sin(share * 7 + 1.7 * i) * share
        half = np.interp(share, [0, 0.5, 1], [0.085, 0.072, 0.058])
        flag = np.zeros(s.shape)
        for at, long, wide in ((length - 0.46, 0.52, 0.125), (length * (0.55 + 0.09 * (i % 3)), 0.17, 0.105)):
            flag = np.maximum(flag, wide * np.sqrt(np.clip(1 - ((s - at) / long) ** 2, 0, 1)))
        shown = (np.abs(o - line) <= np.maximum(half, flag)) & (s <= length + 0.06)
        ray = mix(red, (253, 176, 168), 0.50 * step(0.06, 0.0, np.abs(o - line - 0.02)))
        ray = mix(ray, (253, 84, 60), 0.75 * (flag > half))
        colour[shown], alpha[shown] = ray[shown], True
    return colour, alpha


def paint_oar(attrs):
    """One ray with a paddle at its end, a smaller one on the way and a few tags of skin."""
    s, o = attrs[..., 0], attrs[..., 1]
    half = np.interp(s, [0, 1, 5, 8], [0.115, 0.080, 0.066, 0.060])
    paddle = np.maximum(0.27 * np.sqrt(np.clip(1 - ((s - 7.85) / 0.72) ** 2, 0, 1)), 0.150 * np.sqrt(np.clip(1 - ((s - 4.55) / 0.36) ** 2, 0, 1)))
    tag = np.where(o < 0, 0.17 * step(0.17, 0.02, np.abs(s - 2.7)) + 0.16 * step(0.16, 0.02, np.abs(s - 6.2)), 0)
    reach = np.maximum(np.maximum(half, paddle), tag)
    colour = ramp(s, [0.0, 2.0, 7.0, 8.6], [(232, 50, 66), (246, 60, 70), (253, 80, 80), (253, 76, 66)])
    colour = mix(colour, (253, 172, 160), 0.50 * step(0.05, 0.0, np.abs(o - 0.02)))
    colour = mix(colour, (206, 34, 50), 0.50 * (paddle > half) * step(0.045, 0.0, paddle - np.abs(o)))
    return colour, (np.abs(o) <= reach) & (s <= 8.58)


def paint_caudal(attrs):
    d, v = attrs[..., 0], attrs[..., 1]
    share = (d - 46.6) / 1.4
    colour = ramp(share, [0.0, 1.0], [(236, 60, 76), (253, 140, 142)])
    alpha = (np.abs(v) <= 0.14) & (share < 0.38)
    for end, length in ((0.38, 0.80), (0.14, 1.01), (-0.12, 0.92), (-0.34, 0.70)):
        alpha |= (np.abs(v - (0.25 * end + 0.75 * end * share)) <= 0.036) & (share <= length)
    return colour, alpha


def paint_pectoral(attrs):
    m = paintkit.FinMap(attrs[..., 0], attrs[..., 1], PECTORAL_RAYS)
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(232, 92, 110), (250, 134, 144), (253, 192, 194)])
    colour = mix(colour, (250, 206, 200), 0.45 * step(0.040, 0.015, m.ray))
    dip = 0.12 * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= 1 - dip)


PAINTERS = {"eye": paint_eye, "dorsal_1": paint_fringe, "dorsal_2": paint_fringe, "dorsal_3": paint_fringe, "crest": paint_crest, "oar": paint_oar,
            "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("head", paint_head), ("trunk", paint_skin), ("rear", paint_skin), ("tail", paint_skin)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = np.minimum(253, painter(attrs)[mask])
        alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        shown, cut = painter(attrs)
        colour[mask], alpha[mask] = shown[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The body is a chain: `NODES` are its ends and joints, each bone lies between two of them.

NODES = np.array([0.0, *JOINTS, LENGTH])
LINKS = np.diff(NODES)


def headings(line, phase):
    """Where each bone points, in degrees; positive turns the hind end to the animal's left."""
    x = np.array([line(d / LENGTH, phase) for d in NODES])
    return -np.degrees(np.arcsin(np.clip(np.diff(x) / LINKS, -0.95, 0.95)))


def follow(clip, line, height=None):
    """Bends the chain of bones along a line seen from above: `line(share, phase)` is how far the middle of the body lies
    to the animal's right, in units, at a share of the length."""
    for i, name in enumerate(BONES):
        def turn(phase, i=i):
            way = headings(line, phase)
            return 0.0, way[i] - (way[i - 1] if i else 0.0), 0.0
        clip.rotate(name, turn)
    clip.track("root", "position", lambda phase: (-line(NODES[1] / LENGTH, phase), height(phase) if height else 0.0, 0.0))
    return clip


def wave(head, tail, length, cycles=1, bend=1.2):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the fish."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


def ripple(clip, height, cycles, lag):
    """The wave that runs down the dorsal fin: its pieces tilt to the left and right one after another."""
    for i in range(FRINGE_BONES):
        clip.rotate(f"dorsal_fin_{i + 1}", lambda phase, i=i: (0, 0, height * np.interp(i, [0, 2], [0.7, 1]) * animkit.sine(phase, cycles, lag * i)))


def animations():
    clips = {}
    sine = animkit.sine

    # Hanging in the water, stiff; only the dorsal fin ripples, crest and oars drift.
    idle = follow(animkit.Clip(4.0, 48), wave(0.002, 0.007, 1.4), height=lambda phase: 0.12 * sine(phase, 1, 40))
    ripple(idle, 11.0, 2, 62)
    idle.rotate("crest", lambda phase: (-3 + 3.0 * sine(phase, 1, 60), 0, 2.5 * sine(phase, 1, 150)))
    for side, name in ((-1, "left"), (1, "right")):
        idle.rotate(f"pelvic_{name}", lambda phase, a=side: (-6 + 4.0 * sine(phase, 1, 70 + 35 * a), -a * (9 + 4.0 * sine(phase, 1, 20 + 60 * a)), 0))
        idle.rotate(f"pectoral_{name}", lambda phase, a=side: (0, -a * (4 + 10 * sine(phase, 2, 40)), 0))
    clips["idle"] = idle

    # Cruising: the fin does the work, a wave a second; the body only bends a little, slowly.
    swim = follow(animkit.Clip(3.0, 54), wave(0.004, 0.017, 1.15))
    ripple(swim, 17.0, 3, 62)
    swim.rotate("crest", lambda phase: (-9 + 2.0 * sine(phase, 1, 60), 0, 2.0 * sine(phase, 1, 120)))
    for side, name in ((-1, "left"), (1, "right")):
        swim.rotate(f"pelvic_{name}", lambda phase, a=side: (7 + 2.5 * sine(phase, 1, 60 + 25 * a), a * (3 + 2.0 * sine(phase, 1, 100)), 0))
        swim.rotate(f"pectoral_{name}", lambda phase, a=side: (0, a * (2 + 5 * sine(phase, 3, 30)), 0))
    clips["swim"] = swim

    # Fleeing: the whole ribbon winds like a snake, all fins laid down.
    dart = follow(animkit.Clip(0.8, 24), wave(0.018, 0.056, 0.82))
    dart.hold("crest", "rotation", (-24, 0, 0))
    for side, name in ((-1, "left"), (1, "right")):
        dart.hold(f"pelvic_{name}", "rotation", (18, side * 8, 0))
        dart.hold(f"pectoral_{name}", "rotation", (0, side * 24, 0))
    for i in range(FRINGE_BONES):
        dart.hold(f"dorsal_fin_{i + 1}", "scale", (1, 0.5, 1))
    clips["dart"] = dart

    # Out of the water, on its side: slow heavy waves in bursts.
    flop = animkit.Clip(2.0, 48)
    beat = wave(0.022, 0.042, 0.90, cycles=2, bend=1.0)
    line = lambda s, phase: (0.45 + 0.55 * np.sin(np.pi * phase) ** 2) * beat(s, phase)
    # On its side the animal's right points up, so the lowest place of the line lies on the ground.
    along = np.linspace(0, 1, 41)
    lowest = lambda phase: min(np.interp(along, NODES / LENGTH, [line(d / LENGTH, phase) for d in NODES]) - curve(HALF, along * LENGTH))
    for i, name in enumerate(BONES):
        def turn(phase, i=i):
            way = headings(line, phase)
            return 0.0, way[i] - (way[i - 1] if i else 0.0), 0.0
        flop.rotate(name, turn)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, line(NODES[1] / LENGTH, phase) - lowest(phase) - AXIS + 0.02, 0))
    flop.rotate("crest", lambda phase: (-14, 0, -8 + 3 * sine(phase, 2, 40)))
    for side, name in ((-1, "left"), (1, "right")):
        flop.hold(f"pelvic_{name}", "rotation", (10, 4 if side > 0 else -14, 0))
        flop.rotate(f"pectoral_{name}", lambda phase, a=side: (0, a * (14 + 8 * sine(phase, 2, 90)), 0))
    for i in range(FRINGE_BONES):
        flop.hold(f"dorsal_fin_{i + 1}", "scale", (1, 0.7, 1))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 4 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for name in sorted({face.island for face in model.faces()}):
        uvs = np.concatenate([face.uvs for face in model.faces() if face.island == name])
        low, high = uvs.min(axis=0), uvs.max(axis=0)
        assert low.min() >= 0 and high[0] <= WIDTH and high[1] <= HEIGHT, f"{name} leaves the texture: {low} {high}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, spots.min(axis=0).round(1), spots.max(axis=0).round(1))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(7, 3, 0.5)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
