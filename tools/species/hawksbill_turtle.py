"""Hawksbill sea turtle (Eretmochelys imbricata): model, texture and animations.

    python tools/species/hawksbill_turtle.py            writes the three asset files
    python tools/species/hawksbill_turtle.py --layout   writes a texture that shows the layout instead

An adult with a straight carapace length of 75 cm at real size, 16 units to the block, so 12 units from the nuchal
to the supracaudal scutes. The middle of the carapace is x = 0, z = 0, the plastron nearly touches y = 0.

The bones and the way the skins are built are those of loggerhead_turtle.py: the corners of the shell lie on closed lines
round the animal, which are the seams of the scutes, and fourteen spokes on each side cross them. The scutes are those of
this species: a nuchal, 12 marginals and 4 costals on each side, the first of which does not touch the nuchal, and
5 vertebrals. They overlap like roof tiles, so the hind edge of each stands off the next one, and the rim behind is a saw.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "hawksbill_turtle"
WIDTH, HEIGHT = 512, 512


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def flipped(point, side):
    return np.asarray(point, float) * (side, 1, 1)


# ---------------------------------------------------------------------------------------------
# Carapace. Every list has one entry per spoke, 0 in the middle of the front, 13 in the middle of the back.

# Edge of the rim at the seams of the marginals: x, y, z. Broadest before the middle, narrowing to a point behind.
EDGE = np.array([(0, 3.22, -5.82), (0.92, 3.14, -5.96), (2.20, 2.82, -5.50), (3.26, 2.42, -4.60), (4.02, 2.10, -3.44), (4.45, 1.90, -2.14),
                 (4.56, 1.80, -0.80), (4.40, 1.78, 0.56), (3.98, 1.80, 1.88), (3.36, 1.86, 3.10), (2.62, 1.94, 4.18), (1.82, 2.00, 5.04),
                 (0.98, 2.05, 5.72), (0, 2.08, 6.04)])
# Seam between the marginals and the scutes within: x, z.
INNER = np.array([(0, -5.24), (0.88, -5.30), (1.92, -4.84), (2.80, -4.02), (3.40, -3.02), (3.72, -1.90), (3.78, -0.72), (3.62, 0.48), (3.22, 1.64),
                  (2.66, 2.72), (2.02, 3.66), (1.36, 4.40), (0.72, 4.92), (0, 5.14)])
# Seam round the vertebrals: x, z. From spoke 5 on, the odd ones are their widest places, where the seams of the costals begin, and
# the even ones their narrowest, where one vertebral meets the next. The first and the last vertebral reach the marginals.
VERTEBRAL = np.array([(0, -5.24), (0.88, -5.30), (1.92, -4.84), (1.36, -4.06), (0.86, -3.32), (1.50, -2.20), (0.84, -1.06), (1.44, 0.10),
                      (0.78, 1.18), (1.18, 2.22), (0.58, 3.14), (1.36, 4.40), (0.72, 4.92), (0, 5.14)])
RIDGE = np.array([-5.24, -4.98, -4.56, -3.88, -2.94, -1.92, -0.66, 0.40, 1.60, 2.48, 3.52, 4.24, 4.78, 5.14])
MIDLINE = ((-5.96, -5.24, -4.5, -3.8, -2.9, -1.9, -0.7, 0.4, 1.6, 2.6, 3.6, 4.4, 5.14, 6.04),
           (3.20, 3.74, 4.12, 4.36, 4.56, 4.66, 4.62, 4.46, 4.16, 3.80, 3.36, 2.96, 2.58, 2.08))
VAULT = ((0, 0.15, 0.30, 0.46, 0.64, 0.82, 1.0), (1.0, 0.945, 0.865, 0.725, 0.49, 0.19, 0.0))  # height over the width: a low roof


def height(x, z):
    out = np.interp(z, EDGE[1:, 2], EDGE[1:, 0])
    rim = np.interp(z, EDGE[1:, 2], EDGE[1:, 1])
    return rim + (np.interp(z, *MIDLINE) - rim) * np.interp(np.abs(x) / max(out, 1e-6), *VAULT)


COSTAL_SEAMS, VERTEBRAL_SEAMS = (5, 7, 9), (4, 6, 8, 10)


def carapace_lines():
    """The closed lines from the ridge outwards, each 14 points of the right side."""
    place = lambda row: np.array([(x, height(x, z), z) for x, z in row])
    ridge = place([(0, z) for z in RIDGE])
    inner, vertebral = place(INNER), place(VERTEBRAL)
    between = []
    for part, bulge in ((0.34, 0.20), (0.68, 0.24)):
        row = VERTEBRAL + part * (INNER - VERTEBRAL)
        row[list(COSTAL_SEAMS), 1] += bulge  # the hind edge of a costal is a blunt point
        between.append(place(row))
    return [ridge, vertebral, *between, inner, EDGE.copy()]


def lifted_edges():
    """Where the hind edge of a scute stands off the one it covers: (line, spoke) to the point of the covering scute."""
    lifted = {(0, k): SHELL[0][k] + (0, 0.09, 0.14) for k in VERTEBRAL_SEAMS}
    for k in COSTAL_SEAMS:
        for line in (2, 3):
            along = SHELL[line][k + 1] - SHELL[line][k - 1]
            out = np.cross(along, SHELL[line + 1][k] - SHELL[line - 1][k])
            out = unit(out if out[1] > 0 else -out)
            lifted[line, k] = SHELL[line][k] + 0.12 * out + (0, 0, 0.13)
    return lifted


def spread(lines):
    """Lays closed lines out flat, spoke by spoke, so that slopes get as many texels as level places: units along the
    animal and across it."""
    ridge = lines[0]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ridge, axis=0), axis=1))])
    middle = np.argmin(np.abs(ridge[:, 2]))
    flat = [np.stack([along - along[middle] + ridge[middle, 2], np.zeros(len(ridge))], axis=1)]
    for before, line in zip(lines, lines[1:]):
        way = line - before
        plan = np.stack([way[:, 2], way[:, 0]], axis=1)
        length = np.linalg.norm(plan, axis=1, keepdims=True)
        flat.append(flat[-1] + np.where(length > 1e-6, plan / np.maximum(length, 1e-6), 0) * np.linalg.norm(way, axis=1, keepdims=True))
    return flat


SHELL = carapace_lines()
SHELL_FLAT = spread(SHELL)
LIFTED = lifted_edges()
SHELL_DENSITY = 23.6
SHELL_ORIGIN = np.array([157.0, 144.0])       # texel of the middle of the shell; the right side is above it


def shell_uv(flat, side):
    return SHELL_ORIGIN + np.array([flat[0], -side * flat[1]]) * SHELL_DENSITY


def add_carapace(mesh, far=False):
    bands = ((0, 1), (1, 3), (3, 5)) if far else [(i, i + 1) for i in range(5)]
    spokes = (0, 2, 5, 7, 9, 11, 13) if far else range(14)
    spokes = list(spokes)
    for a, b in bands:
        for k, m in zip(spokes, spokes[1:]):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            # The covering scute's end is lifted, the covered one's beginning is not.
            points = [SHELL[i][j] if far or j != m else LIFTED.get((i, j), SHELL[i][j]) for i, j in corners]
            for side in (1, -1):
                mesh.add([flipped(p, side) for p in points], [shell_uv(SHELL_FLAT[i][j], side) for i, j in corners],
                         inside=(0, 0.5, 0.2), island="shell", mirrored=far,
                         attrs=[(SHELL_FLAT[i][j][0], side * SHELL_FLAT[i][j][1], np.linalg.norm(SHELL_FLAT[i][j] - SHELL_FLAT[5][j]), j, SHELL[i][j][1]) for i, j in corners])
            if far or a > 3:
                continue
            step_ = [SHELL[a][m], SHELL[b][m], LIFTED.get((b, m), SHELL[b][m]), LIFTED.get((a, m), SHELL[a][m])]
            places = [SHELL_FLAT[i][m] + (0.03, 0) for i in (a, b, b, a)]
            for side in (1, -1):  # shows the shadow behind the edge
                mesh.add([flipped(p, side) for p in step_], [shell_uv(f, side) for f in places], outward=(0, 0, 1), island="shell", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Underside: under the rim, then the bridge at the sides and bare skin in front and behind, then the plastron.

PLASTRON = np.array([(0, 0.66, -4.90), (0.78, 0.66, -4.80), (1.55, 0.68, -4.38), (2.12, 0.68, -3.64), (2.72, 0.66, -2.70), (3.16, 0.68, -1.60),
                     (3.28, 0.70, -0.40), (3.10, 0.72, 0.84), (2.60, 0.74, 1.96), (2.00, 0.78, 2.98), (1.44, 0.86, 3.82), (0.98, 0.94, 4.38),
                     (0.52, 1.00, 4.72), (0, 1.02, 4.82)])
KEEL = np.array([-4.90, -4.54, -4.02, -3.36, -2.52, -1.50, -0.38, 0.84, 1.92, 2.86, 3.64, 4.20, 4.58, 4.82])
KEEL_HEIGHT = ((-4.90, -3.9, -2.5, 0, 1.92, 3.64, 4.82), (0.66, 0.38, 0.22, 0.20, 0.24, 0.54, 1.02))


def belly_lines():
    keel = np.array([(0, np.interp(z, *KEEL_HEIGHT), z) for z in KEEL])
    flat = keel + 0.55 * (PLASTRON - keel)
    flat[:, 1] = keel[:, 1] + 0.16 * (PLASTRON[:, 1] - keel[:, 1])
    under = EDGE * (0.87, 1, 0.88)
    under[:, 1] -= 0.30
    # Where the rim has teeth it is a single sheet, and the underside begins behind them, or one could look into the shell.
    share = np.interp(np.arange(14), (5, 7, 9, 13), (0.0, 0.34, 0.50, 0.54))[:, None]
    return [keel, flat, PLASTRON, under, EDGE + share * (SHELL[4] - EDGE) - share * (0, 0.04, 0)]


BELLY = belly_lines()
BELLY_FLAT = spread(BELLY)
BELLY_DENSITY = 17.6
BELLY_ORIGIN = np.array([385.0, 304.0])


def add_belly(mesh, far=False):
    bands = ((0, 2), (2, 4)) if far else [(i, i + 1) for i in range(4)]
    spokes = [0, 2, 5, 7, 9, 11, 13] if far else list(range(14))
    for a, b in bands:
        for k, m in zip(spokes, spokes[1:]):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                mesh.add([flipped(BELLY[i][j], side) for i, j in corners], [BELLY_ORIGIN + BELLY_FLAT[i][j] * BELLY_DENSITY for i, j in corners],
                         inside=(0, 1.9, 0), island="belly", mirrored=far or side == -1,
                         attrs=[(*BELLY_FLAT[i][j], i, j, np.linalg.norm(BELLY_FLAT[i][j] - BELLY_FLAT[4][j]), BELLY[i][j][0], BELLY[i][j][2]) for i, j in corners])


# ---------------------------------------------------------------------------------------------
# Neck, head and jaw: rings across the animal, of which the right half is given from the top to the bottom.

class Tube:
    """A skin over half rings with its texture unrolled: along the animal by the way between the rings, round it
    by the arc from the point `anchor`."""

    def __init__(self, rings, density, corner, anchor):
        self.rings = [np.asarray(ring, float) for ring in rings]
        arcs = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]) for r in self.rings]
        self.arc = [a - a[min(anchor, len(a) - 1)] + 0.0 for a in arcs]
        self.top = [a for a in arcs]
        steps = [np.linalg.norm(b[:anchor + 1].mean(axis=0) - a[:anchor + 1].mean(axis=0)) for a, b in zip(self.rings, self.rings[1:])]
        self.along = np.concatenate([[0], np.cumsum(steps)])
        self.density = density
        self.corner = np.asarray(corner, float) + (0, -min(a[0] for a in self.arc) * density)

    def uv(self, i, k):
        return self.corner + np.array([self.along[i], self.arc[i][k]]) * self.density

    def add(self, mesh, island, segments, sectors, inside=None, mirrored=False, far=False):
        """`segments` and `sectors` are pairs of rings and of points in a ring."""
        for i, j in segments:
            centre = (self.rings[i].mean(axis=0) + self.rings[j].mean(axis=0)) / 2 * (0, 1, 1) if inside is None else inside
            for a, b in sectors:
                corners = [(i, a), (j, a), (j, b), (i, b)]
                for side in (1, -1):
                    mesh.add([flipped(self.rings[r][k], side) for r, k in corners], [self.uv(r, k) for r, k in corners], inside=centre,
                             island=island, mirrored=far or mirrored or side == -1,
                             attrs=[(self.along[r], self.top[r][k], *self.rings[r][k]) for r, k in corners])


def pairs(values):
    values = list(values)
    return list(zip(values, values[1:]))


def neck_tube():
    #         z     middle  width  height
    rings = [(-4.30, 1.84, 1.52, 1.06), (-5.30, 1.94, 1.36, 1.08), (-6.10, 2.08, 1.12, 1.02), (-6.78, 2.22, 0.99, 1.02), (-7.40, 2.28, 0.89, 0.98)]
    angles = np.radians([0, 38, 74, 108, 144, 180])
    return Tube([[(np.sin(a) * w, y + np.cos(a) * h, z) for a in angles] for z, y, w, h in rings], 22, (318, 194), 2)


# From the middle of the crown over the temple, the eye's height and the cheek to the edge of the upper jaw; behind the
# corner of the mouth on to the throat. x, y.
# A narrow head: the crown is level as far as the eyes, then falls in a straight line to the beak, whose tip hangs over the jaw.
HEAD = [(-6.85, [(0, 3.02), (0.42, 2.92), (0.72, 2.56), (0.78, 2.10), (0.66, 1.66), (0.36, 1.42), (0, 1.36)]),
        (-7.22, [(0, 3.32), (0.53, 3.18), (0.88, 2.72), (0.95, 2.14), (0.80, 1.58), (0.42, 1.28), (0, 1.20)]),
        (-7.95, [(0, 3.50), (0.56, 3.36), (0.92, 2.86), (0.97, 2.20), (0.83, 1.62), (0.43, 1.24), (0, 1.14)]),
        (-8.52, [(0, 3.46), (0.51, 3.32), (0.82, 2.86), (0.86, 2.28), (0.77, 1.84), (0.42, 1.28), (0, 1.16)]),
        (-9.04, [(0, 3.20), (0.40, 3.07), (0.63, 2.66), (0.67, 2.20), (0.61, 1.80)]),
        (-9.50, [(0, 2.80), (0.30, 2.70), (0.46, 2.38), (0.49, 2.05), (0.43, 1.72)]),
        (-9.86, [(0, 2.36), (0.22, 2.28), (0.33, 2.05), (0.33, 1.80), (0.26, 1.56)]),
        (-10.04, [(0, 1.90), (0.14, 1.84), (0.20, 1.70), (0.18, 1.50), (0, 1.36)])]
MOUTH = 3    # the ring at the corner of the mouth
LIP = 4      # the point of a ring that is the edge of the upper jaw
PALATE = [(0, 1.98, -8.52), (0, 1.98, -9.04), (0, 1.90, -9.50), (0, 1.78, -9.86), (0, 1.36, -10.04)]
JAW = [(-8.36, [(0, 1.76), (0.68, 1.80), (0.38, 1.26), (0, 1.17)]),
       (-8.50, [(0, 1.76), (0.78, 1.86), (0.43, 1.27), (0, 1.15)]),
       (-9.04, [(0, 1.68), (0.58, 1.84), (0.36, 1.25), (0, 1.15)]),
       (-9.44, [(0, 1.62), (0.42, 1.75), (0.28, 1.30), (0, 1.22)]),
       (-9.80, [(0, 1.56), (0.22, 1.62), (0.15, 1.38), (0, 1.34)])]
NECK_PIVOT, HEAD_PIVOT, JAW_PIVOT = (0, 2.0, -5.15), (0, 2.25, -7.10), (0, 1.86, -8.42)
HEAD_DENSITY = 46
PATCH = {"mouth": (452, 262, 26, 20), "claw": (482, 262, 12, 12)}


def rings_of(table):
    return [[(x, y, z) for x, y in row] for z, row in table]


def patch_uv(name, places):
    x, y, w, h = PATCH[name]
    return [(x + 2 + u * (w - 4), y + 2 + v * (h - 4)) for u, v in places]


def head_tube():
    return Tube(rings_of(HEAD), HEAD_DENSITY, (318, 4), 2)


def add_beak_front(mesh, tube):
    tip = tube.rings[-1]
    for side in (1, -1):
        mesh.add([tip[0], *(flipped(tip[k], side) for k in (1, 2, 3))], [tube.uv(7, k) for k in (0, 1, 2, 3)], outward=(0, 0, -1), island="head", mirrored=True)
        mesh.add([tip[0], flipped(tip[3], side), tip[4]], [tube.uv(7, k) for k in (0, 3, 4)], outward=(0, 0, -1), island="head", mirrored=True)


def add_head(mesh, tube, far=False):
    if far:
        tube.add(mesh, "head", ((1, MOUTH),), ((0, 1), (1, 3), (3, 4), (4, 6)), far=True)
        tube.add(mesh, "head", ((MOUTH, 5), (5, 7)), ((0, 1), (1, 3), (3, LIP)), far=True)
        add_beak_front(mesh, tube)
        return
    tube.add(mesh, "head", pairs(range(MOUTH + 1)), pairs(range(7)))
    tube.add(mesh, "head", pairs(range(MOUTH, len(HEAD))), pairs(range(LIP + 1)))
    places = [(0, 0), (0, 1), (1, 1), (1, 0)]
    for i, (p, q) in enumerate(pairs(PALATE)):
        a, b = tube.rings[MOUTH + i][LIP], tube.rings[MOUTH + i + 1][LIP]
        for side in (1, -1):
            mesh.add([p, q, flipped(b, side), flipped(a, side)], [tube.uv(7, 3)] * 4 if i == 3 else patch_uv("mouth", [(0.4, 0.4)] * 2 + [(0.6, 0.4)] * 2),
                     outward=(0, -1, 0), island="mouth", mirrored=True)  # the hook in front is horn from below too
    add_beak_front(mesh, tube)
    mesh.add([(-0.74, 1.98, -8.44), (-0.34, 1.30, -8.44), (0.34, 1.30, -8.44), (0.74, 1.98, -8.44)], patch_uv("mouth", places), outward=(0, 0, -1), island="mouth", mirrored=True)


def jaw_tube():
    # From the edge of the jaw down: the floor of the mouth has a colour of its own.
    return Tube([ring[1:] for ring in rings_of(JAW)], HEAD_DENSITY, (418, 200), 0)


def add_jaw(mesh, tube, far=False):
    segments = ((1, 3), (3, 4)) if far else pairs(range(len(JAW)))
    tube.add(mesh, "jaw", segments, ((0, 2),) if far else ((0, 1), (1, 2)), far=far)
    floor = [ring[0] for ring in rings_of(JAW)]
    if not far:
        for i, j in segments:
            for side in (1, -1):
                mesh.add([floor[i], floor[j], flipped(tube.rings[j][0], side), flipped(tube.rings[i][0], side)],
                         patch_uv("mouth", [(0.1, 0.7), (0.1, 0.9), (0.9, 0.9), (0.9, 0.7)]), outward=(0, 1, 0), island="mouth", mirrored=True)
    tip = tube.rings[-1]
    mesh.add([tip[0], tip[1], tip[2], flipped(tip[1], -1)], [tube.uv(4, 0), tube.uv(4, 1), tube.uv(4, 2), tube.uv(4, 1)], outward=(0, 0, -1), island="jaw", mirrored=True)
    mesh.add([tip[0], flipped(tip[1], -1), flipped(tip[0], -1)], [tube.uv(4, 0), tube.uv(4, 1), tube.uv(4, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)


# The eye lies in heavy lids and looks to the side, a little ahead and up.
EYE_CENTRE, EYE_NORMAL, EYE_RADIUS = np.array([0.775, 2.62, -8.76]), unit((0.90, 0.20, -0.42)), 0.25
EYE_CORNER, EYE_DENSITY = (486, 232), 44
LID_CORNER = (418, 262)


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1]) - EYE_NORMAL * np.dot(EYE_NORMAL, (0, 0, -1)))
    up = np.cross(EYE_NORMAL, ahead)
    up = up if up[1] > 0 else -up
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + 0.86 * np.sin(t) * up for t in turns]
    size = EYE_RADIUS * EYE_DENSITY
    uv = lambda i: (EYE_CORNER[0] + 12 - np.cos(turns[i]) * size, EYE_CORNER[1] + 12 - np.sin(turns[i]) * size)
    centre = EYE_CENTRE + (0.04 if far else 0) * EYE_NORMAL
    for picks in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        mesh.add([flipped(centre + EYE_RADIUS * wheel[i], side) for i in picks], [uv(i) for i in picks], outward=flipped(EYE_NORMAL, side), island="eye",
                 attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], mirrored=far or side == -1)
    if far:
        return
    rim = [EYE_CENTRE + 0.06 * EYE_NORMAL + 1.04 * EYE_RADIUS * w for w in wheel]
    foot = [EYE_CENTRE - 0.16 * EYE_NORMAL + 1.58 * EYE_RADIUS * w for w in wheel]
    for i in range(8):
        j = (i + 1) % 8
        mesh.add([flipped(p, side) for p in (rim[i], rim[j], foot[j], foot[i])], [(LID_CORNER[0] + 1 + 4 * a, LID_CORNER[1] + 1 + b) for a, b in ((i, 0), (i + 1, 0), (i + 1, 9), (i, 9))],
                 inside=flipped(EYE_CENTRE - 0.5 * EYE_NORMAL, side), island="lid", mirrored=side == -1,
                 attrs=[(a, b, wheel[a % 8] @ up) for a, b in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))])


# ---------------------------------------------------------------------------------------------
# Flippers: stations from the root to the tip, each with its leading and its trailing edge.

#                leading x, z    trailing x, z    y     thickness
FRONT = np.array([(1.45, -4.05, 1.75, -3.00, 1.62, 0.74),
                  (2.75, -5.22, 2.95, -3.58, 1.66, 0.90),
                  (4.00, -6.06, 3.98, -4.24, 1.62, 0.78),
                  (5.06, -6.28, 4.78, -4.24, 1.54, 0.64),
                  (6.14, -6.06, 5.54, -4.02, 1.42, 0.52),
                  (7.12, -5.52, 6.36, -3.66, 1.28, 0.41),
                  (7.98, -4.70, 7.18, -3.10, 1.12, 0.30),
                  (8.68, -3.62, 7.98, -2.36, 0.94, 0.21),
                  (9.06, -2.24, 8.80, -1.84, 0.78, 0.09)])
FRONT_JOINT = 3
REAR = np.array([(2.30, 2.80, 0.95, 3.50, 1.55, 0.78),
                 (2.90, 3.80, 1.40, 4.45, 1.46, 0.66),
                 (3.56, 4.78, 1.90, 5.52, 1.32, 0.46),
                 (4.00, 5.66, 2.34, 6.38, 1.18, 0.32),
                 (4.04, 6.46, 2.78, 6.96, 1.06, 0.20),
                 (3.72, 7.00, 3.28, 7.18, 0.98, 0.10)])
FLIPPER_DENSITY = 26
FRONT_CORNER, REAR_CORNER = (4, 292), (4, 434)


class Flipper:
    """The skin of a flipper: above it bends twice between its edges, below once. The texture shows each of the two sides
    laid out straight, the leading edge above."""

    def __init__(self, table, corner, gap):
        self.table = table
        self.lead = np.stack([table[:, 0], table[:, 4], table[:, 1]], axis=1)
        self.trail = np.stack([table[:, 2], table[:, 4], table[:, 3]], axis=1)
        self.middle = (self.lead + self.trail) / 2
        self.thick = table[:, 5]
        self.along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.middle, axis=0), axis=1))])
        self.chord = np.linalg.norm(self.lead - self.trail, axis=1)
        self.corner, self.gap = np.asarray(corner, float) + (0, self.chord.max() / 2 * FLIPPER_DENSITY), gap

    def ring(self, i, shrink=1.0):
        """Leading edge, two points above, trailing edge, one below; and their places across the flipper."""
        lead, trail, t = self.lead[i], self.trail[i], self.thick[i]
        way = trail - lead
        points = [lead, lead + 0.24 * way + (0, 0.46 * t, 0), lead + 0.62 * way + (0, 0.36 * t, 0), trail, lead + 0.42 * way - (0, 0.50 * t, 0)]
        points[0] = points[0] - (0, 0.06 * t, 0)
        points = np.array(points)
        return self.middle[i] + shrink * (points - self.middle[i]), np.array([0, 0.24, 0.62, 1, 0.42]) - 0.5

    def uv(self, i, across, below):
        return self.corner + np.array([self.along[i] * FLIPPER_DENSITY, across * self.chord[i] * FLIPPER_DENSITY + below * self.gap])

    def add(self, mesh, island, side, stations, first_use, sleeve=False, far=False):
        """`sleeve` puts a narrower end into the piece before, which fills the joint when it bends."""
        rings = [(i, 1.0) for i in stations]
        if sleeve:
            rings.insert(0, (stations[0] - 1, 0.84))
        sectors = ((0, 1, 0), (1, 3, 0), (3, 4, 1), (4, 0, 1)) if far else ((0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 1), (4, 0, 1))
        if far and max(self.thick[i] for i in stations) < 0.6:
            sectors = ((0, 1, 0), (1, 3, 0), (3, 0, 1))
        for (i, shrink_i), (j, shrink_j) in pairs(rings):
            hidden = shrink_i < 1
            (a, places), (b, _) = self.ring(i, shrink_i), self.ring(j, shrink_j)
            if hidden:  # only a little way back
                a = self.ring(j, shrink_i)[0] + 0.14 * (self.middle[i] - self.middle[j])
            middle = (a.mean(axis=0) + b.mean(axis=0)) / 2
            for k, m, below in sectors:
                ends = [(i, k, a), (j, k, b), (j, m, b), (i, m, a)]
                mesh.add([flipped(r[p], side) for _, p, r in ends], [self.uv(n, places[p], below) for n, p, _ in ends], inside=flipped(middle, side),
                         island=island, mirrored=far or hidden or not first_use,
                         attrs=[(self.along[n], places[p] * self.chord[n], self.chord[n], below) for n, p, _ in ends])
        last = stations[-1]
        if last == len(self.table) - 1 and not far:
            points, places = self.ring(last)
            mesh.add([flipped(points[p], side) for p in (0, 1, 2, 3)], [self.uv(last, places[p], 0) for p in (0, 1, 2, 3)], outward=self.middle[last] - self.middle[last - 1], island=island, mirrored=True)
            mesh.add([flipped(points[p], side) for p in (0, 3, 4)], [self.uv(last, places[p], 0) for p in (0, 3, 4)], outward=self.middle[last] - self.middle[last - 1], island=island, mirrored=True)

    def claw(self, mesh, side, at, length, width):
        """On the leading edge at a place between two stations."""
        i, share = int(at), at % 1
        foot = self.lead[i] + share * (self.lead[i + 1] - self.lead[i])
        along = unit(self.lead[i + 1] - self.lead[i])
        out = unit(foot - (self.middle[i] + share * (self.middle[i + 1] - self.middle[i])))
        back = foot - 0.22 * out
        base = [back - width * along, back + width * along, back + (0, 1.1 * width, 0)]
        tip = foot + length * unit(0.75 * out + 0.65 * along - (0, 0.10, 0))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            mesh.add([flipped(p, side) for p in (base[a], base[b], tip)], patch_uv("claw", [(0, 0), (1, 0), (0.5, 1)]), inside=flipped(np.mean(base, axis=0), side), island="claw", mirrored=True)


FRONT_FLIPPER = Flipper(FRONT, FRONT_CORNER, 66)
REAR_FLIPPER = Flipper(REAR, REAR_CORNER, 0)
SHOULDER = (2.55, 1.70, -4.25)
WRIST = tuple(FRONT_FLIPPER.middle[FRONT_JOINT])
HIP = (1.90, 1.50, 3.50)

# The rear flipper's underside lies beside its upper side, not below it.
REAR_ACROSS = 128


def rear_uv(self, i, across, below):
    return self.corner + np.array([self.along[i] * FLIPPER_DENSITY + below * REAR_ACROSS, across * self.chord[i] * FLIPPER_DENSITY])


REAR_FLIPPER.uv = rear_uv.__get__(REAR_FLIPPER)

TAIL_CORNER = (270, 440)


def add_tail(mesh, far=False):
    """A short cone, hardly longer than the carapace, as in females and the young."""
    rings = [(4.05, 1.48, 0.54), (5.05, 1.40, 0.38), (6.02, 1.28, 0.08)]
    if far:
        return
    turns = np.radians(np.arange(7) * 60)
    points = [[(r * np.sin(t), y + 0.85 * r * np.cos(t), z) for t in turns] for z, y, r in rings]
    for i in range(2):
        for k in range(6):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            mesh.add([points[a][b] for a, b in corners], [(TAIL_CORNER[0] + 24 * a, TAIL_CORNER[1] + 8 * b) for a, b in corners], inside=(0, rings[i][1], (rings[i][0] + rings[i + 1][0]) / 2),
                     island="tail", attrs=[(a * 1.0, b * 0.35, np.cos(turns[b])) for a, b in corners])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 2, 0))
    neck = model.bone("neck", "body", NECK_PIVOT)
    head = model.bone("head", "neck", HEAD_PIVOT)
    jaw = model.bone("jaw", "head", JAW_PIVOT)
    add_carapace(body), add_belly(body), add_tail(body)
    tubes = {"neck": neck_tube(), "head": head_tube(), "jaw": jaw_tube()}
    tubes["neck"].add(neck, "neck", pairs(range(5)), pairs(range(6)))
    add_head(head, tubes["head"])
    add_jaw(jaw, tubes["jaw"])
    far = model.far
    for name in ("body", "neck", "head", "jaw"):
        far[name] = Mesh()
    add_carapace(far["body"], far=True), add_belly(far["body"], far=True)
    tubes["neck"].add(far["neck"], "neck", ((1, 4),), ((0, 2), (2, 3), (3, 5)), far=True)
    add_head(far["head"], tubes["head"], far=True)
    add_jaw(far["jaw"], tubes["jaw"], far=True)
    for side in (1, -1):
        add_eye(head, side), add_eye(far["head"], side, far=True)
    for name, side in (("right", 1), ("left", -1)):
        inner = model.bone(f"flipper_{name}", "body", flipped(SHOULDER, side))
        outer = model.bone(f"flipper_{name}_tip", f"flipper_{name}", flipped(WRIST, side))
        rear = model.bone(f"rear_flipper_{name}", "body", flipped(HIP, side))
        last = len(FRONT) - 1
        FRONT_FLIPPER.add(inner, "flipper", side, range(FRONT_JOINT + 1), side == 1)
        FRONT_FLIPPER.add(outer, "flipper", side, range(FRONT_JOINT, last + 1), side == 1, sleeve=True)
        FRONT_FLIPPER.claw(outer, side, 4.15, 0.42, 0.11), FRONT_FLIPPER.claw(outer, side, 5.35, 0.28, 0.08)
        REAR_FLIPPER.add(rear, "rear", side, range(len(REAR)), side == 1)
        for bone, flipper, island, stations in ((f"flipper_{name}", FRONT_FLIPPER, "flipper", (0, FRONT_JOINT)), (f"flipper_{name}_tip", FRONT_FLIPPER, "flipper", (FRONT_JOINT, 5, 7, last)),
                                                (f"rear_flipper_{name}", REAR_FLIPPER, "rear", (1, 3, 5))):
            far[bone] = Mesh()
            flipper.add(far[bone], island, side, stations, False, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

CREAM, DARK = np.array((234, 214, 164.0)), np.array((50, 36, 33.0))


def tiles(x, y, seeds):
    """The tiles nearest to each seed: which one a point is in, and how far it is from the tile's border."""
    seeds = np.asarray(seeds, float)
    distance = np.hypot(x[..., None] - seeds[:, 0], y[..., None] - seeds[:, 1])
    owner = distance.argmin(axis=-1)
    own = np.take_along_axis(distance, owner[..., None], axis=-1)
    apart = np.linalg.norm(seeds[owner][..., None, :] - seeds, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        border = np.where(apart > 1e-9, (distance ** 2 - own ** 2) / (2 * apart), np.inf)
    return owner, border.min(axis=-1), own[..., 0]


def inside_polygon(x, y, corners):
    result = np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(corners, np.roll(corners, -1, axis=0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            result ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return result


def shell_seams():
    """Seams of the right half, in the flat layout; the left has the same. And the scutes between them."""
    ridge, vertebral, mid1, mid2, inner, edge = SHELL_FLAT
    fine = [vertebral[2:12], inner]
    covers = [np.array([vertebral[k], mid1[k], mid2[k], inner[k]]) for k in COSTAL_SEAMS]
    covers += [np.array([ridge[k], vertebral[k]]) for k in VERTEBRAL_SEAMS]
    fine += [np.array([inner[k], edge[k] + 0.2 * (edge[k] - inner[k])]) for k in range(1, 14)]
    scutes = []
    for a, b in ((0, 4), (4, 6), (6, 8), (8, 10), (10, 13)):
        half = [ridge[a], *vertebral[a:b + 1], ridge[b]]
        scutes.append(np.array(half + [p * (1, -1) for p in half[::-1]]))
    for a, b in ((2, 5), (5, 7), (7, 9), (9, 11)):
        outline = list(vertebral[a:b + 1]) + ([mid1[b], mid2[b]] if b < 11 else []) + list(inner[a:b + 1][::-1]) + ([mid2[a], mid1[a]] if a > 2 else [])
        scutes.append(np.array(outline))
    return fine, covers, scutes


def saw(m):
    """How far, in units, the edge of the rim is cut back: behind the middle each marginal ends in a tooth, longer towards the tail."""
    share = m % 1.0
    return np.interp(m, (4.5, 7, 9, 13), (0.0, 0.17, 0.34, 0.40)) * (1 - share) ** 1.15


def rays(turn, away, x, y, seed, fineness):
    """Flames that point away from the oldest place of a scute, 0..1. Each growth zone has its own, so none runs from the middle to
    the edge; they are taken round a circle, so that there is no jump behind, and in the middle they give way to blotches."""
    zone = away / 1.25 + 0.7 * noise(x / 0.8, y / 0.8, 27)
    inner = np.floor(zone)
    size = fineness * (0.55 + 0.45 * np.minimum(away, 2.0))
    ring = lambda n: noise(np.cos(turn) * size + 5.3 * n + 11 * seed, np.sin(turn) * size + 3.7 * n + 7 * seed, 21)
    flames = mix(ring(inner)[..., None], ring(inner + 1)[..., None], step(0.35, 0.65, zone - inner))[..., 0]
    blotches = noise(x / 0.50 + 3 * seed, y / 0.40, 22)
    return mix(blotches[..., None], flames[..., None], 0.86 * step(0.10, 0.60, away))[..., 0]


def paint_shell(attrs):
    """Tortoiseshell: amber, with flames of red-brown and black that spread from the oldest place of each scute."""
    p, q, e, m, _ = (attrs[..., i] for i in range(5))
    half = np.abs(q)
    lines, covers, scutes = shell_seams()
    seam, edge, behind = (np.full(p.shape, 9.0) for _ in range(3))
    for line in lines:
        seam = np.minimum(seam, polyline_distance(p, half, line)[0])
    for line in covers:
        way = polyline_distance(p, half, line)[0]
        after = p > np.interp(half, line[:, 1], line[:, 0])
        edge, behind = np.minimum(edge, np.where(after, 9.0, way)), np.minimum(behind, np.where(after, way, 9.0))
    # The marginals are painted like small scutes whose oldest place is at the back of their outer edge.
    number = np.clip(np.floor(m), 0, 12).astype(int)
    owner = 20.0 + number + 50 * (q < 0)
    corner = SHELL_FLAT[5][np.minimum(number + 1, 13)]
    marginal = np.ones(p.shape, bool)
    dx, dy = p - corner[..., 0], half - corner[..., 1]
    for index, corners in enumerate(scutes):
        hit = inside_polygon(p, half, corners)
        # New horn grows round the oldest place, which lies near the hind edge and, on the costals, towards the ridge.
        middle = corners.mean(axis=0) * (1, 1 if index >= 5 else 0) + ((0.55, -0.75) if index >= 5 else (0.60, 0))
        owner = np.where(hit, index + (50 * (q < 0) if index >= 5 else 0), owner)
        dx, dy = np.where(hit, p - middle[0], dx), np.where(hit, (half if index >= 5 else q) - middle[1], dy)
        marginal &= ~hit
    turn, away = np.arctan2(dy, dx), np.hypot(dx, dy)
    chance = cell_random(owner, 3, 17)
    cloud = noise(p / 1.3 + 9, q / 1.3 + 9, 3)
    colour = ramp(cloud, [0.15, 0.5, 0.85], [(176, 112, 44), (202, 140, 58), (220, 166, 80)])
    colour = colour * (0.95 + 0.10 * chance)[..., None]
    broad, fine = rays(turn, away, p, q, 1 + chance, 2.9), rays(turn, away, p, q, 5 + chance, 5.0)
    shade = 0.62 * broad + 0.38 * fine + 0.05 * step(0.4, 2.2, away) + 0.05 * (chance - 0.5)
    colour = mix(colour, (142, 72, 34), 0.85 * step(0.440, 0.485, shade))
    colour = mix(colour, (92, 44, 28), 0.85 * step(0.490, 0.530, shade))
    colour = mix(colour, (52, 32, 27), 0.90 * step(0.535, 0.590, shade))
    # A marginal: a dark wedge in front, which fades to amber towards its tooth.
    share = m % 1.0
    wedge = step(0.80, 0.56, share + 0.80 * (noise(p / 0.36, q / 0.36, 33) - 0.5) + 0.30 * (chance - 0.5) + 0.15 * step(0.5, 0.0, e))
    plain = mix(np.full(colour.shape, (212, 154, 72.0)), (180, 112, 48), cloud)
    colour = np.where(marginal[..., None], mix(plain, (56, 34, 28), 0.92 * wedge), colour)
    # The seams between scutes side by side; then the overlapping edges: thin, clear horn, and the shadow it throws on the next.
    colour = mix(colour, (70, 42, 30), 0.35 * step(0.17, 0.08, seam))
    colour = mix(colour, (216, 168, 96), 0.75 * step(0.060, 0.030, seam))
    colour = mix(colour, (222, 172, 92), 0.70 * step(0.15, 0.05, edge))
    colour = mix(colour, (42, 27, 24), 0.80 * step(0.20, 0.03, behind))
    rim = e - saw(m)
    colour = mix(colour, (222, 176, 104), 0.70 * marginal * step(0.13, 0.05, rim))
    return colour, (rim > 0) | ~marginal


def wrinkles(x, y, seed, size=0.3):
    """Fine folds of skin, as a factor on the colour."""
    wide = np.abs(noise(x / (size * 1.1), y / (size * 1.9), seed) - 0.5)
    across = np.abs(noise(x / (size * 1.6), y / size, seed + 1) - 0.5)
    fold = np.maximum(step(0.11, 0.03, wide), 0.7 * step(0.09, 0.02, across))
    return 1.02 - 0.12 * fold + 0.10 * (noise(x / 0.9, y / 0.9, seed + 2) - 0.5)


def paint_belly(attrs):
    p, q, band, m, e, x, z = (attrs[..., i] for i in range(7))
    cloud = noise(p / 1.3, q / 1.3, 71)
    colour = mix(np.full((*p.shape, 3), (232, 200, 124.0)), (222, 172, 88), 0.20 + 0.70 * cloud * step(4.6, 1.2, q))
    # Seams of the plastron: along the middle and between its six pairs of scutes; at the sides four inframarginals.
    seam = np.where(band < 2.05, np.abs(q), 9.0)
    for at, bend in ((-4.05, 0.35), (-2.75, 0.10), (-1.00, 0.05), (1.00, 0.10), (2.72, 0.30)):
        seam = np.minimum(seam, np.where(band < 2.0, np.abs(z - at - bend * np.minimum(x, 2.0) / 2), 9.0))
    side = (m > 3.4) & (m < 9.0)
    seam = np.minimum(seam, np.where(side, 0.55 * np.abs(band - 2.0), 9.0))
    for at in (3.6, 4.8, 6.0, 7.2, 8.5):
        seam = np.minimum(seam, np.where((band > 2) & (band < 3), 1.35 * np.abs(m - at), 9.0))
    colour = mix(colour, (164, 108, 52), 0.75 * step(0.070, 0.030, seam))
    skin = np.where((band > 2) & ~side, 1.0, 0.0)
    folds = np.full((*p.shape, 3), (222, 200, 154.0)) * wrinkles(p, q, 75)[..., None]
    colour = mix(colour, folds, skin * step(3.05, 2.95, band))
    # Under the rim: yellow, with a dark blotch on the front half of every marginal.
    under, share = band > 3, m % 1.0
    blotch = step(0.62, 0.42, share + 0.45 * (noise(p / 0.35, q / 0.35, 77) - 0.5)) * step(0.62, 0.40, e)
    colour = np.where(under[..., None], mix(colour, (84, 50, 34), 0.80 * blotch), colour)
    colour = np.where(under[..., None], mix(colour, (188, 136, 70), 0.7 * step(0.10, 0.04, np.abs(m - np.round(m)) * 1.4)), colour)
    return colour


def paint_neck(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    down = step(3.0, 1.45, y)
    colour = ramp(down, [0, 0.25, 0.55, 1], [(96, 78, 66), (142, 118, 92), (206, 182, 138), (236, 218, 176)])
    colour = colour * wrinkles(p, s, 81, 0.24)[..., None]
    knobs = noise(p / 0.2, s / 0.2, 83)
    return mix(colour, (74, 56, 48), 0.55 * step(0.60, 0.76, knobs) * step(0.70, 0.15, down))


# Scales of the head's right half: z, and the arc from the middle of the crown. Two pairs of prefrontals, the frontal and
# the large frontoparietal in the middle, the supraoculars, the parietals; then those behind the eye and of the cheek.
CROWN = [(-9.62, 0.17), (-9.20, 0.25), (-8.80, 0.0), (-8.24, 0.0), (-8.62, 0.52), (-8.02, 0.62), (-7.66, 0.16), (-7.46, 0.66), (-7.20, 0.12), (-7.02, 0.60)]
CHEEK = [(-8.14, 1.06), (-8.08, 1.46), (-8.18, 1.84), (-7.66, 1.04), (-7.62, 1.46), (-7.72, 1.88), (-7.20, 1.02), (-7.18, 1.46), (-7.26, 1.90), (-8.60, 1.94),
         (-9.06, 1.02), (-9.00, 1.56), (-8.36, 2.24), (-7.96, 2.28), (-7.52, 2.30), (-7.10, 2.30), (-8.10, 2.66), (-7.60, 2.70), (-8.5, 2.6)]


def horn(y, z, s, seed):
    """The beak: yellowish horn, browner above, with dark streaks downwards."""
    streak = noise(z / 0.16, s / 0.8, seed)
    colour = ramp(y, [1.3, 1.9, 2.7], [(234, 206, 146), (222, 176, 104), (186, 128, 72)])
    return mix(colour * (0.95 + 0.10 * noise(z / 0.1, s / 0.6, seed + 1))[..., None], (74, 46, 36), 0.75 * step(0.58, 0.70, streak) * step(1.50, 1.85, y))


def paint_head(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    seeds = np.array(CROWN + [(a, -b) for a, b in CROWN if b > 0] + CHEEK)
    owner, border, near = tiles(z, s, seeds)
    chance = cell_random(owner, 5, 91)
    cheek = step(0.95, 2.0, s)
    # Dark scales in a pale net; down the cheek the net widens until only blotches are left.
    pale = mix(np.full((*p.shape, 3), (226, 190, 124.0)), (236, 212, 158), cheek)
    dark = mix(np.full((*p.shape, 3), DARK), (74, 46, 36), 0.7 * chance)
    dark = mix(dark, (112, 70, 46), 0.45 * step(0.16, 0.06, border))
    width = 0.022 + 0.085 * cheek + 0.02 * noise(z * 5, s * 5, 92)
    colour = mix(dark, pale, step(width + 0.035, width, border))
    colour = mix(colour, CREAM * (0.98 + 0.08 * noise(z * 4, s * 4, 93))[..., None], step(1.95, 2.30, s + 0.35 * step(-8.1, -8.6, z)))
    colour = mix(colour, ramp(step(2.9, 1.6, y), [0, 0.5, 1], [(136, 112, 88), (206, 182, 138), (234, 214, 170)]) * wrinkles(z, s, 97, 0.24)[..., None], 0.85 * step(-7.34, -7.12, z + 0.16 * (chance - 0.5)))  # into the skin of the neck
    # The horn begins before the eye, in a line that falls back towards the corner of the mouth.
    front = -9.34 - 0.24 * step(2.1, 2.7, y) + 0.62 * step(2.15, 1.75, y)
    beak = step(front + 0.03, front - 0.03, z)
    colour = mix(colour, horn(y, z, s, 95), beak)
    colour = mix(colour, (150, 100, 60), 0.55 * step(0.04, 0.0, np.abs(z - front)) * (y < 2.7))
    # Nostrils, high on the front of the beak.
    nostril = np.hypot((z + 9.76) / 1.2, s - 0.18)
    colour = np.where((nostril < 0.055)[..., None], (44, 30, 28), colour)
    return colour


def paint_jaw(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    skin = CREAM * (0.96 + 0.10 * noise(z * 4, s * 4, 101))[..., None]
    colour = mix(skin, horn(y - 0.35, z, s, 103), step(-8.75, -8.90, z + 0.25 * s) * step(0.62, 0.45, s))
    return mix(colour, (134, 92, 58), 0.5 * step(0.05, 0.0, s))


def paint_eye(attrs):
    """Nearly black, with a dull brown iris and a light."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.50, 0.58, 0.80, 0.90], [(14, 13, 16), (58, 42, 34), (76, 56, 42), (34, 26, 24)])
    return np.where(((np.abs(a - 0.24) < 0.13) & (np.abs(b - 0.30) < 0.12))[..., None], (222, 226, 224), colour)


def paint_lid(attrs):
    turn, foot, up = (attrs[..., i] for i in range(3))
    colour = mix(np.full((*turn.shape, 3), (108, 80, 60.0)), (198, 162, 112), foot)
    colour = colour * (0.90 + 0.20 * noise(turn * 2.2, foot * 3, 111))[..., None]
    return mix(colour, (58, 42, 36), 0.8 * step(0.25, 0.05, foot))


def flipper_seeds(flipper, spacing, rim, seed):
    """Large scales in a row along both edges, small ones between them, larger towards the tip."""
    seeds, length = [], flipper.along[-1]
    chord = lambda a: np.interp(a, flipper.along, flipper.chord)
    for edge, inset, stride in ((-1, 0.20, 0.50), (1, 0.27, 0.56)):
        a = rim + 0.1 * edge
        while a < length + 0.4:
            seeds.append((a, edge * (chord(a) / 2 - inset * min(1, chord(a) / 1.2))))
            a += stride
    row, a = 0, 0.0
    while a < length + 0.3:
        gap = spacing * np.interp(a, (0, rim, length), (0.75, 1.0, 1.35))
        count = max(1, int(round((chord(a) - (1.1 if a > rim else 0.2)) / gap)))
        for k in range(count):
            c = (k - (count - 1) / 2 + (0.25 if row % 2 else -0.25) * (count > 1)) * gap
            seeds.append((a + 0.10 * (cell_random(row, k, seed) - 0.5), c + 0.10 * (cell_random(row, k, seed + 1) - 0.5)))
        a += 0.86 * gap
        row += 1
    return seeds


def paint_flipper(attrs, flipper, spacing, rim, seed):
    a, c, chord, below = (attrs[..., i] for i in range(4))
    under = below > 0.5
    owner, border, _ = tiles(a, c, flipper_seeds(flipper, spacing, rim, seed))
    chance = cell_random(owner, 7, seed + 5)
    to_edge = np.maximum(chord / 2 - np.abs(c), 0)
    behind = step(0.55, 0.0, chord / 2 - c)
    length = flipper.along[-1]
    # Above: nearly black scales in a narrow, pale net, yellow at the edges.
    scale = mix(np.full((*a.shape, 3), DARK), (76, 50, 40), chance)
    scale = mix(scale, (98, 66, 48), 0.40 * step(0.15, 0.06, border))
    net = mix(np.full((*a.shape, 3), (190, 162, 118.0)), (228, 198, 140), step(0, length, a))
    top = mix(scale, net, step(0.060, 0.028, border))
    skin = np.full((*a.shape, 3), (134, 110, 88.0)) * wrinkles(a, c, seed + 9)[..., None]  # bare, folded skin at the root
    top = mix(top, skin, 0.85 * step(rim * 0.80, rim * 0.35, a + 0.25 * noise(a * 3, c * 3, seed + 11)))
    top = mix(top, (230, 190, 112), 0.85 * step(0.13, 0.05, to_edge))
    # Below: cream to yellow, with dark scales only along the edges and at the tip.
    bottom = mix(np.full((*a.shape, 3), CREAM), (228, 192, 120), 0.7 * noise(a / 0.8, c / 0.8, seed + 13))
    bottom = mix(bottom, (200, 160, 98), 0.45 * step(0.05, 0.02, border) * step(rim * 0.7, rim * 1.2, a))
    reach = np.maximum(step(0.55, 0.36, to_edge) * step(rim * 0.8, rim * 1.5, a), step(0.80, 1.0, a / length + 0.10 * behind))
    bottom = mix(bottom, mix(np.full((*a.shape, 3), (72, 46, 38.0)), (104, 68, 48), chance), 0.85 * reach * step(0.08, 0.13, border) * (chance > 0.35))
    bottom = mix(bottom, bottom * wrinkles(a, c, seed + 15)[..., None], step(rim * 1.1, rim * 0.6, a))
    return np.where(under[..., None], bottom, top)


def paint_tail(attrs):
    along, turn, up = (attrs[..., i] for i in range(3))
    colour = ramp(up, [-0.8, 0.2, 0.9], [(232, 206, 150), (190, 158, 114), (112, 84, 64)])
    return colour * wrinkles(along * 1.1, turn, 121, 0.24)[..., None]


PAINTERS = {"shell": paint_shell, "belly": paint_belly, "neck": paint_neck, "head": paint_head, "jaw": paint_jaw, "eye": paint_eye, "lid": paint_lid, "tail": paint_tail,
            "flipper": lambda m: paint_flipper(m, FRONT_FLIPPER, 0.50, 2.2, 131), "rear": lambda m: paint_flipper(m, REAR_FLIPPER, 0.46, 1.4, 151)}


def paint(model):
    colour, alpha, cut = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool), np.zeros((HEIGHT, WIDTH), bool)
    x, y, w, h = PATCH["mouth"]
    colour[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), [0, 0.35, 0.6, 1], [(96, 54, 50), (150, 92, 82), (176, 118, 102), (190, 134, 116)])[:, None]
    alpha[y:y + h, x:x + w] = True
    x, y, w, h = PATCH["claw"]
    colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), [0, 1], [(150, 112, 76), (226, 206, 170)])[:, None], True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part, solid = np.zeros_like(colour), np.ones((HEIGHT, WIDTH), bool)
        painted = painter(attrs[mask])
        if isinstance(painted, tuple):
            painted, solid[mask] = painted
        part[mask] = painted
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
        cut |= ~solid
    # What the teeth of the rim leave out has no colour spilled into it either.
    outside = alpha & ~cut
    if cut.any():
        mask, _ = paintkit.bake(model.faces(), "shell", WIDTH, HEIGHT)
        outside &= ~(paintkit.grow(mask, 2) & ~mask & paintkit.grow(cut, 3))
    return colour, outside


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = model.faces()
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        if uvs.min() < 0 or uvs[:, 0].max() > WIDTH or uvs[:, 1].max() > HEIGHT:
            raise ValueError(f"{face.island} leaves the texture: {uvs.min(axis=0)} to {uvs.max(axis=0)}")
    if count.max() > 1:
        raise ValueError(f"{int((count > 1).sum())} texels are claimed by two parts, at {np.argwhere(count > 1)[:3, ::-1].tolist()}")


# ---------------------------------------------------------------------------------------------
# Animations. A flipper's movement is given for the right one in the space of the resting animal: raised by some
# degrees, swung forward by some, its leading edge turned up by some. The left one mirrors it.

def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


UP = np.array([0.0, 1.0, 0.0])
SPAN = {"flipper": unit(np.subtract(FRONT_FLIPPER.middle[6], SHOULDER) * (1, 0, 1)), "flipper_tip": unit((FRONT_FLIPPER.middle[7] - FRONT_FLIPPER.middle[3]) * (1, 0, 1)),
        "rear": unit((REAR_FLIPPER.middle[4] - REAR_FLIPPER.middle[0]) * (1, 0, 1))}


# The blade bends about the line across the wrist, so that the edges of its two pieces stay together.
HINGE = {part: np.cross(span, UP) for part, span in SPAN.items()} | {"flipper_tip": unit(FRONT_FLIPPER.trail[FRONT_JOINT] - FRONT_FLIPPER.lead[FRONT_JOINT])}


def pose(part, raised=0.0, forward=0.0, twist=0.0):
    """Twisted about its own length first, then raised, then swung."""
    return about(UP, forward) @ about(HINGE[part], raised) @ about(SPAN[part], twist)


def move(clip, side, bone, part, function):
    """`function` gives for a phase what `pose` takes."""
    sign = 1 if side == "right" else -1
    name = {"flipper": f"flipper_{side}", "flipper_tip": f"flipper_{side}_tip", "rear": f"rear_flipper_{side}"}[bone]
    clip.rotate(name, lambda phase: angles(pose(part, *function(phase))) * (1, sign, sign))


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water or resting: the flippers scull a little, not quite together, and the head looks about.
    idle = animkit.Clip(6.0, 24)
    idle.track("body", "position", lambda phase: (0, 0.10 * sine(phase, 1), 0))
    idle.rotate("body", lambda phase: (0.8 * sine(phase, 1, 60), 0, 0.9 * sine(phase, 1, 20)))
    idle.rotate("neck", lambda phase: (1.5 * sine(phase, 1, 90), 3.0 * sine(phase, 1, 30), 0))
    idle.rotate("head", lambda phase: (1.5 * sine(phase, 1, 150), 4.0 * sine(phase, 1, 70), 0))
    for side, late in (("right", 0), ("left", 35)):
        move(idle, side, "flipper", "flipper", lambda phase, l=late: (-7 + 4.5 * sine(phase, 1, l), -12 + 3 * sine(phase, 1, l + 70), 5 * sine(phase, 1, l + 90)))
        move(idle, side, "flipper_tip", "flipper_tip", lambda phase, l=late: (-3 + 5 * sine(phase, 1, l + 60),))
        move(idle, side, "rear", "rear", lambda phase, l=late: (-6 + 3 * sine(phase, 1, l + 180), 3 * sine(phase, 1, l + 120), 0))
    clips["idle"] = idle

    # Flying under water. Both flippers beat together: down and forward with the leading edge low, then up and back with
    # it high, so that both strokes drive the animal ahead. The tips bend behind the movement.
    def flight(length, steps, strength):
        clip = animkit.Clip(length, steps)

        def beat(phase, late=0.0):
            """1 at the top, -1 at the bottom; the way down takes 45 % of the time. And the speed, -1 to 1."""
            at = (phase - late) % 1.0
            turn = np.pi * at / 0.45 if at < 0.45 else np.pi * (1 + (at - 0.45) / 0.55)
            return np.cos(turn), -np.sin(turn)
        for side in ("right", "left"):
            def root(phase):
                height_, speed = beat(phase)
                return -3 + 31 * strength * height_, -5 - 11 * strength * height_, 21 * strength * speed

            def tip(phase):
                height_, speed = beat(phase, 0.07)
                return (-5 - 21 * strength * speed - 4 * height_,)
            move(clip, side, "flipper", "flipper", root)
            move(clip, side, "flipper_tip", "flipper_tip", tip)
            sign = 1 if side == "right" else -1
            move(clip, side, "rear", "rear", lambda phase, s=sign: (-4 + 5 * strength * beat(phase, 0.2)[0], 2 + 2 * sine(phase, 1, 60 + 40 * s), -3 * beat(phase, 0.25)[1]))
        # Pressing down lifts the body, and its front first.
        clip.track("body", "position", lambda phase: (0, -0.34 * strength * beat(phase, 0.08)[0], -0.10 * strength * beat(phase, 0.12)[1] * -1))
        clip.rotate("body", lambda phase: (2.8 * strength * beat(phase, -0.06)[1], 0, 0))
        clip.rotate("neck", lambda phase: (-1.5 * strength * beat(phase, -0.06)[1] - 1, 0, 0))
        clip.rotate("head", lambda phase: (-1.5 * strength * beat(phase, -0.04)[1] + 1, 0, 0))
        return clip
    clips["swim"] = flight(3.0, 30, 1.0)
    clips["dart"] = flight(1.0, 24, 1.28)

    # On the beach. A front flipper and the opposite rear one are swung ahead together, a little above the sand, then press down
    # and push back, while the other two do the opposite. The shell is heaved forward and drags on its plastron.
    crawl = animkit.Clip(2.4, 32)

    def stride(phase, begin):
        """1 in front, -1 behind; and how high the limb is lifted on the way there, which takes 40 % of the time."""
        at = (phase - begin) % 1.0
        if at < 0.40:
            return -np.cos(np.pi * at / 0.40), np.sin(np.pi * at / 0.40)
        return np.cos(np.pi * (at - 0.40) / 0.60), 0.0
    for side, begin in (("left", 0.0), ("right", 0.5)):
        def front(phase, begin=begin):
            reach, lift = stride(phase, begin)
            return -3.8 + 13 * lift, 0 + 21 * reach, 6 * reach + 8 * lift

        def blade(phase, begin=begin):
            reach, lift = stride(phase, begin + 0.05)
            return 2 - 10 * lift, 4 * reach
        move(crawl, side, "flipper", "flipper", front)
        move(crawl, side, "flipper_tip", "flipper_tip", blade)
        other = "right" if side == "left" else "left"

        def rear(phase, begin=begin):
            reach, lift = stride(phase, begin + 0.06)
            return -4.5 + 9 * lift, 6 + 12 * reach, 0
        move(crawl, other, "rear", "rear", rear)
    crawl.track("body", "position", lambda phase: (0, -0.19 + 0.10 * (0.5 - 0.5 * sine(phase, 2, 60)), -0.16 * sine(phase, 2, 20)))
    crawl.rotate("body", lambda phase: (-1.4 + 1.0 * sine(phase, 2, 60), 3.0 * sine(phase, 1, 100), 1.6 * sine(phase, 1, 60)))
    crawl.rotate("neck", lambda phase: (-5 + 2.5 * sine(phase, 2, 120), -2.0 * sine(phase, 1, 100), 0))
    crawl.rotate("head", lambda phase: (3 + 2.0 * sine(phase, 2, 160), -1.5 * sine(phase, 1, 100), 0))
    clips["crawl"] = crawl

    # Asleep on the sea floor, or sitting still on the beach: the plastron and all four flippers lie on the ground, which is
    # y = 0, and the chin just above it. Only breathing moves it: the shoulders rise a little, the head a little more.
    rest = animkit.Clip(6.0, 24)

    def breath(phase):
        return 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    rest.track("body", "position", lambda phase: (0, -0.25 + 0.03 * breath(phase), 0))
    rest.rotate("body", lambda phase: (-0.35 * breath(phase), 0, 0))
    rest.rotate("neck", lambda phase: (9 - 1.0 * breath(phase), 0, 0))
    rest.rotate("head", lambda phase: (2 - 1.0 * breath(phase), 0, 0))
    for side in ("right", "left"):
        # The arms slope down from the shoulders, and the blades are bent back up until they lie flat.
        move(rest, side, "flipper", "flipper", lambda phase: (-18 - 0.5 * breath(phase), -14, -9))
        move(rest, side, "flipper_tip", "flipper_tip", lambda phase: (19,))
        move(rest, side, "rear", "rear", lambda phase: (-9, -4, 0))
    clips["rest"] = rest

    # Biting, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (27, 0, 0))
    clips["gape"] = gape
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    turtle = build()
    print(f"{len(turtle.faces())} faces, {turtle.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", turtle.json(bounds=(2, 1.5, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(turtle) if args.layout else paint(turtle)))
    check_layout(turtle)
