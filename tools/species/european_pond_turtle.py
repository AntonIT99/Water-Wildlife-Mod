"""European pond turtle (Emys orbicularis): model, texture and animations.

    python tools/species/european_pond_turtle.py            writes the three asset files
    python tools/species/european_pond_turtle.py --layout   writes a texture that shows the layout instead

An adult with a straight carapace length of 14 cm at real size, 16 units to the block, so 2.24 units from the nuchal to
the supracaudal scutes; head, neck and tail come on top. The middle of the carapace is x = 0, z = 0. It stands on its feet
at y = 0 with the plastron 1.4 cm above the ground.

All numbers here are centimetres; `put` turns them into units. The corners of the shell lie on closed lines round the
animal, which are seams of the scutes, and eleven spokes on each side cross them: 5 vertebrals, 4 pairs of costals, and
a small nuchal with 12 pairs of marginals, which are only painted. Proportions from photos: shell 0.76 as broad as long, broadest
behind the middle, 0.41 as high; head a fifth of the shell long; tail half as long as the shell.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "european_pond_turtle"
WIDTH, HEIGHT = 256, 256
CM = 0.16  # units
UP = np.array([0.0, 1.0, 0.0])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def flipped(point, side):
    return np.asarray(point, float) * (side, 1, 1)


def pairs(values):
    values = list(values)
    return list(zip(values, values[1:]))


def put(mesh, points, uvs, inside=None, **more):
    """Adds a face given in centimetres."""
    if inside is not None:
        inside = np.asarray(inside, float) * CM
    mesh.add([np.asarray(p, float) * CM for p in points], uvs, inside=inside, **more)


# ---------------------------------------------------------------------------------------------
# Carapace. Every list has one entry per spoke, 0 in the middle of the front, 10 in the middle of the back.

EDGE = np.array([(0, 4.72, -7.00), (1.60, 4.55, -6.88), (3.50, 3.86, -5.85), (4.55, 3.15, -3.95), (4.98, 2.78, -1.95), (5.22, 2.62, 0.05),
                 (5.32, 2.60, 2.00), (5.10, 2.68, 3.85), (4.25, 2.86, 5.45), (2.45, 3.04, 6.65), (0, 3.14, 7.00)])
# Seam between the marginals and the scutes within: x, z.
INNER = np.array([(0, -5.85), (1.60, -5.85), (3.00, -4.75), (3.75, -3.25), (4.12, -1.60), (4.32, 0.15), (4.38, 1.85), (4.15, 3.40), (3.42, 4.70),
                  (1.90, 5.65), (0, 5.95)])
# Seam round the vertebrals: x, z. Its widest places, where the seams of the costals begin, are odd, its narrowest even.
VERTEBRAL = np.array([(0, -5.85), (1.60, -5.85), (1.15, -3.55), (1.68, -2.35), (1.18, -0.95), (1.72, 0.45), (1.15, 1.85), (1.58, 3.05), (0.95, 4.15),
                      (1.90, 5.65), (0, 5.95)])
RIDGE = np.array([-5.85, -5.00, -3.62, -2.35, -0.95, 0.45, 1.88, 3.05, 4.22, 5.20, 5.95])
MIDLINE = ((-7.00, -5.85, -5.0, -3.6, -2.35, -0.95, 0.45, 1.9, 3.05, 4.2, 5.2, 5.95, 7.0),
           (4.72, 5.40, 5.90, 6.48, 6.78, 6.95, 6.98, 6.90, 6.65, 6.12, 5.35, 4.52, 3.14))
VAULT = ((0, 0.18, 0.34, 0.5, 0.66, 0.82, 0.92, 1.0), (1.0, 0.98, 0.92, 0.82, 0.65, 0.38, 0.18, 0.0))  # height over the width


def height(x, z):
    out = np.interp(z, EDGE[1:, 2], EDGE[1:, 0])
    rim = np.interp(z, EDGE[1:, 2], EDGE[1:, 1])
    return rim + (np.interp(z, *MIDLINE) - rim) * np.interp(np.abs(x) / max(out, 1e-6), *VAULT)


def carapace_lines():
    """The closed lines from the ridge outwards, each 11 points of the right side."""
    place = lambda row: np.array([(x, height(x, z), z) for x, z in row])
    return [place([(0, z) for z in RIDGE]), place(VERTEBRAL), place(VERTEBRAL + 0.52 * (INNER - VERTEBRAL)), place(INNER), EDGE.copy()]


def spread(lines):
    """Lays closed lines out flat, spoke by spoke, so that slopes get as many texels as level places: centimetres along
    the animal and across it."""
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
SHELL_DENSITY = 9.4
SHELL_ORIGIN = np.array([78.0, 70.0])  # texel of the middle of the shell; the right side is above it
FAR_SPOKES = (0, 1, 3, 5, 7, 9, 10)


def add_carapace(mesh, far=False):
    bands, spokes = (((0, 1), (1, 3), (3, 4)), FAR_SPOKES) if far else (pairs(range(5)), range(11))
    for a, b in bands:
        for k, m in pairs(spokes):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(SHELL[i][j], side) for i, j in corners],
                    [SHELL_ORIGIN + np.array([SHELL_FLAT[i][j][0], -side * SHELL_FLAT[i][j][1]]) * SHELL_DENSITY for i, j in corners],
                    inside=(0, 1.0, 0.2), island="shell", mirrored=far,
                    attrs=[(SHELL_FLAT[i][j][0], side * SHELL_FLAT[i][j][1], np.linalg.norm(SHELL_FLAT[i][j] - SHELL_FLAT[4][j]), j) for i, j in corners])


# ---------------------------------------------------------------------------------------------
# Underside: from the rim in to the bridge, or to the bare skin in front and behind, and from there to the plastron.

PLASTRON = np.array([(0, 1.95, -6.25), (1.75, 1.85, -6.00), (2.90, 1.62, -4.85), (3.50, 1.46, -3.20), (3.72, 1.40, -1.50), (3.78, 1.40, 0.10),
                     (3.72, 1.40, 1.70), (3.45, 1.42, 3.25), (2.85, 1.50, 4.70), (1.70, 1.66, 5.95), (0, 1.70, 5.65)])
UNDER = np.array([(0, 3.70, -4.90), (1.90, 3.50, -4.90), (3.10, 3.00, -4.10), (4.15, 2.30, -3.30), (4.52, 2.08, -1.70), (4.70, 2.02, 0.10),
                  (4.66, 2.02, 1.80), (4.15, 2.20, 3.30), (3.20, 2.55, 4.30), (1.80, 2.80, 4.95), (0, 2.85, 5.00)])
STRIP_ALONG = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff((EDGE + PLASTRON) / 2, axis=0), axis=1))])
STRIP_WIDE = np.stack([np.zeros(11), np.linalg.norm(UNDER - EDGE, axis=1), np.linalg.norm(UNDER - EDGE, axis=1) + np.linalg.norm(PLASTRON - UNDER, axis=1)])
STRIP_CORNER, STRIP_DENSITY = (4, 210), 7.4
PLASTRON_ORIGIN, PLASTRON_DENSITY = (54, 173), 8.0


def add_belly(mesh, far=False):
    spokes = FAR_SPOKES if far else range(11)
    lines = [EDGE, UNDER, PLASTRON]
    for k, m in pairs(spokes):
        for a, b in ((0, 2),) if far else ((0, 1), (1, 2)):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(lines[i][j], side) for i, j in corners],
                    [(STRIP_CORNER[0] + STRIP_ALONG[j] * STRIP_DENSITY, STRIP_CORNER[1] + STRIP_WIDE[i][j] * STRIP_DENSITY) for i, j in corners],
                    inside=(0, 4.0, 0), island="bridge", mirrored=far or side == -1,
                    attrs=[(j, STRIP_ALONG[j], STRIP_WIDE[i][j], i) for i, j in corners])
        corners = [(PLASTRON[k], 1), (PLASTRON[m], 1), (PLASTRON[m], -1), (PLASTRON[k], -1)]
        points = [flipped(p, side) for p, side in corners]
        put(mesh, points, [(PLASTRON_ORIGIN[0] + p[2] * PLASTRON_DENSITY, PLASTRON_ORIGIN[1] + p[0] * PLASTRON_DENSITY) for p in points],
            outward=(0, -1, 0), island="plastron", mirrored=far, attrs=[(p[2], p[0]) for p in points])


# ---------------------------------------------------------------------------------------------
# Neck, head, jaw and tail: rings across the animal, of which the right half is given from the top to the bottom.

class Tube:
    """A skin over half rings with its texture unrolled: along the animal by the way between the rings, round it
    by the arc from the point `anchor`."""

    def __init__(self, rings, density, corner, anchor):
        self.rings = [np.asarray(ring, float) for ring in rings]
        self.top = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]) for r in self.rings]
        self.arc = [a - a[min(anchor, len(a) - 1)] for a in self.top]
        steps = [np.linalg.norm(b[:anchor + 1].mean(axis=0) - a[:anchor + 1].mean(axis=0)) for a, b in pairs(self.rings)]
        self.along = np.concatenate([[0], np.cumsum(steps)])
        self.density = density
        self.corner = np.asarray(corner, float) + (0, -min(a[0] for a in self.arc) * density)

    def uv(self, i, k):
        return self.corner + np.array([self.along[i], self.arc[i][k]]) * self.density

    def add(self, mesh, island, segments, sectors, far=False):
        """`segments` and `sectors` are pairs of rings and of points in a ring."""
        for i, j in segments:
            centre = (self.rings[i].mean(axis=0) + self.rings[j].mean(axis=0)) / 2 * (0, 1, 1)
            for a, b in sectors:
                corners = [(i, a), (j, a), (j, b), (i, b)]
                for side in (1, -1):
                    put(mesh, [flipped(self.rings[r][k], side) for r, k in corners], [self.uv(r, k) for r, k in corners], inside=centre,
                        island=island, mirrored=far or side == -1, attrs=[(self.along[r], self.top[r][k], *self.rings[r][k]) for r, k in corners])


def round_rings(table, turns):
    angles = np.radians(turns)
    return [[(np.sin(a) * w, y + np.cos(a) * h, z) for a in angles] for z, y, w, h in table]


#        z     middle  width  height
NECK = [(-5.00, 2.95, 1.42, 1.22), (-6.55, 3.08, 1.30, 1.18), (-7.80, 3.42, 0.98, 0.98), (-9.05, 3.80, 0.82, 0.83)]
TAIL = [(4.90, 2.35, 0.80, 0.70), (8.00, 1.50, 0.40, 0.38), (11.90, 0.55, 0.06, 0.06)]
# From the middle of the crown over its edge and the temple to the edge of the upper jaw; behind the corner of the
# mouth on to the throat. x, y.
HEAD = [(-8.60, [(0, 4.66), (0.64, 4.48), (0.98, 3.98), (0.84, 3.30), (0.42, 2.90), (0, 2.82)]),
        (-9.70, [(0, 4.92), (0.72, 4.76), (1.17, 4.12), (1.03, 3.40), (0.46, 2.95), (0, 2.88)]),
        (-10.55, [(0, 4.90), (0.58, 4.80), (0.90, 4.24), (0.80, 3.54)]),
        (-11.25, [(0, 4.62), (0.36, 4.55), (0.55, 4.14), (0.51, 3.62)]),
        (-11.75, [(0, 4.28), (0.19, 4.24), (0.27, 4.00), (0.22, 3.70)])]
JAW = [(-9.62, [(1.02, 3.42), (0.48, 2.97), (0, 2.90)]),
       (-10.55, [(0.80, 3.55), (0.44, 3.10), (0, 3.02)]),
       (-11.22, [(0.515, 3.63), (0.28, 3.30), (0, 3.24)]),
       (-11.72, [(0.215, 3.70), (0.10, 3.50), (0, 3.47)])]
MOUTH, LIP = 1, 3  # the ring at the corner of the mouth, and the point of a ring that is the edge of the upper jaw
NECK_PIVOT, HEAD_PIVOT, JAW_PIVOT, TAIL_PIVOT = (0, 3.05, -6.50), (0, 3.80, -8.85), (0, 3.42, -9.75), (0, 2.30, 5.40)
MOUTH_PATCH = (230, 58, 12, 10)

rings_of = lambda table: [[(x, y, z) for x, y in row] for z, row in table]
HALF = (0, 45, 90, 135, 180)
NECK_TUBE = Tube(round_rings(NECK, HALF), 11.6, (164, 64), 2)
HEAD_TUBE = Tube(rings_of(HEAD), 17.0, (164, 4), 2)
JAW_TUBE = Tube(rings_of(JAW), 12.0, (228, 4), 0)
TAIL_TUBE = Tube(round_rings(TAIL, (0, 60, 120, 180)), 9.0, (164, 229), 1)


def inside_mouth(place):
    x, y, w, h = MOUTH_PATCH
    return [(x + 2 + u * (w - 4), y + 2 + v * (h - 4)) for u, v in place]


def add_head(mesh, far=False):
    tube = HEAD_TUBE
    if far:
        tube.add(mesh, "head", ((0, MOUTH),), ((0, 1), (1, LIP), (LIP, 5)), far=True)
        tube.add(mesh, "head", ((MOUTH, 3), (3, 4)), ((0, 1), (1, LIP)), far=True)
    else:
        tube.add(mesh, "head", ((0, MOUTH),), pairs(range(6)))
        tube.add(mesh, "head", pairs(range(MOUTH, 5)), pairs(range(LIP + 1)))
        for i, j in pairs(range(MOUTH, 5)):
            a, b = tube.rings[i][LIP], tube.rings[j][LIP]
            put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], inside_mouth([(0, 0.1), (0, 0.3), (1, 0.3), (1, 0.1)]), outward=(0, -1, 0), island="mouth", mirrored=True)
        ring = tube.rings[MOUTH] + (0, 0, 0.02)
        put(mesh, [ring[3], ring[4], flipped(ring[4], -1), flipped(ring[3], -1)], inside_mouth([(0, 0.5), (0.3, 1), (0.7, 1), (1, 0.5)]), outward=(0, 0, -1), island="mouth", mirrored=True)
    tip = tube.rings[-1]
    for side in (1, -1):
        put(mesh, [tip[0], *(flipped(tip[k], side) for k in (1, 2, 3))], [tube.uv(4, k) for k in range(4)], outward=(0, 0, -1), island="head", mirrored=True)
    put(mesh, [tip[0], tip[3], flipped(tip[3], -1)], [tube.uv(4, 0), tube.uv(4, 3), tube.uv(4, 3) - (0.6, 0)], outward=(0, 0, -1), island="head", mirrored=True)


def add_jaw(mesh, far=False):
    tube = JAW_TUBE
    tube.add(mesh, "jaw", ((0, 2), (2, 3)) if far else pairs(range(4)), ((0, 2),) if far else ((0, 1), (1, 2)), far=far)
    if far:
        return
    for i, j in pairs(range(4)):
        a, b = tube.rings[i][0], tube.rings[j][0]
        put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], inside_mouth([(0, 0.7), (0, 0.95), (1, 0.95), (1, 0.7)]), outward=(0, 1, 0), island="mouth", mirrored=True)
    tip = tube.rings[-1]
    put(mesh, [tip[0], tip[2], flipped(tip[0], -1)], [tube.uv(3, 0), tube.uv(3, 2), tube.uv(3, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)


# The eye looks to the side, a little ahead and up, and lies in a low wall of lids.
EYE_CENTRE, EYE_NORMAL, EYE_RADIUS = np.array([0.84, 4.42, -10.70]), unit((0.86, 0.36, -0.34)), 0.29
EYE_CORNER, LID_CORNER = (230, 24), (228, 44)


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1]) - EYE_NORMAL * np.dot(EYE_NORMAL, (0, 0, -1)))
    up = np.cross(EYE_NORMAL, ahead)
    up = up if up[1] > 0 else -up
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + 0.92 * np.sin(t) * up for t in turns]
    uv = lambda i: (EYE_CORNER[0] + 6 - np.cos(turns[i]) * 5.4, EYE_CORNER[1] + 6 - np.sin(turns[i]) * 5.4)
    more = dict(outward=flipped(EYE_NORMAL, side), island="eye", mirrored=far or side == -1)
    for picks in ((0, 3, 4, 7),) if far else ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        put(mesh, [flipped(EYE_CENTRE + EYE_RADIUS * (1.0 if not far else 1.05) * wheel[i], side) for i in picks], [uv(i) for i in picks],
            attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], **more)
    if far:
        return
    rim = [EYE_CENTRE + 0.02 * EYE_NORMAL + EYE_RADIUS * w for w in wheel]
    foot = [EYE_CENTRE - 0.25 * EYE_NORMAL + 1.55 * EYE_RADIUS * w for w in wheel]
    for i in range(8):
        j = (i + 1) % 8
        corners = ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))
        put(mesh, [flipped(p, side) for p in (rim[i], rim[j], foot[j], foot[i])], [(LID_CORNER[0] + 1 + 3 * a, LID_CORNER[1] + 1 + 6 * b) for a, b in corners],
            inside=flipped(EYE_CENTRE - 0.6 * EYE_NORMAL, side), island="lid", mirrored=side == -1, attrs=[(a, b, wheel[a % 8] @ up) for a, b in corners])


# ---------------------------------------------------------------------------------------------
# Legs: five-sided rings with a flat sole, along the upper leg, the lower leg and the foot.

class Leg:
    """Each station: middle, half width, half thickness, and the direction in which the back of the leg looks. The
    first two belong to the upper leg; the lower leg begins a little inside it. `heading` is where the toes point."""

    def __init__(self, stations, joint, elbow, heading, claws, reach, corner, claw_corner):
        self.stations = [(np.asarray(c, float), w, t, np.asarray(d, float)) for c, w, t, d in stations]
        self.joint, self.elbow, self.heading = np.asarray(joint, float), np.asarray(elbow, float), unit(heading)
        self.claws, self.reach, self.corner, self.claw_corner = claws, reach, corner, claw_corner
        middles = np.array([s[0] for s in self.stations])
        self.rings = []
        for i, (c, w, t, dorsal) in enumerate(self.stations):
            way = unit(middles[min(i + 1, len(middles) - 1)] - middles[max(i - 1, 0)]) if i > 2 else unit(middles[1] - middles[0])
            back = unit(dorsal - way * (dorsal @ way))
            across = np.cross(way, back)
            turns = np.radians([-126, 162, 90, 18, -54, -126])
            self.rings.append(np.array([c + w * np.cos(a) * across + t * np.sin(a) * back for a in turns]))
        steps = np.linalg.norm(np.diff(middles, axis=0), axis=1)
        steps[1] = 0.55  # a gap in the layout between the two pieces
        self.along = np.concatenate([[0], np.cumsum(steps)])
        self.round = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]) for r in self.rings]
        toes, w = self.stations[-1][0], self.stations[-1][1]
        across = np.cross(self.heading, UP)
        self.sheet = [toes - w * 1.02 * across + (0, 0.10, 0) - 0.12 * self.heading, toes + w * 1.02 * across + (0, 0.10, 0) - 0.12 * self.heading]
        tip = toes + reach * self.heading
        tip[1] = 0.0
        self.sheet += [tip + w * 1.18 * across, tip - w * 1.18 * across]
        # What touches the ground.
        ball = self.stations[-2][0] * (1, 0, 1)
        self.contact = (ball + toes * (1, 0, 1)) / 2
        self.sole = np.array([p + aside * across for p in (ball - 0.2 * self.heading, toes * (1, 0, 1)) for aside in (-0.6, 0.6)] + [tip * (1, 0, 1)])

    def uv(self, i, k):
        arc = self.round[i][k] - (self.round[i][2] + self.round[i][3]) / 2 + 2.45
        return self.corner[0] + self.along[i] * LEG_DENSITY, self.corner[1] + arc * LEG_DENSITY

    def add(self, mesh, side, stations, far=False):
        sectors = ((5, 1), (1, 2), (2, 3), (3, 4), (4, 5)) if not far else ((0, 2), (2, 3), (3, 5))
        sectors = [(0 if a == 5 else a, b) for a, b in sectors]
        for i, j in pairs(stations):
            middle = (self.rings[i].mean(axis=0) + self.rings[j].mean(axis=0)) / 2
            for a, b in sectors:
                corners = [(i, a), (j, a), (j, b), (i, b)]
                put(mesh, [flipped(self.rings[r][k], side) for r, k in corners], [self.uv(r, k) for r, k in corners], inside=flipped(middle, side),
                    island=self.island, mirrored=far or side == -1,
                    attrs=[(self.along[r], self.uv(r, k)[1] / LEG_DENSITY, np.sin(np.radians([-126, 162, 90, 18, -54, -126][k])), (r, k)[0]) for r, k in corners])

    def add_claws(self, mesh, side, far=False):
        x, y = self.claw_corner
        put(mesh, [flipped(p, side) for p in self.sheet], [(x, y + 11), (x + 24, y + 11), (x + 24, y), (x, y)], outward=(0, 1, 0), island=self.island + "_claws",
            mirrored=far or side == -1, attrs=[(0, 0), (1, 0), (1, 1), (0, 1)])


LEG_DENSITY = 9.6
FRONT = Leg([((2.10, 2.75, -4.00), 0.95, 0.95, UP), ((4.05, 2.42, -5.00), 0.92, 0.80, UP),
             ((3.60, 2.45, -4.80), 0.74, 0.64, UP), ((4.55, 1.80, -5.30), 0.90, 0.66, (0.55, 0.65, -0.5)), ((4.68, 0.80, -5.75), 0.80, 0.50, (0.45, 0.55, -0.7)),
             ((4.95, 0.25, -6.45), 0.88, 0.30, UP), ((5.24, 0.17, -7.02), 0.98, 0.19, UP)],
            (2.10, 2.70, -4.00), (4.05, 2.35, -4.98), (0.42, 0, -0.91), 5, 0.80, (163, 117), (230, 119))
HIND = Leg([((1.80, 2.65, 4.70), 1.05, 1.00, UP), ((3.75, 2.42, 4.05), 1.00, 0.86, UP),
            ((3.30, 2.45, 4.20), 0.80, 0.70, UP), ((4.25, 1.90, 4.35), 0.88, 0.70, (0.7, 0.65, -0.2)), ((4.40, 0.82, 5.00), 0.72, 0.52, (0.75, 0.5, -0.3)),
            ((5.02, 0.25, 5.10), 0.90, 0.30, UP), ((5.62, 0.17, 4.88), 1.02, 0.19, UP)],
           (1.65, 2.60, 4.60), (3.75, 2.35, 4.05), (0.93, 0, -0.36), 4, 0.80, (163, 174), (230, 173))
FRONT.island, HIND.island = "front", "hind"
LEGS = {"front": FRONT, "hind": HIND}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    pivot = lambda p: tuple(np.asarray(p, float) * CM)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", pivot((0, 3.0, 0)))
    neck = model.bone("neck", "body", pivot(NECK_PIVOT))
    head = model.bone("head", "neck", pivot(HEAD_PIVOT))
    jaw = model.bone("jaw", "head", pivot(JAW_PIVOT))
    tail = model.bone("tail", "body", pivot(TAIL_PIVOT))
    far = model.far
    for name in ("body", "neck", "head", "jaw", "tail"):
        far[name] = Mesh()
    add_carapace(body), add_belly(body), add_carapace(far["body"], True), add_belly(far["body"], True)
    NECK_TUBE.add(neck, "neck", pairs(range(4)), pairs(range(5)))
    NECK_TUBE.add(far["neck"], "neck", ((1, 3),), ((0, 2), (2, 4)), far=True)
    add_head(head), add_head(far["head"], True), add_jaw(jaw), add_jaw(far["jaw"], True)
    TAIL_TUBE.add(tail, "tail", pairs(range(3)), pairs(range(4)))
    TAIL_TUBE.add(far["tail"], "tail", ((0, 2),), ((0, 1), (1, 3)), far=True)
    for side in (1, -1):
        add_eye(head, side), add_eye(far["head"], side, True)
    for name, side in (("right", 1), ("left", -1)):
        for part, leg in LEGS.items():
            upper = model.bone(f"{part}_leg_{name}", "body", pivot(flipped(leg.joint, side)))
            lower = model.bone(f"{part}_foot_{name}", f"{part}_leg_{name}", pivot(flipped(leg.elbow, side)))
            leg.add(upper, side, (0, 1)), leg.add(lower, side, range(2, 7)), leg.add_claws(lower, side)
            for bone, stations in ((f"{part}_leg_{name}", (0, 1)), (f"{part}_foot_{name}", (2, 3, 4, 6))):
                far[bone] = Mesh()
                leg.add(far[bone], side, stations, far=True)
            leg.add_claws(far[f"{part}_foot_{name}"], side, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Texels are about a millimetre: spots are two or three texels wide, softer on the shell than on the skin.

BLACK, SPOT, HORN = (46, 43, 38), (226, 188, 72), (190, 160, 84)


def spots(a, b, spacing, radius, seed, keep=1.0, soft=0.05):
    """Round spots in staggered rows, no two in reach of each other: 0..1. `radius` and `keep` may differ from place to place."""
    row = np.floor(b / (spacing * 0.87))
    best = np.zeros(np.shape(a))
    for down in (-1, 0, 1):
        r = row + down
        shift = 0.5 * (r % 2)
        column = np.floor(a / spacing - shift)
        for aside in (-1, 0, 1):
            c = column + aside
            x = (c + shift + 0.5 + 0.55 * (cell_random(c, r, seed) - 0.5)) * spacing
            y = (r + 0.5 + 0.50 * (cell_random(c, r, seed + 1) - 0.5)) * spacing * 0.87
            size = radius * (0.65 + 0.7 * cell_random(c, r, seed + 2))
            here = step(size + soft, size - soft, np.hypot((a - x) * 0.85, b - y)) * (cell_random(c, r, seed + 3) < keep)
            best = np.maximum(best, here)
    return best


def inside_polygon(x, y, corners):
    result = np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(corners, np.roll(corners, -1, axis=0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            result ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return result


def marginal_seams():
    """Where the seams of the marginals cross the rim, counted in spokes: the narrow nuchal first, then twelve on each side."""
    edge = SHELL_FLAT[4]
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))])
    return np.interp(np.concatenate([[0.35], np.linspace(0.35, way[-1], 13)[1:-1]]), way, np.arange(11))


def shell_seams():
    """Seams of the right half in the flat layout; the left has the same. And the scutes between them."""
    ridge, vertebral, middle, inner, edge = SHELL_FLAT
    fine = [vertebral[1:10], inner]
    fine += [np.array([vertebral[k], middle[k], inner[k]]) for k in (3, 5, 7)]
    fine += [np.array([ridge[k], vertebral[k]]) for k in (2, 4, 6, 8)]
    at = lambda line, m: np.array([np.interp(m, np.arange(11), line[:, c]) for c in (0, 1)])
    fine += [np.array([at(inner, m), at(edge, m)]) for m in marginal_seams()]
    scutes = []
    for a, b in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 10)):
        half = list(vertebral[a:b + 1])
        scutes.append(np.array(half + [p * (1, -1) for p in half[::-1]]))
    for a, b in ((1, 3), (3, 5), (5, 7), (7, 9)):
        scutes.append(np.array(list(vertebral[a:b + 1]) + list(inner[a:b + 1][::-1])))
    return fine, scutes


def dashes(turn, away, seed):
    """Short lines, some of them mere dots, on rays that spread from the oldest place of a scute; further out there are more rays."""
    best = np.zeros(turn.shape)
    for count, first, last, shift in ((9, 0.40, 1.20, 0.0), (18, 1.20, 2.30, 0.5), (30, 2.30, 9.0, 0.25)):
        ray = turn / (2 * np.pi) * count + shift
        number = np.round(ray)
        aside = np.abs(ray - number) * 2 * np.pi * away / count
        beat = 0.95
        place = away / beat + cell_random(number, seed, 41)
        ring = np.floor(place)
        ahead = np.abs(place - ring - 0.5) * beat
        half = 0.08 + 0.27 * cell_random(number + 50 * ring, seed, 42)
        there = cell_random(number + 50 * ring, seed, 43) < 0.80
        best = np.maximum(best, step(0.14, 0.03, aside) * step(half + 0.09, half - 0.02, ahead) * there * (away >= first) * (away < last))
    return best


def paint_shell(attrs):
    p, q, e, m = (attrs[..., i] for i in range(4))
    half = np.abs(q)
    lines, scutes = shell_seams()
    seam = np.full(p.shape, 9.0)
    for line in lines:
        seam = np.minimum(seam, polyline_distance(p, half, line)[0])
    # The oldest place of a marginal is at the back of its outer edge.
    seams = np.concatenate([marginal_seams(), [10.0]])
    number = np.clip(np.searchsorted(seams, m, side="right"), 1, len(seams) - 1)
    corner = np.stack([np.interp(seams[number], np.arange(11), SHELL_FLAT[4][:, c]) for c in (0, 1)], axis=-1)
    owner = 20 + number + 50 * (q < 0)
    marginal = np.ones(p.shape, bool)
    dx, dy = p - corner[..., 0] + 0.2, half - corner[..., 1] - 0.15
    for index, corners in enumerate(scutes):
        hit = inside_polygon(p, half if index >= 5 else q, corners)
        # On the costals the oldest place lies high up and a little behind the middle.
        middle = corners.mean(axis=0) * (1, 1 if index >= 5 else 0) + ((0.25, -0.75) if index >= 5 else (0.35, 0))
        owner = np.where(hit, index + (50 * (q < 0) if index >= 5 else 0), owner)
        dx, dy = np.where(hit, p - middle[0], dx), np.where(hit, (half if index >= 5 else q) - middle[1], dy)
        marginal &= ~hit
    turn, away = np.arctan2(dy, dx), np.hypot(dx, dy)
    chance = cell_random(owner, 3, 17)
    cloud = 0.6 * noise(p / 2.2 + 9, q / 2.2 + 9, 3) + 0.4 * noise(p / 0.9, q / 0.9, 4)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(44, 40, 34), (53, 48, 39), (64, 56, 43)]) * (0.94 + 0.12 * chance)[..., None]
    # Growth rings, hardly to be seen, and a browner heart.
    colour = colour * (1 - 0.07 * step(0.25, 0.42, np.abs((away / 0.5) % 1.0 - 0.5)))[..., None]
    colour = mix(colour, (78, 64, 46), 0.45 * step(1.0, 0.2, away) * ~marginal)
    clear = step(0.10, 0.22, seam)
    colour = mix(colour, HORN, 0.52 * dashes(turn, away, owner) * clear)
    colour = mix(colour, (30, 28, 25), 0.55 * step(0.26, 0.12, seam))
    colour = mix(colour, (100, 91, 70), 0.60 * step(0.085, 0.035, seam))
    return mix(colour, (134, 114, 66), 0.55 * step(0.14, 0.05, e))


def paint_bridge(attrs):
    """Under the rim: yellowish with a dark blotch on every marginal; at the bridge as the plastron, in front and behind bare skin."""
    m, along, wide, band = (attrs[..., i] for i in range(4))
    skin = np.clip(np.maximum(step(3.6, 2.8, m), step(6.6, 7.4, m)), 0, 1)
    horn = mix(np.full((*m.shape, 3), (176, 146, 84.0)), (150, 116, 64), noise(along / 0.9, wide / 0.9, 61))
    seams = marginal_seams()
    near = np.min(np.abs(m[..., None] - seams), axis=-1)
    dark = noise(along / 0.8 + 5, wide / 0.7, 62)
    horn = mix(horn, (52, 44, 34), 0.85 * step(0.44, 0.60, dark + 0.25 * step(0.2, 0.0, near)))
    bare = mix(np.full((*m.shape, 3), (62, 56, 44.0)), (160, 136, 70), 0.55 * spots(along, wide, 0.60, 0.13, 63, 0.8))
    colour = mix(horn, bare, skin * step(0.95, 1.10, wide))
    colour = mix(colour, bare * 0.72, 0.8 * skin * step(0.35, 0.0, np.abs(band - 1.0)))  # the pocket the legs and the neck come out of
    return mix(colour, (40, 35, 28), 0.7 * step(0.12, 0.04, np.abs(band - 2.0)) * (1 - skin))


def paint_plastron(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    half = np.abs(x)
    cloud = 0.6 * noise(z / 1.7, x / 1.7, 71) + 0.4 * noise(z / 0.7, x / 0.7, 72)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(184, 142, 76), (202, 164, 92), (212, 180, 110)])
    seam = half.copy()
    behind = np.full(z.shape, 9.0)
    for at, bend in ((-4.75, -0.9), (-3.25, 0.25), (-0.95, 0.0), (1.25, 0.1), (3.75, 0.9)):
        off = z - at + bend * np.minimum(half, 3.0) / 3
        seam = np.minimum(seam, np.abs(off))
        behind = np.minimum(behind, np.where(off < 0, -off, 9.0))
    # Dark blotches: before the back seam of every scute and towards its outer side, fraying into rays.
    fray = noise(z / 1.1 + 3, x / 0.62, 73)
    out = np.interp(z, PLASTRON[:, 2], PLASTRON[:, 0]) - half
    blotch = np.maximum(step(1.25, 0.35, behind + 0.9 * fray), 0.9 * step(1.5, 0.5, out + 1.3 * noise(z / 0.8, x / 0.8, 74)))
    colour = mix(colour, (58, 45, 34), 0.86 * step(0.15, 0.75, blotch))
    colour = mix(colour, (74, 56, 38), 0.65 * step(0.11, 0.04, seam))
    return colour


def skin(a, b, shape, seed):
    """Nearly black skin with fine folds."""
    base = np.full((*shape, 3), np.array(BLACK, float))
    return base * (0.90 + 0.24 * noise(a / 0.5, b / 0.5, seed))[..., None]


def paint_neck(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    below = step(1.5, 3.2, s)
    colour = mix(skin(p, s, p.shape, 81), (108, 92, 56), 0.75 * below)
    return mix(colour, SPOT, (0.78 + 0.10 * below) * spots(p, s, 0.47, 0.095 + 0.035 * below, 82, 0.80))


def paint_head(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    low = step(3.95, 3.35, y)
    colour = mix(skin(p, s, p.shape, 91), (58, 50, 40), 0.5 * step(0.9, 0.3, s))
    size = 0.075 + 0.035 * step(0.5, 1.2, s) + 0.035 * low
    colour = mix(colour, mix(np.full((*p.shape, 3), np.array(SPOT, float)), (236, 206, 104), low), 0.92 * spots(p + 0.13, s + 0.1, 0.40, size, 92, 0.66 + 0.34 * low, 0.035))
    # The horn of the upper jaw: plain and greyish brown, its edge pale, a dark line above the mouth's corner.
    horn = step(-10.95, -11.25, z + 0.25 * (y - 3.6))
    colour = mix(colour, (76, 68, 54), 0.75 * horn)
    front = (z < -9.72)
    colour = mix(colour, (150, 126, 70), 0.60 * step(3.40 + 0.33, 3.40 + 0.20, y - 0.12 * (-9.7 - z)) * front * step(-11.6, -11.3, z))
    # Eardrum: a smooth round shield behind the corner of the mouth.
    ear = np.hypot((z + 9.25) / 0.27, (y - 3.92) / 0.30)
    colour = mix(colour, (60, 55, 46), 0.85 * step(1.05, 0.85, ear))
    colour = mix(colour, (28, 26, 24), 0.55 * step(0.22, 0.08, np.abs(ear - 1.12)))
    nostril = np.hypot(z + 11.68, s - 0.16)
    return np.where((nostril < 0.045)[..., None], (18, 16, 15), colour)


def paint_jaw(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    colour = mix(skin(p, s, p.shape, 101), (120, 100, 56), 0.45)
    colour = mix(colour, (236, 206, 104), 0.92 * spots(p, s + 0.05, 0.36, 0.115, 102, 0.95, 0.035))
    colour = mix(colour, (168, 142, 80), 0.75 * step(0.24, 0.15, s))
    return mix(colour, (24, 21, 19), 0.85 * step(0.10, 0.03, s))  # the line of the closed mouth


def paint_eye(attrs):
    """Yellow with a round pupil, in a narrow dark ring."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.40, 0.50, 0.58, 0.78, 0.92], [(14, 13, 12), (30, 24, 16), (232, 190, 84), (206, 154, 56), (56, 42, 26)])
    return np.where(((np.abs(a - 0.20) < 0.12) & (np.abs(b - 0.26) < 0.12))[..., None], (236, 236, 226), colour)


def paint_lid(attrs):
    turn, foot, up = (attrs[..., i] for i in range(3))
    colour = mix(np.full((*turn.shape, 3), (64, 58, 48.0)), BLACK, foot)
    return mix(colour, (24, 22, 20), 0.6 * step(0.3, 0.05, foot))


def paint_leg(attrs, seed, foot):
    a, b, up, station = (attrs[..., i] for i in range(4))
    colour = skin(a, b, a.shape, seed)
    under = step(0.2, -0.6, up)
    colour = mix(colour, (96, 84, 56), 0.45 * under)
    # One yellow spot on every scale, larger on the back of the leg.
    colour = mix(colour, SPOT, 0.74 * spots(a, b, 0.56, 0.125 - 0.02 * under, seed + 1, 0.76) * (1 - 0.45 * step(5.2, 5.9, station)))
    # Between the toes the web is a little lighter.
    return mix(colour, (30, 28, 26), 0.35 * step(0.35, 0.05, np.abs(station - 5.5)) * foot)


def paint_claws(attrs, claws):
    """Toes with dark claws, held together by the web at their roots."""
    across, ahead = attrs[..., 0], attrs[..., 1]
    toe = across * claws
    aside = np.abs(toe % 1.0 - 0.5) * 2
    colour = mix(np.full((*across.shape, 3), (70, 62, 46.0)), BLACK, step(0.75, 0.35, aside))
    colour = mix(colour, SPOT, 0.70 * step(0.55, 0.25, aside) * step(0.22, 0.12, np.abs(ahead - 0.16)))
    colour = mix(colour, (104, 94, 78), 0.8 * step(0.40, 0.55, ahead))
    reach = np.where(aside < 0.62, 1.0, 0.30)
    reach = np.where((aside > 0.42) & (ahead > 0.72), 0.0, reach)
    return colour, ahead < reach + 1e-6


def paint_tail(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    colour = skin(p, s, p.shape, 121)
    return mix(colour, SPOT, 0.68 * spots(p, s, 0.52, 0.11, 122, 0.8))


PAINTERS = {"shell": paint_shell, "bridge": paint_bridge, "plastron": paint_plastron, "neck": paint_neck, "head": paint_head, "jaw": paint_jaw, "eye": paint_eye,
            "lid": paint_lid, "tail": paint_tail, "front": lambda m: paint_leg(m, 131, 1.0), "hind": lambda m: paint_leg(m, 151, 1.0),
            "front_claws": lambda m: paint_claws(m, FRONT.claws), "hind_claws": lambda m: paint_claws(m, HIND.claws)}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y, w, h = MOUTH_PATCH
    colour[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), [0, 0.5, 1], [(168, 116, 104), (112, 70, 66), (186, 132, 118)])[:, None]
    alpha[y:y + h, x:x + w] = True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        painted = painter(attrs[mask])
        part = np.zeros_like(colour)
        if isinstance(painted, tuple):  # cut out, so nothing may spill over its edge
            part[mask], solid = painted[0], np.zeros_like(alpha)
            solid[mask] = painted[1]
            colour[solid] = part[solid]
            alpha |= solid
            continue
        part[mask] = painted
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    return colour, alpha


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
    for name in sorted({f.island for f in faces}):
        uvs = np.concatenate([np.asarray(f.uvs) for f in faces if f.island == name])
        if uvs.min() < 0 or uvs.max() > WIDTH:
            raise ValueError(f"{name} leaves the texture: {uvs.min(axis=0)} to {uvs.max(axis=0)}")
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    if count.max() > 1:
        raise ValueError(f"{int((count > 1).sum())} texels are claimed by two parts, at {np.argwhere(count > 1)[:3, ::-1].tolist()}")


# ---------------------------------------------------------------------------------------------
# Animations. Every leg is posed by two matrices in the space of the resting animal: how the upper leg is turned, and how the lower
# leg with the foot is. They are given for the right side; the left mirrors them.

def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def matrix_of(rx, ry, rz):
    """The other way round: what the game makes of three angles."""
    return about((0, 0, 1), rz) @ about(UP, -ry) @ about((1, 0, 0), -rx)


MIRROR = np.diag([-1.0, 1.0, 1.0])


def move_leg(clip, part, side, function):
    """`function` gives for a phase the matrices of the upper and the lower leg of a right leg, both seen from the body."""
    function = functools.cache(function)
    turn = (lambda m: m) if side == "right" else (lambda m: MIRROR @ m @ MIRROR)
    clip.rotate(f"{part}_leg_{side}", lambda phase: angles(turn(function(phase)[0])))
    clip.rotate(f"{part}_foot_{side}", lambda phase: angles(turn(function(phase)[0].T @ function(phase)[1])))


def swung(leg, forward, raised, foot_forward, foot_raised, toes_down):
    """In the water. `forward` swings a limb ahead, `raised` lifts it outwards, `toes_down` turns the sole to the back."""
    upper = about(UP, forward) @ about((0, 0, 1), raised)
    return upper, about(UP, foot_forward) @ about((0, 0, 1), foot_raised) @ about(np.cross(leg.heading, -UP), toes_down)


def trailing(forward, raised, foot_forward, foot_raised, back):
    """In the water, for a hind leg: `back` stretches the lower leg behind the animal, so that the sole looks back."""
    return about(UP, forward) @ about((0, 0, 1), raised), about(UP, foot_forward) @ about((1, 0, 0), -back) @ about((0, 0, 1), foot_raised)


def turning(start, end):
    """The shortest turn from one direction to another."""
    start, end = unit(start), unit(end)
    axis = np.cross(start, end)
    size = np.linalg.norm(axis)
    return np.eye(3) if size < 1e-9 else about(axis, np.degrees(np.arctan2(size, start @ end)))


def planted(leg, target, lift=0.0, body=np.eye(3), shift=(0, 0, 0), yaw=0.0, low=9.0):
    """Puts the foot on a place of the ground (x, z), `lift` above it, while the body is turned and shifted; the sole tilts as little as the
    length of the leg allows, or as it takes to keep the elbow below `low`. Returns the matrices seen from the body."""
    centre = np.array([0, 3.0, 0])
    joint = centre + body @ (leg.joint - centre) + shift
    length = np.linalg.norm(leg.elbow - leg.joint)

    def place(turn):
        size = np.linalg.norm(turn)
        lower = about(turn, np.degrees(size)) if size > 1e-9 else np.eye(3)
        lower = lower @ about(UP, yaw)
        sole = (leg.sole - leg.contact) @ lower.T
        elbow = np.array([target[0], lift - sole[:, 1].min(), target[1]]) + lower @ (leg.elbow - leg.contact)
        return lower, elbow

    def missed(turn):
        _, elbow = place(turn)
        return np.array([0.55 * turn[0], 0.25 * turn[1], 0.55 * turn[2], 40 * (np.linalg.norm(elbow - joint) - length), max(0.0, elbow[1] - low)])
    # Which end of the sole touches the ground depends on the turn, so begin with the heel up, flat and with the toes up.
    across, best = np.cross(leg.heading, -UP), None
    for start in (0.35, 0.02, -0.35):
        turn, damping = start * across, 1e-3
        now = missed(turn)
        for _ in range(40):
            slope = np.stack([(missed(turn + 1e-5 * axis) - now) / 1e-5 for axis in np.eye(3)], axis=1)
            tried = turn - np.linalg.solve(slope.T @ slope + damping * np.eye(3), slope.T @ now)
            then = missed(tried)
            if then @ then < now @ now:
                turn, now, damping = tried, then, damping * 0.3
            else:
                damping *= 6
        if best is None or now @ now < best[0]:
            best = now @ now, turn
    turn = best[1]
    lower, elbow = place(turn)
    if abs(np.linalg.norm(elbow - joint) - length) > 0.03:
        raise ValueError(f"the {leg.island} leg does not reach {target}: {np.linalg.norm(elbow - joint):.2f} instead of {length:.2f}")
    upper = turning(body @ (leg.elbow - leg.joint), elbow - joint) @ body
    return body.T @ upper, body.T @ lower


CRAWL_SPEED = 0.8 * 14  # cm in a second
STANCE = 0.62           # share of the time a foot is on the ground
STEP = {"front": (4.75, -5.45), "hind": (5.05, 5.05)}  # the middle of a foot's way: x, z
CRAWL_TIME = 0.5


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water with all legs spread. Now and then, in the middle of the clip, it paddles a little.
    idle = animkit.Clip(5.0, 50)
    calm = lambda phase: np.sin(np.pi * phase) ** 2
    idle.track("body", "position", lambda phase: (0, 0.05 * sine(phase, 1), 0))
    idle.rotate("body", lambda phase: (-4 + 1.2 * sine(phase, 1, 60), 0, 1.4 * sine(phase, 1, 20)))
    idle.rotate("neck", lambda phase: (-4 + 2 * sine(phase, 1, 90), 5 * sine(phase, 1, 30), 0))
    idle.rotate("head", lambda phase: (4 + 2 * sine(phase, 1, 150), 6 * sine(phase, 1, 70), 0))
    idle.rotate("tail", lambda phase: (10 + 2 * sine(phase, 1, 100), 6 * sine(phase, 1, 160), 0))
    for side, late in (("right", 0), ("left", 180)):
        def front(phase, l=late):
            stroke = sine(phase, 3, l) * calm(phase)
            return swung(FRONT, 6 + 9 * stroke, 10, 4 + 15 * stroke, 34 + 3 * sine(phase, 1, l), 22 - 16 * calm(phase) * sine(phase, 3, l + 90))

        def hind(phase, l=late + 180):
            stroke = sine(phase, 3, l) * calm(phase)
            return trailing(-20 + 8 * stroke, 0, -26 + 8 * stroke, 3 * sine(phase, 1, l), 42 - 14 * stroke)
        move_leg(idle, "front", side, front), move_leg(idle, "hind", side, hind)
    clips["idle"] = idle

    # Paddling: a front leg and the opposite hind leg push back together with the sole turned against the water, and come forward
    # again with the foot drawn through it flat. The way forward is a little faster.
    def paddle(length, steps, strength):
        clip = animkit.Clip(length, steps)

        def stroke(phase, begin):
            """1 in front, -1 behind; and the speed backwards, 1 in the middle of the push."""
            at = (phase - begin) % 1.0
            turn = np.pi * at / 0.55 if at < 0.55 else np.pi * (1 + (at - 0.55) / 0.45)
            return np.cos(turn), np.sin(turn)
        for side, begin in (("right", 0.0), ("left", 0.5)):
            def front(phase, b=begin):
                reach, push = stroke(phase, b)
                late, _ = stroke(phase, b + 0.06)
                return swung(FRONT, 4 + 26 * strength * reach, 10 - 5 * push, 4 + 42 * strength * late, 32 - 10 * push, 26 + 30 * push)

            def hind(phase, b=begin + 0.5):
                reach, push = stroke(phase, b)
                late, _ = stroke(phase, b + 0.06)
                return trailing(-24 + 22 * strength * reach, -2 * push, -28 + 16 * strength * late, 2 - 6 * push, 38 - 20 * late)
            move_leg(clip, "front", side, front), move_leg(clip, "hind", side, hind)
        clip.track("body", "position", lambda phase: (0, 0.015 * strength * sine(phase, 2), 0))
        clip.rotate("body", lambda phase: (0.8 * sine(phase, 2, 40), 2.2 * strength * sine(phase, 1, 100), 2.0 * strength * sine(phase, 1, 30)))
        # Stretched ahead: the neck is held in line with the shell, and steadies the head against the rolling body.
        clip.track("neck", "position", lambda phase: (0, 0, -0.13))
        clip.rotate("neck", lambda phase: (7 - 0.4 * sine(phase, 2, 40), -1.4 * strength * sine(phase, 1, 100), 0))
        clip.rotate("head", lambda phase: (-5 - 0.4 * sine(phase, 2, 40), -0.8 * strength * sine(phase, 1, 100), -1.6 * strength * sine(phase, 1, 30)))
        clip.rotate("tail", lambda phase: (12, 7 * strength * sine(phase, 1, 170), 0))
        return clip
    clips["swim"] = paddle(1.0, 24, 1.0)
    clips["dart"] = paddle(0.5, 24, 1.15)

    # Walking, on land and on the bottom: a front foot and the opposite hind foot are on the ground together, and for a moment all
    # four are. On the ground a foot goes back exactly as fast as the animal goes ahead.
    crawl = animkit.Clip(CRAWL_TIME, 32)
    stride = CRAWL_SPEED * STANCE * CRAWL_TIME

    def body_turn(phase):
        return -0.6 + 0.8 * sine(phase, 2, 60), 5.0 * sine(phase, 1, 90 - 180 * 0.62), 1.6 * sine(phase, 1, 40)

    def body_shift(phase):
        return np.array([0, 0.08 + 0.08 * sine(phase, 2, 20), 0])
    crawl.track("body", "position", lambda phase: body_shift(phase) * CM)
    crawl.rotate("body", body_turn)

    def walking(part, side, begin):
        leg, sign = LEGS[part], 1 if side == "right" else -1

        def at_phase(phase):
            at = (phase - begin) % 1.0
            if at < STANCE:
                way, lift = at / STANCE - 0.5, 0.0
            else:
                swing = (at - STANCE) / (1 - STANCE)
                way, lift = 0.5 * np.cos(np.pi * swing), 0.95 * np.sin(np.pi * swing)
            rx, ry, rz = body_turn(phase)
            x, z = STEP[part]
            return planted(leg, (x, z + stride * way), lift, matrix_of(rx, ry * sign, rz * sign), body_shift(phase))
        return at_phase
    for side, begin in (("right", 0.0), ("left", 0.5)):
        move_leg(crawl, "front", side, walking("front", side, begin))
        move_leg(crawl, "hind", side, walking("hind", side, (begin + 0.5) % 1.0))
    crawl.rotate("neck", lambda phase: (-7 + 1.2 * sine(phase, 2, 120), -4.0 * sine(phase, 1, 90 - 180 * 0.62), 0))
    crawl.rotate("head", lambda phase: (6 + 1.0 * sine(phase, 2, 160), -1.0 * sine(phase, 1, 90 - 180 * 0.62), -1.6 * sine(phase, 1, 40)))
    crawl.rotate("tail", lambda phase: (4, 6 * sine(phase, 1, 100), 0))
    clips["crawl"] = crawl

    # Basking, or lying on the bottom: the plastron on the ground, the neck stretched up, the legs lying loosely spread.
    rest = animkit.Clip(6.0, 24)
    breath = lambda phase: 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    sunk = np.array([0, -1.40, 0])
    rest.hold("body", "position", sunk * CM)
    rest.hold("neck", "position", (0, 0.035, -0.06))
    rest.rotate("neck", lambda phase: (-27 - 1.0 * breath(phase), 3 * sine(phase, 1, 40), 0))
    rest.rotate("head", lambda phase: (13 + 1.0 * breath(phase), 4 * sine(phase, 1, 80), 0))
    rest.hold("tail", "rotation", (12, 9, 0))
    lying = {"front": planted(FRONT, (6.00, -6.10), shift=sunk, yaw=-12, low=1.35), "hind": planted(HIND, (5.60, 6.30), shift=sunk, yaw=-50, low=1.35)}
    for side in ("right", "left"):
        for part in LEGS:
            move_leg(rest, part, side, lambda phase, p=part: lying[p])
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", turtle.json(bounds=(1, 1, 0.1)))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(turtle) if args.layout else paint(turtle)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    check_layout(turtle)
