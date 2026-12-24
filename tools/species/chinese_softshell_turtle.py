"""Chinese softshell turtle (Pelodiscus sinensis): model, texture and animations.

    python tools/species/chinese_softshell_turtle.py            writes the three asset files
    python tools/species/chinese_softshell_turtle.py --layout   writes a texture that shows the layout instead

An adult with a carapace of 22 cm along the middle at real size, 16 units to the block, so 3.52 units; head, neck, limbs
and tail come on top. The middle of the carapace is x = 0, z = 0. It stands on its feet at y = 0 with the plastron 1.3 cm above
the ground.

All numbers here are centimetres; `put` turns them into units. The shell is leather over a bony disc: closed lines run
round it, from the low keel over the disc to its edge and on to the edge of the soft rim, which is widest behind. Twelve
sectors on each side cross them. Proportions from photos: shell 0.82 as broad as long, broadest behind the middle, the whole
trunk 0.27 as high; head with the snout 0.28 of the shell long; neck half out.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "chinese_softshell_turtle"
WIDTH, HEIGHT = 512, 256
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
    """Adds a face given in centimetres; the texture coordinates count from any corner, `pack` finds the place."""
    if inside is not None:
        inside = np.asarray(inside, float) * CM
    mesh.add([np.asarray(p, float) * CM for p in points], uvs, inside=inside, **more)


# ---------------------------------------------------------------------------------------------
# Carapace. Every list has one entry per spoke, 0 in the middle of the front, 12 in the middle of the back.

EDGE = np.array([(0, 5.50, -11.00), (2.35, 5.40, -10.72), (4.55, 4.72, -9.65), (6.30, 3.85, -7.85), (7.60, 3.18, -5.45), (8.50, 2.76, -2.60),
                 (8.95, 2.58, 0.40), (9.00, 2.44, 3.20), (8.45, 2.48, 5.90), (7.20, 2.26, 8.15), (5.05, 2.36, 9.85), (2.60, 2.16, 10.75), (0, 2.24, 11.00)])
# The edge of the bony disc: x, z.
DISC = np.array([(0, -10.25), (2.05, -10.00), (3.90, -8.85), (5.25, -7.05), (6.15, -4.80), (6.72, -2.25), (6.90, 0.30), (6.72, 2.60), (6.05, 4.70), (4.80, 6.30),
                 (3.20, 7.30), (1.60, 7.80), (0, 7.95)])
RIDGE = np.array([-10.25, -8.90, -7.40, -5.70, -3.90, -2.10, -0.30, 1.50, 3.20, 4.70, 5.95, 7.00, 7.95])
MIDLINE = ((-11.0, -10.25, -8.9, -7.4, -5.7, -3.9, -2.1, -0.3, 1.5, 3.2, 4.7, 5.95, 7.0, 7.95, 9.5, 11.0),
           (5.50, 6.02, 6.52, 6.86, 7.08, 7.17, 7.18, 7.12, 6.96, 6.64, 6.16, 5.52, 4.80, 4.08, 3.02, 2.24))
VAULT = ((0, 0.18, 0.38, 0.58, 0.76, 0.88, 1.0), (1.0, 0.975, 0.92, 0.78, 0.45, 0.20, 0.0))  # height over the width


def height(x, z):
    out = np.interp(z, EDGE[1:, 2], EDGE[1:, 0])
    rim = np.interp(z, EDGE[1:, 2], EDGE[1:, 1])
    return rim + (np.interp(z, *MIDLINE) - rim) * np.interp(np.abs(x) / max(out, 1e-6), *VAULT)


def carapace_lines():
    """The closed lines from the keel outwards, each 13 points of the right side."""
    place = lambda row: np.array([(x, height(x, z), z) for x, z in row])
    keel = np.stack([np.zeros(13), RIDGE], axis=1)
    return [place(keel), *(place(keel + share * (DISC - keel)) for share in (0.40, 0.75, 1.0)), EDGE.copy()]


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
SHELL_DENSITY = 9.6
FAR_SPOKES = (0, 2, 4, 6, 8, 10, 12)


def add_carapace(mesh, far=False):
    bands, spokes = (((0, 2), (2, 4)), FAR_SPOKES) if far else (pairs(range(5)), range(13))
    for a, b in bands:
        for k, m in pairs(spokes):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(SHELL[i][j], side) for i, j in corners],
                    [np.array([SHELL_FLAT[i][j][0], -side * SHELL_FLAT[i][j][1]]) * SHELL_DENSITY for i, j in corners],
                    inside=(0, 1.0, SHELL[a][k][2] * 0.6), island="shell", mirrored=far,
                    attrs=[(SHELL_FLAT[i][j][0], side * SHELL_FLAT[i][j][1], i, j) for i, j in corners])


# ---------------------------------------------------------------------------------------------
# Underside: from the edge of the soft rim in to the skin of the body, and from there down to the plastron.

UNDER = np.array([(0, 4.75, -9.70), (2.40, 4.60, -9.40), (4.25, 4.05, -8.35), (5.60, 3.25, -6.75), (6.60, 2.55, -4.75), (7.10, 2.15, -2.40), (7.30, 2.02, 0.30),
                  (7.10, 2.06, 2.70), (6.40, 2.40, 4.90), (5.20, 2.70, 6.50), (3.60, 2.95, 7.60), (1.80, 3.05, 8.10), (0, 3.10, 8.20)])
PLASTRON = np.array([(0, 1.90, -8.90), (2.10, 1.75, -8.50), (3.60, 1.50, -7.40), (4.60, 1.35, -5.80), (5.30, 1.30, -3.90), (5.60, 1.30, -1.80), (5.60, 1.30, 0.40),
                     (5.30, 1.30, 2.40), (4.50, 1.35, 4.20), (3.40, 1.48, 5.60), (2.20, 1.62, 6.50), (1.10, 1.72, 6.90), (0, 1.76, 7.00)])
STRIP_ALONG = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff((EDGE + PLASTRON) / 2, axis=0), axis=1))])
STRIP_WIDE = np.stack([np.zeros(13), np.linalg.norm(UNDER - EDGE, axis=1), np.linalg.norm(UNDER - EDGE, axis=1) + np.linalg.norm(PLASTRON - UNDER, axis=1)])
STRIP_DENSITY, PLASTRON_DENSITY = 8.0, 8.0


def add_belly(mesh, far=False):
    spokes = FAR_SPOKES if far else range(13)
    lines = [EDGE, UNDER, PLASTRON]
    for k, m in pairs(spokes):
        for a, b in ((0, 2),) if far else ((0, 1), (1, 2)):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(lines[i][j], side) for i, j in corners], [(STRIP_ALONG[j] * STRIP_DENSITY, STRIP_WIDE[i][j] * STRIP_DENSITY) for i, j in corners],
                    **(dict(outward=(0, -1, 0)) if (a, b) == (0, 1) else dict(inside=(0, 5.5, 0.6 * PLASTRON[k][2]))), island="bridge", mirrored=far or side == -1, attrs=[(j, STRIP_ALONG[j], STRIP_WIDE[i][j], i) for i, j in corners])
        for side in (1, -1):
            points = [PLASTRON[k], PLASTRON[m], PLASTRON[m] * (0, 1, 1), PLASTRON[k] * (0, 1, 1)]
            if far and side == -1:
                continue
            if far:
                points = [PLASTRON[k], PLASTRON[m], flipped(PLASTRON[m], -1), flipped(PLASTRON[k], -1)]
            put(mesh, [flipped(p, side) for p in points], [(p[2] * PLASTRON_DENSITY, abs(p[0]) * PLASTRON_DENSITY) for p in points],
                outward=(0, -1, 0), island="plastron", mirrored=far or side == -1, attrs=[(p[2], abs(p[0])) for p in points])


# ---------------------------------------------------------------------------------------------
# Neck, head, jaw and tail: rings across the animal, of which the right half is given from the top to the bottom.

class Tube:
    """A skin over half rings with its texture unrolled: along the animal by the way between the rings, round it
    by the arc from the point `anchor`."""

    def __init__(self, rings, density, anchor):
        self.rings = [np.asarray(ring, float) for ring in rings]
        self.top = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]) for r in self.rings]
        self.arc = [a - a[min(anchor, len(a) - 1)] for a in self.top]
        steps = [np.linalg.norm(b[:anchor + 1].mean(axis=0) - a[:anchor + 1].mean(axis=0)) for a, b in pairs(self.rings)]
        self.along = np.concatenate([[0], np.cumsum(steps)])
        self.density = density

    def uv(self, i, k):
        return np.array([self.along[i], self.arc[i][k]]) * self.density

    def attrs(self, r, k):
        return self.along[r], self.top[r][k], *self.rings[r][k]

    def add(self, mesh, island, segments, sectors, far=False, laps=(0, 0)):
        """`segments` and `sectors` are pairs of rings and of points in a ring. `laps` lengthens each segment at its
        start and its end, in centimetres: from afar the neck has no rounded ends, so its pieces reach into each other."""
        for i, j in segments:
            way = self.rings[j].mean(axis=0) - self.rings[i].mean(axis=0)
            way = way * (0, 1, 1) / np.linalg.norm(way[1:])
            places = {}
            for r, lap in ((i, -laps[0]), (j, laps[1])):
                middle = self.rings[r].mean(axis=0) * (0, 1, 1)
                places[r] = middle + (self.rings[r] - middle) * (0.97 if lap else 1) + way * lap
            centre = (self.rings[i].mean(axis=0) + self.rings[j].mean(axis=0)) / 2 * (0, 1, 1)
            for a, b in sectors:
                corners = [(i, a), (j, a), (j, b), (i, b)]
                for side in (1, -1):
                    put(mesh, [flipped(places[r][k], side) for r, k in corners], [self.uv(r, k) for r, k in corners], inside=centre,
                        island=island, mirrored=far or side == -1, attrs=[self.attrs(r, k) for r, k in corners])


def round_rings(table, turns):
    angles = np.radians(turns)
    return [[(np.sin(a) * w, y + np.cos(a) * h, z) for a in angles] for z, y, w, h in table]


# The collar of loose skin belongs to the body: the neck slides in it. Both ends of a piece of the neck are rounded and
# lie within its neighbour, like the parts of a ball joint.
#        z       middle  width  height
COLLAR = [(-8.60, 3.35, 2.90, 1.75), (-11.30, 3.72, 2.12, 1.86), (-13.10, 4.10, 1.62, 1.52)]
NECK = [(-8.00, 3.70, 1.60, 1.50), (-14.20, 4.33, 1.61, 1.55), (-15.05, 4.46, 1.05, 1.02)]
NECK2 = [(-13.05, 4.16, 1.05, 1.02), (-14.00, 4.30, 1.60, 1.54), (-16.80, 4.62, 1.72, 1.64), (-17.90, 4.72, 1.10, 1.05)]
TAIL = [(6.40, 2.35, 1.15, 0.72), (9.00, 1.85, 0.62, 0.48), (11.30, 1.35, 0.08, 0.08)]
# From the middle of the crown over its edge and the temple to the edge of the upper lip; behind the corner of the
# mouth on to the throat. x, y.
HEAD = [(-15.70, [(0, 5.55), (0.80, 5.20), (1.05, 4.30), (0.72, 3.74), (0.40, 3.56), (0, 3.50)]),
        (-16.75, [(0, 6.30), (1.24, 5.74), (1.70, 4.22), (1.20, 3.36), (0.70, 3.06), (0, 2.98)]),
        (-18.05, [(0, 6.46), (1.24, 6.04), (1.92, 4.42), (1.48, 3.48), (0.78, 3.00), (0, 2.90)]),
        (-19.30, [(0, 6.42), (0.98, 6.18), (1.60, 4.62), (1.58, 3.98), (0.74, 3.20), (0, 3.06)]),
        (-20.35, [(0, 6.10), (0.72, 5.98), (1.16, 4.74), (1.24, 4.14)]),
        (-21.20, [(0, 5.66), (0.48, 5.56), (0.78, 4.72), (0.86, 4.26)]),
        (-21.80, [(0, 5.38), (0.30, 5.30), (0.46, 4.74), (0.46, 4.36)])]
JAW = [(-19.22, [(1.57, 3.98), (0.77, 3.19), (0, 3.05)]),
       (-20.35, [(1.20, 4.15), (0.68, 3.44), (0, 3.32)]),
       (-21.12, [(0.84, 4.26), (0.46, 3.72), (0, 3.64)]),
       (-21.66, [(0.36, 4.32), (0.18, 4.04), (0, 4.00)])]
LAP = 0.55  # enough for a bend of 20 degrees at each joint of the neck
MOUTH, LIP = 3, 3  # the ring at the corner of the mouth, and the point of a ring that is the edge of the upper lip
# The snorkel: six-sided, a little wider at its open end. z, middle, radius.
SNOUT = [(-21.50, 4.95, 0.45), (-22.80, 5.10, 0.30), (-23.00, 5.12, 0.33)]
BODY_PIVOT, NECK_PIVOT, NECK2_PIVOT, HEAD_PIVOT = (0, 4.0, 0), (0, 3.95, -11.20), (0, 4.33, -14.10), (0, 4.62, -16.80)
JAW_PIVOT, TAIL_PIVOT = (0, 3.98, -19.30), (0, 2.45, 7.20)

rings_of = lambda table: [[(x, y, z) for x, y in row] for z, row in table]
HALF = (0, 50, 104, 150, 180)
SKIN_DENSITY = 10.0
COLLAR_TUBE = Tube(round_rings(COLLAR, HALF), SKIN_DENSITY, 2)
NECK_TUBE = Tube(round_rings(NECK, HALF), SKIN_DENSITY, 2)
NECK2_TUBE = Tube(round_rings(NECK2, HALF), SKIN_DENSITY, 2)
HEAD_TUBE = Tube(rings_of(HEAD), 14.0, 2)
JAW_TUBE = Tube(rings_of(JAW), 13.0, 0)
TAIL_TUBE = Tube(round_rings(TAIL, (0, 60, 120, 180)), 9.0, 1)
SNOUT_TUBE = Tube(round_rings([(z, y, r, r) for z, y, r in SNOUT], (0, 60, 120, 180)), 14.0, 1)


def inside_mouth(place):
    return dict(uvs=[(u * 12, v * 12) for u, v in place], attrs=[tuple(p) for p in place], island="mouth")


def add_head(mesh, far=False):
    tube = HEAD_TUBE
    if far:
        tube.add(mesh, "head", ((1, MOUTH),), ((0, 2), (2, 5)), far=True, laps=(LAP, 0))
        tube.add(mesh, "head", ((MOUTH, 4), (4, 6)), ((0, 2), (2, LIP)), far=True)
        rings, uv = SNOUT_TUBE.rings, SNOUT_TUBE.uv
        for a, b in ((0, 1), (1, 3)):
            for side in (1, -1):
                put(mesh, [flipped(rings[r][k], side) for r, k in ((0, a), (2, a), (2, b), (0, b))], [uv(r, k) for r, k in ((0, a), (2, a), (2, b), (0, b))],
                    inside=(0, 5.0, -22.2), island="snout", mirrored=True)
    else:
        tube.add(mesh, "head", pairs(range(MOUTH + 1)), pairs(range(6)))
        tube.add(mesh, "head", pairs(range(MOUTH, 7)), pairs(range(LIP + 1)))
        for i, j in pairs(range(MOUTH, 7)):
            a, b = tube.rings[i][LIP], tube.rings[j][LIP]
            put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], outward=(0, -1, 0), **inside_mouth([(0, 0.05), (0, 0.3), (1, 0.3), (1, 0.05)]))
        ring = tube.rings[MOUTH] + (0, 0, 0.03)
        put(mesh, [ring[3], ring[4], flipped(ring[4], -1), flipped(ring[3], -1)], outward=(0, 0, -1), **inside_mouth([(0, 0.4), (0.3, 0.6), (0.7, 0.6), (1, 0.4)]))
        SNOUT_TUBE.add(mesh, "snout", ((0, 1), (1, 2)), pairs(range(4)))
        end = SNOUT_TUBE.rings[-1]
        for side in (1, -1):
            put(mesh, [flipped(p, side) for p in end], [(p[0] * 14, -p[1] * 14) for p in end], outward=(0, 0, -1), island="nostrils",
                mirrored=side == -1, attrs=[(p[0] / SNOUT[-1][2], (p[1] - SNOUT[-1][1]) / SNOUT[-1][2]) for p in end])
    tip = tube.rings[-1]
    for side in (1, -1):
        put(mesh, [tip[0], *(flipped(tip[k], side) for k in (1, 2, 3))], [tube.uv(6, k) for k in range(4)], outward=(0, 0, -1), island="head", mirrored=True)
    put(mesh, [tip[0], tip[3], flipped(tip[3], -1)], [tube.uv(6, 2), tube.uv(6, 3), tube.uv(6, 3) - (3, 0)], outward=(0, 0, -1), island="head", mirrored=True)


def add_jaw(mesh, far=False):
    tube = JAW_TUBE
    tube.add(mesh, "jaw", ((0, 3),) if far else pairs(range(4)), ((0, 2),) if far else ((0, 1), (1, 2)), far=far)
    if far:
        return
    for i, j in pairs(range(4)):
        a, b = tube.rings[i][0], tube.rings[j][0]
        put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], outward=(0, 1, 0), **inside_mouth([(0, 0.7), (0, 0.98), (1, 0.98), (1, 0.7)]))
    tip = tube.rings[-1]
    put(mesh, [tip[0], tip[1], flipped(tip[1], -1), flipped(tip[0], -1)], [tube.uv(3, 1), tube.uv(3, 2), tube.uv(3, 2) - (2, 0), tube.uv(3, 1) - (2, 0)],
        outward=(0, 0, -1), island="jaw", mirrored=True)


# The eye sits high, looks to the side, ahead and up, and lies in a low wall of lids.
EYE_CENTRE, EYE_NORMAL, EYE_RADIUS = np.array([1.08, 5.72, -20.12]), unit((0.80, 0.46, -0.38)), 0.34


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1]) - EYE_NORMAL * np.dot(EYE_NORMAL, (0, 0, -1)))
    up = np.cross(EYE_NORMAL, ahead)
    up = up if up[1] > 0 else -up
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + 0.90 * np.sin(t) * up for t in turns]
    uv = lambda i: (-np.cos(turns[i]) * 5.4, -np.sin(turns[i]) * 5.4)
    more = dict(outward=flipped(EYE_NORMAL, side), island="eye", mirrored=far or side == -1)
    for picks in ((0, 3, 4, 7),) if far else ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        put(mesh, [flipped(EYE_CENTRE + EYE_RADIUS * (1.15 if far else 1.0) * wheel[i], side) for i in picks], [uv(i) for i in picks],
            attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], **more)
    if far:
        return
    rim = [EYE_CENTRE + 0.03 * EYE_NORMAL + EYE_RADIUS * w for w in wheel]
    foot = [EYE_CENTRE - 0.30 * EYE_NORMAL + 1.62 * EYE_RADIUS * w for w in wheel]
    for i in range(8):
        j = (i + 1) % 8
        corners = ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))
        put(mesh, [flipped(p, side) for p in (rim[i], rim[j], foot[j], foot[i])], [(3.5 * a, 6 * b) for a, b in corners],
            inside=flipped(EYE_CENTRE - 0.6 * EYE_NORMAL, side), island="lid", mirrored=side == -1, attrs=[(a, b, wheel[a % 8] @ up) for a, b in corners])


# ---------------------------------------------------------------------------------------------
# Legs: five-sided rings with a flat sole, along the upper leg, the lower leg and the foot. The web is a sheet that reaches past the
# toes; the three inner toes end in claws of their own.

RING_TURNS = np.radians([-126, 162, 90, 18, -54, -126])


class Leg:
    """Each station: middle, half width, half thickness, and the direction in which the back of the leg looks. The
    first two belong to the upper leg; the lower leg begins a little inside it. `heading` is where the toes point."""

    def __init__(self, island, stations, joint, elbow, heading, reach):
        self.island = island
        self.stations = [(np.asarray(c, float), w, t, np.asarray(d, float)) for c, w, t, d in stations]
        self.joint, self.elbow, self.heading, self.reach = np.asarray(joint, float), np.asarray(elbow, float), unit(heading), reach
        middles = np.array([s[0] for s in self.stations])
        self.rings = []
        for i, (c, w, t, dorsal) in enumerate(self.stations):
            way = unit(middles[min(i + 1, len(middles) - 1)] - middles[max(i - 1, 0)]) if i > 2 else unit(middles[1] - middles[0])
            back = unit(dorsal - way * (dorsal @ way))
            across = np.cross(way, back)
            self.rings.append(np.array([c + w * np.cos(a) * across + t * np.sin(a) * back for a in RING_TURNS]))
        steps = np.linalg.norm(np.diff(middles, axis=0), axis=1)
        steps[1] = 0.55  # a gap in the layout between the two pieces
        self.along = np.concatenate([[0], np.cumsum(steps)])
        self.round = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]) for r in self.rings]
        toes, w = self.stations[-1][0], self.stations[-1][1]
        self.across = across = np.cross(self.heading, UP)
        self.half = w
        root = toes + (0, 0.12, 0) - 0.15 * self.heading
        tip = (toes + reach * self.heading) * (1, 0, 1)
        self.sheet = [root - w * across, root + w * across, tip + w * 1.30 * across, tip - w * 1.30 * across]
        # What touches the ground.
        ball = self.stations[-2][0] * (1, 0, 1)
        self.contact = (ball + toes * (1, 0, 1)) / 2
        self.sole = np.array([p + aside * across for p in (ball - 0.3 * self.heading, toes * (1, 0, 1)) for aside in (-0.9, 0.9)] + [*self.sheet[2:], *self.rings[4][[0, 4]]])

    def uv(self, i, k):
        return np.array([self.along[i], self.round[i][k] - (self.round[i][2] + self.round[i][3]) / 2]) * LEG_DENSITY

    def add(self, mesh, side, stations, far=False):
        sectors = ((5, 1), (1, 2), (2, 3), (3, 4), (4, 5)) if not far else ((0, 1), (1, 3), (3, 5))
        sectors = [(0 if a == 5 else a, b) for a, b in sectors]
        for i, j in pairs(stations):
            middle = (self.rings[i].mean(axis=0) + self.rings[j].mean(axis=0)) / 2
            for a, b in sectors:
                corners = [(i, a), (j, a), (j, b), (i, b)]
                put(mesh, [flipped(self.rings[r][k], side) for r, k in corners], [self.uv(r, k) for r, k in corners], inside=flipped(middle, side),
                    island=self.island, mirrored=far or side == -1,
                    attrs=[(self.along[r], self.uv(r, k)[1] / LEG_DENSITY, np.sin(RING_TURNS[k]), r) for r, k in corners])

    def add_web(self, mesh, side, far=False):
        put(mesh, [flipped(p, side) for p in self.sheet], [(0, 20), (40, 20), (40, 0), (0, 0)], outward=(0, 1, 0), island=self.island + "_web",
            mirrored=far or side == -1, attrs=[(0, 0), (1, 0), (1, 1), (0, 1)])
        if far:
            return
        toes = self.stations[-1][0]
        for number, turn in enumerate((-0.10, -0.02, 0.06)):
            place = self.half * (2 * (number + 0.5) / 5 - 1)
            way = unit(self.heading + turn * self.across)
            root = toes + place * self.across + 0.55 * self.heading
            ridge, tip = root * (1, 0, 1) + (0, 0.34, 0), root * (1, 0, 1) + (self.reach - 0.40) * way + (0, 0.03, 0)
            for aside in (1, -1):
                foot = root * (1, 0, 1) + aside * 0.20 * self.across + (0, 0.06, 0)
                put(mesh, [flipped(p, side) for p in (ridge, foot, tip)], [(0, 0), (0, 4), (12, 2)], outward=flipped(UP + aside * self.across, side), island="claw",
                    mirrored=(number, aside, side) != (0, 1, 1) or self.island != "front", attrs=[(0, 0), (0, 1), (1, 0.5)])


LEG_DENSITY = 9.0
FRONT = Leg("front", [((3.40, 3.10, -6.60), 1.60, 1.45, UP), ((6.40, 2.88, -8.60), 1.24, 0.86, UP),
                      ((5.70, 2.88, -8.20), 1.20, 0.86, UP), ((7.25, 2.20, -9.35), 1.42, 0.98, (0.55, 0.65, -0.5)), ((7.60, 1.05, -10.20), 1.25, 0.72, (0.45, 0.55, -0.7)),
                      ((8.10, 0.38, -11.30), 1.50, 0.44, UP), ((8.60, 0.24, -12.30), 1.78, 0.24, UP)],
            (3.40, 3.10, -6.60), (6.40, 2.85, -8.60), (0.42, 0, -0.91), 1.70)
HIND = Leg("hind", [((2.90, 2.70, 5.70), 1.70, 1.25, UP), ((6.10, 2.20, 5.30), 1.22, 0.78, UP),
                    ((5.40, 2.25, 5.40), 1.22, 0.86, UP), ((7.15, 1.85, 5.85), 1.42, 0.80, (0.6, 0.75, 0.15)), ((7.55, 1.02, 6.05), 1.30, 0.74, (0.75, 0.55, 0.12)),
                    ((8.50, 0.38, 6.25), 1.62, 0.46, UP), ((9.50, 0.24, 5.90), 1.98, 0.25, UP)],
           (2.70, 2.65, 5.70), (6.10, 2.15, 5.30), (0.93, 0, -0.36), 1.80)
LEGS = {"front": FRONT, "hind": HIND}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    pivot = lambda p: tuple(np.asarray(p, float) * CM)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", pivot(BODY_PIVOT))
    neck = model.bone("neck", "body", pivot(NECK_PIVOT))
    neck2 = model.bone("neck2", "neck", pivot(NECK2_PIVOT))
    head = model.bone("head", "neck2", pivot(HEAD_PIVOT))
    jaw = model.bone("jaw", "head", pivot(JAW_PIVOT))
    tail = model.bone("tail", "body", pivot(TAIL_PIVOT))
    far = model.far
    for name in ("body", "neck", "neck2", "head", "jaw", "tail"):
        far[name] = Mesh()
    add_carapace(body), add_belly(body), add_carapace(far["body"], True), add_belly(far["body"], True)
    COLLAR_TUBE.add(body, "collar", pairs(range(3)), pairs(range(5)))
    COLLAR_TUBE.add(far["body"], "collar", ((0, 2),), ((0, 2), (2, 4)), far=True)
    NECK_TUBE.add(neck, "neck", pairs(range(3)), pairs(range(5)))
    NECK_TUBE.add(far["neck"], "neck", ((0, 1),), ((0, 2), (2, 4)), far=True, laps=(0, LAP))
    NECK2_TUBE.add(neck2, "neck2", pairs(range(4)), pairs(range(5)))
    NECK2_TUBE.add(far["neck2"], "neck2", ((1, 2),), ((0, 2), (2, 4)), far=True, laps=(LAP, LAP))
    add_head(head), add_head(far["head"], True), add_jaw(jaw), add_jaw(far["jaw"], True)
    TAIL_TUBE.add(tail, "tail", pairs(range(3)), pairs(range(4)))
    TAIL_TUBE.add(far["tail"], "tail", ((0, 2),), ((0, 1), (1, 3)), far=True)
    for side in (1, -1):
        add_eye(head, side), add_eye(far["head"], side, True)
    for name, side in (("right", 1), ("left", -1)):
        for part, leg in LEGS.items():
            upper = model.bone(f"{part}_leg_{name}", "body", pivot(flipped(leg.joint, side)))
            lower = model.bone(f"{part}_foot_{name}", f"{part}_leg_{name}", pivot(flipped(leg.elbow, side)))
            leg.add(upper, side, (0, 1)), leg.add(lower, side, range(2, 7)), leg.add_web(lower, side)
            for bone, stations in ((f"{part}_leg_{name}", (0, 1)), (f"{part}_foot_{name}", (2, 4, 6))):
                far[bone] = Mesh()
                leg.add(far[bone], side, stations, far=True)
            leg.add_web(far[f"{part}_foot_{name}"], side, far=True)
    pack(model)
    return model


def pack(model):
    """Finds every part a place on the texture, the largest first, and moves its texture coordinates there."""
    every = model.faces() + [face for mesh in model.far.values() for face in mesh.faces]
    islands = {}
    for face in every:
        islands.setdefault(face.island, []).append(face)
    boxes = {}
    for name, faces in islands.items():
        uvs = np.concatenate([np.asarray(f.uvs) for f in faces])
        low = np.floor(uvs.min(axis=0) + 1e-6)
        boxes[name] = low, (np.ceil(uvs.max(axis=0) - 1e-6) - low).astype(int) + 5
    for order in (lambda n: -boxes[n][1].prod(), lambda n: -boxes[n][1][0], lambda n: -boxes[n][1][1], lambda n: -boxes[n][1].max()):
        places = arrange(boxes, sorted(boxes, key=lambda n: (order(n), n)))
        if places:
            break
    else:
        raise ValueError("no room on the texture for all parts")
    for name, faces in islands.items():
        shift = places[name] + 2 - boxes[name][0]
        for face in faces:
            face.uvs = [tuple(np.asarray(uv) + shift) for uv in face.uvs]


def arrange(boxes, names):
    """Puts every box into the first free place, column by column, or gives up."""
    taken, places = np.zeros((HEIGHT, WIDTH), int), {}
    for name in names:
        w, h = boxes[name][1]
        total = np.pad(taken, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
        free = total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w] == 0
        if not free.any():
            return None
        x, y = np.argwhere(free.T)[0]
        taken[y:y + h, x:x + w] = 1
        places[name] = np.array([x, y])
    return places


# ---------------------------------------------------------------------------------------------
# Painting. Texels are about a millimetre. Contrast between neighbours stays low; the large shapes carry the pattern.

OLIVE, PALE, CREAM = (105, 104, 74), (212, 200, 156), (236, 221, 170)


def blots(a, b, spacing, radius, seed, keep):
    """Irregular round blotches with a soft edge, scattered: 0..1."""
    fray = noise(a / 0.55, b / 0.55, seed + 5) - 0.5
    best = np.zeros(a.shape)
    row, column = np.floor(b / spacing), np.floor(a / spacing)
    for down in (-1, 0, 1):
        for aside in (-1, 0, 1):
            r, c = row + down, column + aside
            x, y = (c + 0.15 + 0.7 * cell_random(c, r, seed)) * spacing, (r + 0.15 + 0.7 * cell_random(c, r, seed + 1)) * spacing
            size = radius * (0.55 + 0.9 * cell_random(c, r, seed + 2))
            here = step(size + 0.18, size - 0.18, np.hypot((a - x) * 0.8, b - y) + 0.75 * size * fray) * (0.6 + 0.4 * cell_random(c, r, seed + 3))
            best = np.maximum(best, here * (cell_random(c, r, seed + 4) < keep))
    return best


def paint_shell(attrs):
    p, q, line, spoke = (attrs[..., i] for i in range(4))
    half = np.abs(q)
    rim = step(3.0, 4.0, line)
    cloud = 0.55 * noise(p / 3.1 + 9, q / 3.1 + 9, 3) + 0.30 * noise(p / 1.3, q / 1.3, 4) + 0.15 * noise(p / 0.5, q / 0.5, 5)
    colour = ramp(cloud, [0.25, 0.5, 0.75], [(88, 89, 67), (103, 102, 76), (117, 114, 85)])
    colour = mix(colour, (116, 98, 70), 0.42 * step(0.50, 0.72, noise(p / 4.2 + 3, q / 4.2 + 21, 8)))
    # The ribs shimmer through the skin of the disc as broad, blurred bands across.
    ribs = 0.5 + 0.5 * np.sin(2 * np.pi * (p - 0.035 * half * p / 4) / 2.15)
    colour = colour * (1 + 0.070 * (ribs - 0.5) * step(0.8, 2.0, half) * step(3.0, 2.4, line))[..., None]
    # Dim dark spots with frayed edges, unlike on the two sides.
    colour = mix(colour, (70, 70, 51), 0.46 * blots(p, q, 2.3, 0.62, 11, 0.80) + 0.30 * blots(p, q, 1.25, 0.26, 15, 0.45))
    # The soft rim is lighter and yellower, with fine folds that run out to its edge.
    colour = mix(colour, (138, 127, 87), 0.48 * step(0.05, 0.45, rim))
    outer = np.interp(spoke, [0, 2.0, 5.0, 13], [0.0, 0.25, 0.8, 1.0])
    folds = noise(spoke * 9.0, line * 0.9, 13)
    colour = colour * (1 + 0.13 * (folds - 0.5) * step(0.1, 0.5, rim) * outer)[..., None]
    # The step at the edge of the disc: a soft shadow just outside it, light on it.
    colour = mix(colour, (72, 69, 49), 0.42 * step(0.34, 0.06, np.abs(line - 3.17)) * step(1.5, 4.0, spoke))
    colour = mix(colour, (126, 119, 86), 0.26 * step(0.22, 0.05, np.abs(line - 2.90)) * step(1.5, 4.0, spoke))
    # Small blunt bumps in rows along the shell, clearest in front and on the rim behind.
    lane = half / 0.62
    number = np.round(lane)
    lane = lane + 0.35 * (noise(p / 1.7, half / 1.7, 23) - 0.5)
    number = np.round(lane)
    beat = p / 0.56 + 0.5 * (number % 2) + 0.5 * cell_random(number, 5, 21) + 0.8 * noise(p / 1.4, number * 0.8, 24)
    place = np.abs(beat - np.round(beat)) * 0.52
    bump = step(0.17, 0.07, np.hypot(place * 0.75, (lane - number) * 0.62)) * (cell_random(number, np.round(beat) + 90 * (q > 0), 22) < 0.62) * (number > 0)
    clear = np.maximum(step(-3.0, -8.0, p), 0.75 * step(4.5, 7.5, p)) + 0.35
    colour = mix(colour, (141, 135, 103), np.clip(0.26 * bump * clear, 0, 1))
    # The keel, low and blunt: light on its back, shade at its foot.
    keel = step(9.0, 5.5, p) * step(-10.4, -8.5, p)
    colour = mix(colour, (124, 117, 84), 0.42 * step(0.42, 0.10, half) * keel)
    colour = mix(colour, (76, 73, 52), 0.36 * step(0.34, 0.05, np.abs(half - 0.72)) * keel)
    # In front the edge is a thick welt over the neck with a crease behind it; elsewhere it is thin and pale.
    welt = step(4.2, 2.4, spoke)
    colour = mix(colour, (70, 66, 46), 0.55 * welt * step(0.32, 0.08, np.abs(line - 3.05)))
    colour = mix(colour, (134, 125, 88), 0.40 * welt * step(3.3, 3.7, line))
    return mix(colour, (163, 147, 98), 0.60 * step(3.86, 3.97, line) * (1 - 0.4 * welt))


def wrinkles(along, around, seed, wave=0.42):
    """Folds across the skin: soft dark lines that wander, end and begin again. 0..1."""
    bent = along / wave + 0.9 * noise(around / 1.1, along / 1.6, seed)
    number = np.floor(bent)
    line = step(0.30, 0.08, np.abs(bent - number - 0.5))
    return line * step(0.25, 0.5, noise(around / 0.9 + 7.3 * number, number * 0.77, seed + 1))


def skin(a, b, seed, base=OLIVE):
    grain = 0.6 * noise(a / 1.1, b / 1.1, seed) + 0.4 * noise(a / 0.32, b / 0.32, seed + 1)
    return np.array(base, float) * (0.88 + 0.24 * grain)[..., None]


def paint_bridge(attrs):
    """Under the soft rim, pale and a little pink; in the pockets of neck and legs loose olive skin."""
    m, along, wide, band = (attrs[..., i] for i in range(4))
    colour = mix(skin(along, wide, 61, (207, 195, 154)), (208, 176, 148), 0.45 * step(0.45, 0.75, noise(along / 1.6, wide / 1.6, 63)))
    pocket = np.maximum(step(4.4, 3.4, m), step(7.4, 8.4, m))
    folded = skin(along, wide, 64, (146, 139, 101)) * (1 - 0.10 * wrinkles(wide, along, 65, 0.5))[..., None]
    colour = mix(colour, folded, 0.85 * pocket * step(0.9, 1.15, band) * step(2.0, 1.55, band))
    colour = mix(colour, (138, 126, 94), 0.40 * step(0.35, 0.0, np.abs(band - 1.0)))  # the deep corner below the rim
    return mix(colour, (163, 147, 98), 0.7 * step(0.12, 0.03, band))


def paint_plastron(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    colour = ramp(0.6 * noise(z / 1.9, x / 1.9, 71) + 0.4 * noise(z / 0.7, x / 0.7, 72), [0.2, 0.5, 0.8], [(202, 176, 152), (217, 196, 170), (226, 210, 184)])
    # The bony plates shine through as slightly darker, greyish shapes with a soft edge; between them the skin is pinker.
    plate = np.maximum.reduce([step(1.25, 0.85, np.hypot((z + 3.4) / 2.6, (x - 3.1) / 1.9)), step(1.25, 0.85, np.hypot((z - 0.9) / 1.7, (x - 3.0) / 2.0)),
                               step(1.25, 0.85, np.hypot((z - 4.2) / 1.6, (x - 1.6) / 1.2))])
    colour = mix(colour, (190, 176, 150), 0.45 * plate)
    colour = mix(colour, (214, 178, 155), 0.32 * (1 - plate) * step(3.4, 1.0, x))
    out = np.interp(z, PLASTRON[:, 2], PLASTRON[:, 0]) - x
    return mix(colour, (176, 156, 118), 0.5 * step(0.9, 0.1, out))


def throat_marks(z, low, seed):
    """Pale yellowish flecks, drawn out along the throat."""
    fleck = 0.7 * noise(z / 0.62, low / 0.34, seed) + 0.3 * noise(z / 0.30, low / 0.22, seed + 1)
    return step(0.52, 0.72, fleck)


def turned_down(x, y, z):
    """How far round the neck and head a place lies: 0 on the nape, 1 on the throat."""
    return np.arctan2(np.abs(x), y - np.interp(-z, [8.0, 13.9, 16.8, 18.0], [3.70, 4.28, 4.62, 4.66])) / np.pi


def throat(colour, below, z):
    colour = mix(colour, PALE, 0.80 * step(0.47, 0.72, below))
    return mix(colour, CREAM, 0.50 * throat_marks(z, 5.4 * below, 84) * step(0.45, 0.60, below))


def paint_neck(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    below = turned_down(x, y, z)
    return throat(skin(z, 5.4 * below, 81), below, z) * (1 - 0.13 * wrinkles(z, 5.4 * below, 86, 0.36))[..., None]


def paint_collar(attrs):
    z, s, y = attrs[..., 4], attrs[..., 1], attrs[..., 3]
    colour = mix(skin(z, s, 88, (104, 100, 71)), PALE, 0.80 * step(3.6, 2.3, y))
    return colour * (1 - 0.14 * wrinkles(z, s, 89, 0.45))[..., None] * (1 - 0.22 * step(-10.6, -9.6, z))[..., None]


def paint_head(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    lip = np.interp(-z, [16.7, 19.3, 20.35, 21.2, 21.8], [3.9, 3.98, 4.14, 4.26, 4.34])
    ahead = step(-18.9, -19.5, z)
    below = turned_down(x, y, z)
    front = step(-18.7, -19.5, z)[..., None]
    base = skin(z, 5.4 * below, 81)
    # Ahead of the corner of the mouth only the lip is pale, behind it the whole throat.
    colour = throat(base, below, z) * (1 - front) + mix(base, PALE, 0.75 * step(lip + 0.62, lip + 0.12, y)) * front
    colour = colour * (1 - 0.13 * wrinkles(z, 5.4 * below, 86, 0.36) * step(-18.6, -17.4, z))[..., None]
    # Fine dark lines run from the eye to the snout, down to the mouth and back over the temple.
    dz, dy = z - EYE_CENTRE[2], y - EYE_CENTRE[1] + 0.10
    away, turn = np.hypot(dz, dy), np.degrees(np.arctan2(dy, dz))
    for angle, reach, strength in ((-160, 1.9, 0.60), (-124, 1.35, 0.42), (-88, 1.35, 0.55), (-48, 1.6, 0.45), (-14, 2.1, 0.60)):
        aside = np.radians(np.abs((turn - angle + 180) % 360 - 180)) * away
        colour = mix(colour, (50, 47, 34), strength * step(0.115, 0.045, aside) * step(reach, reach - 0.6, away))
    # Between the eyes a dim dark bar, then the fleshy upper lip.
    colour = mix(colour, (76, 72, 51), 0.40 * step(0.32, 0.10, np.abs(z + 20.75 - 0.25 * s)) * step(1.0, 0.7, s))
    colour = mix(colour, (170, 159, 116), 0.65 * ahead * step(lip + 0.30, lip + 0.16, y) * (1 - 0.8 * step(-21.3, -21.75, z)))
    return mix(colour, (58, 48, 36), 0.60 * ahead * step(lip + 0.10, lip + 0.02, y))


def paint_snout(attrs):
    z, y = attrs[..., 4], attrs[..., 3]
    colour = mix(skin(z, y, 97), (132, 122, 86), 0.55 * step(5.05, 4.75, y))
    return mix(colour, (140, 124, 94), 0.50 * step(-22.60, -22.95, z))


def paint_nostrils(attrs):
    """The flat end of the snorkel with two round holes."""
    x, y = attrs[..., 0], attrs[..., 1]
    colour = np.full((*x.shape, 3), (142, 124, 94.0))
    return np.where((np.hypot((x - 0.42) / 0.30, (y - 0.02) / 0.42) < 1)[..., None], (26, 21, 18), colour)


def paint_jaw(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    colour = mix(skin(z, s, 101, PALE), CREAM, 0.60 * throat_marks(z, s, 103))
    colour = mix(colour, (112, 105, 74), 0.40 * step(0.42, 0.70, noise(z / 0.5 + 3, s / 0.35, 105)))
    colour = mix(colour, (186, 172, 128), 0.75 * step(0.34, 0.24, s))
    colour = mix(colour, (120, 112, 80), 0.75 * step(-21.0, -21.6, z))
    return mix(colour, (52, 42, 33), 0.80 * step(0.10, 0.03, s))  # the line of the closed mouth


def paint_mouth(attrs):
    return ramp(attrs[..., 1], [0, 0.35, 0.55, 0.7, 1], [(196, 140, 126), (168, 104, 96), (92, 56, 50), (164, 112, 100), (190, 146, 130)])


def paint_eye(attrs):
    """Brass yellow with a round pupil, in a narrow dark ring."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.34, 0.44, 0.52, 0.74, 0.90], [(14, 13, 12), (34, 28, 16), (196, 170, 88), (158, 132, 62), (48, 42, 28)])
    return np.where(((np.abs(a - 0.20) < 0.12) & (np.abs(b - 0.26) < 0.12))[..., None], (236, 236, 226), colour)


def paint_lid(attrs):
    turn, foot, up = (attrs[..., i] for i in range(3))
    colour = mix(np.full((*turn.shape, 3), (126, 119, 84.0)), OLIVE, foot)
    return mix(colour, (52, 47, 34), 0.7 * step(0.30, 0.05, foot))


def paint_leg(attrs, seed):
    a, b, up, station = (attrs[..., i] for i in range(4))
    colour = skin(a, b, seed)
    under = step(0.70, -0.45, up)
    colour = mix(colour, (184, 168, 126), 0.75 * under)
    colour = colour * (1 - 0.10 * wrinkles(a, b, seed + 3, 0.42) * step(5.2, 4.4, station))[..., None]
    # Dim blotches, and on the foot the toes as low ridges with darker web between them.
    colour = mix(colour, (76, 73, 51), 0.35 * step(0.58, 0.74, noise(a / 0.9 + 3, b / 0.9, seed + 6)) * (1 - under))
    return mix(colour, (128, 119, 82), 0.30 * step(4.8, 5.8, station) * (1 - under))


def paint_web(attrs):
    """Five toes in a full web with a scalloped edge."""
    across, ahead = attrs[..., 0], attrs[..., 1]
    aside = np.abs(across * 5 % 1.0 - 0.5) * 2
    colour = mix(np.full((*across.shape, 3), (112, 105, 73.0)), (134, 125, 87), step(0.55, 0.25, aside))
    colour = mix(colour, (86, 81, 57), 0.6 * step(0.65, 0.95, aside))
    colour = mix(colour, (150, 138, 98), 0.35 * step(0.55, 0.85, ahead))
    # The outer two toes are held in the web and make it broader there.
    reach = np.interp(across, [0, 0.12, 0.3, 0.6, 0.8, 0.93, 1.0], [0.42, 0.68, 0.80, 0.90, 0.92, 0.70, 0.40]) - 0.13 * step(0.4, 0.95, aside)
    return colour, ahead < reach


def paint_claw(attrs):
    return ramp(attrs[..., 0], [0, 0.35, 1], [(138, 124, 88), (172, 158, 122), (198, 184, 150)])


def paint_tail(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    return mix(skin(p, s, 121), PALE, 0.7 * step(1.0, 1.7, s / np.maximum(np.interp(z, [6.6, 9.2, 11.6], [1.0, 0.62, 0.2]), 0.1))) * (1 - 0.10 * wrinkles(p, s, 123))[..., None]


PAINTERS = {"shell": paint_shell, "bridge": paint_bridge, "plastron": paint_plastron, "collar": paint_collar, "neck": paint_neck, "neck2": paint_neck, "head": paint_head,
            "snout": paint_snout, "nostrils": paint_nostrils, "jaw": paint_jaw, "mouth": paint_mouth, "eye": paint_eye, "lid": paint_lid, "tail": paint_tail,
            "front": lambda m: paint_leg(m, 131), "hind": lambda m: paint_leg(m, 151), "front_web": paint_web, "hind_web": paint_web, "claw": paint_claw}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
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
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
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


def roof(point):
    """How high a joint may reach at a place, seen from the body: to the shell, and beside it not much higher."""
    x, z = abs(point[0]), np.clip(point[2], -10.5, 10.5)
    out = np.interp(z, EDGE[1:, 2], EDGE[1:, 0])
    return min(height(min(x, out), z) + 3.0 * max(0.0, x - out), 4.6)


def planted(leg, target, lift=0.0, body=np.eye(3), shift=(0, 0, 0), yaw=0.0):
    """Puts the foot on a place of the ground (x, z), `lift` above it, while the body is turned and shifted; the sole tilts as little as the
    length of the leg allows, or as it takes to keep the elbow well below the shell. Returns the matrices seen from the body."""
    centre = np.array(BODY_PIVOT)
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
        lower, elbow = place(turn)
        knee = [elbow + (0, 1.35, 0), *(elbow + lower @ (p + (0, 0.1, 0) - leg.elbow) for p in leg.rings[3][1:4])]
        above = [p[1] - roof(p) for p in (centre + body.T @ (p - shift - centre) for p in knee)]
        return np.array([0.55 * turn[0], 0.25 * turn[1], 0.55 * turn[2], 40 * (np.linalg.norm(elbow - joint) - length), *(3 * max(0.0, a) for a in above)])
    # Which end of the sole touches the ground depends on the turn, so begin with the heel up, flat and with the toes up.
    across, best = np.cross(leg.heading, -UP), None
    for start in (0.35, 0.02, -0.3):
        turn, damping = start * across, 1e-3
        now = missed(turn)
        for _ in range(40):
            slope = np.stack([(missed(turn + 1e-5 * axis) - now) / 1e-5 for axis in np.eye(3)], axis=1)
            tried = turn - np.linalg.solve(slope.T @ slope + damping * np.eye(3), slope.T @ now)
            then = missed(tried)
            if then @ then < now @ now:
                small = now @ now - then @ then < 1e-7
                turn, now, damping = tried, then, damping * 0.3
                if small:
                    break
            else:
                damping *= 6
        if best is None or now @ now < best[0]:
            best = now @ now, turn
    turn = best[1]
    lower, elbow = place(turn)
    if abs(np.linalg.norm(elbow - joint) - length) > 0.05:
        raise ValueError(f"the {leg.island} leg does not reach {target}: {np.linalg.norm(elbow - joint):.2f} instead of {length:.2f}")
    upper = turning(body @ (leg.elbow - leg.joint), elbow - joint) @ body
    return body.T @ upper, body.T @ lower


CRAWL_SPEED = 0.8 * 22  # cm in a second
STANCE = 0.62           # share of the time a foot is on the ground
STEP = {"front": (8.25, -10.20), "hind": (8.70, 5.80)}  # the middle of a foot's way: x, z
CRAWL_TIME = 0.45


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water with spread legs, the feet sculling slowly and in turn; the long neck feels about.
    idle = animkit.Clip(4.0, 48)
    idle.track("body", "position", lambda phase: (0, 0.05 * sine(phase, 1), 0))
    idle.rotate("body", lambda phase: (-5 + 1.0 * sine(phase, 1, 60), 0, 1.2 * sine(phase, 1, 20)))
    idle.rotate("neck", lambda phase: (-5 + 2 * sine(phase, 1, 90), 4 * sine(phase, 1, 30), 0))
    idle.rotate("neck2", lambda phase: (-2 + 2 * sine(phase, 1, 120), 5 * sine(phase, 1, 60), 0))
    idle.rotate("head", lambda phase: (9 + 2 * sine(phase, 1, 150), 5 * sine(phase, 1, 90), 0))
    idle.rotate("tail", lambda phase: (6 + 2 * sine(phase, 1, 100), 5 * sine(phase, 1, 160), 0))
    for side, late in (("right", 0), ("left", 180)):
        def front(phase, l=late):
            stroke, turned = sine(phase, 2, l), sine(phase, 2, l + 90)
            return swung(FRONT, 4 + 8 * stroke, 0, 4 + 13 * stroke, 16 + 4 * turned, 22 - 14 * turned)

        def hind(phase, l=late + 180):
            stroke, turned = sine(phase, 2, l), sine(phase, 2, l + 90)
            return trailing(-16 + 7 * stroke, -8, -24 + 9 * stroke, -16 + 5 * turned, 16 - 10 * turned)
        move_leg(idle, "front", side, front), move_leg(idle, "hind", side, hind)
    clips["idle"] = idle

    # Paddling: a front leg and the opposite hind leg push back together with the web turned against the water, and come forward
    # again with the foot drawn through it flat. The way forward is a little faster. The flat shell hardly rolls.
    def paddle(length, steps, strength, drawn):
        """`drawn` is how far the neck is pulled into the shell, in centimetres."""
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
                return swung(FRONT, 5 + 22 * strength * reach, -4 - 4 * push, 4 + 38 * strength * late, 14 - 8 * push, 28 + 32 * push)

            def hind(phase, b=begin + 0.5):
                reach, push = stroke(phase, b)
                late, _ = stroke(phase, b + 0.06)
                return trailing(-22 + 22 * strength * reach, -11 - 2 * push, -30 + 20 * strength * late, -18 - 6 * push, 13 - 15 * late)
            move_leg(clip, "front", side, front), move_leg(clip, "hind", side, hind)
        clip.track("body", "position", lambda phase: (0, 0.015 * strength * sine(phase, 2), 0))
        clip.rotate("body", lambda phase: (0.6 * sine(phase, 2, 40), 1.4 * strength * sine(phase, 1, 100), 1.2 * strength * sine(phase, 1, 30)))
        clip.track("neck", "position", lambda phase: (0, 0, drawn * CM))
        clip.rotate("neck", lambda phase: (3 - 0.3 * sine(phase, 2, 40), -0.8 * strength * sine(phase, 1, 100), 0))
        clip.rotate("neck2", lambda phase: (2, -0.4 * strength * sine(phase, 1, 100), 0))
        clip.rotate("head", lambda phase: (-4 - 0.3 * sine(phase, 2, 40), -0.4 * strength * sine(phase, 1, 100), -1.0 * strength * sine(phase, 1, 30)))
        clip.rotate("tail", lambda phase: (6, 6 * strength * sine(phase, 1, 170), 0))
        return clip
    clips["swim"] = paddle(1.2, 24, 1.0, -0.8)
    clips["dart"] = paddle(0.5, 24, 1.15, 1.8)

    # Walking, on land and on the bottom: a front foot and the opposite hind foot are on the ground together, and for a moment all
    # four are. On the ground a foot goes back exactly as fast as the animal goes ahead.
    crawl = animkit.Clip(CRAWL_TIME, 32)
    stride = CRAWL_SPEED * STANCE * CRAWL_TIME

    def body_turn(phase):
        return -0.6 + 0.7 * sine(phase, 2, 60), 4.0 * sine(phase, 1, 90 - 180 * 0.62), 1.4 * sine(phase, 1, 40)

    def body_shift(phase):
        return np.array([0, 0.08 + 0.10 * sine(phase, 2, 20), 0])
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
                way, lift = 0.5 * np.cos(np.pi * swing), 1.1 * np.sin(np.pi * swing)
            rx, ry, rz = body_turn(phase)
            x, z = STEP[part]
            return planted(leg, (x, z + stride * way), lift, matrix_of(rx, ry * sign, rz * sign), body_shift(phase))
        return at_phase
    for side, begin in (("right", 0.0), ("left", 0.5)):
        move_leg(crawl, "front", side, walking("front", side, begin))
        move_leg(crawl, "hind", side, walking("hind", side, (begin + 0.5) % 1.0))
    crawl.rotate("neck", lambda phase: (-6 + 1.0 * sine(phase, 2, 120), -2.6 * sine(phase, 1, 90 - 180 * 0.62), 0))
    crawl.rotate("neck2", lambda phase: (-3, -1.0 * sine(phase, 1, 90 - 180 * 0.62), 0))
    crawl.rotate("head", lambda phase: (9 + 0.8 * sine(phase, 2, 160), -0.4 * sine(phase, 1, 90 - 180 * 0.62), -1.4 * sine(phase, 1, 40)))
    crawl.rotate("tail", lambda phase: (2, 5 * sine(phase, 1, 100), 0))
    clips["crawl"] = crawl

    # Lying on the bottom or basking: the plastron on the ground, the neck drawn in by half, the feet beside the shell.
    rest = animkit.Clip(6.0, 24)
    breath = lambda phase: 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    sunk = np.array([0, -1.30, 0])
    rest.hold("body", "position", sunk * CM)
    rest.hold("neck", "position", (0, -0.03, 3.3 * CM))
    rest.rotate("neck", lambda phase: (3 - 0.8 * breath(phase), 1.5 * sine(phase, 1, 40), 0))
    rest.rotate("neck2", lambda phase: (4 - 0.6 * breath(phase), 1.5 * sine(phase, 1, 60), 0))
    rest.rotate("head", lambda phase: (-4 + 1.0 * breath(phase), 2 * sine(phase, 1, 80), 0))
    rest.hold("tail", "rotation", (4, 10, 0))
    lying = {"front": planted(FRONT, (8.40, -12.00), shift=sunk, yaw=0), "hind": planted(HIND, (8.70, 5.60), shift=sunk, yaw=-40)}
    for side in ("right", "left"):
        for part in LEGS:
            move_leg(rest, part, side, lambda phase, p=part: lying[p])
    clips["rest"] = rest

    # Biting, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
    clips["gape"] = gape
    return clips


def measures():
    """What the code of the species needs to know, as shares of the length of the shell."""
    every = np.array([p for face in TURTLE.faces() for p in face.points]) / CM
    print(f"width {2 * EDGE[:, 0].max() / 22:.3f}, height {(max(MIDLINE[1]) - PLASTRON[:, 1].min()) / 22:.3f}, jaws meet at {JAW[-1][1][0][1] / 22:.3f}, "
          f"tip of the jaws {-JAW[-1][0] / 22:.3f}, z {every[:, 2].min() / 22:.3f} to {every[:, 2].max() / 22:.3f}, lowest {every[:, 1].min():.3f} cm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    TURTLE = build()
    print(f"{len(TURTLE.faces())} faces, {TURTLE.far_faces()} from afar")
    measures()
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", TURTLE.json(bounds=(1, 1, 0.1)))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(TURTLE) if args.layout else paint(TURTLE)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    check_layout(TURTLE)
