"""Arrau turtle or giant South American river turtle (Podocnemis expansa): model, textures and animations.

    python tools/species/arrau_turtle.py            writes the geometry, the animations and the textures of both sexes
    python tools/species/arrau_turtle.py --layout   writes textures that show the layout instead

A grown one with a straight carapace length of 65 cm at real size, 16 units to the block, so 10.4 units along the middle of
the shell; head, neck, limbs and tail come on top. The middle of the carapace is x = 0, z = 0. It stands on its feet at
y = 0 with the plastron 2.7 cm above the ground.

All numbers here are centimetres; `put` turns them into units. The corners of the shell lie on closed lines round the
animal, which are seams of the scutes, and eleven spokes on each side cross them: 5 vertebrals, 4 pairs of costals and 12
pairs of marginals, which are only painted. Side-necked turtles of this family have no nuchal, so the first marginals meet
in the middle. Proportions from photos: shell 0.78 as broad as long, broadest at two thirds from the front, 0.32 as high,
highest before the middle, its rim high above the neck, low at the bridge and drawn out flat behind.

The male is the smaller sex and keeps the yellow marks of the young on a dark head; the head of a grown female is plain brown.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "arrau_turtle"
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
    """Adds a face given in centimetres."""
    if inside is not None:
        inside = np.asarray(inside, float) * CM
    mesh.add([np.asarray(p, float) * CM for p in points], uvs, inside=inside, **more)


# ---------------------------------------------------------------------------------------------
# Carapace. Every list has one entry per spoke, 0 in the middle of the front, 10 in the middle of the back.

EDGE = np.array([(0, 15.0, -32.5), (6.8, 14.4, -31.7), (14.0, 12.0, -27.4), (19.0, 9.5, -20.0), (22.2, 7.8, -10.5), (24.3, 7.0, -0.5),
                 (25.3, 6.8, 9.5), (24.2, 7.0, 18.5), (19.0, 7.6, 26.3), (9.8, 8.3, 31.4), (0, 8.7, 32.5)])
# Seam between the marginals and the scutes within: x, z.
INNER = np.array([(0, -26.8), (6.4, -26.3), (11.8, -22.8), (15.8, -16.4), (18.6, -8.4), (20.2, 0.2), (20.8, 8.6), (19.4, 16.0), (15.0, 21.9),
                  (8.4, 25.3), (0, 26.2)])
# Seam round the vertebrals: x, z. Its widest places, where the seams of the costals begin, are odd, its narrowest even.
VERTEBRAL = np.array([(0, -26.8), (6.4, -26.3), (5.0, -15.8), (7.6, -10.2), (5.4, -3.8), (7.9, 2.2), (5.2, 8.6), (6.8, 13.8), (4.0, 19.0), (8.4, 25.3), (0, 26.2)])
RIDGE = np.array([-26.8, -22.4, -16.2, -10.2, -3.8, 2.2, 8.6, 13.8, 19.2, 23.2, 26.2])
MIDLINE = ((-32.5, -29.5, -26.8, -22.4, -16.2, -10.2, -3.8, 2.2, 8.6, 13.8, 19.2, 23.2, 26.2, 29.4, 32.5),
           (15.0, 16.9, 18.3, 20.2, 22.0, 23.1, 23.5, 23.3, 22.4, 20.8, 17.9, 14.9, 12.4, 10.2, 8.7))
# Height over the width: a full arch in front, behind drawn out into a flat brim.
VAULT = (0, 0.18, 0.34, 0.5, 0.66, 0.82, 0.91, 1.0)
VAULT_FRONT, VAULT_BEHIND = np.array((1.0, 0.985, 0.95, 0.88, 0.76, 0.51, 0.29, 0.0)), np.array((1.0, 0.975, 0.91, 0.80, 0.61, 0.31, 0.12, 0.0))


def height(x, z):
    out = np.interp(z, EDGE[1:, 2], EDGE[1:, 0])
    rim = np.interp(z, EDGE[1:, 2], EDGE[1:, 1])
    vault = VAULT_FRONT + (VAULT_BEHIND - VAULT_FRONT) * step(-4.0, 20.0, z)
    return rim + (np.interp(z, *MIDLINE) - rim) * np.interp(np.abs(x) / max(out, 1e-6), VAULT, vault)


def carapace_lines():
    """The closed lines from the ridge outwards, each 11 points of the right side."""
    def place(row):
        return np.array([(x, height(x, z), z) for x, z in row])
    return [place([(0, z) for z in RIDGE]), place(VERTEBRAL), place(VERTEBRAL + 0.52 * (INNER - VERTEBRAL)), place(INNER),
            place(INNER + 0.5 * (EDGE[:, [0, 2]] - INNER)), EDGE.copy()]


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
OUTER = len(SHELL) - 1  # the line of the rim
SHELL_DENSITY = 3.3
SHELL_ORIGIN = np.array([120.0, 108.0])  # texel of the middle of the shell; the right side is above it
FAR_SPOKES = (0, 1, 2, 4, 6, 7, 8, 9, 10)


def add_carapace(mesh, far=False):
    bands, spokes = (((0, 1), (1, 3), (3, 5)), FAR_SPOKES) if far else (pairs(range(OUTER + 1)), range(11))
    for a, b in bands:
        for k, m in pairs(spokes):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(SHELL[i][j], side) for i, j in corners],
                    [SHELL_ORIGIN + np.array([SHELL_FLAT[i][j][0], -side * SHELL_FLAT[i][j][1]]) * SHELL_DENSITY for i, j in corners],
                    inside=(0, 0.0, 0.5), island="shell", mirrored=far,
                    attrs=[(SHELL_FLAT[i][j][0], side * SHELL_FLAT[i][j][1], np.linalg.norm(SHELL_FLAT[i][j] - SHELL_FLAT[OUTER][j]), j) for i, j in corners])


# ---------------------------------------------------------------------------------------------
# Underside: from the rim in to the bridge, or to the bare skin in front and behind, and from there to the plastron, which is
# much smaller than the carapace.

PLASTRON = np.array([(0, 4.6, -28.2), (6.4, 4.4, -27.2), (11.0, 3.6, -22.4), (13.2, 3.0, -14.5), (14.6, 2.7, -7.0), (15.0, 2.7, 0.0),
                     (14.6, 2.7, 7.5), (12.6, 2.8, 14.5), (9.8, 3.1, 20.5), (5.4, 3.5, 25.2), (0, 3.5, 25.2)])
UNDER = np.array([(0, 11.6, -23.5), (7.5, 11.0, -23.2), (13.0, 9.0, -19.5), (17.6, 6.6, -14.0), (20.2, 5.2, -7.5), (21.6, 4.7, 0.5),
                  (21.8, 4.6, 8.5), (19.4, 5.2, 15.5), (14.6, 6.5, 20.8), (8.0, 7.2, 23.8), (0, 7.4, 24.4)])
STRIP_ALONG = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff((EDGE + PLASTRON) / 2, axis=0), axis=1))])
STRIP_WIDE = np.stack([np.zeros(11), np.linalg.norm(UNDER - EDGE, axis=1), np.linalg.norm(UNDER - EDGE, axis=1) + np.linalg.norm(PLASTRON - UNDER, axis=1)])
STRIP_CORNER, STRIP_DENSITY = (247, 200), 2.7
PLASTRON_ORIGIN, PLASTRON_DENSITY = (326, 151), 2.75


def add_belly(mesh, far=False):
    spokes = FAR_SPOKES if far else range(11)
    lines = [EDGE, UNDER, PLASTRON]
    for k, m in pairs(spokes):
        for a, b in ((0, 2),) if far else ((0, 1), (1, 2)):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(lines[i][j], side) for i, j in corners],
                    [(STRIP_CORNER[0] + STRIP_ALONG[j] * STRIP_DENSITY, STRIP_CORNER[1] + STRIP_WIDE[i][j] * STRIP_DENSITY) for i, j in corners],
                    inside=(0, 14.0, 0), island="bridge", mirrored=far or side == -1,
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
NECK = [(-22.0, 8.7, 6.4, 4.4), (-28.5, 9.0, 5.6, 4.3), (-34.0, 10.0, 4.6, 4.0), (-39.6, 11.2, 3.5, 3.3)]
TAIL = [(20.0, 6.0, 3.0, 2.4), (28.0, 5.3, 1.8, 1.6), (34.2, 3.7, 0.45, 0.45)]
# From the groove along the forehead over the brow and the temple to the edge of the upper jaw; behind the corner of the mouth on to
# the throat. x, y, and how much further back or ahead than its ring a point lies. The head is broadest at the ear drum and ends in a blunt snout, which stands out above the mouth.
HEAD = [(-37.4, [(0, 14.6), (2.4, 14.1), (4.1, 12.2), (4.0, 9.9), (2.1, 8.0), (0, 7.5)]),
        (-41.2, [(0, 15.3), (2.7, 15.1), (4.5, 12.6), (4.75, 9.8), (2.6, 7.7), (0, 7.3)]),
        (-45.0, [(0, 15.0), (2.5, 15.2), (3.75, 12.8), (3.90, 10.1), (2.2, 8.0), (0, 7.7)]),
        (-47.8, [(0, 14.3), (1.75, 14.6), (2.65, 12.6), (2.80, 10.2)]),
        (-49.6, [(0, 13.7), (1.05, 13.85), (1.62, 12.4), (1.88, 10.25)]),
        (-50.5, [(0, 13.45, -0.55), (0.80, 13.45, -0.5), (1.12, 12.3, -0.25), (1.15, 10.6)])]
JAW = [(-44.9, [(3.85, 10.15), (2.25, 8.1), (0, 7.8)]),
       (-47.7, [(2.75, 10.25), (1.65, 8.6), (0, 8.4)]),
       (-49.5, [(1.85, 10.30), (1.10, 9.1), (0, 8.95)]),
       (-50.35, [(1.08, 10.62), (0.70, 9.75), (0, 9.75)])]
MOUTH, LIP = 2, 3  # the ring at the corner of the mouth, and the point of a ring that is the edge of the upper jaw
NECK_PIVOT, HEAD_PIVOT, JAW_PIVOT, TAIL_PIVOT = (0, 9.0, -27.5), (0, 11.2, -38.6), (0, 10.0, -45.2), (0, 5.8, 23.0)
MOUTH_PATCH = (396, 82, 12, 12)


def rings_of(table):
    return [[(x, y, z + sum(ahead)) for x, y, *ahead in row] for z, row in table]


HALF = (0, 45, 90, 135, 180)
NECK_TUBE = Tube(round_rings(NECK, HALF), 3.7, (331, 5), 2)
HEAD_TUBE = Tube(rings_of(HEAD), 5.6, (247, 5), 2)
JAW_TUBE = Tube(rings_of(JAW), 5.6, (331, 72), 0)
TAIL_TUBE = Tube(round_rings(TAIL, (0, 60, 120, 180)), 3.4, (248, 87), 1)
SNOUT_CORNER, SNOUT_DENSITY = (369, 74), 6.5


def inside_mouth(place):
    x, y, w, h = MOUTH_PATCH
    return [(x + 2 + u * (w - 4), y + 2 + v * (h - 4)) for u, v in place]


def add_snout(mesh, far=False):
    """The front of the snout with the nostrils, both halves from the same texels."""
    tip = HEAD_TUBE.rings[-1]
    foot = tip[LIP] * (0, 1, 1)
    for side in (1, -1):
        for corners in ((tip[0], tip[1], tip[2], tip[3]), (tip[0], tip[3], foot)):
            put(mesh, [flipped(p, side) for p in corners], [(SNOUT_CORNER[0] + p[0] * SNOUT_DENSITY, SNOUT_CORNER[1] + (13.45 - p[1]) * SNOUT_DENSITY) for p in corners],
                outward=(0, 0, -1), island="snout", mirrored=far or side == -1, attrs=[(p[0], p[1]) for p in corners])


def add_head(mesh, far=False):
    tube = HEAD_TUBE
    last = len(tube.rings) - 1
    if far:
        tube.add(mesh, "head", ((0, MOUTH),), ((0, 1), (1, LIP), (LIP, 5)), far=True)
        tube.add(mesh, "head", ((MOUTH, last),), ((0, 1), (1, LIP)), far=True)
        add_snout(mesh, True)
        return
    tube.add(mesh, "head", pairs(range(MOUTH + 1)), pairs(range(6)))
    tube.add(mesh, "head", pairs(range(MOUTH, last + 1)), pairs(range(LIP + 1)))
    for i, j in pairs(range(MOUTH, last + 1)):
        a, b = tube.rings[i][LIP], tube.rings[j][LIP]
        put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], inside_mouth([(0, 0.1), (0, 0.3), (1, 0.3), (1, 0.1)]), outward=(0, -1, 0), island="mouth", mirrored=True)
    ring = tube.rings[MOUTH] + (0, 0, 0.05)
    put(mesh, [ring[3], ring[4], flipped(ring[4], -1), flipped(ring[3], -1)], inside_mouth([(0, 0.5), (0.3, 1), (0.7, 1), (1, 0.5)]), outward=(0, 0, -1), island="mouth", mirrored=True)
    add_snout(mesh)


BARBEL = (374, 100)


def add_jaw(mesh, far=False):
    tube = JAW_TUBE
    tube.add(mesh, "jaw", ((0, 3),) if far else pairs(range(4)), ((0, 2),) if far else ((0, 1), (1, 2)), far=far)
    if far:
        return
    for i, j in pairs(range(4)):
        a, b = tube.rings[i][0], tube.rings[j][0]
        put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], inside_mouth([(0, 0.7), (0, 0.95), (1, 0.95), (1, 0.7)]), outward=(0, 1, 0), island="mouth", mirrored=True)
    tip = tube.rings[-1]
    put(mesh, [tip[0], tip[1], flipped(tip[1], -1), flipped(tip[0], -1)], [tube.uv(3, 0) - (1.5, 0), tube.uv(3, 1) - (1.5, 0), tube.uv(3, 1), tube.uv(3, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)
    # Two short barbels under the chin.
    for side in (1, -1):
        root = np.array([0.75, 8.85, -48.6])
        put(mesh, [flipped(root + d, side) for d in ((0, 0.15, -0.35), (0, 0.15, 0.35), (0.12, -1.0, 0.25))],
            [(BARBEL[0] + a, BARBEL[1] + b) for a, b in ((1, 1), (4, 1), (2.5, 7))], outward=(side, 0, 0), island="barbel", mirrored=side == -1, attrs=[(0, 0), (1, 0), (0.5, 1)])


# The eye lies far forward and high up, looks to the side, ahead and up, and stands out in a low wall of lids.
EYE_CENTRE, EYE_NORMAL, EYE_RADIUS = np.array([2.72, 13.75, -46.75]), unit((0.80, 0.42, -0.42)), 0.98
EYE_CORNER, LID_CORNER = (314, 82), (400, 180)


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1]) - EYE_NORMAL * np.dot(EYE_NORMAL, (0, 0, -1)))
    up = np.cross(EYE_NORMAL, ahead)
    up = up if up[1] > 0 else -up
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + 0.92 * np.sin(t) * up for t in turns]

    def uv(i):
        return EYE_CORNER[0] + 7 - np.cos(turns[i]) * 6.4, EYE_CORNER[1] + 7 - np.sin(turns[i]) * 6.4
    more = dict(outward=flipped(EYE_NORMAL, side), island="eye", mirrored=far or side == -1)
    for picks in ((0, 3, 4, 7),) if far else ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        put(mesh, [flipped(EYE_CENTRE + EYE_RADIUS * (1.0 if not far else 1.1) * wheel[i], side) for i in picks], [uv(i) for i in picks],
            attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], **more)
    if far:
        return
    rim = [EYE_CENTRE + 0.06 * EYE_NORMAL + EYE_RADIUS * w for w in wheel]
    foot = [EYE_CENTRE - 0.85 * EYE_NORMAL + 1.42 * EYE_RADIUS * w for w in wheel]
    for i in range(8):
        j = (i + 1) % 8
        corners = ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))
        put(mesh, [flipped(p, side) for p in (rim[i], rim[j], foot[j], foot[i])], [(LID_CORNER[0] + 1 + 4 * a, LID_CORNER[1] + 1 + 7 * b) for a, b in corners],
            inside=flipped(EYE_CENTRE - 2.0 * EYE_NORMAL, side), island="lid", mirrored=side == -1, attrs=[(a, b, wheel[a % 8] @ up) for a, b in corners])


# ---------------------------------------------------------------------------------------------
# Legs: six-sided rings with a flat sole, along the upper leg, the lower leg and the foot.

ROUND = (-125, 180, 118, 62, 0, -55, -125)
LEG_DENSITY = 3.3
CLAW_SIZE = (40, 21)


class Leg:
    """Each station: middle, half width, half thickness, and the direction in which the back of the leg looks. The
    first two belong to the upper leg; the lower leg begins a little inside it. `heading` is where the toes point."""

    def __init__(self, stations, joint, elbow, heading, claws, reach, corner, claw_corner):
        self.stations = [(np.asarray(c, float), w, t, np.asarray(d, float)) for c, w, t, d in stations]
        self.joint, self.elbow, self.heading = np.asarray(joint, float), np.asarray(elbow, float), unit(heading)
        self.claws, self.reach, self.claw_corner = claws, reach, claw_corner
        middles = np.array([s[0] for s in self.stations])
        self.rings = []
        for i, (c, w, t, dorsal) in enumerate(self.stations):
            way = unit(middles[min(i + 1, len(middles) - 1)] - middles[max(i - 1, 0)]) if i > 2 else unit(middles[1] - middles[0])
            back = unit(dorsal - way * (dorsal @ way))
            across = np.cross(way, back)
            self.rings.append(np.array([c + w * np.cos(a) * across + t * np.sin(a) * back for a in np.radians(ROUND)]))
        steps = np.linalg.norm(np.diff(middles, axis=0), axis=1)
        steps[1] = 1.6  # a gap in the layout between the two pieces
        self.along = np.concatenate([[0], np.cumsum(steps)])
        self.arc = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]) for r in self.rings]
        self.arc = [a - (a[2] + a[3]) / 2 for a in self.arc]
        self.corner = np.asarray(corner, float) - (0, min(a[0] for a in self.arc) * LEG_DENSITY)
        toes, w = self.stations[-1][0], self.stations[-1][1]
        across = np.cross(self.heading, UP)
        # The web with the toes is folded like a fan: every toe is a ridge.
        self.base, self.ends = [], []
        for column in range(2 * claws + 1):
            u, ridge = column / claws - 1, column % 2
            self.base.append(toes + u * w * 1.0 * across - 0.7 * self.heading + (0, 0.95 if ridge else 0.62, 0))
            end = toes + reach * (1 - 0.20 * u * u) * self.heading + u * w * 1.22 * across
            end[1] = 0.40 if ridge else 0.05
            self.ends.append(end)
        tip = toes + reach * self.heading
        # What touches the ground.
        ball = self.stations[-2][0] * (1, 0, 1)
        self.contact = (ball + toes * (1, 0, 1)) / 2
        self.sole = np.array([p + aside * across for p in (ball - 0.8 * self.heading, toes * (1, 0, 1)) for aside in (-2.8, 2.8)]
                             + [tip * (1, 0, 1) + aside * across for aside in (-w, 0, w)])

    def uv(self, i, k):
        return self.corner[0] + self.along[i] * LEG_DENSITY, self.corner[1] + self.arc[i][k] * LEG_DENSITY

    def add(self, mesh, side, stations, far=False):
        for i, j in pairs(stations):
            middle = (self.rings[i].mean(axis=0) + self.rings[j].mean(axis=0)) / 2
            for a, b in ((0, 2), (2, 4), (4, 6)) if far else pairs(range(7)):
                corners = [(i, a), (j, a), (j, b), (i, b)]
                put(mesh, [flipped(self.rings[r][k], side) for r, k in corners], [self.uv(r, k) for r, k in corners], inside=flipped(middle, side),
                    island=self.island, mirrored=far or side == -1,
                    attrs=[(self.along[r], self.arc[r][k], np.sin(np.radians(ROUND[k])), r, np.cos(np.radians(ROUND[k]))) for r, k in corners])

    def add_claws(self, mesh, side, far=False):
        (x, y), (w, h), last = self.claw_corner, CLAW_SIZE, 2 * self.claws
        for a, b in ((0, last),) if far else pairs(range(last + 1)):
            corners = [(a, 0), (b, 0), (b, 1), (a, 1)]
            points = [self.ends[c] if ahead else self.base[c] for c, ahead in corners]
            put(mesh, [flipped(p, side) for p in points], [(x + w * c / last, y + h * (1 - ahead)) for c, ahead in corners], outward=(0, 1, 0),
                island=self.island + "_claws", mirrored=far or side == -1, attrs=[(c / last, ahead) for c, ahead in corners])


FRONT = Leg([((9.0, 8.4, -19.0), 4.0, 3.5, UP), ((17.8, 7.3, -23.8), 3.1, 2.4, UP),
             ((15.6, 7.7, -22.6), 3.2, 2.6, UP), ((19.8, 6.0, -25.4), 3.9, 2.9, (0.55, 0.65, -0.5)), ((20.8, 3.0, -28.0), 3.6, 2.2, (0.45, 0.55, -0.7)),
             ((21.9, 1.25, -30.6), 3.9, 1.35, UP), ((23.0, 0.85, -33.0), 4.4, 0.90, UP)],
            (9.2, 8.3, -19.2), (17.6, 7.5, -23.5), (0.42, 0, -0.91), 5, 4.6, (420, 6), (469, 174))
HIND = Leg([((9.0, 7.6, 18.5), 4.4, 3.4, UP), ((17.8, 6.0, 17.4), 3.4, 2.3, UP),
            ((15.6, 6.4, 17.5), 3.5, 2.5, UP), ((19.8, 5.2, 18.6), 4.1, 2.8, (0.7, 0.65, -0.2)), ((21.4, 2.9, 21.4), 3.8, 2.1, (0.75, 0.5, -0.3)),
            ((24.0, 1.25, 22.2), 4.7, 1.35, UP), ((26.8, 0.80, 21.6), 5.4, 0.85, UP)],
           (8.6, 7.5, 18.6), (17.6, 6.2, 17.3), (0.95, 0, -0.30), 4, 4.8, (420, 90), (469, 200))
FRONT.island, HIND.island = "front", "hind"
LEGS = {"front": FRONT, "hind": HIND}


def build():
    model = Model(NAME, WIDTH, HEIGHT)

    def pivot(p):
        return tuple(np.asarray(p, float) * CM)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", pivot((0, BODY_HEIGHT, 0)))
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
            for bone, stations in ((f"{part}_leg_{name}", (0, 1)), (f"{part}_foot_{name}", (2, 4, 6))):
                far[bone] = Mesh()
                leg.add(far[bone], side, stations, far=True)
            leg.add_claws(far[f"{part}_foot_{name}"], side, far=True)
    return model


BODY_HEIGHT = 10.0  # of the point about which the body turns


# ---------------------------------------------------------------------------------------------
# Painting. Texels are about 3 mm on the shell and 2 mm on the head.

YELLOW = (226, 186, 66)


def inside_polygon(x, y, corners):
    result = np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(corners, np.roll(corners, -1, axis=0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            result ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return result


def marginal_seams():
    """Where the seams of the twelve marginals of a side cross the rim, counted in spokes; the first pair meets in the middle."""
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(SHELL_FLAT[OUTER], axis=0), axis=1))])
    return np.interp(np.linspace(0, way[-1], 13)[1:-1], way, np.arange(11))


def shell_seams():
    """Seams of the right half in the flat layout; the left has the same. And the scutes between them."""
    ridge, vertebral, middle, inner, brim, edge = SHELL_FLAT
    fine = [vertebral[1:10], inner]
    fine += [np.array([vertebral[k], middle[k], inner[k]]) for k in (3, 5, 7)]
    fine += [np.array([ridge[k], vertebral[k]]) for k in (2, 4, 6, 8)]
    fine += [np.array([inner[0], edge[0]]), np.array([inner[10], edge[10]])]

    def at(line, m):
        return np.array([np.interp(m, np.arange(11), line[:, c]) for c in (0, 1)])
    fine += [np.array([at(line, m) for line in (inner, brim, edge)]) for m in marginal_seams()]
    scutes = []
    for a, b in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 10)):
        half = list(vertebral[a:b + 1])
        scutes.append(np.array(half + [p * (1, -1) for p in half[::-1]]))
    for a, b in ((1, 3), (3, 5), (5, 7), (7, 9)):
        scutes.append(np.array(list(vertebral[a:b + 1]) + list(inner[a:b + 1][::-1])))
    return fine, scutes


def paint_shell(attrs, male):
    """Olive grey to blackish horn, calm: each scute a shade of its own, the seams soft and a little darker, grey mud dried on it."""
    p, q, e, m = (attrs[..., i] for i in range(4))
    half = np.abs(q)
    lines, scutes = shell_seams()
    seam = np.full(p.shape, 99.0)
    for line in lines:
        seam = np.minimum(seam, polyline_distance(p, half, line)[0])
    seams = marginal_seams()
    owner = 20 + np.searchsorted(seams, m, side="right") + 50 * (q < 0)
    marginal = np.ones(p.shape, bool)
    heart = np.full(p.shape, 99.0)
    for index, corners in enumerate(scutes):
        hit = inside_polygon(p, half if index >= 5 else q, corners)
        # The oldest place of a costal lies high up and a little behind its middle.
        middle = corners.mean(axis=0) * (1, 1 if index >= 5 else 0) + ((1.2, -3.0) if index >= 5 else (1.6, 0))
        owner = np.where(hit, index + (50 * (q < 0) if index >= 5 else 0), owner)
        heart = np.where(hit, np.hypot(p - middle[0], (half if index >= 5 else q) - middle[1]), heart)
        marginal &= ~hit
    chance = cell_random(owner, 3, 17)
    cloud = 0.55 * noise(p / 9 + 9, q / 9 + 9, 3) + 0.30 * noise(p / 3.4, q / 3.4, 4) + 0.15 * noise(p / 1.2, q / 1.2, 5)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(59, 57, 50), (74, 70, 60), (91, 85, 71)]) * (0.93 + 0.14 * chance)[..., None]
    # A browner heart, and broad growth zones round it, hardly to be seen.
    colour = mix(colour, (98, 82, 63), 0.32 * step(8.0, 1.0, heart))
    zones = np.abs((seam / 2.3 + 0.35 * noise(p / 4, q / 4, 8)) % 1.0 - 0.5) * 2
    colour = colour * (1 - 0.05 * step(0.6, 0.95, zones) * (seam > 1.0) * ~marginal)[..., None]
    # The dome in the texture: a little lighter on the crown, darker down at the seam of the marginals.
    colour = colour * (1.05 - 0.10 * step(6.0, 22.0, half) + 0.03 * marginal)[..., None]
    mud = step(0.56, 0.86, noise(p / 10 + 3, q / 7 + 7, 6) * 0.65 + 0.25 * noise(p / 3.1, q / 2.6, 9) + 0.10 * noise(p / 1.0, q / 1.0, 10))
    colour = mix(colour, (134, 127, 110), 0.34 * mud)
    colour = mix(colour, (42, 40, 34), 0.16 * step(1.8, 0.5, seam) + (0.34 - 0.10 * marginal) * step(0.50, 0.12, seam))
    return mix(colour, (126, 115, 90), 0.45 * step(1.0, 0.2, e))


SKIN, PINK = (112, 104, 94), (164, 138, 118)


def skin(a, b, shape, seed, colour=SKIN):
    """Grey skin with fine folds."""
    base = np.full((*shape, 3), np.array(colour, float))
    return base * (0.92 + 0.12 * noise(a / 2.6, b / 2.6, seed) + 0.06 * noise(a / 0.8, b / 0.8, seed + 1))[..., None]


def paint_bridge(attrs, male):
    """Under the rim: brownish yellow with a greyer outer edge; at the bridge as the plastron, in front and behind bare skin."""
    m, along, wide, band = (attrs[..., i] for i in range(4))
    bare = np.maximum(step(3.6, 2.8, m), step(6.6, 7.4, m))
    horn = mix(np.full((*m.shape, 3), (158, 138, 98.0)), (120, 102, 74), 0.8 * noise(along / 3.5, wide / 3.5, 61))
    horn = mix(horn, (92, 84, 68), 0.7 * step(2.6, 0.3, wide))
    seams = marginal_seams()
    way = np.interp(seams, np.arange(11), STRIP_ALONG)
    near = np.min(np.abs(along[..., None] - way), axis=-1)
    horn = mix(horn, (74, 64, 48), 0.5 * step(0.7, 0.2, near) * step(1.05, 0.95, band))
    hide = mix(skin(along, wide, m.shape, 63, PINK), SKIN, 0.35 * noise(along / 4, wide / 3, 64))
    hide = hide * (1 - 0.30 * step(0.6, 0.0, np.abs(band - 1.0)))[..., None]  # the pocket the legs and the neck come out of
    colour = mix(horn, hide, bare * step(0.88, 1.0, band))
    return mix(colour, (88, 72, 50), 0.6 * step(0.10, 0.03, np.abs(band - 2.0)))


def paint_plastron(attrs, male):
    """Cream to brownish yellow. The intergular scute reaches the front edge between the gulars, as in all side-necked turtles."""
    z, x = attrs[..., 0], attrs[..., 1]
    half = np.abs(x)
    cloud = 0.6 * noise(z / 8, x / 8, 71) + 0.4 * noise(z / 3, x / 3, 72)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(172, 144, 94), (196, 170, 116), (212, 190, 138)])
    seam = np.where(z > -20.5, half, 99.0)
    seam = np.minimum(seam, polyline_distance(z, half, [(-30.0, 3.0), (-24.0, 3.2), (-20.5, 0.0)])[0])
    seam = np.minimum(seam, polyline_distance(z, half, [(-20.8, 0.4), (-23.5, 6.0), (-26.5, 9.5)])[0])
    for at, bend in ((-13.5, -2.2), (-3.5, 1.2), (8.5, 0.4), (17.5, 4.0)):
        seam = np.minimum(seam, np.abs(z - at + bend * np.minimum(half, 14.0) / 14))
    out = np.interp(z, PLASTRON[:, 2], PLASTRON[:, 0]) - half
    stain = step(0.45, 0.85, 0.6 * noise(z / 6 + 3, x / 5, 73) + 0.4 * step(5.0, 0.0, out) + 0.15 * step(2.5, 0.5, seam))
    colour = mix(colour, (122, 94, 60), 0.60 * stain)
    colour = mix(colour, (96, 74, 48), 0.48 * step(0.65, 0.18, seam))
    return mix(colour, (104, 86, 72), 0.85 * step(0.0, 0.5, z - 22.6 - 0.9 * half))  # the notch above the tail


def paint_neck(attrs, male):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    below = step(4.6, 8.6, s + 1.2 * noise(p / 3, s / 3, 80))
    colour = mix(skin(p, s, p.shape, 81, (98, 91, 81)), PINK, 0.80 * below)
    # Folds round the neck, close together where it bends.
    fold = np.abs((p / 1.9 + 0.5 * noise(p / 3, s / 3.5, 83)) % 1.0 - 0.5) * 2
    return colour * (1 - 0.13 * step(0.55, 0.95, fold))[..., None]


def patch(a, b, centre, radii, seed, rough=0.34):
    """A clear blotch with a soft, slightly uneven edge: 0..1."""
    away = np.hypot((a - centre[0]) / radii[0], (b - centre[1]) / radii[1]) + rough * (noise(a / 0.8, b / 0.8, seed) - 0.5)
    return step(1.16, 0.88, away)


def paint_head(attrs, male):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    base = (50, 47, 41) if male else (74, 63, 50)
    colour = skin(p, s, p.shape, 91, base)
    # The groove along the forehead and the seams of the large scales behind it.
    crown = np.maximum(step(13.2, 14.0, y), step(1.8, 1.4, s))
    colour = colour * (1 + 0.10 * crown)[..., None]
    # The head marks: between the eyes, behind the eye, above the ear drum, on the upper jaw and on the crown.
    marks = patch(z, x, (-47.7, 0.0), (1.9, 1.25), 92) * step(2.0, 1.7, s)
    marks = np.maximum(marks, patch(z, y, (-43.95, 12.75), (1.05, 1.15), 93) * step(1.9, 2.5, s))
    marks = np.maximum(marks, patch(z, s, (-40.6, 3.15), (2.1, 0.95), 94))
    marks = np.maximum(marks, patch(z, y, (-46.9, 11.0), (1.75, 0.72), 95) * step(1.9, 2.5, s))
    marks = np.maximum(marks, 0.8 * patch(z, x, (-43.6, 1.1), (1.25, 0.42), 96) * step(2.4, 2.1, s))
    if male:
        colour = mix(colour, mix(np.full((*p.shape, 3), np.array(YELLOW, float)), (216, 162, 60), 0.55 * noise(z / 1.3, s / 1.3, 97)), 0.95 * marks)
    else:
        colour = mix(colour, (134, 108, 78), 0.42 * marks)
    groove = step(0.42, 0.12, x) * step(-42.6, -43.4, z) * step(3.0, 2.0, s)
    colour = mix(colour, (30, 28, 25), 0.60 * groove)
    # The throat is pale skin, behind the head it passes into the neck.
    throat = step(9.6, 8.6, y + 0.5 * noise(z / 1.2, x / 1.2, 98)) * step(-45.3, -44.6, z)
    colour = mix(colour, (176, 148, 122) if not male else (166, 146, 116), 0.85 * throat)
    colour = mix(colour, (98, 91, 81), 0.65 * step(-39.0, -37.6, z) * (1 - throat))
    # The horny edge of the upper jaw.
    jaws = step(10.95, 10.45, y - 0.10 * (-45.0 - z)) * step(-44.6, -45.2, z)
    colour = mix(colour, (196, 168, 118) if not male else (212, 178, 92), 0.70 * jaws)
    colour = mix(colour, (30, 26, 22), 0.55 * step(0.20, 0.06, y - np.interp(z, (-50.5, -49.6, -45.0), (10.6, 10.25, 10.0))) * step(-44.4, -44.8, z))
    # Ear drum: a smooth oval shield behind the corner of the mouth.
    ear = np.hypot((z + 41.5) / 1.35, (y - 11.2) / 1.5)
    colour = mix(colour, (96, 88, 74) if male else (112, 98, 80), 0.85 * step(1.05, 0.85, ear))
    return mix(colour, (32, 29, 25), 0.35 * step(0.24, 0.08, np.abs(ear - 1.12)))


def paint_snout(attrs, male):
    x, y = attrs[..., 0], attrs[..., 1]
    colour = skin(x, y, x.shape, 141, (52, 48, 41) if male else (68, 58, 47))
    colour = mix(colour, (120, 104, 80), 0.35 * step(0.70, 0.52, np.hypot(x - 0.42, y - 12.75)))
    colour = mix(colour, (196, 168, 118) if not male else (212, 178, 92), 0.60 * step(11.15, 10.85, y))
    return mix(colour, (14, 13, 12), step(0.36, 0.26, np.hypot(x - 0.42, y - 12.75)))


def paint_jaw(attrs, male):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    colour = skin(p, s, p.shape, 101, (178, 154, 118) if not male else (72, 66, 54))
    if male:
        colour = mix(colour, YELLOW, 0.92 * patch(z, s, (-46.9, 1.35), (1.7, 0.8), 102))
        colour = mix(colour, (166, 146, 116), 0.75 * step(2.4, 3.4, s))
    else:
        colour = mix(colour, (196, 168, 138), 0.6 * step(1.8, 3.2, s))
    colour = mix(colour, (206, 180, 132) if not male else (212, 178, 92), 0.6 * step(1.0, 0.5, s))
    return mix(colour, (34, 28, 23), 0.75 * step(0.30, 0.10, s))  # the line of the closed mouth


def paint_barbel(attrs, male):
    return mix(np.full((*attrs.shape[:-1], 3), (132, 112, 90.0)), (104, 88, 72), attrs[..., 1])


def paint_eye(attrs, male):
    """Olive yellow round a large pupil, in a dark ring."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.40, 0.48, 0.57, 0.78, 0.92], [(13, 13, 12), (28, 27, 18), (152, 142, 84), (108, 98, 58), (40, 35, 27)])
    return np.where(((np.abs(a - 0.24) < 0.13) & (np.abs(b - 0.30) < 0.13))[..., None], (232, 232, 224), colour)


def paint_lid(attrs, male):
    turn, foot, up = (attrs[..., i] for i in range(3))
    colour = mix(np.full((*turn.shape, 3), (104, 94, 76.0)), (52, 47, 40) if male else (72, 62, 50), step(0.15, 0.75, foot))
    return mix(colour, (28, 26, 23), 0.55 * step(0.22, 0.04, foot))


def scales(a, b, size, seed):
    """Rounded scales in staggered rows: 0 in the middle of a scale, 1 at the skin between them."""
    row = np.floor(b / size)
    column = a / (size * 1.25) + 0.5 * (row % 2) + 0.25 * (cell_random(row, 0, seed) - 0.5)
    return np.hypot((column % 1.0 - 0.5) * 1.8, (b / size) % 1.0 - 0.5) / 0.9


def paint_leg(attrs, male, part):
    a, b, up, station, back = (attrs[..., i] for i in range(5))
    seed = 131 if part == "front" else 151
    foot = step(2.8, 4.6, station)
    colour = mix(skin(a, b, a.shape, seed, (124, 112, 100)), (90, 86, 78), foot * (0.55 + 0.45 * step(-0.6, 0.3, up)))
    colour = mix(colour, (164, 142, 120), 0.40 * step(-0.2, -0.8, up) * (1 - 0.6 * foot))
    # Scales on the lower leg, low in contrast, and folds at the joints.
    colour = colour * (1 - 0.13 * step(0.55, 0.95, scales(a, b, 1.9, seed)) * step(2.6, 3.4, station) * step(-0.7, 0.0, up))[..., None]
    fold = np.abs((a / 1.7) % 1.0 - 0.5) * 2
    colour = colour * (1 - 0.10 * step(0.6, 0.95, fold) * step(2.8, 2.0, station))[..., None]
    if part == "hind":
        # The mark of the family: three large scales in a row on the outer edge of the foot.
        first, last = HIND.along[4] - 0.6, HIND.along[6]
        place = (a - first) / (last - first) * 3
        edge = np.interp(a, HIND.along, [arc[4] for arc in HIND.arc])
        shield = np.hypot((place % 1.0 - 0.5) * 2.0, (b - edge + 0.35) / 1.35)
        there = (place > 0) & (place < 3)
        colour = mix(colour, (126, 119, 104), 0.62 * step(1.0, 0.75, shield) * there)
        colour = mix(colour, (52, 48, 42), 0.30 * step(0.28, 0.08, np.abs(shield - 1.08)) * there)
    return colour


def paint_claws(attrs, male, claws):
    """Toes joined by a broad web almost to their claws, which are long and horn-coloured."""
    across, ahead = attrs[..., 0], attrs[..., 1]
    aside = np.abs((across * claws) % 1.0 - 0.5) * 2  # 0 on the toe, 1 in the middle of the web
    colour = mix(np.full((*across.shape, 3), (98, 92, 81.0)), (70, 66, 59), step(0.35, 0.70, aside))
    colour = colour * (1 - 0.12 * step(0.55, 0.95, np.abs((ahead * 5) % 1.0 - 0.5) * 2) * (aside < 0.45))[..., None]
    claw = step(0.64, 0.70, ahead) * (aside < 0.46)
    colour = mix(colour, ramp(ahead, [0.62, 0.80, 1.0], [(66, 58, 48), (122, 106, 84), (168, 150, 122)]), claw)
    reach = np.where(aside < 0.46 - 0.20 * step(0.78, 0.98, ahead), 1.0, 0.74 - 0.10 * step(0.4, 1.0, aside))
    return colour, ahead < reach + 1e-6


def paint_tail(attrs, male):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    return mix(skin(p, s, p.shape, 121, (98, 91, 81)), PINK, 0.6 * step(3.0, 5.5, s))


PAINTERS = {"shell": paint_shell, "bridge": paint_bridge, "plastron": paint_plastron, "neck": paint_neck, "head": paint_head, "snout": paint_snout, "jaw": paint_jaw,
            "barbel": paint_barbel, "eye": paint_eye, "lid": paint_lid, "tail": paint_tail,
            "front": lambda m, male: paint_leg(m, male, "front"), "hind": lambda m, male: paint_leg(m, male, "hind"),
            "front_claws": lambda m, male: paint_claws(m, male, FRONT.claws), "hind_claws": lambda m, male: paint_claws(m, male, HIND.claws)}


def paint(model, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y, w, h = MOUTH_PATCH
    colour[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), [0, 0.5, 1], [(176, 128, 114), (116, 74, 68), (190, 140, 124)])[:, None]
    alpha[y:y + h, x:x + w] = True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        painted = painter(attrs[mask], male)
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
        if uvs.min() < 0 or uvs[:, 0].max() > WIDTH or uvs[:, 1].max() > HEIGHT:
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
    centre = np.array([0, BODY_HEIGHT, 0])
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
    if abs(np.linalg.norm(elbow - joint) - length) > 0.10:
        raise ValueError(f"the {leg.island} leg does not reach {target}: {np.linalg.norm(elbow - joint):.2f} instead of {length:.2f}")
    upper = turning(body @ (leg.elbow - leg.joint), elbow - joint) @ body
    return body.T @ upper, body.T @ lower


CRAWL_SPEED = 16.0      # cm in a second
CRAWL_TIME = 1.35
STANCE = 0.64           # share of the time a foot is on the ground
STEP = {"front": (22.4, -27.5), "hind": (24.6, 21.5)}  # the middle of a foot's way: x, z
KNEE = {"front": 7.6, "hind": 5.6}  # how high the elbow and the knee may rise, to stay below the rim


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water with all legs spread, which scull slowly to hold the place.
    idle = animkit.Clip(4.0, 48)
    idle.track("body", "position", lambda phase: (0, 0.16 * sine(phase, 1), 0))
    idle.rotate("body", lambda phase: (-3 + 1.0 * sine(phase, 1, 60), 0, 1.0 * sine(phase, 1, 20)))
    idle.rotate("neck", lambda phase: (-3 + 1.5 * sine(phase, 1, 90), 4 * sine(phase, 1, 30), 0))
    idle.rotate("head", lambda phase: (2 + 1.5 * sine(phase, 1, 150), 5 * sine(phase, 1, 70), 0))
    idle.rotate("tail", lambda phase: (6 + 2 * sine(phase, 1, 100), 5 * sine(phase, 1, 160), 0))
    for side, late in (("right", 0), ("left", 180)):
        def front(phase, l=late):
            scull = sine(phase, 2, l)
            return swung(FRONT, 4 + 8 * scull, 6, 2 + 14 * sine(phase, 2, l + 25), 26 + 3 * sine(phase, 1, l), 22 - 14 * sine(phase, 2, l + 90))

        def hind(phase, l=late + 180):
            scull = sine(phase, 2, l)
            return trailing(-12 + 6 * scull, -17, -28 + 10 * sine(phase, 2, l + 25), 3 * sine(phase, 1, l), 36 - 12 * scull)
        move_leg(idle, "front", side, front), move_leg(idle, "hind", side, hind)
    clips["idle"] = idle

    # Paddling: a front leg and the opposite hind leg push back together with the sole turned against the water, and come forward
    # again with the foot drawn through it flat. The way forward is a little faster. The heavy shell stays steady.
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
                return swung(FRONT, 2 + 22 * strength * reach, -1 - 3 * push, 2 + 40 * strength * late, 24 - 8 * push, 26 + 30 * push)

            def hind(phase, b=begin + 0.5):
                reach, push = stroke(phase, b)
                late, _ = stroke(phase, b + 0.06)
                return trailing(-10 + 15 * strength * reach, -21 - 2 * push, -34 + 22 * strength * late, 2 - 5 * push, 40 - 24 * late)
            move_leg(clip, "front", side, front), move_leg(clip, "hind", side, hind)
        clip.track("body", "position", lambda phase: (0, 0.04 * strength * sine(phase, 2), 0))
        clip.rotate("body", lambda phase: (0.5 * sine(phase, 2, 40), 1.2 * strength * sine(phase, 1, 100), 1.2 * strength * sine(phase, 1, 30)))
        # Stretched ahead: the neck is held in line with the shell, and steadies the head against the rolling body.
        clip.hold("neck", "position", (0, 0, -0.30))
        clip.rotate("neck", lambda phase: (5 - 0.3 * sine(phase, 2, 40), -0.8 * strength * sine(phase, 1, 100), 0))
        clip.rotate("head", lambda phase: (-4 - 0.2 * sine(phase, 2, 40), -0.4 * strength * sine(phase, 1, 100), -1.0 * strength * sine(phase, 1, 30)))
        clip.rotate("tail", lambda phase: (8, 6 * strength * sine(phase, 1, 170), 0))
        return clip
    clips["swim"] = paddle(1.8, 32, 1.0)
    clips["dart"] = paddle(0.8, 28, 1.2)

    # Walking, on land and on the bottom: a front foot and the opposite hind foot are on the ground together, and for a moment all
    # four are. On the ground a foot goes back exactly as fast as the animal goes ahead.
    crawl = animkit.Clip(CRAWL_TIME, 36)
    stride = CRAWL_SPEED * STANCE * CRAWL_TIME

    def body_turn(phase):
        return -1.0 + 0.7 * sine(phase, 2, 60), 3.5 * sine(phase, 1, 90 - 180 * STANCE), 1.6 * sine(phase, 1, 40)

    def body_shift(phase):
        return np.array([0, 0.9 + 0.45 * sine(phase, 2, 20), 0])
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
                way, lift = 0.5 * np.cos(np.pi * swing), (2.4 if part == "front" else 1.8) * np.sin(np.pi * swing)
            rx, ry, rz = body_turn(phase)
            x, z = STEP[part]
            return planted(leg, (x, z + stride * way), lift, matrix_of(rx, ry * sign, rz * sign), body_shift(phase), low=KNEE[part])
        return at_phase
    for side, begin in (("right", 0.0), ("left", 0.5)):
        move_leg(crawl, "front", side, walking("front", side, begin))
        move_leg(crawl, "hind", side, walking("hind", side, (begin + 0.5) % 1.0))
    crawl.rotate("neck", lambda phase: (-4 + 1.2 * sine(phase, 2, 120), -3.0 * sine(phase, 1, 90 - 180 * STANCE), 0))
    crawl.rotate("head", lambda phase: (3 + 1.0 * sine(phase, 2, 160), -0.6 * sine(phase, 1, 90 - 180 * STANCE), -1.6 * sine(phase, 1, 40)))
    crawl.rotate("tail", lambda phase: (2, 5 * sine(phase, 1, 100), 0))
    clips["crawl"] = crawl

    # Basking, or lying on the bottom: the plastron on the ground, the legs lying loosely spread. The neck is half out and raised, a
    # little to the side, the way these turtles fold it.
    rest = animkit.Clip(6.0, 24)

    def breath(phase):
        return 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    sunk = np.array([0, -2.7, 0])
    rest.hold("body", "position", sunk * CM)
    rest.hold("neck", "position", (0, 0.10, 0.25))
    rest.rotate("neck", lambda phase: (-24 - 0.8 * breath(phase), 9 + 1.5 * sine(phase, 1, 40), 0))
    rest.rotate("head", lambda phase: (12 + 0.8 * breath(phase), -9 + 3 * sine(phase, 1, 80), 0))
    rest.hold("tail", "rotation", (2, 7, 0))
    lying = {"front": planted(FRONT, (25.0, -28.5), shift=sunk, yaw=-12, low=4.4), "hind": planted(HIND, (25.5, 26.0), shift=sunk, yaw=-40, low=3.1)}
    for side in ("right", "left"):
        for part in LEGS:
            move_leg(rest, part, side, lambda phase, p=part: lying[p])
    clips["rest"] = rest

    # Biting, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (26, 0, 0))
    clips["gape"] = gape
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    turtle = build()
    print(f"{len(turtle.faces())} faces, {turtle.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", turtle.json(bounds=(2, 1, 0.4)))
    for suffix, male in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(turtle) if args.layout else paint(turtle, male)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    check_layout(turtle)
