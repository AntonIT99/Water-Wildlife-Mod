"""Pig-nosed turtle (Carettochelys insculpta): model, texture and animations.

    python tools/species/pig_nosed_turtle.py            writes the three asset files
    python tools/species/pig_nosed_turtle.py --layout   writes a texture that shows the layout instead

An adult with a straight carapace length of 40 cm at real size, 16 units to the block, so 6.4 units; head, neck, limbs and
tail come on top. The middle of the carapace is x = 0, z = 0, the underside lies half a centimetre above y = 0.

All numbers here are centimetres; `put` turns them into units. The shell has no scutes but a leathery skin, so the lines its
corners lie on follow the form alone: round and broad in front, a roof with a low keel behind. Proportions from photos:
shell 0.78 as broad as long, broadest before the middle, 0.37 as high; head and neck 0.38 of the shell long, the head
0.19 broad; the front flippers reach 0.4 of its length beyond the rim.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "pig_nosed_turtle"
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

EDGE = np.array([(0, 9.9, -20.0), (5.2, 9.1, -19.2), (10.2, 7.5, -16.6), (13.8, 6.1, -12.0), (15.6, 5.2, -6.4), (15.5, 4.8, -0.6),
                 (14.2, 4.7, 5.2), (11.7, 4.7, 10.5), (8.2, 4.9, 15.0), (4.0, 5.2, 18.5), (0, 5.4, 20.0)])
RIDGE = np.array([-15.5, -14.6, -12.4, -9.2, -5.4, -1.2, 3.2, 7.4, 11.4, 14.6, 16.4])
SHARES = (0.0, 0.13, 0.42, 0.70, 0.90, 1.0)  # of the way from the ridge to the edge; the first band behind is the keel
MIDLINE = ((-20, -17.5, -14, -9, -4, 1, 5, 9, 13, 16.5, 20), (9.9, 11.4, 12.9, 14.3, 15.0, 15.2, 14.8, 13.4, 11.0, 8.6, 5.4))
ACROSS = (0, 0.13, 0.42, 0.70, 0.90, 1.0)
VAULT_FRONT = (1.0, 0.99, 0.905, 0.645, 0.29, 0.0)   # height over the width
VAULT_BACK = (1.0, 0.885, 0.725, 0.475, 0.19, 0.0)


def height(x, z):
    out = np.interp(z, EDGE[1:, 2], EDGE[1:, 0])
    rim = np.interp(z, EDGE[1:, 2], EDGE[1:, 1])
    u = np.abs(x) / max(out, 1e-6)
    roof = np.interp(z, (-9, 9), (0, 1))
    return rim + (np.interp(z, *MIDLINE) - rim) * ((1 - roof) * np.interp(u, ACROSS, VAULT_FRONT) + roof * np.interp(u, ACROSS, VAULT_BACK))


def carapace_lines():
    """The closed lines from the ridge outwards, each 11 points of the right side."""
    ridge = np.stack([np.zeros(11), RIDGE], axis=1)
    rows = [ridge + share * (EDGE[:, (0, 2)] - ridge) for share in SHARES]
    lines = [np.array([(x, height(x, z), z) for x, z in row]) for row in rows]
    lines[-1] = EDGE.copy()
    return lines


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
SHELL_DENSITY = 5.1
SHELL_ORIGIN = np.array([112.0, 104.0])  # texel of the middle of the shell; the right side is above it
FAR_SPOKES = (0, 2, 4, 6, 8, 10)


def add_carapace(mesh, far=False):
    bands, spokes = (((0, 2), (2, 3), (3, 5)), FAR_SPOKES) if far else (pairs(range(6)), range(11))
    for a, b in bands:
        for k, m in pairs(spokes):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(SHELL[i][j], side) for i, j in corners],
                    [SHELL_ORIGIN + np.array([SHELL_FLAT[i][j][0], -side * SHELL_FLAT[i][j][1]]) * SHELL_DENSITY for i, j in corners],
                    inside=(0, 2.0, 0), island="shell", mirrored=far,
                    attrs=[(SHELL_FLAT[i][j][0], side * SHELL_FLAT[i][j][1], np.linalg.norm(SHELL_FLAT[i][j] - SHELL_FLAT[5][j]), j, SHELL[i][j][0], SHELL[i][j][2])
                           for i, j in corners])


# ---------------------------------------------------------------------------------------------
# Underside: from just within the rim in to the pocket the limbs come out of, down the side to the plastron, and across it.

PLASTRON = np.array([(0, 2.5, -17.2), (4.0, 2.2, -16.9), (8.0, 1.5, -15.0), (10.7, 0.95, -10.8), (11.7, 0.65, -5.6), (11.6, 0.55, -0.6),
                     (10.7, 0.6, 4.6), (8.7, 0.85, 9.4), (6.1, 1.4, 13.2), (3.1, 2.1, 16.0), (0, 2.4, 17.0)])
UNDER = np.array([(0, 8.4, -17.9), (4.7, 8.0, -17.7), (9.1, 6.6, -15.6), (12.5, 5.1, -11.3), (14.0, 4.1, -6.0), (13.9, 3.6, -0.6),
                  (12.7, 3.5, 4.8), (10.4, 3.6, 9.7), (7.1, 4.0, 13.8), (3.5, 4.4, 16.8), (0, 4.6, 17.8)])
LIP = EDGE + 0.27 * (SHELL[4] - EDGE) - (0, 0.06, 0)  # the rim itself is a thin edge and stands out a little
BELLY = [np.stack([np.zeros(11), PLASTRON[:, 1], PLASTRON[:, 2]], axis=1), PLASTRON, UNDER, LIP]
BELLY_FLAT = spread(BELLY)
BELLY_DENSITY = 3.75
BELLY_ORIGIN = np.array([331.0, 98.0])


def add_belly(mesh, far=False):
    spokes = FAR_SPOKES if far else range(11)
    uv = lambda i, j, side=1: BELLY_ORIGIN + BELLY_FLAT[i][j] * BELLY_DENSITY
    attrs = lambda i, j: (*BELLY_FLAT[i][j], i, j, BELLY[i][j][0], BELLY[i][j][2])
    for k, m in pairs(spokes):
        for side in (1, -1):
            for a, b in ((0, 1), (1, 3)) if far else ((0, 1), (1, 2), (2, 3)):
                corners = [(a, k), (a, m), (b, m), (b, k)]
                put(mesh, [flipped(BELLY[i][j], side) for i, j in corners], [uv(i, j) for i, j in corners], inside=(0, 7.0, 0), island="belly",
                    mirrored=far or side == -1, attrs=[attrs(i, j) for i, j in corners])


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
                        island=island, mirrored=far or side == -1,
                        attrs=[(self.along[r], self.top[r][k], *self.rings[r][k], self.top[r][k] / self.top[r][-1]) for r, k in corners])


def round_rings(table, turns):
    angles = np.radians(turns)
    return [[(np.sin(a) * w, y + np.cos(a) * h, z) for a in angles] for z, y, w, h in table]


#        z     middle  width  height
NECK = [(-14.0, 5.6, 5.5, 4.1), (-18.6, 5.9, 4.7, 3.9), (-22.2, 6.35, 3.95, 3.5), (-25.8, 6.80, 3.40, 3.00)]
TAIL = [(14.5, 3.7, 2.3, 1.7), (19.5, 3.2, 1.35, 1.1), (24.6, 2.5, 0.25, 0.25)]
# From the middle of the crown over its edge and the temple to the edge of the upper jaw; behind the corner of the mouth on
# to the throat. The snout is a tube that ends in a disc and closes below, in front of the jaws. x, y.
HEAD = [(-24.9, [(0, 9.92), (2.25, 9.27), (3.52, 7.70), (3.62, 6.70), (3.50, 5.65), (2.15, 4.10), (0, 3.50)]),
        (-27.5, [(0, 10.35), (1.90, 10.05), (3.35, 8.75), (3.65, 6.95), (3.15, 5.45), (1.65, 4.15), (0, 3.85)]),
        (-29.6, [(0, 9.95), (1.65, 9.70), (2.65, 8.60), (2.95, 7.05), (2.65, 5.75)]),
        (-31.4, [(0, 8.90), (1.10, 8.70), (1.55, 7.90), (1.80, 6.95), (1.70, 6.05)]),
        (-32.7, [(0, 8.22), (0.90, 8.08), (1.20, 7.40), (1.05, 6.65), (0, 6.30)]),
        (-33.75, [(0, 8.12), (0.98, 8.34), (1.55, 7.40), (1.20, 6.42), (0, 6.36)]),
        (-34.4, [(0, 7.86), (0.85, 8.08), (1.30, 7.40), (1.00, 6.68), (0, 6.66)])]
JAW = [(-27.3, [(3.05, 5.50), (1.65, 4.15), (0, 3.85)]),
       (-29.6, [(2.56, 5.81), (1.45, 4.60), (0, 4.35)]),
       (-31.4, [(1.60, 6.12), (0.95, 5.15), (0, 4.98)]),
       (-32.5, [(0.36, 6.32), (0.24, 5.95), (0, 5.88)])]
MOUTH, EDGE_OF_JAW = 1, 4  # the ring at the corner of the mouth, and the point of a ring that is the edge of the upper jaw
NECK_PIVOT, HEAD_PIVOT, JAW_PIVOT, TAIL_PIVOT = (0, 5.8, -17.0), (0, 6.7, -25.2), (0, 5.3, -27.6), (0, 3.7, 15.5)

rings_of = lambda table: [[(x, y, z) for x, y in row] for z, row in table]
NECK_TUBE = Tube(round_rings(NECK, (0, 38, 74, 108, 144, 180)), 6.0, (233, 4), 2)
HEAD_TUBE = Tube(rings_of(HEAD), 8.0, (311, 4), 3)
JAW_TUBE = Tube(rings_of(JAW), 7.6, (233, 180), 0)
TAIL_TUBE = Tube(round_rings(TAIL, (0, 60, 120, 180)), 4.4, (286, 180), 1)
PATCH = {"mouth": (424, 196, 24, 18), "claw": (456, 196, 12, 14)}
DISC_CORNER, DISC_DENSITY = (368, 180), 9.6


def patch_uv(name, places):
    x, y, w, h = PATCH[name]
    return [(x + 2 + u * (w - 4), y + 2 + v * (h - 4)) for u, v in places]


def add_disc(mesh):
    """The end of the snout: flat, on a tube that swells towards it, notched in the middle above, with both nostrils in it."""
    ring = HEAD_TUBE.rings[-1]
    uv = lambda p: (DISC_CORNER[0] + 2 + (1.30 + p[0]) * DISC_DENSITY, DISC_CORNER[1] + 2 + (8.08 - p[1]) * DISC_DENSITY)
    for side in (1, -1):
        for picks in ((0, 1, 2), (0, 2, 3, 4)):
            points = [flipped(ring[k], side) for k in picks]
            put(mesh, points, [uv(p) for p in points], outward=(0, 0, -1), island="disc", attrs=[(p[0], p[1]) for p in points])


def add_head(mesh, far=False):
    tube = HEAD_TUBE
    if far:
        tube.add(mesh, "head", ((0, MOUTH),), ((0, 1), (1, 3), (3, 6)), far=True)
        tube.add(mesh, "head", ((MOUTH, 3), (3, 6)), ((0, 1), (1, 3), (3, EDGE_OF_JAW)), far=True)
    else:
        tube.add(mesh, "head", ((0, MOUTH),), pairs(range(7)))
        tube.add(mesh, "head", pairs(range(MOUTH, 7)), pairs(range(EDGE_OF_JAW + 1)))
        for i, j in pairs(range(MOUTH, 5)):
            a, b = tube.rings[i][EDGE_OF_JAW], tube.rings[j][EDGE_OF_JAW]
            put(mesh, [a, b, flipped(b, -1), flipped(a, -1)],
                [tube.uv(5, 2), tube.uv(5, 3), tube.uv(5, 3), tube.uv(5, 2)] if i == 3 else patch_uv("mouth", [(0, 0.1), (0, 0.3), (1, 0.3), (1, 0.1)]), outward=(0, -1, 0), island="mouth", mirrored=True)
        ring = tube.rings[MOUTH] * (0.93, 1, 1) + (0, 0.16, 0.04)
        put(mesh, [ring[4], ring[5], flipped(ring[5], -1), flipped(ring[4], -1)], patch_uv("mouth", [(0, 0.5), (0.3, 1), (0.7, 1), (1, 0.5)]), outward=(0, 0, -1), island="mouth", mirrored=True)
    if far:
        for face in FULL_DISC.faces:
            mesh.add(face.points, face.uvs, outward=(0, 0, -1), island="disc", mirrored=True)
    else:
        add_disc(mesh)


FULL_DISC = Mesh()
add_disc(FULL_DISC)


def add_jaw(mesh, far=False):
    tube = JAW_TUBE
    tube.add(mesh, "jaw", ((0, 2), (2, 3)) if far else pairs(range(4)), ((0, 2),) if far else ((0, 1), (1, 2)), far=far)
    if far:
        return
    for i, j in pairs(range(4)):
        a, b = (tube.rings[k][0] * (0.76, 1, 1) - (0, (0.25, 0.25, 0.18, 0.06)[k], 0) for k in (i, j))
        put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], patch_uv("mouth", [(0, 0.7), (0, 0.95), (1, 0.95), (1, 0.7)]), outward=(0, 1, 0), island="mouth", mirrored=True)
    tip = tube.rings[-1]
    middle = np.array([0, tip[0][1], tip[0][2]])
    for side in (1, -1):
        put(mesh, [middle, flipped(tip[0], side), flipped(tip[1], side), tip[2]], [tube.uv(3, 0), tube.uv(3, 0), tube.uv(3, 1), tube.uv(3, 2)],
            outward=(0, 0, -1), island="jaw", mirrored=True)


# The eye looks to the side, a little ahead and up, and lies in a low wall of lids.
EYE_CENTRE, EYE_NORMAL, EYE_RADIUS = np.array([2.98, 8.02, -29.15]), unit((0.90, 0.24, -0.36)), 0.86
EYE_CORNER, LID_CORNER = (400, 180), (424, 180)


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1]) - EYE_NORMAL * np.dot(EYE_NORMAL, (0, 0, -1)))
    up = np.cross(EYE_NORMAL, ahead)
    up = up if up[1] > 0 else -up
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + 0.94 * np.sin(t) * up for t in turns]
    uv = lambda i: (EYE_CORNER[0] + 9 - np.cos(turns[i]) * 7.6, EYE_CORNER[1] + 9 - np.sin(turns[i]) * 7.6)
    more = dict(outward=flipped(EYE_NORMAL, side), island="eye", mirrored=far or side == -1)
    for picks in ((0, 3, 4, 7),) if far else ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        put(mesh, [flipped(EYE_CENTRE + EYE_RADIUS * (1.0 if not far else 1.08) * wheel[i], side) for i in picks], [uv(i) for i in picks],
            attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], **more)
    if far:
        return
    rim = [EYE_CENTRE + 0.10 * EYE_NORMAL + 1.03 * EYE_RADIUS * w for w in wheel]
    foot = [EYE_CENTRE - 0.42 * EYE_NORMAL + 1.42 * EYE_RADIUS * w for w in wheel]
    for i in range(8):
        j = (i + 1) % 8
        corners = ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))
        put(mesh, [flipped(p, side) for p in (rim[i], rim[j], foot[j], foot[i])], [(LID_CORNER[0] + 1 + 6 * a, LID_CORNER[1] + 1 + 7 * b) for a, b in corners],
            inside=flipped(EYE_CENTRE - 1.2 * EYE_NORMAL, side), island="lid", mirrored=side == -1, attrs=[(a, b, wheel[a % 8] @ up, wheel[a % 8] @ ahead) for a, b in corners])


# ---------------------------------------------------------------------------------------------
# Flippers: stations from the root to the tip, each with its leading and its trailing edge. The upper arm is thick and
# short; from the wrist on the five long fingers spread the blade, which is a broad paddle and not a sickle.

#                  leading x, z      trailing x, z   y    thickness
FRONT = np.array([(5.4, -14.8, 8.2, -8.8, 4.35, 4.4),
                  (10.6, -18.0, 12.2, -11.8, 4.25, 4.2),
                  (14.2, -19.4, 15.0, -13.6, 4.00, 3.2),
                  (17.4, -20.1, 17.6, -13.4, 3.60, 2.3),
                  (20.4, -20.0, 20.0, -12.2, 3.15, 1.7),
                  (23.6, -18.8, 22.4, -10.6, 2.70, 1.25),
                  (26.4, -16.8, 25.0, -9.8, 2.30, 0.85),
                  (28.4, -14.0, 27.4, -10.4, 2.00, 0.45)])
FRONT_JOINT = 2
REAR = np.array([(8.2, 8.4, 3.0, 12.6, 4.10, 4.0),
                 (10.8, 12.0, 5.4, 16.0, 3.80, 3.3),
                 (13.4, 15.4, 7.0, 19.6, 3.35, 2.2),
                 (15.4, 19.0, 8.6, 23.2, 2.85, 1.4),
                 (15.6, 22.6, 10.4, 25.6, 2.45, 0.9),
                 (14.0, 25.0, 12.0, 26.2, 2.15, 0.45)])
FLIPPER_DENSITY = 4.7
FRONT_CORNER, REAR_CORNER = (398, 4), (418, 94)


class Flipper:
    """The skin of a flipper: above it bends twice between its edges, below once. The texture shows each of the two sides
    laid out straight, the leading edge above; `aside` is where the underside lies from the upper side."""

    def __init__(self, table, corner, aside):
        self.table = table
        self.lead = np.stack([table[:, 0], table[:, 4], table[:, 1]], axis=1)
        self.trail = np.stack([table[:, 2], table[:, 4], table[:, 3]], axis=1)
        self.middle = (self.lead + self.trail) / 2
        self.thick = table[:, 5]
        self.along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.middle, axis=0), axis=1))])
        self.chord = np.linalg.norm(self.lead - self.trail, axis=1)
        self.corner, self.aside = np.asarray(corner, float) + (0, self.chord.max() / 2 * FLIPPER_DENSITY), np.asarray(aside, float)

    def ring(self, i, shrink=1.0):
        """Leading edge, two points above, trailing edge, one below; and their places across the flipper."""
        lead, trail, t = self.lead[i], self.trail[i], self.thick[i]
        way = trail - lead
        points = np.array([lead - (0, 0.06 * t, 0), lead + 0.24 * way + (0, 0.46 * t, 0), lead + 0.62 * way + (0, 0.36 * t, 0), trail, lead + 0.42 * way - (0, 0.50 * t, 0)])
        return self.middle[i] + shrink * (points - self.middle[i]), np.array([0, 0.24, 0.62, 1, 0.42]) - 0.5

    def uv(self, i, across, below):
        return self.corner + np.array([self.along[i], across * self.chord[i]]) * FLIPPER_DENSITY + below * self.aside

    def add(self, mesh, island, side, stations, sleeve=False, far=False):
        """`sleeve` puts a narrower end into the piece before, which fills the joint when it bends."""
        rings = [(i, 1.0) for i in stations]
        if sleeve:
            rings.insert(0, (stations[0] - 1, 0.84))
        sectors = ((0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 1), (4, 0, 1))
        if far:
            sectors = ((0, 1, 0), (1, 3, 0), (3, 0, 1))
        for (i, shrink_i), (j, shrink_j) in pairs(rings):
            hidden = shrink_i < 1
            (a, places), (b, _) = self.ring(i, shrink_i), self.ring(j, shrink_j)
            if hidden:  # only a little way back
                a = self.ring(j, shrink_i)[0] + 0.35 * (self.middle[i] - self.middle[j])
            middle = (a.mean(axis=0) + b.mean(axis=0)) / 2
            for k, m, below in sectors:
                ends = [(i, k, a), (j, k, b), (j, m, b), (i, m, a)]
                put(mesh, [flipped(r[p], side) for _, p, r in ends], [self.uv(n, places[p], below) for n, p, _ in ends], inside=flipped(middle, side),
                    island=island, mirrored=far or hidden or side == -1,
                    attrs=[(self.along[n], places[p] * self.chord[n], self.chord[n], below) for n, p, _ in ends])
        last = stations[-1]
        if last == len(self.table) - 1 and not far:
            points, places = self.ring(last)
            for picks in ((0, 1, 2, 3), (0, 3, 4)):
                put(mesh, [flipped(points[p], side) for p in picks], [self.uv(last, places[p], 0) - (0.5, 0) for p in picks],
                    outward=flipped(self.middle[last] - self.middle[last - 1], side), island=island, mirrored=True)

    def claw(self, mesh, side, at, length, width):
        """On the leading edge at a place between two stations."""
        i, share = int(at), at % 1
        foot = self.lead[i] + share * (self.lead[i + 1] - self.lead[i])
        along = unit(self.lead[i + 1] - self.lead[i])
        out = unit(foot - (self.middle[i] + share * (self.middle[i + 1] - self.middle[i])))
        back = foot - 0.5 * out
        base = [back - width * along, back + width * along, back + (0, 1.1 * width, 0)]
        tip = foot + length * unit(0.75 * out + 0.65 * along - (0, 0.10, 0))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            put(mesh, [flipped(p, side) for p in (base[a], base[b], tip)], patch_uv("claw", [(0, 0), (1, 0), (0.5, 1)]), inside=flipped(np.mean(base, axis=0), side), island="claw", mirrored=True)


FRONT_FLIPPER = Flipper(FRONT, FRONT_CORNER, (0, 44))
REAR_FLIPPER = Flipper(REAR, REAR_CORNER, (0, 42))
SHOULDER = (9.2, 4.3, -13.6)
ELBOW = tuple(FRONT_FLIPPER.middle[FRONT_JOINT])
HIP = (6.6, 4.0, 11.6)
WEB_CORNER, WEB_DENSITY = (336, 181), 4.4
# Between the tail and the thigh, a fold of skin, grey above and white below.
WEB = [(0.6, 3.4, 14.8), (0.5, 2.9, 21.6), (6.2, 3.6, 18.0), (5.0, 3.9, 13.6)]


def add_webs(mesh, side):
    put(mesh, [flipped(p, side) for p in WEB], [(WEB_CORNER[0] + x * WEB_DENSITY, WEB_CORNER[1] + (z - 13.6) * WEB_DENSITY) for x, _, z in WEB],
        outward=(0, 1, 0), island="web", mirrored=side == -1, attrs=[(x, z) for x, _, z in WEB])
    put(mesh, [flipped((x, y - 0.3, z), side) for x, y, z in WEB], [(WEB_CORNER[0] + 34 + x * WEB_DENSITY, WEB_CORNER[1] + 26 + (z - 13.6) * WEB_DENSITY) for x, _, z in WEB],
        outward=(0, -1, 0), island="web_below", mirrored=side == -1, attrs=[(x, z) for x, _, z in WEB])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    pivot = lambda p: tuple(np.asarray(p, float) * CM)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", pivot((0, 6.0, 0)))
    neck = model.bone("neck", "body", pivot(NECK_PIVOT))
    head = model.bone("head", "neck", pivot(HEAD_PIVOT))
    jaw = model.bone("jaw", "head", pivot(JAW_PIVOT))
    tail = model.bone("tail", "body", pivot(TAIL_PIVOT))
    far = model.far
    for name in ("body", "neck", "head", "jaw", "tail"):
        far[name] = Mesh()
    add_carapace(body), add_belly(body), add_carapace(far["body"], True), add_belly(far["body"], True)
    NECK_TUBE.add(neck, "neck", pairs(range(4)), pairs(range(6)))
    NECK_TUBE.add(far["neck"], "neck", ((1, 3),), ((0, 2), (2, 3), (3, 5)), far=True)
    add_head(head), add_head(far["head"], True), add_jaw(jaw), add_jaw(far["jaw"], True)
    TAIL_TUBE.add(tail, "tail", pairs(range(3)), pairs(range(4)))
    for side in (1, -1):
        add_eye(head, side), add_eye(far["head"], side, True), add_webs(body, side)
    for name, side in (("right", 1), ("left", -1)):
        inner = model.bone(f"flipper_{name}", "body", pivot(flipped(SHOULDER, side)))
        outer = model.bone(f"flipper_{name}_tip", f"flipper_{name}", pivot(flipped(ELBOW, side)))
        rear = model.bone(f"rear_flipper_{name}", "body", pivot(flipped(HIP, side)))
        last = len(FRONT) - 1
        FRONT_FLIPPER.add(inner, "flipper", side, range(FRONT_JOINT + 1))
        FRONT_FLIPPER.add(outer, "flipper", side, range(FRONT_JOINT, last + 1), sleeve=True)
        FRONT_FLIPPER.claw(outer, side, 4.35, 1.25, 0.36), FRONT_FLIPPER.claw(outer, side, 5.10, 1.05, 0.32)
        REAR_FLIPPER.add(rear, "rear", side, range(len(REAR)))
        REAR_FLIPPER.claw(rear, side, 3.10, 1.05, 0.32), REAR_FLIPPER.claw(rear, side, 3.75, 0.9, 0.28)
        for bone, flipper, island, stations in ((f"flipper_{name}", FRONT_FLIPPER, "flipper", (0, FRONT_JOINT)), (f"flipper_{name}_tip", FRONT_FLIPPER, "flipper", (FRONT_JOINT, 4, last)),
                                                (f"rear_flipper_{name}", REAR_FLIPPER, "rear", (1, 3, 5))):
            far[bone] = Mesh()
            flipper.add(far[bone], island, side, stations, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

DARK, GREY, PALE = np.array((62, 62, 59.0)), np.array((84, 83, 76.0)), np.array((112, 107, 94.0))  # the upper side
CREAM, PINK = np.array((238, 231, 214.0)), np.array((224, 200, 184.0))                           # the underside


JOINT = (75, 74, 69)  # where the head meets the neck
FOLD = (134, 125, 113)  # skin in the pockets round the neck and the limbs


def wrinkles(x, y, seed, size=1.0):
    """Fine folds of skin, as a factor on the colour: short streaks across the way of a limb."""
    fold = noise(x / (0.42 * size), y / (1.5 * size), seed)
    return 0.99 - 0.08 * step(0.42, 0.12, fold) + 0.03 * step(0.6, 0.9, fold) + 0.08 * (noise(x / (3 * size), y / (3 * size), seed + 2) - 0.5)


def upper(x, y, seed):
    """Dark grey skin with an olive cast in places."""
    cloud = 0.75 * noise(x / 7 + 3, y / 7 + 3, seed) + 0.25 * noise(x / 1.6, y / 1.6, seed + 1)
    return ramp(cloud, [0.2, 0.5, 0.8], [DARK, (78, 77, 72), (93, 91, 80)])


def lower(x, y, seed):
    cloud = 0.6 * noise(x / 4 + 5, y / 4 + 5, seed) + 0.4 * noise(x / 1.5, y / 1.5, seed + 1)
    return mix(np.broadcast_to(CREAM, (*np.shape(x), 3)), PINK, 0.55 * step(0.45, 0.8, cloud))


RIM_WAY = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(SHELL_FLAT[5], axis=0), axis=1))])


def scallop(m):
    """How far the edge is cut back between its low waves, which are clearest behind the middle."""
    way = np.interp(m, np.arange(11), RIM_WAY)
    return np.interp(m, (0, 2, 5, 10), (0.0, 0.10, 0.34, 0.42)) * np.abs(np.sin(np.pi * way / 3.1)) ** 3


def paint_shell(attrs):
    p, q, e, m, x, z = (attrs[..., i] for i in range(6))
    half = np.abs(q)
    colour = upper(p, q, 1)
    # Broad, faint bars across each half, where the ribs lie below the skin.
    bar = 0.5 + 0.5 * np.sin(2 * np.pi * (p - 0.16 * half + 1.6 * noise(p / 6, q / 6, 5)) / 5.4)
    bars = step(2.0, 6.0, half) * step(0.6, 3.0, e)
    colour = mix(colour, PALE, 0.14 * bars * step(0.55, 0.95, bar))
    colour = mix(colour, DARK * 0.92, 0.14 * bars * step(0.45, 0.05, bar))
    # The pits of the bone show through as short, winding wrinkles, which run across the shell.
    bend = 1.3 * noise(p / 2.6, q / 1.9, 8)
    pit = noise(p / 0.40 + bend, q / 1.35, 7)
    colour = colour * (1.0 - 0.07 * step(0.45, 0.15, pit) + 0.04 * step(0.58, 0.85, pit))[..., None]
    # The crest of the keel is worn a little paler, with a shadow at its foot; it fades out ahead of the middle.
    keel = step(-6.0, 4.0, p)
    colour = mix(colour, (122, 117, 101), 0.55 * keel * step(0.75, 0.20, half))
    colour = mix(colour, DARK * 0.9, 0.35 * keel * step(0.9, 0.3, np.abs(half - 1.9)))
    # A row of pale blotches a little way in from the rim, fraying towards it.
    way = np.interp(m, np.arange(11), RIM_WAY)
    number = np.clip(np.round((way - 10.5) / 5.6), 0, 6)
    chance = cell_random(number, (q < 0).astype(int), 11)
    place = 10.5 + 5.6 * number + 1.2 * (chance - 0.5)
    spot = np.hypot((way - place) / (1.0 + 0.9 * chance), (e - 2.3) / 2.1) + 1.3 * (noise(p / 0.8, q / 0.8, 13) - 0.5)
    colour = mix(colour, (172, 162, 142), (0.12 + 0.18 * cell_random(number, (q < 0).astype(int), 12)) * step(1.15, 0.35, spot))
    # The edge: cream, of uneven breadth.
    rim = e - scallop(m)
    colour = mix(colour, (142, 134, 116), 0.55 * step(1.1, 0.4, rim + 0.7 * noise(p / 1.2, q / 1.2, 15)))
    colour = mix(colour, (172, 163, 143), 0.75 * step(0.55, 0.32, rim))
    return colour, rim > 0


def paint_belly(attrs):
    p, q, band, m, x, z = (attrs[..., i] for i in range(6))
    colour = lower(p, q, 21)
    colour = colour * wrinkles(p, q, 23, 0.8)[..., None] ** (0.25 + 0.35 * step(0.9, 1.3, band))[..., None]
    # Hardly visible seams of the bones of the plastron below the skin, in the shape of a cross.
    seam = np.minimum(np.where(band < 1, np.abs(x), 9), np.where(band < 1, np.abs(z + 1.5 + 0.10 * x), 9))
    seam = np.minimum(seam, np.where(band < 1, np.minimum(np.abs(z + 9.5 - 0.35 * x), np.abs(z - 8.5 + 0.35 * x)), 9))
    colour = mix(colour, (206, 180, 164), 0.38 * step(0.42, 0.12, seam))
    # The skin of the pockets before and behind, where the limbs, the neck and the tail come out, is shaded and greyer.
    ends = np.maximum(step(3.4, 2.2, m), step(7.0, 8.4, m))
    pocket = upper(p, q, 24) * wrinkles(p, q, 26, 0.8)[..., None]
    colour = mix(colour, pocket, 0.92 * ends * step(1.42, 1.62, band + 0.25 * (noise(p / 1.8, q / 1.8, 27) - 0.5)))
    colour = mix(colour, FOLD, 0.80 * ends * step(0.98, 1.22, band) * step(1.62, 1.42, band))
    # Under the rim it is pinkish grey, and blotched towards the edge.
    under = step(1.9, 2.3, band)
    colour = mix(colour, (176, 160, 146), 0.55 * under)
    return mix(colour, (120, 113, 102), 0.60 * step(2.45, 2.8, band + 0.5 * (noise(p / 1.6, q / 1.6, 25) - 0.5)))


def paint_neck(attrs):
    p, s, x, y, z, turn = (attrs[..., i] for i in range(6))
    border = 0.46 + 0.07 * (noise(p / 2.0, turn * 2, 31) - 0.5) + 0.07 * step(4, 12, p)
    white = step(border - 0.055, border + 0.045, turn)
    colour = mix(upper(p, s, 33), lower(p, s, 35), white)
    joint = step(7.0, 11.0, p)  # the head goes on in the same grey
    colour = mix(colour, JOINT, 0.8 * joint * (1 - white))
    colour = mix(colour, FOLD, 0.75 * step(4.0, 0.8, p) * white)
    # Rings of folds round the neck, some deep, some shallow.
    fold = np.abs(((p + 0.35 * noise(s / 1.6, p / 3, 37)) / 0.95) % 1.0 - 0.5) * 2
    colour = colour * (1 - 0.14 * (1 - 0.6 * joint) * step(0.40, 0.85, fold) * (0.5 + noise(p / 1.5, s / 2.5, 38)))[..., None]
    return colour * wrinkles(p, s, 39, 0.8)[..., None]


def paint_head(attrs):
    p, s, x, y, z, turn = (attrs[..., i] for i in range(6))
    colour = mix(upper(z * 1.3, s * 1.3, 41), DARK * 0.96, 0.45)
    colour = mix(colour, JOINT, 0.8 * step(-28.0, -25.8, z))
    # Pale below: along the edge of the upper jaw, behind the corner of the mouth higher up the cheek.
    edge = np.interp(z, (-32.4, -31.0, -29.0, -27.4, -24.9), (6.35, 6.65, 6.55, 6.55, 6.45))
    white = step(edge + 0.16, edge - 0.16, y + 0.35 * (noise(z / 0.8, 3.0, 43) - 0.5))
    skin = lower(z * 1.6, s * 1.6, 45)
    colour = mix(colour, skin, white * (z > -32.6))
    # A grey smear on the lip in front of the eye.
    colour = mix(colour, (128, 118, 110), 0.65 * step(1.0, 0.55, np.hypot((z + 30.7) / 0.95, (y - 6.32) / 0.26)))
    # The patch behind the eye, and the small one before it.
    behind = np.hypot((z + 26.75 + 0.35 * (y - 8.1)) / 0.85, (y - 8.05) / 1.05) + 0.75 * (noise(z / 0.7, y / 0.6, 47) - 0.5)
    colour = mix(colour, (226, 214, 192), 0.92 * step(1.05, 0.80, behind))
    ahead = np.hypot((z + 31.0) / 0.55, (y - 7.85) / 0.32)
    colour = mix(colour, (168, 154, 138), 0.75 * step(1.1, 0.6, ahead))
    # The snout is darker still, with fine rings.
    snout = step(-31.7, -32.5, z)
    colour = mix(colour, (62, 59, 58), 0.80 * snout)
    ring = np.abs((z / 0.62) % 1.0 - 0.5) * 2
    colour = mix(colour, (80, 77, 74), 0.35 * snout * step(0.55, 0.85, ring))
    return colour * wrinkles(z, s, 49, 0.55)[..., None] ** (1 - 0.5 * white)[..., None]


def paint_disc(attrs):
    """Fleshy, dark grey, with two large round nostrils and a groove between them."""
    x, y = attrs[..., 0], attrs[..., 1]
    colour = np.full((*x.shape, 3), (92, 85, 82.0)) * (0.94 + 0.12 * noise(x / 0.3, y / 0.3, 51))[..., None]
    nostril = np.hypot((np.abs(x) - 0.62) / 0.40, (y - 7.40) / 0.44)
    colour = mix(colour, (118, 108, 102), 0.8 * step(0.35, 0.10, np.abs(nostril - 1.32)))
    colour = mix(colour, (56, 52, 51), 0.8 * step(0.12, 0.06, np.abs(x)))
    return np.where((nostril < 1.0)[..., None], (20, 17, 18), colour)


def paint_jaw(attrs):
    p, s, x, y, z, turn = (attrs[..., i] for i in range(6))
    colour = lower(z * 1.6, s * 1.6 + 7, 55) * wrinkles(z, s, 57, 0.55)[..., None] ** 0.5
    colour = mix(colour, (232, 218, 184), 0.6 * step(0.9, 0.5, s))   # the horn of the lower jaw
    colour = mix(colour, (112, 103, 95), 0.75 * step(-32.0, -32.4, z))  # the tip lies in the shade of the snout
    return mix(colour, (74, 60, 56), 0.85 * step(0.34, 0.16, s) * step(-32.3, -31.7, z))     # the line of the closed mouth


def paint_eye(attrs):
    """Large and dark, with a grey iris round a wide pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.46, 0.56, 0.74, 0.90], [(13, 13, 16), (54, 54, 54), (92, 90, 84), (40, 38, 37)])
    return np.where(((np.abs(a - 0.24) < 0.13) & (np.abs(b - 0.30) < 0.13))[..., None], (232, 236, 236), colour)


def paint_lid(attrs):
    turn, foot, up, ahead = (attrs[..., i] for i in range(4))
    colour = mix(np.full((*turn.shape, 3), (72, 70, 67.0)), DARK * 0.96, foot)
    colour = mix(colour, (216, 204, 184), 0.75 * step(0.45, 0.85, foot) * step(-0.45, -0.75, ahead))  # runs into the patch behind
    return mix(colour, (36, 35, 34), 0.60 * step(0.26, 0.06, foot))


def finger_rays(flipper, first, count):
    """Lines of the fingers, from the wrist to the edge: along and across the flipper."""
    end = flipper.along[-1]
    root = np.array([flipper.along[first], 0.0])
    rays = []
    for i in range(count):
        share = i / (count - 1)
        a = root[0] + (end - root[0]) * np.interp(share, (0, 0.35, 0.7, 1.0), (0.93, 1.0, 0.72, 0.30))
        c = np.interp(a, flipper.along, flipper.chord) * np.interp(share, (0, 0.35, 0.7, 1.0), (-0.36, 0.10, 0.44, 0.47))
        start = root + (0, (share - 0.5) * flipper.chord[first] * 0.7)
        rays.append(np.array([start, (start + (a, c)) / 2 + (0.3, 0.15 * (share - 0.5)), (a, c)]))
    return rays


def paint_flipper(attrs, flipper, first, seed):
    a, c, chord, below = (attrs[..., i] for i in range(4))
    under = below > 0.5
    behind, before = chord / 2 - c, chord / 2 + c
    end, start = flipper.along[-1], flipper.along[first]
    finger = np.full(a.shape, 9.0)
    for ray in finger_rays(flipper, first, 5):
        finger = np.minimum(finger, polyline_distance(a, c, ray)[0])
    blade = step(start, start + 3.0, a)
    # Above: dark skin; the fingers stand out a little, the web between them is thinner and darker.
    top = upper(a + seed, c, seed)
    top = mix(top, PALE * 0.98, 0.34 * blade * step(0.60, 0.15, finger))
    top = mix(top, DARK * 0.82, 0.42 * blade * step(0.55, 1.15, finger))
    top = top * wrinkles(a, c, seed + 3, 0.9)[..., None]
    # Folds across the thick front edge, up to the claws.
    fold = np.abs((a / 1.05) % 1.0 - 0.5) * 2
    top = mix(top, DARK * 0.85, 0.45 * step(1.7, 0.8, before) * step(0.45, 0.85, fold) * step(end * 0.85, end * 0.7, a))
    uneven = 0.5 * noise(a / 0.9, c / 0.9, seed + 5)
    top = mix(top, (196, 184, 160), 0.85 * step(0.75, 0.35, behind + uneven) * step(0.5, 3.0, a))
    # Below: white, shaded grey between the fingers and along the front edge.
    bottom = lower(a, c + 9, seed + 7) * wrinkles(a, c, seed + 9, 0.8)[..., None] ** 0.6
    bottom = mix(bottom, (168, 156, 144), 0.45 * blade * step(0.45, 1.05, finger))
    bottom = mix(bottom, (118, 111, 102), 0.70 * step(1.0, 0.35, before + uneven))
    bottom = mix(bottom, (150, 140, 128), 0.55 * step(end - 3.2, end - 0.8, a + uneven))
    colour = np.where(under[..., None], bottom, top)
    # The web is drawn in between the ends of the fingers, on both sides alike.
    outer = np.minimum(behind, np.where(a > end * 0.6, (end - a) * 1.2 + 0.25, 9))
    cut = 0.62 * step(0.4, 1.4, finger) * step(start + 2.0, start + 5.0, a)
    return colour, (outer > cut) | (cut < 0.02)


def paint_tail(attrs):
    p, s, x, y, z, turn = (attrs[..., i] for i in range(6))
    colour = mix(upper(p, s + 3, 91), lower(p, s, 93), step(0.50, 0.62, turn)) * wrinkles(p, s, 95, 0.8)[..., None]
    # One row of crescent-shaped scales lies across the top.
    at = (p + 0.55 * (turn / 0.30) ** 2) / 1.25
    crescent = at % 1.0
    top = step(0.36, 0.30, turn)
    colour = mix(colour, (124, 118, 102), 0.75 * top * step(0.60, 0.78, crescent))
    return mix(colour, (40, 39, 38), 0.80 * top * step(0.22, 0.08, crescent))


def paint_web(attrs):
    x, z = attrs[..., 0], attrs[..., 1]
    colour = upper(x, z, 97) * wrinkles(x, z, 99, 0.9)[..., None]
    return mix(colour, (190, 178, 156), 0.6 * step(20.9, 21.7, z + 0.63 * x))


PAINTERS = {"shell": paint_shell, "belly": paint_belly, "neck": paint_neck, "head": paint_head, "disc": paint_disc, "jaw": paint_jaw, "eye": paint_eye, "lid": paint_lid,
            "tail": paint_tail, "web": paint_web, "web_below": lambda m: lower(m[..., 0], m[..., 1], 101) * wrinkles(m[..., 0], m[..., 1], 103, 0.9)[..., None], "flipper": lambda m: paint_flipper(m, FRONT_FLIPPER, 3, 61), "rear": lambda m: paint_flipper(m, REAR_FLIPPER, 1, 77)}


def paint(model):
    colour, alpha, cut = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool), np.zeros((HEIGHT, WIDTH), bool)
    x, y, w, h = PATCH["mouth"]
    colour[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), [0, 0.5, 1], [(168, 122, 112), (84, 60, 57), (122, 86, 80)])[:, None]
    alpha[y:y + h, x:x + w] = True
    x, y, w, h = PATCH["claw"]
    colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), [0, 1], [(150, 138, 116), (236, 226, 200)])[:, None], True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part, solid = np.zeros_like(colour), np.ones((HEIGHT, WIDTH), bool)
        painted = painter(attrs[mask])
        if isinstance(painted, tuple):
            painted, solid[mask] = painted
        part[mask] = painted
        part, wide = paintkit.bleed(part, mask, 2)
        # What the outline leaves out has no colour spilled into it either.
        wide &= ~(~mask & paintkit.grow(~solid, 3))
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
        cut |= ~solid
    return colour, alpha & ~cut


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
# Animations. A flipper's movement is given for the right one in the space of the resting animal: raised by some
# degrees, swung forward by some, its leading edge turned up by some. The left one mirrors it.

def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


SPAN = {"flipper": unit(np.subtract(FRONT_FLIPPER.middle[5], SHOULDER) * (1, 0, 1)), "flipper_tip": unit((FRONT_FLIPPER.middle[6] - FRONT_FLIPPER.middle[2]) * (1, 0, 1)),
        "rear": unit((REAR_FLIPPER.middle[4] - REAR_FLIPPER.middle[0]) * (1, 0, 1))}
# The blade bends about the line across the elbow, so that the edges of its two pieces stay together.
HINGE = {part: np.cross(span, UP) for part, span in SPAN.items()} | {"flipper_tip": unit(FRONT_FLIPPER.trail[FRONT_JOINT] - FRONT_FLIPPER.lead[FRONT_JOINT])}


def pose(part, raised=0.0, forward=0.0, twist=0.0):
    """Twisted about its own length first, then raised, then swung."""
    return about(UP, forward) @ about(HINGE[part], raised) @ about(SPAN[part], twist)


def move(clip, side, part, function):
    """`function` gives for a phase what `pose` takes."""
    sign = 1 if side == "right" else -1
    name = {"flipper": f"flipper_{side}", "flipper_tip": f"flipper_{side}_tip", "rear": f"rear_flipper_{side}"}[part]
    clip.rotate(name, lambda phase: angles(pose(part, *function(phase))) * (1, sign, sign))


def body_place(shift=(0, 0, 0), turn=(0, 0, 0), side="right"):
    """How the body carries a point of the right side, given in centimetres; for the left side the picture is mirrored."""
    sign = 1 if side == "right" else -1
    matrix = about((0, 0, 1), turn[2] * sign) @ about(UP, -turn[1] * sign) @ about((1, 0, 0), -turn[0])
    centre = np.array([0, 6.0, 0])
    return lambda points: (points - centre) @ matrix.T + centre + shift


def grounded(part, place, forward, twist, blade=None, lift=0.0):
    """How far a flipper has to be raised for its lowest point to be `lift` above the ground. `blade` is the pose of the outer piece."""
    flipper, joint = (REAR_FLIPPER, HIP) if part == "rear" else (FRONT_FLIPPER, SHOULDER)
    rings = [flipper.ring(i)[0] for i in range(1, len(flipper.table))]
    if blade is not None:
        turn = pose("flipper_tip", *blade)
        rings = [ring if i < FRONT_JOINT else (ring - ELBOW) @ turn.T + ELBOW for i, ring in enumerate(rings, 1)]
    points = np.concatenate(rings) - joint
    low, high = -40.0, 50.0
    for _ in range(24):
        middle = (low + high) / 2
        if place(points @ pose(part, middle, forward, twist).T + joint)[:, 1].min() < lift:
            low = middle
        else:
            high = middle
    return high, forward, twist


def animations():
    sine, clips = animkit.sine, {}

    # Hovering: the front flippers scull a little, not quite together, the hind ones even less, and the head looks about.
    idle = animkit.Clip(4.0, 24)
    idle.track("body", "position", lambda phase: (0, 0.06 * sine(phase, 1), 0))
    idle.rotate("body", lambda phase: (-2 + 1.0 * sine(phase, 1, 60), 0, 1.1 * sine(phase, 1, 20)))
    idle.rotate("neck", lambda phase: (1.5 * sine(phase, 1, 90), 3.0 * sine(phase, 1, 30), 0))
    idle.rotate("head", lambda phase: (2 + 1.5 * sine(phase, 1, 150), 4.0 * sine(phase, 1, 70), 0))
    idle.rotate("tail", lambda phase: (4, 3 * sine(phase, 1, 120), 0))
    for side, late in (("right", 0), ("left", 35)):
        move(idle, side, "flipper", lambda phase, l=late: (-4 + 6 * sine(phase, 1, l), -8 + 6 * sine(phase, 1, l + 70), 10 * sine(phase, 1, l + 90)))
        move(idle, side, "flipper_tip", lambda phase, l=late: (-6 + 7 * sine(phase, 1, l + 60), -4 + 3 * sine(phase, 1, l + 100)))
        move(idle, side, "rear", lambda phase, l=late: (-4 + 5 * sine(phase, 1, l + 180), 5 * sine(phase, 1, l + 120), 5 * sine(phase, 1, l + 210)))
    clips["idle"] = idle

    # Flying under water. Both flippers beat together: down with the leading edge low, then up and back with it high, so that both
    # strokes drive the animal ahead. The blades bend behind the movement; the hind flippers steer.
    def flight(length, steps, strength):
        clip = animkit.Clip(length, steps)

        def beat(phase, late=0.0):
            """1 at the top, -1 at the bottom; the way down takes 45 % of the time. And the speed, -1 to 1."""
            at = (phase - late) % 1.0
            turn = np.pi * at / 0.45 if at < 0.45 else np.pi * (1 + (at - 0.45) / 0.55)
            return np.cos(turn), -np.sin(turn)
        for side in ("right", "left"):
            def root(phase):
                place, speed = beat(phase)
                return 2 + 30 * strength * place, -9 + 13 * strength * place, 20 * strength * speed

            def blade(phase):
                place, speed = beat(phase, 0.08)
                return (-4 - 20 * strength * speed - 3 * place, -4 + 5 * strength * place)
            move(clip, side, "flipper", root)
            move(clip, side, "flipper_tip", blade)
            sign = 1 if side == "right" else -1
            move(clip, side, "rear", lambda phase, s=sign: (-3 + 7 * strength * beat(phase, 0.22)[0], -8 + 4 * sine(phase, 1, 60 + 50 * s), -5 * beat(phase, 0.27)[1]))
        # Pressing down lifts the body, and its front first.
        clip.track("body", "position", lambda phase: (0, -0.16 * strength * beat(phase, 0.08)[0], 0.06 * strength * beat(phase, 0.12)[1]))
        clip.rotate("body", lambda phase: (2.6 * strength * beat(phase, -0.06)[1], 0, 0))
        clip.rotate("neck", lambda phase: (2 - 1.4 * strength * beat(phase, -0.06)[1], 0, 0))
        clip.rotate("head", lambda phase: (-2 - 1.4 * strength * beat(phase, -0.04)[1], 0, 0))
        clip.rotate("tail", lambda phase: (6 - 3 * strength * beat(phase, 0.2)[1], 0, 0))
        return clip
    clips["swim"] = flight(1.8, 28, 1.0)
    clips["dart"] = flight(0.7, 24, 1.25)

    # Over the ground, clumsily. A front flipper and the opposite hind one are swung ahead together, a little above the ground, then
    # press down and push back, while the other two do the opposite. The shell is heaved forward and drags on its underside.
    crawl = animkit.Clip(1.8, 32)

    def stride(phase, begin):
        """1 in front, -1 behind; and how high the limb is lifted on the way there, which takes 40 % of the time."""
        at = (phase - begin) % 1.0
        if at < 0.40:
            return -np.cos(np.pi * at / 0.40), np.sin(np.pi * at / 0.40)
        return np.cos(np.pi * (at - 0.40) / 0.60), 0.0
    heave = lambda phase: (0, 0.02 + 0.05 * (0.5 - 0.5 * sine(phase, 2, 60)), -0.08 * sine(phase, 2, 20))
    sway = lambda phase: (-1.4 + 0.9 * sine(phase, 2, 60), 3.5 * sine(phase, 1, 100), 1.5 * sine(phase, 1, 60))
    crawl.track("body", "position", heave)
    crawl.rotate("body", sway)
    for side, begin in (("left", 0.0), ("right", 0.5)):
        def blade(phase, begin=begin):
            reach, lift = stride(phase, begin + 0.05)
            return 7 - 13 * lift, -3 + 5 * reach

        def front(phase, begin=begin, side=side):
            reach, lift = stride(phase, begin)
            place = body_place(np.array(heave(phase)) / CM, sway(phase), side)
            return grounded("flipper", place, -4 + 21 * reach, 5 * reach + 6 * lift, blade(phase), 3.2 * lift)
        move(crawl, side, "flipper", front)
        move(crawl, side, "flipper_tip", blade)
        other = "right" if side == "left" else "left"

        def rear(phase, begin=begin, side=other):
            reach, lift = stride(phase, begin + 0.06)
            return grounded("rear", body_place(np.array(heave(phase)) / CM, sway(phase), side), 6 + 13 * reach, 0, lift=1.8 * lift)
        move(crawl, other, "rear", rear)
    crawl.rotate("neck", lambda phase: (-4 + 2.5 * sine(phase, 2, 120), -2.5 * sine(phase, 1, 100), 0))
    crawl.rotate("head", lambda phase: (4 + 2.0 * sine(phase, 2, 160), -1.5 * sine(phase, 1, 100), 0))
    crawl.rotate("tail", lambda phase: (0, 5 * sine(phase, 1, 160), 0))
    clips["crawl"] = crawl

    # Lying on the bottom: the underside and all four flippers on the ground, which is y = 0, the flippers folded back a little.
    rest = animkit.Clip(6.0, 24)

    def breath(phase):
        return 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    sunk = lambda phase: (0, -0.085 + 0.012 * breath(phase), 0)
    swell = lambda phase: (-0.35 * breath(phase), 0, 0)
    rest.track("body", "position", sunk)
    rest.rotate("body", swell)
    rest.rotate("neck", lambda phase: (11 - 1.0 * breath(phase), 0, 0))
    rest.rotate("head", lambda phase: (-3 - 1.0 * breath(phase), 1.5 * sine(phase, 1, 90), 0))
    for side in ("right", "left"):
        # The arms slope down from the shoulders, and the blades are bent back up until they lie flat.
        bent = (9, -8)
        lying = lambda phase: body_place(np.array(sunk(phase)) / CM, swell(phase))
        move(rest, side, "flipper", lambda phase: grounded("flipper", lying(phase), -24, -3, bent))
        move(rest, side, "flipper_tip", lambda phase: bent)
        move(rest, side, "rear", lambda phase: grounded("rear", lying(phase), -8, 0))
    clips["rest"] = rest

    # Biting, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (25, 0, 0))
    clips["gape"] = gape
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    turtle = build()
    print(f"{len(turtle.faces())} faces, {turtle.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", turtle.json(bounds=(1.2, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(turtle) if args.layout else paint(turtle)))
    check_layout(turtle)
