"""Central American river turtle or hickatee (Dermatemys mawii): model, textures and animations.

    python tools/species/central_american_river_turtle.py            writes the geometry, the animations and the textures of both sexes
    python tools/species/central_american_river_turtle.py --layout   writes textures that show the layout instead

A grown one with a straight carapace length of 45 cm at real size, 16 units to the block, so 7.2 units along the middle of
the shell; head, neck, limbs and tail come on top. The middle of the carapace is x = 0, z = 0. It can hardly lift itself on
land, so the plastron is only 1.2 cm above y = 0, where the feet stand.

All numbers here are centimetres; `put` turns them into units. The corners of the shell lie on closed lines round the
animal, most of which are seams of the scutes, and eleven spokes on each side cross them: 5 vertebrals, 4 pairs of costals
and 12 pairs of marginals behind a small nuchal, which are only painted. Proportions from photos: shell 0.76 as broad as
long, broadest behind the middle, 0.32 as high, an even arch without keel or brim, its rim high above the neck; the plastron
large, with a broad bridge that has a row of scutes of its own. The head is as thick as the neck and runs out into a small tube.

The male has the top of its head yellowish to reddish brown, the female olive grey.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "central_american_river_turtle"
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
# Carapace. Every list has one entry per spoke, 0 in the middle of the front, 10 in the middle of the back. Where the outline turns
# most, `finer` puts another spoke between two, which keeps the outline round.

SPOKES = (0, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 7.5, 8, 8.5, 9, 10)


def finer(line, smooth=True):
    """The line with the additional spokes, on a curve through its points or straight between them."""
    line, out = np.asarray(line, float), []
    for spoke in SPOKES:
        i = int(spoke)
        if spoke == i:
            out.append(line[i])
        else:
            out.append((9 * (line[i] + line[i + 1]) - line[i - 1] - line[i + 2]) / 16 if smooth else (line[i] + line[i + 1]) / 2)
    return np.array(out)



EDGE = np.array([(0, 10.4, -22.5), (5.0, 10.1, -21.8), (10.1, 8.6, -18.5), (13.8, 6.9, -13.2), (15.8, 5.7, -6.8), (16.9, 5.0, 0.2),
                 (17.2, 4.8, 6.4), (15.9, 5.0, 12.8), (11.6, 5.5, 17.9), (5.9, 6.0, 21.4), (0, 6.2, 22.5)])
# Seam between the marginals and the scutes within: x, z.
INNER = np.array([(0, -18.8), (4.5, -18.4), (8.4, -15.5), (11.2, -10.9), (13.0, -5.2), (14.1, 0.7), (14.4, 6.0), (13.2, 11.0), (9.6, 14.9),
                  (5.0, 17.5), (0, 18.4)])
# Seam round the vertebrals: x, z. Its widest places, where the seams of the costals begin, are odd, its narrowest even.
VERTEBRAL = np.array([(0, -18.8), (4.5, -18.4), (3.6, -11.2), (5.4, -7.0), (3.9, -2.6), (5.5, 1.6), (3.8, 5.9), (4.9, 9.6), (2.9, 13.2), (5.0, 17.5), (0, 18.4)])
EDGE, INNER, VERTEBRAL = finer(EDGE), finer(INNER), finer(VERTEBRAL, False)
RIDGE = finer([-18.8, -15.6, -11.2, -7.0, -2.6, 1.6, 5.9, 9.6, 13.2, 16.2, 18.4], False)
MIDLINE = ((-22.5, -20.5, -18.8, -15.6, -11.2, -7.0, -2.6, 1.6, 5.9, 9.6, 13.2, 16.2, 18.4, 20.6, 22.5),
           (10.4, 11.7, 12.55, 13.7, 14.75, 15.3, 15.5, 15.35, 14.75, 13.75, 12.1, 10.35, 8.95, 7.5, 6.2))
# Height over the width: an even arch, which behind is a little lower on the flanks.
VAULT = (0, 0.18, 0.34, 0.5, 0.66, 0.8, 0.9, 1.0)
VAULT_FRONT, VAULT_BEHIND = np.array((1.0, 0.985, 0.945, 0.875, 0.76, 0.57, 0.33, 0.0)), np.array((1.0, 0.98, 0.93, 0.845, 0.70, 0.48, 0.25, 0.0))


def height(x, z):
    out = np.interp(z, EDGE[1:, 2], EDGE[1:, 0])
    rim = np.interp(z, EDGE[1:, 2], EDGE[1:, 1])
    vault = VAULT_FRONT + (VAULT_BEHIND - VAULT_FRONT) * step(-3.0, 14.0, z)
    return rim + (np.interp(z, *MIDLINE) - rim) * np.interp(np.abs(x) / max(out, 1e-6), VAULT, vault)


def carapace_lines():
    """The closed lines from the ridge outwards, each one point per spoke of the right side."""
    def place(row):
        return np.array([(x, height(x, z), z) for x, z in row])
    return [place([(0, z) for z in RIDGE]), place(VERTEBRAL), place(VERTEBRAL + 0.36 * (INNER - VERTEBRAL)), place(VERTEBRAL + 0.70 * (INNER - VERTEBRAL)),
            place(INNER), place(INNER + 0.48 * (EDGE[:, [0, 2]] - INNER)), EDGE.copy()]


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
SHELL_DENSITY = 4.5
SHELL_ORIGIN = np.array([120.0, 108.0])  # texel of the middle of the shell; the right side is above it
FAR_SPOKES = [SPOKES.index(k) for k in (0, 1, 2, 4, 6, 7, 8, 9, 10)]


def add_carapace(mesh, far=False):
    bands, spokes = (((0, 1), (1, 3), (3, 6)), FAR_SPOKES) if far else (pairs(range(OUTER + 1)), range(len(SPOKES)))
    for a, b in bands:
        for k, m in pairs(spokes):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(SHELL[i][j], side) for i, j in corners],
                    [SHELL_ORIGIN + np.array([SHELL_FLAT[i][j][0], -side * SHELL_FLAT[i][j][1]]) * SHELL_DENSITY for i, j in corners],
                    inside=(0, 0.0, 0.5), island="shell", mirrored=far,
                    attrs=[(SHELL_FLAT[i][j][0], side * SHELL_FLAT[i][j][1], np.linalg.norm(SHELL_FLAT[i][j] - SHELL_FLAT[OUTER][j]), SPOKES[j]) for i, j in corners])


# ---------------------------------------------------------------------------------------------
# Underside: from the rim in to the seam between the marginals and the inframarginals of the bridge, or to the bare skin in front
# and behind, and from there to the plastron, which reaches almost as far ahead as the carapace.

PLASTRON = np.array([(0, 2.5, -19.6), (4.6, 2.4, -18.6), (7.6, 1.9, -14.8), (9.2, 1.5, -9.8), (10.6, 1.2, -5.0), (11.2, 1.2, 0.4),
                     (10.6, 1.2, 5.6), (8.6, 1.3, 10.0), (6.3, 1.5, 14.0), (3.5, 1.8, 18.0), (0, 1.8, 16.6)])
UNDER = np.array([(0, 8.4, -17.0), (5.0, 8.0, -16.6), (9.4, 6.4, -13.8), (12.5, 4.6, -10.2), (14.1, 3.2, -5.4), (15.0, 2.7, 0.4),
                  (15.1, 2.6, 5.8), (13.6, 3.1, 10.6), (10.2, 4.4, 14.8), (5.8, 5.1, 17.4), (0, 5.3, 18.2)])
PLASTRON, UNDER = finer(PLASTRON), finer(UNDER)
STRIP_ALONG = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff((EDGE + PLASTRON) / 2, axis=0), axis=1))])
STRIP_WIDE = np.stack([np.zeros(len(SPOKES)), np.linalg.norm(UNDER - EDGE, axis=1), np.linalg.norm(UNDER - EDGE, axis=1) + np.linalg.norm(PLASTRON - UNDER, axis=1)])
STRIP_CORNER, STRIP_DENSITY = (247, 203), 3.8
PLASTRON_ORIGIN, PLASTRON_DENSITY = (326, 152), 3.95


def add_belly(mesh, far=False):
    spokes = FAR_SPOKES if far else range(len(SPOKES))
    lines = [EDGE, UNDER, PLASTRON]
    for k, m in pairs(spokes):
        for a, b in ((0, 2),) if far else ((0, 1), (1, 2)):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(lines[i][j], side) for i, j in corners],
                    [(STRIP_CORNER[0] + STRIP_ALONG[j] * STRIP_DENSITY, STRIP_CORNER[1] + STRIP_WIDE[i][j] * STRIP_DENSITY) for i, j in corners],
                    inside=(0, 14.0, 0), island="bridge", mirrored=far or side == -1,
                    attrs=[(SPOKES[j], STRIP_ALONG[j], STRIP_WIDE[i][j], i) for i, j in corners])
    # The last two spokes are the tip and the bottom of the notch behind.
    *others, before, tip, notch = spokes
    shapes = [[(k, 1), (m, 1), (m, -1), (k, -1)] for k, m in pairs([*others, before])]
    shapes += [[(before, 1), (notch, 1), (before, -1)], [(before, 1), (tip, 1), (notch, 1)], [(before, -1), (tip, -1), (notch, -1)]]
    for shape in shapes:
        points = [flipped(PLASTRON[k], side) for k, side in shape]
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
NECK = [(-14.0, 5.5, 4.3, 3.5), (-18.4, 5.8, 3.75, 3.25), (-22.4, 6.6, 3.25, 3.0), (-26.2, 7.45, 2.95, 2.72)]
TAIL = [(14.5, 4.3, 2.3, 1.9), (20.5, 3.6, 1.45, 1.3), (25.0, 2.5, 0.35, 0.35)]
# From the crown over the brow and the cheek to the edge of the upper jaw; behind the corner of the mouth on to the throat.
# The head is broadest behind the eyes. The last two rings are the tube with the nostrils, which closes below, ahead of the jaws,
# and points a little upwards. x, y.
HEAD = [(-25.2, [(0, 10.25), (1.70, 9.85), (2.80, 8.55), (3.05, 7.10), (2.55, 5.75), (1.45, 4.90), (0, 4.65)]),
        (-27.5, [(0, 10.40), (1.90, 10.00), (3.05, 8.65), (3.22, 7.10), (2.75, 5.75), (1.60, 4.70), (0, 4.45)]),
        (-29.7, [(0, 10.10), (1.70, 9.85), (2.68, 8.60), (2.85, 7.15), (2.52, 5.90), (1.50, 4.80), (0, 4.55)]),
        (-31.6, [(0, 9.50), (1.20, 9.34), (1.90, 8.35), (2.18, 7.05), (2.00, 6.02)]),
        (-33.4, [(0, 8.82), (0.76, 8.68), (1.12, 8.02), (1.34, 7.02), (1.18, 6.22)]),
        (-34.3, [(0, 8.58), (0.54, 8.44), (0.78, 7.94), (0.56, 7.36), (0, 7.16)]),
        (-35.3, [(0, 8.68), (0.48, 8.55), (0.68, 8.05), (0.48, 7.55), (0, 7.40)])]
JAW = [(-29.6, [(2.56, 5.94), (1.50, 4.88), (0, 4.65)]),
       (-31.6, [(1.98, 6.06), (1.15, 5.12), (0, 4.92)]),
       (-33.3, [(1.14, 6.23), (0.65, 5.62), (0, 5.52)])]
MOUTH, LIP, MUZZLE = 2, 4, 4  # the ring at the corner of the mouth, the point of a ring that is the edge of the upper jaw, and the last ring of the jaws
NECK_PIVOT, HEAD_PIVOT, JAW_PIVOT, TAIL_PIVOT = (0, 5.8, -17.5), (0, 7.5, -25.8), (0, 5.9, -29.9), (0, 4.2, 16.5)
MOUTH_PATCH = (400, 66, 12, 12)


def rings_of(table):
    return [[(x, y, z) for x, y in row] for z, row in table]


HALF = (0, 45, 90, 135, 180)
NECK_TUBE = Tube(round_rings(NECK, HALF), 5.0, (337, 5), 2)
HEAD_TUBE = Tube(rings_of(HEAD), 7.9, (247, 5), 2)
JAW_TUBE = Tube(rings_of(JAW), 7.9, (337, 68), 0)
TAIL_TUBE = Tube(round_rings(TAIL, (0, 60, 120, 180)), 4.1, (247, 85), 1)
SNOUT_CORNER, SNOUT_DENSITY = (371, 68), 8.0


def inside_mouth(place):
    x, y, w, h = MOUTH_PATCH
    return [(x + 2 + u * (w - 4), y + 2 + v * (h - 4)) for u, v in place]


def add_snout(mesh, far=False):
    """The end of the tube with the nostrils, both halves from the same texels, and the beak below it."""
    tip = HEAD_TUBE.rings[-1]
    for side in (1, -1):
        for corners in (tip[:4], tip[[0, 3, 4]]):
            put(mesh, [flipped(p, side) for p in corners], [(SNOUT_CORNER[0] + p[0] * SNOUT_DENSITY, SNOUT_CORNER[1] + (8.68 - p[1]) * SNOUT_DENSITY) for p in corners],
                outward=(0, 0, -1), island="snout", mirrored=far or side == -1, attrs=[(p[0], p[1]) for p in corners])
    beak, u = HEAD_TUBE.rings[MUZZLE][LIP], HEAD_TUBE.uv(MUZZLE, LIP)
    put(mesh, [beak, flipped(beak, -1), HEAD_TUBE.rings[MUZZLE + 1][LIP]], [u + (-1, -1), u + (-9, -1), u + (-5, -5)], outward=(0, -0.7, -1), island="head", mirrored=True)


def add_head(mesh, far=False):
    tube = HEAD_TUBE
    last = len(tube.rings) - 1
    if far:
        tube.add(mesh, "head", ((0, MOUTH),), ((0, 2), (2, LIP), (LIP, 6)), far=True)
        tube.add(mesh, "head", ((MOUTH, MUZZLE), (MUZZLE, last)), ((0, 2), (2, LIP)), far=True)
        add_snout(mesh, True)
        return
    tube.add(mesh, "head", pairs(range(MOUTH + 1)), pairs(range(7)))
    tube.add(mesh, "head", pairs(range(MOUTH, last + 1)), pairs(range(LIP + 1)))
    for i, j in pairs(range(MOUTH, MUZZLE + 1)):
        a, b = tube.rings[i][LIP], tube.rings[j][LIP]
        put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], inside_mouth([(0, 0.1), (0, 0.3), (1, 0.3), (1, 0.1)]), outward=(0, -1, 0), island="mouth", mirrored=True)
    ring = tube.rings[MOUTH] + (0, 0, 0.05)
    put(mesh, [ring[4], ring[5], flipped(ring[5], -1), flipped(ring[4], -1)], inside_mouth([(0, 0.5), (0.3, 1), (0.7, 1), (1, 0.5)]), outward=(0, 0, -1), island="mouth", mirrored=True)
    add_snout(mesh)


def add_jaw(mesh, far=False):
    tube = JAW_TUBE
    tube.add(mesh, "jaw", ((0, 2),) if far else pairs(range(3)), ((0, 2),) if far else ((0, 1), (1, 2)), far=far)
    if far:
        return
    for i, j in pairs(range(3)):
        a, b = tube.rings[i][0], tube.rings[j][0]
        put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], inside_mouth([(0, 0.7), (0, 0.95), (1, 0.95), (1, 0.7)]), outward=(0, 1, 0), island="mouth", mirrored=True)
    tip = tube.rings[-1]
    put(mesh, [tip[0], tip[1], flipped(tip[1], -1), flipped(tip[0], -1)], [tube.uv(2, 0) - (1.5, 0), tube.uv(2, 1) - (1.5, 0), tube.uv(2, 1), tube.uv(2, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)


# The large eye lies high up, a third of the head behind the nostrils, looks to the side and a little ahead and up, and stands out
# in a low wall of lids.
EYE_CENTRE, EYE_NORMAL, EYE_RADIUS = np.array([2.29, 8.33, -31.05]), unit((0.86, 0.26, -0.42)), 0.80
EYE_CORNER, LID_CORNER = (382, 66), (402, 188)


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
        put(mesh, [flipped(EYE_CENTRE + (0.35 * EYE_NORMAL + 1.1 * EYE_RADIUS * wheel[i] if far else EYE_RADIUS * wheel[i]), side) for i in picks], [uv(i) for i in picks],
            attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], **more)
    if far:
        return
    rim = [EYE_CENTRE + 0.05 * EYE_NORMAL + EYE_RADIUS * w for w in wheel]
    foot = [EYE_CENTRE - 0.62 * EYE_NORMAL + 1.36 * EYE_RADIUS * w for w in wheel]
    for i in range(8):
        j = (i + 1) % 8
        corners = ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))
        put(mesh, [flipped(p, side) for p in (rim[i], rim[j], foot[j], foot[i])], [(LID_CORNER[0] + 1 + 4 * a, LID_CORNER[1] + 1 + 7 * b) for a, b in corners],
            inside=flipped(EYE_CENTRE - 2.0 * EYE_NORMAL, side), island="lid", mirrored=side == -1, attrs=[(a, b, wheel[a % 8] @ up) for a, b in corners])


# ---------------------------------------------------------------------------------------------
# Legs: six-sided rings with a flat sole, along the upper leg, the lower leg and the foot.

ROUND = (-125, 180, 118, 62, 0, -55, -125)
LEG_DENSITY = 4.7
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
        steps[1] = 1.1  # a gap in the layout between the two pieces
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
            self.base.append(toes + u * w * 1.0 * across - 0.5 * self.heading + (0, 0.64 if ridge else 0.42, 0))
            end = toes + reach * (1 - 0.20 * u * u) * self.heading + u * w * 1.22 * across
            end[1] = 0.27 if ridge else 0.03
            self.ends.append(end)
        tip = toes + reach * self.heading
        # What touches the ground.
        ball = self.stations[-2][0] * (1, 0, 1)
        self.contact = (ball + toes * (1, 0, 1)) / 2
        self.sole = np.array([p + aside * across for p in (ball - 0.55 * self.heading, toes * (1, 0, 1)) for aside in (-1.9, 1.9)]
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


FRONT = Leg([((6.4, 4.9, -12.6), 2.8, 2.5, UP), ((12.6, 4.2, -16.4), 2.3, 1.75, UP),
             ((11.0, 4.5, -15.5), 1.95, 1.50, UP), ((14.1, 3.5, -17.6), 2.6, 1.9, (0.55, 0.65, -0.5)), ((15.1, 1.95, -19.7), 2.4, 1.4, (0.45, 0.55, -0.7)),
             ((15.9, 0.85, -21.8), 2.9, 0.9, UP), ((16.8, 0.6, -23.6), 3.4, 0.6, UP)],
            (6.6, 4.8, -12.8), (12.4, 4.3, -16.2), (0.42, 0, -0.91), 5, 3.7, (417, 4), (469, 174))
HIND = Leg([((6.2, 4.3, 13.0), 3.2, 2.4, UP), ((12.3, 3.5, 12.4), 2.6, 1.7, UP),
            ((10.8, 3.75, 12.5), 2.20, 1.45, UP), ((13.9, 3.0, 13.4), 3.0, 1.85, (0.7, 0.65, -0.2)), ((15.2, 1.8, 15.4), 2.9, 1.4, (0.75, 0.5, -0.3)),
            ((17.1, 0.85, 16.1), 3.7, 0.9, UP), ((19.3, 0.55, 15.7), 4.4, 0.6, UP)],
           (6.0, 4.2, 13.0), (12.1, 3.6, 12.4), (0.95, 0, -0.30), 4, 4.3, (417, 87), (469, 200))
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


BODY_HEIGHT = 6.8  # of the point about which the body turns


# ---------------------------------------------------------------------------------------------
# Painting. Texels are about 2 mm on the shell and 1.3 mm on the head.


def inside_polygon(x, y, corners):
    result = np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(corners, np.roll(corners, -1, axis=0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            result ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return result


def marginal_seams():
    """Where the seams of the twelve marginals of a side cross the rim, counted in spokes; the first is that to the nuchal."""
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(SHELL_FLAT[OUTER], axis=0), axis=1))])
    return np.interp(np.linspace(1.1, way[-1], 13)[:-1], way, SPOKES)


def shell_seams():
    """Seams of the right half in the flat layout; the left has the same. And the scutes between them."""
    ridge, vertebral, high, low, inner, brim, edge = SHELL_FLAT
    fine = [vertebral[1:-1], inner]
    fine += [np.array([line[SPOKES.index(k)] for line in (vertebral, high, low, inner)]) for k in (3, 5, 7)]
    fine += [np.array([line[SPOKES.index(k)] for line in (ridge, vertebral)]) for k in (2, 4, 6, 8)]
    fine += [np.array([inner[-1], edge[-1]])]

    def at(line, m):
        return np.array([np.interp(m, SPOKES, line[:, c]) for c in (0, 1)])
    fine += [np.array([at(line, m) for line in (inner, brim, edge)]) for m in marginal_seams()]
    scutes = []
    for a, b in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 10)):
        half = list(vertebral[SPOKES.index(a):SPOKES.index(b) + 1])
        scutes.append(np.array(half + [p * (1, -1) for p in half[::-1]]))
    for a, b in ((1, 3), (3, 5), (5, 7), (7, 9)):
        scutes.append(np.array([line[k] for line, way in ((vertebral, 1), (inner, -1)) for k in range(SPOKES.index(a), SPOKES.index(b) + 1)[::way]]))
    return fine, scutes


def paint_shell(attrs, male):
    """Olive brown and smooth. The scutes are so thin that their seams are hardly to be seen; a film of algae grows on it."""
    p, q, e, m = (attrs[..., i] for i in range(4))
    half = np.abs(q)
    lines, scutes = shell_seams()
    seam = np.full(p.shape, 99.0)
    for line in lines:
        seam = np.minimum(seam, polyline_distance(p, half, line)[0])
    owner = 20 + np.searchsorted(marginal_seams(), m, side="right") + 50 * (q < 0)
    for index, corners in enumerate(scutes):
        hit = inside_polygon(p, half if index >= 5 else q, corners)
        owner = np.where(hit, index + (50 * (q < 0) if index >= 5 else 0), owner)
    chance = cell_random(owner, 3, 23)
    cloud = 0.60 * noise(p / 8 + 9, q / 8 + 9, 3) + 0.28 * noise(p / 3.0, q / 3.0, 4) + 0.12 * noise(p / 1.0, q / 1.0, 5)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(66, 60, 45), (86, 78, 56), (108, 97, 68)]) * (0.96 + 0.08 * chance)[..., None]
    # The dome in the texture: lighter on the crown, darker down the flanks.
    colour = colour * (1.07 - 0.15 * step(4.0, 19.0, half))[..., None]
    # A fine grain that runs down the costals, as on wood.
    grain = noise(p / 0.55 + 1.2 * noise(p / 5, q / 5, 11), q / 5.0, 12)
    colour = colour * (1 + 0.07 * (grain - 0.5))[..., None]
    algae = step(0.42, 0.78, 0.62 * noise(p / 9 + 3, q / 7 + 7, 6) + 0.26 * noise(p / 2.6, q / 2.3, 9) + 0.12 * noise(p / 0.8, q / 0.8, 10) + 0.10 * step(16.0, 4.0, half))
    colour = mix(colour, mix(np.full((*p.shape, 3), (92, 99, 48.0)), (124, 118, 62), noise(p / 1.7, q / 1.7, 13)), 0.36 * algae)
    # Old dark stains near the rim behind.
    stain = step(0.58, 0.86, noise(p / 4 + 5, q / 4 + 2, 14)) * step(4.0, 14.0, half)
    colour = mix(colour, (52, 45, 33), 0.35 * stain)
    faint = 0.55 + 0.45 * noise(p / 4 + 1, q / 4 + 6, 15)
    colour = mix(colour, (46, 41, 30), faint * (0.10 * step(0.9, 0.3, seam) + 0.19 * step(0.34, 0.10, seam)))
    return mix(colour, (152, 138, 100), 0.55 * step(0.75, 0.15, e))


SKIN, PALE = (92, 87, 78), (166, 154, 134)


def skin(a, b, shape, seed, colour=SKIN):
    """Grey skin with fine folds."""
    base = np.full((*shape, 3), np.array(colour, float))
    return base * (0.93 + 0.11 * noise(a / 1.8, b / 1.8, seed) + 0.05 * noise(a / 0.55, b / 0.55, seed + 1))[..., None]


def paint_bridge(attrs, male):
    """Under the rim: greyish cream with soft dark seams; the bridge has a row of inframarginals; in front and behind bare skin."""
    m, along, wide, band = (attrs[..., i] for i in range(4))
    bare = np.maximum(step(2.9, 2.2, m), step(7.2, 7.8, m))
    horn = mix(np.full((*m.shape, 3), (184, 171, 136.0)), (150, 134, 102), 0.8 * noise(along / 2.6, wide / 2.6, 61))
    horn = mix(horn, (106, 97, 74), 0.75 * step(1.7, 0.2, wide))
    way = np.interp(marginal_seams(), SPOKES, STRIP_ALONG)
    near = np.min(np.abs(along[..., None] - way), axis=-1)
    horn = mix(horn, (92, 82, 62), 0.42 * step(0.42, 0.12, near) * step(1.05, 0.95, band))
    row = np.interp((2.7, 3.7, 4.8, 5.9, 7.2), SPOKES, STRIP_ALONG)
    near = np.min(np.abs(along[..., None] - row), axis=-1)
    horn = mix(horn, (92, 82, 62), 0.42 * np.maximum(step(0.42, 0.12, near) * step(0.97, 1.03, band), step(0.10, 0.03, np.abs(band - 1.0))))
    hide = mix(skin(along, wide, m.shape, 63, (138, 127, 112)), SKIN, 0.45 * noise(along / 3, wide / 2, 64))
    hide = hide * (1 - 0.34 * step(0.6, 0.0, np.abs(band - 1.0)))[..., None]  # the pocket the legs and the neck come out of
    colour = mix(horn, hide, bare * step(0.88, 1.0, band))
    return mix(colour, (104, 90, 66), 0.55 * step(0.09, 0.03, np.abs(band - 2.0)))


def paint_plastron(attrs, male):
    """Cream, with brown stains of the water it lives in."""
    z, x = attrs[..., 0], attrs[..., 1]
    half = np.abs(x)
    cloud = 0.6 * noise(z / 6, x / 6, 71) + 0.4 * noise(z / 2.2, x / 2.2, 72)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(188, 172, 132), (208, 194, 154), (222, 210, 174)])
    seam = np.where(z < 16.6, half, 99.0)
    for at, bend in ((-15.6, -1.6), (-10.2, -0.8), (-1.8, 0.8), (7.2, 0.6), (12.6, 1.6)):
        seam = np.minimum(seam, np.abs(z - at + bend * np.minimum(half, 10.0) / 10))
    out = np.interp(z, PLASTRON[:-1, 2], PLASTRON[:-1, 0]) - half
    stain = step(0.48, 0.85, 0.65 * noise(z / 4.5 + 3, x / 4, 73) + 0.35 * step(3.6, 0.0, out) + 0.12 * step(1.8, 0.4, seam))
    colour = mix(colour, (142, 104, 66), 0.50 * stain)
    return mix(colour, (126, 108, 78), 0.40 * step(0.45, 0.12, seam))


def paint_neck(attrs, male):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    below = step(5.4, 7.4, s + 0.8 * noise(p / 2, s / 2, 80))
    colour = mix(skin(p, s, p.shape, 81, (80, 75, 66)), PALE, 0.85 * below)
    # Fine folds round the neck, and rows of small pale warts on them.
    fold = np.abs((p / 0.95 + 0.4 * noise(p / 2, s / 2.4, 83)) % 1.0 - 0.5) * 2
    colour = colour * (1 - 0.14 * step(0.50, 0.95, fold))[..., None]
    wart = step(0.80, 0.90, noise(p / 0.55, s / 0.55, 84)) * step(0.6, 0.3, fold) * (1 - below)
    return mix(colour, (142, 130, 104), 0.35 * wart)


def mottled(a, b, seed):
    """The net of dark on the sides of the head: 0 light, 1 dark."""
    return step(0.36, 0.66, 0.65 * noise(a / 0.42, b / 0.36, seed) + 0.35 * noise(a / 0.95, b / 0.8, seed + 1))


def crown_line(z):
    """How far down the smooth plate on top of the head reaches: behind the eye almost to the middle, ahead of it only the bridge of the snout."""
    return np.interp(z, (-35.6, -33.6, -32.2, -30.0, -28.0, -25.8), (8.35, 8.1, 8.75, 9.15, 8.45, 8.15))


def paint_head(attrs, male):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    dark = mottled(z, s, 91)
    side = mix(skin(z, s, p.shape, 92, (128, 116, 90)), (60, 54, 42), 0.52 * dark)
    # A pale band under the eye, and the pale horny jaw with fine upright lines.
    jaws = step(7.05, 6.65, y + 0.10 * (z + 31)) * step(-29.2, -30.2, z)
    horn = mix(np.full((*p.shape, 3), (158, 148, 118.0)), (128, 118, 92), 0.7 * noise(z / 0.32, y / 2.2, 93))
    colour = mix(side, horn, 0.85 * jaws)
    throat = step(5.75, 5.15, y + 0.4 * noise(z / 0.9, x / 0.9, 98)) * step(-30.0, -29.2, z)
    colour = mix(colour, (186, 175, 150), 0.88 * throat)
    # The smooth plate on the crown, by which the sexes are told apart.
    top = step(-0.22, 0.22, y - crown_line(z) + 0.35 * (noise(z / 0.7, s / 0.7, 95) - 0.5)) * step(-25.45, -25.85, z + 0.25 * noise(s / 0.8, 3, 96))
    cloud = 0.6 * noise(z / 2.0, x / 1.6, 97) + 0.4 * noise(z / 0.7, x / 0.7, 99)
    if male:
        plate = ramp(cloud, [0.2, 0.5, 0.8], [(112, 74, 50), (140, 98, 62), (168, 130, 82)])
    else:
        plate = ramp(cloud, [0.2, 0.5, 0.8], [(82, 77, 60), (98, 92, 71), (114, 107, 82)])
    colour = mix(colour, plate, 0.95 * top)
    colour = colour * (1 - 0.16 * step(0.30, 0.08, np.abs(y - crown_line(z))) * step(-31.6, -30.2, z))[..., None]
    # Behind the plate the skin of the neck begins at once.
    colour = mix(colour, (80, 75, 66), 0.85 * step(-25.85, -25.45, z) * (1 - throat))
    # The tube is grey, flesh-coloured at its end.
    colour = mix(colour, (108, 98, 82), 0.55 * step(-33.4, -34.2, z) * (1 - 0.6 * top))
    colour = mix(colour, (166, 128, 104), 0.55 * step(-34.8, -35.2, z))
    # The line of the closed mouth, rising a little at its corner.
    mouth = np.interp(z, (-33.2, -31.6, -29.7), (6.20, 6.02, 5.90))
    return mix(colour, (44, 38, 30), 0.65 * step(0.20, 0.05, y - mouth) * step(-29.4, -29.8, z) * step(-33.6, -33.3, z))


def paint_snout(attrs, male):
    x, y = attrs[..., 0], attrs[..., 1]
    colour = skin(x, y, x.shape, 141, (158, 124, 102))
    return mix(colour, (18, 15, 13), step(0.27, 0.19, np.hypot(x - 0.29, (y - 8.04) * 0.9)))


def paint_jaw(attrs, male):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    colour = mix(skin(p, s, p.shape, 101, (138, 128, 101)), (186, 175, 150), step(0.9, 1.7, s))
    colour = mix(colour, (104, 95, 74), 0.30 * mottled(z, s, 102) * step(1.6, 0.9, s))
    return mix(colour, (44, 38, 30), 0.60 * step(0.20, 0.06, s))  # the line of the closed mouth


def paint_eye(attrs, male):
    """A large dark eye with a thin golden ring round the iris."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.38, 0.46, 0.60, 0.72, 0.84, 0.96], [(12, 11, 10), (48, 37, 20), (92, 72, 36), (174, 146, 78), (112, 92, 52), (42, 36, 27)])
    return np.where(((np.abs(a - 0.24) < 0.13) & (np.abs(b - 0.30) < 0.13))[..., None], (226, 226, 218), colour)


def paint_lid(attrs, male):
    turn, foot, up = (attrs[..., i] for i in range(3))
    colour = mix(np.full((*turn.shape, 3), (136, 126, 102.0)), (92, 84, 66), step(0.15, 0.80, foot))
    return mix(colour, (34, 30, 24), 0.55 * step(0.22, 0.04, foot))


def scales(a, b, size, seed):
    """Rounded scales in staggered rows: 0 in the middle of a scale, 1 at the skin between them."""
    row = np.floor(b / size)
    column = a / (size * 1.25) + 0.5 * (row % 2) + 0.25 * (cell_random(row, 0, seed) - 0.5)
    return np.hypot((column % 1.0 - 0.5) * 1.8, (b / size) % 1.0 - 0.5) / 0.9


def paint_leg(attrs, male, part):
    a, b, up, station, back = (attrs[..., i] for i in range(5))
    seed = 131 if part == "front" else 151
    foot = step(2.3, 4.2, station)
    colour = mix(skin(a, b, a.shape, seed, (112, 104, 92)), (78, 73, 64), foot * (0.55 + 0.45 * step(-0.6, 0.3, up)))
    colour = mix(colour, (158, 146, 126), 0.55 * step(-0.2, -0.8, up) * (1 - 0.55 * foot))
    # Scales on the lower leg, low in contrast, and folds at the joints.
    colour = colour * (1 - 0.12 * step(0.55, 0.95, scales(a, b, 1.05, seed)) * step(2.6, 3.4, station) * step(-0.7, 0.0, up))[..., None]
    fold = np.abs((a / 1.15) % 1.0 - 0.5) * 2
    return colour * (1 - 0.10 * step(0.6, 0.95, fold) * step(2.8, 2.0, station))[..., None]


def paint_claws(attrs, male, claws):
    """Toes joined by a broad web up to their claws, which are short and dark."""
    across, ahead = attrs[..., 0], attrs[..., 1]
    aside = np.abs((across * claws) % 1.0 - 0.5) * 2  # 0 on the toe, 1 in the middle of the web
    colour = mix(np.full((*across.shape, 3), (88, 82, 71.0)), (68, 63, 54), step(0.35, 0.70, aside))
    colour = colour * (1 - 0.12 * step(0.55, 0.95, np.abs((ahead * 5) % 1.0 - 0.5) * 2) * (aside < 0.45))[..., None]
    colour = mix(colour, (124, 114, 94), 0.40 * step(0.66, 0.82, ahead) * (aside >= 0.42))  # the paler fringe of the web
    colour = mix(colour, ramp(ahead, [0.74, 0.88, 1.0], [(58, 51, 42), (76, 66, 52), (104, 92, 72)]), step(0.74, 0.80, ahead) * (aside < 0.42))
    reach = np.where(aside < 0.42 - 0.18 * step(0.82, 0.98, ahead), 1.0, 0.86 - 0.08 * step(0.4, 1.0, aside))
    return colour, ahead < reach + 1e-6


def paint_tail(attrs, male):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    return mix(skin(p, s, p.shape, 121, (82, 77, 68)), PALE, 0.65 * step(2.4, 4.4, s))


PAINTERS = {"shell": paint_shell, "bridge": paint_bridge, "plastron": paint_plastron, "neck": paint_neck, "head": paint_head, "snout": paint_snout, "jaw": paint_jaw,
            "eye": paint_eye, "lid": paint_lid, "tail": paint_tail,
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


def planted(leg, target, lift=0.0, body=np.eye(3), shift=(0, 0, 0), yaw=0.0, low=6.0):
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


CRAWL_SPEED = 7.5       # cm in a second
CRAWL_TIME = 1.5
STANCE = 0.64           # share of the time a foot is on the ground
STEP = {"front": (16.6, -20.6), "hind": (17.7, 15.6)}  # the middle of a foot's way: x, z
KNEE = {"front": 4.5, "hind": 3.0}  # how high the elbow and the knee may rise, to stay below the rim


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water with all legs spread, which scull slowly to hold the place.
    idle = animkit.Clip(4.0, 48)
    idle.track("body", "position", lambda phase: (0, 0.11 * sine(phase, 1), 0))
    idle.rotate("body", lambda phase: (-4 + 1.0 * sine(phase, 1, 60), 0, 1.0 * sine(phase, 1, 20)))
    idle.rotate("neck", lambda phase: (-2 + 1.5 * sine(phase, 1, 90), 4 * sine(phase, 1, 30), 0))
    idle.rotate("head", lambda phase: (3 + 1.5 * sine(phase, 1, 150), 5 * sine(phase, 1, 70), 0))
    idle.rotate("tail", lambda phase: (5 + 2 * sine(phase, 1, 100), 4 * sine(phase, 1, 160), 0))
    for side, late in (("right", 0), ("left", 180)):
        def front(phase, l=late):
            scull = sine(phase, 2, l)
            return swung(FRONT, 0 + 8 * scull, 3, -6 + 14 * sine(phase, 2, l + 25), 20 + 3 * sine(phase, 1, l), 30 - 14 * sine(phase, 2, l + 90))

        def hind(phase, l=late + 180):
            scull = sine(phase, 2, l)
            return trailing(-16 + 6 * scull, -14, -34 + 10 * sine(phase, 2, l + 25), 3 * sine(phase, 1, l), 30 - 12 * scull)
        move_leg(idle, "front", side, front), move_leg(idle, "hind", side, hind)
    clips["idle"] = idle

    # Paddling: a front leg and the opposite hind leg push back together with the sole turned against the water, and come forward
    # again with the foot drawn through it flat. The way forward is a little faster. The hind feet, the larger paddles, swing the
    # wider and stretch far behind the shell. The shell stays steady.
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
                return swung(FRONT, -2 + 20 * strength * reach, -2 - 3 * push, -2 + 36 * strength * late, 20 - 8 * push, 28 + 30 * push)

            def hind(phase, b=begin + 0.5):
                reach, push = stroke(phase, b)
                late, _ = stroke(phase, b + 0.06)
                return trailing(-14 + 17 * strength * reach, -18 - 2 * push, -40 + 25 * strength * late, 2 - 5 * push, 38 - 25 * late)
            move_leg(clip, "front", side, front), move_leg(clip, "hind", side, hind)
        clip.track("body", "position", lambda phase: (0, 0.03 * strength * sine(phase, 2), 0))
        clip.rotate("body", lambda phase: (0.5 * sine(phase, 2, 40), 1.2 * strength * sine(phase, 1, 100), 1.2 * strength * sine(phase, 1, 30)))
        # Stretched ahead: the neck is held in line with the shell, and steadies the head against the rolling body.
        clip.hold("neck", "position", (0, 0, -0.18))
        clip.rotate("neck", lambda phase: (4 - 0.3 * sine(phase, 2, 40), -0.8 * strength * sine(phase, 1, 100), 0))
        clip.rotate("head", lambda phase: (-1 - 0.2 * sine(phase, 2, 40), -0.4 * strength * sine(phase, 1, 100), -1.0 * strength * sine(phase, 1, 30)))
        clip.rotate("tail", lambda phase: (6, 5 * strength * sine(phase, 1, 170), 0))
        return clip
    clips["swim"] = paddle(1.6, 32, 1.0)
    clips["dart"] = paddle(0.7, 28, 1.2)

    # Walking, on land and on the bottom: a front foot and the opposite hind foot are on the ground together, and for a moment all
    # four are. On the ground a foot goes back exactly as fast as the animal goes ahead. On land these legs hardly carry the
    # shell: it comes free of the ground only with each push, and the head hangs low.
    crawl = animkit.Clip(CRAWL_TIME, 36)
    stride = CRAWL_SPEED * STANCE * CRAWL_TIME

    def body_turn(phase):
        return -1.0 + 0.9 * sine(phase, 2, 60), 3.0 * sine(phase, 1, 90 - 180 * STANCE), 1.4 * sine(phase, 1, 40)

    def body_shift(phase):
        return np.array([0, -0.28 + 0.30 * sine(phase, 2, 20), 0])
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
                way, lift = 0.5 * np.cos(np.pi * swing), (1.2 if part == "front" else 0.8) * np.sin(np.pi * swing)
            rx, ry, rz = body_turn(phase)
            x, z = STEP[part]
            return planted(leg, (x, z + stride * way), lift, matrix_of(rx, ry * sign, rz * sign), body_shift(phase), low=KNEE[part])
        return at_phase
    for side, begin in (("right", 0.0), ("left", 0.5)):
        move_leg(crawl, "front", side, walking("front", side, begin))
        move_leg(crawl, "hind", side, walking("hind", side, (begin + 0.5) % 1.0))
    crawl.rotate("neck", lambda phase: (9 + 1.5 * sine(phase, 2, 120), -2.6 * sine(phase, 1, 90 - 180 * STANCE), 0))
    crawl.rotate("head", lambda phase: (-3 + 1.0 * sine(phase, 2, 160), -0.6 * sine(phase, 1, 90 - 180 * STANCE), -1.4 * sine(phase, 1, 40)))
    crawl.rotate("tail", lambda phase: (2, 4 * sine(phase, 1, 100), 0))
    clips["crawl"] = crawl

    # Lying on the bottom, as it does all day, or stranded on land: the plastron on the ground, the legs lying loosely spread, the
    # neck drawn in by a third and a little to the side.
    rest = animkit.Clip(6.0, 24)

    def breath(phase):
        return 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    sunk = np.array([0, -1.2, 0])
    rest.hold("body", "position", sunk * CM)
    rest.hold("neck", "position", (0, 0, 0.42))
    rest.rotate("neck", lambda phase: (2 - 0.8 * breath(phase), 6 + 1.5 * sine(phase, 1, 40), 0))
    rest.rotate("head", lambda phase: (1 + 0.8 * breath(phase), -4 + 3 * sine(phase, 1, 80), 0))
    rest.hold("tail", "rotation", (-3, 6, 0))
    lying = {"front": planted(FRONT, (17.6, -20.6), shift=sunk, yaw=-12, low=3.2), "hind": planted(HIND, (18.0, 18.4), shift=sunk, yaw=-40, low=2.4)}
    for side in ("right", "left"):
        for part in LEGS:
            move_leg(rest, part, side, lambda phase, p=part: lying[p])
    clips["rest"] = rest

    # Biting, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (24, 0, 0))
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
