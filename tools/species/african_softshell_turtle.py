"""African softshell turtle (Trionyx triunguis): model, texture and animations.

    python tools/species/african_softshell_turtle.py            writes the three asset files
    python tools/species/african_softshell_turtle.py --layout   writes a texture that shows the layout instead

A grown animal with a carapace 56 cm long at real size, 16 units to the block, so 8.96 units; head, neck, limbs and tail
come on top. The middle of the carapace is x = 0, z = 0. It stands on its feet at y = 0 with the belly 2.2 cm above the ground.

All numbers here are centimetres; `put` turns them into units. The shell is leather over a bony disc: its corners lie on closed
lines round the animal, crossed by fourteen spokes on each side, and its height falls in one smooth curve from the disc to a
broad thin flap, whose edge is lifted by the shoulders and the thighs beneath it. Proportions from photos: shell 0.81 as
broad as long, broadest behind the middle, the whole body 0.25 as high; head from the snout to the back of the jaw 0.27 of the
shell; the eye two fifths of the way from the tip of the snout to the back of the jaw.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "african_softshell_turtle"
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
# Shell. Every list has one entry per spoke, 0 in the middle of the front, 14 in the middle of the back.

EDGE = np.array([(0, 10.8, -28.0), (4.8, 10.6, -27.5), (9.4, 10.0, -25.8), (13.6, 9.1, -22.7), (17.1, 8.0, -18.3), (19.8, 6.7, -12.9), (21.7, 5.7, -6.4),
                 (22.6, 5.2, 0.4), (22.6, 5.0, 7.0), (21.5, 5.2, 13.2), (19.2, 5.8, 18.6), (15.6, 5.9, 23.0), (10.8, 5.4, 26.1), (5.5, 5.0, 27.6), (0, 5.1, 28.0)])
MIDLINE = ((-28.0, -24.5, -20.0, -14.0, -7.0, 0.0, 7.0, 13.0, 17.5, 21.0, 24.5, 28.0),
           (10.8, 12.8, 14.6, 15.9, 16.4, 16.2, 15.4, 13.8, 11.2, 8.3, 6.2, 5.1))
VAULT = ((0, 0.18, 0.36, 0.52, 0.66, 0.78, 0.88, 1.0), (1.0, 0.985, 0.925, 0.80, 0.55, 0.26, 0.10, 0.0))  # height over the width
SHARES = (0.30, 0.52, 0.72, 0.86, 1.0)  # how far out the closed lines lie


def height(x, z):
    out = np.interp(z, EDGE[1:-1, 2], EDGE[1:-1, 0])
    rim = np.interp(z, EDGE[:, 2], EDGE[:, 1])
    return rim + (np.interp(z, *MIDLINE) - rim) * np.interp(np.abs(x) / out, *VAULT)


def carapace_lines():
    """The closed lines from the ridge outwards, each 15 points of the right side."""
    lines = [np.array([(0, height(0, z), z) for z in EDGE[:, 2] * 0.30])]
    for share in SHARES[:-1]:
        lines.append(np.array([(x * share, height(x * share, z * share), z * share) for x, _, z in EDGE]))
    return lines + [EDGE.copy()]


def spread(lines):
    """Lays closed lines out flat, spoke by spoke, so that slopes get as many texels as level places: centimetres along
    the animal and across it."""
    first = lines[0]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(first, axis=0), axis=1))])
    middle = np.argmin(np.abs(first[:, 2]))
    flat = [np.stack([along - along[middle] + first[middle, 2], np.zeros(len(first))], axis=1)]
    for before, line in zip(lines, lines[1:]):
        way = line - before
        plan = np.stack([way[:, 2], way[:, 0]], axis=1)
        length = np.linalg.norm(plan, axis=1, keepdims=True)
        flat.append(flat[-1] + np.where(length > 1e-6, plan / np.maximum(length, 1e-6), 0) * np.linalg.norm(way, axis=1, keepdims=True))
    return flat


SHELL = carapace_lines()
SHELL_FLAT = spread(SHELL)
SHELL_DENSITY = 4.0
SHELL_ORIGIN = np.array([121.0, 107.0])  # texel of the middle of the shell; the right side is below it
FAR_SPOKES = (0, 2, 4, 6, 8, 10, 12, 14)


def add_carapace(mesh, far=False):
    bands, spokes = (((0, 2), (2, 4), (4, 5)), FAR_SPOKES) if far else (pairs(range(6)), range(15))
    for a, b in bands:
        for k, m in pairs(spokes):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(SHELL[i][j], side) for i, j in corners],
                    [SHELL_ORIGIN + np.array([SHELL_FLAT[i][j][0], side * SHELL_FLAT[i][j][1]]) * SHELL_DENSITY for i, j in corners],
                    inside=(0, -20, 0), island="shell", mirrored=far,
                    attrs=[(SHELL[i][j][2], side * SHELL[i][j][0], (0, *SHARES)[i], j) for i, j in corners])


# ---------------------------------------------------------------------------------------------
# Underside: the thin flap from below, the wall of the body, and the belly. Both halves show the same texels.

BELLY = np.array([(0, 3.1, -24.2), (3.9, 2.95, -23.9), (7.3, 2.7, -22.2), (10.0, 2.4, -18.8), (11.9, 2.25, -14.6), (13.2, 2.2, -9.6), (14.0, 2.2, -4.2), (14.2, 2.2, 1.2),
                  (13.9, 2.2, 6.2), (12.7, 2.2, 11.0), (10.6, 2.25, 14.8), (8.0, 2.4, 17.8), (5.2, 2.6, 19.5), (2.6, 2.75, 20.3), (0, 2.8, 20.6)])
UNDER_SHARES = np.interp(range(15), [0, 4, 7, 11, 14], [0.95, 0.89, 0.82, 0.82, 0.84])
UNDER = np.array([(x * share, y + 0.25, z * share) for (x, y, z), share in zip(EDGE, UNDER_SHARES)])
BELLY_LINE = np.array([(0, 2.2, z) for z in BELLY[:, 2] * 0.72])
UNDERSIDE = [BELLY_LINE, BELLY, UNDER, EDGE]
UNDER_FLAT = spread(UNDERSIDE)
UNDER_CORNER, UNDER_DENSITY = (353, 184), 2.9


def add_belly(mesh, far=False):
    bands, spokes = (((0, 1), (1, 3)), FAR_SPOKES) if far else (pairs(range(4)), range(15))
    for a, b in bands:
        for k, m in pairs(spokes):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                put(mesh, [flipped(UNDERSIDE[i][j], side) for i, j in corners],
                    [(UNDER_CORNER[0] + UNDER_FLAT[i][j][0] * UNDER_DENSITY, UNDER_CORNER[1] + UNDER_FLAT[i][j][1] * UNDER_DENSITY) for i, j in corners],
                    inside=(0, 60, 0), island="belly", mirrored=far or side == -1, attrs=[(*UNDER_FLAT[i][j], UNDERSIDE[i][j][1], i, j) for i, j in corners])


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


#            z     middle  width  height
SLEEVE = [(-22.0, 6.85, 5.9, 4.7), (-27.4, 6.65, 5.5, 4.2), (-29.8, 6.9, 4.7, 4.05), (-28.6, 6.9, 3.5, 3.1)]
NECK = [(-17.0, 6.7, 4.0, 3.6), (-28.0, 6.95, 4.25, 3.75), (-33.5, 7.75, 4.0, 3.75)]
TAIL = [(17.5, 4.0, 3.3, 1.5), (25.0, 3.75, 2.5, 1.35), (31.5, 2.9, 0.5, 0.45)]
# From the middle of the crown over its edge and the cheek to the edge of the upper lip; behind the corner of the
# mouth on to the throat. x, y.
HEAD = [(-37.2, [(0, 11.7), (2.2, 11.05), (3.5, 8.7), (2.8, 6.2), (1.4, 5.3), (0, 5.15)]),
        (-41.0, [(0, 12.5), (2.35, 11.9), (3.95, 9.1), (3.35, 6.4), (1.7, 5.3), (0, 5.1)]),
        (-44.2, [(0, 12.4), (1.95, 11.95), (3.25, 9.5), (2.85, 7.3), (1.5, 6.0), (0, 5.8)]),
        (-46.8, [(0, 11.95), (1.50, 11.6), (2.45, 9.75), (2.25, 7.6)]),
        (-49.3, [(0, 10.95), (1.05, 10.6), (1.65, 9.5), (1.55, 7.85)]),
        (-51.2, [(0, 10.35), (0.62, 10.1), (0.95, 9.3), (0.80, 8.15)])]
JAW = [(-43.9, [(2.76, 7.60), (1.5, 6.05), (0, 5.85)]),
       (-46.8, [(2.16, 7.90), (1.15, 6.45), (0, 6.3)]),
       (-49.3, [(1.46, 8.15), (0.85, 6.95), (0, 6.8)]),
       (-50.95, [(0.70, 8.40), (0.40, 7.45), (0, 7.35)])]
SNOUT = [(-50.4, 9.55, 0.80, 0.86), (-52.2, 9.62, 0.66, 0.68), (-53.7, 9.85, 0.74, 0.74)]
MOUTH, LIP, FRONT_RING = 2, 3, 5  # the ring at the corner of the mouth, the point of a ring that is the edge of the upper lip, and the foremost ring
NECK_PIVOT, HEAD_PIVOT, JAW_PIVOT, TAIL_PIVOT = (0, 6.8, -26.5), (0, 8.5, -37.6), (0, 7.5, -44.0), (0, 4.4, 20.0)
MOUTH_PATCH = (232, 218, 16, 12)

rings_of = lambda table: [[(x, y, z) for x, y in row] for z, row in table]
HALF = (0, 36, 72, 108, 144, 180)
SLEEVE_TUBE = Tube(round_rings(SLEEVE, HALF), 4.2, (462, 178), 2)
# The neck ends in the shape of the head, just behind the broadest place of the jaw.
NECK_END = [(0, 12.25, -39.4), (2.36, 11.65, -39.4), (3.88, 8.95, -39.4), (3.22, 6.25, -39.4), (1.66, 5.2, -39.4), (0, 5.02, -39.4)]
NECK_TUBE = Tube([*round_rings(NECK, HALF), NECK_END], 5.0, (358, 2), 2)
HEAD_TUBE = Tube(rings_of(HEAD), 7.0, (254, 2), 2)
JAW_TUBE = Tube(rings_of(JAW), 7.0, (72, 218), 0)
SNOUT_TUBE = Tube(round_rings(SNOUT, (0, 60, 120, 180)), 7.0, (128, 218), 1)
TAIL_TUBE = Tube(round_rings(TAIL, (0, 60, 120, 180)), 4.4, (4, 218), 1)


def inside_mouth(place):
    x, y, w, h = MOUTH_PATCH
    return [(x + 2 + u * (w - 4), y + 2 + v * (h - 4)) for u, v in place]


NOSE_CORNER = (156, 218)


def add_head(mesh, far=False):
    tube = HEAD_TUBE
    if far:
        tube.add(mesh, "head", ((0, MOUTH),), ((0, 1), (1, LIP), (LIP, 5)), far=True)
        tube.add(mesh, "head", ((MOUTH, FRONT_RING),), ((0, 1), (1, LIP)), far=True)
        SNOUT_TUBE.add(mesh, "snout", ((0, 2),), ((0, 1), (1, 3)), far=True)
        return
    tube.add(mesh, "head", pairs(range(MOUTH + 1)), pairs(range(6)))
    tube.add(mesh, "head", pairs(range(MOUTH, FRONT_RING + 1)), pairs(range(LIP + 1)))
    for i, j in pairs(range(MOUTH, FRONT_RING + 1)):
        a, b = tube.rings[i][LIP], tube.rings[j][LIP]
        put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], inside_mouth([(0, 0.1), (0, 0.3), (1, 0.3), (1, 0.1)]), outward=(0, -1, 0), island="mouth", mirrored=True)
    ring = tube.rings[MOUTH] * (0.9, 1, 1) + (0, 0, 0.1)
    put(mesh, [ring[3], ring[4], flipped(ring[4], -1), flipped(ring[3], -1)], inside_mouth([(0, 0.5), (0.3, 1), (0.7, 1), (1, 0.5)]), outward=(0, 0, -1), island="mouth", mirrored=True)
    front = tube.rings[FRONT_RING]
    for side in (1, -1):
        put(mesh, [front[0], *(flipped(front[k], side) for k in (1, 2, 3))], [tube.uv(FRONT_RING, k) for k in range(4)], outward=(0, 0, -1), island="head", mirrored=True)
    put(mesh, [front[0], front[3], flipped(front[3], -1)], [tube.uv(FRONT_RING, 0), tube.uv(FRONT_RING, 3), tube.uv(FRONT_RING, 3) - (0.6, 0)], outward=(0, 0, -1), island="head", mirrored=True)
    SNOUT_TUBE.add(mesh, "snout", pairs(range(3)), pairs(range(4)))
    tip = SNOUT_TUBE.rings[-1]
    for side in (1, -1):
        put(mesh, [flipped(tip[k], side) for k in range(4)], [(NOSE_CORNER[0] + 1 + p[0] / 0.64 * 6, NOSE_CORNER[1] + 1 + (10.59 - p[1]) / 1.48 * 10) for p in tip],
            outward=(0, 0, -1), island="nose", mirrored=side == -1, attrs=[(p[0], p[1] - 9.85) for p in tip])


def add_jaw(mesh, far=False):
    tube = JAW_TUBE
    tube.add(mesh, "jaw", ((0, 3),) if far else pairs(range(4)), ((0, 2),) if far else ((0, 1), (1, 2)), far=far)
    if far:
        return
    for i, j in pairs(range(4)):
        a, b = tube.rings[i][0], tube.rings[j][0]
        put(mesh, [a, b, flipped(b, -1), flipped(a, -1)], inside_mouth([(0, 0.7), (0, 0.95), (1, 0.95), (1, 0.7)]), outward=(0, 1, 0), island="mouth", mirrored=True)
    tip = tube.rings[-1]  # takes its colour from a plain piece of the chin, between the dots
    put(mesh, [tip[0], tip[1], flipped(tip[1], -1), flipped(tip[0], -1)], [(119, 222), (119, 226), (121, 226), (121, 222)],
        outward=(0, 0, -1), island="jaw", mirrored=True)


# The small eye sits high on the head, looks aside, up and a little ahead, and lies in a low wall of lids.
EYE_CENTRE, EYE_NORMAL, EYE_RADIUS = np.array([1.98, 11.12, -46.9]), unit((0.80, 0.52, -0.30)), 0.72
EYE_CORNER, LID_CORNER = (168, 218), (184, 218)


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1]) - EYE_NORMAL * np.dot(EYE_NORMAL, (0, 0, -1)))
    up = np.cross(EYE_NORMAL, ahead)
    up = up if up[1] > 0 else -up
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + 0.90 * np.sin(t) * up for t in turns]
    uv = lambda i: (EYE_CORNER[0] + 6 - np.cos(turns[i]) * 5.4, EYE_CORNER[1] + 6 - np.sin(turns[i]) * 5.4)
    more = dict(outward=flipped(EYE_NORMAL, side), island="eye", mirrored=far or side == -1)
    for picks in ((0, 3, 4, 7),) if far else ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        put(mesh, [flipped(EYE_CENTRE + EYE_RADIUS * (1.0 if not far else 1.05) * wheel[i] + 0.12 * EYE_NORMAL, side) for i in picks], [uv(i) for i in picks],
            attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], **more)
    if far:
        return
    rim = [EYE_CENTRE + 0.18 * EYE_NORMAL + EYE_RADIUS * w for w in wheel]
    foot = [EYE_CENTRE - 0.75 * EYE_NORMAL + 1.75 * EYE_RADIUS * w for w in wheel]
    for i in range(8):
        j = (i + 1) % 8
        corners = ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))
        put(mesh, [flipped(p, side) for p in (rim[i], rim[j], foot[j], foot[i])], [(LID_CORNER[0] + 1 + 3 * a, LID_CORNER[1] + 1 + 6 * b) for a, b in corners],
            inside=flipped(EYE_CENTRE - 1.6 * EYE_NORMAL, side), island="lid", mirrored=side == -1, attrs=[(a, b, wheel[a % 8] @ up) for a, b in corners])


# ---------------------------------------------------------------------------------------------
# Legs: five-sided rings with a flat sole, along the upper leg, the lower leg and the paddle of the foot; in front of its toes the
# free edge of the web, a sheet whose outline is cut from the texture, and claws on the three inner toes.

TURNS = (-126, 162, 90, 18, -54, -126)


class Leg:
    """Each station: middle, half width, half thickness, and the direction in which the back of the leg looks. The
    first three belong to the upper leg, whose end is the ball of the elbow inside the lower leg. `heading` is where the toes point."""

    def __init__(self, island, stations, joint, elbow, heading, reach, corner, web_corner):
        self.island = island
        self.stations = [(np.asarray(c, float), w, t, np.asarray(d, float)) for c, w, t, d in stations]
        self.joint, self.elbow, self.heading = np.asarray(joint, float), np.asarray(elbow, float), unit(heading)
        self.reach, self.corner, self.web_corner = reach, corner, web_corner
        middles = np.array([s[0] for s in self.stations])
        self.rings = []
        for i, (c, w, t, dorsal) in enumerate(self.stations):
            way = unit(middles[min(i + 1, len(middles) - 1)] - middles[max(i - 1, 0)]) if i > 3 else unit(middles[1] - middles[0])
            back = unit(dorsal - way * (dorsal @ way))
            across = np.cross(way, back)
            self.rings.append(np.array([c + w * np.cos(a) * across + t * np.sin(a) * back for a in np.radians(TURNS)]))
        steps = np.linalg.norm(np.diff(middles, axis=0), axis=1)
        steps[2] = 1.4  # a gap in the layout between the two pieces
        self.along = np.concatenate([[0], np.cumsum(steps)])
        self.round = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]) for r in self.rings]
        self.girth = max(r[-1] for r in self.round)
        toes, w = self.stations[-1][0], self.stations[-1][1]
        self.across = across = np.cross(self.heading, UP)
        level = lambda p, y: np.array([p[0], y, p[2]])
        # The web, across from the inner to the outer side: its root inside the foot, and its edge, swept back on the outer side.
        self.web = [(level(toes + a * w * across - 0.6 * self.heading, 0.42), level(toes + b * w * across + r * reach * self.heading, 0.05))
                    for a, b, r in ((-0.96, -1.06, 0.80), (0.0, 0.05, 1.0), (0.96, 1.30, 0.55))]
        self.claws = [(toes + a * w * across - 0.3 * self.heading, toes + b * w * across + r * self.heading) for a, b, r in ((-0.78, -0.88, 3.8), (-0.36, -0.40, 4.7), (0.08, 0.10, 4.8))]
        # What touches the ground.
        ball = self.stations[-2][0] * (1, 0, 1)
        self.contact = (ball + toes * (1, 0, 1)) / 2
        self.sole = np.array([p + aside * across for p in (ball - 0.8 * self.heading, toes * (1, 0, 1), toes * (1, 0, 1) + reach * self.heading) for aside in (-2.4, 2.4)])

    def uv(self, i, k):
        arc = self.round[i][k] - (self.round[i][2] + self.round[i][3]) / 2 + self.girth / 2
        return self.corner[0] + self.along[i] * LEG_DENSITY, self.corner[1] + arc * LEG_DENSITY

    def add(self, mesh, side, stations, far=False):
        sectors = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)) if not far else ((0, 2), (2, 3), (3, 5))
        for i, j in pairs(stations):
            middle = (self.rings[i].mean(axis=0) + self.rings[j].mean(axis=0)) / 2
            for a, b in sectors:
                corners = [(i, a), (j, a), (j, b), (i, b)]
                put(mesh, [flipped(self.rings[r][k], side) for r, k in corners], [self.uv(r, k) for r, k in corners], inside=flipped(middle, side),
                    island=self.island, mirrored=far or side == -1,
                    attrs=[(self.along[r], (self.uv(r, k)[1] - self.corner[1]) / LEG_DENSITY, np.sin(np.radians(TURNS[k])), r) for r, k in corners])

    def add_web(self, mesh, side, far=False):
        x, y = self.web_corner
        for i, j in ((0, 2),) if far else ((0, 1), (1, 2)):
            corners = [(i, 0), (j, 0), (j, 1), (i, 1)]
            put(mesh, [flipped(self.web[a][b], side) for a, b in corners], [(x + 0.5 + a * 21, y + 15 - b * 14) for a, b in corners], outward=(0, 1, 0),
                island=self.island + "_web", mirrored=far or side == -1, attrs=[(a / 2, b) for a, b in corners])
        if far:
            return
        for root, tip in self.claws:  # a toe, low and dark within the web, that ends in its claw
            foot = [root * (1, 0, 1) + k * 0.62 * self.across + (0, 0.95 if k == 0 else 0.15, 0) for k in (-1, 0, 1)]
            tip = tip * (1, 0, 1) + (0, 0.05, 0)
            for a, b in ((0, 1), (1, 2)):
                put(mesh, [flipped(p, side) for p in (foot[a], foot[b], tip)], [(CLAW_CORNER[0] + 1, CLAW_CORNER[1] + 1 + 3 * a), (CLAW_CORNER[0] + 1, CLAW_CORNER[1] + 1 + 3 * b), (CLAW_CORNER[0] + 15, CLAW_CORNER[1] + 4)],
                    inside=flipped(root * (1, 0, 1) + self.heading - (0, 1, 0), side), island="claw", mirrored=True)


LEG_DENSITY, CLAW_CORNER = 4.1, (214, 218)
FRONT = Leg("front", [((8.0, 5.9, -15.0), 4.2, 3.2, UP), ((16.6, 4.9, -21.6), 3.9, 2.6, UP), ((18.5, 4.7, -23.1), 2.7, 1.7, UP),
                      ((15.9, 5.0, -21.1), 3.2, 2.2, UP), ((19.2, 4.3, -24.2), 3.9, 2.5, (0.5, 0.7, -0.5)), ((20.9, 2.2, -27.4), 3.9, 1.9, (0.35, 0.75, -0.55)),
                      ((22.2, 1.15, -30.4), 4.9, 1.15, UP), ((23.6, 0.60, -33.6), 5.4, 0.60, UP)],
            (8.0, 5.8, -15.0), (17.2, 4.8, -22.0), (0.44, 0, -0.90), 3.4, (253, 88), (168, 236))
HIND = Leg("hind", [((7.0, 4.2, 14.0), 3.6, 1.9, UP), ((14.2, 3.6, 16.8), 3.5, 1.9, UP), ((16.2, 3.4, 17.6), 2.4, 1.2, UP),
                    ((13.6, 3.6, 16.6), 2.9, 1.6, UP), ((17.6, 3.2, 18.4), 3.6, 1.9, (0.35, 0.9, 0.1)), ((20.6, 1.9, 19.6), 3.8, 1.6, (0.45, 0.85, 0.1)),
                    ((23.8, 1.0, 20.2), 4.8, 1.0, UP), ((27.0, 0.55, 20.2), 5.5, 0.55, UP)],
           (7.0, 4.1, 14.0), (14.8, 3.5, 17.0), (0.98, 0, -0.12), 3.4, (384, 67), (214, 236))
LEGS = {"front": FRONT, "hind": HIND}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    pivot = lambda p: tuple(np.asarray(p, float) * CM)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", pivot((0, 7.0, 0)))
    neck = model.bone("neck", "body", pivot(NECK_PIVOT))
    head = model.bone("head", "neck", pivot(HEAD_PIVOT))
    jaw = model.bone("jaw", "head", pivot(JAW_PIVOT))
    tail = model.bone("tail", "body", pivot(TAIL_PIVOT))
    far = model.far
    for name in ("body", "neck", "head", "jaw", "tail"):
        far[name] = Mesh()
    add_carapace(body), add_belly(body), add_carapace(far["body"], True), add_belly(far["body"], True)
    SLEEVE_TUBE.add(body, "sleeve", pairs(range(4)), pairs(range(6)))
    NECK_TUBE.add(neck, "neck", ((0, 1), (1, 2), (2, 3)), pairs(range(6)))
    NECK_TUBE.add(far["neck"], "neck", ((0, 3),), ((0, 1), (1, 3), (3, 5)), far=True)
    add_head(head), add_head(far["head"], True), add_jaw(jaw), add_jaw(far["jaw"], True)
    TAIL_TUBE.add(tail, "tail", pairs(range(3)), pairs(range(4)))
    TAIL_TUBE.add(far["tail"], "tail", ((0, 2),), ((0, 2),), far=True)
    for side in (1, -1):
        add_eye(head, side), add_eye(far["head"], side, True)
    for name, side in (("right", 1), ("left", -1)):
        for part, leg in LEGS.items():
            upper = model.bone(f"{part}_leg_{name}", "body", pivot(flipped(leg.joint, side)))
            lower = model.bone(f"{part}_foot_{name}", f"{part}_leg_{name}", pivot(flipped(leg.elbow, side)))
            leg.add(upper, side, range(3)), leg.add(lower, side, range(3, 8)), leg.add_web(lower, side)
            for bone, stations in ((f"{part}_leg_{name}", (0, 1)), (f"{part}_foot_{name}", (3, 5, 7))):
                far[bone] = Mesh()
                leg.add(far[bone], side, stations, far=True)
            leg.add_web(far[f"{part}_foot_{name}"], side, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Texels are 1.4 mm on the head and 2.5 mm on the shell and limbs.

DARK, OLIVE, SPOT, CREAM = (44, 42, 34), (74, 70, 54), (222, 210, 164), (218, 208, 178)


def spots(a, b, spacing, radius, seed, keep=1.0, soft=0.07, stretch=1.0):
    """Round spots in staggered rows, no two in reach of each other: 0..1. `radius` and `keep` may differ from place to place."""
    a = a / stretch
    row = np.floor(b / (spacing * 0.87))
    best = np.zeros(np.shape(a))
    for down in (-1, 0, 1):
        r = row + down
        shift = 0.5 * (r % 2)
        column = np.floor(a / spacing - shift)
        for aside in (-1, 0, 1):
            c = column + aside
            x = (c + shift + 0.5 + 0.50 * (cell_random(c, r, seed) - 0.5)) * spacing
            y = (r + 0.5 + 0.50 * (cell_random(c, r, seed + 1) - 0.5)) * spacing * 0.87
            size = radius * (0.55 + 0.85 * cell_random(c, r, seed + 2) ** 1.3)
            here = step(size + soft, size - soft, np.hypot(a - x, b - y)) * (cell_random(c, r, seed + 3) < keep)
            best = np.maximum(best, here)
    return best


def skin(a, b, shape, seed, base=DARK):
    """Dark skin with a soft mottle."""
    cloud = 0.6 * noise(a / 1.9, b / 1.9, seed) + 0.4 * noise(a / 0.7, b / 0.7, seed + 7)
    return np.full((*shape, 3), np.array(base, float)) * (0.86 + 0.30 * cloud)[..., None]


def folds(a, b, spacing, seed):
    """Fine wrinkles across `a`: 0..1, 1 in the bottom of a fold."""
    wave = a / spacing + 0.9 * noise(a / 3.0, b / 2.6, seed) + 0.35 * noise(a / 1.1, b / 0.9, seed + 1)
    return step(0.30, 0.48, np.abs(wave % 1.0 - 0.5)) * step(0.15, 0.55, noise(a / 1.7 + 5, b / 2.2, seed + 2))


def paint_shell(attrs):
    z, x, share, spoke = (attrs[..., i] for i in range(4))
    cloud = 0.5 * noise(z / 7 + 9, x / 7 + 9, 3) + 0.32 * noise(z / 2.8, x / 2.8, 4) + 0.18 * noise(z / 1.0, x / 1.0, 5)
    colour = ramp(cloud, [0.25, 0.5, 0.75], [(54, 50, 39), (71, 65, 50), (90, 81, 61)])
    # The bony disc shows through the leather: a little darker, with a soft border, behind which the flap is browner and paler.
    wobble = share + 0.07 * (noise(z / 6, x / 6, 6) - 0.5)
    colour = mix(colour, (46, 45, 39), 0.44 * step(0.80, 0.58, wobble))
    colour = mix(colour, (40, 37, 30), 0.34 * step(0.09, 0.0, np.abs(wobble - 0.76)))
    colour = mix(colour, (94, 84, 62), 0.42 * step(0.80, 0.98, wobble))
    # Low ridges run lengthwise over the disc, with dimples between them.
    ridge = 0.5 + 0.5 * np.sin(x / 0.62 + 2.4 * noise(z / 8, x / 5, 8) + 1.2 * noise(z / 2.5, x / 2.5, 9))
    colour = colour * (1 + 0.10 * (ridge - 0.5) * step(0.75, 0.5, share))[..., None]
    pits = spots(z, x, 1.25, 0.24, 14, 0.7, 0.14) * step(0.80, 0.62, share)
    colour = colour * (1 - 0.17 * pits)[..., None]
    flecks = spots(z + 0.7, x + 0.4, 1.9, 0.20, 15, 0.45, 0.12) * step(0.84, 0.70, share)
    colour = mix(colour, (120, 110, 84), 0.30 * flecks)
    # Creases of the flap run out to its edge, most of them at the back.
    ray = spoke * 3.6 * np.where(x < 0, -1, 1) + 1.4 * noise(z / 4, x / 4, 11)
    crease = step(0.16, 0.05, np.abs(ray % 1.0 - 0.5)) * step(0.80, 0.88, share + 0.12 * (cell_random(np.floor(ray), 1, 12) - 0.5)) * step(6, 10, spoke)
    colour = mix(colour, (46, 42, 33), 0.42 * crease)
    # What is left of the spots of the young: small, faint, only towards the edge.
    faint = spots(z, x, 1.5, 0.26, 13, 0.55, 0.16)
    colour = mix(colour, (156, 142, 102), 0.34 * faint * step(0.62, 0.92, share))
    return mix(colour, (158, 142, 102), 0.55 * step(0.972, 0.992, share))


def paint_belly(attrs):
    """Whitish cream; the wall of the body goes over into the dark skin of the shoulders, and the flap is greyish towards its edge."""
    p, q, y, band, spoke = (attrs[..., i] for i in range(5))
    cloud = 0.6 * noise(p / 5, q / 5, 21) + 0.4 * noise(p / 1.8, q / 1.8, 22)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(204, 190, 158), (219, 208, 179), (229, 220, 195)])
    colour = mix(colour, (208, 178, 158), 0.35 * step(0.55, 0.8, noise(p / 7 + 3, q / 7, 23)))  # blood shines through here and there
    # Seams of the bones below, hardly to be seen.
    colour = mix(colour, (176, 160, 130), 0.35 * step(0.35, 0.1, np.abs(np.abs(p + 2) - 7 - 0.12 * q)) * step(1.1, 0.9, band))
    front = np.maximum(step(7.0, 4.4, spoke), 0.8 * step(8.6, 10.4, spoke))
    wall = step(1.02, 1.25, band) * step(2.6, 2.0, band) * step(2.4 + 0.8 * (1 - front), 4.6 + 1.0 * (1 - front), y)
    colour = mix(colour, skin(p, q, p.shape, 24, (70, 66, 51)), wall * (0.42 + 0.55 * front))
    colour = mix(colour, SPOT, 0.7 * spots(p, q, 1.7, 0.36, 25, 0.8, 0.14) * wall * step(5.6, 3.0, spoke))
    return mix(colour, (146, 134, 106), 0.60 * step(2.55, 3.0, band))


def paint_neck(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    near = step(-31.0, -38.0, z)
    low = mix(step(4.6, 8.5, s)[..., None], step(8.4, 6.4, y)[..., None], near)[..., 0]
    colour = mix(skin(p, s, p.shape, 31), (128, 118, 90), (0.62 - 0.07 * near) * low)
    colour = mix(colour, (26, 25, 21), 0.50 * folds(p, s, 1.15, 32) * (1 - 0.5 * low) * (1 - near))
    # The dots of the head run on over the joint, and get smaller and fewer towards the shell.
    along = HEAD[0][0] - z
    size = 0.17 + 0.08 * low + near * (0.08 * step(1.5, 4.0, s) + 0.01 * low)
    dots = spots(along + 0.2, s + 0.02, 0.86, size, 52, 0.72 + 0.14 * near + 0.14 * low, 0.09)
    return mix(colour, mix(np.full((*p.shape, 3), np.array(SPOT, float)), (232, 224, 190), low * near), (0.72 + 0.18 * near) * dots)


def paint_sleeve(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    low = step(5.5, 10.0, s)
    colour = mix(skin(p, s, p.shape, 41), (170, 158, 126), 0.70 * low)
    colour = mix(colour, (26, 25, 21), 0.55 * folds(p, s, 1.25, 42) * (1 - 0.5 * low))
    return mix(colour, SPOT, 0.62 * spots(p, s, 1.25, 0.27, 44, 0.62, 0.12))


def paint_head(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    low = step(8.4, 6.4, y)
    colour = mix(skin(p, s, p.shape, 51), (128, 118, 90), 0.55 * low)
    # Two folds run from the eye down to the corner of the mouth.
    for shift in (0.0, 1.0):
        fold = np.abs((z + 46.3 - shift) - 0.55 * (10.2 - y))
        colour = mix(colour, (24, 23, 19), 0.55 * step(0.22, 0.05, fold) * step(10.6, 10.0, y) * step(7.4, 8.2, y))
    # The mark of the species: pale round dots, small on the crown, larger and denser on the cheeks and the throat.
    size = 0.17 + 0.08 * step(1.5, 4.0, s) + 0.09 * low
    colour = mix(colour, mix(np.full((*p.shape, 3), np.array(SPOT, float)), (232, 224, 190), low), 0.90 * spots(p + 0.2, s + 0.02, 0.86, size, 52, 0.86 + 0.14 * low, 0.075))
    # The fleshy lip hangs over the jaw: a pale mottled edge.
    edge = np.interp(-z, [-HEAD[k][0] for k in range(MOUTH, 6)], [HEAD[k][1][LIP][1] for k in range(MOUTH, 6)])
    lip = step(0.55, 0.25, y - edge) * (z < -44.3)
    colour = mix(colour, (168, 156, 120), 0.45 * lip)
    return mix(colour, (22, 20, 17), 0.75 * step(0.16, 0.04, y - edge) * (z < -44.1))


def paint_snout(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    colour = skin(p, s, p.shape, 61)
    colour = mix(colour, SPOT, 0.85 * spots(p + 0.1, s + 0.1, 0.66, 0.15, 62, 0.9, 0.075))
    return mix(colour, (30, 28, 24), 0.7 * step(-53.35, -53.6, z))


def paint_nose(attrs):
    x, y = attrs[..., 0], attrs[..., 1]
    colour = np.full((*x.shape, 3), (88, 80, 62.0))
    return np.where((np.hypot((x - 0.31) / 0.21, y / 0.30) < 1)[..., None], (14, 13, 12), colour)


def paint_jaw(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    colour = mix(skin(p, s, p.shape, 71), (128, 118, 90), 0.55)
    colour = mix(colour, (232, 224, 190), 0.90 * spots(p, s + 0.1, 0.92, 0.33, 72, 0.95, 0.08))
    colour = mix(colour, (176, 164, 130), 0.45 * step(0.95, 0.70, s) * step(-50.6, -50.0, z))
    return mix(colour, (22, 20, 17), 0.80 * step(0.52, 0.36, s))  # the line of the closed mouth


def paint_eye(attrs):
    """Pale yellow with a small round pupil, in a dark ring with pale dots."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, turn = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(radius, [0.26, 0.34, 0.42, 0.62, 0.72], [(12, 12, 11), (44, 38, 26), (232, 214, 142), (204, 180, 108), (40, 36, 27)])
    colour = mix(colour, SPOT, 0.55 * step(0.74, 0.80, radius) * (np.sin(4 * turn) > 0.55))
    return np.where(((np.abs(a - 0.20) < 0.10) & (np.abs(b - 0.24) < 0.10))[..., None], (240, 240, 230), colour)


def paint_lid(attrs):
    turn, foot, up = (attrs[..., i] for i in range(3))
    colour = mix(np.full((*turn.shape, 3), (82, 77, 60.0)), DARK, foot)
    return mix(colour, SPOT, 0.60 * (np.abs(turn % 1.0 - 0.5) < 0.2) * step(0.28, 0.12, np.abs(foot - 0.58)) * (turn.astype(int) % 2 == 0))


def paint_leg(attrs, seed):
    a, b, up, station = (attrs[..., i] for i in range(4))
    under = step(0.1, -0.75, up)
    colour = skin(a, b, a.shape, seed, (54, 51, 40))
    foot = step(5.0, 6.2, station)
    colour = mix(colour, CREAM, 0.72 * under * (1 - 0.45 * foot))
    colour = mix(colour, (28, 26, 21), 0.45 * folds(a, b, 1.5, seed + 1) * (1 - foot) * (1 - 0.6 * under))
    colour = mix(colour, SPOT, (0.60 - 0.12 * foot) * spots(a, b, 1.55, 0.30 + 0.14 * under, seed + 3, 0.72, 0.13))
    # The toes show in the paddle as low rays.
    return mix(colour, (96, 88, 66), 0.30 * foot * step(0.2, 0.7, up))


def paint_web(attrs, seed):
    """Free edge of the web, scalloped between five toes, which are a little lighter than it."""
    across, ahead = attrs[..., 0], attrs[..., 1]
    toe = across * 4.4 + 0.30
    aside = np.abs(toe - np.round(toe)) * 2
    colour = mix(skin(across * 9, ahead * 3, across.shape, seed, (52, 48, 37)), (80, 74, 56), 0.60 * step(0.55, 0.2, aside))
    colour = mix(colour, (116, 88, 56), 0.30 * step(0.45, 0.9, aside) * step(0.3, 0.7, ahead))
    colour = mix(colour, SPOT, 0.45 * spots(across * 9, ahead * 3, 1.5, 0.30, seed + 3, 0.6, 0.13))
    return colour, ahead < 0.98 - 0.22 * aside ** 1.5


def paint_tail(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    low = step(2.0, 4.2, s)
    colour = mix(skin(p, s, p.shape, 121, (58, 54, 42)), CREAM, 0.7 * low)
    return mix(colour, SPOT, 0.45 * spots(p, s, 1.4, 0.28, 122, 0.7, 0.13))


PAINTERS = {"shell": paint_shell, "belly": paint_belly, "sleeve": paint_sleeve, "neck": paint_neck, "head": paint_head, "snout": paint_snout, "nose": paint_nose, "jaw": paint_jaw,
            "eye": paint_eye, "lid": paint_lid, "tail": paint_tail, "front": lambda m: paint_leg(m, 81), "hind": lambda m: paint_leg(m, 91),
            "front_web": lambda m: paint_web(m, 101), "hind_web": lambda m: paint_web(m, 111)}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y, w, h = MOUTH_PATCH
    colour[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), [0, 0.5, 1], [(196, 158, 142), (112, 74, 66), (212, 176, 156)])[:, None]
    side = step(4.5, 2.5, np.minimum(np.arange(w), np.arange(w)[::-1]))[None, :]  # dark along the lips
    colour[y:y + h, x:x + w] = mix(colour[y:y + h, x:x + w], (48, 38, 32), np.repeat(side, h, axis=0))
    alpha[y:y + h, x:x + w] = True
    x, y = CLAW_CORNER
    colour[y:y + 9, x:x + 17] = ramp(np.linspace(0, 1, 17), [0, 0.42, 0.50, 0.60, 1], [(58, 54, 42), (70, 65, 49), (150, 138, 102), (188, 176, 138), (210, 200, 166)])[None]
    alpha[y:y + 9, x:x + 17] = True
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


def check_layout(model, talk=False):
    faces, problems = model.faces(), []
    for name in sorted({f.island for f in faces}):
        uvs = np.concatenate([np.asarray(f.uvs) for f in faces if f.island == name])
        if talk:
            print(name, np.round(uvs.min(axis=0), 1), np.round(uvs.max(axis=0), 1))
        if uvs.min() < 0 or uvs[:, 0].max() > WIDTH or uvs[:, 1].max() > HEIGHT:
            problems.append(f"{name} leaves the texture: {uvs.min(axis=0)} to {uvs.max(axis=0)}")
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    if count.max() > 1:
        problems.append(f"{int((count > 1).sum())} texels are claimed by two parts, at {np.argwhere(count > 1)[::40, ::-1].tolist()}")
    if problems:
        raise ValueError("; ".join(problems))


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


def planted(leg, target, lift=0.0, body=np.eye(3), shift=(0, 0, 0), yaw=0.0, low=40.0):
    """Puts the foot on a place of the ground (x, z), `lift` above it, while the body is turned and shifted; the sole tilts as little as the
    length of the leg allows, or as it takes to keep the elbow below `low`. Returns the matrices seen from the body."""
    centre = np.array([0, 7.0, 0])
    joint = centre + body @ (leg.joint - centre) + shift
    length = np.linalg.norm(leg.elbow - leg.joint)
    bend = 0.4 if leg is FRONT else -0.4  # an elbow points backwards, a knee forwards

    def place(turn):
        size = np.linalg.norm(turn)
        lower = about(turn, np.degrees(size)) if size > 1e-9 else np.eye(3)
        lower = lower @ about(UP, yaw)
        sole = (leg.sole - leg.contact) @ lower.T
        elbow = np.array([target[0], lift - sole[:, 1].min(), target[1]]) + lower @ (leg.elbow - leg.contact)
        return lower, elbow

    def missed(turn):
        lower, elbow = place(turn)
        return np.array([max(0.0, 0.6 - lower[1, 1]) * 20, 0.55 * turn[0], 0.25 * turn[1], 5 * max(0.0, -turn[1] * np.sign(bend)), 0.55 * turn[2], 10 * (np.linalg.norm(elbow - joint) - length), max(0.0, elbow[1] - low) * 2])
    # Which end of the sole touches the ground depends on the turn, so begin with the heel up, flat and with the toes up.
    across, best = np.cross(leg.heading, -UP), None
    for start, aside in ((0.35, bend), (0.02, bend), (-0.35, bend), (0.1, 2 * bend)):
        turn, damping = start * across + aside * UP, 1e-3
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
    if abs(np.linalg.norm(elbow - joint) - length) > 0.12:
        raise ValueError(f"the {leg.island} leg does not reach {target}: {np.linalg.norm(elbow - joint):.2f} instead of {length:.2f}")
    upper = turning(body @ (leg.elbow - leg.joint), elbow - joint) @ body
    return body.T @ upper, body.T @ lower


CRAWL_SPEED = 0.36 * 56  # cm in a second
STANCE = 0.64           # share of the time a foot is on the ground
STEP = {"front": (20.5, -27.3), "hind": (23.2, 17.0)}  # the middle of a foot's way: x, z
CRAWL_TIME = 0.9
LOW = {"front": 3.9, "hind": 4.2}  # the elbows stay below the flap of the shell


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water with all legs spread. In the middle of the clip it sculls a little.
    idle = animkit.Clip(6.0, 60)
    calm = lambda phase: 0.35 + 0.65 * np.sin(np.pi * phase) ** 2
    idle.track("body", "position", lambda phase: (0, 0.16 * sine(phase, 1), 0))
    idle.rotate("body", lambda phase: (-3 + 1.0 * sine(phase, 1, 60), 0, 1.2 * sine(phase, 1, 20)))
    idle.rotate("neck", lambda phase: (-3 + 2 * sine(phase, 1, 90), 5 * sine(phase, 1, 30), 0))
    idle.rotate("head", lambda phase: (3 + 2 * sine(phase, 1, 150), 6 * sine(phase, 1, 70), 0))
    idle.rotate("tail", lambda phase: (6 + 2 * sine(phase, 1, 100), 5 * sine(phase, 1, 160), 0))
    for side, late in (("right", 0), ("left", 180)):
        def front(phase, l=late):
            stroke = sine(phase, 3, l) * calm(phase)
            return swung(FRONT, 2 + 8 * stroke, -3, -6 + 14 * stroke, 26 + 3 * sine(phase, 1, l), 20 - 16 * calm(phase) * sine(phase, 3, l + 90))

        def hind(phase, l=late + 180):
            stroke = sine(phase, 3, l) * calm(phase)
            return trailing(-14 + 7 * stroke, -9, -26 + 9 * stroke, 6 + 3 * sine(phase, 1, l), 30 - 12 * stroke)
        move_leg(idle, "front", side, front), move_leg(idle, "hind", side, hind)
    clips["idle"] = idle

    # Strong strokes of the paddles, mainly of the front ones: a front leg and the opposite hind leg push back together with the
    # sole turned against the water, and come forward again with the foot drawn through it flat. The way forward is a little faster.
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
                late, _ = stroke(phase, b + 0.07)
                return swung(FRONT, -4 + 20 * strength * reach, -4 - 4 * push, -12 + 44 * strength * late, 24 - 12 * push, 24 + 34 * push)

            def hind(phase, b=begin + 0.5):
                reach, push = stroke(phase, b)
                late, _ = stroke(phase, b + 0.07)
                return trailing(-18 + 13 * strength * reach, -12 - 2 * push, -34 + 18 * strength * late, 2 - 5 * push, 26 - 14 * late)
            move_leg(clip, "front", side, front), move_leg(clip, "hind", side, hind)
        clip.track("body", "position", lambda phase: (0, 0.05 * strength * sine(phase, 2), 0))
        clip.rotate("body", lambda phase: (0.6 * sine(phase, 2, 40), 1.6 * strength * sine(phase, 1, 100), 2.2 * strength * sine(phase, 1, 30)))
        # The neck is stretched ahead, in line with the shell, and steadies the head against the rolling body.
        clip.track("neck", "position", lambda phase: (0, 0, -0.35))
        clip.rotate("neck", lambda phase: (5 - 0.4 * sine(phase, 2, 40), -1.0 * strength * sine(phase, 1, 100), 0))
        clip.rotate("head", lambda phase: (-3 - 0.3 * sine(phase, 2, 40), -0.6 * strength * sine(phase, 1, 100), -1.8 * strength * sine(phase, 1, 30)))
        clip.rotate("tail", lambda phase: (5, 6 * strength * sine(phase, 1, 170), 0))
        return clip
    clips["swim"] = paddle(1.5, 24, 1.0)
    clips["dart"] = paddle(0.7, 24, 1.2)

    # A heavy walk, on land and on the bottom: a front foot and the opposite hind foot are on the ground together, and for a moment
    # all four are. On the ground a foot goes back exactly as fast as the animal goes ahead.
    crawl = animkit.Clip(CRAWL_TIME, 32)
    stride = CRAWL_SPEED * STANCE * CRAWL_TIME

    def body_turn(phase):
        return -0.8 + 0.7 * sine(phase, 2, 60), 4.0 * sine(phase, 1, 90 - 180 * STANCE), 2.2 * sine(phase, 1, 40)

    def body_shift(phase):
        return np.array([0, 0.5 + 0.35 * sine(phase, 2, 20), 0])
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
                way, lift = 0.5 * np.cos(np.pi * swing), 2.8 * np.sin(np.pi * swing)
            rx, ry, rz = body_turn(phase)
            x, z = STEP[part]
            return planted(leg, (x, z + stride * way), lift, matrix_of(rx, ry * sign, rz * sign), body_shift(phase), low=LOW[part])
        return at_phase
    for side, begin in (("right", 0.0), ("left", 0.5)):
        move_leg(crawl, "front", side, walking("front", side, begin))
        move_leg(crawl, "hind", side, walking("hind", side, (begin + 0.5) % 1.0))
    crawl.rotate("neck", lambda phase: (-5 + 1.0 * sine(phase, 2, 120), -3.0 * sine(phase, 1, 90 - 180 * STANCE), 0))
    crawl.rotate("head", lambda phase: (5 + 1.0 * sine(phase, 2, 160), -1.0 * sine(phase, 1, 90 - 180 * STANCE), -2.0 * sine(phase, 1, 40)))
    crawl.rotate("tail", lambda phase: (2, 5 * sine(phase, 1, 100), 0))
    clips["crawl"] = crawl

    # Lying on the ground: belly and chin on it, the neck drawn in half way, the legs spread flat.
    rest = animkit.Clip(6.0, 24)
    breath = lambda phase: 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    sunk = np.array([0, -2.2, 0])
    rest.hold("body", "position", sunk * CM)
    rest.track("neck", "position", lambda phase: (0, 0.0, (7.5 - 0.25 * breath(phase)) * CM))
    rest.rotate("neck", lambda phase: (6 - 0.5 * breath(phase), 1.0 * sine(phase, 1, 40), 0))
    rest.rotate("head", lambda phase: (-4 - 0.6 * breath(phase), 1.5 * sine(phase, 1, 80), 0))
    rest.hold("tail", "rotation", (-4, 6, 0))
    lying = {"front": planted(FRONT, (24.5, -28.0), shift=sunk, yaw=-14, low=2.8), "hind": planted(HIND, (23.8, 22.0), shift=sunk, yaw=-14, low=1.9)}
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    turtle = build()
    print(f"{len(turtle.faces())} faces, {turtle.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", turtle.json(bounds=(1.6, 0.8, 0.2)))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(turtle) if args.layout else paint(turtle)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    check_layout(turtle, args.layout)
