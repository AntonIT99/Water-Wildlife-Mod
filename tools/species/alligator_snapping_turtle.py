"""Alligator snapping turtle (Macrochelys temminckii): model, texture and animations.

    python tools/species/alligator_snapping_turtle.py            writes the three asset files
    python tools/species/alligator_snapping_turtle.py --layout   writes a texture that shows the layout instead

An adult with a carapace of 50 cm at real size, 16 units to the block, so 8.0 units along the middle from the front to the
notch between the last scutes; head, neck and tail come on top. The middle of the carapace is x = 0, z = 0. It stands on its feet
at y = 0 with the plastron 2.5 cm above the ground.

All numbers here are centimetres; `put` turns them into units. Every vertebral and every costal scute is a pyramid of
its own: its keel rises from the front seam to a point that leans over the seam behind. So the points of the shell lie on lines
from front to back: the middle keel, the valley beside it, the side keel, the slope, the seam of the marginals, and the rim.
Proportions from photos: shell 0.8 as broad as long, broadest behind the middle; head a third of the shell long, 0.32 broad;
tail 0.8 of the shell long.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "alligator_snapping_turtle"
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
    """Adds a face given in centimetres. Its place on the texture is counted from any origin; `pack` finds room for each island."""
    if inside is not None:
        inside = np.asarray(inside, float) * CM
    mesh.add([np.asarray(p, float) * CM for p in points], uvs, inside=inside, **more)


# ---------------------------------------------------------------------------------------------
# Carapace, right half: x, y, z.

# The middle keel: where the keel of each vertebral begins, and its point.
MIDDLE = np.array([(0, 17.8, -20.8), (0, 19.2, -13.3), (0, 20.0, -4.3), (0, 19.7, 4.8), (0, 18.0, 12.9), (0, 14.2, 20.2)])
MIDDLE_TIPS = np.array([(0, 20.7, -12.5), (0, 21.8, -3.4), (0, 21.9, 5.8), (0, 20.6, 14.1), (0, 16.7, 21.5)])
VALLEY = np.array([(4.0, 16.8, -20.6), (4.6, 17.7, -13.0), (5.3, 17.5, -9.0), (4.7, 17.8, -4.0), (5.4, 17.9, 0.5), (4.7, 17.6, 5.0), (5.2, 17.0, 9.0),
                   (4.3, 15.8, 13.2), (4.5, 14.5, 16.8), (3.4, 13.0, 20.2)])
SIDE = np.array([(8.0, 16.3, -20.4), (9.2, 17.7, -9.3), (9.8, 18.1, 0.2), (9.6, 17.2, 8.7), (8.3, 14.2, 16.5)])
SIDE_TIPS = np.array([(9.8, 19.0, -8.6), (10.6, 19.8, 1.2), (10.4, 19.2, 9.9), (9.0, 16.8, 17.7)])
# By spokes from the middle of the front (0) to that of the back (12); the slope only has those from 2 to 10.
SLOPE = np.array([(9.3, 15.4, -20.6), (11.4, 15.5, -15.0), (12.6, 15.4, -9.9), (13.3, 15.4, -4.1), (13.9, 15.2, 0.1), (13.8, 14.8, 5.0), (13.2, 14.1, 8.4),
                  (12.2, 13.2, 12.8), (11.0, 12.6, 15.6)])
SEAM = np.array([(0, 16.4, -22.7), (5.4, 16.0, -22.7), (9.8, 14.6, -21.4), (12.4, 12.6, -16.4), (14.2, 11.7, -10.4), (15.3, 11.2, -4.1), (15.8, 11.0, 1.3), (15.8, 11.0, 6.4),
                 (15.0, 11.1, 11.2), (12.9, 11.2, 15.3), (9.6, 11.3, 18.7), (5.2, 11.6, 21.0), (0, 11.9, 21.8)])
RIM = np.array([(0, 14.9, -25.0), (6.2, 14.6, -25.6), (10.9, 13.4, -24.4), (14.8, 11.3, -18.6), (17.2, 10.0, -11.6), (18.8, 9.2, -4.6), (19.7, 8.9, 1.4), (19.9, 9.0, 7.0),
                (18.8, 9.3, 12.6), (16.2, 9.7, 17.6), (12.2, 10.1, 21.7), (6.6, 10.4, 24.3), (0, 10.6, 25.0)])
# The points of the marginals: (first spoke, tip).
TEETH = [(1, (9.9, 13.5, -26.9)), (6, (20.7, 8.9, 5.3)), (7, (21.0, 9.2, 11.6)), (8, (19.3, 9.7, 17.3)), (9, (16.0, 10.1, 21.9)), (10, (10.9, 10.5, 25.5)), (11, (4.1, 10.8, 27.2))]
UNDER = {0: (0, 12.0, -20.0), 2: (9.0, 10.8, -19.0), 4: (13.8, 8.3, -10.0), 6: (15.8, 7.4, 1.2), 8: (15.0, 7.8, 10.0), 10: (9.6, 8.8, 17.5), 12: (0, 9.4, 19.5)}
BELLY = {0: (0, 3.5, -16.5), 2: (6.0, 3.3, -14.5), 4: (8.9, 2.7, -8.5), 6: (10.6, 2.5, 0.0), 8: (9.0, 2.6, 8.0), 10: (5.6, 3.1, 14.6), 12: (0, 3.5, 17.0)}

SHELL_DENSITY = 3.8
# Laid out flat, a place lies a little further out than seen from above, as the shell slopes: from above, laid out.
FLAT_X = ((0, 4.8, 9.7, 13.2, 15.6, 19.8, 22.0), (0, 5.2, 10.5, 15.2, 19.6, 24.2, 26.4))
FLAT_Z = ((-27.0, -20.5, 13.0, 27.5), (-29.0, -21.8, 13.0, 29.2))


def shell_uv(point, side):
    return np.array([np.interp(point[2], *FLAT_Z), -side * np.interp(abs(point[0]), *FLAT_X)]) * SHELL_DENSITY


def shell_face(mesh, *points, far=False):
    for side in (1, -1):
        put(mesh, [flipped(p, side) for p in points], [shell_uv(p, side) for p in points], inside=(0, -14.0, 0), island="shell", mirrored=far,
            attrs=[(side * p[0], p[1], p[2]) for p in points])


def back_face(mesh, tip, foot, valley, own=False):
    """The steep back of a pyramid."""
    for side in (1, -1):
        put(mesh, [flipped(p, side) for p in (tip, foot, valley)], [(0, 0), (0, 11), (19, 12)], outward=(0, 0.3, 1), island="back", mirrored=side == -1 or not own,
            attrs=[(1, 0), (0, 0), (0, 1)])


def add_carapace(mesh):
    face = functools.partial(shell_face, mesh)
    v, s, g, h, e = VALLEY, SIDE, SLOPE, SEAM, RIM
    face(MIDDLE[0], MIDDLE_TIPS[0], v[1], v[0])
    for i, a in ((1, 1), (2, 3), (3, 5), (4, 7)):
        face(MIDDLE[i], v[a + 1], v[a]), face(MIDDLE[i], MIDDLE_TIPS[i], v[a + 2], v[a + 1])
    for i, a in ((0, 0), (1, 2), (2, 4), (3, 6)):
        # Within the side keel, and the slope outside it.
        face(s[i], v[a + 1], v[a]), face(s[i], SIDE_TIPS[i], v[a + 2], v[a + 1])
        b = 2 * i
        face(s[i], g[b], g[b + 1]), face(s[i], g[b + 1], g[b + 2], SIDE_TIPS[i])
    for i in range(5):
        back_face(mesh, MIDDLE_TIPS[i], MIDDLE[i + 1], v[(1, 3, 5, 7, 9)[i]], own=i == 1)
    for i in range(4):
        back_face(mesh, SIDE_TIPS[i], s[i + 1], v[(2, 4, 6, 8)[i]])
        back_face(mesh, SIDE_TIPS[i], s[i + 1], g[(2, 4, 6, 8)[i]])
    for k in range(2, 10):
        face(g[k - 2], g[k - 1], h[k + 1], h[k])
    face(MIDDLE[0], v[0], h[1], h[0]), face(v[0], s[0], h[2], h[1]), face(s[0], g[0], h[2])
    face(MIDDLE[5], v[9], h[11], h[12]), face(v[8], s[4], v[9]), face(v[9], s[4], h[10], h[11]), face(s[4], g[8], h[10])
    for k in range(12):
        face(h[k], h[k + 1], e[k + 1], e[k])
    for k, tip in TEETH:
        face(e[k], np.array(tip), e[k + 1])


FAR_RIM = (0, 2, 4, 6, 8, 10, 12)


def add_far_carapace(mesh):
    face = functools.partial(shell_face, mesh, far=True)
    m = (MIDDLE[0], (MIDDLE_TIPS[1] + MIDDLE[2]) / 2, (MIDDLE_TIPS[3] + MIDDLE[4]) / 2, MIDDLE_TIPS[4])
    s = (SIDE[0], SIDE_TIPS[0], (SIDE_TIPS[1] + SIDE[2]) / 2, SIDE_TIPS[2], SIDE_TIPS[3])
    e = RIM
    face(m[0], m[1], s[1], s[0]), face(m[1], s[2], s[1]), face(m[1], m[2], s[3], s[2]), face(m[2], m[3], s[4], s[3])
    for a, b in pairs(range(5)):
        face(s[a], s[b], SEAM[2 * b + 2], SEAM[2 * a + 2])
        face(SEAM[2 * a + 2], SEAM[2 * b + 2], e[2 * b + 2], e[2 * a + 2])
    face(m[0], s[0], e[2], e[0]), face(m[3], s[4], e[10], e[12]), face(s[0], SEAM[2], e[2]), face(s[4], SEAM[10], e[10])
    # The spikes of the outline, as single sheets.
    for foot, tip, end in ((m[0], MIDDLE_TIPS[0], MIDDLE[1]), (MIDDLE[1], MIDDLE_TIPS[1], MIDDLE[2]), (MIDDLE[2], MIDDLE_TIPS[2], MIDDLE[3]), (MIDDLE[3], MIDDLE_TIPS[3], MIDDLE[4])):
        put(mesh, [foot, tip, end], [shell_uv(np.array([x, 0, z]), 1) for x, z in ((0.4, foot[2]), (2.6, foot[2] + 4), (0.4, end[2] - 1.5))], outward=(1, 0, 0), island="shell", mirrored=True)
    for i in (1, 2):
        for side in (1, -1):
            put(mesh, [flipped(p, side) for p in (SIDE[i], SIDE_TIPS[i], SIDE[i + 1])], [shell_uv(p + (x, 0, z), side) for p, x, z in ((SIDE[i], 0.4, 1.0), (SIDE[i], 2.6, 4.0), (SIDE[i + 1], 0.4, -1.5))],
                outward=(side, 0, 0), island="shell", mirrored=True)
    for k, tip in TEETH[2:]:
        face(e[k], np.array(tip), e[k + 1])


RIM_ALONG = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(RIM, axis=0), axis=1))])
UNDER_DENSITY = 3.0


def add_belly(mesh, far=False):
    more = dict(inside=(0, 11.0, 0))
    for side in (1, -1):
        for a, b in pairs(FAR_RIM):
            wide = {k: np.linalg.norm(np.subtract(UNDER[k], RIM[k])) for k in (a, b)}
            deep = {k: wide[k] + np.linalg.norm(np.subtract(BELLY[k], UNDER[k])) for k in (a, b)}
            rim = lambda k: (RIM[k], RIM_ALONG[k], 0.0, 0.0)
            under = lambda k: (UNDER[k], RIM_ALONG[k], wide[k], 1.0)
            belly = lambda k: (BELLY[k], RIM_ALONG[k], deep[k], 2.0)
            faces = [(rim(a), rim(b), belly(b), belly(a))] if far else \
                [(rim(a), rim(a + 1), under(a)), (rim(a + 1), rim(b), under(b), under(a)), (under(a), under(b), belly(b), belly(a))]
            for corners in faces:
                put(mesh, [flipped(c[0], side) for c in corners], [np.array(c[1:3]) * UNDER_DENSITY for c in corners], island="rim", mirrored=far or side == -1,
                    attrs=[(*c[1:], c[0][2]) for c in corners], **more)
    stations = (0, 4, 8, 12) if far else FAR_RIM
    for a, b in pairs(stations):
        points = [p for p in (np.array(BELLY[a]), np.array(BELLY[b]), BELLY[b] * np.array([0, 1, 1]), BELLY[a] * np.array([0, 1, 1]))]
        for side in (1, -1):
            put(mesh, [flipped(p, side) for p in points], [(p[2] * UNDER_DENSITY, p[0] * UNDER_DENSITY) for p in points], outward=(0, -1, 0), island="plastron",
                mirrored=far or side == -1, attrs=[(p[2], p[0]) for p in points])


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
NECK = [(-13.5, 8.8, 5.6, 4.7), (-22.5, 8.5, 6.9, 5.6), (-28.0, 8.6, 6.3, 5.5)]
TAIL = [(17.5, 7.4, 4.6, 3.9), (25.5, 6.3, 3.5, 3.2), (34.5, 4.4, 2.6, 2.4), (44.0, 2.7, 1.7, 1.7), (53.0, 1.5, 0.95, 1.0), (60.0, 0.7, 0.2, 0.25)]
TAIL_SPLIT = 2
# From the middle of the crown over its edge and the temple to the edge of the upper jaw; behind the corner of the
# mouth on to the throat. x, y.
HEAD = [(-26.0, [(0, 14.2), (4.4, 13.7), (7.3, 10.2), (6.9, 6.0), (4.0, 2.9), (0, 2.3)]),
        (-30.2, [(0, 15.0), (5.2, 14.4), (8.1, 10.5), (7.5, 5.7), (4.3, 2.6), (0, 2.0)]),
        (-34.4, [(0, 14.9), (4.9, 14.3), (7.0, 10.4), (6.6, 5.8), (4.0, 2.8), (0, 2.2)]),
        (-38.2, [(0, 14.0), (3.9, 13.8), (5.0, 10.6), (4.8, 7.6)]),
        (-41.6, [(0, 13.2), (2.4, 13.0), (3.1, 10.8), (2.9, 8.9)]),
        (-43.9, [(0, 13.1), (1.6, 12.9), (2.1, 10.9), (1.7, 8.3)])]
SNOUT = [(0, 12.9, -45.4), (1.15, 12.6, -45.3), (1.05, 11.2, -45.2), (0, 7.0, -45.0)]  # the last one is the hook of the beak
MOUTH, LIP = 2, 3  # the ring at the corner of the mouth, and the point of a ring that is the edge of the upper jaw
PALATE = [(0, 7.4, -34.4), (0, 9.4, -38.2), (0, 10.5, -41.6), (0, 10.4, -43.9)]
JAW = [[(6.45, 5.9, -34.3), (4.0, 2.9, -34.3), (0, 2.3, -34.3)],
       [(4.6, 7.9, -38.2), (3.7, 4.0, -38.0), (0, 2.9, -38.0)],
       [(2.7, 9.1, -41.5), (2.1, 5.4, -41.3), (0, 4.3, -41.3)],
       [(0, 11.1, -44.1), (0.9, 7.6, -43.5), (0, 6.4, -43.2)]]
FLOOR = [(0, 4.9, -34.3), (0, 6.3, -38.2), (0, 7.5, -41.5), (0, 11.1, -44.1)]
NECK_PIVOT, HEAD_PIVOT, JAW_PIVOT, TAIL_PIVOT, TAIL_END_PIVOT = (0, 8.4, -19.0), (0, 8.8, -27.0), (0, 5.9, -34.6), (0, 7.0, 19.5), (0, 4.4, 34.5)
LURE_PIVOT = (0, 6.9, -38.3)

HALF = (0, 45, 90, 135, 180)
NECK_TUBE = Tube(round_rings(NECK, HALF), 3.9, 2)
HEAD_TUBE = Tube([[(x, y, z) for x, y in row] for z, row in HEAD] + [SNOUT], 5.2, 2)
JAW_TUBE = Tube(JAW, 5.0, 0)
TAIL_TUBE = Tube(round_rings(TAIL, (0, 60, 120, 180)), 3.9, 1)
INNER_DENSITY = 4.4


def lining(mesh, points, outward, depth, far=False, floor=False, sides=(1, -1)):
    """Skin inside the mouth. `depth` says for each corner how deep in the mouth it lies, 0 at the lips and 1 at the throat."""
    for side in sides:
        put(mesh, [flipped(p, side) for p in points], [(p[2] * INNER_DENSITY, p[0] * INNER_DENSITY) for p in points], outward=outward,
            island="floor" if floor else "palate", mirrored=far or side == -1, attrs=[(p[2], p[0], d) for p, d in zip(points, depth)])


def add_head(mesh, far=False):
    tube = HEAD_TUBE
    rings, last = tube.rings, len(tube.rings) - 1
    if far:
        tube.add(mesh, "head", ((0, MOUTH),), ((0, 1), (1, 2), (2, LIP), (LIP, 5)), far=True)
        tube.add(mesh, "head", ((MOUTH, 4), (4, last)), ((0, 1), (1, LIP)), far=True)
        lining(mesh, [rings[2][LIP], rings[5][LIP], PALATE[3], PALATE[0]], (0, -1, 0), (0.6, 0, 0.3, 1), far=True)
    else:
        tube.add(mesh, "head", ((0, 1), (1, MOUTH)), pairs(range(6)))
        tube.add(mesh, "head", pairs(range(MOUTH, last + 1)), pairs(range(LIP + 1)))
        for i in range(3):
            lining(mesh, [rings[MOUTH + i][LIP], rings[MOUTH + i + 1][LIP], PALATE[i + 1], PALATE[i]], (0, -1, 0), (0.6 if i == 0 else 0, 0, 0.6 - 0.2 * i, 1 - 0.3 * i))
        lining(mesh, [rings[5][LIP], SNOUT[3], PALATE[3]], (0, -1, 0.4), (0, 0, 0.2))
        # The throat, seen behind the tongue.
        back = (0, 0, 0.05)
        lining(mesh, [rings[MOUTH][LIP] + back, np.add(PALATE[0], back), (0, 2.3, -34.3), rings[MOUTH][4] + back], (0, 0, -1), (1, 1, 1, 1))
    for side in (1, -1):
        points = [SNOUT[0], SNOUT[1], SNOUT[2], SNOUT[3]]
        put(mesh, [flipped(p, side) for p in points], [(p[0] * 5.2, -p[1] * 5.2) for p in points], outward=(0, 0, -1), island="nose", mirrored=far or side == -1,
            attrs=[p[:2] for p in points])
    if not far:
        brow = [(4.3, 14.0, -36.6), (5.0, 13.45, -39.4), (2.2, 12.95, -42.3), (3.0, 13.4, -39.4)]
        for side in (1, -1):
            put(mesh, [flipped(p, side) for p in brow], [(0, 0), (15, -3), (31, 3), (16, 7)], outward=(0, 1, 0), island="brow", mirrored=side == -1, attrs=[(0, 0), (1, 0), (0, 0), (0, 1)])


def add_jaw(mesh, far=False):
    tube = JAW_TUBE
    rings = tube.rings
    tube.add(mesh, "jaw", ((0, 2), (2, 3)) if far else pairs(range(4)), ((0, 1), (1, 2)), far=far)
    if far:
        lining(mesh, [rings[0][0], rings[2][0], FLOOR[2], FLOOR[0]], (0, 1, 0), (0.6, 0, 0.3, 1), far=True, floor=True)
        return
    put(mesh, [rings[3][0], rings[3][1], rings[3][2], flipped(rings[3][1], -1)], [tube.uv(3, 0), tube.uv(3, 1), tube.uv(3, 2), tube.uv(3, 1)], outward=(0, 0, -1), island="jaw", mirrored=True)
    for i in range(3):
        lining(mesh, [rings[i][0], rings[i + 1][0], FLOOR[i + 1], FLOOR[i]], (0, 1, 0), (0.6 if i == 0 else 0, 0, 0.5 - 0.25 * i, 1 - 0.3 * i), floor=True)
    foot, crest = [(0, 5.5, -35.6), (2.0, 6.5, -37.6), (0, 7.2, -40.6)], (0, 7.35, -38.2)
    for side in (1, -1):
        for a, b in pairs(foot):
            put(mesh, [flipped(p, side) for p in (a, b, crest)], [(p[2] * INNER_DENSITY, p[0] * INNER_DENSITY) for p in (a, b, crest)], outward=(side * 0.3, 1, 0), island="tongue",
                mirrored=side == -1, attrs=[(p[2], p[0]) for p in (a, b, crest)])


# The worm on the tongue: two prongs from one foot, each bent once. Middle, thickness.
PRONG = [((0.18, 6.8, -38.0), 0.48), ((0.95, 8.25, -38.7), 0.46), ((1.4, 8.8, -40.8), 0.10)]


def add_lure(mesh, far=False):
    if far:
        for side in (1, -1):
            points = [(0, 6.8, -37.9), (1.0, 8.9, -38.5), (1.3, 8.6, -40.9)]
            put(mesh, [flipped(p, side) for p in points], [(0, 2), (8, 2), (16, 2)], outward=(side, 0, 0), island="lure", mirrored=True)
        return
    rings = []
    for (centre, thick), way in zip(PRONG, ((0.5, 1, -0.2), (0.3, 0.6, -1), (0.2, 0.2, -1))):
        across = unit(np.cross(way, (0, 0.3, 1)))
        other = np.cross(unit(way), across)
        rings.append([np.asarray(centre) + thick * (np.cos(t) * across + np.sin(t) * other) for t in np.radians((90, 210, 330))])
    for side in (1, -1):
        for i in range(2):
            middle = (rings[i][0] + rings[i][1] + rings[i][2] + rings[i + 1][0] + rings[i + 1][1] + rings[i + 1][2]) / 6
            for k in range(3):
                corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
                put(mesh, [flipped(rings[r][c % 3], side) for r, c in corners], [(r * 8.0, c * 3.4) for r, c in corners], inside=flipped(middle, side),
                    island="lure", mirrored=side == -1, attrs=corners)


# The eye looks to the side, ahead and a little up, and lies in a wall of lids with a star of fleshy points painted on it.
EYE_NORMAL = unit((0.80, 0.24, -0.50))
EYE_CENTRE, EYE_RADIUS = np.array([3.62, 11.75, -39.9]) + 0.62 * EYE_NORMAL, 0.80


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1]) - EYE_NORMAL * np.dot(EYE_NORMAL, (0, 0, -1)))
    up = np.cross(EYE_NORMAL, ahead)
    up = up if up[1] > 0 else -up
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + np.sin(t) * up for t in turns]
    more = dict(outward=flipped(EYE_NORMAL, side), island="eye", mirrored=side == -1)
    if far:
        # Eye and lids together, from the picture of the lids laid out as a disc.
        reach = 1.9 * EYE_RADIUS
        put(mesh, [flipped(EYE_CENTRE + reach * wheel[i], side) for i in (0, 2, 4, 6)], [LID_UV(turns[i], 1.0) for i in (0, 2, 4, 6)], **{**more, "island": "lid", "mirrored": True})
        return
    for picks in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        put(mesh, [flipped(EYE_CENTRE + EYE_RADIUS * wheel[i], side) for i in picks], [LID_UV(turns[i], EYE_SHARE) for i in picks], attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks],
            **{**more, "island": "lid"})
    rim = [EYE_CENTRE + EYE_RADIUS * w for w in wheel]
    foot = [EYE_CENTRE - 0.75 * EYE_NORMAL + 2.3 * EYE_RADIUS * w for w in wheel]
    for i in range(8):
        j = (i + 1) % 8
        place = lambda k, r: (np.cos(turns[k]) * r, np.sin(turns[k]) * r)
        put(mesh, [flipped(p, side) for p in (rim[i], rim[j], foot[j], foot[i])], [LID_UV(turns[i], EYE_SHARE), LID_UV(turns[j], EYE_SHARE), LID_UV(turns[j], 1), LID_UV(turns[i], 1)],
            inside=flipped(EYE_CENTRE - 1.6 * EYE_NORMAL, side), island="lid", mirrored=side == -1,
            attrs=[place(i, 1), place(j, 1), place(j, 1 / EYE_SHARE), place(i, 1 / EYE_SHARE)])


EYE_SHARE = 0.44  # radius of the eye on the disc that shows it with its lids
LID_UV = lambda turn, share: (-np.cos(turn) * share * 10.5, -np.sin(turn) * share * 10.5)

# Pointed tassels of skin: middle of the root, tip, width of the root.
TASSELS = {"head": [((7.7, 8.0, -28.6), (9.6, 8.6, -27.4), 1.1), ((7.6, 5.9, -29.8), (9.2, 5.0, -28.6), 1.1), ((6.6, 5.4, -32.6), (8.1, 4.1, -32.0), 1.0), ((5.0, 3.3, -29.5), (6.0, 1.6, -28.6), 1.1),
                    ((7.6, 12.0, -28.0), (9.0, 13.0, -26.6), 1.0)],
           "jaw": [((3.7, 4.0, -36.6), (4.5, 2.5, -36.2), 0.9), ((2.8, 4.4, -39.4), (3.4, 2.9, -39.3), 0.8), ((1.3, 3.8, -40.0), (1.5, 2.2, -39.9), 0.8)],
           "neck": [((6.7, 8.6, -24.0), (8.6, 9.3, -22.8), 1.2), ((6.0, 5.6, -24.6), (7.6, 4.4, -23.4), 1.2)]}


def add_tassels(mesh, bone):
    for root, tip, width in TASSELS[bone]:
        half = np.array([0, 0, width / 2])
        for side in (1, -1):
            put(mesh, [flipped(p, side) for p in (np.add(root, half), np.array(tip), np.subtract(root, half))], [(0, 0), (4, 10), (8, 0)], outward=(side, 0.2, 0), island="tassel",
                mirrored=side == -1 or (bone, root) != ("neck", TASSELS["neck"][0][0]), attrs=[(0,), (1,), (0,)])


def tail_middle(z):
    table = np.array(TAIL)
    return np.interp(z, table[:, 0], table[:, 1] + table[:, 3])


def add_tail_bumps(mesh, first, last, own):
    """The crest of the tail: a row of pointed scales."""
    for z in np.arange(first, last, 3.7):
        size = np.interp(z, (20, 56), (1.9, 0.8))
        points = [(0, tail_middle(z - 1.3 * size) - 0.3, z - 1.3 * size), (0, tail_middle(z) + size * 0.62, z + 0.55 * size), (0, tail_middle(z + 0.75 * size) - 0.3, z + 0.75 * size)]
        put(mesh, points, [(0, 9), (12, 0), (14, 9)], outward=(1, 0, 0), island="crest", mirrored=not own, attrs=[(0,), (1,), (0,)])
        own = False


# ---------------------------------------------------------------------------------------------
# Legs: five-sided rings with a flat sole, along the upper leg, the lower leg and the foot.

TURNS = (-126, 162, 90, 18, -54, -126)


class Leg:
    """Each station: middle, half width, half thickness, and the direction in which the back of the leg looks. The
    first two belong to the upper leg; the lower leg begins a little inside it. `heading` is where the toes point."""

    def __init__(self, island, stations, joint, elbow, heading, claws, reach):
        self.island = island
        self.stations = [(np.asarray(c, float), w, t, np.asarray(d, float)) for c, w, t, d in stations]
        self.joint, self.elbow, self.heading = np.asarray(joint, float), np.asarray(elbow, float), unit(heading)
        middles = np.array([s[0] for s in self.stations])
        self.rings = []
        for i, (c, w, t, dorsal) in enumerate(self.stations):
            way = unit(middles[min(i + 1, len(middles) - 1)] - middles[max(i - 1, 0)]) if i > 2 else unit(middles[1] - middles[0])
            back = unit(dorsal - way * (dorsal @ way))
            across = np.cross(way, back)
            self.rings.append(np.array([c + w * np.cos(a) * across + t * np.sin(a) * back for a in np.radians(TURNS)]))
        steps = np.linalg.norm(np.diff(middles, axis=0), axis=1)
        steps[1] = 1.6  # a gap in the layout between the two pieces
        self.along = np.concatenate([[0], np.cumsum(steps)])
        self.round = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]) for r in self.rings]
        toes, w = self.stations[-1][0], self.stations[-1][1]
        across = np.cross(self.heading, UP)
        # Claws: the two corners of the root, the back of the root, the tip.
        self.claws = []
        for turn in np.linspace(-1, 1, claws):
            way = unit(self.heading + 0.42 * turn * across)
            root = toes + turn * (w - 0.55) * across - 0.5 * self.heading + (0, 0.15, 0)
            tip = root + (reach + 0.5) * (1 - 0.12 * abs(turn)) * way
            tip[1] = 0.05
            aside = np.cross(way, UP) * 0.52
            self.claws.append((root - aside - (0, 0.35, 0), root + aside - (0, 0.35, 0), root + 0.55 * way + (0, 0.75, 0), tip))
        # What touches the ground.
        tip = toes + reach * self.heading
        ball = self.stations[-2][0] * (1, 0, 1)
        self.contact = (ball + toes * (1, 0, 1)) / 2
        self.sole = np.array([p + aside * across for p in (ball - 0.7 * self.heading, toes * (1, 0, 1)) for aside in (-2.1, 2.1)] + [tip * (1, 0, 1)])

    def uv(self, i, k):
        return self.along[i] * LEG_DENSITY, (self.round[i][k] - (self.round[i][2] + self.round[i][3]) / 2) * LEG_DENSITY

    def add(self, mesh, side, stations, far=False):
        sectors = ((5, 1), (1, 2), (2, 3), (3, 4), (4, 5)) if not far else ((0, 2), (2, 3), (3, 5)) if stations[0] == 0 else ((5, 1), (1, 3), (3, 4), (4, 5))
        sectors = [(0 if a == 5 else a, b) for a, b in sectors]
        for i, j in pairs(stations):
            middle = (self.rings[i].mean(axis=0) + self.rings[j].mean(axis=0)) / 2
            for a, b in sectors:
                corners = [(i, a), (j, a), (j, b), (i, b)]
                put(mesh, [flipped(self.rings[r][k], side) for r, k in corners], [self.uv(r, k) for r, k in corners], inside=flipped(middle, side),
                    island=self.island, mirrored=far or side == -1,
                    attrs=[(self.along[r], self.uv(r, k)[1] / LEG_DENSITY, np.sin(np.radians(TURNS[k])), r) for r, k in corners])

    def add_toes(self, mesh, side):
        """The front of the foot and the claws."""
        ring, uv = self.rings[-1], [self.uv(len(self.rings) - 1, k) for k in range(5)]
        for picks in ((0, 1, 3, 4), (1, 2, 3)):
            put(mesh, [flipped(ring[k], side) for k in picks], [np.subtract(uv[k], (0.4 + 0.2 * (k % 2), 0)) for k in picks], outward=flipped(self.heading, side), island=self.island, mirrored=True)
        for left, right, back, tip in self.claws:
            for root, away in ((left, right), (right, left)):
                put(mesh, [flipped(p, side) for p in (root, back, tip)], [(0, 7), (0, 0), (15, 5)], inside=flipped((np.asarray(away) + tip) / 2, side), island="claw",
                    mirrored=side == -1 or self is not FRONT or left is not self.claws[0][0] or root is not left, attrs=[(0,), (0,), (1,)])

    def add_scales(self, mesh, side, places):
        """Pointed scales that stand off the edge of the leg: station, corner of the ring, length."""
        for at, corner, length in places:
            i = int(at)
            a, b = (self.rings[i][corner] + (at - i) * (self.rings[i + 1][corner] - self.rings[i][corner]) for _ in (0, 1))
            c = self.stations[i][0] + (at - i) * (self.stations[i + 1][0] - self.stations[i][0])
            way, out = unit(self.rings[i + 1][corner] - self.rings[i][corner]), unit(a - c)
            put(mesh, [flipped(p, side) for p in (a - way * 0.75 - out * 0.2, a + out * length + way * 0.7, b + way * 0.75 - out * 0.2)], [(0, 0), (4, 10), (8, 0)],
                outward=flipped(np.cross(way, out), side), island="tassel", mirrored=True)


LEG_DENSITY = 3.7
FRONT = Leg("front", [((8.0, 8.0, -13.5), 4.3, 4.4, UP), ((14.6, 7.5, -18.2), 3.9, 3.4, UP),
                      ((12.9, 7.6, -17.2), 3.4, 3.1, UP), ((16.4, 6.2, -20.2), 3.9, 3.3, (0.55, 0.65, -0.5)), ((17.3, 3.2, -22.6), 3.4, 2.4, (0.45, 0.60, -0.65)),
                      ((18.2, 1.35, -25.2), 3.6, 1.45, UP), ((19.0, 0.85, -27.6), 4.0, 0.95, UP)],
            (8.0, 8.0, -13.5), (14.4, 7.4, -18.1), (0.42, 0, -0.91), 5, 2.9)
HIND = Leg("hind", [((7.0, 7.6, 13.5), 4.8, 4.4, UP), ((14.0, 7.1, 13.8), 4.2, 3.5, UP),
                    ((12.4, 7.0, 13.7), 3.4, 2.9, UP), ((16.2, 6.0, 15.0), 3.9, 3.3, (0.7, 0.65, -0.1)), ((17.0, 3.0, 17.0), 3.2, 2.3, (0.7, 0.55, 0.2)),
                    ((19.2, 1.3, 17.4), 3.5, 1.4, UP), ((21.6, 0.85, 16.8), 3.9, 0.95, UP)],
           (7.0, 7.6, 13.5), (13.8, 7.0, 13.8), (0.95, 0, -0.30), 4, 2.6)
LEGS = {"front": FRONT, "hind": HIND}
SCALES = {"front": ((2.7, 1, 1.5), (3.5, 1, 1.5), (4.3, 1, 1.3)), "hind": ((3.0, 1, 1.2), (3.9, 1, 1.1))}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    pivot = lambda p: tuple(np.asarray(p, float) * CM)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", pivot(CENTRE))
    neck = model.bone("neck", "body", pivot(NECK_PIVOT))
    head = model.bone("head", "neck", pivot(HEAD_PIVOT))
    jaw = model.bone("jaw", "head", pivot(JAW_PIVOT))
    lure = model.bone("lure", "jaw", pivot(LURE_PIVOT))
    tail = model.bone("tail", "body", pivot(TAIL_PIVOT))
    tail_end = model.bone("tail_end", "tail", pivot(TAIL_END_PIVOT))
    far = model.far
    for name in ("body", "neck", "head", "jaw", "lure", "tail", "tail_end"):
        far[name] = Mesh()
    add_carapace(body), add_belly(body), add_far_carapace(far["body"]), add_belly(far["body"], True)
    NECK_TUBE.add(neck, "neck", pairs(range(3)), pairs(range(5)))
    NECK_TUBE.add(far["neck"], "neck", ((0, 2),), ((0, 2), (2, 4)), far=True)
    add_head(head), add_head(far["head"], True), add_jaw(jaw), add_jaw(far["jaw"], True), add_lure(lure), add_lure(far["lure"], True)
    for name, mesh in (("neck", neck), ("head", head), ("jaw", jaw)):
        add_tassels(mesh, name)
    TAIL_TUBE.add(tail, "tail", pairs(range(TAIL_SPLIT + 1)), pairs(range(4)))
    TAIL_TUBE.add(tail_end, "tail", pairs(range(TAIL_SPLIT, 6)), pairs(range(4)))
    TAIL_TUBE.add(far["tail"], "tail", ((0, 2),), ((0, 1), (1, 3)), far=True)
    TAIL_TUBE.add(far["tail_end"], "tail", ((2, 5),), ((0, 1), (1, 3)), far=True)
    add_tail_bumps(tail, 25.0, 34.0, True), add_tail_bumps(tail_end, 37.0, 53.0, False)
    for side in (1, -1):
        add_eye(head, side), add_eye(far["head"], side, True)
    for name, side in (("right", 1), ("left", -1)):
        for part, leg in LEGS.items():
            upper = model.bone(f"{part}_leg_{name}", "body", pivot(flipped(leg.joint, side)))
            lower = model.bone(f"{part}_foot_{name}", f"{part}_leg_{name}", pivot(flipped(leg.elbow, side)))
            leg.add(upper, side, (0, 1)), leg.add(lower, side, range(2, 7)), leg.add_toes(lower, side), leg.add_scales(lower, side, SCALES[part])
            for bone, stations in ((f"{part}_leg_{name}", (0, 1)), (f"{part}_foot_{name}", (2, 4, 6))):
                far[bone] = Mesh()
                leg.add(far[bone], side, stations, far=True)
    pack(model)
    return model


def pack(model, margin=2):
    """Finds room on the texture for every island by its true outline: the largest first, upright or turned by a quarter, each as far
    up and then as far left as it goes."""
    islands = {}
    for mesh in [bone.mesh for bone in model.bones.values()] + list(model.far.values()):
        for face in mesh.faces:
            islands.setdefault(face.island, []).append(face)
    shapes = {}
    for name, faces in islands.items():
        shapes[name] = []
        for turned in (False, True):
            place = (lambda uv: np.array([-uv[1], uv[0]])) if turned else np.array
            low = np.floor(np.min([place(uv) for f in faces for uv in f.uvs], axis=0)) - margin - 1
            moved = [Face(f.points, [place(uv) - low for uv in f.uvs], island=name) for f in faces]
            w, h = np.ceil(np.max([uv for f in moved for uv in f.uvs], axis=0)).astype(int) + margin + 1
            if w <= WIDTH and h <= HEIGHT:
                shapes[name].append((moved, w, h, paintkit.grow(paintkit.coverage(moved, WIDTH, HEIGHT) > 0, margin - 1)))
    taken = np.zeros((HEIGHT, WIDTH))
    for name in sorted(shapes, key=lambda n: (-int(shapes[n][0][3].sum()), n)):
        best = None
        for moved, w, h, mask in shapes[name]:
            clash = np.fft.irfft2(np.fft.rfft2(taken, (2 * HEIGHT, 2 * WIDTH)) * np.conj(np.fft.rfft2(mask, (2 * HEIGHT, 2 * WIDTH))), (2 * HEIGHT, 2 * WIDTH))
            free = np.argwhere(clash[:HEIGHT - h + 1, :WIDTH - w + 1] < 0.5)
            if len(free) and (best is None or (free[0][0] + h, free[0][1] + w) < best[0]):
                best = (free[0][0] + h, free[0][1] + w), free[0], moved, mask
        if best is None:
            raise ValueError(f"no room on the texture for {name}; {int((taken == 0).sum())} texels are left")
        _, (y, x), moved, mask = best
        taken += np.roll(mask, (y, x), (0, 1))
        for face, there in zip(islands[name], moved):
            face.uvs = [tuple(np.add(uv, (x, y))) for uv in there.uvs]


# ---------------------------------------------------------------------------------------------
# Painting. A texel is about a quarter of a centimetre.

DARK, BROWN, PALE = (40, 34, 28), (74, 60, 45), (128, 106, 78)
SKIN, SKIN_DARK, SKIN_PALE = (108, 90, 67), (62, 51, 40), (158, 134, 98)


def spots(a, b, spacing, radius, seed, keep=1.0, soft=0.05):
    """Round spots in staggered rows, no two in reach of each other: 0..1."""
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
            best = np.maximum(best, step(size + soft, size - soft, np.hypot(a - x, b - y)) * (cell_random(c, r, seed + 3) < keep))
    return best


def scales(a, b, size, seed):
    """Irregular plates that fill a surface: how far each place is from the border of its plate, in plates, and a random number for the plate."""
    a, b = (0.82 * a + 0.57 * b) / size, (0.82 * b - 0.57 * a) / size  # askew, so that the plates form no rows along the texels
    column, row = np.floor(a), np.floor(b)
    first, second, owner = np.full(a.shape, 9.0), np.full(a.shape, 9.0), np.zeros(a.shape)
    for down in (-1, 0, 1):
        for aside in (-1, 0, 1):
            c, r = column + aside, row + down
            away = np.hypot(a - c - 0.05 - 0.9 * cell_random(c, r, seed), b - r - 0.05 - 0.9 * cell_random(c, r, seed + 1))
            nearer = away < first
            second = np.where(nearer, first, np.minimum(second, away))
            first, owner = np.where(nearer, away, first), np.where(nearer, cell_random(c, r, seed + 2), owner)
    return second - first, owner


def plan(points):
    """x and z of points of the shell, as pairs (z, x)."""
    points = np.atleast_2d(np.asarray(points, float))
    return points[:, [2, 0]]


def shell_seams():
    """Seams between the scutes of the right half as seen from above."""
    lines = [plan(VALLEY), plan(SEAM[1:])]
    for i, a in ((1, 1), (2, 3), (3, 5), (4, 7)):
        lines.append(plan([MIDDLE[i], VALLEY[a]]))
    for i, a, b in ((1, 2, 2), (2, 4, 4), (3, 6, 6), (4, 8, 8)):
        lines.append(plan([VALLEY[a], SIDE[i], SLOPE[b], SEAM[b + 2]]))
    # The extra row of small scutes above the marginals, which no other turtle of the Americas has.
    above = SEAM[3:9] + 0.42 * (SLOPE[1:7] - SEAM[3:9])
    extra = [plan([SEAM[3], *above[1:5], SEAM[8]])] + [plan([SEAM[k], above[k - 3]]) for k in (5, 6)]
    return lines + [plan([SEAM[k], RIM[k]]) for k in range(1, 12)], extra


def paint_shell(attrs):
    x, y, z = (attrs[..., i] for i in range(3))
    half = np.abs(x)
    valley = np.interp(z, VALLEY[:, 2], VALLEY[:, 0])
    # The rim turns round the shell, so the seam within it is looked up by the direction from the middle.
    turn = lambda px, pz: np.arctan2(px, -(pz - 1.0))
    border = np.interp(turn(half, z), turn(SEAM[:, 0], SEAM[:, 2]), np.hypot(SEAM[:, 0], SEAM[:, 2] - 1.0))
    marginal = np.hypot(half, z - 1.0) > border
    # Every scute grew from its point: ridges spread from there forward and outward.
    apex_x, apex_z, owner = np.zeros(z.shape), np.zeros(z.shape), np.zeros(z.shape)
    middle = np.clip(np.searchsorted(MIDDLE[1:5, 2], z), 0, 4)
    side = np.clip(np.searchsorted(SIDE[1:4, 2], z), 0, 3)
    rim = np.clip(np.searchsorted(turn(RIM[1:12, 0], RIM[1:12, 2]), turn(half, z)), 0, 11)
    tips = {k: tip for k, tip in TEETH}
    rim_tips = np.array([tips.get(k, RIM[k] + 0.75 * (RIM[k + 1] - RIM[k])) for k in range(12)])
    inner = half < valley
    apex_x = np.where(marginal, rim_tips[rim, 0], np.where(inner, 0, SIDE_TIPS[side, 0]))
    apex_z = np.where(marginal, rim_tips[rim, 2], np.where(inner, MIDDLE_TIPS[middle, 2], SIDE_TIPS[side, 2]))
    owner = np.where(marginal, 20 + rim, np.where(inner, middle, 10 + side)) + 50 * (x < 0) * ~inner
    dx, dz = half - apex_x, z - apex_z
    away, angle = np.hypot(dx, dz), np.arctan2(dx, dz)
    chance = cell_random(owner, 7, 5)
    cloud = 0.55 * noise(z / 5 + 9, x / 5 + 9, 3) + 0.45 * noise(z / 1.7, x / 1.7, 4)
    colour = ramp(cloud, [0.15, 0.5, 0.85], [(54, 44, 34), (74, 61, 46), (96, 80, 58)]) * (0.94 + 0.12 * chance)[..., None]
    ray = angle * np.where(marginal, 7.0, 11.0) + 2.2 * noise(away / 3.0 + owner, angle * 2, 6)
    ridge = np.sin(2 * np.pi * ray / 2.0) * step(1.2, 4.0, away)
    colour = colour * (1 + 0.15 * ridge)[..., None]
    # Growth rings, uneven, follow the front and outer seams.
    ring = np.sin(2 * np.pi * (away + 0.8 * noise(angle * 3, owner, 8)) / 2.1)
    colour = colour * (1 + 0.06 * ring * step(2.0, 5.0, away))[..., None]
    # The valleys lie darker and hold algae; points and keels are worn to pale horn.
    crest = np.minimum(np.where(z < 21.5, half, 9.0), np.abs(half - np.interp(z, np.r_[SIDE[0, 2], SIDE_TIPS[:, 2]], np.r_[SIDE[0, 0], SIDE_TIPS[:, 0]])))
    crest = np.where(marginal, 9.0, crest)
    colour = colour * (0.80 + 0.20 * step(0.3, 2.6, np.abs(half - valley)) + 0.06 * step(2.5, 0.5, crest))[..., None]
    algae = noise(z / 3.2 + 40, x / 3.2, 21) * 0.6 + noise(z / 1.1, x / 1.1, 22) * 0.4
    colour = mix(colour, (68, 74, 42), 0.50 * step(0.46, 0.72, algae + 0.10 * step(4.0, 1.0, np.abs(half - valley)) - 0.12 * marginal))
    seam = np.full(z.shape, 99.0)
    lines, extra = shell_seams()
    for line in lines:
        seam = np.minimum(seam, polyline_distance(z, half, line)[0])
    for line in extra:
        seam = np.minimum(seam, polyline_distance(z, half, line)[0] + 0.25)
    colour = mix(colour, (32, 27, 23), 0.62 * step(0.55, 0.15, seam) * step(0.6, 1.4, away))
    rising = step(9.5, 0.0, away)
    colour = mix(colour, (142, 120, 88), 0.62 * step(0.85, 0.25, crest) * rising)
    colour = mix(colour, (164, 140, 102), 0.62 * step(1.5, 0.4, away))
    edge = np.hypot(half, z - 1.0) - np.interp(turn(half, z), turn(RIM[:, 0], RIM[:, 2]), np.hypot(RIM[:, 0], RIM[:, 2] - 1.0))
    return mix(colour, (124, 102, 72), 0.30 * step(-0.9, -0.2, edge) * marginal)


def paint_back(attrs):
    high, out = attrs[..., 0], attrs[..., 1]
    colour = ramp(high, [0, 0.55, 1], [(36, 30, 25), (62, 51, 39), (138, 116, 84)])
    return colour * (0.90 + 0.2 * noise(high * 6, out * 9, 31))[..., None]


def skin(a, b, seed, base=SKIN, size=1.5):
    """Loose skin of small scales, some of them raised and pale."""
    cloud = 0.6 * noise(a / 3.6 + seed, b / 3.6, seed) + 0.4 * noise(a / 1.2, b / 1.2, seed + 1)
    colour = ramp(cloud, [0.15, 0.5, 0.85], [np.multiply(base, 0.78), base, np.multiply(base, 1.20)])
    border, owner = scales(a, b, size, seed + 2)
    colour = colour * (0.93 + 0.14 * owner)[..., None]
    colour = mix(colour, np.multiply(base, 1.45), 0.42 * (owner > 0.72) * step(0.20, 0.50, border))
    return mix(colour, np.multiply(base, 0.62), 0.34 * step(0.22, 0.04, border))


def paint_rim(attrs):
    """Under the marginals: horn, tan with dark clouds; inside them bare skin down to the plastron."""
    along, wide, band, z = (attrs[..., i] for i in range(4))
    horn = ramp(noise(along / 2.6, wide / 2.6, 61) * 0.6 + noise(along / 0.9, wide / 0.9, 62) * 0.4, [0.2, 0.5, 0.75], [(72, 58, 40), (122, 98, 62), (152, 124, 78)])
    seam = np.min(np.abs(along[..., None] - RIM_ALONG), axis=-1)
    horn = mix(horn, (50, 40, 30), 0.7 * step(0.5, 0.1, seam))
    bare = mix(skin(along, wide, 64, (142, 114, 78)), (62, 50, 38), 0.55 * step(1.7, 1.0, band))
    return mix(horn, bare, step(0.92, 1.0, band))


def paint_plastron(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    half = np.abs(x)
    bare = skin(z, x, 71, (152, 124, 84))
    horn = ramp(0.6 * noise(z / 3, x / 3, 74) + 0.4 * noise(z / 1.1, x / 1.1, 75), [0.2, 0.5, 0.8], [(128, 100, 60), (172, 142, 92), (192, 164, 112)])
    # A narrow cross: long arms to the bridge, a slim lobe in front and behind.
    wide = np.interp(z, (-16, -12, -6.5, -4.5, 4.0, 6.0, 12, 16.5), (2.0, 5.2, 5.6, 12, 12, 5.0, 2.8, 0.6))
    seams = np.min(np.abs(z[..., None] - np.array([-11.5, -5.5, -0.5, 4.5, 9.5])), axis=-1)
    horn = mix(horn, (78, 60, 38), 0.65 * step(0.40, 0.10, np.minimum(seams, half)))
    colour = mix(bare, horn, step(0.1, -0.1, half - wide))
    return mix(colour, (92, 72, 48), 0.6 * step(0.45, 0.1, np.abs(half - wide)))


def paint_neck(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    colour = skin(p, s, 81, (116, 97, 72), 1.7)
    # Folds run round the neck.
    ring = np.sin(2 * np.pi * (p + 1.1 * noise(s / 2.5, p / 6, 84)) / 2.3)
    colour = colour * (1 + 0.14 * ring)[..., None]
    colour = mix(colour, (168, 142, 100), 0.42 * step(9.0, 15.0, s))
    return mix(colour, (44, 37, 30), 0.55 * step(4.5, 1.0, p) + 0.30 * step(9.0, 10.5, p))


def paint_head(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    cloud = 0.55 * noise(p / 3.0, s / 3.0, 91) + 0.45 * noise(p / 1.2 + 5, s / 1.2, 92)
    colour = ramp(cloud, [0.22, 0.42, 0.60, 0.80], [(88, 73, 54), (122, 102, 73), (160, 135, 95), (190, 164, 118)])
    crown = step(5.6, 4.6, s)
    colour = mix(colour, ramp(cloud, [0.2, 0.5, 0.8], [(72, 62, 47), (108, 92, 68), (142, 122, 88)]), 0.85 * crown)
    # Plates of horn, larger on the cheek than on the crown.
    small, one = scales(p, s, 1.7, 93)
    large, other = scales(p, s, 2.7, 94)
    border, owner = np.where(crown > 0.5, small, large), np.where(crown > 0.5, one, other)
    colour = colour * (0.92 + 0.16 * owner)[..., None]
    colour = mix(colour, (62, 51, 38), 0.46 * step(0.17, 0.03, border))
    throat = step(6.4, 5.2, y) * step(-35.6, -33.8, z)
    folds = 1 + 0.10 * np.sin(2 * np.pi * (s + 0.8 * noise(p / 2, s / 4, 97)) / 1.8)
    colour = mix(colour, skin(p, s, 95, (136, 112, 79)) * folds[..., None], 0.9 * throat)
    # A dark band from the eye back over the temple, below the edge of the crown.
    band = np.abs(y - np.interp(z, (-43, -38, -30, -26), (11.8, 11.6, 11.6, 11.2)) - 0.8 * (noise(z / 1.5, 0 * y, 90) - 0.5))
    colour = mix(colour, (58, 47, 36), 0.55 * step(1.5, 0.4, band) * step(-41.8, -39.0, z))
    colour = mix(colour, (52, 43, 33), 0.35 * step(-28.0, -26.2, z))
    # Horn of the beak: pale, darker towards the hook.
    lip = np.interp(z, (-45.0, -43.9, -41.6, -38.2, -34.4), (7.0, 8.3, 8.9, 7.6, 5.8))
    above = y - lip
    beak = np.maximum(step(2.9, 2.3, above) * step(-34.0, -35.6, z), step(-42.2, -43.2, z) * step(12.4, 11.6, y))
    streak = 0.6 * noise(z / 3.0, above / 0.55, 98) + 0.4 * noise(z / 1.6, y / 1.6, 100)  # it grows in lines along the edge
    horn = ramp(streak, [0.2, 0.5, 0.8], [(138, 115, 80), (176, 150, 108), (200, 176, 132)])
    horn = mix(horn, (172, 112, 70), 0.45 * step(0.55, 0.72, noise(z / 2.4, above / 0.6, 99)))
    horn = mix(horn, (92, 75, 54), 0.55 * step(8.9, 7.4, y) * step(-43.2, -44.4, z))
    colour = mix(colour, horn, 0.9 * beak)
    # The line of the mouth, and the fold it runs out into behind the corner.
    colour = mix(colour, (38, 30, 24), 0.85 * step(0.42, 0.12, above) * step(-0.5, -0.2, above) * step(-33.6, -34.6, z))
    crease = polyline_distance(z, y, [(-34.4, 5.8), (-32.6, 4.9), (-31.0, 4.8)])[0]
    colour = mix(colour, (38, 30, 24), 0.65 * step(0.45, 0.10, crease) * step(-31.4, -33.4, z))
    colour = mix(colour, (190, 160, 122), 0.45 * step(-44.0, -45.0, z) * step(11.2, 12.0, y))
    ear = np.hypot((z + 30.0) / 1.5, (y - 8.6) / 1.6)
    colour = mix(colour, (146, 122, 86), 0.55 * step(1.0, 0.6, ear))
    return mix(colour, (72, 59, 44), 0.55 * step(0.26, 0.08, np.abs(ear - 1.1)) * noise(z / 1.1, y / 1.1, 96))


def paint_nose(attrs):
    x, y = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (166, 138, 102.0)), (96, 78, 56), step(11.2, 9.6, y))
    colour = mix(colour, (62, 50, 39), 0.7 * step(8.6, 7.4, y))
    return mix(colour, (22, 17, 15), step(0.42, 0.28, np.hypot((x - 0.52), (y - 12.0))))


def paint_brow(attrs):
    out, up = attrs[..., 0], attrs[..., 1]
    return ramp(out + 0.25 * noise(out * 7, up * 5, 3), [0, 0.6, 1.1], [(88, 74, 54), (112, 94, 66), (150, 128, 90)])


def paint_jaw(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    streak = 0.6 * noise(z / 3.0, s / 0.55, 101) + 0.4 * noise(z / 1.6, s / 1.6, 106)
    horn = ramp(streak, [0.2, 0.5, 0.8], [(118, 98, 69), (160, 135, 96), (186, 162, 119)])
    hide = skin(p, s, 102, (132, 109, 77))
    colour = mix(horn, hide, step(2.6, 3.4, s + 1.4 * step(-36.4, -34.6, z) + 0.8 * noise(p / 1.5, 0 * s, 104)))
    colour = mix(colour, (78, 64, 47), 0.4 * step(0.52, 0.70, noise(p / 1.8, s / 1.8, 103)))
    return mix(colour, (62, 52, 40), 0.55 * step(0.5, 0.1, s))


def lined(z, x, deep, seed):
    """The lining of the mouth: grey and brown, mottled, so that the open mouth looks like mud; black in the throat."""
    cloud = 0.5 * noise(z / 1.6, x / 1.6, seed) + 0.5 * noise(z / 0.7, x / 0.7, seed + 1)
    colour = ramp(cloud, [0.25, 0.5, 0.75], [(44, 38, 35), (78, 66, 58), (112, 94, 80)])
    return mix(colour, (17, 13, 13), 0.92 * step(0.45, 1.0, deep))


def paint_palate(attrs):
    z, x, deep = (attrs[..., i] for i in range(3))
    return lined(z, x, deep, 111) * 0.85


def paint_floor(attrs):
    z, x, deep = (attrs[..., i] for i in range(3))
    colour = lined(z, x, 0.75 * deep, 114)
    return mix(colour, (138, 114, 84), 0.55 * step(-42.0, -43.2, z))


def paint_tongue(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    return lined(z, x, 0 * z, 117) * 0.92


def paint_lure(attrs):
    along, around = attrs[..., 0], attrs[..., 1]
    colour = ramp(along, [0, 0.5, 1.4, 2.0], [(150, 62, 62), (214, 96, 90), (232, 118, 106), (240, 150, 134)])
    return colour * (0.93 + 0.12 * (np.floor(along * 5) % 2))[..., None]


def paint_lid(attrs):
    """The eye, dark with a brown star in the iris, and round it the star of fleshy points that hides its outline."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, turn = np.hypot(a, b), np.arctan2(b, a)
    beam = 0.5 + 0.5 * np.cos(9 * turn + 0.7)
    colour = ramp(radius, [0.36, 0.46, 0.62, 0.86, 0.98], [(12, 11, 11), (22, 18, 15), (146, 112, 62), (112, 84, 48), (28, 22, 18)])
    colour = mix(colour, (30, 24, 19), 0.75 * step(0.55, 0.85, beam) * step(0.42, 0.50, radius) * (radius < 1))
    colour = np.where(((np.abs(a - 0.22) < 0.17) & (np.abs(b - 0.30) < 0.17))[..., None], (214, 214, 204), colour)
    fringe = mix(np.full((*a.shape, 3), (78, 63, 46.0)), (162, 136, 95), step(0.40, 0.75, beam - 0.45 * step(1.5, 2.3, radius)))
    fringe = mix(fringe, (104, 87, 61), step(1.9, 2.25, radius))
    return mix(colour, fringe * np.interp(radius, (1.0, 1.35), (0.62, 1.0))[..., None], step(0.98, 1.06, radius))


def paint_tassel(attrs):
    return ramp(attrs[..., 0], [0, 0.4, 1], [(96, 79, 58), (134, 112, 80), (182, 158, 118)])


def paint_crest(attrs):
    return ramp(attrs[..., 0], [0, 0.45, 1], [(76, 63, 48), (104, 87, 64), (156, 132, 96)])


def paint_leg(attrs, seed):
    a, b, up, station = (attrs[..., i] for i in range(4))
    colour = skin(a, b, seed)
    under = step(0.0, -0.75, up)
    colour = mix(colour, skin(a, b, seed + 5, (150, 121, 82)), 0.8 * under)
    # Broad scales lie across the back of the leg, each with a pale hind edge.
    border, owner = scales(a, b / 2.0, 1.7, seed + 9)
    there = step(-0.2, 0.3, up) * step(4.9, 4.3, station)
    ahead = 0.90 + 0.22 * owner
    colour = colour * (1 - there + there * ahead)[..., None]
    colour = mix(colour, SKIN_PALE, 0.55 * there * (owner > 0.45) * step(0.25, 0.6, border))
    colour = mix(colour, SKIN_DARK, 0.55 * there * step(0.22, 0.04, border))
    # Feet are darker, with the toes marked by dark furrows.
    foot = step(4.3, 5.4, station)
    colour = mix(colour, (62, 52, 41), 0.55 * foot)
    toe = np.abs((b / 1.55) % 1.0 - 0.5)
    return mix(colour, (36, 30, 25), 0.65 * step(5.1, 5.7, station) * step(0.34, 0.46, toe) * step(-0.2, 0.2, up))


def paint_claw(attrs):
    return ramp(attrs[..., 0], [0, 0.3, 0.75, 1], [(46, 38, 31), (74, 62, 48), (128, 108, 80), (164, 144, 112)])


def paint_tail(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    girth = np.interp(z, [row[0] for row in TAIL], [np.pi * (row[2] + row[3]) / 2 for row in TAIL])
    share = s / girth
    colour = skin(p, s, 121)
    ring = np.sin(2 * np.pi * (p + 0.35 * noise(s, p / 3, 126)) / 1.5)
    colour = colour * (1 + 0.12 * ring)[..., None]
    # A row of bumps on either side of the crest; below, two rows of smooth tan scales.
    bump = np.hypot((p % 2.6) - 1.3, (share - 0.30) * girth)
    colour = mix(colour, SKIN_PALE, 0.70 * step(0.85, 0.35, bump))
    colour = mix(colour, SKIN_DARK, 0.45 * step(0.35, 0.1, np.abs(bump - 1.05)) * (share < 0.5))
    return mix(colour, (150, 122, 84), 0.62 * step(0.62, 0.80, share))


PAINTERS = {"shell": paint_shell, "back": paint_back, "rim": paint_rim, "plastron": paint_plastron, "neck": paint_neck, "head": paint_head, "nose": paint_nose, "brow": paint_brow,
            "jaw": paint_jaw, "palate": paint_palate, "floor": paint_floor, "tongue": paint_tongue, "lure": paint_lure, "lid": paint_lid, "tassel": paint_tassel, "crest": paint_crest,
            "tail": paint_tail, "claw": paint_claw, "front": lambda m: paint_leg(m, 131), "hind": lambda m: paint_leg(m, 151)}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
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

CENTRE = np.array([0, 8.0, 0])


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


def planted(leg, target, lift=0.0, body=np.eye(3), shift=(0, 0, 0), yaw=0.0, low=30.0):
    """Puts the foot on a place of the ground (x, z), `lift` above it, while the body is turned and shifted; the sole tilts as little as the
    length of the leg allows, or as it takes to keep the elbow below `low`. Returns the matrices seen from the body."""
    joint = CENTRE + body @ (leg.joint - CENTRE) + shift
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
        return np.array([0.55 * turn[0], 0.25 * turn[1], 0.55 * turn[2], 25 * (np.linalg.norm(elbow - joint) - length), 3 * max(0.0, elbow[1] - low)])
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
    lower, elbow = place(best[1])
    if abs(np.linalg.norm(elbow - joint) - length) > 0.12:
        raise ValueError(f"the {leg.island} leg does not reach {target}: {np.linalg.norm(elbow - joint):.2f} instead of {length:.2f}")
    upper = turning(body @ (leg.elbow - leg.joint), elbow - joint) @ body
    return body.T @ upper, body.T @ lower


CRAWL_SPEED = 22.0  # cm in a second
CRAWL_TIME = 1.0
STANCE = 0.66       # share of the time a foot is on the ground
STEP = {"front": (17.6, -20.3), "hind": (18.6, 15.2)}  # the middle of a foot's way: x, z
OPEN = 47           # degrees the jaw is open when it lies in wait


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water with loose legs. In the middle of the clip it paddles a little.
    idle = animkit.Clip(5.0, 50)
    calm = lambda phase: np.sin(np.pi * phase) ** 2
    idle.track("body", "position", lambda phase: (0, 0.10 * sine(phase, 1), 0))
    idle.rotate("body", lambda phase: (-5 + 1.2 * sine(phase, 1, 60), 0, 1.6 * sine(phase, 1, 20)))
    idle.rotate("neck", lambda phase: (-2 + 1.5 * sine(phase, 1, 90), 3 * sine(phase, 1, 30), 0))
    idle.rotate("head", lambda phase: (4 + 1.5 * sine(phase, 1, 150), 3.5 * sine(phase, 1, 70), 0))
    idle.rotate("tail", lambda phase: (6 + 2 * sine(phase, 1, 100), 5 * sine(phase, 1, 160), 0))
    idle.rotate("tail_end", lambda phase: (7 + 3 * sine(phase, 1, 140), 8 * sine(phase, 1, 210), 0))
    for side, late in (("right", 0), ("left", 180)):
        def front(phase, l=late):
            stroke = sine(phase, 2, l) * calm(phase)
            return swung(FRONT, 6 + 7 * stroke, -8, 2 + 12 * stroke, 12 + 3 * sine(phase, 1, l), 30 - 12 * calm(phase) * sine(phase, 2, l + 90))

        def hind(phase, l=late + 180):
            stroke = sine(phase, 2, l) * calm(phase)
            return trailing(-18 + 7 * stroke, -8, -26 + 7 * stroke, -6 + 3 * sine(phase, 1, l), 36 - 12 * stroke)
        move_leg(idle, "front", side, front), move_leg(idle, "hind", side, hind)
    clips["idle"] = idle

    # Clumsy paddling: a front leg and the opposite hind leg push back together with the sole turned against the water, and come forward
    # again with the foot drawn through it flat.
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
                return swung(FRONT, 2 + 20 * strength * reach, -6 - 4 * push, 2 + 36 * strength * late, 14 - 10 * push, 26 + 30 * push)

            def hind(phase, b=begin + 0.5):
                reach, push = stroke(phase, b)
                late, _ = stroke(phase, b + 0.06)
                return trailing(-20 + 17 * strength * reach, -10 - 2 * push, -26 + 15 * strength * late, -6 - 6 * push, 36 - 18 * late)
            move_leg(clip, "front", side, front), move_leg(clip, "hind", side, hind)
        clip.track("body", "position", lambda phase: (0, 0.06 * strength * sine(phase, 2), 0))
        clip.rotate("body", lambda phase: (-7 + 1.2 * sine(phase, 2, 40), 2.6 * strength * sine(phase, 1, 100), 3.0 * strength * sine(phase, 1, 30)))
        clip.rotate("neck", lambda phase: (4 - 0.6 * sine(phase, 2, 40), -1.6 * strength * sine(phase, 1, 100), 0))
        clip.rotate("head", lambda phase: (3 - 0.6 * sine(phase, 2, 40), -1.0 * strength * sine(phase, 1, 100), -2.2 * strength * sine(phase, 1, 30)))
        clip.rotate("tail", lambda phase: (5, 7 * strength * sine(phase, 1, 170), 0))
        clip.rotate("tail_end", lambda phase: (4, 10 * strength * sine(phase, 1, 230), 0))
        return clip
    clips["swim"] = paddle(1.8, 36, 1.0)
    clips["dart"] = paddle(0.9, 30, 1.2)

    # A heavy walk over the bottom, the shell held clear of it: a front foot and the opposite hind foot are on the ground together, and for
    # a moment all four are. On the ground a foot goes back exactly as fast as the animal goes ahead.
    crawl = animkit.Clip(CRAWL_TIME, 32)
    stride = CRAWL_SPEED * STANCE * CRAWL_TIME

    def body_turn(phase):
        return -1.0 + 0.9 * sine(phase, 2, 60), 4.5 * sine(phase, 1, 90 - 180 * STANCE), 2.4 * sine(phase, 1, 40)

    def body_shift(phase):
        return np.array([0, 1.0 + 0.35 * sine(phase, 2, 20), 0])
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
                way, lift = 0.5 * np.cos(np.pi * swing), 2.6 * np.sin(np.pi * swing)
            rx, ry, rz = body_turn(phase)
            x, z = STEP[part]
            return planted(leg, (x, z + stride * way), lift, matrix_of(rx, ry * sign, rz * sign), body_shift(phase), yaw=-26 * way, low=7.0)
        return at_phase
    for side, begin in (("right", 0.0), ("left", 0.5)):
        move_leg(crawl, "front", side, walking("front", side, begin))
        move_leg(crawl, "hind", side, walking("hind", side, (begin + 0.5) % 1.0))
    crawl.rotate("neck", lambda phase: (-3 + 1.0 * sine(phase, 2, 120), -3.5 * sine(phase, 1, 90 - 180 * STANCE), 0))
    crawl.rotate("head", lambda phase: (4 + 0.8 * sine(phase, 2, 160), -1.0 * sine(phase, 1, 90 - 180 * STANCE), -2.0 * sine(phase, 1, 40)))
    crawl.rotate("tail", lambda phase: (2, 5 * sine(phase, 1, 100), 0))
    crawl.rotate("tail_end", lambda phase: (-1.5, 7 * sine(phase, 1, 160), 0))
    clips["crawl"] = crawl

    # Its way of hunting: it lies on the bottom like a stone, mouth wide open, and only the worm on the tongue moves, in two bouts of
    # wriggling with pauses between them.
    rest = animkit.Clip(5.0, 100)
    breath = lambda phase: 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    sunk = np.array([0, -2.45, 0])
    rest.hold("body", "position", sunk * CM)
    rest.rotate("neck", lambda phase: (-7 - 0.5 * breath(phase), 0, 0))
    rest.rotate("head", lambda phase: (-13 + 0.5 * breath(phase), 0, 0))
    rest.hold("jaw", "rotation", (OPEN, 0, 0))
    rest.hold("tail", "rotation", (2.5, 8, 0))
    rest.hold("tail_end", "rotation", (-0.5, 12, 0))

    def bout(phase, first, last):
        at = np.clip((phase - first) / (last - first), 0, 1)
        return np.sin(np.pi * at) ** 0.7

    def wriggle(cycles, lag):
        return lambda phase: sine(phase, cycles, lag) * (bout(phase, 0.06, 0.42) + 0.8 * bout(phase, 0.58, 0.82))
    rest.hold("lure", "position", (0, 0.10, -0.05))
    rest.rotate("lure", lambda phase: (-16 + 9 * wriggle(15, 0)(phase), 30 * wriggle(10, 40)(phase), 24 * wriggle(15, 110)(phase)))
    lying = {"front": planted(FRONT, (21.4, -21.0), shift=sunk, yaw=-8, low=4.6), "hind": planted(HIND, (21.8, 18.8), shift=sunk, yaw=-32, low=4.0)}
    for side in ("right", "left"):
        for part in LEGS:
            move_leg(rest, part, side, lambda phase, p=part: lying[p])
    clips["rest"] = rest

    # Facing an enemy: high on the stretched front legs, the mouth wide open, swaying a little.
    threat = animkit.Clip(2.4, 32)

    def threat_turn(phase):
        return -15 + 0.8 * sine(phase, 2, 30), 3.0 * sine(phase, 1, 20), 1.6 * sine(phase, 1, 80)

    def threat_shift(phase):
        return np.array([0.9 * sine(phase, 1, 10), 2.8 + 0.25 * sine(phase, 2, 60), 0])
    threat.track("body", "position", lambda phase: threat_shift(phase) * CM * (-1, 1, 1))
    threat.rotate("body", threat_turn)
    threat.rotate("neck", lambda phase: (-7 + 1.0 * sine(phase, 2, 90), 2.5 * sine(phase, 1, 60), 0))
    threat.rotate("head", lambda phase: (-2 + 1.0 * sine(phase, 2, 130), 3.0 * sine(phase, 1, 90), 0))
    threat.rotate("jaw", lambda phase: (50 + 2.5 * sine(phase, 2, 40), 0, 0))
    threat.rotate("tail", lambda phase: (17.0, -6 * sine(phase, 1, 60), 0))
    threat.rotate("tail_end", lambda phase: (5, -8 * sine(phase, 1, 120), 0))
    stand = {"front": (17.0, -18.6), "hind": (20.0, 16.4)}
    for side, sign in (("right", 1), ("left", -1)):
        for part, leg in LEGS.items():
            move_leg(threat, part, side, lambda phase, l=leg, s=sign, at=stand[part]: planted(l, at, 0.0, matrix_of(threat_turn(phase)[0], threat_turn(phase)[1] * s, threat_turn(phase)[2] * s),
                                                                                             threat_shift(phase) * (s, 1, 1), low=12.0 if l is FRONT else 5.6))
    clips["threat"] = threat

    # Played on top of the others while it snaps or breathes; the game opens and shuts the mouth.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (52, 0, 0))
    clips["gape"] = gape
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    turtle = build()
    print(f"{len(turtle.faces())} faces, {turtle.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", turtle.json(bounds=(2, 2, 0.5)))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(turtle) if args.layout else paint(turtle)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    check_layout(turtle)
