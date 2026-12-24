"""Leatherback turtle (Dermochelys coriacea): model, texture and animations.

    python tools/species/leatherback_turtle.py            writes the three asset files
    python tools/species/leatherback_turtle.py --layout   writes a texture that shows the layout instead

An adult with a curved carapace length of 150 cm at real size, 16 units to the block, so 24.0 units measured over the
back from the front edge of the shell to its tip. The middle of the carapace is x = 0, z = 0, the plastron nearly
touches y = 0.

The bones are those of the other sea turtles, the body is not. Leather over a mosaic of small bones takes the place of
horny scutes, so there are no seams for the facets to follow. What gives this shell its shape are seven ridges, one in
the middle and three on each side, which run from the shoulders to the tip behind. Spokes go along them, with one more
close by on either side of each ridge, so that it stands out of the leather, and a thin crest with a knobbly edge stands
on top. Below the outermost ridge the same skin goes on round the barrel of the body to the middle of the belly.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "leatherback_turtle"
WIDTH, HEIGHT = 512, 512
DENSITY = 15.0


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def flipped(point, side):
    return np.asarray(point, float) * (side, 1, 1)


def pairs(values):
    values = list(values)
    return list(zip(values, values[1:]))


# ---------------------------------------------------------------------------------------------
# Body: spokes 0 to 9 from the ridge in the middle to the one at the edge, 10 to 13 on to the middle of the belly.

RIDGES = (0, 3, 6, 9)
EDGE, KEEL = 9, 13
#                      ridge              ridge             ridge             ridge  flank  belly
ACROSS = np.array([0, 0.07, 0.34, 0.41, 0.48, 0.70, 0.77, 0.83, 0.965, 1.015, 0.97, 0.74, 0.37, 0])
UPWARD = np.array([1.0, 0.950, 0.878, 0.895, 0.800, 0.620, 0.600, 0.475, 0.110, 0])   # of the way from the edge to the ridge in the middle
DOWNWARD = np.array([0.50, 0.12, 0.015, 0])                                           # of the way from the belly to the edge
# The front edge hangs back between the ridges, whose ends point forward beside the neck.
FRONT = np.array([-10.95, -11.0, -11.15, -11.45, -10.95, -10.05, -9.95, -9.20, -8.25, -7.95, -7.70, -8.70, -9.50, -9.70])
TIP = np.array([0, 4.55, 11.69])
STATIONS = np.array([0, 0.055, 0.14, 0.24, 0.35, 0.46, 0.57, 0.68, 0.78, 0.87, 0.945, 1.0])

TOP = ((-11.5, -10.9, -9.7, -8.0, -6.0, -4.0, -2.0, 0, 2.0, 4.0, 6.0, 8.0, 9.7, 11.69), (6.85, 7.20, 7.95, 8.62, 9.08, 9.28, 9.30, 9.14, 8.78, 8.22, 7.42, 6.40, 5.50, 4.55))
HALF = ((-11.5, -8.0, -5.0, -2.0, 1.0, 4.0, 6.5, 8.5, 10.0, 11.69), (5.40, 6.00, 6.30, 6.25, 5.80, 4.90, 3.75, 2.50, 1.40, 0))
RIM = ((-11.5, -8.0, -4.0, 0, 4.0, 7.0, 9.5, 11.69), (4.0, 3.70, 3.25, 3.15, 3.40, 3.85, 4.25, 4.55))
FLOOR = ((-9.7, -8.0, -6.0, -3.0, 2.0, 4.0, 6.0, 7.6, 9.2, 11.69), (1.45, 0.60, 0.16, 0.03, 0.05, 0.35, 1.30, 2.75, 3.80, 4.55))


def body_point(k, share):
    z = FRONT[k] + share * (TIP[2] - FRONT[k])
    x = ACROSS[k] * np.interp(z, *HALF)
    rim = np.interp(z, *RIM)
    y = rim + UPWARD[k] * (np.interp(z, *TOP) - rim) if k <= EDGE else np.interp(z, *FLOOR) + DOWNWARD[k - EDGE - 1] * (rim - np.interp(z, *FLOOR))
    return x, y, z


BODY = np.array([[body_point(k, share) for k in range(KEEL + 1)] for share in STATIONS])


def curved_length():
    return np.linalg.norm(np.diff(BODY[:, 0], axis=0), axis=1).sum()


def way_along(z):
    """How far along the curved back a place is, 0 at the front edge."""
    line = BODY[:, 0]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return np.where(z < line[0, 2], z - line[0, 2], np.interp(z, line[:, 2], arc))


def around(points):
    """The way round the body from the first of the points, by its height and breadth only: the length is told by z."""
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])


ALONG = way_along(BODY[..., 2])
OVER = np.array([around(ring[:EDGE + 1]) for ring in BODY])
UNDER = np.array([around(ring[EDGE:][::-1])[::-1] for ring in BODY])   # from the middle of the belly
SHELL_ORIGIN, BELLY_ORIGIN, CREST_ORIGIN = np.array([11.0, 145.0]), np.array([11.0, 418.0]), np.array([11.0, 503.0])
CREST = 0.34


def shell_uv(i, k, side):
    return SHELL_ORIGIN + np.array([ALONG[i, k], -side * OVER[i, k]]) * DENSITY


def belly_uv(i, k):
    return BELLY_ORIGIN + np.array([ALONG[i, k], -UNDER[i, k - EDGE]]) * DENSITY


def crest_directions():
    """Where each ridge points at each ring: away from the leather on both of its sides."""
    ways = np.zeros((len(STATIONS), len(RIDGES), 3))
    for i, ring in enumerate(BODY):
        for r, k in enumerate(RIDGES):
            beside = flipped(ring[1], -1) if k == 0 else ring[k - 1]
            way = (ring[k] - (beside + ring[k + 1]) / 2) * (1, 1, 0)
            ways[i, r] = unit(way) if np.linalg.norm(way) > 1e-3 else ways[i - 1, r]
    return ways


def add_body(mesh, far=False):
    rings = (0, 2, 4, 7, 9, 11) if far else range(len(STATIONS))
    spokes = (0, 3, 6, 9, 11, 13) if far else range(KEEL + 1)
    for i, j in pairs(rings):
        middle = (0, (BODY[i, :, 1].mean() + BODY[j, :, 1].mean()) / 2, (BODY[i, :, 2].mean() + BODY[j, :, 2].mean()) / 2)
        for k, m in pairs(spokes):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            above = m <= EDGE
            for side in (1, -1):
                mesh.add([flipped(BODY[a, b], side) for a, b in corners], [shell_uv(a, b, side) if above else belly_uv(a, b) for a, b in corners],
                         inside=middle, island="shell" if above else "belly", mirrored=far or (side == -1 and not above),
                         attrs=[(ALONG[a, b], side * OVER[a, b], b, BODY[a, b, 1], BODY[a, b, 2]) if above
                                else (ALONG[a, b], UNDER[a, b - EDGE], b, BODY[a, b, 1], BODY[a, b, 2]) for a, b in corners])
    if far:
        return
    ways = crest_directions()
    tall = CREST * np.interp(STATIONS, (0, 0.06, 0.85, 1), (0.7, 1, 1, 0.35))
    for r, k in enumerate(RIDGES):
        for i, j in pairs(rings):
            foot = [BODY[a, k] - 0.05 * ways[a, r] for a in (i, j)]
            head = [BODY[a, k] + tall[a] * ways[a, r] for a in (i, j)]
            place = lambda a, up: CREST_ORIGIN + np.array([ALONG[a, k] * DENSITY, -up * 6 / CREST])
            for side in (1, -1) if k else (1,):
                mesh.add([flipped(p, side) for p in (foot[0], foot[1], head[1], head[0])], [place(i, 0), place(j, 0), place(j, tall[j]), place(i, tall[i])],
                         outward=(side, 0, 0) if k == 0 else (0, 1, 0), island="crest", mirrored=k > 0,
                         attrs=[(ALONG[i, k], 0), (ALONG[j, k], 0), (ALONG[j, k], tall[j]), (ALONG[i, k], tall[i])])


# ---------------------------------------------------------------------------------------------
# The skin in front, from under the edge of the shell and the end of the belly to the root of the neck.

NECK_MIDDLE, NECK_HALF = (4.55, -11.95), (2.42, 2.12)
COLLAR_DENSITY = 9.6
COLLAR_SPOKES = (0, 3, 6, 9, 10, 11, 12, 13)


def collar_rings():
    front = BODY[0]
    centre = np.array([0, 4.5, -8.0])
    lip = front.copy()
    for k in range(EDGE + 1):
        lip[k] += 0.24 * unit((centre - front[k]) * (1, 1, 0)) + (0, 0, 0.18)
    for k in set(range(EDGE)) - set(COLLAR_SPOKES):
        # The skin has fewer spokes than the edge: these points lie on its straight lines, or there would be slits.
        a, b = 3 * (k // 3), 3 * (k // 3) + 3
        share = np.linalg.norm(front[k] - front[a]) / (np.linalg.norm(front[k] - front[a]) + np.linalg.norm(front[b] - front[k]))
        lip[k] = lip[a] + share * (lip[b] - lip[a])
    # Seen from the front, each spoke meets the neck where it points to it.
    turns = np.radians([0, 12, 26, 38, 48, 62, 74, 84, 96, 106, 122, 144, 163, 180])
    neck = np.array([(NECK_HALF[0] * np.sin(t), NECK_MIDDLE[0] + NECK_HALF[1] * np.cos(t), NECK_MIDDLE[1]) for t in turns])
    # Full shoulders: halfway the skin is still nearly as wide as the body, above all where the arms come out of it.
    spokes = np.arange(KEEL + 1)
    wide = np.interp(spokes, (0, 3, 6, 9, 10, 11, 13), (0.42, 0.44, 0.62, 0.72, 0.72, 0.62, 0.46))[:, None]
    half = wide * lip + (1 - wide) * neck
    # And there it bulges forward, up to the leading edge of the arm, which goes on from it without a corner.
    half[:, 2] -= np.interp(spokes, (0, 3, 6, 9, 10, 11, 13), (0.1, 0.3, 1.0, 1.95, 1.7, 0.9, 0.2))
    return [lip, half, neck]


COLLAR = collar_rings()
# Where its places would lie if the belly went on: how far along, and how far round from the middle of the belly.
COLLAR_ALONG = ALONG[0] - np.concatenate([np.zeros((1, 14)), np.cumsum(np.linalg.norm(np.diff(COLLAR, axis=0), axis=2), axis=0)])
COLLAR_ROUND = np.array([around(ring[::-1])[::-1] for ring in COLLAR])
COLLAR_ORIGIN = np.array([508.0, 200.0])


def collar_uv(band, k):
    """Laid out along the edge of the shell: across the animal to the left, forward downwards."""
    arc = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]) for ring in COLLAR]
    depth = (0, 33, 66)[band]
    reach = arc[1][k] - arc[1][9]
    return COLLAR_ORIGIN + np.array([-(arc[1][9] + reach) * COLLAR_DENSITY, depth])


def add_collar(mesh, far=False):
    if not far:
        for k in range(EDGE):
            for side in (1, -1):
                # The lip under the edge of the shell shows the leather beside it.
                corners = [BODY[0, k], BODY[0, k + 1], COLLAR[0][k + 1], COLLAR[0][k]]
                mesh.add([flipped(p, side) for p in corners], [shell_uv(0, k, side), shell_uv(0, k + 1, side), shell_uv(0, k + 1, side) + (4, 0), shell_uv(0, k, side) + (4, 0)],
                         outward=(0, -0.3, -1), island="shell", mirrored=True)
        for side in (1, -1):
            mesh.add([flipped(p, side) for p in (BODY[0, EDGE], BODY[0, EDGE + 1], COLLAR[0][EDGE])], [0.65 * belly_uv(0, EDGE) + 0.35 * belly_uv(0, EDGE + 1) + way for way in ((2, 0), (3, 0), (3, 1))],  # the dark furrow below the ridge
                     outward=(side, 0, -1), island="belly", mirrored=True)
    for a, b in ((0, 2),) if far else ((0, 1), (1, 2)):
        for k, m in pairs((0, 3, 6, 9, 11, 13) if far else COLLAR_SPOKES):
            corners = [(a, k), (a, m), (b, m), (b, k)]
            for side in (1, -1):
                mesh.add([flipped(COLLAR[i][j], side) for i, j in corners], [collar_uv(i, j) for i, j in corners], inside=(0, 4.4, -7.5), island="collar", mirrored=far or side == -1,
                         attrs=[(COLLAR_ALONG[i][j], COLLAR_ROUND[i][j], i, j, *(collar_uv(i, j) / COLLAR_DENSITY)) for i, j in corners])


# ---------------------------------------------------------------------------------------------
# Neck, head and jaw: rings across the animal, of which the right half is given from the top to the bottom.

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

    def add(self, mesh, island, segments, sectors, mirrored=False, far=False):
        """`segments` and `sectors` are pairs of rings and of points in a ring."""
        for i, j in segments:
            centre = (self.rings[i].mean(axis=0) + self.rings[j].mean(axis=0)) / 2 * (0, 1, 1)
            for a, b in sectors:
                corners = [(i, a), (j, a), (j, b), (i, b)]
                for side in (1, -1):
                    mesh.add([flipped(self.rings[r][k], side) for r, k in corners], [self.uv(r, k) for r, k in corners], inside=centre,
                             island=island, mirrored=far or mirrored or side == -1,
                             attrs=[(self.along[r], self.top[r][k], *self.rings[r][k]) for r, k in corners])


# From the middle of the crown over the temple, the eye's height and the cheek to the edge of the upper jaw; behind the
# corner of the mouth on to the throat. x, y.
HEAD = [(-12.30, [(0, 6.38), (1.00, 6.18), (1.74, 5.45), (1.94, 4.50), (1.70, 3.42), (0.95, 2.66), (0, 2.50)]),
        (-13.10, [(0, 6.70), (1.05, 6.50), (1.88, 5.68), (2.10, 4.55), (1.85, 3.32), (1.02, 2.46), (0, 2.30)]),
        (-13.90, [(0, 6.78), (1.02, 6.58), (1.83, 5.75), (2.04, 4.60), (1.84, 3.42), (1.00, 2.36), (0, 2.20)]),
        (-14.40, [(0, 6.72), (0.96, 6.52), (1.74, 5.70), (1.93, 4.60), (1.75, 3.60), (0.95, 2.40), (0, 2.25)]),
        (-15.30, [(0, 6.45), (0.86, 6.26), (1.52, 5.52), (1.68, 4.60), (1.52, 3.78)]),
        (-16.20, [(0, 6.00), (0.70, 5.82), (1.20, 5.20), (1.32, 4.50), (1.18, 3.70)]),
        (-16.95, [(0, 5.38), (0.50, 5.24), (0.84, 4.78), (0.90, 4.30), (0.76, 3.92)]),
        (-17.40, [(0, 4.78), (0.32, 4.70), (0.52, 4.46), (0.56, 4.18), (0.45, 3.76)])]
MOUTH = 3    # the ring at the corner of the mouth
LIP = 4      # the point of a ring that is the edge of the upper jaw
NOTCH = (0, 4.26, -17.42)
PALATE = [(0, 4.20, -14.40), (0, 4.50, -15.30), (0, 4.42, -16.20), (0, 4.32, -16.95), NOTCH]
JAW = [(-14.15, [(0, 3.30), (1.73, 3.66), (0.93, 2.44), (0, 2.29)]),
       (-15.30, [(0, 3.30), (1.48, 3.88), (0.88, 2.56), (0, 2.41)]),
       (-16.20, [(0, 3.36), (1.13, 3.84), (0.68, 2.86), (0, 2.72)]),
       (-17.02, [(0, 3.62), (0.62, 3.98), (0.38, 3.28), (0, 3.18)])]
HOOK = (0, 4.28, -17.34)    # the lower jaw ends in one point, which fits between the two above
NECK_PIVOT, HEAD_PIVOT, JAW_PIVOT = (0, 4.4, -11.1), (0, 4.4, -12.7), (0, 3.65, -14.2)
HEAD_DENSITY = 19.5
PATCH = {"mouth": (460, 88, 44, 40), "spines": (460, 131, 44, 14), "cusp": (444, 92, 10, 12), "web": (330, 4, 46, 44)}


def neck_tube():
    """Its last ring lies just inside the head, whose shape it has there, so that the two part in an even line."""
    #         z     middle  width  height
    rings = [(-10.30, 4.55, 2.30, 2.05), (-11.70, 4.55, 2.30, 2.05)]
    angles = np.radians([0, 32, 64, 92, 122, 152, 180])
    skins = [[(np.sin(a) * w, y + np.cos(a) * h, z) for a in angles] for z, y, w, h in rings]
    first = np.array(HEAD[0][1])
    skins.append([(x * 1.05, 4.45 + (y - 4.45) * 1.04, -12.35) for x, y in first])
    skins.append([(x * 0.98, 4.45 + (y - 4.45) * 0.98, -12.95) for x, y in first])
    return Tube(skins, DENSITY, (342, 188), 2)


def rings_of(table):
    return [[(x, y, z) for x, y in row] for z, row in table]


def patch_uv(name, places):
    x, y, w, h = PATCH[name]
    return [(x + 1.5 + u * (w - 3), y + 1.5 + v * (h - 3)) for u, v in places]


def mouth_uv(points):
    """The palate and the floor of the mouth show the same picture, seen from the middle to the edge and from the front back."""
    return patch_uv("mouth", [(float(abs(x) > 0.01), np.clip((z + 17.5) / 3.4, 0, 1)) for x, y, z in points])


def head_tube():
    return Tube(rings_of(HEAD), HEAD_DENSITY, (390, 4), 2)


def add_beak_front(mesh, tube, far=False):
    tip = tube.rings[-1]
    for side in (1, -1):
        mesh.add([tip[0], *(flipped(tip[k], side) for k in (1, 2, 3))], [tube.uv(7, k) for k in (0, 1, 2, 3)], outward=(0, 0, -1), island="head", mirrored=True)
        mesh.add([tip[0], flipped(tip[3], side), flipped(tip[4], side), NOTCH], [tube.uv(7, k) for k in (0, 3, 4, 4)], outward=(0, 0, -1), island="head", mirrored=True)
        if far:
            continue
        # The two cusps.
        behind = tube.rings[-1][LIP] + 0.55 * (tube.rings[-2][LIP] - tube.rings[-1][LIP])
        base = [np.array((0.13, 4.10, -17.42)), tip[4] + (0.03, 0.06, 0), behind + (0.02, 0.05, 0)]
        point = np.array((0.40, 3.42, -17.38))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            mesh.add([flipped(p, side) for p in (base[a], base[b], point)], patch_uv("cusp", [(0, 0), (1, 0), (0.5, 1)]), inside=flipped(np.mean(base, axis=0), side), island="cusp", mirrored=True)


def add_head(mesh, tube, far=False):
    if far:
        tube.add(mesh, "head", ((0, MOUTH),), ((0, 1), (1, 3), (3, 4), (4, 6)), far=True)
        tube.add(mesh, "head", ((MOUTH, 5), (5, 7)), ((0, 1), (1, 3), (3, LIP)), far=True)
        add_beak_front(mesh, tube, far=True)
        return
    tube.add(mesh, "head", pairs(range(MOUTH + 1)), pairs(range(7)))
    tube.add(mesh, "head", pairs(range(MOUTH, len(HEAD))), pairs(range(LIP + 1)))
    for i, (p, q) in enumerate(pairs(PALATE)):
        a, b = tube.rings[MOUTH + i][LIP], tube.rings[MOUTH + i + 1][LIP]
        for side in (1, -1):
            points = [p, q, flipped(b, side), flipped(a, side)]
            mesh.add(points, mouth_uv(points), outward=(0, -1, 0), island="mouth", mirrored=True)
    add_beak_front(mesh, tube)
    for side in (1, -1):
        mesh.add([(0, 4.2, -14.36), (1.70 * side, 3.62, -14.36), (0.9 * side, 2.46, -14.36), (0, 2.32, -14.36)], patch_uv("mouth", [(0, 0.8), (1, 0.8), (1, 1), (0, 1)]),
                 outward=(0, 0, -1), island="mouth", mirrored=True)
    # A fringe of the spines that keep jellyfish from slipping out again, hanging from the palate.
    mesh.add([(-1.5, 3.95, -15.0), (1.5, 3.95, -15.0), (1.25, 3.42, -14.45), (-1.25, 3.42, -14.45)], patch_uv("spines", [(0, 0), (1, 0), (1, 1), (0, 1)]), outward=(0, 0, -1), island="spines", mirrored=True)


def jaw_tube():
    # From the edge of the jaw down: the floor of the mouth has a colour of its own.
    return Tube([ring[1:] for ring in rings_of(JAW)], HEAD_DENSITY, (278, 246), 0)


def add_jaw(mesh, tube, far=False):
    segments = ((0, 3),) if far else pairs(range(len(JAW)))
    tube.add(mesh, "jaw", segments, ((0, 1), (1, 2)), far=far)
    floor = [ring[0] for ring in rings_of(JAW)]
    tip = tube.rings[-1]
    for side in (1, -1):
        mesh.add([HOOK, flipped(tip[0], side), flipped(tip[1], side), tip[2]], [tube.uv(3, 0), tube.uv(3, 0), tube.uv(3, 1), tube.uv(3, 2)], outward=(0, -0.3, -1), island="jaw", mirrored=True)
        if far:
            continue
        for i, j in segments:
            points = [floor[i], floor[j], flipped(tube.rings[j][0], side), flipped(tube.rings[i][0], side)]
            mesh.add(points, mouth_uv(points), outward=(0, 1, 0), island="mouth", mirrored=True)
        points = [floor[-1], HOOK, flipped(tip[0], side)]
        mesh.add(points, mouth_uv(points), outward=(0, 1, 0), island="mouth", mirrored=True)
    if not far:
        mesh.add([(-0.95, 3.34, -15.3), (0.95, 3.34, -15.3), (1.2, 3.95, -14.75), (-1.2, 3.95, -14.75)], patch_uv("spines", [(0, 0), (1, 0), (1, 1), (0, 1)]), outward=(0, 0, -1), island="spines", mirrored=True)


# The eye: heavy lids leave a slit that stands nearly upright, leaning back at the top.
EYE_CENTRE, EYE_NORMAL, EYE_RADIUS = np.array([1.475, 5.22, -15.72]), unit((0.90, 0.20, -0.40)), 0.36
EYE_CORNER, EYE_DENSITY = (384, 146), 28
LID_CORNER = (320, 300)


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1]) - EYE_NORMAL * np.dot(EYE_NORMAL, (0, 0, -1)))
    up = np.cross(EYE_NORMAL, ahead)
    up = up if up[1] > 0 else -up
    ahead, up = ahead * np.cos(0.35) + up * np.sin(0.35), up * np.cos(0.35) - ahead * np.sin(0.35)
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [0.64 * np.cos(t) * ahead + np.sin(t) * up for t in turns]
    outer = [np.cos(t) * ahead + np.sin(t) * up for t in turns]
    size = EYE_RADIUS * EYE_DENSITY
    uv = lambda i: (EYE_CORNER[0] + 12 - np.cos(turns[i]) * size, EYE_CORNER[1] + 12 - np.sin(turns[i]) * size)
    centre = EYE_CENTRE + (0.05 if far else 0) * EYE_NORMAL
    for picks in ((0, 2, 4, 6),) if far else ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        mesh.add([flipped(centre + EYE_RADIUS * wheel[i], side) for i in picks], [uv(i) for i in picks], outward=flipped(EYE_NORMAL, side), island="eye",
                 attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], mirrored=far or side == -1)
    if far:
        return
    rim = [EYE_CENTRE + 0.07 * EYE_NORMAL + 1.02 * EYE_RADIUS * w for w in wheel]
    foot = [EYE_CENTRE - 0.20 * EYE_NORMAL + 1.75 * EYE_RADIUS * w for w in outer]
    for i in range(8):
        j = (i + 1) % 8
        mesh.add([flipped(p, side) for p in (rim[i], rim[j], foot[j], foot[i])], [(LID_CORNER[0] + 1 + 5 * a, LID_CORNER[1] + 1 + b) for a, b in ((i, 0), (i + 1, 0), (i + 1, 8), (i, 8))],
                 inside=flipped(EYE_CENTRE - 0.5 * EYE_NORMAL, side), island="lid", mirrored=side == -1,
                 attrs=[(a, b, wheel[a % 8] @ up) for a, b in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))])


# ---------------------------------------------------------------------------------------------
# Flippers: stations from the root to the tip, each with its leading and its trailing edge. The front ones are the longest
# of all sea turtles, nearly three quarters of the shell from the shoulder, and have no claws. Their first three stations
# are a thick muscle round the joint, whose sides run into the skin of the shoulder at a low angle: so the arm leaves the
# body in one curve, and still does when it is raised or lowered.

#                  leading x, z     trailing x, z    y     thickness
FORE = np.array([(3.20, -10.20, 3.30, -6.60, 4.05, 3.60),
                 (4.95, -10.80, 5.30, -6.55, 4.00, 2.85),
                 (6.70, -11.12, 6.90, -6.90, 3.92, 2.15),
                 (8.35, -11.22, 8.40, -7.05, 3.78, 1.60),
                 (10.72, -10.89, 10.27, -6.45, 3.56, 1.15),
                 (13.18, -9.28, 12.18, -4.88, 3.24, 0.82),
                 (15.36, -6.94, 13.96, -3.14, 2.84, 0.58),
                 (16.98, -4.20, 15.53, -1.20, 2.40, 0.40),
                 (17.91, -1.54, 16.81, 0.46, 1.96, 0.26),
                 (18.02, 0.62, 17.48, 1.42, 1.64, 0.12)])
FORE_JOINT = 4
HIND = np.array([(4.10, 4.90, 1.30, 7.40, 2.35, 1.80),
                 (5.70, 6.40, 2.30, 9.00, 2.25, 1.25),
                 (7.10, 8.00, 3.30, 10.75, 2.10, 0.82),
                 (8.15, 9.80, 4.35, 12.15, 1.92, 0.52),
                 (8.35, 11.60, 5.60, 13.10, 1.74, 0.30),
                 (7.55, 12.85, 6.60, 13.35, 1.62, 0.12)])


class Flipper:
    """The skin of a flipper: above it bends twice between its edges, below once. The texture shows each of the two sides
    laid out straight, the leading edge above; the lower side lies `beside` the upper one."""

    def __init__(self, table, corner, beside, density):
        self.table, self.density = table, density
        self.lead = np.stack([table[:, 0], table[:, 4], table[:, 1]], axis=1)
        self.trail = np.stack([table[:, 2], table[:, 4], table[:, 3]], axis=1)
        self.middle = (self.lead + self.trail) / 2
        self.thick = table[:, 5]
        self.along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.middle, axis=0), axis=1))])
        self.chord = np.linalg.norm(self.lead - self.trail, axis=1)
        self.corner, self.beside = np.asarray(corner, float) + (0, self.chord.max() / 2 * density), np.asarray(beside, float)

    def ring(self, i, shrink=1.0):
        """Leading edge, two points above, trailing edge, one below; and their places across the flipper."""
        lead, trail, t = self.lead[i], self.trail[i], self.thick[i]
        way = trail - lead
        points = np.array([lead - (0, 0.06 * t, 0), lead + 0.22 * way + (0, 0.48 * t, 0), lead + 0.62 * way + (0, 0.36 * t, 0), trail, lead + 0.38 * way - (0, 0.50 * t, 0)])
        return self.middle[i] + shrink * (points - self.middle[i]), np.array([0, 0.22, 0.62, 1, 0.38]) - 0.5

    def uv(self, i, across, below):
        return self.corner + np.array([self.along[i], across * self.chord[i]]) * self.density + below * self.beside

    def add(self, mesh, island, side, stations, first_use, sleeve=False, far=False):
        """`sleeve` puts a narrower end into the piece before, which fills the joint when it bends."""
        rings = [(i, 1.0) for i in stations]
        if sleeve:
            rings.insert(0, (stations[0] - 1, 0.86))
        sectors = ((0, 1, 0), (1, 3, 0), (3, 4, 1), (4, 0, 1)) if far else ((0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 1), (4, 0, 1))
        if far and max(self.thick[i] for i in stations) < 1.3:
            sectors = ((0, 1, 0), (1, 3, 0), (3, 0, 1))
        for (i, shrink_i), (j, shrink_j) in pairs(rings):
            hidden = shrink_i < 1
            (a, places), (b, _) = self.ring(i, shrink_i), self.ring(j, shrink_j)
            if hidden:  # only a little way back
                a = self.ring(j, shrink_i)[0] + 0.20 * (self.middle[i] - self.middle[j])
            middle = (a.mean(axis=0) + b.mean(axis=0)) / 2
            for k, m, below in sectors:
                ends = [(i, k, a), (j, k, b), (j, m, b), (i, m, a)]
                mesh.add([flipped(r[p], side) for _, p, r in ends], [self.uv(n, places[p], below) for n, p, _ in ends], inside=flipped(middle, side),
                         island=island, mirrored=far or hidden or not first_use,
                         attrs=[(self.along[n], places[p] * self.chord[n], self.chord[n], below) for n, p, _ in ends])
        last = stations[-1]
        if last == len(self.table) - 1 and not far:
            points, places = self.ring(last)
            for picks in ((0, 1, 2, 3), (0, 3, 4)):
                mesh.add([flipped(points[p], side) for p in picks], [self.uv(last, places[p], 0) for p in picks], outward=flipped(self.middle[last] - self.middle[last - 1], side), island=island, mirrored=True)


FORE_FLIPPER = Flipper(FORE, (2, 426), (256, 0), 12.7)
HIND_FLIPPER = Flipper(HIND, (384, 350), (0, -73), DENSITY)
SHOULDER = (4.10, 3.90, -8.30)
WRIST = tuple(FORE_FLIPPER.middle[FORE_JOINT])
HIP = (2.70, 2.35, 6.20)
TAIL_CORNER = (330, 52)
TAIL = [(7.00, 2.75, 1.00), (9.20, 2.72, 0.62), (11.10, 2.60, 0.05)]


def add_web(mesh, side, first_use):
    """The skin between the hind flipper and the tail. It goes along with the flipper; its inner edge lies in the tail."""
    trail = HIND_FLIPPER.trail
    inner = [(0.15, 2.72, 7.4), (0.15, 2.72, 8.8), (0.12, 2.70, 9.7)]
    uv = lambda p: patch_uv("web", [(p[0] / 3.5, (p[2] - 7.2) / 3.7)])[0]
    for i in range(2):
        points = [inner[i], trail[i] + (0.25, 0, -0.25), trail[i + 1] + (0.25, 0, -0.25), inner[i + 1]]
        mesh.add([flipped(p, side) for p in points], [uv(p) for p in points], outward=(0, 1, 0), island="web", mirrored=not first_use, attrs=[(p[0], p[2]) for p in points])


def add_tail(mesh):
    """A short cone that does not reach the tip of the shell above it, as in females."""
    turns = np.radians(np.arange(7) * 60)
    points = [[(r * np.sin(t), y + 0.80 * r * np.cos(t), z) for t in turns] for z, y, r in TAIL]
    for i in range(2):
        for k in range(6):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            mesh.add([points[a][b] for a, b in corners], [(TAIL_CORNER[0] + 20 * a, TAIL_CORNER[1] + 6 * b) for a, b in corners], inside=(0, TAIL[i][1], (TAIL[i][0] + TAIL[i + 1][0]) / 2),
                     island="tail", attrs=[(a * 2.0, b * 0.5, np.cos(turns[b])) for a, b in corners])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 4, 0))
    neck = model.bone("neck", "body", NECK_PIVOT)
    head = model.bone("head", "neck", HEAD_PIVOT)
    jaw = model.bone("jaw", "head", JAW_PIVOT)
    add_body(body), add_collar(body), add_tail(body)
    tubes = {"neck": neck_tube(), "head": head_tube(), "jaw": jaw_tube()}
    tubes["neck"].add(neck, "neck", pairs(range(4)), pairs(range(7)))
    add_head(head, tubes["head"])
    add_jaw(jaw, tubes["jaw"])
    far = model.far
    for name in ("body", "neck", "head", "jaw"):
        far[name] = Mesh()
    add_body(far["body"], far=True), add_collar(far["body"], far=True)
    tubes["neck"].add(far["neck"], "neck", ((1, 3),), ((0, 2), (2, 4), (4, 6)), far=True)
    add_head(far["head"], tubes["head"], far=True)
    add_jaw(far["jaw"], tubes["jaw"], far=True)
    for side in (1, -1):
        add_eye(head, side), add_eye(far["head"], side, far=True)
    for name, side in (("right", 1), ("left", -1)):
        inner = model.bone(f"flipper_{name}", "body", flipped(SHOULDER, side))
        outer = model.bone(f"flipper_{name}_tip", f"flipper_{name}", flipped(WRIST, side))
        rear = model.bone(f"rear_flipper_{name}", "body", flipped(HIP, side))
        last = len(FORE) - 1
        FORE_FLIPPER.add(inner, "flipper", side, range(FORE_JOINT + 1), side == 1)
        FORE_FLIPPER.add(outer, "flipper", side, range(FORE_JOINT, last + 1), side == 1, sleeve=True)
        HIND_FLIPPER.add(rear, "rear", side, range(len(HIND)), side == 1)
        add_web(rear, side, side == 1)
        for bone, flipper, island, stations in ((f"flipper_{name}", FORE_FLIPPER, "flipper", (0, FORE_JOINT)), (f"flipper_{name}_tip", FORE_FLIPPER, "flipper", (FORE_JOINT, 6, 8, last)),
                                                (f"rear_flipper_{name}", HIND_FLIPPER, "rear", (0, 3, 5))):
            far[bone] = Mesh()
            flipper.add(far[bone], island, side, stations, False, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Dark slate grey leather with whitish spots above, pinkish white with black mottling below.

DARK, SKIN, LIT = np.array((51, 53, 58.0)), np.array((75, 78, 83.0)), np.array((105, 108, 113.0))
SPOT, PINK = np.array((186, 191, 192.0)), np.array((214, 186, 182.0))


def full(shape, colour):
    return np.full((*shape, 3), colour, float)


def spots(x, y, size, keep, seed, small=0.20, large=0.44, soft=0.055):
    """Irregular round spots on a loose grid of the given size, `keep` of them: 0 outside, 1 inside, soft for one texel unless said otherwise."""
    result = np.zeros(np.shape(x))
    x, y = x / size, y / size
    wobble = 0.55 + 0.9 * noise(x * 3.1, y * 3.1, seed + 7)
    column, row = np.floor(x), np.floor(y)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            i, j = column + dx, row + dy
            cx, cy = i + 0.5 + 0.75 * (cell_random(i, j, seed) - 0.5), j + 0.5 + 0.75 * (cell_random(i, j, seed + 1) - 0.5)
            radius = (small + (large - small) * cell_random(i, j, seed + 2) ** 1.6) * (cell_random(i, j, seed + 3) < keep)
            result = np.maximum(result, step(0.0, soft / size, radius - np.hypot(x - cx, y - cy) * wobble) * (0.62 + 0.38 * cell_random(i, j, seed + 4)))
    return result


def leather(x, y, seed):
    cloud = 0.6 * noise(x / 2.6 + 9, y / 1.7 + 9, seed) + 0.4 * noise(x / 0.8, y / 0.6, seed + 1)
    return ramp(cloud, [0.18, 0.5, 0.85], [DARK, SKIN, LIT])


def paint_shell(attrs):
    p, q, k, y, z = (attrs[..., i] for i in range(5))
    colour = leather(p, q, 11)
    # The mosaic of small bones shows through as a fine grain; long soft folds run beside the ridges.
    colour = colour * (0.95 + 0.10 * noise(p / 0.16, q / 0.16, 13))[..., None]
    # Three sorts of spots, all a little longer than broad, thicker in some places than in others.
    where = noise(p / 3.4 + 3, q / 2.4 + 5, 15)
    large = spots(p * 0.84, q, 0.70, 0.60, 21) * step(0.18, 0.45, where + 0.05)
    medium = spots(p * 0.84 + 3, q + 7, 0.44, 0.45, 31)
    fine = spots(p, q, 0.30, 0.20, 41, 0.24, 0.36)
    colour = mix(colour, SPOT, 0.72 * large)
    colour = mix(colour, (170, 175, 177), 0.62 * medium * (1 - large))
    colour = mix(colour, (150, 155, 158), 0.55 * fine)
    # Worn, whitish clouds on the back, as old animals have them.
    worn = step(0.60, 0.80, 0.6 * noise(p / 2.2 + 41, q / 1.6 + 23, 51) + 0.4 * noise(p / 0.6, q / 0.6, 52))
    colour = mix(colour, (160, 165, 168), 0.45 * worn)
    # Large, soft whitish blotches on the upper side, where the light falls; the flanks stay dark.
    colour = mix(colour, (190, 194, 194), 0.72 * spots(p * 0.8, q, 1.9, 0.68, 55, 0.20, 0.46, 0.50) * step(6.8, 4.6, k))
    # Ridges: a furrow in shadow on both sides, the ridge itself pale and knobbly.
    apart = np.abs(k - 3 * np.round(k / 3))
    knob = noise(p / 0.42, np.round(k / 3) * 7.3 + np.sign(q) * 31, 61)
    colour = mix(colour, DARK * 0.86, 0.60 * step(0.55, 0.90, apart) * step(1.35, 1.0, apart))
    colour = mix(colour, (140, 146, 151), 0.75 * step(0.50, 0.18, apart))
    colour = mix(colour, (206, 210, 210), 0.70 * step(0.34, 0.14, apart) * step(0.45, 0.65, knob))
    # Leather bends in under the front edge.
    return mix(colour, DARK, 0.45 * step(0.45, 0.10, p - ramp(k, np.arange(10), np.repeat(ALONG[0, :10, None], 3, axis=1))[..., 0]))


def paint_crest(attrs):
    p, up = attrs[..., 0], attrs[..., 1] / CREST
    beat = p / 0.62 + 0.55 * noise(p / 1.1, p * 0, 71)
    size = 0.55 + 0.45 * cell_random(np.floor(beat), 0, 72)
    outline = 0.30 + 0.70 * size * np.sqrt(np.clip(1 - (2 * (beat % 1.0) - 1) ** 2, 0, 1))
    colour = ramp(up, [0.0, 0.45, 0.9], [(106, 112, 118), (158, 164, 168), (208, 212, 212)])
    return colour * (0.90 + 0.18 * noise(p / 0.3, up * 3, 73))[..., None], up <= outline


def mottled(x, y, share, seed):
    """Pinkish white under black patches. `share` is how much of it is black."""
    cloud = 0.40 * noise(x / 1.0, y / 0.85, seed) + 0.36 * noise(x / 0.42, y / 0.38, seed + 1) + 0.24 * noise(x / 0.2, y / 0.2, seed + 5)
    pale = mix(full(x.shape, PINK), (222, 204, 200), noise(x / 1.4, y / 1.4, seed + 2))
    pale = mix(pale, (204, 160, 162), 0.40 * step(0.55, 0.85, noise(x / 1.8 + 5, y / 1.8, seed + 3)))
    black = mix(leather(x, y, seed + 4), LIT, 0.25)
    cut = 0.26 + 0.48 * share
    return mix(pale, black, step(cut + 0.05, cut - 0.05, cloud))


def paint_belly(attrs):
    p, q, k, y, z = (attrs[..., i] for i in range(5))
    # Dark flanks; from the edge of the plastron inwards ever paler.
    share = np.interp(k, (9.0, 10.0, 11.0, 12.0, 13.0), (1.25, 0.96, 0.62, 0.40, 0.20)) + 0.35 * step(17.5, 20.5, p)
    colour = mottled(p, q, share, 81)
    flank = step(10.9, 10.2, k)
    colour = mix(colour, SPOT, 0.70 * spots(p * 0.8, q, 0.62, 0.55, 91) * flank)
    # The ridge at the edge is pale below too, and the plastron has weak ones of its own.
    colour = mix(colour, (166, 171, 174), 0.55 * step(9.16, 9.04, k))
    colour = mix(colour, DARK * 0.9, 0.55 * step(9.12, 9.25, k) * step(9.55, 9.3, k))
    for at in (11.0, 12.0, 13.0):
        colour = mix(colour, colour * 0.84, 0.6 * step(0.10, 0.03, np.abs(k - at)))
    return colour


def folds(way, along, seed, size=0.34):
    """Fine folds of the skin, across the way it bends."""
    line = np.abs(((way + 0.35 * noise(along / 1.6, way / 1.2, seed)) / size) % 1.0 - 0.5)
    return 1.0 - 0.20 * step(0.20, 0.04, line) * step(0.25, 0.6, noise(along / 1.1, way / 0.5, seed + 1))


def paint_collar(attrs):
    p, q, band, k, across, ahead = (attrs[..., i] for i in range(6))  # the last two as it is laid out, for what must not be drawn out
    share = np.interp(k, (8.0, 10.0, 11.0, 12.0, 13.0), (1.25, 0.92, 0.60, 0.40, 0.22))
    colour = mottled(p, q, share, 81)
    colour = mix(colour, colour * folds(ahead, across, 105)[..., None], 0.7 * step(0.0, 0.6, band))
    colour = mix(colour, SPOT, 0.72 * spots(across, ahead, 0.56, 0.62, 107) * step(0.5, 0.9, share) * step(2.0, 4.5, k))
    return mix(colour, DARK * 0.8, 0.6 * step(0.40, 0.0, band) * step(9.0, 8.0, k))


def paint_neck(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    share = np.interp(y, (2.4, 3.2, 4.2, 5.2), (0.44, 0.58, 0.95, 1.25))
    colour = mottled(p, s, share, 111) * folds(p, s, 115)[..., None]
    return mix(colour, SPOT, 0.72 * spots(p, s, 0.42, 0.50, 117) * step(0.5, 0.9, share))


def throat(y):
    """How much of the skin is black at a height: head and lower jaw have the same pattern, across the corner of the mouth."""
    return np.interp(y, (2.3, 3.2, 3.8, 4.4), (0.36, 0.55, 0.85, 1.25))


def paint_head(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    colour = mottled(z, x + y, throat(y), 121)
    share = throat(y)
    top = step(0.6, 1.0, share)
    colour = mix(colour, SPOT, 0.74 * spots(z, s, 0.50, 0.55, 127) * top * step(-17.2, -16.0, z))
    colour = mix(colour, (190, 194, 194), 0.72 * spots(z, s, 1.25, 0.75, 133, 0.24, 0.46, 0.35) * step(1.9, 1.2, s) * step(-16.9, -16.0, z))
    colour = mix(colour, (162, 167, 170), 0.6 * spots(z + 5, s, 0.27, 0.32, 131, 0.24, 0.40) * top)
    # The jaws are smooth horn without scales, paler at the edge that cuts.
    edge = np.interp(z, [row[0] for row in HEAD[::-1]], [row[1][LIP][1] for row in HEAD[::-1]])
    colour = mix(colour, (112, 116, 120), 0.55 * step(-15.4, -16.6, z) * step(5.0, 4.2, y))
    colour = mix(colour, (166, 162, 152), 0.65 * step(0.42, 0.12, y - edge) * step(-14.3, -14.9, z))
    colour = mix(colour, (40, 42, 50), 0.70 * step(0.12, 0.02, y - edge) * step(-14.3, -14.6, z))
    # The pink spot on the crown, over the organ that tells the season by the light. It is different in every animal.
    crown = np.hypot((z + 13.75) / 0.62, s / 0.46) + 0.9 * (noise(z / 0.3, s / 0.3, 137) - 0.5)
    colour = mix(colour, (180, 140, 142), 0.52 * step(1.0, 0.5, crown))
    nostril = np.hypot((z + 17.02) / 1.1, s - 0.30)
    return np.where((nostril < 0.085)[..., None], (18, 18, 24), colour)


def paint_jaw(attrs):
    p, s, x, y, z = (attrs[..., i] for i in range(5))
    colour = mottled(z, x + y, throat(y) + 0.8 * step(-16.3, -16.9, z), 121)
    colour = mix(colour, (120, 123, 126), 0.5 * step(-16.0, -16.7, z))
    colour = mix(colour, (170, 165, 155), 0.60 * step(0.36, 0.16, s))
    return mix(colour, (44, 46, 54), 0.6 * step(0.09, 0.02, s))


def paint_eye(attrs):
    """Black, with a dull brown ring that the lids nearly hide, and a light."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.58, 0.68, 0.80, 0.92], [(10, 10, 14), (46, 42, 42), (66, 60, 58), (26, 24, 28)])
    return np.where(((np.abs(a - 0.22) < 0.13) & (np.abs(b - 0.34) < 0.12))[..., None], (216, 222, 224), colour)


def paint_lid(attrs):
    turn, foot, up = (attrs[..., i] for i in range(3))
    colour = mix(full(turn.shape, (104, 107, 112)), SKIN, foot) * (0.90 + 0.20 * noise(turn * 2.2, foot * 3, 151))[..., None]
    colour = mix(colour, SPOT, 0.5 * step(0.68, 0.8, noise(turn * 3, foot * 4, 153)))
    return mix(colour, (150, 116, 116), 0.75 * step(0.24, 0.05, foot))


def paint_flipper(attrs, flipper, seed, root):
    a, c, chord, below = (attrs[..., i] for i in range(4))
    under = below > 0.5
    length = flipper.along[-1]
    lead, trail = chord / 2 + c, chord / 2 - c
    top = leather(a, c, seed)
    # Spots stand in loose rows along the flipper, closest behind the wrist and towards the leading edge.
    rows = spots(a, c * 1.12, 0.60, 0.72, seed + 11, 0.17, 0.33)
    thick = step(0.10, 0.45, noise(a / 3.0, c / 2.0, seed + 13) + 0.12 * step(chord * 0.7, chord * 0.2, lead))
    top = mix(top, SPOT, 0.74 * rows * thick)
    top = mix(top, (156, 161, 164), 0.55 * spots(a + 9, c, 0.36, 0.30, seed + 21, 0.20, 0.34))
    top = mix(top, top * folds(a, c, seed + 25)[..., None], step(root * 1.2, root * 0.7, a) * step(root * 0.35, root * 0.7, a))
    top = mix(top, LIT, 0.45 * step(0.30, 0.05, lead) * step(root * 0.8, root * 1.4, a))
    # Below pale at the root and towards the middle, dark along the edges and at the tip.
    share = np.interp(a / length, (0, 0.35, 0.75, 1), (0.46, 0.60, 0.80, 1.0)) + 0.5 * step(0.70, 0.10, np.minimum(lead, trail))
    bottom = mottled(a, c, share, seed + 31)
    bottom = mix(bottom, (164, 169, 172), 0.6 * spots(a, c, 0.42, 0.34, seed + 41) * step(0.55, 0.85, share))
    bottom = mix(bottom, bottom * folds(a, c, seed + 25)[..., None], step(root * 1.2, root * 0.7, a) * step(root * 0.35, root * 0.7, a))
    return np.where(under[..., None], bottom, top)


def paint_web(attrs):
    x, z = attrs[..., 0], attrs[..., 1]
    colour = leather(x, z, 161) * folds(x + z, x - z, 163)[..., None]
    return mix(colour, SPOT, 0.65 * spots(x, z, 0.45, 0.45, 165))


def paint_tail(attrs):
    along, turn, up = (attrs[..., i] for i in range(3))
    colour = mix(leather(along, turn, 171), mottled(along, turn, np.full(along.shape, 0.6), 173), step(0.0, -0.5, up))
    return mix(colour, SPOT, 0.6 * spots(along, turn, 0.45, 0.45, 175))


PAINTERS = {"shell": paint_shell, "belly": paint_belly, "crest": paint_crest, "collar": paint_collar, "neck": paint_neck, "head": paint_head, "jaw": paint_jaw, "eye": paint_eye,
            "lid": paint_lid, "tail": paint_tail, "web": paint_web,
            "flipper": lambda m: paint_flipper(m, FORE_FLIPPER, 201, 4.0), "rear": lambda m: paint_flipper(m, HIND_FLIPPER, 251, 2.6)}


def paint_patches(colour, alpha):
    """The inside of the mouth is pink and full of spines that point down the throat."""
    x, y, w, h = PATCH["mouth"]
    v, u = np.mgrid[0:h, 0:w] / np.array([h, w]).reshape(2, 1, 1)
    base = ramp(v, [0, 0.45, 0.8, 1], [(206, 150, 146), (200, 124, 126), (150, 72, 80), (92, 36, 46)])
    base = mix(base, (74, 74, 80), np.maximum(step(0.84, 0.92, u), step(0.09, 0.04, v)))  # the horn of the jaws, and the skin at their corner
    row = v * 9
    column = u * 11 + 0.5 * (np.floor(row) % 2)
    spine = step(0.10, 0.0, np.abs(column % 1 - 0.5) - 0.30 * (1 - row % 1)) * step(0.15, 0.3, v) * (u < 0.84)
    colour[y:y + h, x:x + w] = mix(base, base * 0.55 + np.array((236, 190, 184)) * 0.45, 0.9 * spine)
    alpha[y:y + h, x:x + w] = True
    x, y, w, h = PATCH["spines"]
    v, u = np.mgrid[0:h, 0:w]
    at = (u / 5.5) % 1.0
    tall = 0.62 + 0.38 * cell_random(np.floor(u / 5.5), 3, 181)
    colour[y:y + h, x:x + w] = ramp(v / h, [0, 1], [(190, 110, 114), (240, 206, 198)])
    alpha[y:y + h, x:x + w] = (v / h < 0.22) | (np.abs(at - 0.45) < 0.5 * (1 - (v / h - 0.1) / (0.9 * tall)))
    x, y, w, h = PATCH["cusp"]
    colour[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), [0, 0.5, 1], [(120, 120, 122), (184, 176, 160), (214, 206, 188)])[:, None]
    alpha[y:y + h, x:x + w] = True


def paint(model):
    colour, alpha, cut = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool), np.zeros((HEIGHT, WIDTH), bool)
    paint_patches(colour, alpha)
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part, solid = np.zeros_like(colour), np.ones((HEIGHT, WIDTH), bool)
        painted = painter(attrs[mask])
        if isinstance(painted, tuple):
            painted, solid[mask] = painted
        part[mask] = painted
        part, wide = paintkit.bleed(part, mask, 2)
        if island == "crest":  # nothing may spill over the cut outline
            wide = mask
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
    for face in faces:
        uvs = np.asarray(face.uvs)
        if uvs.min() < 0 or uvs[:, 0].max() > WIDTH or uvs[:, 1].max() > HEIGHT:
            raise ValueError(f"{face.island} leaves the texture: {uvs.min(axis=0)} to {uvs.max(axis=0)}")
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


UP = np.array([0.0, 1.0, 0.0])
SPAN = {"flipper": unit(np.subtract(FORE_FLIPPER.middle[6], SHOULDER) * (1, 0, 1)), "flipper_tip": unit((FORE_FLIPPER.middle[8] - FORE_FLIPPER.middle[FORE_JOINT]) * (1, 0, 1)),
        "rear": unit((HIND_FLIPPER.middle[4] - HIND_FLIPPER.middle[0]) * (1, 0, 1))}
# The blade bends about the line across the wrist, so that the edges of its two pieces stay together.
HINGE = {part: np.cross(span, UP) for part, span in SPAN.items()} | {"flipper_tip": unit(FORE_FLIPPER.trail[FORE_JOINT] - FORE_FLIPPER.lead[FORE_JOINT])}


def pose(part, raised=0.0, forward=0.0, twist=0.0):
    """Twisted about its own length first, then raised, then swung."""
    return about(UP, forward) @ about(HINGE[part], raised) @ about(SPAN[part], twist)


def move(clip, side, part, function):
    """`function` gives for a phase what `pose` takes."""
    sign = 1 if side == "right" else -1
    name = {"flipper": f"flipper_{side}", "flipper_tip": f"flipper_{side}_tip", "rear": f"rear_flipper_{side}"}[part]
    clip.rotate(name, lambda phase: angles(pose(part, *function(phase))) * (1, sign, sign))


def animations():
    sine, clips = animkit.sine, {}

    # Drifting: the long flippers scull a little, not quite together, and the head looks about.
    idle = animkit.Clip(7.0, 28)
    idle.track("body", "position", lambda phase: (0, 0.16 * sine(phase, 1), 0))
    idle.rotate("body", lambda phase: (0.9 * sine(phase, 1, 60), 0, 1.0 * sine(phase, 1, 20)))
    idle.rotate("neck", lambda phase: (1.2 * sine(phase, 1, 90), 2.0 * sine(phase, 1, 30), 0))
    idle.rotate("head", lambda phase: (1.2 * sine(phase, 1, 150), 3.0 * sine(phase, 1, 70), 0))
    for side, late in (("right", 0), ("left", 35)):
        move(idle, side, "flipper", lambda phase, l=late: (-9 + 4.5 * sine(phase, 1, l), -10 + 3 * sine(phase, 1, l + 70), 5 * sine(phase, 1, l + 90)))
        move(idle, side, "flipper_tip", lambda phase, l=late: (-4 + 5 * sine(phase, 1, l + 60),))
        move(idle, side, "rear", lambda phase, l=late: (-6 + 3 * sine(phase, 1, l + 180), 3 * sine(phase, 1, l + 120), 0))
    clips["idle"] = idle

    # Flying under water, the widest strokes of all sea turtles. Both flippers beat together: down and forward with the
    # leading edge low, then up and back with it high, so that both strokes drive the animal ahead. The blades bend behind.
    def flight(length, steps, strength):
        clip = animkit.Clip(length, steps)

        def beat(phase, late=0.0):
            """1 at the top, -1 at the bottom; the way down takes 45 % of the time. And the speed, -1 to 1."""
            at = (phase - late) % 1.0
            turn = np.pi * at / 0.45 if at < 0.45 else np.pi * (1 + (at - 0.45) / 0.55)
            return np.cos(turn), -np.sin(turn)

        for side in ("right", "left"):
            def root(phase):
                high, speed = beat(phase)
                return -4 + 37 * strength * high, -4 - 11 * strength * high, 20 * strength * speed

            def tip(phase):
                high, speed = beat(phase, 0.07)
                return (-4 - 20 * strength * speed - 3 * high,)
            move(clip, side, "flipper", root)
            move(clip, side, "flipper_tip", tip)
            sign = 1 if side == "right" else -1
            # The hind flippers only steer.
            move(clip, side, "rear", lambda phase, s=sign: (-4 + 4 * strength * beat(phase, 0.2)[0], 2 + 2.5 * sine(phase, 1, 60 + 40 * s), -3 * beat(phase, 0.25)[1]))
        # Pressing down lifts the body, and its front first.
        clip.track("body", "position", lambda phase: (0, -0.62 * strength * beat(phase, 0.08)[0], 0.18 * strength * beat(phase, 0.12)[1]))
        clip.rotate("body", lambda phase: (2.6 * strength * beat(phase, -0.06)[1], 0, 0))
        clip.rotate("neck", lambda phase: (-1.3 * strength * beat(phase, -0.06)[1] - 1, 0, 0))
        clip.rotate("head", lambda phase: (-1.3 * strength * beat(phase, -0.04)[1] + 1, 0, 0))
        return clip
    clips["swim"] = flight(3.6, 32, 1.0)
    clips["dart"] = flight(1.4, 24, 1.15)

    # On the beach all four flippers work at the same time, unlike those of most turtles: together they are swung ahead over the
    # sand, then press down, lift the heavy body a little and push it forward, until it drops on its plastron and rests.
    crawl = animkit.Clip(3.2, 40)
    ease = lambda t: 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))

    def stride(phase, late=0.0):
        """1 in front, -1 behind; how high the limb is lifted on the way there; and how hard it presses down."""
        at = (phase - late) % 1.0
        if at < 0.36:
            return -1 + 2 * ease(at / 0.36), np.sin(np.pi * at / 0.36), 0.0
        push = np.clip((at - 0.42) / 0.40, 0, 1)
        return 1 - 2 * ease(push), 0.0, np.sin(np.pi * push)
    for side, late in (("right", 0.0), ("left", 0.03)):  # never quite together
        def front(phase, late=late):
            reach, lift, press = stride(phase, late)
            return -18.3 + 17 * lift - 2.2 * press + 1.0 * reach, -8 + 20 * reach, -7 + 5 * reach + 9 * lift

        def blade(phase, late=late):
            reach, lift, press = stride(phase, late)  # not later than the arm, or the tip would dig into the sand as it lands
            return 20 - 16 * lift + 0.5 * press,

        def rear(phase, late=late):
            reach, lift, press = stride(phase, late + 0.05)
            return -10 + 8 * lift - 1.2 * press, 2 + 10 * reach, 0
        move(crawl, side, "flipper", front), move(crawl, side, "flipper_tip", blade), move(crawl, side, "rear", rear)
    crawl.track("body", "position", lambda phase: (0, -0.02 + 0.34 * stride(phase, 0.02)[2], 0.42 * stride(phase, 0.02)[0]))
    crawl.rotate("body", lambda phase: (-1.6 * stride(phase, 0.0)[2], 0.8 * sine(phase, 1, 100), 0.3 * sine(phase, 1, 60)))
    crawl.rotate("neck", lambda phase: (15 - 11 * stride(phase, 0.04)[2], 1.0 * sine(phase, 1, 100), 0))
    crawl.rotate("head", lambda phase: (4 - 5 * stride(phase, 0.08)[2], 1.5 * sine(phase, 1, 140), 0))
    clips["crawl"] = crawl

    # Lying still on the beach or the sea floor: the plastron and all four flippers lie on the ground, which is y = 0, and the
    # chin just above it. Only breathing moves it: the shoulders rise a little, the head a little more.
    rest = animkit.Clip(7.0, 28)

    def breath(phase):
        return 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    rest.track("body", "position", lambda phase: (0, -0.02 + 0.05 * breath(phase), 0))
    rest.rotate("body", lambda phase: (-0.35 * breath(phase), 0, 0))
    rest.rotate("neck", lambda phase: (21 - 1.0 * breath(phase), 0, 0))
    rest.rotate("head", lambda phase: (11 - 1.0 * breath(phase), 0, 0))
    for side in ("right", "left"):
        # The arms slope down from the shoulders, and the blades are bent back up until they lie flat.
        move(rest, side, "flipper", lambda phase: (-19.3 - 0.4 * breath(phase), -16, -9))
        move(rest, side, "flipper_tip", lambda phase: (21,))
        move(rest, side, "rear", lambda phase: (-10.6, -3, 0))
    clips["rest"] = rest

    # Breathing and eating, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (32, 0, 0))
    clips["gape"] = gape
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    turtle = build()
    print(f"{len(turtle.faces())} faces, {turtle.far_faces()} from afar, shell {curved_length():.2f} units over the back")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", turtle.json(bounds=(3, 2, 0.3)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(turtle) if args.layout else paint(turtle)))
    check_layout(turtle)
