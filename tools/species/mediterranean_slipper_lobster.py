"""Mediterranean slipper lobster (Scyllarides latus): model, texture and animations.

    python tools/species/mediterranean_slipper_lobster.py            writes the three asset files
    python tools/species/mediterranean_slipper_lobster.py --layout   writes a texture that shows the layout instead

An adult of 32 cm from the front edge of its shovels to the end of the tail fan at real size, 16 units to the block, so 5.12
units. It stands on the ground, y = 0. Its second antennae are no whips but two pairs of broad, flat plates that slope down to
the ground ahead of the head; only the short first antennae between them are thin. It has no claws, only five pairs of short,
stout walking legs. The shell is a vaulted box, hardly narrower at either end, with a blunt edge low down each side.

All measures below are shares of that length: x to the side, y up, and z from the front edge of the shovels backwards; `place`
turns them into units of the model. Limbs are chains of stiff pieces: the animations say where the feet are, and `Leg.solve`
finds the joints. The rings of the tail overlap like roof tiles and are hinged just under the back, so that they stay closed
there when the tail curls under the body. The fan hangs down behind, as it does in an animal that is not fleeing.

The sexes look alike from above: only the feet of the last pair of legs and the openings beneath differ.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "mediterranean_slipper_lobster"
WIDTH, HEIGHT = 512, 256
LENGTH = 5.12
DENSITY = 300               # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return LENGTH * np.array([x, y, z - 0.5])


def flipped(p, side):
    return np.asarray(p, float) * (side, 1, 1)


def add_pair(mesh, island, points, uvs, attrs=None, inside=None, outward=None, far=False):
    """A face and its mirror image, which shows the same texels."""
    for side in (1, -1):
        mesh.add([place(*flipped(p, side)) for p in points], uvs, island=island, attrs=attrs, mirrored=far or side < 0,
                 inside=None if inside is None else place(*inside), outward=None if outward is None else flipped(outward, side))


def arcs(ring):
    """How far from the middle of the back each point of a half ring lies, along the skin."""
    ring = np.asarray(ring, float)
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))])


# Small parts of one colour or a simple run of colours: corner and size on the texture.
PATCHES = {"eye": (494, 3, 14, 14), "spike": (482, 3, 8, 14), "thread": (376, 3, 100, 6), "jaw": (468, 22, 12, 44), "paddle": (484, 22, 12, 18)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


# ---------------------------------------------------------------------------------------------
# Carapace: half rings from the middle of the back over the shoulder to the blunt edge of the side, then in beneath.

AXIS = 0.170                # height of its middle
EDGE, LOW = 0.140, 0.092    # height of the side edge and of the flat underside


def shell_ring(z, wide, top, edge=EDGE, low=LOW):
    high = top - edge
    return [(0, top, z), (0.32 * wide, top - 0.05 * high, z), (0.68 * wide, top - 0.20 * high, z), (0.90 * wide, top - 0.50 * high, z),
            (wide, edge, z), (0.87 * wide, edge - 0.024, z), (0.58 * wide, low, z), (0, low, z)]


SHELL = np.array([shell_ring(0.238, 0.140, 0.190, 0.130, 0.104), shell_ring(0.285, 0.148, 0.232, 0.136, 0.096), shell_ring(0.345, 0.150, 0.262),
                  shell_ring(0.425, 0.149, 0.280), shell_ring(0.465, 0.147, 0.273), shell_ring(0.545, 0.147, 0.280), shell_ring(0.605, 0.136, 0.264)])
SHELL_CORNER, FACE_CORNER = (3 - 0.238 * DENSITY, 3), (300, 68)
GROOVE_AT = 0.462           # where the groove crosses the back


def shell_uv(z, s):
    return SHELL_CORNER[0] + z * DENSITY, SHELL_CORNER[1] + s * DENSITY


def add_shell(mesh, rings=range(7), points=range(8), far=False):
    rings, points = list(rings), list(points)
    for i, j in zip(rings, rings[1:]):
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            attrs = [(SHELL[a][b][2], arcs(SHELL[a])[b], SHELL[a][b][1], b) for a, b in corners]
            add_pair(mesh, "shell", [SHELL[a][b] for a, b in corners], [shell_uv(at[0], at[1]) for at in attrs], attrs, inside=(0, AXIS, SHELL[[i, j], :, 2].mean()), far=far)
    a = SHELL[0]
    for face in ([(0, 2, 4, 7)] if far else [(0, 1, 2, 7), (2, 3, 6, 7), (3, 4, 5, 6)]):
        face = [a[k] for k in face]
        add_pair(mesh, "face", face, [(FACE_CORNER[0] + p[0] * DENSITY, FACE_CORNER[1] + (0.200 - p[1]) * DENSITY) for p in face], [(p[0], p[1]) for p in face],
                 outward=(0, 0, -1), far=far)


def on_shell(z, k):
    """A point of the carapace, `k` points down its side, and the direction away from the shell there."""
    low = int(min(np.floor(k), 6))
    line_ = SHELL[:, low] + (k - low) * (SHELL[:, low + 1] - SHELL[:, low])
    p = np.array([np.interp(z, line_[:, 2], line_[:, c]) for c in range(3)])
    before, after = (np.array([np.interp(z, SHELL[:, n, 2], SHELL[:, n, c]) for c in range(3)]) for n in (low, low + 1))
    across = after - before
    return p, unit((-across[1], across[0], 0)) if k else np.array([0, 1.0, 0])


# The largest knobs, which are modelled: a row along the middle of the forehead, one before each eye, and the front corners.
KNOBS = [(0.262, 0, 1.0), (0.305, 0, 1.25), (0.362, 0, 1.0), (0.250, 1.35, 0.95), (0.262, 2.75, 1.0), (0.252, 4.0, 1.15)]


def add_spike(mesh, foot, out, ahead, wide, long, high, side):
    """A blunt knob, longer than wide: three faces to a point."""
    foot, out, ahead = np.asarray(foot, float), unit(out), unit(ahead)
    across = unit(np.cross(out, ahead))
    left, right, back = foot + wide * across + 0.25 * long * ahead, foot - wide * across + 0.25 * long * ahead, foot - 0.9 * long * ahead
    tip, middle = foot - 0.15 * long * ahead + high * out, foot - 0.1 * long * ahead + 0.2 * high * out
    for a, b in ((left, back), (back, right), (right, left)):
        mesh.add([place(*flipped(p, side)) for p in (a - 0.004 * out, b - 0.004 * out, tip)], patch("spike", [(0, 1), (1, 1), (0.5, 0)]),
                 inside=place(*flipped(middle, side)), island="spike", mirrored=True)


def ring_about(point, along, radius, turns):
    """`turns` in degrees from the upper side towards the right as seen along the limb."""
    along = unit(along)
    up = unit(np.array([0, 1.0, 0]) - along * along[1])
    across = np.cross(along, up)
    return np.array([point + radius * (np.cos(t) * up + np.sin(t) * across) for t in np.radians(turns)])


EYE_AT = 0.284, 2.62        # as in `on_shell`


def add_eye(mesh, side, far=False):
    """A small dark dome that looks out of its socket at the corner of the forehead."""
    foot, out = on_shell(*EYE_AT)
    out = unit(out + (0, 0, -0.25))
    turns = range(45, 405, 90) if far else range(0, 360, 60)
    foot, out = place(*flipped(foot, side)), flipped(out, side)
    n, inner = len(turns), foot - 0.05 * out
    low, high = (ring_about(foot + up * LENGTH * out, out, r * LENGTH, turns) for up, r in ((-0.003, 0.0155), (0.0105, 0.0095)))
    if far:
        mesh.add(ring_about(foot + 0.006 * LENGTH * out, out, 0.021 * LENGTH, turns), patch("eye", [(0.05, 0.0), (0.95, 0.0), (0.95, 0.42), (0.05, 0.42)]), outward=out, island="eye", mirrored=True)
        return
    for i in range(n):
        j = (i + 1) % n
        mesh.add([low[i], low[j], high[j], high[i]], patch("eye", [(0, 0.9), (1, 0.9), (0.8, 0.5), (0.2, 0.5)]), inside=inner, island="eye", mirrored=True)
    for four, places in (((0, 1, 2, 3), [(0.5, 0), (1, 0.12), (1, 0.32), (0.5, 0.42)]), ((3, 4, 5, 0), [(0.5, 0.42), (0, 0.32), (0, 0.12), (0.5, 0)])):
        mesh.add([high[k] for k in four], patch("eye", places), outward=out, island="eye", mirrored=True)


# ---------------------------------------------------------------------------------------------
# The shovels: the second antenna is a large plate and, half under its front edge, a rounder one. Both are drawn in one sloping
# plane: (to the side, ahead, above the plane), measured from the middle of the front edge of the shell.

SHOVEL_ROOT = np.array([0, 0.184, 0.2440])
SHOVEL_DOWN, SHOVEL_ROLL = np.radians(28), np.radians(20)


def shovel_point(u, v, h):
    ahead = np.array([0, -np.sin(SHOVEL_DOWN), -np.cos(SHOVEL_DOWN)])
    aside = np.array([np.cos(SHOVEL_ROLL), -np.sin(SHOVEL_ROLL), 0])
    over = unit(np.cross(aside, ahead))
    over = over if over[1] > 0 else -over
    return SHOVEL_ROOT + u * aside + v * ahead + h * over


#            outline from the inner root outwards and round; ridge; faces above (negative: points of the ridge); faces below
PLATE_ONE = ([(0.026, -0.006), (0.100, -0.012), (0.150, -0.004), (0.172, 0.055), (0.170, 0.115), (0.143, 0.172), (0.085, 0.150), (0.024, 0.140), (0.020, 0.070)],
             [(0.066, 0.022, 0.026), (0.102, 0.122, 0.022)], [(-1, 8, 0, 1), (-1, 1, 2, -2), (-2, 2, 3, 4), (-2, 4, 5), (-2, 5, 6), (-2, 6, 7, -1), (-1, 7, 8)],
             [(0, 1, 2, 3), (0, 3, 4, 8), (8, 4, 5, 7), (5, 6, 7)])
PLATE_TWO = ([(0.034, 0.118), (0.017, 0.160), (0.019, 0.212), (0.043, 0.258), (0.082, 0.2765), (0.119, 0.264), (0.143, 0.226), (0.140, 0.172), (0.112, 0.118)],
             [(0.080, 0.200, 0.013)], [(-1, 0, 1, 2), (-1, 2, 3, 4), (-1, 4, 5, 6), (-1, 6, 7, 8), (-1, 8, 0)], [(0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 5, 6), (3, 4, 5)])
PLATE_CORNERS = {"shovel": ((172, 166), PLATE_ONE, 0.0), "blade": ((230, 166), PLATE_TWO, -0.006)}
JOINT = shovel_point(0.080, 0.140, -0.002)


def add_plate(mesh, name, side, far=False):
    corner, (outline, ridge, above, below), sink = PLATE_CORNERS[name]
    top = max(v for _, v in outline)

    def add(faces, outward, mirrored):
        for face in faces:
            flat = [outline[k] + (0,) if k >= 0 else ridge[-k - 1] for k in face]
            if newell([place(*flipped(shovel_point(*p), side)) for p in flat]) @ outward < 0:
                flat = flat[:1] + flat[:0:-1]  # the first corner stays first: from there the game cuts a bent face in two
            mesh.add([place(*flipped(shovel_point(u, v, h + sink), side)) for u, v, h in flat], [(corner[0] + u * DENSITY, corner[1] + (top - v) * DENSITY) for u, v, _ in flat],
                     island=name, attrs=[(u, v) for u, v, _ in flat], mirrored=mirrored)
    if far:
        add([(1, 2, 3, 0), (0, 3, 4, 7), (4, 5, 7)] if name == "shovel" else [(0, 1, 7, 8), (1, 3, 5, 7), (3, 4, 5)], (0, 1, 0), True)
    else:
        add(above, (0, 1, 0), side < 0)
        add(below, (0, -1, 0), True)


#                stalk of three pieces, rising between the shovels, and the two short whips
ANTENNULE = [np.array(p) for p in ((0.013, 0.160, 0.244), (0.016, 0.158, 0.150), (0.021, 0.196, 0.070))]
FORKS = [np.array(p) for p in ((0.050, 0.252, 0.034), (0.032, 0.206, 0.008))]


def add_antennule(mesh, far, side):
    points = [place(*flipped(p, side)) for p in ANTENNULE]
    rings = [ring_about(p, d, r * LENGTH, (0, 120, 240)) for p, d, r in zip(points, (points[1] - points[0], points[2] - points[0], points[2] - points[1]), (0.0085, 0.0080, 0.0060))]
    marks = (0, 0.40, 0.76)
    for i in range(2):
        for k in range(3):
            m = (k + 1) % 3
            mesh.add([rings[i][k], rings[i + 1][k], rings[i + 1][m], rings[i][m]], patch("thread", [(marks[i], 0), (marks[i + 1], 0), (marks[i + 1], 1), (marks[i], 1)]),
                     inside=(points[i] + points[i + 1]) / 2, island="thread", mirrored=True)
    for end in FORKS:
        end = place(*flipped(end, side))
        for k, m in ((0, 1), (0, 2)):
            mesh.add([rings[2][k], rings[2][m], end], patch("thread", [(marks[2], 0), (marks[2], 1), (1, 0.5)]), outward=(0, 1, 0), island="thread", mirrored=True)
    half = np.array([0.008 * LENGTH, 0, 0])
    far.add([points[1] - half, points[2] - half, points[2] + half, points[1] + half], patch("thread", [(0.4, 0), (0.7, 0), (0.7, 1), (0.4, 1)]), outward=(0, 1, 0), island="thread", mirrored=True)
    far.add([points[2] - half, points[2] + half, place(*flipped(sum(FORKS) / 2, side))], patch("thread", [(0.76, 0), (0.76, 1), (1, 0.5)]), outward=(0, 1, 0), island="thread", mirrored=True)


def add_jaws(mesh):
    """The outermost pair of mouthparts: like a short leg, folded forwards under the head."""
    for _, side in SIDES:
        rows = [[(0.008, 0.100, 0.340), (0.042, 0.100, 0.340), (0.026, 0.078, 0.335)], [(0.008, 0.112, 0.245), (0.036, 0.114, 0.245), (0.024, 0.092, 0.242)]]
        rows = [[place(*flipped(p, side)) for p in row] for row in rows]
        tip = place(*flipped((0.016, 0.096, 0.216), side))
        for k, m in ((1, 2), (2, 0)):
            mesh.add([rows[0][k], rows[0][m], rows[1][m], rows[1][k]], patch("jaw", [(0, 1), (1, 1), (1, 0.42), (0, 0.42)]), outward=((1 if k == 1 else -1) * side, -0.8, 0), island="jaw", mirrored=True)
        for k, m in ((0, 1), (1, 2), (2, 0)):
            mesh.add([rows[1][k], rows[1][m], tip], patch("jaw", [(0, 0.4), (1, 0.4), (0.5, 0)]), inside=np.mean([*rows[1], tip], axis=0), island="jaw", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Tail: six rings, three on each bone, and the fan. For each border between two rings where it lies, half its width and
# the height of its back.

RINGS = np.array([(0.603, 0.124, 0.262), (0.646, 0.129, 0.267), (0.689, 0.128, 0.265), (0.732, 0.123, 0.257), (0.774, 0.116, 0.243), (0.815, 0.107, 0.223), (0.862, 0.094, 0.193)])
OVERLAP, TUCKED = 0.018, 0.94
RING_CORNER, RING_STEP, RING_LONG, UNDER_CORNER = (120, 3), 24, 22, (120, 78)
PLATE = 0.160               # how far the pointed side plates hang below the back


def ring_points(i, front):
    """Half a ring: middle of the back, two points on its round shoulder, side, and the line from which the pointed side plates are cut."""
    z, w, top = RINGS[i]
    if front:
        z, w, top = z - OVERLAP, w * TUCKED, top - (0.014 if i == 0 else 0.010)
    low = top - PLATE * (0.95 if front else 1) * np.interp(i, (4, 6), (1, 0.80))
    return np.array([(0, top, z), (0.50 * w, top - 0.018, z), (0.86 * w, top - 0.052, z), (w, top - 0.096, z), (1.07 * w, low, z)])


def add_ring(mesh, first, last, points=(0, 1, 2, 3, 4), far=False):
    front, back = ring_points(first, True), ring_points(last, False)
    if far:  # three rings in one
        front = front + (0, 0, OVERLAP)
    for k, m in zip(points, points[1:]):
        # the picture runs evenly round the ring, so that the borders between its stripes stay level
        s = 0.5 * (arcs(front) + arcs(back))
        attrs = [(first, 0, s[k], k), (last - 1, 1, s[k], k), (last - 1, 1, s[m], m), (first, 0, s[m], m)]
        middle = (front.mean(axis=0) + back.mean(axis=0)) / 2 * (0, 1, 1)
        uvs = [(RING_CORNER[0] + ring * RING_STEP + t * RING_LONG, RING_CORNER[1] + v * DENSITY) for ring, t, v, _ in attrs]
        add_pair(mesh, "tail", [front[k], back[k], back[m], front[m]], uvs, attrs, inside=middle, far=far)


def add_under(mesh, first, last):
    ends = [RINGS[first], RINGS[last]]
    points = [(0, ends[0][2] - 0.128, ends[0][0] - 0.01), (0, ends[1][2] - 0.110, ends[1][0]), (0.95 * ends[1][1], ends[1][2] - 0.098, ends[1][0]), (0.92 * ends[0][1], ends[0][2] - 0.112, ends[0][0] - 0.01)]
    add_pair(mesh, "under", points, [(UNDER_CORNER[0] + (z - 0.585) * DENSITY, UNDER_CORNER[1] + x * DENSITY) for x, _, z in points], [(z, x) for x, _, z in points], outward=(0, -1, 0))
    for i in range(first, last):  # a small swimming leg on each side of every ring but the first
        if i:
            z, w, top = RINGS[i] + 0.5 * (RINGS[min(i + 1, 6)] - RINGS[i])
            y = top - 0.108
            add_pair(mesh, "paddle", [(0.30 * w, y, z - 0.010), (0.80 * w, y, z - 0.010), (0.74 * w, y - 0.034, z + 0.024), (0.36 * w, y - 0.032, z + 0.028)], patch("paddle", [(0, 0), (1, 0), (1, 1), (0, 1)]), outward=(0, -1, -0.5), far=True)


# Plates of the fan: corner on the texture, and rows of the plate from its root over its middle to its end, each from the inner
# edge to the outer one. They bend down behind.
FAN = {"telson": ((290, 166), [[(0, 0.182, 0.842), (0.060, 0.172, 0.842)], [(0, 0.122, 0.930), (0.064, 0.112, 0.926)], [(0, 0.040, 0.975), (0.056, 0.036, 0.966)]]),
       "inner": ((312, 166), [[(0.030, 0.164, 0.850), (0.056, 0.166, 0.846), (0.078, 0.150, 0.838)], [(0.044, 0.108, 0.938), (0.082, 0.108, 0.930), (0.112, 0.092, 0.910)],
                              [(0.034, 0.024, 1.000), (0.074, 0.024, 0.990), (0.112, 0.020, 0.960)]]),
       "outer": ((346, 166), [[(0.052, 0.154, 0.850), (0.080, 0.150, 0.838), (0.092, 0.132, 0.826)], [(0.076, 0.098, 0.926), (0.114, 0.094, 0.908), (0.138, 0.074, 0.880)],
                              [(0.086, 0.020, 0.974), (0.126, 0.018, 0.948), (0.150, 0.016, 0.910)]])}


def add_fan(mesh, far=False):
    for name, (corner, rows) in FAN.items():
        rows = np.array(rows)
        count = rows.shape[1]
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rows.mean(axis=1), axis=0), axis=1))])
        wide = np.linalg.norm(rows[:, -1] - rows[:, 0], axis=1)
        middle = 0 if name == "telson" else wide.max() / 2

        def spot(i, k):
            share = k / (count - 1)
            return corner[0] + (middle + (share - (0 if name == "telson" else 0.5)) * wide[i]) * DENSITY, corner[1] + way[i] * DENSITY
        across = [0, count - 1] if far else range(count)
        for i in range(2):
            for k, m in zip(across, across[1:]):
                ends = [(i, k), (i, m), (i + 1, m), (i + 1, k)]
                add_pair(mesh, name, [rows[e] for e in ends], [spot(*e) for e in ends], [(way[a] / way[2], b / (count - 1)) for a, b in ends], outward=(0, 1, 0.8), far=far)


# ---------------------------------------------------------------------------------------------
# Legs.

def add_tube(mesh, island, rings, spots, corner, breadth, first, far=False):
    """Skin over rings of three corners, the first of them the upper edge. `spots` says how far along the limb
    each ring lies on the texture; across, the picture runs from the upper edge to the lower one, the same on both sides."""
    faces = [(0, 1, 0, 0.9), (0, 2, 0, 0.9)] if far else [(0, 1, 0, 0.8), (1, 2, 0.8, 1), (2, 0, 0.8, 0)]
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for number, (k, m, q, r) in enumerate(faces):
            ends = [(i, k, q), (i + 1, k, q), (i + 1, m, r), (i, m, r)]
            mesh.add([rings[a][c] for a, c, _ in ends], [(corner[0] + spots[a] * DENSITY, corner[1] + v * breadth) for a, _, v in ends], inside=middle, island=island,
                     attrs=[(spots[a], v) for a, _, v in ends], mirrored=bool(not first or number >= 2 or far))


#        hip                    knee                   foot
LEGS = {1: ((0.062, 0.093, 0.345), (0.146, 0.118, 0.288), (0.186, 0, 0.246)),
        2: ((0.068, 0.092, 0.400), (0.172, 0.124, 0.368), (0.222, 0, 0.346)),
        3: ((0.070, 0.092, 0.452), (0.180, 0.126, 0.450), (0.234, 0, 0.452)),
        4: ((0.068, 0.092, 0.504), (0.170, 0.122, 0.530), (0.220, 0, 0.558)),
        5: ((0.060, 0.092, 0.550), (0.146, 0.114, 0.604), (0.184, 0, 0.654))}
STOUT = {1: 1.36, 2: 1.26, 3: 1.16, 4: 1.14, 5: 1.06}
LEG_BREADTH = 14
UPPER_LONG, LOWER_SPOTS = 0.125, (0.0, 0.040, 0.105, 0.150)
LEG_CORNERS = {n: ((3, 126 + 18 * (n - 1)), (46, 126 + 18 * (n - 1))) for n in LEGS}


class Leg:
    def __init__(self, number, side):
        self.number, self.side = number, side
        self.hip, self.knee, self.foot = (place(*flipped(p, side)) for p in LEGS[number])
        a, b = self.knee - self.hip, self.foot - self.knee
        self.thigh, self.shin = np.linalg.norm(a), np.linalg.norm(b)
        self.hinge = unit(np.cross(a, b))
        self.name = f"leg_{'right' if side > 0 else 'left'}_{number}"

    def solve(self, foot, hip):
        """How thigh and shin are turned, in the space of the model, when the foot stands there."""
        way = foot - hip
        far = min(np.linalg.norm(way), 0.995 * (self.thigh + self.shin))
        e = unit(way)
        rest = self.foot - self.hip
        yaw = np.arctan2(way[2], way[0]) - np.arctan2(rest[2], rest[0])
        n = about((0, -1, 0), np.degrees(yaw)) @ self.hinge
        n = unit(n - e * np.dot(e, n))
        cos = np.clip((self.thigh ** 2 + far ** 2 - self.shin ** 2) / (2 * self.thigh * far), -1, 1)
        knee = self.thigh * (cos * e + np.sqrt(1 - cos ** 2) * np.cross(e, n))
        shin = far * e - knee
        return frame(knee, n) @ frame(self.knee - self.hip, self.hinge).T, frame(shin, n) @ frame(self.foot - self.knee, self.hinge).T


def add_leg(model, leg):
    up, s = np.array([0, 1.0, 0]), LENGTH
    a, b = unit(leg.knee - leg.hip), unit(leg.foot - leg.knee)
    bow = np.cross(leg.hinge, b)
    bow = bow if bow[1] > 0 else -bow
    stout = STOUT[leg.number]

    def wedge(point, along, over, high, wide):
        over = unit(over - along * np.dot(over, along))
        side = np.cross(along, over)
        high, wide = high * s * stout, wide * s * stout
        return np.array([point + high * over, point + wide * side - 0.8 * high * over, point - wide * side - 0.8 * high * over])
    upper = [wedge(leg.hip, a, up, 0.0150, 0.0135), wedge(leg.knee + 0.003 * s * a, a, up, 0.0165, 0.0140)]
    # the short wrist bends with the shin, which is a little bowed and ends in a plain point
    lower = [wedge(leg.knee - 0.008 * s * b, unit(a + 1.2 * b), bow, 0.0170, 0.0145), wedge(leg.knee + 0.23 * leg.shin * b + 0.008 * s * bow, b, bow, 0.0125, 0.0110),
             wedge(leg.knee + 0.70 * leg.shin * b + 0.008 * s * bow, b, bow, 0.0125, 0.0105)]
    thigh, shin = model.bone(leg.name, "body", leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    corners, own = LEG_CORNERS[leg.number], leg.side > 0
    islands = f"upper_{leg.number}", f"lower_{leg.number}"
    add_tube(thigh, islands[0], upper, (0.0, UPPER_LONG), corners[0], LEG_BREADTH, own)
    tip = np.repeat([leg.foot], 3, axis=0)
    add_tube(shin, islands[1], lower + [tip], LOWER_SPOTS, corners[1], LEG_BREADTH, own)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    add_tube(thigh, islands[0], upper, (0.0, UPPER_LONG), corners[0], LEG_BREADTH, False, far=True)
    blunt = leg.foot + 0.35 * (lower[2] - lower[2].mean(axis=0)) + (0, 0.004 * s, 0)  # a point would vanish from afar
    add_tube(shin, islands[1], [lower[0], blunt], (0.0, LOWER_SPOTS[-1]), corners[1], LEG_BREADTH, False, far=True)


BODY = place(0, 0.175, 0.42)     # what the body turns about
HINGES = {"tail_1": (0, 0.232, 0.603), "tail_2": (0, 0.225, 0.728), "tail_fan": (0, 0.176, 0.850)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    far = model.far["body"] = Mesh()
    add_shell(body)
    add_jaws(body)
    add_shell(far, (0, 1, 3, 6), (0, 2, 3, 4, 6, 7), far=True)
    for z, k, size in KNOBS:
        for _, side in SIDES if k else SIDES[1:]:
            foot, out = on_shell(z, k)
            ahead = (0, 0.1, -1) if k < 4 else (0.25, 0.1, -1)
            add_spike(body, foot, out, ahead, 0.0160 * size, 0.018 * size, 0.0090 * size, side)
    for bone, parent, first, last in (("tail_1", "body", 0, 3), ("tail_2", "tail_1", 3, 6)):
        mesh, far = model.bone(bone, parent, place(*HINGES[bone])), model.far.setdefault(bone, Mesh())
        for i in range(first, last):
            add_ring(mesh, i, i + 1)
        add_under(mesh, first, last)
        add_ring(far, first, last, (0, 1, 2, 3, 4), far=True)
    add_fan(model.bone("tail_fan", "tail_2", place(*HINGES["tail_fan"])))
    add_fan(model.far.setdefault("tail_fan", Mesh()), far=True)
    for name, side in SIDES:
        add_eye(model.bone(f"eye_{name}", "body", place(*flipped(on_shell(*EYE_AT)[0], side))), side)
        add_eye(model.far.setdefault(f"eye_{name}", Mesh()), side, far=True)
        root = f"antenna_{name}"
        for bone, parent, at, plate in ((root, "body", SHOVEL_ROOT + (0.080, -0.018, 0.004), "shovel"), (f"{root}_tip", root, JOINT, "blade")):
            add_plate(model.bone(bone, parent, place(*flipped(at, side))), plate, side)
            add_plate(model.far.setdefault(bone, Mesh()), plate, side, far=True)
        add_antennule(model.bone(f"antennule_{name}", "body", place(*flipped(ANTENNULE[0], side))), model.far.setdefault(f"antennule_{name}", Mesh()), side)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

BROWN = [(88, 68, 52), (105, 82, 61), (121, 96, 70), (136, 110, 79), (150, 124, 89)]
RUST = (122, 68, 46)
STOPS = [0.05, 0.30, 0.52, 0.76, 0.98]
OCHRE, GOLD, ORANGE = (184, 156, 106), (208, 172, 108), (216, 104, 42)
VIOLET, BLUE, DUSK = (106, 78, 142), (84, 78, 176), (58, 42, 84)


def line(x, y, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, y, points)[0])


def grains(x, y, seed):
    """The fine, dense grain of the skin: how much a texel belongs to a pale grain, and to a dark pit. Grains are one or two
    texels large and lie without order, thicker in some places than in others."""
    column, row = np.floor(x * DENSITY), np.floor(y * DENSITY)
    dense = 0.12 * (noise(column / 7, row / 7, seed + 3) - 0.5)
    chance, beside, above = (cell_random(column - a, row - b, seed) for a, b in ((0, 0), (1, 0), (0, 1)))
    pale = np.where(chance > 0.80 - dense, 0.55 + 2.2 * (chance - 0.80), 0.0)
    pale = np.maximum(pale, 0.60 * ((beside > 0.93) | (above > 0.95)))
    return np.clip(pale, 0, 1), ((chance < 0.16) & (pale == 0)) * 1.0


def shell_colour(x, y, seed, red=0.0, violet=0.0, pale=0.0, light=0.0):
    """Grey-brown with ochre grains, in large soft clouds and patches of rust. `red`, `violet` and `pale` tell where the ground has
    other colours; `light` turns it golden, where the game's shading leaves the skin dark."""
    cloud = 0.6 * noise(x * 13 + 3, y * 13, seed) + 0.4 * noise(x * 32, y * 32 + 7, seed + 1)
    rust = step(0.50, 0.85, 0.65 * noise(x * 15 + 6, y * 15 + 2, seed + 4) + 0.35 * noise(x * 40, y * 40, seed + 5))
    colour = ramp(0.50 + 0.85 * (cloud - 0.5), STOPS, BROWN)
    colour = mix(colour, RUST, 0.75 * rust * (1 - 0.6 * np.asarray(pale)))
    colour = mix(colour, (124, 48, 38), 0.42 * red)
    colour = mix(colour, VIOLET, 0.30 * violet)
    colour = mix(colour, (176, 146, 98), 0.45 * pale)
    colour = mix(colour, (240, 202, 134), 0.90 * light)
    dots, pits = grains(x, y, seed + 2)
    colour = mix(colour, mix(np.full((*np.shape(x), 3), OCHRE), (252, 228, 172), light), 0.50 * dots)
    return mix(colour, colour * 0.84, pits)


EYE_SPOT = EYE_AT[0], float(np.interp(EYE_AT[1], range(8), arcs(SHELL[1])))


def paint_shell(m):
    """The vault of the back above, golden skin with brown dots beneath the edge of the side."""
    z, s, k = m[..., 0], m[..., 1], m[..., 3]
    groove = GROOVE_AT - 0.55 * np.clip(s - 0.035, 0, 0.09) + 0.010 * (noise(s * 30, z * 0 + 2, 9) - 0.5)
    red = step(0.034, 0.016, np.hypot(0.8 * (z - 0.535), s)) + 0.8 * step(0.020, 0.008, np.hypot(0.5 * (z - 0.40), s)) + 0.35 * (noise(z * 20, s * 20, 14) > 0.68)
    violet = 0.55 * step(0.60, 0.80, noise(z * 17 + 9, s * 17, 15)) + 0.4 * step(3.55, 3.95, k)
    pale = step(0.268, 0.242, z) + 0.95 * step(0.58, 0.74, noise(z * 15 + 4, s * 15 + 2, 16)) + 0.5 * step(0.026, 0.010, np.abs(z - groove - 0.024))
    colour = shell_colour(z, s, 5, np.clip(red, 0, 1), np.clip(violet, 0, 1), np.clip(pale, 0, 1), step(2.75, 3.25, k))
    # form: the grooves that part the regions of the back, and the shade over the edge of the side
    colour = mix(colour, (82, 44, 40), 0.30 * step(0.012, 0.003, np.abs(z - groove)) * step(0.17, 0.13, s))
    colour = mix(colour, (82, 44, 40), 0.15 * line(z, s, [(0.330, 0.052), (0.440, 0.060), (0.590, 0.068)], 0.012))
    colour = mix(colour, (186, 134, 82), 0.30 * step(3.35, 3.85, k) * step(4.0, 3.9, k))
    # socket: violet-blue round the eye, then a broken orange ring
    away = np.hypot(z - EYE_SPOT[0], s - EYE_SPOT[1])
    turn = np.arctan2(s - EYE_SPOT[1], z - EYE_SPOT[0])
    colour = mix(colour, (224, 132, 58), 0.80 * step(0.034, 0.029, away) * (noise(turn * 1.6 + 9, away * 0 + 1, 17) > 0.42))
    colour = mix(colour, (64, 48, 118), 0.92 * step(0.0265, 0.0225, away))
    colour = mix(colour, ORANGE, 0.75 * line(z, s, [(0.238, 0.106), (0.252, 0.124), (0.256, 0.140)], 0.009))
    # below the edge
    beneath = step(3.98, 4.06, k)
    dots, pits = grains(z, s, 18)
    skin = mix(np.full((*z.shape, 3), GOLD), (186, 146, 90), noise(z * 18, s * 18, 10))
    skin = mix(skin, (232, 202, 142), 0.45 * dots)
    skin = mix(skin, (150, 106, 66), 0.45 * pits * step(6.2, 5.6, k))
    skin = mix(skin, (222, 178, 124), 0.55 * step(5.7, 6.2, k))
    for at in (0.345, 0.400, 0.452, 0.504, 0.550):
        skin = mix(skin, (150, 90, 60), 0.60 * step(5.6, 6.1, k) * step(0.009, 0.003, np.abs(z - at - 0.024)))
    colour = mix(colour, skin, beneath)
    colour = mix(colour, (112, 84, 142), 0.55 * step(0.14, 0.05, np.abs(k - 4.0)) * (np.floor(z / 0.0135) % 2 == 0))  # teeth of the edge
    # hind edge: a dark furrow and a pale fringe
    colour = mix(colour, (92, 46, 40), 0.50 * step(0.008, 0.003, np.abs(z - 0.588)) * (1 - beneath))
    return mix(colour, (214, 166, 106), 0.45 * step(0.594, 0.599, z) * (1 - beneath))


def paint_face(m):
    """Behind the roots of the antennae: dark, orange where the joints lie, pale below."""
    x, y = m[..., 0], m[..., 1]
    colour = shell_colour(x, y, 21, 0, 0, 0.6)
    colour = mix(colour, ORANGE, 0.50 * step(0.55, 0.72, noise(x * 45, y * 60, 23)) * step(0.13, 0.15, y))
    return mix(colour, (190, 144, 94), 0.7 * step(0.128, 0.112, y))


def free_edge(u, v, name):
    """How far inside the outline of a plate a texel lies, and where along the outline; the hidden root counts as far inside."""
    outline = PLATE_CORNERS[name][1][0]
    chain = outline[1:] + outline[:1] if name == "shovel" else outline
    chain = chain[1:] if name == "shovel" else chain
    away, share = polyline_distance(u, v, chain)
    return away, share * (len(chain) - 1)


def paint_plate(name):
    def painter(m):
        """As the shell, paler, with a violet-blue rim that is notched all round."""
        u, v = m[..., 0], m[..., 1]
        away, share = free_edge(u, v, name)
        first = name == "shovel"
        broad = 0.012 if first else 0.020
        front = step(0.13, 0.27, v)
        colour = shell_colour(u + 0.3, v, 41 if first else 47, 0.0, 0.25 * front, 0.65 + 0.7 * (noise(u * 18, v * 18, 44) - 0.5))
        if first:  # the ridge from the root to the front corner, orange at the joints
            ridge = line(u, v, [(0.040, 0.012), (0.066, 0.040), (0.100, 0.122), (0.143, 0.165)], 0.014)
            colour = mix(colour, (222, 172, 112), 0.42 * ridge)
            for points, wide in (([(0.034, 0.024), (0.072, 0.012), (0.104, 0.006)], 0.011), ([(0.036, 0.118), (0.062, 0.126)], 0.010), ([(0.088, 0.112), (0.100, 0.128)], 0.007)):
                colour = mix(colour, ORANGE, 0.72 * line(u, v, points, wide))
            colour = mix(colour, (86, 46, 42), 0.35 * line(u, v, [(0.030, 0.100), (0.075, 0.108)], 0.008))
        else:  # in the shade of the first plate, and fine lines that spread to the rim
            colour = mix(colour, (76, 42, 44), 0.55 * step(0.165, 0.142, v - 0.10 * np.clip(u - 0.08, 0, 1)))
            rays = 0.5 + 0.5 * np.sin(17 * np.arctan2(u - 0.080, v - 0.090))
            colour = mix(colour, (104, 78, 70), 0.20 * rays * step(0.05, 0.02, away))
        colour = mix(colour, (112, 82, 136), 0.60 * step(2.0 * broad, broad, away))
        colour = mix(colour, (92, 80, 166), 0.80 * step(broad, 0.55 * broad, away))
        wave = np.sin(2 * np.pi * share * (2.0 if first else 1.6)) + 0.6 * np.sin(2 * np.pi * share * 3.3 + 1)
        colour = mix(colour, (140, 126, 190), 0.50 * step(0.0070, 0.0040, away))
        return colour, away > 0.0022 + 0.0022 * wave
    return painter


def paint_tail(m):
    """Like the back; each ring smooth and dark where it slides under the one before, the first with its red band."""
    ring, t, s, k = np.rint(m[..., 0]).astype(int), m[..., 1], m[..., 2], m[..., 3]
    along = (ring + t) * RING_LONG / DENSITY
    violet = 0.35 * step(0.62, 0.80, noise(along * 20, s * 20, 35)) 
    red = step(0.030, 0.012, s) * step(0.40, 0.62, t)
    colour = shell_colour(along, s, 31, red, np.clip(violet, 0, 1), 0.8 * step(0.48, 0.70, noise(along * 16, s * 16 + 5, 36)), 0.85 * step(1.85, 2.5, k))
    colour = mix(colour, (176, 138, 88), 0.38 * step(0.0085, 0.003, s) * step(0.36, 0.55, t))  # the low ridge of the middle
    # the part that slides, a furrow, and the pale fringe behind
    first = ring == 0
    smooth = step(0.24, 0.14, t) * (~first) + step(0.66, 0.60, t) * first
    band = mix(np.full((*t.shape, 3), (80, 54, 42)), (120, 86, 60), step(0.10, 0.40, t))
    blotch = noise(along * 60, s * 34, 37)
    crimson = mix(mix(np.full((*t.shape, 3), (124, 20, 24)), (150, 34, 28), step(0.4, 0.6, blotch)), (226, 116, 44), 0.85 * step(0.66, 0.74, blotch))
    crimson = mix(crimson, band, step(1.75, 2.3, k))
    colour = mix(colour, np.where(first[..., None], crimson, band), np.where(first, 0.82, 0.40) * smooth)
    colour = mix(colour, (70, 32, 32), np.where(first, 0.45, 0.20) * step(0.075, 0.03, np.abs(t - np.where(first, 0.64, 0.24))) * step(3.2, 2.8, k))
    colour = mix(colour, (204, 158, 104), 0.50 * step(0.90, 0.96, t))
    # side plates: each a blunt point that leans back, with an orange streak and blue specks at the rim
    colour = mix(colour, (212, 128, 62), 0.55 * step(0.17, 0.06, np.abs(t - 0.52 - 0.12 * (k - 3))) * step(2.85, 3.1, k))
    reach = np.where(t < 0.66, (t - 0.04) / 0.62, (1.03 - t) / 0.37)
    limit = 3.30 + 0.68 * np.clip(reach, 0, 1) ** 0.55
    inside = limit - k
    rim = step(0.20, 0.10, inside) * (k > 3)
    colour = mix(colour, np.where((np.floor(t * 5) % 2 == 0)[..., None], (110, 86, 144), (196, 146, 98)), 0.70 * rim)
    return colour, inside > 0


def paint_under(m):
    """Ochre skin with a pale bar for each ring."""
    z, x = m[..., 0], m[..., 1]
    colour = mix(np.full((*z.shape, 3), (190, 140, 88)), (152, 98, 64), noise(z * 30, x * 30, 41))
    for at in RINGS[:, 0]:
        colour = mix(colour, (222, 180, 122), 0.70 * step(0.010, 0.004, np.abs(z - at)))
    return colour


def paint_fan(name):
    def painter(m):
        """A hard, grainy root, then soft, dull brown and finely rayed, with a violet edge and a pale fringe."""
        t, w = m[..., 0], m[..., 1]
        far = w if name == "telson" else np.abs(2 * w - 1)  # the middle plate is painted by halves
        seed = {"telson": 51, "inner": 53, "outer": 55}[name]
        cloud = noise(t * 5, w * 4, seed)
        colour = ramp(t + 0.12 * (cloud - 0.5), [0.0, 0.40, 0.62, 0.88, 1.0], [(106, 80, 58), (112, 86, 64), (126, 102, 78), (138, 116, 92), (138, 116, 102)])
        rays = 0.5 + 0.5 * np.sin(w * (22 if name == "telson" else 38))
        colour = mix(colour, (86, 66, 54), 0.30 * step(0.40, 0.52, t) * rays)
        root = step(0.42, 0.36, t + 0.05 * (cloud - 0.5) + 0.05 * far)
        hard = shell_colour(t * 0.17, w * 0.08, seed, 0, 0.3, 0.2)
        colour = mix(colour, hard, root)
        colour = mix(colour, (74, 40, 40), 0.45 * step(0.045, 0.015, np.abs(t + 0.05 * far - 0.43)))
        rounding = np.clip((t - 0.62) / 0.38, 0, 1)
        limit = np.sqrt(np.clip(1 - rounding ** 2.8, 0, 1)) * np.interp(t, (0, 0.3), (0.88, 1.0))
        inside = limit - far
        rim = np.minimum(0.6 * inside + 0.6 * step(0.70, 0.45, t), 1.02 - t)
        colour = mix(colour, (104, 84, 142), 0.65 * step(0.17, 0.10, rim))
        colour = mix(colour, (204, 170, 130), 0.75 * step(0.075, 0.045, rim))
        return colour, inside > 0
    return painter


def paint_leg(number, upper):
    """Grainy ochre-brown, a violet-blue stripe along the upper edge, orange joints, and dusky blue towards the claw."""
    long, seed = (UPPER_LONG if upper else LOWER_SPOTS[-1]), 90 + number + 10 * upper

    def painter(m):
        s, q = m[..., 0], m[..., 1]
        way = s / long
        dots, pits = grains(s, q * LEG_BREADTH / DENSITY, seed)
        ground = ramp(q, [0.0, 0.5, 0.8, 1.0], [(150, 118, 78), (158, 124, 80), (190, 154, 100), (206, 172, 116)])
        colour = mix(ground, (208, 176, 118), 0.50 * dots)
        colour = mix(colour, (116, 78, 54), 0.45 * pits * step(0.95, 0.7, q))
        colour = mix(colour, (98, 84, 170), 0.80 * step(0.20, 0.09, q))
        if upper:
            colour = mix(colour, (218, 116, 50), 0.70 * step(0.10, 0.05, np.abs(way - 0.93)))
        else:  # wrist, hand with a violet band at its joint, and the claw with its brown point
            colour = mix(colour, (218, 116, 50), 0.70 * step(0.07, 0.03, np.abs(way - 0.03)))
            colour = mix(colour, (96, 76, 156), 0.75 * step(0.060, 0.035, np.abs(way - 0.255)))
            colour = mix(colour, (212, 128, 62), 0.55 * step(0.035, 0.015, np.abs(way - 0.33)))
            colour = mix(colour, (88, 72, 150), 0.62 * step(0.42, 0.68, way))
            colour = mix(colour, DUSK, 0.70 * step(0.72, 0.80, way))
            colour = mix(colour, (170, 88, 44), 0.85 * step(0.88, 0.93, way))
        return colour
    return painter


PAINTERS = {"shell": paint_shell, "face": paint_face, "shovel": paint_plate("shovel"), "blade": paint_plate("blade"), "tail": paint_tail, "under": paint_under,
            **{name: paint_fan(name) for name in FAN}, **{f"upper_{n}": paint_leg(n, True) for n in LEGS}, **{f"lower_{n}": paint_leg(n, False) for n in LEGS}}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ([0, 0.42, 0.50, 0.75, 1], [(46, 22, 24), (62, 28, 26), (104, 50, 34), (74, 34, 34), (60, 40, 84)]),
             "spike": ([0, 0.25, 0.60, 1], [(204, 174, 120), (178, 146, 98), (144, 114, 78), (124, 98, 70)]),
             "jaw": ([0, 0.36, 0.42, 0.7, 1], [(110, 88, 160), (196, 142, 88), (150, 80, 48), (186, 132, 84), (212, 168, 114)]),
             "paddle": ([0, 0.4, 1], [(190, 132, 84), (160, 98, 68), (214, 168, 118)])}
    for name, (stops, colours) in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), stops, colours)[:, None], True
    x, y, w, h = PATCHES["eye"]
    colour[y + 1:y + 3, x + 5:x + 7] = (150, 130, 124)  # a glint, so that the eye does not look like a hole
    x, y, w, h = PATCHES["thread"]
    t, q = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    threads = ramp(t, [0, 0.12, 0.36, 0.40, 0.44, 0.70, 0.76, 0.82, 1], [(190, 128, 86), (142, 104, 138), (116, 92, 164), (206, 128, 72), (112, 92, 170), (100, 86, 180), (190, 120, 80), (86, 78, 180), (76, 66, 168)])
    colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = threads, True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        painted = painter(attrs[mask])
        painted, kept = painted if isinstance(painted, tuple) else (painted, np.ones(len(painted), bool))
        part = np.zeros((HEIGHT, WIDTH, 4))  # the fourth value spreads the cut-out edge with the colours
        part[mask] = np.column_stack([painted, kept])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh], alpha[fresh] = part[fresh][:, :3], part[fresh][:, 3] > 0.5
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
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, near {np.argwhere(count > 1)[:3].tolist()}"


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model: where the body is and how it is turned, and where each foot
# stands. `rotations` makes from it what each bone does relative to its parent.

def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def frame(along, up):
    along = unit(along)
    up = unit(up - along * np.dot(up, along))
    return np.stack([along, up, np.cross(along, up)], axis=1)


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def tilt(pitch=0.0, roll=0.0, yaw=0.0):
    """Front up, right side down, turned to the right; degrees. For a part behind its joint, pitch turns it down."""
    return about((0, -1, 0), yaw) @ about((1, 0, 0), pitch) @ about((0, 0, -1), roll)


class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.feet = {}     # how far each foot is from its resting place, in shares of the length
        self.eyes = {}
        self.feelers = {}  # for each side how the shovel is turned, and how its front plate is bent
        self.thin = {}     # and how the thin antenna is turned
        self.tail = (0, 0, 0), 0  # how far each joint is bent under the body, and a turn to the side


def rotations(pose, legs):
    """What each bone does relative to its parent, as matrices."""
    result = {"body": pose.turn}
    for leg in legs:
        hip = BODY + LENGTH * pose.shift + pose.turn @ (leg.hip - BODY)
        thigh, shin = leg.solve(leg.foot + LENGTH * np.asarray(pose.feet.get(leg.name, (0, 0, 0)), float), hip)
        result[leg.name], result[f"{leg.name}_lower"] = pose.turn.T @ thigh, thigh.T @ shin
    for name, side in SIDES:
        result[f"eye_{name}"] = pose.eyes.get(side, np.eye(3))
        result[f"antenna_{name}"], result[f"antenna_{name}_tip"] = pose.feelers.get(side, (np.eye(3), np.eye(3)))
        result[f"antennule_{name}"] = pose.thin.get(side, np.eye(3))
    bends, aside = pose.tail
    for bone, bend in zip(HINGES, bends):
        result[bone] = tilt(bend, 0, aside)
    return result


def make_clip(length, steps, pose_at):
    clip = animkit.Clip(length, steps)
    legs = [Leg(number, side) for _, side in SIDES for number in LEGS]
    cache = {}

    def at(phase):
        if phase not in cache:
            pose = pose_at(phase)
            cache[phase] = pose, rotations(pose, legs)
        return cache[phase]
    clip.track("body", "position", lambda phase: LENGTH * at(phase)[0].shift * (-1, 1, 1))
    for bone in at(0.0)[1]:
        before = []

        def steady(phase, bone=bone, before=before):
            """Keeps an angle from jumping between -180 and 180 from one keyframe to the next."""
            value = angles(at(phase)[1][bone])
            if before:
                value = value - 360 * np.round((value - before[0]) / 360)
            before[:] = [value]
            return value
        clip.rotate(bone, steady)
    return clip


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


ON_GROUND = 0.62
CRAWL_TIME, CRAWL_SPEED = 1.60, 0.10    # seconds for a step, lengths per second
DART_TIME, DART_SPEED = 0.50, 0.36


def animations():
    sine = animkit.sine
    clips = {}

    def feel(side, up=0.0, tip=0.0, out=0.0):
        """The shovel raised at its root, its front plate raised further, and both turned outwards."""
        return about((0, -side, 0), out) @ about((1, 0, 0), up), about((1, 0, 0), tip)

    def flick(side, up=0.0, out=0.0):
        """The thin antennae between the shovels."""
        return about((0, -side, 0), out) @ about((1, 0, 0), up)

    def idle(phase):
        """Standing, a little higher on its legs and more awake than at rest."""
        pose = Pose()
        pose.shift = np.array([0.003 * sine(phase), 0.010 + 0.004 * sine(phase, 2, 90), 0.004 * sine(phase, 1, 60)])
        pose.turn = tilt(0.8 + 0.7 * sine(phase, 1, 30), 0.6 * sine(phase, 1, 120), 0.6 * sine(phase, 1, 200))
        lift = bump(phase, 0.55, 0.67)
        pose.feet = {"leg_right_2": (0, 0.024 * lift, -0.014 * lift)}
        for _, side in SIDES:
            pose.feelers[side] = feel(side, 2 + 2.0 * sine(phase, 1, 60 * side), 1.5 + 2.5 * sine(phase, 1, 60 * side + 50), 1.2 * sine(phase, 1, 90 * side))
            pose.thin[side] = flick(side, 5 * sine(phase, 4, 80 * side) + 9 * bump(phase, 0.30, 0.38), 4 + 4 * sine(phase, 3, 70 * side))
        pose.tail = (-1.0 + 0.6 * sine(phase, 1, 20), -1.0 + 0.8 * sine(phase, 1, 60), -4 + 2.5 * sine(phase, 1, 100)), 0.6 * sine(phase, 1, 20)
        return pose
    clips["idle"] = make_clip(5.0, 60, idle)

    def rest(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.0015 * sine(phase, 2), 0])
        tap = bump(phase, 0.66, 0.78)
        pose.feet = {"leg_left_3": (0, 0.022 * tap, 0.016 * tap)}
        for _, side in SIDES:
            pose.feelers[side] = feel(side, 0.5 + 0.8 * sine(phase, 1, 60 * side), 1.0 * sine(phase, 1, 60 * side + 40))
            pose.thin[side] = flick(side, 3 * sine(phase, 3, 80 * side) + 8 * bump(phase, 0.40, 0.46), 2 + 3 * sine(phase, 2, 70 * side))
        pose.tail = (0, 0.4 + 0.5 * sine(phase, 1, 40), 1.0 * sine(phase, 1, 80)), 0
        return pose
    clips["rest"] = make_clip(7.0, 84, rest)

    def walk(time, speed, height, lift, sway):
        """Forwards. A foot on the ground stays there, so under the body it moves back; the step runs along each side
        from the last leg to the first, and the two of a pair take turns."""
        stride = time * ON_GROUND * speed

        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0.003 * sine(phase, 1, 90), height + 0.003 * sine(phase, 2, 30), 0])
            pose.turn = tilt(0.8 + 0.4 * sine(phase, 2, 60), 0.9 * sine(phase, 1, 60), 0.7 * sine(phase))
            for name, side in SIDES:
                for number in LEGS:
                    at = (phase + 0.5 * (side > 0) + 0.28 * number) % 1.0
                    if at < ON_GROUND:
                        along, up = 2 * at / ON_GROUND - 1, 0.0
                    else:
                        share = (at - ON_GROUND) / (1 - ON_GROUND)
                        along, up = np.cos(np.pi * share), np.sin(np.pi * share)
                    pose.feet[f"leg_{name}_{number}"] = (-side * 0.012, lift * up, along * stride / 2 + {1: 0.016, 5: -0.012}.get(number, 0))
                pose.feelers[side] = feel(side, 2.5 + sway * sine(phase, 1, 90 * side), sway * sine(phase, 1, 90 * side + 60))
                pose.thin[side] = flick(side, 3 * sway * sine(phase, 2, 90 * side), 3 + 2 * sway * sine(phase, 1, 60 * side))
            pose.tail = (-0.5, -0.5 + 0.7 * sine(phase, 2, 60), -3 + 1.5 * sine(phase, 2, 100)), 0.8 * sine(phase, 1, 30)
            return pose
        return pose_at
    clips["crawl"] = make_clip(CRAWL_TIME, 50, walk(CRAWL_TIME, CRAWL_SPEED, 0.006, 0.028, 1.3))
    clips["dart"] = make_clip(DART_TIME, 50, walk(DART_TIME, DART_SPEED, 0.010, 0.034, 1.0))

    def swim(phase):
        """The shovels are raised until they lie level and carry the front like wings; the legs lie folded ahead."""
        pose = Pose()
        pose.shift = np.array([0, 0.085 + 0.006 * sine(phase, 1, 60), 0])
        pose.turn = tilt(2.5 + 1.0 * sine(phase), 0.8 * sine(phase, 1, 90))
        for name, side in SIDES:
            for number in LEGS:
                lag = -108 * number + 180 * (side > 0)
                hip, _, foot = LEGS[number]
                goal = np.array([hip[0] + 0.036 + 0.006 * number, 0.080 - 0.004 * number + 0.005 * sine(phase, 1, lag + 90), hip[2] - 0.170 + 0.008 * sine(phase, 1, lag)])
                pose.feet[f"leg_{name}_{number}"] = flipped(goal - foot, side)
            pose.feelers[side] = feel(side, 20 + 2 * sine(phase, 1, 50), 3 + 2 * sine(phase, 1, 100))
            pose.thin[side] = flick(side, 4 * sine(phase, 1, 80), 4 + 3 * sine(phase, 1, 90 * side))
        pose.tail = (-2 + 2 * sine(phase, 1, 20), -8 + 3 * sine(phase, 1, 60), -34 + 5 * sine(phase, 1, 100)), 0
        return pose
    clips["swim"] = make_clip(1.8, 40, swim)

    def jet(phase):
        """The abdomen snaps under the body in a third of a beat and stretches again more slowly; the level shovels steer, the legs lie folded ahead."""
        beat = phase * 3 % 1

        def curl(late):
            b = (beat - late) % 1
            share = b / 0.36 if b < 0.36 else 1 - (b - 0.36) / 0.64
            return share ** 2 * (3 - 2 * share)
        first, second, third = curl(0), curl(0.05), curl(0.10)
        pose = Pose()
        pose.shift = np.array([0, 0.140 + 0.030 * second, 0])
        pose.turn = tilt(-3 + 8 * second)
        for name, side in SIDES:
            for number in LEGS:
                hip, _, foot = LEGS[number]
                goal = np.array([hip[0] + 0.030 + 0.008 * number - 0.010 * first, 0.122 - 0.004 * number + 0.010 * second, hip[2] - 0.185])
                pose.feet[f"leg_{name}_{number}"] = flipped(goal - foot, side)
            pose.feelers[side] = feel(side, 22 + 4 * third, 5 + 4 * third)
            pose.thin[side] = flick(side, -8 + 5 * third, -3)
        pose.tail = (-3 + 38 * first, -8 + 52 * second, -40 + 72 * third), 0
        return pose
    clips["jet"] = make_clip(1.0, 48, jet)
    # It flees with its tail ahead, while the game moves it to where its head would point.
    clips["jet"].hold("root", "rotation", (0, 180, 0))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    lobster = build()
    print(f"{len(lobster.faces())} faces, {lobster.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", lobster.json(bounds=(0.8, 0.4, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    picture = layout_picture(lobster) if args.layout else paint(lobster)
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *picture)
    check_layout(lobster)
