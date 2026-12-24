"""Giant Pacific octopus (Enteroctopus dofleini): model, texture and animations.

    python tools/species/giant_pacific_octopus.py            writes the three asset files
    python tools/species/giant_pacific_octopus.py --layout   writes a texture that shows the layout instead

An adult of 180 cm total length at real size, from the tip of the mantle to the tips of the stretched arms:
16 units to the block, so 28.8 units. Mantle and head 9.0, arms 19.8 units from the mouth. It rests on the
ground, y = 0, with its arms spread: head and crown in front, the baggy mantle behind.

Bones and animations are those of the common octopus, which the game drives in the same way; the animal is
another: a sack in deep folds that run lengthwise and carry flaps of skin, a horn over each eye, arms as thick
as the head at their roots under a wide web, flat below with the suckers looking out at their edges.
The flaps are sheets cut out by the alpha of the texture, so that they cost few faces.
Azimuths and headings are degrees from the front (-Z) towards the animal's right (+X).
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "giant_pacific_octopus"
WIDTH, HEIGHT = 512, 512
DENSITY = 22        # texels per unit: a texel is about 3 mm of octopus
HEAD_DENSITY = 20
MANTLE_DENSITY = 20
EYE_DENSITY = 46


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def direction(azimuth):
    return np.array([np.sin(np.radians(azimuth)), 0.0, -np.cos(np.radians(azimuth))])


# ---------------------------------------------------------------------------------------------
# Arms.

CROWN = np.array([0.0, 0.0, -1.3])   # the mouth, seen from above
ROOT = 1.7                           # distance of the first joint of an arm from the mouth
ARM = 18.1                           # length of an arm from there
JOINTS = (0.0, 6.6, 11.2, 14.6)      # where the four bones of an arm begin
# Close together where an arm curls, or the bend would show corners.
PIECES = ((0.0, 4.2, 6.6), (6.6, 7.8, 9.0, 10.1, 11.2), (11.2, 12.3, 13.4, 14.6), (14.6, 15.7, 16.8, 18.1))
THREE_SIDED = 7.8                    # from here on an arm has a back of two sides and an underside, no flanks
HALF_WIDTH = ((0.0, 2.0, 5.8, 10.8, 14.6, 16.8, 18.1), (0.95, 1.14, 1.02, 0.67, 0.33, 0.15, 0.03))

# The resting pose. For each arm its heading at the distances HEADING_AT, the first being the azimuth of its root,
# and how far its tip is rolled over, so that the suckers look out of a curl. Found by a search for arms that
# hardly touch each other within a circle of 11.5 units, so that none has to lie on another.
HEADING_AT = (0, 3, 6, 9, 11.5, 13.5, 15.3, 16.8, 18.1)
ARMS = {
    "arm_1": ((20, 8, 45, 105, 165, 225, 290, 319, 349), 60),
    "arm_2": ((62, 74, 87, 131, 191, 241, 306, 375, 366), 60),
    "arm_3": ((104, 116, 141, 156, 201, 261, 287, 350, 419), 60),
    "arm_4": ((146, 153, 185, 220, 277, 332, 378, 443, 518), 60),
    "arm_5": ((-20, -8, -53, -107, -131, -146, -128, -187, -258), -60),
    "arm_6": ((-62, -50, -84, -144, -204, -264, -317, -303, -369), -60),
    "arm_7": ((-104, -116, -112, -166, -196, -252, -304, -371, -407), -60),
    "arm_8": ((-146, -156, -153, -207, -230, -274, -276, -316, -385), -60),
}
ROOT_HEIGHT = ((0, 1.5, 3.3, 5.0, 19), (1.05, 0.75, 0.25, 0.0, 0.0))  # the arms come down from the crown


def section(s):
    """Cross-section of an arm: points (to the right, up) from the middle of the back round the right side to
    the underside, and back up the left. It is widest at the edge of the flat underside, where the suckers stand."""
    w = np.interp(s, *HALF_WIDTH)
    h = w * 0.80
    # Without flanks the shoulder lies on the straight line, so that no gap opens where the flanks end.
    x, y = (0.5, 0.11) if s >= THREE_SIDED else (0.74, 0.48)
    return w, np.array([(0, h), (x * w, y * h), (w, -0.78 * h), (-w, -0.78 * h), (-x * w, y * h)])


FINE = np.linspace(0, ARM, 175)


def smooth(values, width):
    kernel = np.hanning(width)
    return np.convolve(np.pad(values, width // 2, mode="edge"), kernel / kernel.sum(), mode="valid")


def on_ground(name):
    """Course of an arm, and where it runs seen from above."""
    headings, _ = ARMS[name]
    course = np.radians(smooth(np.interp(FINE, HEADING_AT, headings), 13))
    steps = np.stack([np.sin(course), np.zeros(len(FINE)), -np.cos(course)], axis=1) * FINE[1]
    return course, CROWN + ROOT * direction(headings[0]) + np.cumsum(steps, axis=0) - steps[0]


@functools.lru_cache(maxsize=None)
def course_of(name):
    """The middle of an arm in space, and how far it is rolled over, at each of the distances FINE."""
    _, ground = on_ground(name)
    roll = np.interp(FINE, (9.5, ARM), (0, ARMS[name][1]))
    lowest = []
    for s, r in zip(FINE, np.radians(roll)):
        _, points = section(s)
        lowest.append((points[:, 1] * np.cos(r) - points[:, 0] * np.sin(r)).min())
    ground[:, 1] = 0.02 + np.interp(FINE, *ROOT_HEIGHT) - np.array(lowest)
    return ground, roll


def path(name, distances):
    """Points, tangents, right and up vectors of an arm at the given distances."""
    ground, roll = course_of(name)
    result = []
    for s in distances:
        i = np.searchsorted(FINE, s - 1e-9)
        along = unit(ground[min(i + 2, len(FINE) - 1)] - ground[max(i - 2, 0)])
        side = unit(np.cross(along, (0, 1, 0)))
        up = np.cross(side, along)
        r = np.radians(np.interp(s, FINE, roll))
        point = np.array([np.interp(s, FINE, ground[:, k]) for k in range(3)])
        result.append((point, along, side * np.cos(r) - up * np.sin(r), up * np.cos(r) + side * np.sin(r)))
    return result


def arm_ring(name, s, shrink=1.0, at=None):
    """Five corners in space. `at` places the ring of another distance, for the rounded end inside a joint."""
    point, _, right, up = path(name, [s if at is None else at])[0]
    _, points = section(s)
    return np.array([point + shrink * (a * right + b * up) for a, b in points])


def arm_flat(s, mirrored):
    """Where the corners of a ring lie on the texture of an arm: those of the back, then of the underside. With each
    the painter gets the distance, the arc from the middle of the back, that from the middle of the underside, the
    half width, and whether it is the underside."""
    w, p = section(s)
    slope, side = np.hypot(*(p[1] - p[0])), np.hypot(*(p[2] - p[1]))
    belly = p[2, 0]
    sign = -1 if mirrored else 1
    back = [(sign * a, q) for a, q in ((0, belly + side + slope), (slope, belly + side), (slope + side, belly))]
    left = [(-a, q) for a, q in back]
    return w, back, left, [(sign * belly, belly), (-sign * belly, belly)]


ARM_BACK, ARM_BELLY = 47, 26          # texels on either side of the middle of the back and of the underside
ARM_ROWS = {0: 47, 1: 194}            # row of the middle of the back of the two painted arms
CAP = 0.75                            # how far a piece reaches back into the one before, in half widths


def add_piece(mesh, name, number, variant, mirrored, first_use):
    """The skin of one stiff piece of an arm, with a narrower end inside the piece before."""
    rings = []
    stations = PIECES[number]
    if number:
        w = np.interp(stations[0], *HALF_WIDTH)
        rings.append((stations[0] - CAP * w, arm_ring(name, stations[0], 0.55, stations[0] - CAP * w)))
    rings += [(s, arm_ring(name, s)) for s in stations]
    row = ARM_ROWS[variant]

    def corner(s, kind, a, q, w):
        v = row + a * DENSITY if kind == 0 else row + ARM_BACK + ARM_BELLY + a * DENSITY + 0.5
        return (4 + s * DENSITY, v), (s, a, q, w, kind)

    for (s0, r0), (s1, r1) in zip(rings, rings[1:]):
        hidden = number and s1 == stations[0]
        w0, right0, left0, belly0 = arm_flat(s0, mirrored)
        w1, right1, left1, belly1 = arm_flat(s1, mirrored)
        middle = (r0.mean(axis=0) + r1.mean(axis=0)) / 2
        thin = s0 >= THREE_SIDED or hidden  # from the middle of the back straight to the edge of the underside
        if thin:
            right0, right1, left0, left1 = ([row_[0], row_[2]] for row_ in (right0, right1, left0, left1))
        for kind, row0, row1, picks in ((0, right0, right1, ((0, 2),) if thin else ((0, 1), (1, 2))), (0, left0, left1, ((0, 3),) if thin else ((0, 4), (4, 3))),
                                        (1, belly0, belly1, () if hidden else ((2, 3),))):
            for k, (a, b) in enumerate(picks):
                ends = [corner(s0, kind, *row0[k], w0), corner(s1, kind, *row1[k], w1), corner(s1, kind, *row1[k + 1], w1), corner(s0, kind, *row0[k + 1], w0)]
                mesh.add([r0[a], r1[a], r1[b], r0[b]], [uv for uv, _ in ends], inside=middle, island=f"arm_{variant}",
                         attrs=[more for _, more in ends], mirrored=bool(hidden or not first_use))


def add_far_piece(mesh, name, number, variant, mirrored):
    """The same from afar: a roof of two sheets."""
    stations = {0: (0.0, 6.6), 1: (6.6, 11.2), 2: (11.2, 14.6), 3: (14.6, 16.5, 18.1)}[number]
    for s0, s1 in zip(stations, stations[1:]):
        r0, r1 = arm_ring(name, s0), arm_ring(name, s1)
        _, right0, left0, _ = arm_flat(s0, mirrored)
        _, right1, left1, _ = arm_flat(s1, mirrored)
        for side0, side1, k in ((right0, right1, 2), (left0, left1, 3)):
            uvs = [(4 + s * DENSITY, ARM_ROWS[variant] + a * DENSITY) for s, a in ((s0, side0[0][0]), (s1, side1[0][0]), (s1, side1[2][0]), (s0, side0[2][0]))]
            mesh.add([r0[0], r1[0], r1[k], r0[k]], uvs, inside=(r0[[2, 3]].mean(axis=0) + r1[[2, 3]].mean(axis=0)) / 2, island=f"arm_{variant}", mirrored=True)


# The web: on both sides of each arm a sheet to a line beyond the middle towards the next arm, where it sags. The two
# that meet there cross each other at an angle, so an arm may swing without opening a gap.
WEB_AT = (0.0, 4.2, 6.6)           # along the arm
WEB_REACH = (0.60, 0.60, 0.0)      # share of the way to the same place on the next arm
WEB_CORNER, WEB_SIZE = (430, 4), 78


def add_web(mesh, name, order, first_use, far=False):
    place = order.index(name)
    own = [arm_ring(name, s) for s in WEB_AT]
    for turn, near in ((1, 1), (-1, 4)):  # clockwise neighbour on the right
        theirs = [arm_ring(order[(place + turn) % 8], s) for s in WEB_AT]
        inner, outer = [], []
        for i, reach in enumerate(WEB_REACH):
            a, b = own[i][near], theirs[i][4 if near == 1 else 1]
            edge = a + (1.25 if far else 1) * reach * (b - a)
            if i == 1:
                edge[1] = 0.45 * edge[1]
            inner.append(own[i][0] if far else a), outer.append(edge)  # from afar an arm has no shoulder to begin at
        for ends in ([(0, 0), (2, 0), (1, 1), (0, 1)],) if far else ([(0, 0), (1, 0), (1, 1), (0, 1)], [(1, 0), (2, 0), (2, 1), (1, 1)]):
            mesh.add([(outer if e else inner)[k] for k, e in ends], [(WEB_CORNER[0] + e * WEB_SIZE, WEB_CORNER[1] + WEB_AT[k] * DENSITY) for k, e in ends],
                     outward=(0, 1, 0), island="web", attrs=[(WEB_AT[k], e, 0) for k, e in ends], mirrored=far or not first_use or turn == -1)


# ---------------------------------------------------------------------------------------------
# Head and crown: rings from the neck over the head down into the crown. Each stands on a plane that is turned
# from upright (0) to lying (90), and is given from the middle of the back to the middle of the belly.

#        y     z     turn  half width, up, down
HEAD = [(3.75, 2.00, -12, 1.50, 1.30, 1.75),
        (3.95, 0.80, 0, 1.68, 1.42, 1.80),
        (3.95, -0.35, 22, 1.78, 1.45, 1.80),
        (3.05, -1.15, 55, 2.20, 1.85, 2.05),
        (1.85, -1.30, 84, 3.25, 3.30, 2.55)]
HEAD_POINTS = np.radians([0, 45, 90, 135, 180])
HEAD_CORNER = (388, 296)

# Mantle: y and z of the middle, half width, up, down, turn of the ring.
MANTLE = [(3.90, 1.35, 1.66, 1.42, 1.75, -10),
          (4.00, 2.30, 2.40, 1.95, 2.15, -14),
          (4.05, 3.85, 2.98, 2.35, 2.50, -8),
          (3.85, 5.55, 2.90, 2.25, 2.50, 2),
          (3.45, 7.00, 2.15, 1.65, 1.95, 12),
          (3.20, 7.85, 0.95, 0.75, 0.90, 16)]
MANTLE_POINTS = np.radians(np.arange(0, 361, 30))
CREST, FURROW = 1.04, 0.90            # every other point round the mantle stands out: six folds along it
MANTLE_CORNER = (190, 296)            # column of the middle of the back, row of the front edge
NECK = np.array([0.0, 3.75, 1.35])
BODY = (0.0, 2.4, -0.9)               # what the body turns about
DART_SHIFT = (0.0, 1.6, -6.0)         # brings the jetting octopus to the middle, above the ground


def ring(y, z, turn, width, up, down, angles):
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    points = []
    for angle in angles:
        x, h = np.sin(angle) * width, np.cos(angle)
        h *= up if h > 0 else down
        points.append((x, y + h * c, z - h * s))
    return np.array(points)


def arcs(points):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def add_head(mesh, far=False):
    rings = [ring(y, z, turn, w, u, d, HEAD_POINTS) for y, z, turn, w, u, d in HEAD]
    along = np.concatenate([[0], np.cumsum([np.linalg.norm(b[1:4].mean(axis=0) - a[1:4].mean(axis=0)) for a, b in zip(rings, rings[1:])])])
    flat = [[(HEAD_CORNER[0] + v * HEAD_DENSITY, HEAD_CORNER[1] + arc * HEAD_DENSITY) for arc in arcs(r)] for r, v in zip(rings, along)]
    steps, points = (((0, 2), (2, 4)), (0, 1, 2, 4)) if far else ([(i, i + 1) for i in range(len(rings) - 1)], tuple(range(5)))
    for i, j in steps:
        middle = np.array([0, (rings[i][[0, -1], 1].mean() + rings[j][[0, -1], 1].mean()) / 2, (rings[i][[0, -1], 2].mean() + rings[j][[0, -1], 2].mean()) / 2])
        for a, b in zip(points, points[1:]):
            corners = [(i, a), (j, a), (j, b), (i, b)]
            for side in (1, -1):
                mesh.add([rings[r][k] * (side, 1, 1) for r, k in corners], [flat[r][k] for r, k in corners], inside=middle, island="head",
                         attrs=[(along[r], arcs(rings[r])[k], *rings[r][k]) for r, k in corners], mirrored=far or side == -1)


def mantle_rings():
    rings = []
    for i, (y, z, w, u, d, turn) in enumerate(MANTLE):
        deep = (0.5, 1, 1, 1, 1, 0.4)[i]
        points = ring(y, z, turn, w, u, d, MANTLE_POINTS)
        fold = np.array([CREST if k % 2 else FURROW for k in range(13)])
        # It sags like a sack and is widest near its base: the game gives light only to flanks that look up a little.
        points[[4, 8], 0] *= 1 + 0.46 * deep
        points[[4, 8], 1] -= 0.22 * d * deep
        points[[5, 7], 0] *= 1 + 0.55 * deep
        rings.append((0, y, z) + (points - (0, y, z)) * (1 + deep * (fold - 1))[:, None])
    along = np.concatenate([[0], np.cumsum([np.linalg.norm(b[[0, 3, 9]].mean(axis=0) - a[[0, 3, 9]].mean(axis=0)) for a, b in zip(rings, rings[1:])])])
    return rings, along


def add_mantle(mesh, far=False):
    rings, along = mantle_rings()
    # start the walk round each ring at the belly, so that the seam lies there
    rings = [np.concatenate([r[6:12], r[:7]]) for r in rings]
    flat = [[(MANTLE_CORNER[0] + (a - arcs(r)[6]) * MANTLE_DENSITY, MANTLE_CORNER[1] + v * MANTLE_DENSITY) for a in arcs(r)] for r, v in zip(rings, along)]
    steps = ((0, 2), (2, 4), (4, 5)) if far else [(i, i + 1) for i in range(len(rings) - 1)]
    points = [0, 1, 3, 5, 7, 9, 11, 12] if far else list(range(13))
    for i, j in steps:
        middle = (rings[i][:12].mean(axis=0) + rings[j][:12].mean(axis=0)) / 2
        for a, b in zip(points, points[1:]):
            corners = [(i, a), (j, a), (j, b), (i, b)]
            mesh.add([rings[r][k] for r, k in corners], [flat[r][k] for r, k in corners], inside=middle, island="mantle",
                     attrs=[(along[r], arcs(rings[r])[k] - arcs(rings[r])[6], np.cos(MANTLE_POINTS[k] + np.pi), k) for r, k in corners], mirrored=far)
    last = rings[-1]
    if far:
        for picks in ((1, 3, 5, 7), (7, 9, 11, 1)):
            mesh.add([last[k] for k in picks], [flat[-1][k] for k in picks], outward=(0, 0, 1), island="mantle", mirrored=True)
        return
    tip = (0, MANTLE[-1][0] - 0.05, MANTLE[-1][1] + 0.22)
    for a in range(0, 12, 2):
        mesh.add([last[a], last[a + 1], last[a + 2], tip], [flat[-1][a], flat[-1][a + 1], flat[-1][a + 2], (flat[-1][6][0], flat[-1][6][1] - 6)],
                 outward=(0, 0, 1), island="mantle", mirrored=True)
    # the opening of the mantle: a dark step from its edge to the neck, wide below, closed on the back
    edge, throat = rings[0], ring(3.75, 1.75, -10, 1.32, 1.12, 1.17, MANTLE_POINTS)
    throat = np.concatenate([throat[6:12], throat[:7]])
    x, y = PATCH["dark"]
    for a in (0, 2, 8, 10):
        mesh.add([edge[a], edge[a + 2], throat[a + 2], throat[a]], [(x + 1, y + 1), (x + 9, y + 1), (x + 9, y + 5), (x + 1, y + 5)], outward=(0, 0, -1), island="dark", mirrored=True)


# Flaps of skin along the crests of the folds: point of the ring, first and last ring, which of the two painted, height.
FRILLS = [(1, 1, 5, 0, 1.00), (11, 1, 5, 1, 1.00), (3, 1, 5, 1, 0.90), (9, 1, 5, 0, 0.90)]
FRILL_ROWS, FRILL_SIZE = (448, 474), 22


def add_frills(mesh, far=False):
    rings, along = mantle_rings()
    seen = set()
    for k, first, last, variant, height in FRILLS:
        foot, tip = [], []
        for i in range(first, last + 1):
            middle = np.array([0, MANTLE[i][0], MANTLE[i][1]])
            out = unit((rings[i][k] - middle) + (0, 0, 0.9))  # they lean towards the tip of the mantle
            size = height * (0.75 if i in (first, last) else 1)
            foot.append(rings[i][k] - 0.05 * out), tip.append(rings[i][k] + size * out)
        steps = [(0, len(foot) - 1)] if far else [(i, i + 1) for i in range(len(foot) - 1)]
        for i, j in steps:
            ends = [(i, 0), (j, 0), (j, 1), (i, 1)]
            start = along[first]
            mesh.add([(tip if up else foot)[n] for n, up in ends], [(4 + (along[first + n] - start) * DENSITY, FRILL_ROWS[variant] + FRILL_SIZE * (1 - up)) for n, up in ends],
                     outward=(0, 1, 0), island=f"frill_{variant}", attrs=[(along[first + n], up, 0) for n, up in ends], mirrored=far or variant in seen)
        if not far:
            seen.add(variant)


PATCH = {"dark": (330, 448), "papilla": (330, 462), "mouth": (296, 448)}
EYE = {"centre": (1.52, 4.98, -0.52), "normal": (0.90, 0.20, -0.30), "radius": 0.34}
EYE_CORNER, LID_CORNER = (160, 448), (200, 448)
SIPHON_CORNER = (254, 448)


def eye_frame():
    normal = unit(EYE["normal"])
    ahead = unit(np.array([0, 0, -1]) - normal * np.dot(normal, (0, 0, -1)))
    up = np.cross(normal, ahead)
    return np.array(EYE["centre"]), normal, ahead, up if up[1] > 0 else -up


def add_eye(ball, side, first_use, far=False):
    """A mound on the head, and on it the small eye: an eight-cornered disc in a ring of lids."""
    centre, normal, ahead, up = eye_frame()
    flip = np.array([side, 1, 1])
    r = EYE["radius"]
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + np.sin(t) * up for t in turns]
    sunk = 0.14 * normal + (0, 0.08, 0) if far else 0  # the simpler head is narrower here
    disc = [centre - sunk + r * w for w in wheel]
    size = r * EYE_DENSITY * 2.1

    def eye_uv(t, reach):
        return (EYE_CORNER[0] + size / 2 - np.cos(t) * reach * r * EYE_DENSITY, EYE_CORNER[1] + size / 2 - np.sin(t) * reach * r * EYE_DENSITY)
    for a, b, c, d in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        ball.add([disc[i] * flip for i in (a, b, c, d)], [eye_uv(turns[i], 1) for i in (a, b, c, d)], outward=normal * flip, island="eye",
                 attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in (a, b, c, d)], mirrored=not first_use or far)
    if far:
        return
    foot = [centre - 0.62 * normal + 2.2 * r * w - 0.10 * up for w in wheel]
    rim = [centre + 0.05 * normal + 1.03 * r * w for w in wheel]
    for i in range(8):
        j = (i + 1) % 8
        uvs = [(LID_CORNER[0] + 6 * u, LID_CORNER[1] + v) for u, v in ((i, 1), (i + 1, 1), (i + 1, 11), (i, 11))]
        ball.add([rim[i] * flip, rim[j] * flip, foot[j] * flip, foot[i] * flip], uvs, inside=(centre - 0.3 * normal) * flip, island="lid",
                 attrs=[(u / 8, v, wheel[u % 8] @ up) for u, v in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))], mirrored=not first_use)


def add_cone(mesh, foot, tip, radius, sides=3):
    """A pointed papilla."""
    foot, tip = np.asarray(foot, float), np.asarray(tip, float)
    axis = unit(tip - foot)
    a = unit(np.cross(axis, (1, 0, 0.2)))
    b = np.cross(axis, a)
    base = [foot + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.arange(sides) * 2 * np.pi / sides]
    u, v = PATCH["papilla"]
    for i in range(sides):
        mesh.add([base[i], base[(i + 1) % sides], tip], [(u + 1, v + 9), (u + 7, v + 9), (u + 4, v + 1)], inside=foot, island="papilla", mirrored=True)


# Middle and radius of the rings of the funnel.
SIPHON = [(np.array((-0.80, 3.25, 1.45)), 0.62), (np.array((-1.75, 3.15, 0.85)), 0.60), (np.array((-2.30, 3.30, 0.25)), 0.52)]


def add_siphon(mesh):
    """The funnel comes out of the mantle's opening under the head and looks out on the left."""
    line = SIPHON
    along = unit(line[-1][0] - line[0][0])
    a = unit(np.cross(along, (0, 1, 0)))
    b = np.cross(a, along)
    turns = np.radians(np.arange(7) * 60)
    rings = [[c + r * (np.cos(t) * a + np.sin(t) * b) for t in turns] for c, r in line]
    x, y = SIPHON_CORNER
    for i in range(2):
        for k in range(6):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            mesh.add([rings[r][m] for r, m in corners], [(x + 1 + 15 * r, y + 1 + 9 * m) for r, m in corners], inside=(line[i][0] + line[i + 1][0]) / 2, island="siphon",
                     attrs=[(r / 2, m / 6) for r, m in corners])
    hole = [line[-1][0] - 0.06 * along + 0.8 * line[-1][1] * (np.cos(t) * a + np.sin(t) * b) for t in turns[:6]]
    u, v = PATCH["dark"]
    for i in (0, 3):
        mesh.add([hole[i], hole[i + 1], hole[(i + 2) % 6], hole[(i + 3) % 6]], [(u + 1, v + 1), (u + 9, v + 1), (u + 9, v + 5), (u + 1, v + 5)], outward=along, island="dark", mirrored=True)


def add_mouth(mesh):
    """Between the arms, seen only from below: a ring of lips and the tip of the beak."""
    rim = [CROWN + (0, 0.85, 0) + 2.1 * direction(a) for a in range(0, 360, 45)]
    x, y = PATCH["mouth"]
    uvs = [(x + 15 + 14 * np.sin(np.radians(a)), y + 15 - 14 * np.cos(np.radians(a))) for a in range(0, 360, 45)]
    for picks in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        mesh.add([rim[i] for i in picks], [uvs[i] for i in picks], outward=(0, -1, 0), island="mouth", mirrored=True)


def pivots():
    places = {name: [point for point, *_ in path(name, JOINTS)] for name in ARMS}
    return places


def around():
    """The arms clockwise, seen from above."""
    return sorted(ARMS, key=lambda name: ARMS[name][0][0] % 360)


def bone_name(arm, number):
    return arm if number == 0 else f"{arm}_{number + 1}"


STYLE = {"arm_1": (0, False), "arm_2": (1, False), "arm_3": (0, True), "arm_4": (1, True),
         "arm_5": (1, True), "arm_6": (0, False), "arm_7": (1, False), "arm_8": (0, True)}


# Pointed papillae between the folds: ring, point of the ring, height.
PAPILLAE = [(2, 0, 0.80), (3, 2, 0.75), (3, 10, 0.75), (4, 0, 0.70), (2, 4, 0.55), (2, 8, 0.55)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    mantle = model.bone("mantle", "body", NECK)
    siphon = model.bone("siphon", "body", SIPHON[0][0])
    add_head(body)
    add_mouth(body)
    add_mantle(mantle)
    add_siphon(siphon)
    model.far["body"], model.far["mantle"], model.far["siphon"] = Mesh(), Mesh(), Mesh()
    add_head(model.far["body"], far=True)
    add_mantle(model.far["mantle"], far=True)
    for name, side in (("eye_right", 1), ("eye_left", -1)):
        centre = eye_frame()[0]
        add_eye(model.bone(name, "body", centre * (side, 1, 1)), side, side == 1)
        model.far[name] = Mesh()
        add_eye(model.far[name], side, False, far=True)
        add_cone(body, (side * 1.02, 5.18, -0.10), (side * 1.38, 6.45, 0.15), 0.30)  # the horn over the eye
    add_frills(mantle)
    add_frills(model.far["mantle"], far=True)
    rings, _ = mantle_rings()
    for i, k, size in PAPILLAE:
        foot = rings[i][k]
        out = unit(foot - np.array([0, MANTLE[i][0], MANTLE[i][1]]))
        add_cone(mantle, foot - 0.08 * out, foot + size * out + (0, 0, 0.45 * size), 0.34)
    joints, order, seen = pivots(), around(), set()
    for name in ARMS:
        variant, mirrored = STYLE[name]
        for number in range(4):
            bone = bone_name(name, number)
            mesh = model.bone(bone, "body" if number == 0 else bone_name(name, number - 1), joints[name][number])
            add_piece(mesh, name, number, variant, mirrored, variant not in seen)
            far = model.far[bone] = Mesh()
            add_far_piece(far, name, number, variant, mirrored)
            if number == 0:
                add_web(mesh, name, order, not seen)
                add_web(far, name, order, False, far=True)
        seen.add(variant)
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Brick red to red-orange under a net of darker folds that run lengthwise, with ochre on what stands out.

SKIN = [(82, 20, 20), (118, 30, 24), (152, 42, 28), (182, 62, 38), (206, 96, 60)]
OCHRE = (222, 158, 98)


def cells(x, y, size, seed):
    """Irregular cells: how near the border between two a point is (0 on it), and a random number for each cell."""
    x, y = x / size, y / size
    ix, iy = np.floor(x), np.floor(y)
    first, second, owner = np.full(x.shape, 9.0), np.full(x.shape, 9.0), np.zeros(x.shape)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx, cy = ix + dx, iy + dy
            distance = np.hypot(cx + 1.0 * cell_random(cx, cy, seed) - x, cy + 1.0 * cell_random(cx, cy, seed + 1) - y)
            closer = distance < first
            second = np.where(closer, first, np.minimum(second, distance))
            owner = np.where(closer, cell_random(cx, cy, seed + 2), owner)
            first = np.minimum(first, distance)
    return second - first, first, owner


def skin(along, across, seed, shift=0.0, size=0.30):
    """Colour of the back at a place on the skin, in units. `shift` makes it paler or darker, about -0.5 to 0.5."""
    cloud = 0.6 * noise(along / 1.9 + 7, across / 1.5 + 3, seed) + 0.4 * noise(along / 0.8, across / 0.6, seed + 5)
    border, middle, owner = cells(along / 2.8 + 0.16 * noise(along * 2, across * 3, seed + 9), across + 0.20 * noise(along * 2, across * 3, seed + 10), size, seed + 11)
    tone = 0.46 + 1.5 * (cloud - 0.5) + shift + 0.20 * (owner - 0.5)
    colour = ramp(tone, [0.05, 0.28, 0.5, 0.72, 0.95], SKIN)
    colour = mix(colour, colour * 0.76, 0.55 * step(0.26, 0.03, border))
    colour = mix(colour, colour * 1.10 + 7, 0.8 * step(0.34, 0.10, middle))
    _, near, chance = cells(along, across, 0.62, seed + 31)
    return mix(colour, OCHRE, 0.34 * (chance > 0.80) * step(0.22, 0.10, near))


def sucker_places():
    """Distances and radii of the suckers of one row: they touch each other and shrink with the arm."""
    places, s = [], 0.5
    while s < ARM - 0.3:
        r = 0.40 * np.interp(s, *HALF_WIDTH)
        places.append((s, r))
        s += 2.15 * max(r, 0.055)
    return places


def underside(s, q, w, seed):
    """Pale pinkish skin with two rows of whitish suckers. q: arc from the middle of the underside, with its sign."""
    colour = mix(np.full((*s.shape, 3), (190, 112, 96.0)), (212, 144, 124), noise(s * 1.5, q * 3, seed))
    colour = colour * (1 - 0.16 * step(0.25, 0.0, np.abs(q) / np.maximum(w, 1e-6)))[..., None]
    disc, bowl = np.zeros(s.shape), np.zeros(s.shape)
    for at, r in sucker_places():
        for side in (1, -1):
            distance = np.hypot(s - at - (r if side < 0 else 0), q - side * 0.62 * np.interp(at, *HALF_WIDTH)) / r
            disc = np.maximum(disc, step(1.10, 0.90, distance))
            if r * DENSITY > 2.6:
                bowl = np.maximum(bowl, step(0.55, 0.32, distance))
    colour = mix(colour, (238, 214, 206), 0.92 * disc)
    return mix(colour, (198, 150, 146), 0.75 * bowl), disc


def paint_arm(attrs, seed):
    s, a, q, w, kind = (attrs[..., i] for i in range(5))
    w = np.maximum(w, 1e-6)
    share = np.abs(a) / w           # 0 along the ridge, 0.85 at the shoulder, 1.9 at the edge below
    above = np.abs(q) / w - 1       # height over that edge
    colour = skin(s, a, seed, 0.10 * step(0.7, 0.1, share) - 0.12 * step(0.8, 1.5, share) + 0.10 * step(9, 17, s))
    belly, disc = underside(s, np.where(kind > 0.5, a, np.sign(a) * q), w, seed)
    # the suckers push the edge of the skin out: a pale scalloped seam
    scallop = np.zeros(s.shape)
    for at, r in sucker_places():
        scallop = np.maximum(scallop, np.sqrt(np.clip(1 - ((s - at - np.where(a < 0, r, 0)) / r) ** 2, 0, 1)))
    reach = 0.02 + 0.24 * scallop
    colour = mix(colour, (206, 112, 84), 0.75 * (above < reach + 0.10) * (s > 0.8))
    colour = mix(colour, (222, 168, 156), 0.85 * (above < reach) * (scallop > 0.35) * (s > 0.8))
    return np.where((kind > 0.5)[..., None], belly, colour)


def paint_web(attrs):
    s, e = attrs[..., 0], attrs[..., 1]
    colour = skin(s, e * (0.7 + 0.35 * s), 71, 0.04 - 0.14 * step(0.2, 0.9, e))
    edge = (s - 4.2) / 2.4 - (1 - e)  # 0 on the free edge
    return mix(colour, (208, 128, 100), 0.8 * step(-0.07, -0.03, edge))


def lamellae(along, across, spacing, seed):
    """Wavy folds that run lengthwise and break into tongues: their pale edges, and the shadow each throws."""
    x = across / spacing + 1.5 * noise(along / 1.1, across / 1.3, seed) + 0.35 * noise(along / 0.35, across / 0.5, seed + 1)
    fold = x - np.floor(x)
    broken = step(0.34, 0.56, noise(along / 0.55, np.floor(x) * 3.7, seed + 2))
    return step(0.40, 0.72, fold) * step(0.90, 0.84, fold) * broken, step(0.86, 0.92, fold) + step(0.16, 0.02, fold)


def paint_mantle(attrs):
    v, arc, back, k = (attrs[..., i] for i in range(4))
    crest = 1 - np.abs(((k / 2) % 1) - 0.5) * 2  # 1 on a fold, 0 in the furrow
    colour = skin(v, arc, 83, 0.30 * step(0.35, -0.30, back) + 0.22 * (crest - 0.5))  # the game leaves what looks down dark
    under = step(-0.55, -0.95, back)
    edge, shadow = lamellae(v, arc, 0.62, 87)
    colour = mix(colour, colour * 0.64, 0.75 * shadow * (1 - under))
    low = step(0.35, -0.30, back)
    colour = mix(colour, OCHRE, 0.58 * edge * (1 - 0.7 * under) * (1 - 0.45 * low))
    colour = mix(colour, np.clip(colour * (1.22, 0.92, 0.80), 0, 255), low)  # pale skin in the shade would look brown
    pale = mix(skin(v, arc, 83, 0.40), (244, 128, 88), 0.6)
    colour = mix(colour, pale, 0.85 * under)
    return mix(colour, OCHRE, 0.35 * step(0.14, 0.05, v))


def paint_frill(attrs, seed):
    v, up = attrs[..., 0], attrs[..., 1]
    colour = skin(v, up, seed, 0.26 + 0.10 * up)
    return mix(colour, OCHRE, 0.85 * step(0.25, 0.75, up))


def frill_height(v, seed):
    """The outline of the flaps: pointed tongues of unequal height, all leaning backwards."""
    x = v / 0.78 + 0.25 * noise(v * 1.3, v * 0 + 0.5, seed)
    tongue = np.floor(x)
    u = x - tongue
    peak = 0.62 + 0.38 * cell_random(tongue, 0 * tongue, seed)
    return 0.20 + (peak - 0.20) * np.where(u < 0.72, (u / 0.72) ** 0.9, ((1 - u) / 0.28) ** 0.8)


def paint_head(attrs):
    v, arc, x, y, z_ = (attrs[..., i] for i in range(5))
    colour = skin(v, arc, 97, 0.04 + 0.12 * step(3.4, 4.6, arc) * step(2.6, 1.6, v))
    centre = eye_frame()[0]
    around_eye = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z_ - centre[2]) ** 2)
    colour = mix(colour, (206, 92, 54), 0.55 * step(1.7, 0.8, around_eye))  # paler round the eye and below it
    edge, shadow = lamellae(v, arc, 0.75, 101)
    low = step(0.6, 0.9, arc) * step(1.0, 1.4, around_eye)
    colour = mix(colour, colour * 0.72, 0.55 * shadow * low)
    return mix(colour, OCHRE, 0.34 * edge * low)


def paint_lid(attrs):
    turn, v, up = (attrs[..., i] for i in range(3))
    colour = skin(v * 0.8, turn * 4, 111, 0.12 + 0.10 * up)
    return mix(colour, (232, 176, 126), 0.75 * step(0.30, 0.08, v))


def paint_eye(attrs):
    """Cream iris with a golden rim, and a black level slit for a pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(214, 156, 84), (236, 198, 128), (248, 228, 176)])
    colour = mix(colour, (250, 240, 214), 0.8 * (np.abs(b) < 0.46) * (np.abs(a) < 0.76))
    colour = np.where(((np.abs(b) < 0.21) & (np.abs(a) < 0.62))[..., None], (18, 12, 14), colour)
    colour = np.where(((np.abs(a - 0.36) < 0.10) & (np.abs(b - 0.40) < 0.10))[..., None], (246, 246, 240), colour)
    return np.where((radius > 0.86)[..., None], (110, 42, 28), colour)


def paint_siphon(attrs):
    v, turn = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0.0, 0.5, 0.74, 0.80, 1.0], [(140, 42, 28), (190, 70, 42), (204, 104, 72), (238, 226, 214), (248, 242, 234)])
    return colour * (1 + 0.14 * (noise(v * 5, turn * 9, 5) - 0.5))[..., None]


PAINTERS = {"arm_0": lambda m: paint_arm(m, 41), "arm_1": lambda m: paint_arm(m, 53), "web": paint_web, "mantle": paint_mantle,
            "head": paint_head, "lid": paint_lid, "siphon": paint_siphon, "eye": paint_eye}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = PATCH["dark"]
    colour[y:y + 8, x:x + 12], alpha[y:y + 8, x:x + 12] = (62, 18, 18), True
    x, y = PATCH["papilla"]
    colour[y:y + 11, x:x + 9] = ramp(np.linspace(0, 1, 11), [0, 0.45, 1], [(226, 164, 102), (190, 84, 48), (150, 42, 26)])[:, None]
    alpha[y:y + 11, x:x + 9] = True
    x, y = PATCH["mouth"]
    ys, xs = np.mgrid[0:31, 0:31]
    colour[y:y + 31, x:x + 31] = ramp(np.hypot(xs - 15, ys - 15), [1.4, 2.2, 3.0, 4.5, 14], [(38, 24, 22), (70, 42, 36), (226, 184, 170), (196, 124, 108), (150, 78, 66)])
    alpha[y:y + 31, x:x + 31] = True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    for variant, seed in enumerate((131, 139)):
        mask, attrs = paintkit.bake(model.faces(), f"frill_{variant}", WIDTH, HEIGHT)
        colour[mask] = paint_frill(attrs[mask], seed)
        alpha[mask] = attrs[mask][:, 1] < frill_height(attrs[mask][:, 0], seed)
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces} - {"papilla"})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = [face for face in model.faces() if face.island != "papilla"]
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


# ---------------------------------------------------------------------------------------------
# Animations. An arm lies curled in the model, so its movements are given as what each of its pieces does in the
# space of the resting animal: turn by some degrees seen from above, rise by some, or point in a direction.
# `local` makes from them what each bone does relative to its parent.

def about_x(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def about_y(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def about(axis, degrees):
    x, y, z_ = unit(axis)
    cross = np.array([[0, -z_, y], [z_, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


class Arm:
    def __init__(self, name):
        self.name = name
        self.azimuth = ARMS[name][0][0]
        self.turn = np.sign(ARMS[name][0][4] - self.azimuth)  # 1 if it bends clockwise
        self.joints = np.array([point for point, *_ in path(name, JOINTS)])
        self.frames = []
        for number, pieces in enumerate(PIECES):
            # the tip is a curl: it points to where it reaches farthest
            points = np.array([point for point, *_ in path(name, pieces)])
            reach = points[np.argmax(np.linalg.norm(points - points[0], axis=1))]
            self.frames.append(self.frame(reach - points[0], path(name, [pieces[len(pieces) // 2]])[0][3]))

    @staticmethod
    def frame(along, up):
        along = unit(along)
        up = unit(up - along * np.dot(up, along))
        return np.stack([along, up, np.cross(along, up)], axis=1)

    def move(self, clip, turns, rises, body=lambda phase: np.eye(3)):
        """`turns` and `rises` give, for a phase, the degrees by which each of the four pieces is turned clockwise and raised."""
        def pose(phase):
            return [about_y(-t) @ about(np.cross(self.frames[i][:, 0], (0, 1, 0)), r)
                    for i, (t, r) in enumerate(zip(turns(phase), rises(phase)))]
        self.write(clip, pose, body)

    def point(self, clip, directions, body):
        """`directions` gives, for a phase, where each piece points and where its back looks."""
        self.write(clip, lambda phase: [self.frame(*d) @ self.frames[i].T for i, d in enumerate(directions(phase))], body)

    def write(self, clip, pose, body):
        for i in range(4):
            def rotation(phase, i=i):
                own = pose(phase)
                return angles((body(phase) if i == 0 else own[i - 1]).T @ own[i])
            before = []

            def steady(phase, rotation=rotation, before=before):
                """Keeps an angle from jumping between -180 and 180 from one keyframe to the next."""
                value = rotation(phase)
                if before:
                    value = value - 360 * np.round((value - before[0]) / 360)
                before[:] = [value]
                return value
            clip.rotate(bone_name(self.name, i), steady)


def animations():
    sine = animkit.sine
    arms = {name: Arm(name) for name in ARMS}
    lag = {name: 137.5 * i for i, name in enumerate(ARMS)}  # degrees; no two arms are in step
    clips = {}

    def breathe(clip, cycles, depth):
        clip.track("mantle", "scale", lambda phase: (1 + depth * sine(phase, cycles), 1 + depth * sine(phase, cycles), 1 + 0.3 * depth * sine(phase, cycles)))
        clip.track("siphon", "scale", lambda phase: [1 - 1.6 * depth * sine(phase, cycles, 40)] * 3)

    # Sitting: only the mantle breathes, and the tips of the arms curl and uncurl, each at its own time.
    idle = animkit.Clip(9.0, 32)
    breathe(idle, 2, 0.05)
    idle.rotate("mantle", lambda phase: (1.2 * sine(phase, 2, 60), 1.5 * sine(phase, 1), 0))
    for name, arm in arms.items():
        wave = lambda phase, late, l=lag[name]: sine(phase, 1, l + late)
        arm.move(idle, lambda phase, w=wave, t=arm.turn: (0, 1.5 * t * w(phase, 0), 5 * t * w(phase, 40), 15 * t * w(phase, 90)),
                 lambda phase, w=wave: (0, 0, 1.5 + 1.5 * w(phase, 30), 6 + 6 * w(phase, 120)))
    clips["idle"] = idle

    # Crawling, arms first. Each arm in turn is lifted a little, reaches ahead, takes hold and pulls; those behind
    # push by stretching while the body moves on.
    swim = animkit.Clip(3.6, 28)
    order = {"arm_1": 0.0, "arm_5": 0.5, "arm_2": 0.62, "arm_6": 0.12, "arm_3": 0.25, "arm_7": 0.75, "arm_4": 0.87, "arm_8": 0.37}
    lean = lambda phase: about_x(-3 + 2 * sine(phase, 2))
    swim.rotate("body", lambda phase: angles(lean(phase)))
    swim.track("body", "position", lambda phase: (0.10 * sine(phase, 1), 0.10 * sine(phase, 2, 70), -0.12 * sine(phase, 2, 160)))
    swim.rotate("mantle", lambda phase: (2.5 * sine(phase, 2, 110), 4.0 * sine(phase, 1, 60), 2.0 * sine(phase, 1, 90)))
    breathe(swim, 1, 0.035)
    for name, arm in arms.items():
        ahead = np.cos(np.radians(arm.azimuth))
        aside = np.sin(np.radians(arm.azimuth))

        def stride(phase, begin):
            """-1 at the rear, 1 in front; and how high the arm is lifted on the way there."""
            at = (phase - begin) % 1.0
            if at < 0.4:
                return -np.cos(np.pi * at / 0.4), np.sin(np.pi * at / 0.4) ** 2
            return 1 - 2 * (at - 0.4) / 0.6, 0.0

        def turns(phase, arm=arm, begin=order[name], ahead=ahead, aside=aside):
            now, late = stride(phase, begin)[0], stride(phase, begin + 0.06)[0]
            swing = -9 * aside * now
            stretch = -arm.turn * (np.sign(ahead) * (0.4 + 0.6 * abs(ahead)))
            return swing, swing + 10 * stretch * now, swing + 20 * stretch * late, swing + 28 * stretch * late - 8 * arm.turn * now

        def rises(phase, begin=order[name]):
            lift, late = stride(phase, begin)[1], stride(phase, begin + 0.06)[1]
            return 5 * lift, 4 * lift, 2 * late - 3 * lift, 3 + 7 * late
        arm.move(swim, turns, rises, lean)
    clips["swim"] = swim

    # Fleeing: jetting away mantle first, which is ahead after half a turn of the root. The body is raised until its
    # crown looks along the line of movement, the arms trail in one bundle with their backs outwards.
    dart = animkit.Clip(1.8, 18)
    raised, level = about_x(52), about_x(8)
    dart.hold("body", "rotation", angles(raised))
    beat = lambda phase, late=0: max(0.0, sine(phase, 2, late)) ** 0.7 - 0.5  # pressed together or filled
    dart.rotate("mantle", lambda phase: angles(raised.T @ level))
    dart.hold("mantle", "position", (0, -0.25, -0.30))
    dart.track("mantle", "scale", lambda phase: (0.94 - 0.12 * beat(phase), 0.94 - 0.12 * beat(phase), 1.06 + 0.04 * beat(phase)))
    dart.track("siphon", "scale", lambda phase: [1.05 + 0.2 * beat(phase)] * 3)
    funnel = Arm.frame((0, -0.25, -1), (0, 1, 0)) @ Arm.frame(SIPHON[-1][0] - SIPHON[0][0], (0, 1, 0)).T  # it blows past the arms
    dart.hold("siphon", "rotation", angles(raised.T @ funnel))
    dart.hold("siphon", "position", (-0.50, -0.27, -0.11))
    for name in ("eye_right", "eye_left"):  # the pupils of an octopus stay level however it lies
        dart.hold(name, "rotation", angles(raised.T))
    pivot = np.array(BODY)
    roots = {name: pivot + raised @ (arm.joints[0] - pivot) for name, arm in arms.items()}
    centre = np.mean(list(roots.values()), axis=0)
    for name, arm in arms.items():
        out = unit((roots[name] - centre) * (1, 1, 0))

        def directions(phase, out=out, l=lag[name]):
            spread = 0.055 * beat(phase, 60)
            wag = np.cross(out, (0, 0, 1)) * 0.05 * sine(phase, 1, l)
            slopes = (0.17 - spread, -0.05 - spread, -0.13 + spread, -0.12 + spread)
            return [(np.array([0, 0, -1]) + slope * out + k * wag, out) for k, slope in enumerate(slopes)]
        arm.point(dart, directions, lambda phase: raised)
        shift = raised.T @ (0.18 * out + (0, 0, 0.45))  # a little over the edge of the crown, which would stand out
        dart.hold(name, "position", (-shift[0], shift[1], shift[2]))
    dart.hold("root", "rotation", (0, 180, 0))
    dart.hold("root", "scale", (0.97, 0.97, 1.09))
    dart.hold("root", "position", DART_SHIFT)
    clips["dart"] = dart

    # Out of the water there is nothing to carry it: it lies there flat, the mantle sagged to the ground, and its
    # arms creep about.
    flop = animkit.Clip(7.0, 32)
    flop.hold("root", "scale", (1.08, 0.62, 1.08))
    flop.track("body", "position", lambda phase: (0.08 * sine(phase, 1), 0, 0.08 * sine(phase, 1, 90)))
    flop.track("mantle", "scale", lambda phase: (1.12 + 0.03 * sine(phase, 2), 0.80 + 0.05 * sine(phase, 2), 1.02))
    flop.rotate("mantle", lambda phase: (-15 + 1.5 * sine(phase, 2, 60), 5 + 2 * sine(phase, 1), 0))
    for name, arm in arms.items():
        wave = lambda phase, late, l=lag[name]: sine(phase, 1, l + late)
        arm.move(flop, lambda phase, w=wave: (5 * w(phase, 0), 11 * w(phase, 50), 18 * w(phase, 100), 30 * w(phase, 150)),
                 lambda phase, w=wave: (0, 1 + w(phase, 0), 4 + 4 * w(phase, 60), 9 + 9 * w(phase, 120)))
    clips["flop"] = flop
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    octopus = build()
    check_layout(octopus)
    print(f"{len(octopus.faces())} faces, {octopus.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", octopus.json(bounds=(3, 2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(octopus) if args.layout else paint(octopus)))
