"""Atlantic white-spotted octopus (Callistoctopus macropus): model, texture and animations.

    python tools/species/atlantic_white_spotted_octopus.py            writes the three asset files
    python tools/species/atlantic_white_spotted_octopus.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size, from the tip of the mantle to the tips of the stretched arms:
16 units to the block, so 12.8 units. Mantle 1.95, head 0.9, longest arms 9.95 units from the mouth. The model
rests on the ground, y = 0, with its arms spread: head and crown in front, the small pointed mantle behind.

An arm is a tube along a path that is given by its heading at some distances from the crown, cut into four stiff
pieces, one for each bone. All arms are the same one at four scales, for the first pair is the longest and stoutest
and the fourth the shortest. So they share the texture of one of two painted arms, turned over or not, and its
texels stay square. Distances along an arm (s) are those of the longest.
Azimuths and headings are degrees from the front (-Z) towards the animal's right (+X).
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "atlantic_white_spotted_octopus"
WIDTH, HEIGHT = 512, 256
DENSITY = 40        # texels per unit on the arms: a texel is about 1.5 mm of octopus
BODY_DENSITY = 56   # on mantle and head, for round spots
EYE_DENSITY = 84


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def direction(azimuth):
    return np.array([np.sin(np.radians(azimuth)), 0.0, -np.cos(np.radians(azimuth))])


# ---------------------------------------------------------------------------------------------
# Arms.

CROWN = np.array([0.0, 0.0, 0.10])   # the mouth, seen from above
ROOT = 0.50                          # distance of the first joint of an arm from the mouth
ARM = 9.45                           # length of the longest arms from there
JOINTS = (0.0, 2.5, 4.9, 7.0)        # where the four bones of an arm begin
PIECES = ((0.0, 0.85, 1.7, 2.5), (2.5, 3.3, 4.1, 4.9), (4.9, 5.6, 6.3, 7.0), (7.0, 7.45, 7.85, 8.25, 8.65, 9.05, 9.45))
THREE_SIDED = 7.0                    # from here on an arm is too thin for more than a back of two sides and an underside
HALF_WIDTH = ((0.0, 0.9, 2.5, 4.9, 7.0, 8.2, 9.0, 9.45), (0.255, 0.265, 0.245, 0.195, 0.13, 0.08, 0.045, 0.014))
SCALE = {"arm_1": 1.0, "arm_5": 1.0, "arm_2": 0.88, "arm_6": 0.88, "arm_3": 0.78, "arm_7": 0.78, "arm_4": 0.69, "arm_8": 0.69}

# The resting pose: for each arm its heading at the distances HEADING_AT, the first being the azimuth of its root.
# Found by a search for soft bends with which they do not lie on each other within a circle of 10.8 units. The tip is rolled over, so that the suckers look out of its curl.
HEADING_AT = (0, 1.9, 3.1, 4.3, 5.5, 6.5, 7.5, 8.4, 9.45)
ARMS = {
    "arm_1": (18, 14, 24, 50, 88, 129, 185, 297, 442),
    "arm_2": (62, 51, 50, 70, 105, 149, 196, 307, 452),
    "arm_3": (108, 125, 119, 103, 76, 43, 2, -100, -233),
    "arm_4": (155, 139, 131, 125, 108, 88, 47, -48, -172),
    "arm_5": (-20, -1, -4, -31, -72, -113, -164, -275, -420),
    "arm_6": (-64, -74, -74, -51, -23, 7, 67, 174, 314),
    "arm_7": (-108, -105, -95, -79, -57, -38, 31, 130, 258),
    "arm_8": (-155, -138, -133, -146, -173, -205, -259, -363, -499),
}
ROLL = 75
ROOT_HEIGHT = ((0, 0.8, 1.6, 2.5, 9.5), (0.42, 0.28, 0.12, 0.0, 0.0))  # the arms come down from the crown


def section(s):
    """Cross-section of an arm: points (to the right, up) from the middle of the back round the right side to
    the underside, and back up the left. The underside is flat."""
    w = np.interp(s, *HALF_WIDTH)
    h = w * 0.86
    return w, np.array([(0, h), (w, 0.05 * h), (0.78 * w, -0.72 * h), (-0.78 * w, -0.72 * h), (-w, 0.05 * h)])


FINE = np.linspace(0, ARM, 190)


def smooth(values, width):
    kernel = np.hanning(width)
    return np.convolve(np.pad(values, width // 2, mode="edge"), kernel / kernel.sum(), mode="valid")


def on_ground(name):
    """Course of an arm, and where it runs seen from above."""
    headings = ARMS[name]
    course = np.radians(smooth(np.interp(FINE, HEADING_AT, headings), 15))
    steps = np.stack([np.sin(course), np.zeros(len(FINE)), -np.cos(course)], axis=1) * FINE[1] * SCALE[name]
    return course, CROWN + ROOT * direction(headings[0]) + np.cumsum(steps, axis=0) - steps[0]


@functools.lru_cache(maxsize=None)
def course_of(name):
    """The middle of an arm in space, and how far it is rolled over, at each of the distances FINE."""
    _, ground = on_ground(name)
    roll = np.interp(FINE, (4.6, ARM), (0, ROLL * np.sign(ARMS[name][-1] - ARMS[name][5])))
    lowest = []
    for s, r in zip(FINE, np.radians(roll)):
        _, points = section(s)
        lowest.append(SCALE[name] * (points[:, 1] * np.cos(r) - points[:, 0] * np.sin(r)).min())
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
    shrink *= SCALE[name]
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


ARM_BACK, ARM_BELLY = 22, 10          # texels on either side of the middle of the back and of the underside
ARM_ROWS = {0: 23, 1: 89}              # row of the middle of the back of the two painted arms
CAP = 0.78                            # how far a piece reaches back into the one before, in half widths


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
        thin = s0 >= THREE_SIDED
        if thin:  # from the middle of the back straight to the edge of the underside
            right0, right1, left0, left1 = ([row[0], row[2]] for row in (right0, right1, left0, left1))
        for kind, row0, row1, picks in ((0, right0, right1, ((0, 2),) if thin else ((0, 1), (1, 2))), (0, left0, left1, ((0, 3),) if thin else ((0, 4), (4, 3))), (1, belly0, belly1, ((2, 3),))):
            for k, (a, b) in enumerate(picks):
                ends = [corner(s0, kind, *row0[k], w0), corner(s1, kind, *row1[k], w1), corner(s1, kind, *row1[k + 1], w1), corner(s0, kind, *row0[k + 1], w0)]
                mesh.add([r0[a], r1[a], r1[b], r0[b]], [uv for uv, _ in ends], inside=middle, island=f"arm_{variant}",
                         attrs=[more for _, more in ends], mirrored=bool(hidden or not first_use))


def add_far_piece(mesh, name, number, variant, mirrored):
    """The same from afar: a roof of two sheets."""
    stations = {0: (0.0, 2.5), 1: (2.5, 4.9), 2: (4.9, 5.95, 7.0), 3: (7.0, 7.85, 8.65, 9.45)}[number]
    for s0, s1 in zip(stations, stations[1:]):
        r0, r1 = arm_ring(name, s0), arm_ring(name, s1)
        _, right0, left0, _ = arm_flat(s0, mirrored)
        _, right1, left1, _ = arm_flat(s1, mirrored)
        for side0, side1, k, other in ((right0, right1, 2, 3), (left0, left1, 3, 2)):
            edge0, edge1 = (ring_[k] + 0.22 * (ring_[k] - ring_[other]) for ring_ in (r0, r1))  # as wide as the arm is at half its height
            uvs = [(4 + s * DENSITY, ARM_ROWS[variant] + a * DENSITY) for s, a in ((s0, side0[0][0]), (s1, side1[0][0]), (s1, side1[1][0]), (s0, side0[1][0]))]
            mesh.add([r0[0], r1[0], edge1, edge0], uvs, inside=(r0[[2, 3]].mean(axis=0) + r1[[2, 3]].mean(axis=0)) / 2, island=f"arm_{variant}", mirrored=True)


# The web: on both sides of each arm a sheet to a line beyond the middle towards the next arm. It hangs lower there.
WEB_AT = PIECES[0]                    # along the arm, at its rings
WEB_REACH = (0.66, 0.66, 0.60, 0.0)   # share of the way to the same place on the next arm
WEB_BACK = (0.0, 0.12, 0.55, 0.0)     # how much nearer to the mouth than the arm, in units
WEB_CORNER, WEB_SIZE = (137, 136), 40


def add_web(mesh, name, order, first_use, far=False):
    place = order.index(name)
    centre = CROWN + (0, 0.3, 0)
    own = [arm_ring(name, s) for s in WEB_AT]
    for turn, near in ((1, 1), (-1, 4)):  # clockwise neighbour on the right
        other = order[(place + turn) % 8]
        theirs = [arm_ring(other, s) for s in WEB_AT]
        inner, outer = [], []
        for i, s in enumerate(WEB_AT):
            a, b = own[i][near], theirs[i][4 if near == 1 else 1]
            edge = a + WEB_REACH[i] * (b - a)
            edge = edge - WEB_BACK[i] * unit((edge - centre) * (1, 0, 1))
            if 0 < i < 3:
                edge[1] = max(0.04, edge[1] - 0.06 * i)
            inner.append(a), outer.append(edge)
        steps = ((0, 1), (1, 2), (2, 3)) if not far else ((0, 2),)
        for i, j in steps:
            ends = [(i, 0), (j, 0), (j, 1), (i, 1)]
            mesh.add([inner[i], inner[j], outer[j], outer[i]], [(WEB_CORNER[0] + WEB_AT[k] * DENSITY, WEB_CORNER[1] + e * WEB_SIZE) for k, e in ends],
                     outward=(0, 1, 0), island="web", attrs=[(WEB_AT[k], e, 0) for k, e in ends], mirrored=far or not first_use or turn == -1)


# ---------------------------------------------------------------------------------------------
# Head and crown: rings from the neck over the head down into the crown. Each stands on a plane that is turned
# from upright (0) to lying (90), and is given from the middle of the back to the middle of the belly.

#        y     z     turn  half width, up, down
HEAD = [(1.12, 1.14, -8, 0.28, 0.24, 0.27),
        (1.14, 0.78, -4, 0.32, 0.29, 0.32),
        (1.17, 0.52, 10, 0.37, 0.33, 0.40),
        (1.10, 0.30, 34, 0.38, 0.37, 0.46),
        (0.92, 0.16, 60, 0.46, 0.46, 0.52),
        (0.62, 0.10, 82, 0.72, 0.74, 0.72)]
HEAD_POINTS = np.radians([0, 38, 75, 110, 145, 180])
HEAD_CORNER = (4, 136)

# Mantle: y and z of the middle, half width, up, down, turn of the ring.
MANTLE = [(1.13, 1.00, 0.33, 0.28, 0.38, -6),
          (1.16, 1.22, 0.45, 0.38, 0.47, -8),
          (1.17, 1.52, 0.51, 0.43, 0.51, -4),
          (1.15, 1.86, 0.49, 0.41, 0.47, 2),
          (1.10, 2.22, 0.385, 0.32, 0.36, 6),
          (1.04, 2.56, 0.235, 0.195, 0.21, 8),
          (1.00, 2.80, 0.11, 0.09, 0.10, 8)]
TIP = (0.0, 0.985, 2.95)
MANTLE_POINTS = np.radians(np.arange(0, 361, 30))
MANTLE_CORNER = (394, 91)             # column of the front edge, row of the middle of the back
NECK = np.array([0.0, 1.13, 0.98])
BODY = (0.0, 0.80, 0.25)             # what the body turns about
DART_SHIFT = (0.0, 0.7, -2.9)        # brings the jetting octopus to the middle, 1.5 units above the ground


def ring(y, z, turn, width, up, down, angles):
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    points = []
    for angle in angles:
        x, h = np.sin(angle) * width, np.cos(angle)
        # a little squarer than an ellipse
        h *= up if h > 0 else down
        points.append((x, y + h * c, z - h * s))
    return np.array(points)


def arcs(points):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def add_head(mesh, far=False):
    rings = [ring(y, z, turn, w, u, d, HEAD_POINTS) for y, z, turn, w, u, d in HEAD]
    along = np.concatenate([[0], np.cumsum([np.linalg.norm(b[1:4].mean(axis=0) - a[1:4].mean(axis=0)) for a, b in zip(rings, rings[1:])])])
    flat = [[(HEAD_CORNER[0] + arc * BODY_DENSITY, HEAD_CORNER[1] + v * BODY_DENSITY) for arc in arcs(r)] for r, v in zip(rings, along)]
    steps, points = ((1, 3), (3, 5)) if far else [(i, i + 1) for i in range(len(rings) - 1)], (0, 2, 5) if far else range(6)
    points = list(points)
    for i, j in steps:
        middle = np.array([0, (rings[i][[0, -1], 1].mean() + rings[j][[0, -1], 1].mean()) / 2, (rings[i][[0, -1], 2].mean() + rings[j][[0, -1], 2].mean()) / 2])
        for a, b in zip(points, points[1:]):
            corners = [(i, a), (j, a), (j, b), (i, b)]
            for side in (1, -1):
                mesh.add([rings[r][k] * (side, 1, 1) for r, k in corners], [flat[r][k] for r, k in corners], inside=middle, island="head",
                         attrs=[(along[r], arcs(rings[r])[k], *rings[r][k]) for r, k in corners], mirrored=far or side == -1)


def mantle_rings():
    rings = [ring(y, z, turn, w, u, d, MANTLE_POINTS) for y, z, w, u, d, turn in MANTLE]
    along = np.concatenate([[0], np.cumsum([np.linalg.norm(b[[0, 3, 9]].mean(axis=0) - a[[0, 3, 9]].mean(axis=0)) for a, b in zip(rings, rings[1:])])])
    return rings, along


def mantle_uv(points, v):
    arc = arcs(points)
    return [(MANTLE_CORNER[0] + v * BODY_DENSITY, MANTLE_CORNER[1] + (a - arc[6]) * BODY_DENSITY) for a in arc[:-1]] + [(MANTLE_CORNER[0] + v * BODY_DENSITY, MANTLE_CORNER[1] + arc[6] * BODY_DENSITY)]


def add_mantle(mesh, far=False):
    rings, along = mantle_rings()
    # start the walk round each ring at the belly, so that the seam lies there
    rings = [np.concatenate([r[6:12], r[:7]]) for r in rings]
    flat = [mantle_uv(r, v) for r, v in zip(rings, along)]
    steps = ((0, 2), (2, 4), (4, 6)) if far else [(i, i + 1) for i in range(len(rings) - 1)]
    points = [0, 3, 6, 9, 12] if far else list(range(13))
    for i, j in steps:
        middle = (rings[i][:12].mean(axis=0) + rings[j][:12].mean(axis=0)) / 2
        for a, b in zip(points, points[1:]):
            corners = [(i, a), (j, a), (j, b), (i, b)]
            mesh.add([rings[r][k] for r, k in corners], [flat[r][k] for r, k in corners], inside=middle, island="mantle",
                     attrs=[(along[r], arcs(rings[r])[k] - arcs(rings[r])[6], np.cos(MANTLE_POINTS[k] + np.pi)) for r, k in corners], mirrored=far)
    last = rings[-1]
    if not far:
        for a in range(0, 12, 2):
            mesh.add([last[a], last[a + 1], last[a + 2], TIP], [flat[-1][a], flat[-1][a + 1], flat[-1][a + 2], (flat[-1][6][0] - 2, flat[-1][6][1])],
                     outward=(0, 0, 1), island="mantle", mirrored=True)
        # the opening of the mantle: a dark step from its edge to the neck, wide below, closed on the back
        edge, throat = rings[0], ring(1.12, 1.06, -6, 0.29, 0.25, 0.28, MANTLE_POINTS)
        throat = np.concatenate([throat[6:12], throat[:7]])
        x, y = PATCH["dark"]
        for a in (0, 1, 2, 3, 8, 9, 10, 11):
            mesh.add([edge[a], edge[a + 1], throat[a + 1], throat[a]], [(x + 1, y + 1), (x + 9, y + 1), (x + 9, y + 5), (x + 1, y + 5)], outward=(0, 0, -1), island="dark", mirrored=True)


PATCH = {"dark": (240, 172), "papilla": (258, 172), "mouth": (272, 154)}
EYE = {"centre": (0.345, 1.445, 0.45), "normal": (0.88, 0.20, -0.32), "radius": 0.145}
EYE_CORNER, LID_CORNER = (240, 136), (272, 136)
SIPHON_CORNER = (330, 136)


def eye_frame():
    normal = unit(EYE["normal"])
    ahead = unit(np.array([0, 0, -1]) - normal * np.dot(normal, (0, 0, -1)))
    up = np.cross(normal, ahead)
    return np.array(EYE["centre"]), normal, ahead, up if up[1] > 0 else -up


def on_head(point):
    """Lowers a point above the head to just under its skin, so that the mound of the eye has no open back."""
    y, _, _, width, up, _ = HEAD[2]
    x = min(point[0], width)
    return np.array([point[0], min(point[1], y - 0.03 + up * np.sqrt(1 - (x / width) ** 2)), point[2]])


def add_eye(ball, side, first_use, far=False):
    """A mound on the head, and on it the eye: an eight-cornered disc under a lid."""
    centre, normal, ahead, up = eye_frame()
    flip = np.array([side, 1, 1])
    r = EYE["radius"]
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + np.sin(t) * up for t in turns]
    disc = [centre + r * w for w in wheel]
    size = r * EYE_DENSITY * 2.1

    def eye_uv(t, reach):
        return (EYE_CORNER[0] + size / 2 - np.cos(t) * reach * r * EYE_DENSITY, EYE_CORNER[1] + size / 2 - np.sin(t) * reach * r * EYE_DENSITY)
    for a, b, c, d in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        ball.add([disc[i] * flip for i in (a, b, c, d)], [eye_uv(turns[i], 1) for i in (a, b, c, d)], outward=normal * flip, island="eye",
                 attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in (a, b, c, d)], mirrored=not first_use or far)
    if far:
        return
    foot = [on_head(centre - 0.20 * normal + (1.75 + 0.45 * abs(w @ ahead)) * r * w) for w in wheel]
    rim = [centre + 0.030 * normal + 1.02 * r * w for w in wheel]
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
SIPHON = [(np.array((-0.16, 0.90, 1.00)), 0.15), (np.array((-0.36, 0.85, 0.84)), 0.125), (np.array((-0.53, 0.87, 0.67)), 0.09)]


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
            mesh.add([rings[r][m] for r, m in corners], [(x + 1 + 15 * r, y + 1 + 6 * m) for r, m in corners], inside=(line[i][0] + line[i + 1][0]) / 2, island="siphon",
                     attrs=[(r / 2, m / 6) for r, m in corners])
    hole = [line[-1][0] - 0.05 * along + 0.8 * line[-1][1] * (np.cos(t) * a + np.sin(t) * b) for t in turns[:6]]
    u, v = PATCH["dark"]
    for i in (0, 3):
        mesh.add([hole[i], hole[i + 1], hole[(i + 2) % 6], hole[(i + 3) % 6]], [(u + 1, v + 1), (u + 9, v + 1), (u + 9, v + 5), (u + 1, v + 5)], outward=along, island="dark", mirrored=True)


def add_mouth(mesh):
    """Between the arms, seen only from below: a ring of lips and the tip of the beak."""
    rim = [CROWN + (0, 0.50, 0) + 0.52 * direction(a) for a in range(0, 360, 45)]
    x, y = PATCH["mouth"]
    uvs = [(x + 8 + 7 * np.sin(np.radians(a)), y + 8 - 7 * np.cos(np.radians(a))) for a in range(0, 360, 45)]
    for picks in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        mesh.add([rim[i] for i in picks], [uvs[i] for i in picks], outward=(0, -1, 0), island="mouth", mirrored=True)


def pivots():
    places = {name: [point for point, *_ in path(name, JOINTS)] for name in ARMS}
    return places


def around():
    """The arms clockwise, seen from above."""
    return sorted(ARMS, key=lambda name: ARMS[name][0] % 360)


def bone_name(arm, number):
    return arm if number == 0 else f"{arm}_{number + 1}"


PAPILLAE = ((1, 1), (2, 11), (3, 1), (3, 10), (4, 0), (4, 2))  # ring and point of the mantle: white spots that stand up
STYLE = {"arm_1": (0, False), "arm_2": (1, False), "arm_3": (0, True), "arm_4": (1, True),
         "arm_5": (1, True), "arm_6": (0, False), "arm_7": (1, False), "arm_8": (0, True)}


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
    rings, _ = mantle_rings()
    for i, k in PAPILLAE:
        foot = rings[i][k]
        out = unit(foot - np.array([0, MANTLE[i][0], MANTLE[i][1]]))
        add_cone(mantle, foot - 0.02 * out, foot + 0.05 * out + (0, 0, 0.02), 0.05)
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
# Painting. Brick to orange red skin with a fine grain, and white spots: scattered on mantle and head, in rows on the arms.

SKIN = [(118, 34, 18), (152, 48, 22), (182, 64, 28), (206, 86, 38), (226, 118, 62)]
WHITE = (244, 246, 240)
PALE = (228, 148, 104)


def skin(x, y, seed, shift=0.0):
    """Colour of the back at a place on the skin, in units. `shift` makes it paler or darker, about -0.5 to 0.5."""
    cloud = 0.6 * noise(x / 0.8 + 7, y / 0.8 + 3, seed) + 0.4 * noise(x / 0.3, y / 0.3, seed + 5)
    grain = noise(x / 0.05, y / 0.05, seed + 9)
    tone = 0.5 + 0.75 * (cloud - 0.5) + shift + 0.16 * (grain - 0.5)
    return ramp(tone, [0.05, 0.28, 0.5, 0.72, 0.95], SKIN)


def spotted(colour, distance, density):
    """Lays white over the places with a negative distance from the edge of the nearest spot: a crisp edge one texel wide."""
    return mix(colour, WHITE, step(0.5, -0.5, distance * density))


def scatter(count, spread, gap, sizes, seed, first=()):
    """Places and radii of spots strewn over a surface: `spread` maps two random numbers to a place, or to None."""
    spots = list(first)
    for i in range(count):
        place = spread(cell_random(i, 1, seed), cell_random(i, 2, seed))
        radius = sizes[0] + (sizes[1] - sizes[0]) * cell_random(i, 3, seed) ** 1.6
        if place and all(np.hypot(place[0] - x, place[1] - y) > gap + 0.8 * (radius + r) for x, y, r in spots):
            spots.append((*place, float(radius)))
    return spots


def nearest(x, y, spots):
    """How far a place is from the edge of the nearest spot, negative within it."""
    result = np.full(x.shape, 9.0)
    for cx, cy, r in spots:
        result = np.minimum(result, np.hypot(x - cx, y - cy) - r)
    return result


def sucker_places():
    """Distances and radii of the suckers of one row: small, they touch each other and shrink with the arm."""
    places, s = [], 0.2
    while s < ARM - 0.15:
        r = 0.38 * np.interp(s, *HALF_WIDTH)
        places.append((s, r))
        s += 2.15 * max(r, 0.03)
    return places


def underside(s, q, w, seed):
    """Pale skin with two rows of suckers. q: arc from the middle of the underside, with its sign."""
    colour = mix(np.full((*s.shape, 3), (212, 122, 84.0)), PALE, noise(s * 3, q * 6, seed))
    colour = colour * (1 - 0.14 * step(0.25, 0.0, np.abs(q) / np.maximum(w, 1e-6)))[..., None]
    disc, bowl = np.zeros(s.shape), np.zeros(s.shape)
    for at, r in sucker_places():
        for side in (1, -1):
            distance = np.hypot(s - at - (r if side < 0 else 0), q - side * 0.58 * np.interp(at, *HALF_WIDTH)) / r
            disc = np.maximum(disc, step(1.06, 0.86, distance))
            if r * DENSITY > 2.2:
                bowl = np.maximum(bowl, step(0.55, 0.30, distance))
    colour = mix(colour, (244, 210, 186), 0.92 * disc)
    return mix(colour, (208, 142, 116), 0.75 * bowl), disc


def arm_spots():
    """The rows of white spots along an arm: one along each edge right to the tip, where they stand closest, and one
    on each side of the ridge as long as there is room for it. (distance, arc from the ridge, half length along, across)"""
    spots = []
    for side in (1, -1):
        s = 0.18 if side > 0 else 0.30
        while s < ARM - 0.1:
            w = np.interp(s, *HALF_WIDTH)
            spots.append((s, side * 1.12 * w, max(0.026, 0.19 * w), max(0.028, 0.27 * w)))
            s += 0.11 + 0.95 * w
        s = 0.35 if side > 0 else 0.55
        while s < 6.6:
            w = np.interp(s, *HALF_WIDTH)
            spots.append((s, side * 0.47 * w, 0.27 * w, 0.24 * w))
            s += 0.24 + 1.7 * w
    return spots


def paint_arm(attrs, seed):
    s, a, q, w, kind = (attrs[..., i] for i in range(5))
    share = np.abs(a) / np.maximum(w, 1e-6)  # 0 along the ridge, about 1.3 at the side, 1.9 at the edge below
    colour = skin(s, a, seed, 0.02 - 0.08 * step(0.5, 0.1, share) + 0.10 * step(0.8, 1.4, share) + 0.05 * step(5, 9, s))
    colour = mix(colour, (206, 104, 62), 0.6 * step(1.5, 1.85, share))
    belly, disc = underside(s, np.where(kind > 0.5, a, np.sign(a) * q), w, seed)
    colour = mix(colour, belly, (kind < 0.5) * disc)
    distance = np.full(s.shape, 9.0)
    for at, arc, along, across in arm_spots():
        size = min(along, across)
        distance = np.minimum(distance, (np.hypot((s - at) / along, (a - arc) / across) - 1) * size)
    colour = spotted(colour, distance, DENSITY)
    return np.where((kind > 0.5)[..., None], belly, colour)


def paint_web(attrs):
    """Thinner and paler than the arms, with rows of spots that go on from theirs and become dashes towards the edge."""
    s, e = attrs[..., 0], attrs[..., 1]
    colour = skin(s, e * 0.5, 71, 0.10 - 0.16 * step(0.4, 1.0, e))
    distance = np.full(s.shape, 9.0)
    for at in np.arange(0.75, 2.4, 0.36):
        distance = np.minimum(distance, (np.hypot((s - at) / 0.06, (e - 0.22) / 0.09) - 1) * 0.06)
        distance = np.minimum(distance, (np.hypot((s - at - 0.55) / 0.055, (e - 0.58) / 0.11) - 1) * 0.055)
    return spotted(colour, distance, DENSITY)


def paint_mantle(attrs):
    v, arc, back = (attrs[..., i] for i in range(3))
    colour = skin(v, arc, 83, 0.10 - 0.16 * step(0.0, 0.9, back))
    colour = mix(colour, PALE, 0.65 * step(-0.45, -0.95, back))
    rings, along = mantle_rings()
    whole = [arcs(r)[-1] for r in rings]
    raised = [(along[i], arcs(np.concatenate([rings[i][6:12], rings[i][:7]]))[(k + 6) % 12] - whole[i] / 2, 0.055) for i, k in PAPILLAE]

    def spread(a, b):
        place = 0.08 + a * (along[-1] - 0.22)
        reach = 0.38 * np.interp(place, along, whole)
        arc = (2 * b - 1) * 1.45
        return (place, arc) if abs(arc) < reach else None
    return spotted(colour, nearest(v, arc, scatter(900, spread, 0.125, (0.032, 0.088), 7, raised)), BODY_DENSITY)


def paint_head(attrs):
    v, arc, x, y, z_ = (attrs[..., i] for i in range(5))
    colour = skin(arc, v, 97, 0.02 - 0.06 * step(0.4, 0.0, arc))
    centre = eye_frame()[0]
    around_eye = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z_ - centre[2]) ** 2)
    colour = mix(colour, colour * 0.86, step(0.42, 0.28, around_eye))
    spots = scatter(500, lambda a, b: (0.10 + 2.0 * a, 0.08 + 1.5 * b), 0.12, (0.032, 0.078), 23)
    return spotted(colour, nearest(arc, v, spots), BODY_DENSITY)


def paint_lid(attrs):
    turn, v, up = (attrs[..., i] for i in range(3))
    colour = skin(turn * 1.6, v * 0.3, 111, 0.05 + 0.06 * up)
    colour = mix(colour, (226, 122, 56), 0.7 * step(0.25, 0.05, v))
    # white over the eye, as nearly all of them have it
    return mix(colour, WHITE, step(3.1, 2.3, np.hypot((turn * 8 - 1.5) * 6, (v - 0.45) * 10)))


def paint_eye(attrs):
    """Golden orange iris and a level black slit for a pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(244, 112, 30), (255, 152, 42), (255, 204, 104)])
    colour = np.where(((np.abs(b + 0.02) < 0.17) & (np.abs(a) < 0.60))[..., None], (20, 10, 12), colour)
    colour = np.where(((np.abs(a - 0.36) < 0.09) & (np.abs(b - 0.34) < 0.09))[..., None], (250, 244, 226), colour)
    return np.where((radius > 0.86)[..., None], (112, 36, 20), colour)


def paint_siphon(attrs):
    v, turn = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0.0, 0.6, 1.0], [(176, 70, 34), (216, 118, 70), (238, 170, 128)])
    return colour * (1 + 0.16 * (noise(v * 5, turn * 9, 5) - 0.5))[..., None]


PAINTERS = {"arm_0": lambda m: paint_arm(m, 41), "arm_1": lambda m: paint_arm(m, 53), "web": paint_web, "mantle": paint_mantle,
            "head": paint_head, "lid": paint_lid, "siphon": paint_siphon, "eye": paint_eye}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = PATCH["dark"]
    colour[y:y + 8, x:x + 12], alpha[y:y + 8, x:x + 12] = (64, 20, 16), True
    x, y = PATCH["papilla"]
    colour[y:y + 11, x:x + 9] = ramp(np.linspace(0, 1, 11), [0, 1], [WHITE, (242, 214, 194)])[:, None]
    alpha[y:y + 11, x:x + 9] = True
    x, y = PATCH["mouth"]
    ys, xs = np.mgrid[0:17, 0:17]
    colour[y:y + 17, x:x + 17] = ramp(np.hypot(xs - 8, ys - 8), [1.2, 2.0, 2.8, 4.5, 8], [(38, 24, 22), (70, 42, 36), (240, 190, 160), (222, 140, 100), (190, 96, 62)])
    alpha[y:y + 17, x:x + 17] = True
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
        self.azimuth = ARMS[name][0]
        self.turn = np.sign(ARMS[name][-1] - ARMS[name][5])  # 1 if its tip curls clockwise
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
    idle = animkit.Clip(5.6, 28)
    breathe(idle, 2, 0.05)
    idle.rotate("mantle", lambda phase: (1.2 * sine(phase, 2, 60), 1.5 * sine(phase, 1), 0))
    for name, arm in arms.items():
        wave = lambda phase, late, l=lag[name]: sine(phase, 1, l + late)
        arm.move(idle, lambda phase, w=wave, t=arm.turn: (0, 2 * t * w(phase, 0), 6 * t * w(phase, 40), 18 * t * w(phase, 90)),
                 lambda phase, w=wave: (0, 0, 1.5 + 1.5 * w(phase, 30), 6 + 6 * w(phase, 120)))
    clips["idle"] = idle

    # Crawling, arms first. Each arm in turn is lifted a little, reaches ahead, takes hold and pulls; those behind
    # push by stretching while the body moves on.
    swim = animkit.Clip(2.0, 24)
    order = {"arm_1": 0.0, "arm_5": 0.5, "arm_2": 0.62, "arm_6": 0.12, "arm_3": 0.25, "arm_7": 0.75, "arm_4": 0.87, "arm_8": 0.37}
    lean = lambda phase: about_x(-3 + 2 * sine(phase, 2))
    swim.rotate("body", lambda phase: angles(lean(phase)))
    swim.track("body", "position", lambda phase: (0.05 * sine(phase, 1), 0.08 + 0.05 * sine(phase, 2, 70), -0.05 * sine(phase, 2, 160)))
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
            swing = -7 * aside * now
            stretch = -arm.turn * (np.sign(ahead) * (0.4 + 0.6 * abs(ahead)))
            return swing, swing + 7 * stretch * now, swing + 16 * stretch * late, swing + 30 * stretch * late - 10 * arm.turn * now

        def rises(phase, begin=order[name]):
            lift, late = stride(phase, begin)[1], stride(phase, begin + 0.06)[1]
            return 7 * lift, 4 * lift, 2 * late - 4 * lift, 4 + 8 * late
        arm.move(swim, turns, rises, lean)
    clips["swim"] = swim

    # Fleeing: jetting away mantle first, which is ahead after half a turn of the root. The body is raised until its
    # crown looks along the line of movement, the arms trail in one bundle with their backs outwards.
    dart = animkit.Clip(1.0, 16)
    raised, level = about_x(52), about_x(8)
    dart.hold("body", "rotation", angles(raised))
    beat = lambda phase, late=0: max(0.0, sine(phase, 2, late)) ** 0.7 - 0.5  # pressed together or filled
    dart.rotate("mantle", lambda phase: angles(raised.T @ level))
    dart.hold("mantle", "position", (0, -0.10, -0.12))
    dart.track("mantle", "scale", lambda phase: (0.94 - 0.12 * beat(phase), 0.94 - 0.12 * beat(phase), 1.06 + 0.04 * beat(phase)))
    dart.track("siphon", "scale", lambda phase: [1.05 + 0.2 * beat(phase)] * 3)
    funnel = Arm.frame((0, -0.25, -1), (0, 1, 0)) @ Arm.frame(SIPHON[-1][0] - SIPHON[0][0], (0, 1, 0)).T  # it blows past the arms
    dart.hold("siphon", "rotation", angles(raised.T @ funnel))
    pivot = np.array(BODY)
    opening = pivot + raised @ (NECK - pivot) + (-0.12, -0.27, 0.05)  # where it leaves the mantle, which has turned under the head
    way = pivot + raised.T @ (opening - pivot) - SIPHON[0][0]
    dart.hold("siphon", "position", (-way[0], way[1], way[2]))
    for name in ("eye_right", "eye_left"):  # the pupils of an octopus stay level; more than this would lift the mound off the head
        dart.hold(name, "rotation", angles(about_x(-36)))
    roots = {name: pivot + raised @ (arm.joints[0] - pivot) for name, arm in arms.items()}
    centre = np.mean(list(roots.values()), axis=0)
    for name, arm in arms.items():
        out = unit((roots[name] - centre) * (1, 1, 0))

        def directions(phase, out=out, l=lag[name]):
            spread = 0.055 * beat(phase, 60)
            wag = np.cross(out, (0, 0, 1)) * 0.05 * sine(phase, 1, l)
            slopes = (0.20 - spread, -0.05 - spread, -0.13 + spread, -0.12 + spread)
            return [(np.array([0, 0, -1]) + slope * out + k * wag, out) for k, slope in enumerate(slopes)]
        arm.point(dart, directions, lambda phase: raised)
        shift = raised.T @ (0.01 * out + (0, 0, 0.10))  # the edges of crown and arms meet
        dart.hold(name, "position", (-shift[0], shift[1], shift[2]))
    dart.hold("root", "rotation", (0, 180, 0))
    dart.hold("root", "scale", (0.97, 0.97, 1.09))
    dart.hold("root", "position", DART_SHIFT)
    clips["dart"] = dart

    # Out of the water there is nothing to carry it: it lies there flat, the mantle sagged to the ground, and its
    # arms creep about.
    flop = animkit.Clip(4.0, 32)
    flop.hold("root", "scale", (1.08, 0.62, 1.08))
    flop.track("body", "position", lambda phase: (0.04 * sine(phase, 1), 0, 0.04 * sine(phase, 1, 90)))
    flop.track("mantle", "scale", lambda phase: (1.12 + 0.03 * sine(phase, 2), 0.80 + 0.05 * sine(phase, 2), 1.02))
    flop.rotate("mantle", lambda phase: (-12 + 1.5 * sine(phase, 2, 60), 5 + 2 * sine(phase, 1), 0))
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
    print(f"{len(octopus.faces())} faces, {octopus.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", octopus.json(bounds=(1.5, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(octopus) if args.layout else paint(octopus)))
    check_layout(octopus)
