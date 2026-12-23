"""Common octopus (Octopus vulgaris): model, texture and animations.

    python tools/species/common_octopus.py            writes the three asset files
    python tools/species/common_octopus.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size, from the tip of the mantle to the tips of the stretched arms:
16 units to the block, so 12.8 units. Mantle 2.6, head 0.8, arms 9.4 units from the mouth. The model rests on
the ground, y = 0, with its arms spread and curled: head and crown in front, the mantle behind.

Not a fish, so nothing here follows their plan. An arm is a tube along a path that is given by its heading at
some distances from the crown. It is cut into four stiff pieces, one for each bone. Every arm has the same
rings at the same distances and shares the texture of one of two painted arms, turned over or not.
Azimuths and headings are degrees from the front (-Z) towards the animal's right (+X).
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "common_octopus"
WIDTH, HEIGHT = 512, 256
DENSITY = 40        # texels per unit: a texel is about 1.5 mm of octopus
EYE_DENSITY = 70


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def direction(azimuth):
    return np.array([np.sin(np.radians(azimuth)), 0.0, -np.cos(np.radians(azimuth))])


# ---------------------------------------------------------------------------------------------
# Arms.

CROWN = np.array([0.0, 0.0, -0.45])  # the mouth, seen from above
ROOT = 0.50                          # distance of the first joint of an arm from the mouth
ARM = 8.7                            # length of an arm from there
JOINTS = (0.0, 2.4, 4.6, 6.5)        # where the four bones of an arm begin
PIECES = ((0.0, 0.8, 1.6, 2.4), (2.4, 3.2, 3.9, 4.6), (4.6, 5.25, 5.9, 6.5), (6.5, 6.9, 7.25, 7.6, 7.95, 8.3, 8.7))
THREE_SIDED = 7.0                    # from here on an arm is too thin for more than a back of two sides and an underside
HALF_WIDTH = ((0.0, 0.9, 2.45, 4.65, 6.6, 7.7, 8.4, 8.7), (0.33, 0.34, 0.305, 0.235, 0.145, 0.085, 0.045, 0.015))

# The resting pose. For each arm its heading at the distances HEADING_AT, the first being the azimuth of its root,
# and how far its tip is rolled over, so that the suckers look out of a curl. Found by a search for arms that
# hardly lie on each other within a circle of 8.5 units.
HEADING_AT = (0, 1.3, 2.6, 3.9, 5.2, 6.3, 7.1, 7.9, 8.7)
ARMS = {
    "arm_1": ((20, 6, 44, 104, 164, 216, 298, 435, 605), 75),
    "arm_2": ((64, 73, 108, 168, 178, 215, 212, 265, 324), 75),
    "arm_3": ((110, 104, 135, 195, 240, 318, 395, 522, 642), 75),
    "arm_4": ((154, 168, 174, 114, 52, -23, -104, -227, -370), -75),
    "arm_5": ((-22, -33, -71, -131, -183, -195, -263, -307, -356), -75),
    "arm_6": ((-67, -54, -16, 44, 89, 129, 207, 338, 492), 75),
    "arm_7": ((-108, -122, -87, -27, 16, 72, 79, 87, 103), 75),
    "arm_8": ((-156, -142, -155, -215, -269, -317, -405, -534, -679), -75),
}
OVER = {("arm_6", "arm_5")}         # crossings of two arms equally thick: which lies over which
ROOT_HEIGHT = ((0, 0.8, 1.6, 2.4, 9), (0.27, 0.17, 0.05, 0.0, 0.0))  # the arms come down from the crown


def section(s):
    """Cross-section of an arm: points (to the right, up) from the middle of the back round the right side to
    the underside, and back up the left. The underside is flat."""
    w = np.interp(s, *HALF_WIDTH)
    h = w * 0.86
    return w, np.array([(0, h), (w, 0.05 * h), (0.78 * w, -0.72 * h), (-0.78 * w, -0.72 * h), (-w, 0.05 * h)])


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


def drape():
    """How high the underside of each arm is above the ground: where two cross, the thinner lies on the thicker."""
    width = np.interp(FINE, *HALF_WIDTH)
    lines = {name: on_ground(name)[1] for name in ARMS}
    base = np.interp(FINE, *ROOT_HEIGHT)
    lifts = {name: base.copy() for name in ARMS}
    falloff = 0.75 * np.abs(FINE[:, None] - FINE)
    free = step(1.4, 2.8, FINE)
    for _ in range(4):
        for name, line in lines.items():
            needed = np.zeros(len(FINE))
            for other, below in lines.items():
                room = width[:, None] + width
                distance = np.linalg.norm(line[:, None] - below, axis=2)
                under = (distance < room) & (width > 1.12 * width[:, None]) & (FINE[:, None] > 2.6)  # at the crown all meet
                if (name, other) in OVER:
                    under |= (distance < room) & (FINE[:, None] > 2.6) & (FINE > 2.0)
                if other == name:
                    under &= np.abs(FINE[:, None] - FINE) > 1.2
                top = (lifts[other] + 1.5 * width) * np.minimum(1, 2.2 * (1 - distance / room))
                needed = np.maximum(needed, np.where(under, top, 0).max(axis=1))
            lifts[name] = np.maximum(base, smooth((needed - falloff).max(axis=1).clip(0, 0.95) * free, 17))
    return lifts


LIFTS = drape()


@functools.lru_cache(maxsize=None)
def course_of(name):
    """The middle of an arm in space, and how far it is rolled over, at each of the distances FINE."""
    _, ground = on_ground(name)
    roll = np.interp(FINE, (4.2, ARM), (0, ARMS[name][1]))
    lowest = []
    for s, r in zip(FINE, np.radians(roll)):
        _, points = section(s)
        lowest.append((points[:, 1] * np.cos(r) - points[:, 0] * np.sin(r)).min())
    ground[:, 1] = 0.02 + LIFTS[name] - np.array(lowest)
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


ARM_BACK, ARM_BELLY = 28, 12          # texels on either side of the middle of the back and of the underside
ARM_ROWS = {0: 29, 1: 111}             # row of the middle of the back of the two painted arms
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
    stations = {0: (0.0, 2.4), 1: (2.4, 3.2, 4.6), 2: (4.6, 5.25, 5.9, 6.5), 3: (6.5, 7.25, 7.95, 8.7)}[number]
    for s0, s1 in zip(stations, stations[1:]):
        r0, r1 = arm_ring(name, s0), arm_ring(name, s1)
        _, right0, left0, _ = arm_flat(s0, mirrored)
        _, right1, left1, _ = arm_flat(s1, mirrored)
        for side0, side1, k, other in ((right0, right1, 2, 3), (left0, left1, 3, 2)):
            edge0, edge1 = (ring_[k] + 0.22 * (ring_[k] - ring_[other]) for ring_ in (r0, r1))  # as wide as the arm is at half its height
            uvs = [(4 + s * DENSITY, ARM_ROWS[variant] + a * DENSITY) for s, a in ((s0, side0[0][0]), (s1, side1[0][0]), (s1, side1[1][0]), (s0, side0[1][0]))]
            mesh.add([r0[0], r1[0], edge1, edge0], uvs, inside=(r0[[2, 3]].mean(axis=0) + r1[[2, 3]].mean(axis=0)) / 2, island=f"arm_{variant}", mirrored=True)


# The web: on both sides of each arm a sheet to a line beyond the middle towards the next arm. It hangs lower there.
WEB_AT = (0.0, 0.8, 1.6, 2.4)      # along the arm
WEB_REACH = (0.66, 0.66, 0.60, 0.0)   # share of the way to the same place on the next arm
WEB_BACK = (0.0, 0.0, 0.22, 0.0)      # how much nearer to the mouth than the arm, in units
WEB_CORNER, WEB_SIZE = (146, 168), 46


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
                edge[1] = max(0.04, edge[1] - 0.05 * i)
            inner.append(a), outer.append(edge)
        steps = ((0, 1), (1, 2), (2, 3)) if not far else ((0, 2),)
        for i, j in steps:
            ends = [(i, 0), (j, 0), (j, 1), (i, 1)]
            mesh.add([inner[i], inner[j], outer[j], outer[i]], [(WEB_CORNER[0] + WEB_AT[k] * DENSITY * 0.95, WEB_CORNER[1] + e * WEB_SIZE * 1.0) for k, e in ends],
                     outward=(0, 1, 0), island="web", attrs=[(WEB_AT[k], e, 0) for k, e in ends], mirrored=far or not first_use or turn == -1)


# ---------------------------------------------------------------------------------------------
# Head and crown: rings from the neck over the head down into the crown. Each stands on a plane that is turned
# from upright (0) to lying (90), and is given from the middle of the back to the middle of the belly.

#        y     z     turn  half width, up, down
HEAD = [(1.36, 0.66, -12, 0.40, 0.36, 0.36),
        (1.36, 0.36, -5, 0.47, 0.42, 0.44),
        (1.38, 0.02, 12, 0.55, 0.47, 0.52),
        (1.28, -0.24, 34, 0.58, 0.50, 0.58),
        (1.03, -0.42, 60, 0.66, 0.60, 0.66),
        (0.62, -0.47, 82, 0.91, 0.91, 0.90)]
HEAD_POINTS = np.radians([0, 38, 75, 110, 145, 180])
HEAD_CORNER = (4, 168)

# Mantle: y and z of the middle, half width, up, down, turn of the ring.
MANTLE = [(1.36, 0.44, 0.50, 0.37, 0.56, -8),
          (1.42, 0.78, 0.68, 0.55, 0.68, -12),
          (1.53, 1.27, 0.83, 0.66, 0.78, -10),
          (1.62, 1.80, 0.88, 0.70, 0.82, -4),
          (1.66, 2.28, 0.80, 0.62, 0.76, 4),
          (1.64, 2.66, 0.58, 0.44, 0.56, 10),
          (1.61, 2.90, 0.27, 0.20, 0.26, 14)]
MANTLE_POINTS = np.radians(np.arange(0, 361, 30))
MANTLE_CORNER = (374, 110)            # column of the front edge, row of the middle of the back
NECK = np.array([0.0, 1.36, 0.42])
BODY = (0.0, 0.85, -0.30)            # what the body turns about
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
    flat = [[(HEAD_CORNER[0] + arc * DENSITY, HEAD_CORNER[1] + v * DENSITY) for arc in arcs(r)] for r, v in zip(rings, along)]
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
    return [(MANTLE_CORNER[0] + v * DENSITY, MANTLE_CORNER[1] + (a - arc[6]) * DENSITY) for a in arc[:-1]] + [(MANTLE_CORNER[0] + v * DENSITY, MANTLE_CORNER[1] + arc[6] * DENSITY)]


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
        tip = (0, MANTLE[-1][0] - 0.02, MANTLE[-1][1] + 0.07)
        for a in range(0, 12, 2):
            mesh.add([last[a], last[a + 1], last[a + 2], tip], [flat[-1][a], flat[-1][a + 1], flat[-1][a + 2], (flat[-1][6][0] + 3, flat[-1][6][1])],
                     outward=(0, 0, 1), island="mantle", mirrored=True)
        # the opening of the mantle: a dark step from its edge to the neck, wide below, closed on the back
        edge, throat = rings[0], ring(1.36, 0.50, -8, 0.42, 0.40, 0.42, MANTLE_POINTS)
        throat = np.concatenate([throat[6:12], throat[:7]])
        x, y = PATCH["dark"]
        for a in (0, 1, 2, 3, 8, 9, 10, 11):
            mesh.add([edge[a], edge[a + 1], throat[a + 1], throat[a]], [(x + 1, y + 1), (x + 9, y + 1), (x + 9, y + 5), (x + 1, y + 5)], outward=(0, 0, -1), island="dark", mirrored=True)


PATCH = {"dark": (250, 204), "papilla": (268, 204), "mouth": (282, 186)}
EYE = {"centre": (0.500, 1.700, -0.175), "normal": (0.86, 0.22, -0.36), "radius": 0.185}
EYE_CORNER, LID_CORNER = (250, 168), (282, 168)
SIPHON_CORNER = (334, 168)


def eye_frame():
    normal = unit(EYE["normal"])
    ahead = unit(np.array([0, 0, -1]) - normal * np.dot(normal, (0, 0, -1)))
    up = np.cross(normal, ahead)
    return np.array(EYE["centre"]), normal, ahead, up if up[1] > 0 else -up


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
    foot = [centre - 0.20 * normal + (1.75 + 0.10 * (w @ ahead > 0)) * r * w - 0.04 * up for w in wheel]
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
SIPHON = [(np.array((-0.26, 1.02, 0.40)), 0.20), (np.array((-0.58, 0.98, 0.20)), 0.165), (np.array((-0.80, 1.00, 0.00)), 0.125)]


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
    rim = [CROWN + (0, 0.24, 0) + 0.52 * direction(a) for a in range(0, 360, 45)]
    x, y = PATCH["mouth"]
    uvs = [(x + 8 + 7 * np.sin(np.radians(a)), y + 8 - 7 * np.cos(np.radians(a))) for a in range(0, 360, 45)]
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


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    mantle = model.bone("mantle", "body", NECK)
    siphon = model.bone("siphon", "body", (-0.26, 1.02, 0.40))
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
        add_cone(body, (side * 0.42, 1.84, -0.08), (side * 0.50, 2.02, -0.02), 0.08)
    rings, _ = mantle_rings()
    for i, k in ((2, 0), (3, 2), (3, 10), (4, 0)):  # the four large papillae of this species stand in a diamond
        foot = rings[i][k]
        out = unit(foot - np.array([0, MANTLE[i][0], MANTLE[i][1]]))
        add_cone(mantle, foot - 0.03 * out, foot + 0.10 * out + (0, 0, 0.04), 0.09)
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
# Painting. The skin is camouflage: clouds of rust, ochre and sand under a net of fine dark lines.

SKIN = [(80, 58, 46), (112, 80, 58), (143, 106, 70), (175, 138, 91), (205, 176, 130)]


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


def skin(x, y, seed, shift=0.0, size=0.165):
    """Colour of the back at a place on the skin, in units. `shift` makes it paler or darker, about -0.5 to 0.5."""
    cloud = 0.62 * noise(x / 0.75 + 7, y / 0.75 + 3, seed) + 0.38 * noise(x / 0.33, y / 0.33, seed + 5)
    border, middle, owner = cells(x + 0.09 * noise(x * 6, y * 6, seed + 9), y + 0.09 * noise(x * 6, y * 6, seed + 10), size, seed + 11)
    tone = 0.5 + 1.45 * (cloud - 0.5) + shift + 0.10 * (owner - 0.5)
    colour = ramp(tone, [0.05, 0.28, 0.5, 0.72, 0.95], SKIN)
    red = step(0.50, 0.75, noise(x / 0.9 + 31, y / 0.9 + 17, seed + 21))
    colour = mix(colour, colour * np.array((1.06, 0.84, 0.76)), 0.45 * red)
    colour = mix(colour, colour * 0.78, 0.8 * step(0.26, 0.04, border))
    colour = mix(colour, colour * 1.10 + 6, step(0.32, 0.12, middle))
    patch, near, chance = cells(x, y, 0.36, seed + 31)
    fleck = (chance > 0.68) * step(0.26, 0.14, near)
    return mix(colour, (222, 192, 142), 0.5 * fleck)


def sucker_places():
    """Distances and radii of the suckers of one row: they touch each other and shrink with the arm."""
    places, s = [], 0.25
    while s < ARM - 0.15:
        r = 0.40 * np.interp(s, *HALF_WIDTH)
        places.append((s, r))
        s += 2.15 * max(r, 0.03)
    return places


def underside(s, q, w, seed):
    """Pinkish skin with two rows of pale suckers. q: arc from the middle of the underside, with its sign."""
    colour = mix(np.full((*s.shape, 3), (198, 140, 120.0)), (224, 180, 160), noise(s * 3, q * 6, seed))
    colour = colour * (1 - 0.14 * step(0.25, 0.0, np.abs(q) / np.maximum(w, 1e-6)))[..., None]
    disc, bowl = np.zeros(s.shape), np.zeros(s.shape)
    for i, (at, r) in enumerate(sucker_places()):
        for side in (1, -1):
            distance = np.hypot(s - at - (r if side < 0 else 0), q - side * 0.56 * np.interp(at, *HALF_WIDTH)) / r
            disc = np.maximum(disc, step(1.06, 0.86, distance))
            if r * DENSITY > 2.4:
                bowl = np.maximum(bowl, step(0.55, 0.30, distance))
    colour = mix(colour, (240, 222, 206), 0.92 * disc)
    return mix(colour, (204, 164, 148), 0.75 * bowl), disc


def paint_arm(attrs, seed):
    s, a, q, w, kind = (attrs[..., i] for i in range(5))
    share = np.abs(a) / np.maximum(w, 1e-6)  # 0 along the ridge, about 1.3 at the side, 1.9 at the edge below
    colour = skin(s, a, seed, 0.10 * step(0.7, 0.1, share) - 0.16 * step(0.7, 1.5, share) + 0.06 * step(5, 9, s), 0.16 - 0.05 * step(3, 8, s))
    colour = mix(colour, (196, 142, 118), 0.55 * step(1.45, 1.85, share))
    belly, disc = underside(s, np.where(kind > 0.5, a, np.sign(a) * q), w, seed)
    colour = mix(colour, belly, (kind < 0.5) * disc)
    colour = np.where((kind > 0.5)[..., None], belly, colour)
    return colour


def paint_web(attrs):
    s, e = attrs[..., 0], attrs[..., 1]
    colour = skin(s, e * 0.4, 71, -0.10 - 0.08 * step(0.4, 1.0, e))
    return mix(colour, (190, 138, 112), 0.5 * step(0.88, 0.97, e))


def paint_mantle(attrs):
    v, arc, back = (attrs[..., i] for i in range(3))
    colour = skin(v, arc, 83, 0.06 * step(0.2, 0.9, back))
    pale = skin(v, arc, 83, 0.34)
    pale = mix(pale, (214, 184, 148), 0.55)
    colour = mix(colour, pale, step(-0.25, -0.75, back))
    return mix(colour, (206, 172, 130), 0.55 * step(0.07, 0.02, v) * step(0.6, 0.2, back))


def paint_head(attrs):
    v, arc, x, y, z_ = (attrs[..., i] for i in range(5))
    colour = skin(arc, v, 97, -0.04)
    colour = mix(colour, (158, 121, 80), 0.6 * step(0.13, 0.03, arc))  # or the mirrored net draws a ladder there
    centre = eye_frame()[0]
    around_eye = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z_ - centre[2]) ** 2)
    colour = mix(colour, colour * 0.80, step(0.50, 0.30, around_eye))
    return mix(colour, colour * 1.12 + 8, 0.6 * step(0.26, 0.08, arc) * step(0.5, 0.9, v))


def paint_lid(attrs):
    turn, v, up = (attrs[..., i] for i in range(3))
    colour = skin(turn * 1.6, v * 0.3, 111, 0.05 + 0.10 * up)
    return mix(colour, (112, 66, 44), 0.7 * step(0.22, 0.05, v))


def paint_eye(attrs):
    """Pale golden iris, a black level slit for a pupil, and a dark bar before and behind it."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(226, 150, 60), (240, 186, 88), (250, 222, 146)])
    colour = mix(colour, (250, 238, 206), 0.75 * (np.abs(b) < 0.42) * (np.abs(a) < 0.76))
    colour = mix(colour, (96, 48, 34), 0.9 * (np.abs(b) < 0.20) * (np.abs(a) > 0.62))
    colour = np.where(((np.abs(b + 0.03) < 0.22) & (np.abs(a) < 0.60))[..., None], (16, 12, 14), colour)
    colour = np.where(((np.abs(a - 0.30) < 0.10) & (np.abs(b - 0.10) < 0.09))[..., None], (246, 246, 240), colour)
    return np.where((radius > 0.86)[..., None], (74, 42, 32), colour)


def paint_siphon(attrs):
    v, turn = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0.0, 0.6, 1.0], [(138, 96, 64), (184, 134, 84), (216, 170, 114)])
    return colour * (1 + 0.22 * (noise(v * 5, turn * 9, 5) - 0.5))[..., None]


PAINTERS = {"arm_0": lambda m: paint_arm(m, 41), "arm_1": lambda m: paint_arm(m, 53), "web": paint_web, "mantle": paint_mantle,
            "head": paint_head, "lid": paint_lid, "siphon": paint_siphon, "eye": paint_eye}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = PATCH["dark"]
    colour[y:y + 8, x:x + 12], alpha[y:y + 8, x:x + 12] = (58, 32, 28), True
    x, y = PATCH["papilla"]
    colour[y:y + 11, x:x + 9] = ramp(np.linspace(0, 1, 11), [0, 1], [(206, 168, 118), (140, 94, 60)])[:, None]
    alpha[y:y + 11, x:x + 9] = True
    x, y = PATCH["mouth"]
    ys, xs = np.mgrid[0:17, 0:17]
    colour[y:y + 17, x:x + 17] = ramp(np.hypot(xs - 8, ys - 8), [1.2, 2.0, 2.8, 4.5, 8], [(38, 24, 22), (70, 42, 36), (222, 178, 156), (190, 134, 114), (150, 98, 82)])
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
    swim.track("body", "position", lambda phase: (0.05 * sine(phase, 1), 0.05 * sine(phase, 2, 70), -0.05 * sine(phase, 2, 160)))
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
            swing = -13 * aside * now
            stretch = -arm.turn * (np.sign(ahead) * (0.4 + 0.6 * abs(ahead)))
            return swing, swing + 13 * stretch * now, swing + 28 * stretch * late, swing + 38 * stretch * late - 10 * arm.turn * now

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
    dart.hold("siphon", "position", (-0.22, -0.12, -0.05))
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
        shift = raised.T @ (0.08 * out + (0, 0, 0.20))  # a little over the edge of the crown, which would stand out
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
    print(f"{len(octopus.faces())} faces, {octopus.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", octopus.json(bounds=(1.5, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(octopus) if args.layout else paint(octopus)))
    check_layout(octopus)
