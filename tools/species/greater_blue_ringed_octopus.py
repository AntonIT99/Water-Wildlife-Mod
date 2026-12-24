"""Greater blue-ringed octopus (Hapalochlaena lunulata): model, texture and animations.

    python tools/species/greater_blue_ringed_octopus.py            writes the three asset files
    python tools/species/greater_blue_ringed_octopus.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length, from the tip of the mantle to the tips of the stretched arms: 1.92 units at 16 to
the block. It is written down here in centimetres and brought to its size at the end of build(). Mantle with neck
4.3, from the eyes to the mouth 1.3, arms 6.4 cm from the mouth. It rests on the ground, y = 0, with its arms
spread: head and crown in front, the pointed mantle behind.

Bones and animations are those of the common octopus, which the game drives in the same way. Being so small, it has
far fewer faces: an arm is a roof of two sides over a flat underside. Azimuths and headings are degrees from
the front (-Z) towards the animal's right (+X).
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "greater_blue_ringed_octopus"
CM = 0.16           # units
WIDTH, HEIGHT = 256, 256
DENSITY = 26        # texels per centimetre
EYE_DENSITY = 38


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def direction(azimuth):
    return np.array([np.sin(np.radians(azimuth)), 0.0, -np.cos(np.radians(azimuth))])


# ---------------------------------------------------------------------------------------------
# Arms.

CROWN = np.array([0.0, 0.0, -1.15])  # the mouth, seen from above
ROOT = 0.75                          # distance of the first joint of an arm from the mouth
ARM = 5.65                           # length of an arm from there
JOINTS = (0.0, 1.7, 3.1, 4.4)        # where the four bones of an arm begin
PIECES = ((0.0, 1.0, 1.7), (1.7, 2.4, 3.1), (3.1, 3.75, 4.4), (4.4, 5.0, 5.65))
SHOULDERS = 1.0                      # up to here an arm has flanks below its back
HALF_WIDTH = ((0.0, 1.0, 1.7, 3.1, 4.4, 5.0, 5.65), (0.38, 0.42, 0.39, 0.28, 0.165, 0.105, 0.03))

# The resting pose. For each arm its heading at the distances HEADING_AT, the first being the azimuth of its root,
# and how far its tip is rolled over, so that the suckers look out of the curl. No arm lies on another.
HEADING_AT = (0, 1.0, 1.7, 2.4, 3.1, 3.75, 4.4, 5.0, 5.65)
ARMS = {
    "arm_1": ((22, 14, 8, 22, 50, 82, 122, 170, 215), 50),
    "arm_2": ((66, 58, 62, 84, 112, 138, 170, 215, 262), 50),
    "arm_3": ((110, 104, 98, 112, 140, 170, 205, 250, 290), 50),
    "arm_4": ((154, 150, 138, 128, 140, 168, 205, 245, 285), 50),
    "arm_5": ((-22, -26, -14, 0, -18, -52, -92, -140, -185), -50),
    "arm_6": ((-66, -72, -62, -52, -70, -102, -140, -185, -230), -50),
    "arm_7": ((-110, -100, -104, -124, -138, -120, -90, -50, -8), 50),
    "arm_8": ((-154, -158, -150, -138, -150, -178, -215, -255, -295), -50),
}
ROOT_HEIGHT = ((0, 0.8, 1.7, 2.6, 9), (0.50, 0.32, 0.08, 0.0, 0.0))  # the arms come down from the crown


def section(s):
    """Cross-section of an arm: points (to the right, up) from the middle of the back round the right side to
    the underside, and back up the left. Where it has no flanks, the shoulder lies on the straight line."""
    w = np.interp(s, *HALF_WIDTH)
    h = w * 0.86
    x, y = (0.5, 0.15) if s >= SHOULDERS else (0.80, 0.42)
    return w, np.array([(0, h), (x * w, y * h), (w, -0.70 * h), (-w, -0.70 * h), (-x * w, y * h)])


FINE = np.linspace(0, ARM, 175)


def smooth(values, width):
    kernel = np.hanning(width)
    return np.convolve(np.pad(values, width // 2, mode="edge"), kernel / kernel.sum(), mode="valid")


def on_ground(name):
    """Course of an arm, seen from above."""
    headings, _ = ARMS[name]
    course = np.radians(smooth(np.interp(FINE, HEADING_AT, headings), 13))
    steps = np.stack([np.sin(course), np.zeros(len(FINE)), -np.cos(course)], axis=1) * FINE[1]
    return CROWN + ROOT * direction(headings[0]) + np.cumsum(steps, axis=0) - steps[0]


@functools.lru_cache(maxsize=None)
def course_of(name):
    """The middle of an arm in space, and how far it is rolled over, at each of the distances FINE."""
    ground = on_ground(name)
    roll = np.interp(FINE, (2.8, ARM), (0, ARMS[name][1]))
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
    """The arc of the corners of a ring from the middle of the back, those of the right, the left, and the underside."""
    w, p = section(s)
    slope, side = np.hypot(*(p[1] - p[0])), np.hypot(*(p[2] - p[1]))
    sign = -1 if mirrored else 1
    back = [0, sign * slope, sign * (slope + side)]
    return w, back, [-a for a in back], [sign * w, -sign * w]


ARM_BACK, ARM_BELLY = 20, 12          # texels on either side of the middle of the back and of the underside
ARM_ROWS = {0: 21, 1: 91}             # row of the middle of the back of the two painted arms
CAP = 0.75                            # how far a piece reaches back into the one before, in half widths


def add_piece(mesh, name, number, variant, mirrored, first_use):
    """The skin of one stiff piece of an arm, with a narrower end inside the piece before."""
    rings = []
    stations = PIECES[number]
    if number:
        w = np.interp(stations[0], *HALF_WIDTH)
        rings.append((stations[0] - CAP * w, arm_ring(name, stations[0], 0.6, stations[0] - CAP * w)))
    rings += [(s, arm_ring(name, s)) for s in stations]
    row = ARM_ROWS[variant]

    def corner(s, kind, a, w):
        v = row + a * DENSITY if kind == 0 else row + ARM_BACK + ARM_BELLY + 3 + a * DENSITY
        return (3 + s * DENSITY, v), (s, a, w, kind)

    for (s0, r0), (s1, r1) in zip(rings, rings[1:]):
        hidden = bool(number and s1 == stations[0])
        w0, right0, left0, belly0 = arm_flat(s0, mirrored)
        w1, right1, left1, belly1 = arm_flat(s1, mirrored)
        middle = (r0.mean(axis=0) + r1.mean(axis=0)) / 2
        flanks = s0 < SHOULDERS
        if not flanks:  # from the middle of the back straight to the edge of the underside
            right0, right1, left0, left1 = ([row_[0], row_[2]] for row_ in (right0, right1, left0, left1))
        below = () if hidden or s1 == ARM else ((2, 3),)  # the very tip has no underside
        for kind, row0, row1, picks in ((0, right0, right1, ((0, 1), (1, 2)) if flanks else ((0, 2),)), (0, left0, left1, ((0, 4), (4, 3)) if flanks else ((0, 3),)), (1, belly0, belly1, below)):
            for k, (a, b) in enumerate(picks):
                ends = [corner(s0, kind, row0[k], w0), corner(s1, kind, row1[k], w1), corner(s1, kind, row1[k + 1], w1), corner(s0, kind, row0[k + 1], w0)]
                mesh.add([r0[a], r1[a], r1[b], r0[b]], [uv for uv, _ in ends], inside=middle, island=f"arm_{variant}",
                         attrs=[more for _, more in ends], mirrored=hidden or not first_use)


def add_far_piece(mesh, name, number, variant, mirrored):
    """The same from afar: a roof of two sheets."""
    s0, s1 = PIECES[number][0], PIECES[number][-1]
    r0, r1 = arm_ring(name, s0), arm_ring(name, s1)
    _, right0, left0, _ = arm_flat(s0, mirrored)
    _, right1, left1, _ = arm_flat(s1, mirrored)
    for side0, side1, k in ((right0, right1, 2), (left0, left1, 3)):
        uvs = [(3 + s * DENSITY, ARM_ROWS[variant] + a * DENSITY) for s, a in ((s0, side0[0]), (s1, side1[0]), (s1, side1[2]), (s0, side0[2]))]
        mesh.add([r0[0], r1[0], r1[k], r0[k]], uvs, inside=(r0[[2, 3]].mean(axis=0) + r1[[2, 3]].mean(axis=0)) / 2, island=f"arm_{variant}", mirrored=True)


# The web: on both sides of each arm a sheet to a line beyond the middle towards the next arm, where it sags. The two
# that meet there cross each other, so an arm may swing without opening a gap.
WEB_AT = (0.0, 1.0, 1.7)           # along the arm
WEB_REACH = (0.66, 0.66, 0.0)      # share of the way to the same place on the next arm
WEB_CORNER, WEB_SIZE = (222, 186), 28


def add_web(mesh, name, order, first_use, far=False):
    place = order.index(name)
    own = [arm_ring(name, s) for s in WEB_AT]
    for turn, near, low, opposite in ((1, 1, 2, 4), (-1, 4, 3, 1)):  # clockwise neighbour on the right
        if far and turn == -1:
            continue
        theirs = [arm_ring(order[(place + turn) % 8], s) for s in WEB_AT]
        inner, outer = [], []
        for i, reach in enumerate(WEB_REACH):
            a, b = own[i][near if i < 2 else low], theirs[i][opposite]  # it begins on the shoulder and ends at the lower edge
            edge = a + (1.0 if far and i < 2 else reach) * (b - a)
            if i == 1:
                edge[1] *= 0.75
            inner.append(a), outer.append(edge)
        ends = [(0, 0), (2, 0), (1, 1), (0, 1)]
        mesh.add([(outer if e else inner)[k] for k, e in ends], [(WEB_CORNER[0] + e * WEB_SIZE, WEB_CORNER[1] + WEB_AT[k] * DENSITY) for k, e in ends],
                 outward=(0, 1, 0), island="web", attrs=[(WEB_AT[k], e) for k, e in ends], mirrored=far or not first_use or turn == -1)


# ---------------------------------------------------------------------------------------------
# Head and crown: rings from the neck over the head down into the crown. Each stands on a plane that is turned
# from upright (0) to lying (90), and is given from the middle of the back to the middle of the belly.

#        y     z     turn  half width, up, down
HEAD = [(1.86, 0.70, -8, 0.84, 0.76, 0.70),
        (1.90, 0.10, 6, 0.87, 0.79, 0.84),
        (1.66, -0.50, 32, 0.93, 0.86, 0.96),
        (1.18, -0.92, 60, 1.03, 0.98, 1.08),
        (0.62, -1.13, 82, 1.22, 1.24, 1.16)]
HEAD_POINTS = np.radians([0, 45, 90, 135, 180])
HEAD_CORNER = (4, 146)

# Mantle: y and z of the middle, half width, up, down, turn of the ring.
MANTLE = [(1.84, 0.50, 0.92, 0.80, 0.98, -8),
          (1.88, 1.20, 1.10, 0.96, 1.12, -8),
          (1.86, 2.20, 1.13, 0.96, 1.08, -2),
          (1.76, 3.20, 0.84, 0.72, 0.78, 6),
          (1.66, 4.05, 0.40, 0.36, 0.36, 8)]
TIP = np.array([0, 1.72, 4.62])
MANTLE_POINTS = np.radians(np.arange(0, 361, 36))
MANTLE_CORNER = (156, 89)             # column of the front edge, row of the middle of the back
NECK = np.array([0.0, 1.86, 0.55])
BODY = (0.0, 1.1, -0.75)              # what the body turns about
DART_SHIFT = (0.0, 0.7, -1.15)        # brings the jetting octopus to the middle, above the ground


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


def head_ring(at, angles):
    """The head's cross-section between two of its rings."""
    return ring(*[np.interp(at, range(len(HEAD)), column) for column in zip(*HEAD)], angles)


def add_head(mesh, far=False):
    rings = [ring(y, z, turn, w, u, d, HEAD_POINTS) for y, z, turn, w, u, d in HEAD]
    along = np.concatenate([[0], np.cumsum([np.linalg.norm(b[1:4].mean(axis=0) - a[1:4].mean(axis=0)) for a, b in zip(rings, rings[1:])])])
    flat = [[(HEAD_CORNER[0] + arc * DENSITY, HEAD_CORNER[1] + v * DENSITY) for arc in arcs(r)] for r, v in zip(rings, along)]
    steps, points = (((0, 2), (2, 4)), (0, 1, 2, 4)) if far else ([(i, i + 1) for i in range(len(rings) - 1)], tuple(range(5)))
    for i, j in steps:
        middle = (rings[i][[0, -1]].mean(axis=0) + rings[j][[0, -1]].mean(axis=0)) / 2
        for a, b in zip(points, points[1:]):
            corners = [(i, a), (j, a), (j, b), (i, b)]
            for side in (1, -1):
                mesh.add([rings[r][k] * (side, 1, 1) for r, k in corners], [flat[r][k] for r, k in corners], inside=middle, island="head",
                         attrs=[(along[r], arcs(rings[r])[k], *rings[r][k]) for r, k in corners], mirrored=far or side == -1)


def mantle_rings():
    rings = [ring(y, z, turn, w, u, d, MANTLE_POINTS) for y, z, w, u, d, turn in MANTLE]
    # the walk round each ring starts at the belly, so that the seam lies there
    rings = [np.concatenate([r[5:10], r[:6]]) for r in rings]
    along = np.concatenate([[0], np.cumsum([np.linalg.norm(b[:10].mean(axis=0) - a[:10].mean(axis=0)) for a, b in zip(rings, rings[1:])])])
    return rings, along


def add_mantle(mesh, far=False):
    rings, along = mantle_rings()
    flat = [[(MANTLE_CORNER[0] + v * DENSITY, MANTLE_CORNER[1] + (a - arcs(r)[5]) * DENSITY) for a in arcs(r)] for r, v in zip(rings, along)]
    steps = ((0, 2), (2, 3), (3, 4)) if far else [(i, i + 1) for i in range(len(rings) - 1)]
    points = [0, 2, 4, 6, 8, 10] if far else list(range(11))
    for i, j in steps:
        middle = (rings[i][:10].mean(axis=0) + rings[j][:10].mean(axis=0)) / 2
        for a, b in zip(points, points[1:]):
            corners = [(i, a), (j, a), (j, b), (i, b)]
            mesh.add([rings[r][k] for r, k in corners], [flat[r][k] for r, k in corners], inside=middle, island="mantle",
                     attrs=[(along[r], *rings[r][k], np.cos(MANTLE_POINTS[k] + np.pi)) for r, k in corners], mirrored=far)
    # the point: quads of two sides each, begun at the corner between them, so that the game folds them there
    last = rings[-1]
    x, y = PATCH["tip"]
    for a in range(0, 10, 2):
        corners, uvs = [last[a + 1], last[a], TIP, last[a + 2]], [(x + 5, y + 1), (x + 1, y + 1), (x + 5, y + 11), (x + 9, y + 1)]
        mesh.add(corners, uvs, island="tip", mirrored=True)
    if far:
        return
    # the opening of the mantle: a dark step from its edge to the neck, wide below, closed on the back
    edge, throat = rings[0], ring(1.86, 0.62, -8, 0.70, 0.64, 0.66, MANTLE_POINTS)
    throat = np.concatenate([throat[5:10], throat[:6]])
    x, y = PATCH["dark"]
    for a, b in ((0, 1), (1, 3), (7, 9), (9, 10)):
        mesh.add([edge[a], edge[b], throat[b], throat[a]], [(x + 1, y + 1), (x + 7, y + 1), (x + 7, y + 5), (x + 1, y + 5)], outward=(0, 0, -1), island="dark", mirrored=True)


PATCH = {"tip": (114, 212), "dark": (127, 212), "papilla": (138, 212), "mouth": (160, 184)}
EYE = {"centre": (0.765, 2.30, -0.02), "normal": (0.86, 0.40, -0.16), "radius": 0.18}
EYE_CORNER, LID_CORNER = (114, 190), (132, 190)
SIPHON_CORNER = (4, 222)


def eye_frame():
    normal = unit(EYE["normal"])
    ahead = unit(np.array([0, 0, -1]) - normal * np.dot(normal, (0, 0, -1)))
    up = np.cross(normal, ahead)
    return np.array(EYE["centre"]), normal, ahead, up if up[1] > 0 else -up


def add_eye(ball, side, first_use, far=False):
    """A low mound on the head, and on it the eye: a six-cornered disc in a lid."""
    centre, normal, ahead, up = eye_frame()
    flip = np.array([side, 1, 1])
    r = EYE["radius"]
    turns = np.radians(np.arange(6) * 60)
    wheel = [np.cos(t) * ahead + np.sin(t) * up for t in turns]
    disc = [centre - (0.10 * normal if far else 0) + r * w for w in wheel]  # the simpler head is narrower here
    size = r * EYE_DENSITY * 2.1

    def eye_uv(t):
        return EYE_CORNER[0] + size / 2 - np.cos(t) * r * EYE_DENSITY, EYE_CORNER[1] + size / 2 - np.sin(t) * r * EYE_DENSITY
    for picks in ((0, 1, 2, 3), (3, 4, 5, 0)):
        ball.add([disc[i] * flip for i in picks], [eye_uv(turns[i]) for i in picks], outward=normal * flip, island="eye",
                 attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], mirrored=not first_use or far)
    if far:
        return
    foot = [centre - 0.16 * normal + 2.0 * r * w - 0.03 * up for w in wheel]
    rim = [centre + 0.025 * normal + 1.03 * r * w for w in wheel]
    for i in range(6):
        j = (i + 1) % 6
        uvs = [(LID_CORNER[0] + 4 * u, LID_CORNER[1] + v) for u, v in ((i, 1), (i + 1, 1), (i + 1, 8), (i, 8))]
        ball.add([rim[i] * flip, rim[j] * flip, foot[j] * flip, foot[i] * flip], uvs, inside=(centre - 0.3 * normal) * flip, island="lid",
                 attrs=[(u, v) for u, v in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))], mirrored=not first_use)


def add_cone(mesh, foot, tip, radius):
    """A pointed papilla."""
    foot, tip = np.asarray(foot, float), np.asarray(tip, float)
    axis = unit(tip - foot)
    a = unit(np.cross(axis, (1, 0, 0.2)))
    b = np.cross(axis, a)
    base = [foot + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.arange(3) * 2 * np.pi / 3]
    u, v = PATCH["papilla"]
    for i in range(3):
        mesh.add([base[i], base[(i + 1) % 3], tip], [(u + 1, v + 9), (u + 7, v + 9), (u + 4, v + 1)], inside=foot, island="papilla", mirrored=True)


# Middle and radius of the rings of the funnel, which comes out of the mantle's opening and looks out on the left.
SIPHON = [(np.array((-0.45, 1.36, 0.55)), 0.30), (np.array((-0.88, 1.28, 0.30)), 0.25), (np.array((-1.14, 1.34, 0.02)), 0.17)]


def add_siphon(mesh):
    along = unit(SIPHON[-1][0] - SIPHON[0][0])
    a = unit(np.cross(along, (0, 1, 0)))
    b = np.cross(a, along)
    turns = np.radians(np.arange(5) * 90 + 45)
    rings = [[c + r * 1.15 * (np.cos(t) * a + np.sin(t) * b) for t in turns] for c, r in SIPHON]
    x, y = SIPHON_CORNER
    for i in range(2):
        for k in range(4):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            mesh.add([rings[r][m] for r, m in corners], [(x + 1 + 9 * r, y + 1 + 7 * m) for r, m in corners], inside=(SIPHON[i][0] + SIPHON[i + 1][0]) / 2, island="siphon",
                     attrs=[(r / 2, m / 4) for r, m in corners])
    hole = [SIPHON[-1][0] - 0.05 * along + 0.85 * SIPHON[-1][1] * (np.cos(t) * a + np.sin(t) * b) for t in turns[:4]]
    u, v = PATCH["dark"]
    mesh.add(hole, [(u + 1, v + 1), (u + 7, v + 1), (u + 7, v + 5), (u + 1, v + 5)], outward=along, island="dark", mirrored=True)


MOUTH = 0.98  # radius of the disc between the arms
EIGHTHS = np.arange(8) * 45 + 22.5


def add_mouth(mesh):
    """Seen only from below: the mouth, and the first suckers of each arm."""
    rim = [CROWN + (0, 0.26, 0) + MOUTH * direction(a) for a in EIGHTHS]
    x, y = PATCH["mouth"]
    uvs = [(x + 24 + 23 * np.sin(np.radians(a)), y + 24 - 23 * np.cos(np.radians(a))) for a in EIGHTHS]
    for picks in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        mesh.add([rim[i] for i in picks], [uvs[i] for i in picks], outward=(0, -1, 0), island="mouth", mirrored=True)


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
        add_cone(body, (side * 0.62, 2.50, 0.08), (side * 0.71, 2.76, 0.16), 0.13)
    order, seen = around(), set()
    for name in ARMS:
        variant, mirrored = STYLE[name]
        joints = [point for point, *_ in path(name, JOINTS)]
        for number in range(4):
            bone = bone_name(name, number)
            mesh = model.bone(bone, "body" if number == 0 else bone_name(name, number - 1), joints[number])
            add_piece(mesh, name, number, variant, mirrored, variant not in seen)
            far = model.far[bone] = Mesh()
            add_far_piece(far, name, number, variant, mirrored)
            if number == 0:
                add_web(mesh, name, order, not seen)
                add_web(far, name, order, False, far=True)
        seen.add(variant)
    # from centimetres to the game's units
    for bone in model.bones.values():
        bone.pivot = tuple(CM * c for c in bone.pivot)
    for mesh in [bone.mesh for bone in model.bones.values()] + list(model.far.values()):
        for face in mesh.faces:
            face.points = [tuple(CM * c for c in point) for point in face.points]
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Cream skin that turns ochre brown round each ring. A ring is a bright blue line between a dark
# border and an ochre centre.

CREAM, SAND, OCHRE, BROWN = (240, 224, 184), (222, 192, 134), (194, 138, 66), (150, 94, 44)
CENTRE, CENTRE_DARK = (190, 136, 58), (146, 94, 46)
BLUE, BLUE_LIGHT, DARK = (28, 112, 240), (84, 176, 255), (44, 32, 46)
LINE, BORDER = 0.085, 0.065            # width of the blue line and of the dark border outside of it, in centimetres


def skin(x, y, seed, shift=0.0):
    """Ground colour at a place on the skin, in centimetres: soft clouds and fine pale grains."""
    cloud = 0.6 * noise(x / 0.9 + 7, y / 0.9 + 3, seed) + 0.4 * noise(x / 0.35, y / 0.35, seed + 5)
    colour = ramp(cloud + shift, [0.22, 0.48, 0.72], [OCHRE, SAND, CREAM])
    grain = noise(x * 9, y * 9, seed + 9)
    return colour * (0.965 + 0.07 * grain)[..., None]


def draw_rings(colour, outside, seed_place, halo=0.24):
    """`outside`: how far each texel is outside the edge of the nearest ring, in centimetres, negative within."""
    colour = mix(colour, BROWN, 0.72 * step(halo + BORDER, BORDER, outside) ** 1.3)
    colour = mix(colour, DARK, 0.92 * step(BORDER + 0.022, BORDER - 0.022, outside))
    grain = noise(seed_place[0] * 7, seed_place[1] * 7, 3)
    centre = mix(np.full(colour.shape, CENTRE, float), CENTRE_DARK, 0.75 * step(-LINE - 0.14, -LINE + 0.01, outside) + 0.25 * grain)
    colour = np.where((outside < 0)[..., None], mix(np.full(colour.shape, BLUE, float), BLUE_LIGHT, 0.9 * step(0.6, 0.0, np.abs(outside / LINE + 0.5))), colour)
    return np.where((outside < -LINE)[..., None], centre, colour)


def outside_rings(points, rings):
    """`rings`: centre in space, radius, how much longer than high. A little irregular, no two alike."""
    nearest = np.full(points.shape[:-1], 9.0)
    for n, (centre, radius, stretch) in enumerate(rings):
        d = points - centre
        long = np.hypot(d[..., 2], 0)
        across = np.hypot(d[..., 0], d[..., 1])
        angle = np.arctan2(np.sign(centre[0] + 1e-6) * d[..., 0] + d[..., 1], d[..., 2])
        wobble = 1 + 0.09 * np.sin(2 * angle + 2.1 * n) + 0.06 * np.sin(3 * angle + 4.7 * n)
        nearest = np.minimum(nearest, np.hypot(long / stretch, across) - radius * wobble)
    return nearest


# Rings of the mantle: z, angle from the middle of the back, radius. Those of the left are placed a little otherwise.
MANTLE_RINGS = [(1.00, 27, 0.21), (2.02, 28, 0.29), (3.00, 30, 0.24), (3.68, 32, 0.13),
                (1.47, 75, 0.27), (2.48, 77, 0.28), (3.38, 82, 0.19),
                (0.92, 121, 0.19), (1.95, 125, 0.27), (2.92, 127, 0.21),
                (1.42, 161, 0.18), (2.46, 162, 0.17)]


def mantle_places():
    table = np.array(MANTLE)
    places = []
    for side in (1, -1):
        for n, (z, angle, radius) in enumerate(MANTLE_RINGS):
            z += 0.0 if side == 1 else 0.26 * (cell_random(n, 3, 5) - 0.5)
            angle += 0.0 if side == 1 else 6 * (cell_random(n, 7, 5) - 0.5)
            y, w, u, d = (np.interp(z, table[:, 1], table[:, k]) for k in (0, 2, 3, 4))
            point = ring(y, z, 0, w, u, d, [np.radians(angle)])[0]
            places.append((point * (side, 1, 1), radius, 1.18))
    return places


def paint_mantle(attrs):
    v, points, back = attrs[..., 0], attrs[..., 1:4], attrs[..., 4]
    arc = np.arctan2(points[..., 0], points[..., 1] - 1.8) * 1.05
    colour = skin(v, arc, 83, 0.04 + 0.16 * step(-0.2, -0.8, back))
    colour = mix(colour, (232, 162, 58), 0.85 * step(2.95, 3.5, v))  # the tip is orange
    return draw_rings(colour, outside_rings(points, mantle_places()), (v, arc))


# Rings of the head: place between the rings of its mesh, angle from the middle of the back, radius.
HEAD_RINGS = [(0.35, 20, 0.12), (1.95, 30, 0.25), (3.05, 22, 0.21), (2.65, 68, 0.25), (1.85, 97, 0.19), (0.95, 119, 0.12),
              (2.95, 113, 0.23), (2.05, 141, 0.18)]


def paint_head(attrs):
    v, arc, points = attrs[..., 0], attrs[..., 1], attrs[..., 2:5]
    colour = skin(arc, v, 97, 0.02)
    colour = mix(colour, SAND, 0.6 * step(0.16, 0.03, arc))  # or the mirrored clouds draw a line there
    places = [(head_ring(at, [np.radians(angle)])[0], radius, 1.1) for at, angle, radius in HEAD_RINGS]
    colour = draw_rings(colour, outside_rings(points, places), (arc, v))
    # the blue line through the eye, short before and behind it
    centre, _, ahead, up = eye_frame()
    d = points - centre
    along, high = d @ ahead, d @ up + 0.05
    line = (np.abs(along) < 0.62) & (np.abs(along) > 0.10) & (np.linalg.norm(d, axis=-1) < 0.75)
    colour = np.where((line & (np.abs(high) < 0.115))[..., None], DARK, colour)
    return np.where((line & (np.abs(high) < 0.052) & (np.abs(along) < 0.56))[..., None], (56, 146, 250), colour)


def paint_lid(attrs):
    turn, v = attrs[..., 0], attrs[..., 1]
    colour = skin(turn * 0.3, v * 0.3, 111, 0.12)
    colour = mix(colour, BROWN, 0.6 * step(0.22, 0.05, v))
    # corner 0 lies ahead, corner 3 behind the eye
    level = np.minimum(np.minimum(np.abs(turn), np.abs(turn - 6)), np.abs(turn - 3))
    colour = np.where((level < 0.52)[..., None], DARK, colour)
    return np.where((level < 0.27)[..., None], (56, 146, 250), colour)


def paint_eye(attrs):
    """Pale golden iris and a black level slit for a pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = ramp(b, [-0.8, 0.0, 0.8], [(214, 150, 70), (236, 196, 112), (250, 234, 184)])
    colour = np.where(((np.abs(b) < 0.27) & (np.abs(a) < 0.66))[..., None], (18, 14, 18), colour)
    colour = np.where(((np.abs(a - 0.34) < 0.13) & (np.abs(b - 0.34) < 0.14))[..., None], (250, 250, 244), colour)
    return np.where((np.maximum(np.abs(b) / 0.866, np.abs(a) * 0.866 + np.abs(b) * 0.5) > 0.86)[..., None], (92, 58, 40), colour)


def arm_patches(variant):
    """The rings of an arm become wide patches that shrink with it: distance, offset from the ridge, half length, half width."""
    places, s, n = [], (0.34, 0.62)[variant], variant
    while s < ARM - 0.25:
        w = np.interp(s, *HALF_WIDTH)
        long = 0.10 + 0.56 * w
        if w > 0.30 and n % 3 == 2:  # two small ones side by side
            places += [(s, 0.44 * w * 1.65, long * 0.85, 0.52 * w), (s + 0.08, -0.46 * w * 1.65, long * 0.75, 0.48 * w)]
        else:
            places.append((s, 0.16 * w * (-1) ** n, long, 0.98 * w))
        s += 2 * long + 0.12 + 0.36 * w
        n += 1
    return places


def paint_arm(attrs, variant, seed):
    s, a, w, kind = (attrs[..., i] for i in range(4))
    w = np.maximum(w, 1e-6)
    share = np.abs(a) / w           # 0 along the ridge, about 1.7 at the edge below
    colour = skin(s, a, seed, 0.05)
    colour = mix(colour, (234, 160, 58), step(1.6, 4.2, s) * 0.8)  # yellow to orange towards the tips
    outside = np.full(s.shape, 9.0)
    for n, (at, off, long, wide) in enumerate(arm_patches(variant)):
        x, y = (s - at) / long, (a - off) / wide
        lean = 0.14 * np.sin(n * 2.3)
        radius = (np.abs(x + lean * y) ** 2.4 + np.abs(y) ** 2.4) ** (1 / 2.4)
        outside = np.minimum(outside, (radius - 1) * min(long, wide))
    colour = draw_rings(colour, outside * 1.0, (s, a), halo=0.12)
    colour = mix(colour, (240, 214, 164), 0.7 * step(1.42, 1.62, share))
    # two rows of pale suckers on a yellowish underside
    belly = mix(np.full(colour.shape, (222, 178, 112), float), (236, 200, 142), noise(s * 3, a * 6, seed + 3))
    disc, at = np.zeros(s.shape), 0.15
    while at < ARM - 0.1:
        r = 0.42 * np.interp(at, *HALF_WIDTH)
        for side in (1, -1):
            distance = np.hypot(s - at - (r if side < 0 else 0), a - side * 0.54 * np.interp(at, *HALF_WIDTH)) / r
            disc = np.maximum(disc, step(1.05, 0.80, distance) * (1 - 0.35 * step(0.55, 0.30, distance) * (r > 0.10)))
        at += 2.15 * max(r, 0.045)
    belly = mix(belly, (252, 244, 224), 0.92 * disc)
    return np.where((kind > 0.5)[..., None], belly, colour)


def paint_web(attrs):
    s, e = attrs[..., 0], attrs[..., 1]
    colour = mix(skin(s, e * 0.6, 71, 0.05), BROWN, 0.15 + 0.35 * step(0.2, 0.9, e))
    edge = (1 - e) - (s - 1.0) / 0.7  # 0 on the free edge
    return mix(colour, (236, 176, 84), 0.8 * step(0.14, 0.05, edge))


def paint_siphon(attrs):
    v, turn = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0.0, 0.6, 1.0], [(170, 112, 56), (206, 152, 88), (232, 194, 134)])
    return colour * (0.95 + 0.10 * noise(v * 5, turn * 9, 5))[..., None]


PAINTERS = {"arm_0": lambda m: paint_arm(m, 0, 41), "arm_1": lambda m: paint_arm(m, 1, 53), "web": paint_web, "mantle": paint_mantle,
            "head": paint_head, "lid": paint_lid, "siphon": paint_siphon, "eye": paint_eye}


def paint_mouth():
    ys, xs = np.mgrid[0:49, 0:49]
    x, y = (xs - 24) / 23 * MOUTH, (ys - 24) / 23 * MOUTH
    radius, azimuth = np.hypot(x, y), np.degrees(np.arctan2(x, -y))
    colour = ramp(radius, [0.10, 0.16, 0.22, 0.34, 0.8, MOUTH], [(38, 26, 24), (70, 46, 38), (244, 226, 192), (206, 152, 94), (222, 178, 112), (206, 152, 88)])
    disc = np.zeros(x.shape)
    for name in ARMS:
        ahead = direction(ARMS[name][0][0])
        along, across = x * ahead[0] + y * ahead[2], x * -ahead[2] + y * ahead[0]
        at = 0.42
        while at < MOUTH:
            r = 0.05 + 0.08 * at
            for side in (1, -1):
                disc = np.maximum(disc, step(1.1, 0.8, np.hypot(along - at - (r if side < 0 else 0), across - side * min(0.21, 0.17 * at + 0.03)) / r))
            at += 2.2 * r
    return mix(colour, (252, 244, 224), 0.9 * disc)


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def patch(name, picture):
        x, y = PATCH[name]
        h, w = picture.shape[:2]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = picture, True
    patch("dark", np.full((7, 9, 3), (62, 38, 32)))
    patch("papilla", np.repeat(ramp(np.linspace(0, 1, 11), [0, 1], [(246, 234, 200), (206, 158, 92)])[:, None], 9, axis=1))
    patch("tip", np.repeat(ramp(np.linspace(0, 1, 13), [0, 1], [(228, 158, 60), (244, 184, 70)])[:, None], 11, axis=1))
    patch("mouth", paint_mouth())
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
    faces = model.faces()
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, at {np.argwhere(count > 1)[0]}"


# ---------------------------------------------------------------------------------------------
# Animations, as those of the common octopus but quicker. An arm lies curled in the model, so its movements are given
# as what each of its pieces does in the space of the resting animal: turn by some degrees seen from above, rise by
# some, or point in a direction. `write` makes from them what each bone does relative to its parent.

class Clip(animkit.Clip):
    """A clip whose positions are given in centimetres."""

    def track(self, bone, channel, function):
        size = CM if channel == "position" else 1
        return super().track(bone, channel, lambda phase: [size * v for v in function(phase)])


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
        self.turn = np.sign(ARMS[name][0][-1] - ARMS[name][0][4])  # 1 if its tip bends clockwise
        self.joints = np.array([point for point, *_ in path(name, JOINTS)])
        self.frames = []
        for pieces in PIECES:
            points = np.array([point for point, *_ in path(name, pieces)])
            self.frames.append(self.frame(points[-1] - points[0], path(name, [pieces[1]])[0][3]))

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
    idle = Clip(4.0, 28)
    breathe(idle, 2, 0.045)
    idle.rotate("mantle", lambda phase: (1.2 * sine(phase, 2, 60), 1.5 * sine(phase, 1), 0))
    for name, arm in arms.items():
        wave = lambda phase, late, l=lag[name]: sine(phase, 1, l + late)
        arm.move(idle, lambda phase, w=wave, t=arm.turn: (0, 2 * t * w(phase, 0), 6 * t * w(phase, 40), 18 * t * w(phase, 90)),
                 lambda phase, w=wave: (0, 0, 1.5 + 1.5 * w(phase, 30), 6 + 6 * w(phase, 120)))
    clips["idle"] = idle

    # Crawling, arms first. Each arm in turn is lifted a little, reaches ahead, takes hold and pulls; those behind
    # push by stretching while the body moves on.
    swim = Clip(1.4, 24)
    order = {"arm_1": 0.0, "arm_5": 0.5, "arm_2": 0.62, "arm_6": 0.12, "arm_3": 0.25, "arm_7": 0.75, "arm_4": 0.87, "arm_8": 0.37}
    lean = lambda phase: about_x(-3 + 2 * sine(phase, 2))
    swim.rotate("body", lambda phase: angles(lean(phase)))
    swim.track("body", "position", lambda phase: (0.06 * sine(phase, 1), 0.06 * sine(phase, 2, 70), -0.06 * sine(phase, 2, 160)))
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
            swing = -12 * aside * now
            stretch = -arm.turn * (np.sign(ahead) * (0.4 + 0.6 * abs(ahead)))
            return swing, swing + 12 * stretch * now, swing + 24 * stretch * late, swing + 34 * stretch * late - 10 * arm.turn * now

        def rises(phase, begin=order[name]):
            lift, late = stride(phase, begin)[1], stride(phase, begin + 0.06)[1]
            return 7 * lift, 4 * lift, 2 * late - 4 * lift, 4 + 8 * late
        arm.move(swim, turns, rises, lean)
    clips["swim"] = swim

    # Fleeing: jetting away mantle first, which is ahead after half a turn of the root. The body is raised until its
    # crown looks along the line of movement, the arms trail in one bundle with their backs outwards.
    dart = Clip(0.8, 16)
    raised, level = about_x(52), about_x(4)
    dart.hold("body", "rotation", angles(raised))
    beat = lambda phase, late=0: max(0.0, sine(phase, 2, late)) ** 0.7 - 0.5  # pressed together or filled
    dart.rotate("mantle", lambda phase: angles(raised.T @ level))
    dart.hold("mantle", "position", (0, -0.12, -0.16))
    dart.track("mantle", "scale", lambda phase: (0.94 - 0.12 * beat(phase), 0.94 - 0.12 * beat(phase), 1.06 + 0.04 * beat(phase)))
    dart.track("siphon", "scale", lambda phase: [1.05 + 0.2 * beat(phase)] * 3)
    funnel = Arm.frame((0, -0.25, -1), (0, 1, 0)) @ Arm.frame(SIPHON[-1][0] - SIPHON[0][0], (0, 1, 0)).T  # it blows past the arms
    dart.hold("siphon", "rotation", angles(raised.T @ funnel))
    dart.hold("siphon", "position", (-0.30, -0.16, -0.06))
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
            slopes = (0.10 - spread, -0.12 - spread, -0.14 + spread, -0.10 + spread)
            return [(np.array([0, 0, -1]) + slope * out + k * wag, out) for k, slope in enumerate(slopes)]
        arm.point(dart, directions, lambda phase: raised)
        shift = raised.T @ (0.10 * out + (0, 0, 0.30))  # a little over the edge of the crown, which would stand out
        dart.hold(name, "position", (-shift[0], shift[1], shift[2]))
    dart.hold("root", "rotation", (0, 180, 0))
    dart.hold("root", "scale", (0.97, 0.97, 1.06))
    dart.hold("root", "position", DART_SHIFT)
    clips["dart"] = dart

    # Out of the water there is nothing to carry it: it lies there flat, the mantle sagged to the ground, and its
    # arms creep about.
    flop = Clip(3.0, 32)
    flop.hold("root", "scale", (1.08, 0.62, 1.08))
    flop.track("body", "position", lambda phase: (0.05 * sine(phase, 1), 0, 0.05 * sine(phase, 1, 90)))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", octopus.json(bounds=(0.5, 0.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(octopus) if args.layout else paint(octopus)))
    check_layout(octopus)
