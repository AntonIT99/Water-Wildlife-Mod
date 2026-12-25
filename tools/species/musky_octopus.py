"""Musky octopus (Eledone moschata): model, texture and animations.

    python tools/species/musky_octopus.py            writes the three asset files
    python tools/species/musky_octopus.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size, from the tip of the mantle to the tips of the stretched arms:
16 units to the block, so 6.4 units. Mantle 1.6 (18.8 cm are published for an animal of 74 cm), from the eyes to
the mouth 0.5, arms 4.3 from there. It rests on the ground, y = 0, as it does on sand: the head raised, the
crown running down like a tent into arms that lie spread around it and end in spirals.

Marks of the species: a single row of suckers under each arm, smooth and finely granular skin with set off dark
blotches, which run on in rows along the arms, and a thin blue line along the edge of the web and the arms.

An arm is a tube along a path that is given by its heading and its climb at some distances from the crown. It is cut
into four stiff pieces, one for each bone. All arms have the same rings at the same distances and share the texture
of one of two painted arms, turned over or not. Azimuths and headings are degrees from the front (-Z) towards
the animal's right (+X).
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "musky_octopus"
WIDTH, HEIGHT = 256, 256
DENSITY = 54        # texels per unit: a texel is a little over 1 mm of octopus
BODY_DENSITY = 48   # the same on head and mantle, which would not fit otherwise
EYE_DENSITY = 74


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def direction(azimuth):
    return np.array([np.sin(np.radians(azimuth)), 0.0, -np.cos(np.radians(azimuth))])


# ---------------------------------------------------------------------------------------------
# Arms.

CROWN = np.array([0.0, 0.0, -0.25])  # the mouth, seen from above
ROOT = 0.25                          # distance of the first joint of an arm from the mouth
ARM = 4.05                           # length of an arm from there
JOINTS = (0.0, 1.1, 1.95, 2.7)       # where the four bones of an arm begin
PIECES = ((0.0, 0.5, 1.1), (1.1, 1.55, 1.95), (1.95, 2.35, 2.7), (2.7, 2.9, 3.09, 3.27, 3.44, 3.6, 3.75, 3.89, 4.05))
SLENDER = 2                          # from this piece on an arm has only a back of two sides and an underside
HALF_WIDTH = ((0.0, 0.5, 1.1, 1.95, 2.7, 3.3, 3.75, 4.05), (0.20, 0.195, 0.165, 0.130, 0.098, 0.068, 0.040, 0.012))

# The resting pose. For each arm its heading at the distances HEADING_AT, the first being the azimuth of its root,
# then its climb there, and how far its end is rolled over. The arms of this species roll up towards the back, with the
# suckers on the outside: in a spiral lying on the sand the arm is on its side, in a standing one it is upright.
HEADING_AT = (0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.4, 3.75, 4.05)
FLAT = (0,) * 10
ARMS = {
    "arm_1": ((22, 16, 2, 6, 34, 84, 160, 262, 370, 470), FLAT, 80),
    "arm_2": ((66, 64, 60, 58, 60, 62, 62, 62, 62, 62), (0, 0, 0, 0, 14, 62, 140, 235, 335, 425), 0),
    "arm_3": ((112, 110, 104, 104, 84, 38, -34, -137, -242, -337), FLAT, -80),
    "arm_4": ((156, 157, 154, 146, 122, 80, 18, -56, -130, -195), FLAT, -80),
    "arm_5": ((-24, -30, -50, -54, -30, 0, 40, 86, 130, 170), FLAT, 76),
    "arm_6": ((-68, -72, -92, -104, -92, -60, -18, 20, 50, 75), FLAT, 74),
    "arm_7": ((-112, -120, -130, -114, -114, -150, -222, -325, -430, -525), FLAT, -80),
    "arm_8": ((-156, -152, -160, -184, -214, -256, -330, -430, -540, -640), FLAT, -80),
}
ROOT_HEIGHT = ((0, 0.25, 0.5, 0.8, 1.1, 1.4, 9), (0.27, 0.215, 0.14, 0.06, 0.015, 0.0, 0.0))  # the arms come down from the crown


def section(s, slender=False):
    """Cross-section of an arm: points (to the right, up) from the middle of the back round the right side to
    the underside, and back up the left. The underside is flat and hardly wider than its one row of suckers."""
    w = np.interp(s, *HALF_WIDTH)
    h = w * np.interp(s, (0, 0.9), (0.42, 0.88))  # flat folds of the crown at first
    if slender:
        return w, np.array([(0, h), (0.9 * w, -0.72 * h), (-0.9 * w, -0.72 * h)])
    # towards the slender part the corner on the side sinks into the slope, so that nothing shows where they meet
    k = step(JOINTS[1], JOINTS[SLENDER], s)
    edge, low = np.array((0.66 + 0.24 * k, -0.78 + 0.06 * k)), np.array((0, 1.0))
    a, b = (1 - k) * np.array((1.0, 0.08)) + k * (0.45 * edge + 0.55 * low)
    return w, np.array([(0, h), (a * w, b * h), (edge[0] * w, edge[1] * h), (-edge[0] * w, edge[1] * h), (-a * w, b * h)])


FINE = np.linspace(0, ARM, 175)


def smooth(values, width):
    kernel = np.hanning(width)
    return np.convolve(np.pad(values, width // 2, mode="edge"), kernel / kernel.sum(), mode="valid")


@functools.lru_cache(maxsize=None)
def course_of(name):
    """At each of the distances FINE the middle of an arm in space, its heading and how far it is rolled over."""
    headings, climbs, rolled = ARMS[name]
    course = np.radians(smooth(np.interp(FINE, HEADING_AT, headings), 13))
    climb = np.radians(smooth(np.interp(FINE, HEADING_AT, climbs), 13))
    roll = np.interp(FINE, (1.7, 3.0), (0, rolled))
    steps = np.stack([np.sin(course) * np.cos(climb), np.sin(climb), -np.cos(course) * np.cos(climb)], axis=1) * FINE[1]
    line = CROWN + ROOT * direction(headings[0]) + np.cumsum(steps, axis=0) - steps[0]
    lowest = []
    for s, r in zip(FINE, np.radians(roll)):
        points = section(s)[1]
        lowest.append((points[:, 1] * np.cos(r) - points[:, 0] * np.sin(r)).min())
    line[:, 1] += 0.012 + np.interp(FINE, *ROOT_HEIGHT) - np.array(lowest)
    return line, course, roll


def path(name, distances):
    """Points, tangents, right and up vectors of an arm at the given distances."""
    line, course, roll = course_of(name)
    result = []
    for s in distances:
        i = np.searchsorted(FINE, s - 1e-9)
        along = unit(line[min(i + 2, len(FINE) - 1)] - line[max(i - 2, 0)])
        heading = np.interp(s, FINE, course)
        side = np.array([np.cos(heading), 0, np.sin(heading)])  # stays level however steeply an arm climbs
        side = unit(side - along * np.dot(side, along))
        up = np.cross(side, along)
        r = np.radians(np.interp(s, FINE, roll))
        point = np.array([np.interp(s, FINE, line[:, k]) for k in range(3)])
        result.append((point, along, side * np.cos(r) - up * np.sin(r), up * np.cos(r) + side * np.sin(r)))
    return result


def arm_ring(name, s, slender, shrink=1.0, at=None):
    """The corners in space. `at` places the ring of another distance, for the rounded end inside a joint."""
    point, _, right, up = path(name, [s if at is None else at])[0]
    return np.array([point + shrink * (a * right + b * up) for a, b in section(s, slender)[1]])


ARM_BACK, ARM_BELLY = 21, 8           # texels on either side of the middle of the back and of the underside
ARM_ROWS = {0: 22, 1: 81}             # row of the middle of the back of the two painted arms
CAP = 0.8                             # how far a piece reaches back into the one before, in half widths


def arm_flat(s, slender, mirrored):
    """Arcs from the middle of the back down either side to the edge of the underside; half the width of that; half that of the arm."""
    w, p = section(s, slender)
    half = p[:len(p) // 2 + 1]
    down = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(half, axis=0), axis=1))])
    return down * (-1 if mirrored else 1), half[-1, 0], w


def add_piece(mesh, name, number, variant, mirrored, first_use):
    """The skin of one stiff piece of an arm, with a narrower end inside the piece before."""
    slender = number >= SLENDER
    stations = PIECES[number]
    rings = [(s, arm_ring(name, s, slender)) for s in stations]
    if number:
        w = np.interp(stations[0], *HALF_WIDTH)
        rings.insert(0, (stations[0] - CAP * w, arm_ring(name, stations[0], slender, 0.6, stations[0] - CAP * w)))
    row, n = ARM_ROWS[variant], len(rings[0][1])

    def corner(s, arc, kind):
        down, belly, w = arm_flat(s, slender, mirrored)
        a = arc * belly * (-1 if mirrored else 1) if kind else np.sign(arc + 0.0) * down[abs(arc)]
        v = row + a * DENSITY + (ARM_BACK + ARM_BELLY + 0.5 if kind else 0)
        return (4 + s * DENSITY, v), (s, a, abs(down[-1]) - abs(a), w, kind, belly)

    for (s0, r0), (s1, r1) in zip(rings, rings[1:]):
        hidden = number and s1 == stations[0]
        middle = (r0.mean(axis=0) + r1.mean(axis=0)) / 2
        last = n // 2
        faces = [(0, side * k, side * (k + 1)) for side in (1, -1) for k in range(last)] + [(1, 1, -1)]
        for kind, a, b in faces:
            i, j = (last, last + 1) if kind else (a % n, b % n)
            ends = [corner(s0, a, kind), corner(s1, a, kind), corner(s1, b, kind), corner(s0, b, kind)]
            mesh.add([r0[i], r1[i], r1[j], r0[j]], [uv for uv, _ in ends], inside=middle, island=f"arm_{variant}",
                     attrs=[more for _, more in ends], mirrored=bool(hidden or not first_use))


FAR_PIECES = ((0.0, 1.1), (1.1, 1.95), (1.95, 2.7), (2.7, 3.09, 3.44, 3.75, 4.05))


def add_far_piece(mesh, name, number, variant, mirrored):
    """The same from afar: a roof of two sheets."""
    stations = FAR_PIECES[number]
    for s0, s1 in zip(stations, stations[1:]):
        r0, r1 = arm_ring(name, s0, True), arm_ring(name, s1, True)
        d0, d1 = arm_flat(s0, number >= SLENDER, mirrored)[0][-1], arm_flat(s1, number >= SLENDER, mirrored)[0][-1]
        for side, k in ((1, 1), (-1, 2)):
            uvs = [(4 + s * DENSITY, ARM_ROWS[variant] + a * DENSITY) for s, a in ((s0, 0), (s1, 0), (s1, side * d1), (s0, side * d0))]
            mesh.add([r0[0], r1[0], r1[k], r0[k]], uvs, inside=(r0[1:].mean(axis=0) + r1[1:].mean(axis=0)) / 2, island=f"arm_{variant}", mirrored=True)


# The web: on both sides of each arm a sheet that reaches beyond the middle towards the next arm and narrows along
# the arm, so that two together make the bow between two arms.
WEB_AT = (0.0, 0.50, 0.84, 1.1)       # along the arm
WEB_REACH = (0.56, 0.56, 0.30, 0.0)   # share of the way to the same place on the next arm
WEB_CORNER, WEB_SIZE = (4, 206), 44


def add_web(mesh, name, order, first_use, far=False):
    place = order.index(name)
    own = [arm_ring(name, s, False) for s in WEB_AT]
    for turn, near in ((1, 1), (-1, 4)):  # clockwise neighbour on the right
        theirs = [arm_ring(order[(place + turn) % 8], s, False) for s in WEB_AT]
        inner = [0.5 * (r[near] + r[2 if near == 1 else 3]) for r in own]
        other = [0.5 * (r[5 - near] + r[3 if near == 1 else 2]) for r in theirs]
        outer = [a + reach * (b - a) for a, b, reach in zip(inner, other, WEB_REACH)]
        for i, s in enumerate(WEB_AT):  # it sags a little; the two sheets of a bow must not lie in one plane
            outer[i][1] = max(0.02, outer[i][1] - (0.03 if turn == 1 else 0.045) * (0 < i < 3))
        spots = [[(WEB_CORNER[0] + s * DENSITY, WEB_CORNER[1] + 1 + e * WEB_SIZE) for e in (0, reach)] for s, reach in zip(WEB_AT, WEB_REACH)]
        for i, j in ((0, 1), (1, 2), (2, 3)) if not far else ((0, 3),):
            if far:
                ends = [(0, 0), (3, 0), (1, 1)]
            else:
                ends = [(i, 0), (j, 0), (j, 1), (i, 1)] if j < 3 else [(i, 0), (j, 0), (i, 1)]
            mesh.add([(outer if e else inner)[k] for k, e in ends], [spots[k][e] for k, e in ends], outward=(0, 1, 0), island="web",
                     attrs=[(WEB_AT[k], e * WEB_REACH[k]) for k, e in ends], mirrored=far or not first_use or turn == -1)


# ---------------------------------------------------------------------------------------------
# Head and crown: rings from the neck over the head down into the crown. Each stands on a plane that is turned
# from upright (0) to lying (90), and is given from the middle of the back to the middle of the belly.

#        y     z     turn  half width, up, down
HEAD = [(0.92, 0.30, -10, 0.31, 0.28, 0.30),
        (0.96, 0.10, 0, 0.32, 0.31, 0.38),
        (0.96, -0.12, 20, 0.325, 0.32, 0.42),
        (0.82, -0.24, 46, 0.38, 0.38, 0.42),
        (0.60, -0.27, 68, 0.49, 0.53, 0.45),
        (0.36, -0.25, 86, 0.62, 0.66, 0.56)]
HEAD_POINTS = np.radians([0, 38, 75, 110, 145, 180])
HEAD_CORNER = (170, 124)

# Mantle: y and z of the middle, half width, up, down, turn of the ring.
MANTLE = [(0.90, 0.20, 0.35, 0.30, 0.42, -8),
          (0.88, 0.42, 0.49, 0.41, 0.52, -6),
          (0.85, 0.72, 0.575, 0.485, 0.565, -2),
          (0.82, 1.02, 0.55, 0.47, 0.53, 3),
          (0.79, 1.27, 0.42, 0.355, 0.40, 8),
          (0.77, 1.42, 0.21, 0.18, 0.20, 12)]
SIDES = 10
MANTLE_POINTS = np.radians(np.arange(SIDES + 1) * 360 / SIDES)
MANTLE_CORNER = (84, 122)            # column of the middle of the back, row of the front edge
NECK = np.array([0.0, 0.92, 0.18])
BODY = (0.0, 0.55, -0.15)            # what the body turns about
DART_SHIFT = (0.0, 0.35, -1.45)      # brings the jetting octopus to the middle and off the ground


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
    mean = np.mean([arcs(r) for r in rings], axis=0)  # halfway to straight columns, or the texels would slant at the sides
    flat = [[(HEAD_CORNER[0] + arc * BODY_DENSITY, HEAD_CORNER[1] + v * BODY_DENSITY) for arc in (arcs(r) + mean) / 2] for r, v in zip(rings, along)]
    steps, points = ((0, 2), (2, 5)) if far else [(i, i + 1) for i in range(len(rings) - 1)], (0, 2, 5) if far else range(6)
    points = list(points)
    for i, j in steps:
        middle = np.array([0, (rings[i][[0, -1], 1].mean() + rings[j][[0, -1], 1].mean()) / 2, (rings[i][[0, -1], 2].mean() + rings[j][[0, -1], 2].mean()) / 2])
        for a, b in zip(points, points[1:]):
            corners = [(i, a), (j, a), (j, b), (i, b)]
            for side in (1, -1):
                mesh.add([rings[r][k] * (side, 1, 1) for r, k in corners], [flat[r][k] for r, k in corners], inside=middle, island="head",
                         attrs=[(along[r], 0.46 * HEAD_POINTS[k], *rings[r][k]) for r, k in corners], mirrored=far or side == -1)


def add_mantle(mesh, far=False):
    half = SIDES // 2
    rings = [ring(y, z, turn, w, u, d, MANTLE_POINTS) for y, z, w, u, d, turn in MANTLE]
    along = np.concatenate([[0], np.cumsum([np.linalg.norm(b[:-1].mean(axis=0) - a[:-1].mean(axis=0)) * 1.06 for a, b in zip(rings, rings[1:])])])
    # start the walk round each ring at the belly, so that the seam lies there
    rings = [np.concatenate([r[half:SIDES], r[:half + 1]]) for r in rings]
    flat = [[(MANTLE_CORNER[0] + (a - arcs(r)[half]) * BODY_DENSITY, MANTLE_CORNER[1] + v * BODY_DENSITY) for a in arcs(r)] for r, v in zip(rings, along)]
    steps = ((0, 2), (2, 3), (3, 5)) if far else [(i, i + 1) for i in range(len(rings) - 1)]
    points = [0, 3, 5, 7, 10] if far else list(range(SIDES + 1))
    for i, j in steps:
        middle = (rings[i][:SIDES].mean(axis=0) + rings[j][:SIDES].mean(axis=0)) / 2
        for a, b in zip(points, points[1:]):
            corners = [(i, a), (j, a), (j, b), (i, b)]
            mesh.add([rings[r][k] for r, k in corners], [flat[r][k] for r, k in corners], inside=middle, island="mantle",
                     attrs=[(along[r], arcs(rings[r])[k] - arcs(rings[r])[half], np.cos(MANTLE_POINTS[k] + np.pi)) for r, k in corners], mirrored=far)
    if far:
        return
    last, tip = rings[-1], (0, MANTLE[-1][0] - 0.01, MANTLE[-1][1] + 0.06)
    for a in range(0, SIDES, 2):
        mesh.add([last[a], last[a + 1], last[a + 2], tip], [flat[-1][a], flat[-1][a + 1], flat[-1][a + 2], (flat[-1][half][0], flat[-1][half][1] - 0.5)],
                 outward=(0, 0, 1), island="mantle", mirrored=True)
    # the opening of the mantle: a step from its edge to the neck, wide at the sides, closed on the back
    edge, throat = rings[0], ring(0.91, 0.27, -8, 0.29, 0.27, 0.28, MANTLE_POINTS)
    throat = np.concatenate([throat[half:SIDES], throat[:half + 1]])
    x, y = PATCH["gill"]
    for a in (0, 1, 2, 7, 8, 9):
        mesh.add([edge[a], edge[a + 1], throat[a + 1], throat[a]], [(x + 1, y + 1), (x + 9, y + 1), (x + 9, y + 7), (x + 1, y + 7)], outward=(0, 0, -1), island="gill", mirrored=True)


PATCH = {"dark": (100, 206), "gill": (114, 206), "mouth": (66, 206)}
EYE = {"centre": (0.325, 1.135, -0.075), "normal": (0.90, 0.24, -0.28), "radius": 0.102}
EYE_CORNER, LID_CORNER = (84, 206), (66, 226)
SIPHON_CORNER = (120, 218)


def eye_frame():
    normal = unit(EYE["normal"])
    ahead = unit(np.array([0, 0, -1]) - normal * np.dot(normal, (0, 0, -1)))
    up = np.cross(normal, ahead)
    return np.array(EYE["centre"]), normal, ahead, up if up[1] > 0 else -up


def add_eye(ball, side, first_use, far=False):
    """A mound that rises above the head, and on it the eye: an eight-cornered disc under a lid."""
    centre, normal, ahead, up = eye_frame()
    flip = np.array([side, 1, 1])
    r = EYE["radius"]
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + np.sin(t) * up for t in turns]
    size = r * EYE_DENSITY * 2.1

    def eye_uv(t):
        return (EYE_CORNER[0] + size / 2 - np.cos(t) * r * EYE_DENSITY, EYE_CORNER[1] + size / 2 - np.sin(t) * r * EYE_DENSITY)
    if far:
        square = np.radians((45, 135, 225, 315))
        ball.add([(centre + 0.02 * normal + r * 1.1 * (np.cos(t) * ahead + np.sin(t) * up)) * flip for t in square], [eye_uv(t) for t in square], outward=normal * flip, island="eye", mirrored=True)
        return
    disc = [centre + r * w for w in wheel]
    for picks in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
        ball.add([disc[i] * flip for i in picks], [eye_uv(turns[i]) for i in picks], outward=normal * flip, island="eye",
                 attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], mirrored=not first_use)
    foot = [centre - 0.13 * normal + 1.75 * r * w + (0.035 * max(0, w @ up)) * up - 0.02 * up for w in wheel]
    rim = [centre + 0.018 * normal + 1.03 * r * w for w in wheel]
    for i in range(8):
        j = (i + 1) % 8
        uvs = [(LID_CORNER[0] + 1 + 5 * u, LID_CORNER[1] + v) for u, v in ((i, 1), (i + 1, 1), (i + 1, 10), (i, 10))]
        ball.add([rim[i] * flip, rim[j] * flip, foot[j] * flip, foot[i] * flip], uvs, inside=(centre - 0.2 * normal) * flip, island="lid",
                 attrs=[(u / 8, v, wheel[u % 8] @ up) for u, v in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))], mirrored=not first_use)


# Middle and radius of the rings of the funnel, which comes out of the mantle's opening and looks out on the left.
SIPHON = [(np.array((-0.17, 0.74, 0.22)), 0.12), (np.array((-0.36, 0.70, 0.10)), 0.10), (np.array((-0.49, 0.70, -0.02)), 0.07)]


def add_siphon(mesh):
    line = SIPHON
    along = unit(line[-1][0] - line[0][0])
    a = unit(np.cross(along, (0, 1, 0)))
    b = np.cross(a, along)
    turns = np.radians(np.arange(6) * 72)
    rings = [[c + r * (np.cos(t) * a + np.sin(t) * b) for t in turns] for c, r in line]
    x, y = SIPHON_CORNER
    for i in range(2):
        for k in range(5):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            mesh.add([rings[r][m] for r, m in corners], [(x + 1 + 11 * r, y + 1 + 5 * m) for r, m in corners], inside=(line[i][0] + line[i + 1][0]) / 2, island="siphon",
                     attrs=[(r / 2, m / 5) for r, m in corners])
    hole = [line[-1][0] - 0.03 * along + 0.85 * line[-1][1] * (np.cos(t) * a + np.sin(t) * b) for t in turns[:5]]
    u, v = PATCH["dark"]
    mesh.add(hole[:4], [(u + 1, v + 1), (u + 9, v + 1), (u + 9, v + 5), (u + 1, v + 5)], outward=along, island="dark", mirrored=True)
    mesh.add([hole[3], hole[4], hole[0]], [(u + 1, v + 1), (u + 9, v + 1), (u + 9, v + 5)], outward=along, island="dark", mirrored=True)


def add_mouth(mesh):
    """Between the arms, seen only from below: a ring of lips and the tip of the beak."""
    rim = [CROWN + (0, 0.27, 0) + 0.30 * direction(a) for a in range(0, 360, 45)]
    x, y = PATCH["mouth"]
    uvs = [(x + 8 + 7 * np.sin(np.radians(a)), y + 8 - 7 * np.cos(np.radians(a))) for a in range(0, 360, 45)]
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
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Beige skin under a fine rust-brown mottling, and on it round blotches, nearly black.

SKIN = [(108, 66, 50), (146, 100, 74), (180, 145, 108), (205, 175, 137), (223, 200, 165)]
BLOTCH = (70, 40, 34)
BLUE = (122, 172, 196)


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


def skin(x, y, seed, shift=0.0):
    """Colour of the back at a place on the skin, in units. `shift` makes it paler or darker, about -0.5 to 0.5."""
    cloud = noise(x / 0.42 + 7, y / 0.42 + 3, seed)
    mottle = 0.6 * noise(x / 0.10, y / 0.10, seed + 5) + 0.4 * noise(x / 0.05 + 5, y / 0.05, seed + 6)
    grain = cells(x, y, 0.062, seed + 11)[1]
    tone = 0.55 + 0.6 * (cloud - 0.5) + 1.0 * (mottle - 0.5) + shift
    colour = ramp(tone, [0.10, 0.32, 0.54, 0.76, 0.98], SKIN)
    red = step(0.45, 0.75, noise(x / 0.5 + 31, y / 0.5 + 17, seed + 21))
    colour = mix(colour, colour * np.array((1.05, 0.86, 0.76)), 0.3 * red)
    return mix(colour, colour * 1.07 + 5, step(0.42, 0.15, grain))


def scatter(width, length, spacing, seed, tries=1500):
    """Places at least `spacing` apart, in a strip centred on the middle of the back."""
    random = np.random.default_rng(seed)
    places = []
    for u, v in random.random((tries, 2)):
        spot = ((u - 0.5) * width, v * length)
        if all(np.hypot(spot[0] - a, spot[1] - b) > spacing for a, b in places):
            places.append(spot)
    return places


def blotches(x, y, places, radii, seed):
    """How much of a blotch is at a place. Their outline is a little uneven and there is a soft halo round them."""
    ragged = 1 + 0.5 * (noise(x / 0.045, y / 0.045, seed) - 0.5)
    strength = np.zeros(x.shape)
    for (a, b), radius in zip(places, radii):
        strength = np.maximum(strength, step(1.25, 0.72, np.hypot(x - a, y - b) / radius * ragged))
    return strength


def sucker_places():
    """Distances and radii of the suckers of the one row: they touch each other and shrink with the arm."""
    places, s = [], 0.12
    while s < ARM - 0.06:
        r = 0.56 * np.interp(s, *HALF_WIDTH)
        places.append((s, r))
        s += 2.12 * max(r, 0.022)
    return places


def underside(s, q, seed):
    """Pinkish skin with a single row of pale suckers. q: arc from the middle of the underside."""
    colour = mix(np.full((*s.shape, 3), (176, 120, 100.0)), (204, 152, 128), noise(s * 6, q * 12, seed))
    disc, bowl = np.zeros(s.shape), np.zeros(s.shape)
    for at, r in sucker_places():
        distance = np.hypot(s - at, q) / r
        disc = np.maximum(disc, step(1.06, 0.88, distance))
        if r * DENSITY > 2.4:
            bowl = np.maximum(bowl, step(0.50, 0.28, distance))
    colour = mix(colour, (238, 218, 198), 0.94 * disc)
    return mix(colour, (200, 158, 140), 0.7 * bowl)


def paint_arm(attrs, seed):
    s, a, below, w, kind, _ = (attrs[..., i] for i in range(6))
    share = np.abs(a) / np.maximum(w, 1e-6)  # 0 along the ridge
    free = step(0.15, 0.9, s)  # near the crown an arm is not yet set off from it
    outer = step(1.0, 3.0, s)
    colour = skin(s, a, seed, free * (0.12 * step(0.6, 0.1, share) - 0.12 * step(0.6, 1.2, share)))
    colour = mix(colour, colour * np.array((0.94, 0.86, 0.79)), 0.55 * outer)
    # the blotches of an arm stand in a row on either side of its ridge
    random = np.random.default_rng(seed)
    places, radii, at = [], [], 0.05
    while at < 3.3:
        width = np.interp(at, *HALF_WIDTH)
        for side in (1, -1):
            places.append((at + (0.55 + 0.35 * random.random()) * 0.17 * (side > 0), side * width * (0.46 + 0.22 * random.random())))
            radii.append(width * (0.14 + 0.24 * random.random() ** 1.5))
        at += 0.15 + 0.13 * random.random()
    dark = blotches(s, a, places, radii, seed + 3)
    colour = mix(colour, BLOTCH, 0.86 * dark * (1 - 0.65 * step(2.0, 3.2, s)))
    # lower edge: the suckers seen from the side, a row of pale knobs, and above them the blue line
    knob, gap = np.zeros(s.shape), 0.50 * w
    for place, r in sucker_places():
        knob = np.maximum(knob, step(1.08, 0.86, np.hypot((s - place) / r, below / np.maximum(gap, 1e-6))))
    low = step(1.12, 0.95, below / np.maximum(gap, 1e-6)) * step(0.35, 0.6, s)
    colour = mix(colour, (124, 80, 62), 0.85 * low)
    colour = mix(colour, (228, 200, 176), 0.92 * low * knob)
    line = (np.abs((below - gap) * DENSITY - 0.9) < 0.62) * step(0.95, 1.2, s) * step(3.9, 3.5, s)
    colour = mix(colour, BLUE, 0.72 * line)
    return np.where((kind > 0.5)[..., None], underside(s, a, seed), colour)


def paint_web(attrs):
    s, e = attrs[..., 0], attrs[..., 1]
    y = e * WEB_SIZE / DENSITY
    colour = skin(s, y, 71, -0.24)
    colour = mix(colour, (104, 64, 58), 0.45 * step(0.15, 0.8, s))
    places = scatter(1.0, 1.1, 0.15, 5)
    colour = mix(colour, BLOTCH, 0.8 * blotches(y, s, places, [0.045] * len(places), 9))
    # the free edge, through the outer corners of the sheet
    edge = np.interp(s, WEB_AT[1:], WEB_REACH[1:]) * WEB_SIZE / DENSITY
    distance = (edge - y) * 0.75 * DENSITY
    return mix(colour, BLUE, 0.75 * (distance < 1.35) * (s > WEB_AT[1]))


def paint_mantle(attrs):
    v, arc, back = (attrs[..., i] for i in range(3))
    colour = skin(arc, v, 83, 0.05 * step(0.2, 0.9, back))
    places = scatter(3.0, 1.5, 0.24, 12)
    sizes = 0.028 + 0.058 * np.random.default_rng(3).random(len(places))
    dark = blotches(arc, v, places, sizes, 19) * step(-0.62, -0.30, back)
    colour = mix(colour, BLOTCH, 0.88 * dark)
    pale = mix(skin(arc, v, 83, 0.30), (222, 200, 164), 0.6)
    colour = mix(colour, pale, step(-0.35, -0.80, back))
    return mix(colour, (226, 200, 160), 0.6 * step(0.05, 0.015, v) * step(0.7, 0.3, back))


def paint_head(attrs):
    v, arc, x, y, z_ = (attrs[..., i] for i in range(5))
    colour = skin(arc, v, 97, 0.0)
    places = [(a, b) for a, b in scatter(3.0, 1.5, 0.19, 27) if a > 0.09]
    sizes = 0.026 + 0.046 * np.random.default_rng(6).random(len(places))
    centre = eye_frame()[0]
    around_eye = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z_ - centre[2]) ** 2)
    colour = mix(colour, BLOTCH, 0.86 * blotches(arc, v, places, sizes, 29) * step(0.20, 0.26, around_eye))
    return mix(colour, colour * 1.08 + 6, 0.5 * step(0.2, 0.05, arc) * step(0.3, 0.6, v))


def paint_lid(attrs):
    turn, v, up = (attrs[..., i] for i in range(3))
    colour = skin(turn * 0.9, v * 0.17, 111, 0.04 + 0.10 * up)
    return mix(colour, (112, 62, 44), 0.75 * step(0.24, 0.08, v))


def paint_eye(attrs):
    """Golden iris with a narrow dark slit that falls a little towards the front."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, -0.1, 0.8], [(240, 178, 56), (255, 208, 78), (222, 146, 48)])
    colour = mix(colour, (150, 86, 34), 0.6 * step(0.66, 0.84, radius))
    slit = (np.abs(b + 0.05 + 0.14 * a) < 0.17) & (np.abs(a) < 0.66)
    colour = np.where(slit[..., None], (20, 14, 14), colour)
    colour = np.where(((np.abs(a - 0.27) < 0.10) & (np.abs(b - 0.42) < 0.10))[..., None], (252, 240, 200), colour)
    return np.where((radius > 0.88)[..., None], (84, 44, 32), colour)


def paint_siphon(attrs):
    v, turn = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0.0, 0.6, 1.0], [(168, 112, 76), (206, 142, 84), (226, 176, 116)])
    return colour * (1 + 0.18 * (noise(v * 5, turn * 9, 5) - 0.5))[..., None]


PAINTERS = {"arm_0": lambda m: paint_arm(m, 41), "arm_1": lambda m: paint_arm(m, 53), "web": paint_web, "mantle": paint_mantle,
            "head": paint_head, "lid": paint_lid, "siphon": paint_siphon, "eye": paint_eye}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = PATCH["dark"]
    colour[y:y + 8, x:x + 11], alpha[y:y + 8, x:x + 11] = (66, 36, 30), True
    x, y = PATCH["gill"]  # pale skin at the edge, dusk further in
    colour[y:y + 9, x:x + 11] = ramp(np.arange(9.0), [1, 4, 7], [(222, 206, 184), (168, 134, 112), (92, 58, 48)])[:, None]
    alpha[y:y + 9, x:x + 11] = True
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
# `write` makes from them what each bone does relative to its parent.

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
        self.turn = -1 if ARMS[name][2] < 0 else 1  # 1 if its end rolls up clockwise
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

    # Sitting: only the mantle breathes, and the ends of the arms curl and uncurl, each at its own time.
    idle = animkit.Clip(5.6, 28)
    breathe(idle, 2, 0.05)
    idle.rotate("mantle", lambda phase: (1.2 * sine(phase, 2, 60), 1.5 * sine(phase, 1), 0))
    for name, arm in arms.items():
        wave = lambda phase, late, l=lag[name]: sine(phase, 1, l + late)
        arm.move(idle, lambda phase, w=wave, t=arm.turn: (0, 2 * t * w(phase, 0), 6 * t * w(phase, 40), 16 * t * w(phase, 90)),
                 lambda phase, w=wave: (0, 0, 1 + w(phase, 30), 4 + 4 * w(phase, 120)))
    clips["idle"] = idle

    # Crawling, arms first. Each arm in turn is lifted a little, reaches ahead, takes hold and pulls; those behind
    # push by stretching while the body moves on.
    swim = animkit.Clip(2.0, 24)
    order = {"arm_1": 0.0, "arm_5": 0.5, "arm_2": 0.62, "arm_6": 0.12, "arm_3": 0.25, "arm_7": 0.75, "arm_4": 0.87, "arm_8": 0.37}
    lean = lambda phase: about_x(-2 + 1.5 * sine(phase, 2))
    swim.rotate("body", lambda phase: angles(lean(phase)))
    swim.track("body", "position", lambda phase: (0.025 * sine(phase, 1), 0.02 + 0.02 * sine(phase, 2, 70), -0.03 * sine(phase, 2, 160)))
    swim.rotate("mantle", lambda phase: (2.0 * sine(phase, 2, 110), 4.0 * sine(phase, 1, 60), 2.0 * sine(phase, 1, 90)))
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
            swing = -10 * aside * now
            # an arm that points along the way reaches farther by straightening its bends
            bend = arm.turn * ahead * (1 - now) / 2 if ahead > 0 else -arm.turn * ahead * (1 + now) / 2
            return swing - 10 * bend, swing + 20 * bend, swing + 34 * bend, swing + 34 * bend + 14 * arm.turn * late

        def rises(phase, begin=order[name], rear=ahead < -0.5):
            lift, late = stride(phase, begin)[1], stride(phase, begin + 0.06)[1]
            lift *= 0.4 if rear else 1
            return 7 * lift, 4 * lift, 2 * late - 4 * lift, 3 + 7 * late
        arm.move(swim, turns, rises, lean)
    clips["swim"] = swim

    # Fleeing: jetting away mantle first, which is ahead after half a turn of the root. The body is raised until its
    # crown looks along the line of movement, the arms trail in one bundle with their backs outwards.
    dart = animkit.Clip(1.0, 16)
    raised, level = about_x(58), about_x(-4)
    dart.hold("body", "rotation", angles(raised))
    beat = lambda phase, late=0: max(0.0, sine(phase, 2, late)) ** 0.7 - 0.5  # pressed together or filled
    dart.rotate("mantle", lambda phase: angles(raised.T @ level))
    dart.hold("mantle", "position", (0, -0.05, -0.06))
    dart.track("mantle", "scale", lambda phase: (0.92 - 0.12 * beat(phase), 0.92 - 0.12 * beat(phase), 1.06 + 0.04 * beat(phase)))
    dart.track("siphon", "scale", lambda phase: [1.05 + 0.2 * beat(phase)] * 3)
    funnel = Arm.frame((0, -0.25, -1), (0, 1, 0)) @ Arm.frame(SIPHON[-1][0] - SIPHON[0][0], (0, 1, 0)).T  # it blows past the arms
    dart.hold("siphon", "rotation", angles(raised.T @ funnel))
    dart.hold("siphon", "position", (-0.11, -0.06, -0.02))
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
            slopes = (0.02 - spread, -0.10 - spread, -0.12 + spread, -0.08 + spread)
            return [(np.array([0, 0, -1]) + slope * out + k * wag, out) for k, slope in enumerate(slopes)]
        arm.point(dart, directions, lambda phase: raised)
        shift = raised.T @ (0.17 * out + (0, 0, 0.10))  # a little over the edge of the crown, which would stand out
        dart.hold(name, "position", (-shift[0], shift[1], shift[2]))
    dart.hold("root", "rotation", (0, 180, 0))
    dart.hold("root", "scale", (0.97, 0.97, 1.06))
    dart.hold("root", "position", DART_SHIFT)
    clips["dart"] = dart

    # Out of the water there is nothing to carry it: it lies there flat, the mantle sagged to the ground, and its
    # arms creep about.
    flop = animkit.Clip(4.0, 32)
    flop.hold("root", "scale", (1.08, 0.62, 1.08))
    flop.track("body", "position", lambda phase: (0.02 * sine(phase, 1), 0, 0.02 * sine(phase, 1, 90)))
    flop.track("mantle", "scale", lambda phase: (1.12 + 0.03 * sine(phase, 2), 0.82 + 0.05 * sine(phase, 2), 1.02))
    flop.rotate("mantle", lambda phase: (-12 + 1.5 * sine(phase, 2, 60), 5 + 2 * sine(phase, 1), 0))
    for name, arm in arms.items():
        wave = lambda phase, late, l=lag[name]: sine(phase, 1, l + late)
        arm.move(flop, lambda phase, w=wave: (4 * w(phase, 0), 9 * w(phase, 50), 16 * w(phase, 100), 28 * w(phase, 150)),
                 lambda phase, w=wave: (0, 1 + w(phase, 0), 3 + 3 * w(phase, 60), 7 + 7 * w(phase, 120)))
    clips["flop"] = flop
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    octopus = build()
    print(f"{len(octopus.faces())} faces, {octopus.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", octopus.json(bounds=(1, 0.6, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(octopus) if args.layout else paint(octopus)))
    check_layout(octopus)
