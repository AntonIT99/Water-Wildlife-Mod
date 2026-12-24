"""European flounder (Platichthys flesus): model, texture and animations.

    python tools/species/european_flounder.py            writes the three asset files
    python tools/species/european_flounder.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the tip of the lower
jaw to the edge of the tail fin. In the tables below the fish is 6.4 long; `resize` brings the finished
model to its real size. `d` counts from the tip of the jaw.

It lies on its left side as most flounders do (about a third lie on the other), so its right side is the upper
one here: the dorsal fin lies at -X and belly, pelvic fins and anal fin at +X.

The outline is measured on a photo of the eyed side: body without fins 44 % of the total length broad, 62 % with
them, both fins highest behind the middle and there almost angular, tail stalk 8.5 %, tail fin nearly straight.
The head is more pointed than a plaice's, the mouth smaller, and there is no row of bony knobs behind the eyes.
Instead the skin is rough: prickly knobs stand along the bases of both long fins and along the lateral line.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import mix, noise, ramp, step

NAME = "european_flounder"
WIDTH, HEIGHT = 512, 256
DENSITY = 60        # texels on the upper side, per unit of the tables: a texel is about 0.8 mm of fish
UNDER_DENSITY = 29  # the plain white side needs fewer
EYE_DENSITY = 66
LENGTH = 6.4        # in the tables
SCALE = 0.75        # from those to units of the game


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Outline, seen from above: (d, x). The dorsal edge has negative x, the belly's positive.

DORSAL_EDGE = [(0.26, -0.24), (0.42, -0.37), (0.70, -0.47), (0.96, -0.65), (1.20, -0.80), (1.50, -0.99), (1.80, -1.15), (2.05, -1.245), (2.42, -1.31), (2.78, -1.31),
               (3.15, -1.245), (3.51, -1.12), (3.88, -0.94), (4.24, -0.70), (4.60, -0.44), (4.82, -0.31), (5.00, -0.28), (5.40, -0.30)]
VENTRAL_EDGE = [(0.45, 0.50), (0.62, 0.655), (0.85, 0.81), (1.03, 0.96), (1.25, 1.15), (1.47, 1.30), (1.70, 1.41), (2.05, 1.49), (2.42, 1.52), (2.78, 1.505),
                (3.15, 1.41), (3.51, 1.24), (3.88, 1.00), (4.24, 0.725), (4.60, 0.44), (4.82, 0.31), (5.00, 0.27), (5.40, 0.295)]
# The line of the tips of the rays: it rises evenly to a blunt corner behind the middle and falls off as straight.
DORSAL_TIPS = [(0.48, -0.47), (0.60, -0.60), (0.80, -0.74), (1.02, -0.90), (1.24, -1.07), (1.46, -1.25), (1.70, -1.43), (1.96, -1.58), (2.25, -1.72), (2.54, -1.85),
               (2.80, -1.90), (3.05, -1.86), (3.28, -1.73), (3.50, -1.53), (3.75, -1.31), (4.02, -1.09), (4.30, -0.87), (4.60, -0.62), (4.86, -0.39)]
VENTRAL_TIPS = [(1.95, 1.58), (2.08, 1.71), (2.30, 1.85), (2.60, 1.98), (2.90, 2.04), (3.18, 2.02), (3.40, 1.92), (3.62, 1.70), (3.84, 1.47), (4.08, 1.22), (4.32, 0.99),
                (4.56, 0.72), (4.76, 0.49), (4.86, 0.38)]
DORSAL_RAYS, ANAL_RAYS = 58, 42


def along(table, d):
    table = np.asarray(table, float)
    return np.interp(d, table[:, 0], table[:, 1])


# Heights above the ground: ridge over the backbone, edge where the fins stand, underside.
RIDGE = [(1.5, 0.545), (2.0, 0.570), (2.6, 0.580), (3.2, 0.540), (3.8, 0.465), (4.3, 0.385), (4.85, 0.305), (5.32, 0.240), (6.4, 0.2)]
EDGE = [(0.2, 0.120), (0.8, 0.095), (2.0, 0.100), (4.0, 0.100), (4.85, 0.115), (5.32, 0.140), (6.4, 0.14)]
UNDER = [(0.2, 0.055), (0.7, 0.035), (1.4, 0.025), (2.1, 0.012), (2.5, 0.0), (3.5, 0.0), (4.3, 0.020), (4.85, 0.045), (5.32, 0.080), (6.4, 0.1)]

# Upper side: seven lines from the dorsal edge over the ridge to the ventral edge.
ACROSS = (-1.0, -0.78, -0.44, 0.0, 0.44, 0.78, 1.0)
DOME = (0.0, 0.52, 0.86, 1.0, 0.87, 0.55, 0.0)
JOINTS = (2.40, 3.78, 4.85, 5.32)   # body | rear | tail | caudal fin; the last ones end the trunk

# The head, line by line: d, x, y. Ring 0 runs along the upper lip and round the corner of the mouth, for the jaws
# meet in a slanting cleft; the two pairs of rings behind the eyes are the edges of cheek and gill cover.
HEAD = [
    [(0.260, -0.240, 0.120), (0.090, -0.130, 0.205), (0.115, -0.050, 0.250), (0.175, 0.030, 0.262), (0.245, 0.115, 0.245), (0.315, 0.225, 0.210), (0.450, 0.500, 0.095)],
    [(0.420, -0.370, 0.110), (0.370, -0.290, 0.265), (0.370, -0.150, 0.345), (0.405, 0.020, 0.352), (0.460, 0.190, 0.318), (0.530, 0.400, 0.240), (0.620, 0.655, 0.090)],
    [(0.700, -0.470, 0.100), (0.700, -0.375, 0.310), (0.700, -0.180, 0.420), (0.720, 0.040, 0.440), (0.760, 0.270, 0.402), (0.800, 0.545, 0.298), (0.850, 0.810, 0.085)],
    [(0.960, -0.650, 0.095), (0.980, -0.500, 0.360), (1.040, -0.240, 0.488), (1.110, 0.040, 0.512), (1.085, 0.340, 0.472), (0.985, 0.645, 0.345), (0.935, 0.880, 0.085)],
    [(0.965, -0.653, 0.095), (0.990, -0.503, 0.350), (1.055, -0.240, 0.470), (1.128, 0.040, 0.490), (1.103, 0.342, 0.448), (1.000, 0.650, 0.320), (0.940, 0.884, 0.085)],
    [(1.200, -0.800, 0.095), (1.290, -0.630, 0.390), (1.380, -0.320, 0.525), (1.440, 0.030, 0.565), (1.385, 0.390, 0.525), (1.250, 0.735, 0.385), (1.070, 0.995, 0.085)],
    [(1.205, -0.803, 0.095), (1.296, -0.632, 0.375), (1.392, -0.320, 0.488), (1.456, 0.030, 0.510), (1.401, 0.394, 0.462), (1.264, 0.742, 0.322), (1.075, 0.999, 0.085)],
]
CHEEK, CHEEK_FOOT, GILL, GILL_FOOT = 3, 4, 5, 6
LINES = 7
UNDER_LINES = (0, 1, 3, 5, 6)       # the underside has five lines, on the edge the same as above


def trunk(ds):
    ds = np.broadcast_to(np.asarray(ds, float), (LINES,))
    edge = np.where(np.array(ACROSS) < 0, -along(DORSAL_EDGE, ds), along(VENTRAL_EDGE, ds))
    low, high = along(EDGE, ds), along(RIDGE, ds)
    return np.stack([ds, edge * ACROSS, low + (high - low) * DOME], axis=1)


def upper_rings():
    """Rings of points (d, x, y) over the upper side, head first."""
    end = trunk(JOINTS[3])  # the flesh of the tail ends in a rounded edge on the middle of the fin
    end[:, 0] += (0.07, 0.13, 0.19, 0.21, 0.19, 0.13, 0.07)
    end[:, 1] *= 1.05
    end[:, 2] = 0.142
    return [*(np.array(ring, float) for ring in HEAD), trunk([1.74, 1.80, 1.89, 1.94, 1.87, 1.74, 1.60]), trunk(JOINTS[0]), trunk(2.87), trunk(3.32),
            trunk(JOINTS[1]), trunk(4.30), trunk(JOINTS[2]), trunk(JOINTS[3]), end]


def under_ring(ring, i):
    """The underside below a ring: five points, nearly flat, the edges shared with the upper side."""
    points = []
    for line in UNDER_LINES:
        d, x, y = ring[line]
        if line not in (0, 6):
            if i > 0:
                d = np.interp(x, [ring[0][1], ring[6][1]], [ring[0][0], ring[6][0]]) * 0.6 + d * 0.4
            else:  # reaching under the lower jaw, so that nobody looks through between the lips
                d, x = (d - 0.005, x + 0.030) if line == 1 else (d - 0.045, x + 0.040)
            y = along(UNDER, d) + (0.0 if line == 3 else 0.012)
        points.append((d, x, y))
    return np.array(points)


# The rings where the skin of a bone begins.
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 8, 11, 13

# The lower jaw: sections from its tip to its joint. Points: inner edge of the lip, its roll, below the lip, lower edge, floor.
JAW = [
    [(0.055, -0.130, 0.186), (0.012, -0.085, 0.206), (0.000, -0.045, 0.150), (0.012, -0.020, 0.088), (0.060, -0.095, 0.074)],
    [(0.125, 0.010, 0.236), (0.090, 0.055, 0.238), (0.068, 0.125, 0.170), (0.090, 0.148, 0.070), (0.150, 0.045, 0.052)],
    [(0.225, 0.110, 0.234), (0.205, 0.165, 0.232), (0.175, 0.275, 0.160), (0.200, 0.295, 0.062), (0.250, 0.145, 0.045)],
    [(0.430, 0.220, 0.190), (0.430, 0.320, 0.195), (0.455, 0.500, 0.118), (0.500, 0.515, 0.056), (0.500, 0.300, 0.042)],
]
JAW_PIVOT = np.array([0.22, 0.14, z(0.400)])

# The eyes: broad, low domes, like two flat buttons on the head. The right one looks up and a little towards the belly, the left
# one, which has wandered over, up and towards the back. `spread`: how far the dome runs out to the front, back, inner and outer side.
EYES = [dict(centre=(0.485, 0.140), look=(0.56, 0.80, -0.20), spread=(0.14, 0.25, 0.15, 0.21)), dict(centre=(0.500, -0.165), look=(-0.56, 0.80, -0.20), spread=(0.16, 0.25, 0.14, 0.17))]
EYE_RISE = 0.150                    # from the skin of the head to the top of the eye
IRIS_RADIUS = 0.088
EYE_REACH = (0.095, 0.230, 0.350)   # how far from the pupil the three rings lie on the texture, in units
EYE_SIZE = int(np.ceil(EYE_REACH[2] * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. "top" is the whole upper side with its fringe and tail fin.
LAYOUT = {"top": (2, 2), "under": (391, 4), "eye": (1, 1), "jaw": (2, 195), "lip": (2, 238), "pectoral_right": (330, 2), "pectoral_left": (330, 206), "pelvic_right": (2, 172),
          "pelvic_left": (350, 48)}
TOP_X = -1.955   # the x at the upper border of "top"


def top_uv(d, x):
    return np.stack([LAYOUT["top"][0] + np.asarray(d) * DENSITY, LAYOUT["top"][1] + (np.asarray(x) - TOP_X) * DENSITY], axis=-1)


def under_uv(d, x):
    """The white side lies turned by 90 degrees beside the other."""
    return np.stack([LAYOUT["under"][0] + (np.asarray(x) + 1.99) * UNDER_DENSITY, LAYOUT["under"][1] + np.asarray(d) * UNDER_DENSITY], axis=-1)


def evenly(contour, count):
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fringe(side):
    """Rays of the dorsal (-1) or anal fin (1) as (base, tip) pairs of (d, x)."""
    if side < 0:
        tips, start, end, edge, count = DORSAL_TIPS, 0.50, 4.80, DORSAL_EDGE, DORSAL_RAYS
    else:
        tips, start, end, edge, count = VENTRAL_TIPS, 1.80, 4.80, VENTRAL_EDGE, ANAL_RAYS
    base = evenly([(d, along(edge, d)) for d in np.linspace(start, end, 60)], count)
    return np.stack([base, evenly(tips, count)], axis=1)


def caudal_rays():
    """The tail fin: its end is almost straight."""
    half = evenly([(6.40, 0.0), (6.396, 0.15), (6.385, 0.28), (6.362, 0.39), (6.325, 0.46), (6.270, 0.495)], 9)
    tips = [(d, -h) for d, h in half[:0:-1]] + [(d, h) for d, h in half]
    return np.array([((5.33, 0.27 * s), (d, x)) for s, (d, x) in zip(np.linspace(-1, 1, 17), tips)])


def paired_fins():
    """Fins that stand off the body, in planes of their own: p along the fin, q across it."""
    share = np.linspace(0, 1, 11)
    tips = evenly([(0.60, -0.17), (0.69, -0.10), (0.70, 0.02), (0.65, 0.15), (0.54, 0.26), (0.40, 0.31)], 11)
    pectoral = [((0.0, q), tuple(t)) for q, t in zip(np.interp(share, [0, 1], [-0.075, 0.075]), tips)]
    tips = evenly([(0.40, -0.13), (0.47, -0.04), (0.46, 0.06), (0.38, 0.15)], 6)
    pelvic = [((0.0, q), tuple(t)) for q, t in zip(np.linspace(-0.05, 0.05, 6), tips)]
    return {"pectoral": Fin(pectoral, [0, 3, 7, 10], embed=0.05), "pelvic": Fin(pelvic, [0, 2, 5], embed=0.06)}


# How the paired fins stand: origin, direction of the rays, direction across, density of the texture.
PAIRED = {
    "pectoral_right": ("pectoral", (0.235, 0.510, z(1.490)), (-0.26, 0.25, 0.94), (0.965, 0.0, 0.264), DENSITY),
    "pectoral_left": ("pectoral", (0.200, 0.006, z(1.480)), (-0.20, -0.003, 0.98), (0.98, 0.0, 0.20), UNDER_DENSITY),
    "pelvic_right": ("pelvic", (1.075, 0.115, z(1.230)), (0.56, 0.09, 0.80), (0.80, 0.05, -0.56), DENSITY),
    "pelvic_left": ("pelvic", (1.020, 0.050, z(1.190)), (0.72, -0.05, 0.66), (0.66, 0.0, -0.72), UNDER_DENSITY),
}


UNDER_GAP = 0.016


def fin_height(d, share):
    """The fringe slopes down from the edge of the body and ripples along its own edge."""
    ripple = 0.066 + 0.026 * np.sin(2 * np.pi * d / 0.93)
    return along(EDGE, d) * (1 - share) + ripple * share


def add_sheet(mesh, corners, far, below=None):
    """A piece of the fringe or the tail fin. Close beneath it lies a second one, for its lower side is pale; from afar there is only the first.
    `below` holds the corners of the lower one where they differ."""
    (d0, x0, _), (d1, x1, _), (d2, x2, _), _ = corners
    turn = lambda points: [points[i] for i in (0, 3, 2, 1)]  # both sheets are folded along the same diagonal, or they would cross
    faces_up = (d1 - d0) * (x2 - x0) - (x1 - x0) * (d2 - d0) > 0
    below = below or corners
    above, below = (corners, turn(below)) if faces_up else (turn(corners), below)
    mesh.add([place(p) for p in above], [top_uv(d, x) for d, x, _ in above], island="fringe", mirrored=far)
    if not far:
        mesh.add([place(p) - (0, UNDER_GAP, 0) for p in below], [under_uv(d, x) for d, x, _ in below], island="under_fringe")


def add_fringe(model, side, far=False):
    """The fin's sheet, cut at the joints of the body so that each stretch moves with the bone beside it. It shows the
    texels right above it, so neighbours may overlap and nothing shows when they come apart."""
    rays = fringe(side)
    name = "dorsal_fin" if side < 0 else "anal_fin"
    tips = DORSAL_TIPS if side < 0 else VENTRAL_TIPS
    bases = rays[:, 0, 0]
    limits = [(1, bases[0], JOINTS[0]), (2, JOINTS[0], JOINTS[1]), (3, JOINTS[1], bases[-1])]
    pieces = {1: 5 if side < 0 else 3, 2: 4, 3: 2} if not far else {1: 3 if side < 0 else 2, 2: 2, 3: 1}
    for number, start, end in limits:
        mesh = Mesh() if far else model.mesh(f"{name}_{number}")
        overlap = 0.09
        at = np.linspace(start - overlap * (number > 1), end + overlap * (number < 3), pieces[number] + 1)
        columns = np.interp(at, bases, np.arange(len(bases)))
        near, next_ = np.floor(columns).astype(int), np.minimum(np.floor(columns).astype(int) + 1, len(rays) - 1)
        picked = rays[near] * (1 - (columns - near))[:, None, None] + rays[next_] * (columns - near)[:, None, None]
        way = picked[:, 1] - picked[:, 0]
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        inner, outer = picked[:, 0] - (0, side * 0.10), picked[:, 1] + 0.03 * way
        if number == 1:
            inner[0] -= (0.05, 0)
            outer[0] -= (0.05, 0) if side < 0 else (0.10, -0.12)
        if number == 3:
            outer[-1] += (0.05, 0)
        # push the outer edge out until no tip between two columns lies beyond it
        contour = evenly(tips, 200)
        for _ in range(6):
            for a in range(len(outer) - 1):
                edge = unit(outer[a + 1] - outer[a])
                out = np.array([-edge[1], edge[0]])
                out *= np.sign(out @ (outer[a] - inner[a]))
                rel = contour - outer[a]
                beside = (rel @ edge > 0) & (rel @ edge < np.linalg.norm(outer[a + 1] - outer[a]))
                over = (rel[beside] @ out).max(initial=-1) + 0.025
                if over > 0:
                    outer[a] += over * out
                    outer[a + 1] += over * out
        middle = inner * 0.45 + outer * 0.55
        tilt = lambda b: (outer[max(b, 1)][1] - outer[max(b, 1) - 1][1]) / (outer[max(b, 1)][0] - outer[max(b, 1) - 1][0])
        rows = [(inner, 0.0), (outer, 1.0)] if far or number == 3 else [(inner, 0.0), (middle, 0.62), (outer, 1.0)]
        for (first, s1), (second, s2) in zip(rows, rows[1:]):
            for a in range(len(at) - 1):
                corners = [(first[a], s1), (first[a + 1], s1), (second[a + 1], s2), (second[a], s2)]
                # The pale lower sheets hardly overlap: one stretch beating higher than the next would show them from above.
                back = lambda b: (b == 0 and number > 1) * 0.75 * overlap - (b == len(at) - 1 and number < 3) * 0.75 * overlap
                below = [(d + back(b), x + back(b) * tilt(b), fin_height(d, s)) for ((d, x), s), b in zip(corners, (a, a + 1, a + 1, a))]
                add_sheet(mesh, [(d, x, fin_height(d, s)) for (d, x), s in corners], far, below)
        if far:
            model.far[f"{name}_{number}"] = mesh


def add_caudal(mesh, far=False):
    ds = (5.24, 6.44) if far else (5.24, 5.95, 6.44)
    height = {5.24: 0.142, 5.95: 0.115, 6.44: 0.075}
    lines = [-1.0, 0.0, 1.0] if far else [-1.0, -0.5, 0.0, 0.5, 1.0]
    half = lambda d: np.interp(d, [5.24, 6.10, 6.44], [0.29, 0.52, 0.53])
    for a, b in zip(ds, ds[1:]):
        for s, t in zip(lines, lines[1:]):
            corners = [(a, s), (b, s), (b, t), (a, t)]
            places = [(d, half(d) * q) for d, q in corners]
            add_sheet(mesh, [(d, x, height[d]) for d, x in places], far)


def place(point):
    d, x, y = point
    return np.array([x, y, z(d)])


def head_shift(i, k):
    """The belly side of the head falls off steeply. There is no fin beside it, so its texture is unrolled outwards."""
    return {0: 0.07, 1: 0.07, 2: 0.08, 3: 0.07, 4: 0.07, 5: 0.0}.get(i, 0.0) if k == 6 else 0.0


def add_eye(mesh, eye, first, upper, far=False):
    """A low dome whose sides run out into the skin of the head; the iris is a flat plate, tilted towards the glance."""
    look = unit(eye["look"])
    level = unit(np.cross(look, [0, 1, 0]))         # level across the glance
    level = level if level[2] > 0 else -level       # backwards on both, so that the texture mirrors
    rise = np.cross(look, level)
    rise = rise if rise[1] > 0 else -rise
    outer = np.sign(look[0])
    corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2
    count = 4 if far else 8
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    radius = IRIS_RADIUS * (1.12 if far else 1.0)
    d, x = eye["centre"]
    front, back, inwards, outwards = eye["spread"]
    centre = np.array([x + 0.025 * outer, skin_height(upper, d, x) + EYE_RISE - IRIS_RADIUS * np.cos(np.radians(22.5)) * rise[1], z(d)])
    iris = [centre + radius * (np.cos(a) * level + np.sin(a) * rise) for a in angles]
    foot = []
    for a in angles:
        behind, inside = np.cos(a), np.sin(a)
        at = d + behind * (back if behind > 0 else front), x - outer * inside * (inwards if inside > 0 else outwards)
        foot.append(place((*at, skin_height(upper, *at) - (0.030 if far else 0.008))))
    # halfway out the dome still has most of its height
    shoulder = [a * (0.48, 0.70, 0.48) + b * (0.52, 0.30, 0.52) for a, b in zip(iris, foot)]
    rings = []
    for points, reach in zip((iris, shoulder, foot), EYE_REACH):
        rings.append([(p, corner + EYE_DENSITY * reach * np.array([np.cos(a), -np.sin(a)]), (reach * np.cos(a), reach * np.sin(a))) for p, a in zip(points, angles)])
    inside = centre - (0, 0.25, 0)
    faces = [[rings[0][j] for j in quad] for quad in (((0, 1, 2, 3),) if far else ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)))]
    for near, wide in zip(rings, rings[1:]):
        faces += [[wide[j], wide[(j + 1) % count], near[(j + 1) % count], near[j]] for j in range(count)]
    for face in faces:
        mesh.add([p for p, _, _ in face], [uv for _, uv, _ in face], inside=inside, island="eye", attrs=[a for _, _, a in face], mirrored=not first or far)


def jaw_uv():
    """The jaw unrolled: along it one way, round it the other."""
    sections = np.array(JAW)
    middle = sections.mean(axis=1)
    way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])
    arc = np.concatenate([np.zeros((4, 1)), np.cumsum(np.linalg.norm(np.diff(sections, axis=1), axis=2), axis=1)], axis=1)
    return np.stack([np.repeat(way[:, None], 5, axis=1), arc], axis=2) * 66 + LAYOUT["jaw"] + 1


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    upper = upper_rings()
    under = [under_ring(ring, i) for i, ring in enumerate(upper)]
    under[-1][:, 2] = 0.138
    axis = lambda d: (0.0, 0.62 * float(along(RIDGE, d)), z(d))
    model.bone("root", None, (0, 0.25, 0))
    body = model.bone("body", "root", (0, 0.25, z(1.90)))
    rear = model.bone("rear", "body", axis(JOINTS[0]))
    tail = model.bone("tail", "rear", axis(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", axis(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    for name, table in (("dorsal_fin", DORSAL_EDGE), ("anal_fin", VENTRAL_EDGE)):
        for number, parent, d in ((1, "body", 1.7 if table is DORSAL_EDGE else 2.0), (2, "rear", 3.1), (3, "tail", 4.2)):
            model.bone(f"{name}_{number}", parent, (along(table, d), along(EDGE, d), z(d)))
    for name, (_, origin, *_) in PAIRED.items():
        model.bone(name, "body", origin)

    bone_of = lambda i: body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal

    def top_quad(mesh, corners, borrowed=False, shown=None):
        """Quad over (ring, line) corners of the upper side; `shown` moves its points without moving its texels."""
        points = [place(upper[i][k]) for i, k in corners] if shown is None else shown
        uvs = [top_uv(upper[i][k][0], upper[i][k][1] + head_shift(i, k)) for i, k in corners]
        attrs = [(*upper[i][k], k, i) for i, k in corners]
        if corners[0][0] in (CHEEK, GILL):  # the edge of a plate is too narrow for texels of its own: it shows the shadow behind it
            uvs, borrowed = [uv + (2.2, 0) for uv in uvs], True
        mesh.add(points, uvs, outward=(0, 1, 0.05), island="top", attrs=attrs, mirrored=borrowed)

    def under_quad(mesh, corners, borrowed=False, shown=None):
        points = [place(under[i][k]) for i, k in corners] if shown is None else shown
        mesh.add(points, [under_uv(*under[i][k][:2]) for i, k in corners], outward=(0, -1, 0), island="under", attrs=[(*under[i][k], k, i) for i, k in corners], mirrored=borrowed)

    for i in range(len(upper) - 1):
        for k in range(LINES - 1):
            top_quad(bone_of(i), [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)])
    solid = [i for i in range(len(upper)) if i not in (CHEEK_FOOT, GILL_FOOT)]
    for i, j in zip(solid, solid[1:]):
        for k in range(len(UNDER_LINES) - 1):
            under_quad(bone_of(i), [(i, k), (j, k), (j, k + 1), (i, k + 1)])

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        centre = np.array(axis(JOINTS[{FIRST_REAR: 0, FIRST_TAIL: 1, FIRST_CAUDAL: 2}[index]]))
        reach = np.array([0, 0, 0.17])
        for lines, rings, quad, count in ((LINES, upper, top_quad, 6), (5, under, under_quad, 4)):
            sunk = [(place(p) - centre) * (0.94, 0.86, 1) + centre - reach for p in rings[index]]
            for end in (0, -1):  # the edges stay as low as they are, or they would show through the slope in front
                sunk[end][1] = place(rings[index][end])[1]
            for k in range(count):
                quad(mesh, [(index, k), (index, k), (index, k + 1), (index, k + 1)], True,
                     [sunk[k], place(rings[index][k]), place(rings[index][k + 1]), sunk[k + 1]])

    # The front of the head: a rolled upper lip and below it the way into the mouth.
    lip = upper[0]
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(lip[:, :2], axis=0).T))])
    roll = lip + np.array([(-0.018, -0.018, -0.02), (-0.045, -0.010, -0.045), (-0.030, 0.028, -0.050), (-0.022, 0.026, -0.055), (-0.014, 0.018, -0.055), (0, 0, -0.045), (0, 0, -0.01)])
    foot = np.array([(d, x, 0.060) for d, x, _ in lip])
    foot[1:6, :2] += (-0.045, 0.040)
    foot[1] = lip[1] * (1, 1, 0) + (-0.005, 0.030, 0.075)
    foot[[0, 6]] = lip[[0, 6]]
    corner = np.array(LAYOUT["lip"]) + 1
    lip_uv = lambda k, v: corner + (way[k] * 66, v)
    for k in range(LINES - 1):
        body.add([place(lip[k]), place(lip[k + 1]), place(roll[k + 1]), place(roll[k])], [lip_uv(k, 0), lip_uv(k + 1, 0), lip_uv(k + 1, 6), lip_uv(k, 6)],
                 outward=(0.3, 0.6, -1), island="lip", attrs=[(k, 0.0), (k + 1, 0.0), (k + 1, 1.0), (k, 1.0)])
        body.add([place(roll[k]), place(roll[k + 1]), place(foot[k + 1]), place(foot[k])], [lip_uv(k, 6), lip_uv(k + 1, 6), lip_uv(k + 1, 15), lip_uv(k, 15)],
                 outward=(0.3, -0.2, -1), island="lip", attrs=[(k, 1.0), (k + 1, 1.0), (k + 1, 2.0), (k, 2.0)])

    # Lower jaw.
    sections, uvs = np.array(JAW), jaw_uv()
    for i in range(3):
        for k in range(4):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            jaw.add([place(sections[c]) for c in corners], [uvs[c] for c in corners], inside=place(sections[i:i + 2].mean(axis=(0, 1)) + (0.03, -0.02, 0)), island="jaw", attrs=[(c[0], c[1]) for c in corners])
    # Its tip reaches across to the upper lip, so that no dark gap stays open there.
    tip = (0, 1, 3, 4)
    jaw.add([place(sections[0, k]) for k in tip], [uvs[0, k] + (0.0 if k in (1, 3) else 1.5, 0) for k in tip], outward=(0, 0, -1), island="jaw", attrs=[(0, k) for k in tip], mirrored=True)

    for index, eye in enumerate(EYES):
        add_eye(body, eye, index == 0, upper)
    parts = paired_fins()
    for name, (kind, origin, p_axis, q_axis, density) in PAIRED.items():
        parts[kind].add_to(model.mesh(name), origin, unit(p_axis), unit(q_axis), density, LAYOUT[name], name, outward=(0, 1, 0) if name.endswith("right") else (0, -1, 0))
    for side in (-1, 1):
        add_fringe(model, side)
    add_caudal(caudal)
    add_far(model, upper, under)
    resize(model)
    return model, parts


def resize(model):
    """From the size in the tables to real size."""
    for bone in model.bones.values():
        bone.pivot = tuple(SCALE * c for c in bone.pivot)
    for mesh in [bone.mesh for bone in model.bones.values()] + list(model.far.values()):
        for face in mesh.faces:
            face.points = [tuple(SCALE * c for c in point) for point in face.points]


def skin_height(upper, d, x):
    """Height of the upper side at a place."""
    for i in range(len(upper) - 1):
        for k in range(LINES - 1):
            quad = np.array([upper[i][k], upper[i + 1][k], upper[i + 1][k + 1], upper[i][k + 1]])
            for tri in (quad[[0, 1, 2]], quad[[0, 2, 3]]):
                matrix = np.array([tri[:, 0], tri[:, 1], np.ones(3)])
                if abs(np.linalg.det(matrix)) > 1e-9:
                    weights = np.linalg.solve(matrix, [d, x, 1])
                    if weights.min() > -1e-6:
                        return float(weights @ tri[:, 2])
    raise ValueError((d, x))


def add_far(model, upper, under):
    """The version seen from afar: the same outline, dome and texels with fewer rings and lines."""
    lines, rings = range(LINES), [0, 2, 5, 7, FIRST_REAR, 9, 10, FIRST_TAIL, FIRST_CAUDAL, 15]
    names = {0: "body", 2: "body", 5: "body", 7: "body", FIRST_REAR: "rear", 9: "rear", 10: "rear", FIRST_TAIL: "tail", FIRST_CAUDAL: "caudal_fin"}
    for name in ("body", "rear", "tail", "caudal_fin", "jaw", "pectoral_left", "pelvic_left"):
        model.far[name] = Mesh()
    for i, j in zip(rings, rings[1:]):
        mesh = model.far[names[i]]
        for k, m in zip(lines, lines[1:]):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            mesh.add([place(upper[r][c]) for r, c in corners], [top_uv(upper[r][c][0], upper[r][c][1] + head_shift(r, c)) for r, c in corners], outward=(0, 1, 0), island="top", mirrored=True)
        for k, m in ((0, 1), (1, 2), (2, 3), (3, 4)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            mesh.add([place(under[r][c]) for r, c in corners], [under_uv(*under[r][c][:2]) for r, c in corners], outward=(0, -1, 0), island="under", mirrored=True)
    for eye in EYES:
        add_eye(model.far["body"], eye, False, upper, far=True)
    # the jaws as one wedge
    sections, uvs = np.array(JAW), jaw_uv()
    for k, m in ((0, 2), (2, 4)):
        corners = [(0, k), (3, k), (3, m), (0, m)]
        model.far["jaw"].add([place(sections[c]) for c in corners], [uvs[c] for c in corners], inside=place(sections.mean(axis=(0, 1))), island="jaw", mirrored=True)
    lips = [upper[0][1], upper[0][4], JAW[3][0], JAW[0][0]]
    model.far["jaw"].add([place(p) for p in lips], [uvs[0, 1], uvs[3, 1], uvs[3, 0], uvs[0, 0]], outward=(0, 1, 0), island="jaw", mirrored=True)
    for side in (-1, 1):
        add_fringe(model, side, far=True)
    add_caudal(model.far["caudal_fin"], far=True)


# ---------------------------------------------------------------------------------------------
# Colours. Painters get the place on the animal of every texel: d, x, y, the line across k and the ring i.

BROWN, DEEP, LIGHT = (112, 101, 70), (70, 62, 43), (143, 131, 95)
FLECK, RUST = (186, 176, 138), (150, 98, 52)
# Dark blotches: d, x, radius. Three loose rows on either side, as on the living fish, the largest along the middle ones.
BLOTCHES = [
    (1.66, -0.62, 0.125), (2.16, -0.60, 0.150), (2.72, -0.62, 0.165), (3.26, -0.55, 0.150), (3.80, -0.44, 0.130), (4.34, -0.24, 0.100),
    (1.92, -0.98, 0.095), (2.46, -1.04, 0.115), (3.02, -0.98, 0.110), (3.54, -0.82, 0.095), (2.42, -0.26, 0.095), (3.04, -0.20, 0.100), (3.62, -0.14, 0.085),
    (1.78, 0.74, 0.130), (2.28, 0.68, 0.150), (2.82, 0.72, 0.165), (3.34, 0.62, 0.145), (3.84, 0.46, 0.125), (4.36, 0.24, 0.100),
    (2.08, 1.16, 0.100), (2.58, 1.20, 0.115), (3.10, 1.10, 0.105), (3.58, 0.92, 0.090), (2.10, 0.24, 0.090), (2.62, 0.28, 0.100), (3.18, 0.24, 0.095), (4.78, 0.02, 0.120),
    (1.18, -0.44, 0.070), (0.86, 0.38, 0.065), (1.22, 0.30, 0.080), (0.94, 0.04, 0.060),
]
# Pale flecks between them, and a few dirty orange spots, much duller than those of a plaice.
FLECKS = [
    (1.92, -0.76, 0.042), (2.44, -0.80, 0.050), (3.00, -0.76, 0.050), (3.54, -0.58, 0.044), (4.08, -0.36, 0.040), (2.16, -0.32, 0.038), (2.74, -0.36, 0.046), (3.34, -0.30, 0.042), (3.98, -0.12, 0.038),
    (2.20, -1.10, 0.038), (2.76, -1.12, 0.042), (3.28, -0.98, 0.038), (1.52, -0.80, 0.036), (1.94, 0.46, 0.042), (2.54, 0.92, 0.050), (2.44, 0.48, 0.046), (3.08, 0.88, 0.048), (3.00, 0.48, 0.044),
    (3.58, 0.40, 0.044), (4.10, 0.34, 0.040), (3.36, 0.90, 0.036), (2.02, 0.94, 0.044), (2.84, 1.26, 0.040), (2.32, 1.30, 0.036), (1.58, 0.98, 0.038), (2.88, 0.12, 0.034), (4.56, -0.14, 0.034), (4.54, 0.16, 0.034),
    (1.20, -0.20, 0.030), (1.02, 0.58, 0.032), (0.90, -0.24, 0.028),
]
SPOTS = [(2.06, -0.86, 0.050), (2.90, -0.86, 0.052), (3.68, -0.68, 0.046), (2.64, 0.98, 0.050), (3.46, 0.78, 0.048), (2.26, 0.94, 0.040), (4.10, 0.10, 0.042), (1.50, 0.62, 0.042)]
LATERAL = [(1.30, -0.235), (1.60, -0.255), (1.85, -0.235), (2.08, -0.165), (2.35, -0.075), (2.70, -0.030), (3.20, -0.010), (5.45, 0.0)]


def scatter(d, x, table, ragged, soft, seed):
    """How strongly a place belongs to one of the spots of a table, 0..1; `ragged` frays their edges, as a share of the radius."""
    warp = lambda s: 0.16 * ragged * (noise(d * 7, x * 7, s) - 0.5)
    d, x = d + warp(seed + 40), x + warp(seed + 41)
    fray = ragged * (0.6 * noise(d * 13, x * 13, seed) + 0.4 * noise(d * 27, x * 27, seed + 1) - 0.5) * 2
    strength = np.zeros(np.shape(d))
    for a, b, r in table:
        strength = np.maximum(strength, step(1.0 + soft, 1.0 - soft, np.hypot(d - a, x - b) / r + fray))
    return strength


def ground(d, x):
    """Olive brown in soft clouds, a fine grain of small rough scales, and the pattern of the hiding fish: dark
    frayed blotches in rows, pale flecks between them."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    cloud = 0.6 * noise(d * 2.1, x * 2.1, 1) + 0.4 * noise(d * 5.0, x * 5.0, 2)
    colour = ramp(cloud, [0.15, 0.42, 0.60, 0.88], [(92, 82, 56), (106, 96, 66), (119, 108, 76), LIGHT])
    grain = noise(xs / 1.7, ys / 1.7, 5)
    colour = mix(colour, DEEP, 0.30 * step(0.62, 0.85, grain))
    colour = mix(colour, FLECK, 0.20 * step(0.36, 0.14, grain))
    # small dark clouds that tie the blotches together
    colour = mix(colour, DEEP, 0.34 * step(0.60, 0.74, noise(d * 6.5 + 3, x * 6.5, 3)))
    colour = mix(colour, (66, 57, 39), 0.60 * scatter(d, x, BLOTCHES, 0.95, 0.30, 11))
    colour = mix(colour, (50, 43, 30), 0.42 * scatter(d, x, [(a, b, 0.55 * r) for a, b, r in BLOTCHES], 1.0, 0.3, 13))
    colour = mix(colour, RUST, 0.42 * scatter(d, x, SPOTS, 0.7, 0.3, 15))
    return mix(colour, FLECK, 0.56 * scatter(d, x, FLECKS, 0.85, 0.30, 17))


def prickles(colour, d, x):
    """The rough lines: a row of small pale knobs, each with its shadow, on the foot of every ray, and a looser band
    along the lateral line that is broadest where that bends over the pectoral fin."""
    for side in (-1, 1):
        feet = fringe(side)[:, 0] - (0, side * 0.055)
        for number, (a, b) in enumerate(feet[1:-1]):
            luck = paintkit.cell_random(number, side, 24)
            shown = (0.36 + 0.34 * luck) * step(0.55, 1.10, a)
            # flat on the texture, because the skin falls off steeply there
            off = lambda shift: np.hypot(d - a - shift, (x - b - 0.014 * (luck - 0.5)) * 1.7)
            colour = mix(colour, (62, 54, 37), 0.55 * shown * step(0.036, 0.024, off(0.020)))
            colour = mix(colour, (184, 172, 132), shown * step(0.026, 0.012, off(0.0)))
    for number, a in enumerate(np.arange(1.52, 5.20, 0.074)):
        b = along(LATERAL, a)
        for row in (-1, 1):
            luck = paintkit.cell_random(number, row, 21)
            if luck < (0.45 if a > 2.5 else 0.20):
                continue
            reach = 0.050 + (0.060 if a < 2.5 else 0.030) * paintkit.cell_random(number, row, 22)
            off = np.hypot(d - a - 0.05 * luck - 0.018 * row, x - b - row * reach)
            colour = mix(colour, (180, 168, 128), 0.40 * step(0.024, 0.012, off))
    return colour


def line(d, x, points, half, soft=0.014):
    return step(half + soft, half, paintkit.polyline_distance(d, x, points)[0])


def paint_top(mask, attrs):
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    colour = ground(d, x)
    # Form: the light from above flattens every slope, so it is painted. Brightest along the ridge, dark towards the edge.
    colour *= np.interp(k, [0.0, 0.45, 0.97, 1.03, 1.97, 2.03, 3.0, 3.97, 4.03, 4.97, 5.03, 5.6, 6.0], [0.76, 0.84, 0.89, 0.95, 0.99, 1.05, 1.12, 1.04, 0.97, 0.92, 0.87, 0.82, 0.76])[..., None]
    # the muscles on either side of the backbone, a hint of their segments
    trunk_part = step(1.7, 2.1, d) * step(5.2, 4.6, d)
    segment = np.sin(2 * np.pi * (d + 0.30 * np.abs(x)) / 0.175)
    colour *= (1 + 0.030 * segment * trunk_part)[..., None]
    # lateral line
    away = np.abs(x - along(LATERAL, d))
    on_line = (d > 1.46) * (d < 5.40)
    colour = mix(colour, (64, 56, 38), 0.34 * on_line * step(0.050, 0.022, away))
    colour = mix(colour, (172, 160, 122), 0.55 * on_line * (away < 0.010) * (np.sin(2 * np.pi * d / 0.10) > -0.55))
    colour = prickles(colour, d, x)

    # Head: the plates of cheek and gill cover with a pale rim and a shadow behind them.
    side = step(0.3, 1.1, k) * step(6.0, 5.4, k)
    for edge, foot, dark in ((CHEEK, CHEEK_FOOT, 0.30), (GILL, GILL_FOOT, 0.52)):
        colour = mix(colour, (166, 154, 116), 0.42 * side * step(edge - 0.16, edge - 0.05, ring) * (ring <= edge))
        depth = 0.18 if edge == GILL else 0.12
        colour = mix(colour, (44, 38, 25), dark * side * (ring > edge + 0.01) * step(foot + depth, foot, ring))
    # a pale, bare rim under the gill cover on the belly side
    colour = mix(colour, (190, 178, 146), 0.45 * step(5.45, 5.85, k) * step(1.2, 2.2, ring) * step(GILL_FOOT + 0.3, GILL - 0.1, ring))
    # rough skin instead of a bony ridge: loose prickles behind the eyes
    rough = (d > 0.68) & (d < 1.34) & (np.abs(x + 0.13 + 0.12 * (d - 0.7)) < 0.075)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = mix(colour, (172, 160, 122), 0.34 * rough * (paintkit.cell_random(xs // 2, ys // 2, 23) > 0.72))
    # dark skin round and between the eyes, nostrils in front of them
    for eye in EYES:
        colour = mix(colour, (60, 52, 35), 0.34 * step(0.330, 0.200, np.hypot(d - eye["centre"][0], x - eye["centre"][1])))
    for a, b in ((0.215, -0.030), (0.215, -0.150)):
        colour = mix(colour, (36, 30, 21), 0.75 * (np.hypot(d - a, x - b) < 0.021))
    # towards the mouth the skin turns to the flesh colour of the lips
    snout = step(0.55, 0.05, ring)
    colour = mix(colour, (142, 118, 88), 0.55 * snout * step(5.6, 4.6, k))
    # groove behind the jaws
    colour = mix(colour, (52, 43, 29), 0.45 * line(d, x, [(0.31, 0.13), (0.40, 0.27), (0.50, 0.46)], 0.014, 0.018))
    # fleshy base of the pectoral fin
    colour = mix(colour, (138, 125, 90), 0.55 * step(0.12, 0.05, np.hypot((d - 1.52) * 0.8, x - 0.230)))
    return colour


# Where the long fins are blotched: position along the fin 0..1, half width in shares of it.
BARS = {-1: [(0.16, 0.020), (0.29, 0.024), (0.42, 0.026), (0.54, 0.026), (0.66, 0.026), (0.78, 0.022), (0.89, 0.018)], 1: [(0.13, 0.030), (0.30, 0.034), (0.47, 0.036), (0.64, 0.034), (0.80, 0.030)]}


def paint_fringe(side, d, x):
    """Paler than the body: a tan membrane, light rays with a dark line beside each, vague dark blotches that keep between
    the rays, and a breath of orange in some of them. Opaque, though the living fin lets light through."""
    m = paintkit.FinMap(d, x, fringe(side))
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(112, 100, 70), (138, 125, 90), (150, 137, 101), (170, 158, 122)])
    number = np.round(m.position * (m.count - 1))
    between = np.floor(m.position * (m.count - 1))
    ray = m.ray < 0.0135
    colour = mix(colour, (90, 79, 54), 0.40 * (~ray) * (m.across < 0.45))
    colour = mix(colour, (178, 165, 126), 0.34 * ray)
    luck = paintkit.cell_random(between, 0 * between, 31)
    for index, (at, half) in enumerate(BARS[side]):
        near = step(1.25, 0.75, np.abs(m.position - at) / half)
        within = step(0.02, 0.16, m.along - 0.16 * luck) * step(0.96, 0.78, m.along + 0.18 * luck)
        colour = mix(colour, (72, 62, 42), 0.62 * near * within * np.where(ray, 0.55, 1.0))
        if index % 2:
            colour = mix(colour, RUST, 0.45 * step(0.9, 0.4, np.abs(m.position - at) / half) * step(0.40, 0.50, m.along) * step(0.80, 0.70, m.along))
    colour *= (1 - 0.24 * step(0.10, 0.0, m.along) + 0.08 * (paintkit.cell_random(number, 0 * number, 33) - 0.5))[..., None]
    # the rays reach a little beyond the membrane; those at both ends are laid back
    return colour, m.inside & (m.along <= 1 - 0.085 * np.sin(np.pi * m.across))


def paint_tail(d, x):
    m = paintkit.FinMap(d, x, caudal_rays())
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(108, 97, 67), (132, 119, 85), (140, 127, 92), (128, 116, 83)])
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0085) & (m.along > 0.48)
    ray = m.ray < 0.0125
    colour = mix(colour, (92, 81, 55), 0.34 * (~ray) * (m.across < 0.5))
    # dark dashes that make two broken bars across the fin
    luck = noise(m.position * 9, 0 * m.position, 36)
    for at, half in ((0.34, 0.10), (0.72, 0.11)):
        bar = step(1.3, 0.7, np.abs(m.along - at - 0.12 * (luck - 0.5)) / half) * step(0.28, 0.50, noise(m.position * 7 + 40 * at, 0 * m.position, 37))
        colour = mix(colour, (72, 62, 42), 0.52 * bar)
    colour = mix(colour, (176, 162, 122), 0.36 * ray + 0.20 * (twig & ~ray))
    colour = mix(colour, (172, 160, 124), 0.40 * step(0.95, 1.0, m.along))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_under(attrs):
    """Matt white, a little warm; pink at the head, the slit of the gills, the organs shining through faintly."""
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    colour = np.broadcast_to(np.array((240, 237, 229), float), d.shape + (3,)).copy()
    colour = mix(colour, (226, 224, 218), 0.55 * step(0.45, 0.75, noise(d * 1.8, x * 2.2, 41)))
    colour = mix(colour, (246, 224, 212), 0.40 * step(1.5, 0.5, d))
    segment = np.sin(2 * np.pi * (d + 0.32 * np.abs(x)) / 0.20)
    colour *= (1 + 0.012 * segment * step(1.7, 2.2, d))[..., None]
    colour = mix(colour, (204, 202, 196), 0.55 * (np.abs(x - along(LATERAL, d)) < 0.017) * (d > 1.6))
    colour = mix(colour, (216, 212, 212), 0.50 * step(1.0, 0.4, np.hypot((d - 1.62) / 0.40, (x - 0.78) / 0.36)))
    gill = [(1.10, -0.46), (1.28, -0.20), (1.36, 0.10), (1.28, 0.46), (1.10, 0.76), (0.94, 0.86)]
    colour = mix(colour, (172, 148, 138), 0.75 * line(d, x, gill, 0.012, 0.022))
    colour = mix(colour, (202, 182, 170), 0.45 * line(d, x, [(0.72, -0.26), (0.95, -0.08), (1.02, 0.18), (0.90, 0.44), (0.66, 0.54)], 0.008, 0.020))
    # the brown of the upper side reaches round the edge
    return mix(colour, (142, 131, 98), 0.50 * np.maximum(step(0.12, 0.0, k), step(3.88, 4.0, k)) + 0.35 * step(0.9, 0.5, d) * np.maximum(step(0.9, 0.0, k), step(3.1, 4.0, k)))


def paint_under_fins(d, x):
    """The fringe and the tail from below: whitish, with faint rays. Cut a little short, so that no white rim shows from above."""
    result = []
    for side in (-1, 1, 0):
        m = paintkit.FinMap(d, x, fringe(side) if side else caudal_rays())
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(232, 226, 214), (222, 212, 194), (204, 188, 162)])
        colour = mix(colour, (176, 158, 130), 0.30 * step(0.60, 0.40, noise(m.position * m.count * 0.55, m.along * 1.2, 45 + side)))
        result.append((colour, m.inside & (m.along <= (0.84 if side else 0.93)) & (np.abs(m.position - 0.5) < (0.5 if side else 0.46)) & ((side < 1) | (d > 1.84 + 0.14 * (x - 1.42))), d > 5.30 if side == 0 else (np.sign(x) == side) & (d < 5.2)))
    return result


def paint_eye(attrs):
    """A black pupil, a thin ring of gold, and round it the knob of speckled skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [0.09, 0.14, 0.24, 0.35], [(142, 131, 94), (128, 116, 81), (114, 103, 71), (98, 88, 60)])
    colour = mix(colour, (66, 58, 39), 0.50 * (noise(a * 34, b * 34, 51) > 0.68) * (r < 0.24))
    colour = mix(colour, (164, 154, 118), 0.40 * step(0.10, 0.22, b) * step(0.30, 0.22, r))
    colour = np.where((r < 0.104)[..., None], (84, 72, 42), colour)
    oval = np.hypot(a / 1.10, b)
    colour = np.where((oval < 0.091)[..., None], (214, 184, 96), colour)
    colour = np.where((oval < 0.068)[..., None], (12, 14, 24), colour)
    return np.where((np.maximum(np.abs(a + 0.026), np.abs(b - 0.030)) < 0.0125)[..., None], (214, 226, 240), colour)


def paint_lip(attrs):
    """Flesh-coloured roll; below it, behind the jaw, the dark of the mouth."""
    k, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0.0, 0.35, 0.9, 1.25, 1.6, 2.0], [(124, 109, 77), (158, 134, 101), (154, 126, 96), (106, 70, 56), (66, 34, 32), (58, 30, 28)])
    outer = np.maximum(step(1.9, 1.3, k), step(4.7, 5.3, k))  # beside the mouth there is skin
    return mix(colour, ramp(v, [0.0, 1.0, 2.0], [(106, 95, 66), (118, 106, 75), (108, 97, 67)]), outer)


def paint_jaw(attrs):
    """Pale roll of the lip, brown chin with a few specks, white below."""
    i, k = attrs[..., 0], attrs[..., 1]
    colour = ramp(k, [0.0, 0.25, 0.8, 1.2, 1.5, 2.0, 2.7, 3.1, 4.0], [(112, 80, 62), (180, 154, 120), (172, 144, 111), (126, 108, 77), (112, 100, 69), (124, 112, 79), (160, 147, 113), (226, 212, 192), (238, 230, 218)])
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = mix(colour, (109, 98, 68), step(1.7, 2.6, i) * step(3.2, 2.6, k))  # behind the corner of the mouth there is only skin
    return mix(colour, DEEP, 0.35 * (noise(xs / 2.2, ys / 2.2, 61) > 0.64) * step(1.3, 1.6, k) * step(2.9, 2.5, k))


def paint_paired(name, p, q, fin):
    m = paintkit.FinMap(p, q, fin.rays)
    ray = m.ray < (0.0125 if name.endswith("right") else 0.015)
    if name.endswith("left"):
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(244, 238, 228), (236, 228, 214), (246, 242, 234)])
        colour = mix(colour, (196, 182, 164), 0.55 * ray)
    else:
        stops = [(138, 125, 90), (112, 100, 69), (92, 81, 55), (132, 120, 88)] if name.startswith("pectoral") else [(108, 97, 67), (124, 112, 80), (142, 129, 95), (184, 172, 138)]
        colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], stops)
        colour = mix(colour, (60, 52, 35), 0.34 * ~ray * step(0.20, 0.55, m.along))
        colour = mix(colour, (164, 151, 112), 0.42 * ray * step(0.10, 0.50, m.along))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d = (xs + 0.5 - LAYOUT["top"][0]) / DENSITY
    x = (ys + 0.5 - LAYOUT["top"][1]) / DENSITY + TOP_X
    # Body first, its colours spread a little; the fins fill what is left beside it.
    for name, painter in (("top", paint_top), ("under", lambda mask, attrs: paint_under(attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("lip", lambda mask, attrs: paint_lip(attrs)),
                          ("eye", lambda mask, attrs: paint_eye(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    body = ~paintkit.grow(~paintkit.grow(alpha, 1), 1)  # with the narrow strips under the edges of the plates
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    ud, ux = (ys + 0.5 - LAYOUT["under"][1]) / UNDER_DENSITY, (xs + 0.5 - LAYOUT["under"][0]) / UNDER_DENSITY - 1.99
    painted = [("fringe", *paint_fringe(side, d, x), (np.sign(x) == side) & (d < 5.2)) for side in (-1, 1)] + [("fringe", *paint_tail(d, x), d > 5.30)]
    painted[1] = ("fringe", painted[1][1], painted[1][2] & (d > 1.79 + 0.14 * (x - 1.42)), painted[1][3])  # nothing before the first ray
    painted += [("under_fringe", *layer) for layer in paint_under_fins(ud, ux)]
    for island, fin_colour, inside, where in painted:
        sheet = paintkit.coverage([face for face in faces if face.island == island], WIDTH, HEIGHT) > 0
        place_for = sheet & where & ~body
        shown = place_for & inside
        colour[shown], alpha[shown] = fin_colour[shown], True
        alpha[place_for & ~inside] = False
    for name in PAIRED:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, inside = paint_paired(name, attrs[..., 0], attrs[..., 1], parts[PAIRED[name][0]])
        colour[mask], alpha[mask] = fin_colour[mask], inside[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Positive X rotation lifts what lies behind the pivot.

def pitch_wave(clip, chain, cycles):
    """The body waves up and down: (bone, amplitude, lag), as animkit.yaw_wave does sideways."""
    for bone, amplitude, lag in chain:
        clip.rotate(bone, lambda phase, a=amplitude, l=lag: (a * animkit.sine(phase, cycles, l), 0, 0))


def flap(clip, amplitude, cycles, lag, step_lag):
    """The fringe follows the wave: its stretches beat up and down one after the other, both sides together."""
    for number in (1, 2, 3):
        for name, sign in (("dorsal_fin", -1), ("anal_fin", 1)):
            clip.rotate(f"{name}_{number}", lambda phase, s=sign, l=lag + step_lag * (number - 1): (0, 0, s * amplitude * animkit.sine(phase, cycles, l)))


def animations():
    clips = {}

    # Lying on the bottom: the jaw and one stretch of the fringe after the other stir, the pectoral lifts a little.
    idle = animkit.Clip(3.6, 36)
    breath = lambda phase, lag=0: max(0.0, animkit.sine(phase, 1, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (0, 4.0 * breath(phase), 0))
    idle.rotate("pectoral_right", lambda phase: (3.0 * breath(phase, 40), 0, 0))
    for number in (1, 2, 3):
        idle.rotate(f"dorsal_fin_{number}", lambda phase, l=60 * number: (0, 0, -3.0 * breath(phase, 60 + l)))
        idle.rotate(f"anal_fin_{number}", lambda phase, l=60 * number: (0, 0, 3.0 * breath(phase, 100 + l)))
    clips["idle"] = idle

    # Gliding over the ground: three waves in two seconds.
    swim = animkit.Clip(2.0, 48)
    pitch_wave(swim, [("body", 3.6, 0), ("rear", 8.0, 65), ("tail", 11.0, 130), ("caudal_fin", 13.0, 195)], 3)
    flap(swim, 4.5, 3, 120, 55)
    swim.track("root", "position", lambda phase: (0, SCALE * (0.25 + 0.10 * animkit.sine(phase, 3, 200)), 0))
    swim.rotate("pectoral_right", lambda phase: (-4 + 3 * animkit.sine(phase, 3, 60), 0, 0))
    clips["swim"] = swim

    # Fleeing: five and a half waves a second, twice as wide.
    dart = animkit.Clip(0.182, 12)
    pitch_wave(dart, [("body", 6.0, 0), ("rear", 13.0, 65), ("tail", 17.0, 130), ("caudal_fin", 19.0, 195)], 1)
    flap(dart, 6.0, 1, 120, 55)
    dart.track("root", "position", lambda phase: (0, SCALE * (0.60 + 0.14 * animkit.sine(phase, 1, 200)), 0))
    dart.hold("pectoral_right", "rotation", (-9, 0, 0))
    dart.hold("pelvic_right", "rotation", (0, 10, 0))
    dart.hold("pelvic_left", "rotation", (0, 10, 0))
    clips["dart"] = dart

    # Out of the water it stays flat and slaps head and tail up, twice hard, then once weakly.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = max(0.0, np.sin(2 * np.pi * 3 * phase)) ** 0.8
        return beat * (1.0 if phase < 2 / 3 else 0.35)
    flop.rotate("body", lambda phase: (-13 * curl(phase), 0, 0))
    flop.track("root", "position", lambda phase: (0, SCALE * 0.10 * curl(phase), 0))
    for bone, degrees in (("rear", 20), ("tail", 16), ("caudal_fin", 14)):
        flop.rotate(bone, lambda phase, a=degrees: (a * curl(phase), 0, 0))
    for number in (1, 2, 3):
        for name, sign in (("dorsal_fin", -1), ("anal_fin", 1)):
            flop.rotate(f"{name}_{number}", lambda phase, s=sign: (0, 0, s * 6 * curl(phase)))
    flop.rotate("jaw", lambda phase: (0, 5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0))
    flop.rotate("pectoral_right", lambda phase: (10 * curl(phase), 0, 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces}, reverse=True)):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    """The fringe lies on the same sheet as the body and shares its edge; no other parts may touch."""
    faces = model.faces()
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    sheets = {"top", "fringe"}, {"under", "under_fringe"}
    parts = [*sheets, *({name} for name in sorted({face.island for face in faces} - sheets[0] - sheets[1]))]
    count = sum((paintkit.coverage([f for f in faces if f.island in part], WIDTH, HEIGHT) > 0).astype(int) for part in parts)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, at {np.argwhere(count > 1)[:5].tolist()}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
