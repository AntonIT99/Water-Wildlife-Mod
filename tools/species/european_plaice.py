"""European plaice (Pleuronectes platessa): model, texture and animations.

    python tools/species/european_plaice.py            writes the three asset files
    python tools/species/european_plaice.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip.

A plaice lies on its left side, so its right side is the upper one here. Upright and heading for -Z it has
its right side at +X and its back at +Y; laid down on the left, the right side turns up and the back turns
to -X. So the dorsal fin lies at -X and belly, pelvic fins and anal fin at +X. From above, with the head
pointing up, the dorsal fin is on the left: a mirrored one would be a flounder of the other kind.

The outline is measured on a drawing of the eyed side: body without fins 41 % of the total length broad,
60 % with them, head 24 %, tail stalk 7.5 %, dorsal fin from the upper eye to 78 %, anal fin from 25 to 78 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import mix, noise, ramp, step

NAME = "european_plaice"
WIDTH, HEIGHT = 512, 256
DENSITY = 60        # texels per unit of the upper side: a texel is about 1 mm of fish
UNDER_DENSITY = 30  # the plain white side needs fewer
EYE_DENSITY = 66
LENGTH = 6.4


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Outline, seen from above: (d, x). The dorsal edge has negative x, the belly's positive.

DORSAL_EDGE = [(0.20, -0.39), (0.40, -0.60), (0.60, -0.70), (0.96, -0.85), (1.33, -1.04), (1.69, -1.17), (2.05, -1.27), (2.42, -1.31), (2.78, -1.27),
               (3.15, -1.13), (3.51, -0.96), (3.88, -0.75), (4.24, -0.52), (4.60, -0.335), (5.00, -0.235), (5.40, -0.235)]
VENTRAL_EDGE = [(0.46, 0.45), (0.63, 0.63), (0.85, 0.70), (1.03, 0.86), (1.25, 0.95), (1.47, 1.10), (1.70, 1.18), (2.05, 1.27), (2.42, 1.31), (2.78, 1.28),
                (3.15, 1.16), (3.51, 0.98), (3.88, 0.76), (4.24, 0.55), (4.60, 0.385), (5.00, 0.27), (5.40, 0.265)]
# The line of the tips of the rays.
DORSAL_TIPS = [(0.33, -0.60), (0.42, -0.70), (0.52, -0.79), (0.82, -1.05), (1.11, -1.27), (1.40, -1.46), (1.69, -1.63), (2.06, -1.81), (2.40, -1.91), (2.64, -1.93),
               (2.93, -1.88), (3.22, -1.77), (3.51, -1.59), (3.88, -1.33), (4.24, -1.01), (4.61, -0.68), (4.88, -0.46), (5.04, -0.31)]
VENTRAL_TIPS = [(1.57, 1.20), (1.63, 1.36), (1.73, 1.51), (1.91, 1.69), (2.13, 1.82), (2.42, 1.90), (2.71, 1.92), (3.00, 1.85), (3.29, 1.72), (3.59, 1.54), (3.88, 1.32), (4.24, 0.99),
                (4.61, 0.69), (4.83, 0.48), (4.99, 0.34)]
DORSAL_RAYS, ANAL_RAYS = 70, 54


def along(table, d):
    table = np.asarray(table, float)
    return np.interp(d, table[:, 0], table[:, 1])


# Heights above the ground: ridge over the backbone, edge where the fins stand, underside.
RIDGE = [(1.5, 0.520), (2.0, 0.530), (2.6, 0.535), (3.2, 0.495), (3.8, 0.420), (4.3, 0.345), (4.85, 0.270), (5.32, 0.225), (6.4, 0.2)]
EDGE = [(0.2, 0.120), (0.8, 0.095), (2.0, 0.100), (4.0, 0.100), (4.85, 0.115), (5.32, 0.140), (6.4, 0.14)]
UNDER = [(0.2, 0.055), (0.7, 0.035), (1.4, 0.025), (2.1, 0.012), (2.5, 0.0), (3.5, 0.0), (4.3, 0.020), (4.85, 0.045), (5.32, 0.080), (6.4, 0.1)]

# Upper side: seven lines from the dorsal edge over the ridge to the ventral edge.
ACROSS = (-1.0, -0.78, -0.44, 0.0, 0.44, 0.78, 1.0)
DOME = (0.0, 0.52, 0.86, 1.0, 0.87, 0.55, 0.0)
JOINTS = (2.40, 3.78, 4.85, 5.32)   # body | rear | tail | caudal fin; the last ones end the trunk

# The head, line by line: d, x, y. Ring 0 runs along the upper lip and round the corner of the mouth, for the jaws
# meet in a slanting cleft; the two pairs of rings behind the eyes are the edges of cheek and gill cover.
HEAD = [
    [(0.200, -0.390, 0.120), (0.085, -0.250, 0.205), (0.140, -0.155, 0.250), (0.235, -0.065, 0.262), (0.325, 0.030, 0.245), (0.405, 0.150, 0.210), (0.460, 0.440, 0.095)],
    [(0.400, -0.600, 0.110), (0.360, -0.475, 0.275), (0.380, -0.270, 0.345), (0.420, -0.080, 0.345), (0.500, 0.120, 0.310), (0.570, 0.360, 0.235), (0.630, 0.630, 0.090)],
    [(0.700, -0.720, 0.100), (0.700, -0.560, 0.310), (0.700, -0.300, 0.410), (0.720, -0.030, 0.425), (0.760, 0.220, 0.390), (0.800, 0.480, 0.290), (0.850, 0.700, 0.085)],
    [(0.980, -0.860, 0.095), (1.000, -0.640, 0.355), (1.060, -0.320, 0.468), (1.150, 0.000, 0.488), (1.130, 0.290, 0.455), (1.000, 0.560, 0.335), (0.940, 0.780, 0.085)],
    [(0.985, -0.862, 0.095), (1.010, -0.642, 0.345), (1.075, -0.320, 0.450), (1.168, 0.000, 0.466), (1.148, 0.292, 0.430), (1.015, 0.566, 0.310), (0.945, 0.782, 0.085)],
    [(1.200, -0.970, 0.095), (1.320, -0.740, 0.385), (1.440, -0.380, 0.505), (1.540, 0.000, 0.540), (1.470, 0.340, 0.505), (1.290, 0.640, 0.375), (1.080, 0.880, 0.085)],
    [(1.205, -0.972, 0.095), (1.326, -0.742, 0.370), (1.452, -0.380, 0.468), (1.556, 0.000, 0.485), (1.486, 0.344, 0.442), (1.304, 0.648, 0.312), (1.085, 0.882, 0.085)],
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
    return [*(np.array(ring, float) for ring in HEAD), trunk([1.80, 1.86, 1.95, 2.02, 1.95, 1.80, 1.66]), trunk(JOINTS[0]), trunk(2.87), trunk(3.32),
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
    [(0.050, -0.250, 0.186), (0.010, -0.208, 0.206), (0.000, -0.172, 0.150), (0.012, -0.150, 0.088), (0.060, -0.218, 0.074)],
    [(0.140, -0.096, 0.236), (0.112, -0.050, 0.238), (0.088, 0.022, 0.170), (0.112, 0.044, 0.070), (0.170, -0.060, 0.052)],
    [(0.262, 0.026, 0.234), (0.250, 0.080, 0.232), (0.226, 0.196, 0.160), (0.250, 0.214, 0.062), (0.290, 0.060, 0.045)],
    [(0.480, 0.150, 0.190), (0.480, 0.250, 0.195), (0.475, 0.455, 0.120), (0.500, 0.455, 0.056), (0.500, 0.240, 0.042)],
]
JAW_PIVOT = np.array([0.17, 0.14, z(0.440)])

# The eyes: broad, low domes, like two flat buttons on the head. The right one looks up and a little towards the belly, the left
# one, which has wandered over, up and towards the back. `spread`: how far the dome runs out to the front, back, inner and outer side.
EYES = [dict(centre=(0.500, -0.020), look=(0.56, 0.80, -0.20), spread=(0.14, 0.25, 0.17, 0.22)), dict(centre=(0.460, -0.340), look=(-0.56, 0.80, -0.20), spread=(0.18, 0.25, 0.16, 0.22))]
EYE_RISE = 0.150                    # from the skin of the head to the top of the eye
IRIS_RADIUS = 0.088
EYE_REACH = (0.095, 0.230, 0.350)   # how far from the pupil the three rings lie on the texture, in units
EYE_SIZE = int(np.ceil(EYE_REACH[2] * 2 * EYE_DENSITY)) + 2

# Bony knobs in a row behind the eyes.
KNOBS = [(0.690, -0.265, 0.050), (0.850, -0.255, 0.045), (1.020, -0.245, 0.040), (1.260, -0.235, 0.032)]

# Where each part lies on the texture: its top left corner. "top" is the whole upper side with its fringe and tail fin.
LAYOUT = {"top": (2, 2), "under": (393, 4), "eye": (1, 1), "jaw": (2, 195), "lip": (2, 238), "pectoral_right": (330, 2), "pectoral_left": (330, 206), "pelvic_right": (2, 172),
          "pelvic_left": (350, 48)}
TOP_X = -1.96   # the x at the upper border of "top"


def top_uv(d, x):
    return np.stack([LAYOUT["top"][0] + np.asarray(d) * DENSITY, LAYOUT["top"][1] + (np.asarray(x) - TOP_X) * DENSITY], axis=-1)


def under_uv(d, x):
    """The white side lies turned by 90 degrees beside the other."""
    return np.stack([LAYOUT["under"][0] + (np.asarray(x) + 1.97) * UNDER_DENSITY, LAYOUT["under"][1] + np.asarray(d) * UNDER_DENSITY], axis=-1)


def evenly(contour, count):
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fringe(side):
    """Rays of the dorsal (-1) or anal fin (1) as (base, tip) pairs of (d, x)."""
    if side < 0:
        tips, start, end, edge, count = DORSAL_TIPS, 0.40, 4.96, DORSAL_EDGE, DORSAL_RAYS
    else:
        tips, start, end, edge, count = VENTRAL_TIPS, 1.56, 4.92, VENTRAL_EDGE, ANAL_RAYS
    base = evenly([(d, along(edge, d)) for d in np.linspace(start, end, 60)], count)
    return np.stack([base, evenly(tips, count)], axis=1)


def caudal_rays():
    """The tail fin: broad, with a rounded end."""
    half = evenly([(6.40, 0.0), (6.392, 0.14), (6.365, 0.27), (6.315, 0.39), (6.235, 0.485), (6.140, 0.520)], 9)
    tips = [(d, -h) for d, h in half[:0:-1]] + [(d, h) for d, h in half]
    return np.array([((5.33, 0.015 + 0.225 * s), (d, x + 0.015)) for s, (d, x) in zip(np.linspace(-1, 1, 17), tips)])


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
    "pectoral_right": ("pectoral", (0.095, 0.490, z(1.575)), (0.02, 0.17, 0.985), (1.0, -0.05, 0.0), DENSITY),
    "pectoral_left": ("pectoral", (0.095, 0.006, z(1.480)), (0.02, -0.003, 1.0), (1.0, 0.0, 0.0), UNDER_DENSITY),
    "pelvic_right": ("pelvic", (0.900, 0.115, z(1.170)), (0.56, 0.09, 0.80), (0.80, 0.05, -0.56), DENSITY),
    "pelvic_left": ("pelvic", (0.850, 0.050, z(1.130)), (0.72, -0.05, 0.66), (0.66, 0.0, -0.72), UNDER_DENSITY),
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
                # The pale lower sheets do not overlap: one stretch beating higher than the next would show them from above.
                back = lambda b: (b == 0 and number > 1) * overlap - (b == len(at) - 1 and number < 3) * overlap
                below = [(d + back(b), x + back(b) * tilt(b), fin_height(d, s)) for ((d, x), s), b in zip(corners, (a, a + 1, a + 1, a))]
                add_sheet(mesh, [(d, x, fin_height(d, s)) for (d, x), s in corners], far, below)
        if far:
            model.far[f"{name}_{number}"] = mesh


def add_caudal(mesh, far=False):
    ds = (5.24, 6.44) if far else (5.24, 5.95, 6.44)
    height = {5.24: 0.142, 5.95: 0.115, 6.44: 0.075}
    lines = [-1.0, 0.0, 1.0] if far else [-1.0, -0.5, 0.0, 0.5, 1.0]
    half = lambda d: np.interp(d, [5.24, 6.10, 6.44], [0.23, 0.56, 0.56])
    for a, b in zip(ds, ds[1:]):
        for s, t in zip(lines, lines[1:]):
            corners = [(a, s), (b, s), (b, t), (a, t)]
            places = [(d, 0.015 + half(d) * q) for d, q in corners]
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
    centre = np.array([x + 0.025 * outer, knob_height(upper, d, x) + EYE_RISE - IRIS_RADIUS * np.cos(np.radians(22.5)) * rise[1], z(d)])
    iris = [centre + radius * (np.cos(a) * level + np.sin(a) * rise) for a in angles]
    foot = []
    for a in angles:
        behind, inside = np.cos(a), np.sin(a)
        at = d + behind * (back if behind > 0 else front), x - outer * inside * (inwards if inside > 0 else outwards)
        foot.append(place((*at, knob_height(upper, *at) - (0.030 if far else 0.008))))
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
    for d, x, high in KNOBS:
        peak = np.array([d + 0.015, x, high + knob_height(upper, d, x)])
        ring = [(d - 0.055, x), (d, x - 0.055), (d + 0.065, x), (d, x + 0.055)]
        ring = [np.array([a, b, knob_height(upper, a, b) - 0.008]) for a, b in ring]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            body.add([place(p) for p in (a, b, peak)], [top_uv(p[0], p[1]) for p in (a, b, peak)], outward=(0, 1, 0), island="top", mirrored=True)

    parts = paired_fins()
    for name, (kind, origin, p_axis, q_axis, density) in PAIRED.items():
        parts[kind].add_to(model.mesh(name), origin, unit(p_axis), unit(q_axis), density, LAYOUT[name], name, outward=(0, 1, 0) if name.endswith("right") else (0, -1, 0))
    for side in (-1, 1):
        add_fringe(model, side)
    add_caudal(caudal)
    add_far(model, upper, under)
    return model, parts


def knob_height(upper, d, x):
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
    lines, rings = range(LINES), [0, 2, 5, FIRST_REAR, 9, 10, FIRST_TAIL, FIRST_CAUDAL, 15]
    names = {0: "body", 2: "body", 5: "body", FIRST_REAR: "rear", 9: "rear", 10: "rear", FIRST_TAIL: "tail", FIRST_CAUDAL: "caudal_fin"}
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

BROWN, DEEP, LIGHT = (136, 108, 64), (98, 76, 44), (170, 140, 90)
ORANGE, ORANGE_RIM = (204, 98, 40), (170, 82, 36)
# Orange spots: d, x, radius. Scattered without order, on the fringe and the tail as well.
SPOTS = [
    (1.02, 0.20, 0.050), (1.30, -0.47, 0.060), (0.88, -0.52, 0.040), (1.34, 0.24, 0.042), (1.76, -0.78, 0.074), (1.86, -0.30, 0.058), (1.62, 0.62, 0.066),
    (2.08, 0.86, 0.052), (2.26, -0.98, 0.050), (2.30, -0.58, 0.086), (2.44, 0.26, 0.062), (2.34, 0.62, 0.080), (2.62, 1.02, 0.060), (2.74, -0.14, 0.076), (2.82, -0.90, 0.070),
    (2.90, 0.56, 0.056), (3.05, -0.50, 0.056), (3.12, 0.16, 0.050), (3.22, 0.84, 0.078), (3.42, -0.74, 0.050), (3.46, -0.24, 0.082), (3.58, 0.42, 0.070), (3.94, -0.46, 0.066),
    (4.00, 0.10, 0.054), (4.10, 0.46, 0.050), (4.42, -0.16, 0.070), (4.62, 0.16, 0.050), (5.06, 0.02, 0.058),
    (1.20, -1.17, 0.046), (1.74, -1.42, 0.064), (2.32, -1.62, 0.078), (2.94, -1.56, 0.066), (3.46, -1.30, 0.078), (4.04, -0.92, 0.056),
    (2.14, 1.54, 0.068), (2.72, 1.60, 0.078), (3.30, 1.38, 0.060), (3.82, 1.02, 0.068), (4.34, 0.70, 0.048), (5.78, -0.18, 0.056), (5.90, 0.24, 0.048),
]
LATERAL = [(1.02, -0.24), (1.40, -0.235), (1.62, -0.215), (1.85, -0.155), (2.10, -0.070), (2.40, -0.015), (3.00, 0.005), (5.45, 0.015)]


def spots(d, x):
    """Of the orange spots: their strength 0..1 with an edge one texel wide, how near the rim a place is, and the brightness of each."""
    core, rim, shade = np.zeros(np.shape(d)), np.zeros(np.shape(d)), np.ones(np.shape(d))
    ragged = 0.018 * (noise(d * 22, x * 22, 91) - 0.5)
    for index, (a, b, r) in enumerate(SPOTS):
        r *= 0.66 + 0.62 * paintkit.cell_random(index, 3, 94)
        away = np.hypot(d - a, x - b) + ragged
        here = step(r + 0.012, r - 0.008, away)
        core = np.maximum(core, here)
        rim = np.where(here > 0, step(0.45 * r, r, away), rim)
        shade = np.where(here > 0, 0.93 + 0.20 * paintkit.cell_random(index, 5, 95), shade)
    return core, rim, shade


def add_spots(colour, d, x, pale=0.0):
    core, rim, shade = spots(d, x)
    rust = mix(np.broadcast_to(np.array(ORANGE, float), colour.shape), ORANGE_RIM, 0.75 * rim) * shade[..., None]
    rust = mix(rust + 20 * (noise(d * 16, x * 16, 92) - 0.5)[..., None], (214, 150, 96), pale)
    return mix(colour, rust, 0.95 * core)


def ground(d, x):
    """The brown of the upper side: soft clouds, and a fine grain of scales."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    cloud = 0.65 * noise(d * 2.3, x * 2.3, 1) + 0.35 * noise(d * 5.2, x * 5.2, 2)
    colour = ramp(cloud, [0.15, 0.42, 0.60, 0.88], [DEEP, (124, 97, 57), (142, 114, 69), LIGHT])
    # dark specks in a loose net, the pale skin between them
    cell = 4.6
    warp = lambda s: 2.4 * (noise(xs / 7, ys / 7, s) - 0.5)
    a, b = (xs + warp(5)) / cell, (ys + warp(6)) / cell
    a = a + 0.5 * (np.floor(b) % 2)
    off = np.hypot(a - np.floor(a) - 0.5, b - np.floor(b) - 0.5)
    luck = paintkit.cell_random(np.floor(a), np.floor(b), 7)
    colour = mix(colour, DEEP, 0.42 * (off < 0.32) * (0.35 + 0.65 * luck))
    colour = mix(colour, (186, 156, 104), 0.20 * (off > 0.52))
    # a few larger pale and dark blotches, as if sand lay on it
    blotch = noise(d * 3.4 + 9, x * 3.4, 3)
    colour = mix(colour, (178, 150, 102), 0.30 * step(0.66, 0.80, blotch))
    return mix(colour, (88, 68, 40), 0.30 * step(0.34, 0.20, blotch))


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
    on_line = (d > 1.55) * (d < 5.40)
    colour = mix(colour, (84, 64, 38), 0.34 * on_line * step(0.050, 0.022, away))
    colour = mix(colour, (196, 166, 112), 0.62 * on_line * (away < 0.010) * (np.sin(2 * np.pi * d / 0.10) > -0.55))
    colour = add_spots(colour, d, x)

    # Head: the plates of cheek and gill cover with a pale rim and a shadow behind them.
    side = step(0.3, 1.1, k) * step(6.0, 5.4, k)
    for edge, foot, dark in ((CHEEK, CHEEK_FOOT, 0.30), (GILL, GILL_FOOT, 0.52)):
        colour = mix(colour, (196, 164, 112), 0.42 * side * step(edge - 0.16, edge - 0.05, ring) * (ring <= edge))
        depth = 0.18 if edge == GILL else 0.12
        colour = mix(colour, (58, 42, 24), dark * side * (ring > edge + 0.01) * step(foot + depth, foot, ring))
    # a pale, bare rim under the gill cover on the belly side
    colour = mix(colour, (214, 188, 146), 0.55 * step(5.45, 5.85, k) * step(1.2, 2.2, ring) * step(GILL_FOOT + 0.3, GILL - 0.1, ring))
    # the bony ridge behind the eyes
    ridge = line(d, x, [(0.60, -0.265), (1.36, -0.235)], 0.024, 0.030)
    colour = mix(colour, (112, 74, 42), 0.35 * line(d, x, [(0.60, -0.25), (1.36, -0.225)], 0.070, 0.04))
    colour = mix(colour, (172, 138, 88), 0.36 * ridge)
    for a, b, _ in KNOBS:
        colour = mix(colour, (208, 176, 120), 0.50 * step(0.050, 0.020, np.hypot(d - a, x - b)))
    # dark skin round and between the eyes, nostrils in front of them
    for eye in EYES:
        colour = mix(colour, (78, 56, 32), 0.30 * step(0.330, 0.200, np.hypot(d - eye["centre"][0], x - eye["centre"][1])))
    for a, b in ((0.235, -0.185), (0.205, -0.290)):
        colour = mix(colour, (44, 30, 20), 0.80 * (np.hypot(d - a, x - b) < 0.021))
    # towards the mouth the skin turns to the flesh colour of the lips
    snout = step(0.55, 0.05, ring)
    colour = mix(colour, (176, 130, 92), 0.60 * snout * step(5.6, 4.6, k))
    # groove behind the jaws
    colour = mix(colour, (70, 48, 30), 0.45 * line(d, x, [(0.36, -0.01), (0.46, 0.16), (0.55, 0.38)], 0.014, 0.018))
    # fleshy base of the pectoral fin
    colour = mix(colour, (168, 134, 84), 0.55 * step(0.12, 0.05, np.hypot((d - 1.60) * 0.8, x - 0.095)))
    # the flesh of the tail runs out into its fin
    return colour


def paint_fringe(rays, d, x):
    """Brown membrane, a dark line beside every ray, pale tips: opaque, though the living fin lets light through."""
    m = paintkit.FinMap(d, x, rays)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(120, 94, 56), (140, 111, 67), (154, 124, 78), (176, 148, 102)])
    colour = mix(colour, DEEP, 0.28 * step(0.55, 0.80, noise(d * 3.6, x * 3.6, 31)))
    colour = mix(colour, (186, 158, 108), 0.24 * step(0.55, 0.80, noise(d * 3.1 + 7, x * 3.1, 32)))
    number = np.round(m.position * (m.count - 1))
    ray = m.ray < 0.0125
    colour = mix(colour, (94, 72, 42), 0.46 * ray)
    colour = mix(colour, (190, 160, 108), 0.24 * (~ray) * (m.across > 0.4))
    colour *= (1 - 0.24 * step(0.10, 0.0, m.along) + 0.08 * (paintkit.cell_random(number, 0 * number, 33) - 0.5))[..., None]
    colour = add_spots(colour, d, x, 0.22)
    # the rays reach a little beyond the membrane; those at both ends are laid back
    return colour, m.inside & (m.along <= 1 - 0.075 * np.sin(np.pi * m.across))


def paint_tail(d, x):
    m = paintkit.FinMap(d, x, caudal_rays())
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(124, 97, 58), (134, 106, 63), (126, 98, 58), (108, 84, 50)])
    colour = mix(colour, DEEP, 0.30 * step(0.52, 0.76, noise(d * 3.6, x * 3.6, 35)))
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0085) & (m.along > 0.48)
    ray = m.ray < 0.0125
    colour = mix(colour, (170, 138, 88), 0.40 * ray + 0.22 * (twig & ~ray))
    colour = mix(colour, (178, 148, 98), 0.40 * step(0.95, 1.0, m.along))
    colour = add_spots(colour, d, x, 0.22)
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_under(attrs):
    """Pearly white: a cool sheen over the muscles, faint pink at the head, the slit of the gills."""
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    colour = np.broadcast_to(np.array((246, 243, 236), float), d.shape + (3,)).copy()
    colour = mix(colour, (222, 230, 238), 0.55 * step(0.45, 0.75, noise(d * 1.8, x * 2.2, 41)))
    colour = mix(colour, (252, 226, 214), 0.45 * step(1.5, 0.5, d))
    segment = np.sin(2 * np.pi * (d + 0.32 * np.abs(x)) / 0.20)
    colour *= (1 + 0.022 * segment * step(1.7, 2.2, d))[..., None]
    colour = mix(colour, (206, 208, 212), 0.55 * (np.abs(x - along(LATERAL, d)) < 0.014) * (d > 1.6))
    # the belly cavity shines through, just behind the head
    colour = mix(colour, (214, 212, 222), 0.55 * step(1.0, 0.4, np.hypot((d - 1.55) / 0.42, (x - 0.62) / 0.36)))
    gill = [(1.10, -0.55), (1.34, -0.25), (1.42, 0.05), (1.32, 0.38), (1.10, 0.66), (0.92, 0.76)]
    colour = mix(colour, (176, 150, 142), 0.75 * line(d, x, gill, 0.012, 0.022))
    colour = mix(colour, (204, 182, 172), 0.45 * line(d, x, [(0.72, -0.40), (0.98, -0.20), (1.06, 0.08), (0.92, 0.36), (0.66, 0.46)], 0.008, 0.020))
    # the brown of the upper side reaches round the edge
    colour = mix(colour, (170, 146, 108), 0.50 * np.maximum(step(0.12, 0.0, k), step(3.88, 4.0, k)) + 0.35 * step(0.9, 0.5, d) * np.maximum(step(0.9, 0.0, k), step(3.1, 4.0, k)))
    return colour


def paint_under_fins(d, x):
    """The fringe and the tail from below: whitish, with faint rays. Cut a little short, so that no white rim shows from above."""
    result = []
    for side in (-1, 1, 0):
        m = paintkit.FinMap(d, x, fringe(side) if side else caudal_rays())
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(232, 226, 214), (222, 212, 194), (204, 188, 162)])
        colour = mix(colour, (176, 158, 130), 0.30 * step(0.60, 0.40, noise(m.position * m.count * 0.55, m.along * 1.2, 45 + side)))
        result.append((colour, m.inside & (m.along <= (0.84 if side else 0.93)) & (np.abs(m.position - 0.5) < (0.5 if side else 0.46)) & ((side < 1) | (d > 1.60 + 0.14 * (x - 1.13))), d > 5.30 if side == 0 else (np.sign(x) == side) & (d < 5.2)))
    return result


def paint_eye(attrs):
    """A black pupil, a thin ring of gold, and round it the knob of speckled skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [0.09, 0.14, 0.24, 0.35], [(160, 142, 94), (148, 124, 78), (134, 108, 65), (118, 92, 54)])
    colour = mix(colour, (84, 68, 40), 0.50 * (noise(a * 34, b * 34, 51) > 0.68) * (r < 0.24))
    colour = mix(colour, (186, 166, 118), 0.40 * step(0.10, 0.22, b) * step(0.30, 0.22, r))
    colour = np.where((r < 0.104)[..., None], (110, 86, 44), colour)
    oval = np.hypot(a / 1.10, b)
    colour = np.where((oval < 0.091)[..., None], (244, 200, 84), colour)
    colour = np.where((oval < 0.068)[..., None], (12, 14, 24), colour)
    return np.where((np.maximum(np.abs(a + 0.026), np.abs(b - 0.030)) < 0.0125)[..., None], (214, 226, 240), colour)


def paint_lip(attrs):
    """Flesh-coloured roll; below it, behind the jaw, the dark of the mouth."""
    k, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0.0, 0.35, 0.9, 1.25, 1.6, 2.0], [(156, 120, 78), (188, 144, 108), (184, 136, 104), (120, 72, 58), (66, 34, 32), (58, 30, 28)])
    outer = np.maximum(step(1.9, 1.3, k), step(4.7, 5.3, k))  # beside the mouth there is skin
    return mix(colour, ramp(v, [0.0, 1.0, 2.0], [(130, 98, 62), (146, 112, 74), (196, 168, 134)]), outer)


def paint_jaw(attrs):
    """Pale roll of the lip, brown chin with a few specks, white below."""
    i, k = attrs[..., 0], attrs[..., 1]
    colour = ramp(k, [0.0, 0.25, 0.8, 1.2, 1.5, 2.0, 2.7, 3.1, 4.0], [(136, 88, 68), (214, 168, 132), (206, 156, 122), (150, 108, 76), (138, 106, 66), (150, 120, 78), (178, 150, 108), (226, 212, 192), (238, 230, 218)])
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = mix(colour, (134, 105, 63), step(1.7, 2.6, i) * step(3.2, 2.6, k))  # behind the corner of the mouth there is only skin
    return mix(colour, DEEP, 0.35 * (noise(xs / 2.2, ys / 2.2, 61) > 0.64) * step(1.3, 1.6, k) * step(2.9, 2.5, k))


def paint_paired(name, p, q, fin):
    m = paintkit.FinMap(p, q, fin.rays)
    ray = m.ray < (0.0125 if name.endswith("right") else 0.015)
    if name.endswith("left"):
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(244, 238, 228), (236, 228, 214), (246, 242, 234)])
        colour = mix(colour, (196, 182, 164), 0.55 * ray)
    else:
        stops = [(168, 134, 84), (138, 110, 68), (118, 92, 54), (150, 122, 80)] if name.startswith("pectoral") else [(134, 105, 64), (146, 118, 74), (160, 132, 88), (204, 182, 142)]
        colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], stops)
        colour = mix(colour, (82, 62, 36), 0.30 * ~ray * step(0.20, 0.55, m.along))
        colour = mix(colour, (186, 154, 102), 0.42 * ray * step(0.10, 0.50, m.along))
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
    ud, ux = (ys + 0.5 - LAYOUT["under"][1]) / UNDER_DENSITY, (xs + 0.5 - LAYOUT["under"][0]) / UNDER_DENSITY - 1.97
    painted = [("fringe", *paint_fringe(fringe(side), d, x), (np.sign(x) == side) & (d < 5.2)) for side in (-1, 1)] + [("fringe", *paint_tail(d, x), d > 5.30)]
    painted[1] = ("fringe", painted[1][1], painted[1][2] & (d > 1.555 + 0.14 * (x - 1.13)), painted[1][3])  # nothing before the first ray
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
    swim.track("root", "position", lambda phase: (0, 0.25 + 0.10 * animkit.sine(phase, 3, 200), 0))
    swim.rotate("pectoral_right", lambda phase: (-4 + 3 * animkit.sine(phase, 3, 60), 0, 0))
    clips["swim"] = swim

    # Fleeing: five and a half waves a second, twice as wide.
    dart = animkit.Clip(0.182, 12)
    pitch_wave(dart, [("body", 6.0, 0), ("rear", 13.0, 65), ("tail", 17.0, 130), ("caudal_fin", 19.0, 195)], 1)
    flap(dart, 6.0, 1, 120, 55)
    dart.track("root", "position", lambda phase: (0, 0.60 + 0.14 * animkit.sine(phase, 1, 200), 0))
    dart.hold("pectoral_right", "rotation", (-12, 0, 0))
    dart.hold("pelvic_right", "rotation", (0, 10, 0))
    dart.hold("pelvic_left", "rotation", (0, 10, 0))
    clips["dart"] = dart

    # Out of the water it stays flat and slaps head and tail up, twice hard, then once weakly.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = max(0.0, np.sin(2 * np.pi * 3 * phase)) ** 0.8
        return beat * (1.0 if phase < 2 / 3 else 0.35)
    flop.rotate("body", lambda phase: (-13 * curl(phase), 0, 0))
    flop.track("root", "position", lambda phase: (0, 0.10 * curl(phase), 0))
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
