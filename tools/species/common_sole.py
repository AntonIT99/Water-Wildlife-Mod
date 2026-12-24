"""Common sole, or Dover sole (Solea solea): model, texture and animations.

    python tools/species/common_sole.py            writes the three asset files
    python tools/species/common_sole.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the edge
of the tail fin. All measures below are percent of that length: `d` behind the snout, `x` across, `y` above the ground.

A sole lies on its left side, so its right side is the upper one here. Upright and heading for -Z it has its right
side at +X and its back at +Y; laid down on the left, the right side turns up and the back turns to -X. So the
dorsal fin lies at -X and belly, pelvic fins and anal fin at +X.

The outline is the mean of three living fish photographed from above: 37 % of the length broad with the fins, 28 %
without, head 19 %, dorsal fin from the snout and anal fin from behind the pelvic fins, both as far as the base of the tail fin at 87 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_sole"
WIDTH, HEIGHT = 512, 256
LENGTH = 5.6
UNIT = LENGTH / 100
DENSITY = 4.2       # texels per percent of the upper side: a texel is about 0.8 mm of fish
UNDER_DENSITY = 2.1  # the plain white side needs fewer
EYE_DENSITY = 6.0


def place(point):
    d, x, y = point
    return np.array([x, y, d - 50]) * UNIT


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def along(table, d):
    table = np.asarray(table, float)
    return np.interp(d, table[:, 0], table[:, 1])


# ---------------------------------------------------------------------------------------------
# Outline, seen from above: (d, x). The dorsal edge has negative x, the belly's positive.

DORSAL_EDGE = [(2.2, -4.6), (4.2, -6.5), (9.5, -9.6), (15.5, -12.0), (20, -13.3), (25, -14.4), (32, -15.1), (40, -15.2), (52, -14.2), (65, -11.7), (76, -8.3), (86, -5.1), (90, -4.9)]
VENTRAL_EDGE = [(2.4, 3.3), (4.8, 5.0), (10.5, 7.8), (13.2, 9.1), (20, 11.4), (25, 12.2), (32, 12.8), (40, 12.8), (52, 11.9), (65, 9.7), (76, 6.9), (86, 4.7), (90, 4.6)]
# The line of the tips of the rays.
DORSAL_TIPS = [(1.2, -4.9), (3.0, -6.9), (5, -8.8), (10, -12.6), (15, -15.3), (20, -17.3), (25, -18.7), (30, -19.6), (36, -20.0), (42, -20.0), (50, -19.2), (60, -17.4), (70, -14.6),
               (78, -11.7), (84, -8.6), (87, -6.2), (88.3, -4.7)]
ANAL_TIPS = [(17.6, 11.4), (18.6, 13.0), (20.5, 14.4), (24, 15.8), (28, 16.7), (34, 17.3), (42, 17.3), (50, 16.7), (60, 15.0), (70, 12.6), (78, 10.0), (84, 7.4), (87, 5.5), (88.3, 4.3)]
DORSAL_RAYS, ANAL_RAYS = 79, 66

# Heights above the ground: ridge over the backbone, edge where the fins stand, underside.
RIDGE = [(20, 6.45), (32, 6.75), (40, 6.7), (52, 6.2), (65, 5.3), (76, 4.3), (86, 3.2), (90, 2.6)]
EDGE = [(0, 1.5), (10, 1.3), (45, 1.3), (76, 1.5), (86, 1.8), (100, 1.8)]
UNDER = [(0, 0.7), (4, 0.4), (12, 0.2), (24, 0.0), (60, 0.0), (76, 0.4), (86, 1.0), (90, 1.4)]

ACROSS = (-1.0, -0.79, -0.44, 0.0, 0.44, 0.79, 1.0)
DOME = (0.0, 0.55, 0.88, 1.0, 0.88, 0.56, 0.0)
NOSE = [(2.2, -4.6, 1.5), (0.9, -3.4, 1.55), (0.2, -2.0, 1.6), (0.0, -0.6, 1.6), (0.3, 0.9, 1.6), (1.1, 2.2, 1.55), (2.4, 3.3, 1.5)]   # the foremost line of the snout
JOINTS = (40, 65, 86)   # body | rear | tail | caudal fin
LINES = 7
UNDER_LINES = (0, 1, 3, 5, 6)

# The head, line by line: d, x, y. Ring 0 lies just above the evenly rounded edge of the snout, ring 3 the edge of the gill cover, ring 4 its
# foot. Towards the back the gill cover is grown together with the skin, so there is no edge.
HEAD = [
    [(2.2, -4.6, 1.5), (1.4, -3.2, 2.15), (0.8, -1.9, 2.55), (0.6, -0.6, 2.7), (0.9, 0.8, 2.55), (1.6, 2.0, 2.15), (2.4, 3.3, 1.5)],
    [(4.2, -6.5, 1.4), (3.8, -4.7, 3.1), (3.1, -2.8, 3.9), (2.9, -0.7, 4.1), (3.2, 1.3, 3.9), (4.0, 3.1, 3.0), (4.8, 5.0, 1.4)],
    [(9.5, -9.6, 1.3), (9.8, -7.3, 4.1), (10.0, -4.0, 5.2), (10.1, -0.7, 5.5), (10.2, 2.6, 5.2), (10.3, 5.5, 3.9), (10.5, 7.8, 1.3)],
    [(15.5, -12.0, 1.3), (17.0, -9.4, 4.7), (18.4, -5.2, 6.1), (18.8, -0.9, 6.7), (17.7, 3.6, 6.35), (15.8, 7.0, 4.8), (13.2, 9.1, 1.4)],
    [(15.5, -12.0, 1.3), (17.0, -9.4, 4.7), (18.4, -5.2, 6.1), (19.0, -0.9, 6.15), (18.0, 3.7, 5.55), (16.1, 7.1, 4.0), (13.3, 9.2, 1.3)],
]
GILL, GILL_FOOT = 3, 4


def trunk(ds):
    ds = np.broadcast_to(np.asarray(ds, float), (LINES,))
    edge = np.where(np.array(ACROSS) < 0, -along(DORSAL_EDGE, ds), along(VENTRAL_EDGE, ds))
    low, high = along(EDGE, ds), along(RIDGE, ds)
    return np.stack([ds, edge * ACROSS, low + (high - low) * DOME], axis=1)


def upper_rings():
    """Rings of points (d, x, y) over the upper side, head first."""
    end = trunk(JOINTS[2])  # the flesh of the tail ends in a rounded edge on the fin
    end[:, 0] += (0.6, 1.8, 2.8, 3.2, 2.8, 1.8, 0.6)
    end[:, 1] *= 0.96
    end[:, 2] = 1.85
    return [*(np.array(ring, float) for ring in HEAD), trunk([22, 23, 24, 24.5, 23.5, 21.5, 19]), trunk(30), trunk(JOINTS[0]), trunk(48), trunk(56),
            trunk(JOINTS[1]), trunk(75.5), trunk(JOINTS[2]), end]


# The rings where the skin of a bone begins.
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 7, 10, 12


def under_ring(ring, i):
    """The underside below a ring: five points, nearly flat, the edges shared with the upper side."""
    points = []
    for line in UNDER_LINES:
        d, x, y = ring[line]
        if line not in (0, 6):
            if i == 0:
                d += 0.7
            else:
                d = np.interp(x, [ring[0][1], ring[6][1]], [ring[0][0], ring[6][0]]) * 0.6 + d * 0.4
            y = along(UNDER, d) + (0.0 if line == 3 else 0.15)
        points.append((d, x, y))
    return np.array(points)


# The small twisted mouth: a crescent from the front of the lower eye to the edge of the head. Behind it lies the lower jaw.
MOUTH = [(6.5, 2.1), (5.0, 1.75), (3.95, 2.6), (3.75, 3.6), (4.3, 4.45)]

# The eyes: small, on low knobs. The upper one, nearer to the dorsal fin, is a little ahead.
EYES = [dict(centre=(7.7, 0.55), look=(0.50, 0.85, -0.18), spread=(1.7, 2.3, 1.75, 1.9)), dict(centre=(6.5, -3.95), look=(-0.50, 0.85, -0.18), spread=(1.7, 2.3, 1.75, 1.9))]
EYE_RISE = 1.30
IRIS_RADIUS = 1.12
EYE_REACH = (1.15, 2.0, 2.9)   # how far from the pupil the three rings lie on the texture
EYE_SIZE = int(np.ceil(EYE_REACH[2] * 2 * EYE_DENSITY)) + 2

LAYOUT = {"top": (7, 2), "under": (4, 170), "eye": (450, 2), "snout": (450, 42), "pectoral_right": (450, 58), "pectoral_left": (450, 78), "pelvic_right": (450, 92), "pelvic_left": (450, 120), "feelers": (232, 172)}
TOP_X = -20.7


def top_uv(d, x):
    return np.stack([LAYOUT["top"][0] + np.asarray(d) * DENSITY, LAYOUT["top"][1] + (np.asarray(x) - TOP_X) * DENSITY], axis=-1)


def under_uv(d, x):
    return np.stack([LAYOUT["under"][0] + np.asarray(d) * UNDER_DENSITY, LAYOUT["under"][1] + (np.asarray(x) - TOP_X) * UNDER_DENSITY], axis=-1)


def evenly(contour, count):
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fringe(side):
    """Rays of the dorsal (-1) or anal fin (1) as (base, tip) pairs of (d, x)."""
    if side < 0:
        tips, start, end, edge, count = DORSAL_TIPS, 2.2, 87.6, DORSAL_EDGE, DORSAL_RAYS
    else:
        tips, start, end, edge, count = ANAL_TIPS, 17.0, 87.6, VENTRAL_EDGE, ANAL_RAYS
    base = evenly([(d, along(edge, d)) for d in np.linspace(start, end, 80)], count)
    return np.stack([base, evenly(tips, count)], axis=1)


def caudal_rays():
    """The tail fin: small, with an evenly rounded end."""
    half = evenly([(100, 0.0), (99.8, 2.0), (99.0, 4.2), (97.4, 6.1), (95.0, 7.1), (92.4, 7.0)], 9)
    tips = [(d, -h) for d, h in half[:0:-1]] + [(d, h) for d, h in half]
    return np.array([((86.6, 4.8 * s), tip) for s, tip in zip(np.linspace(-1, 1, 17), tips)])


def paired_fins():
    """Fins that stand off the body, in planes of their own: p along the fin, q across it."""
    pectoral = [((0.0, q), tip) for q, tip in zip(np.linspace(-0.6, 0.6, 8), evenly([(5.2, -1.35), (6.7, -0.9), (7.4, 0.0), (7.3, 0.8), (6.2, 1.45)], 8))]
    blind = [((0.0, q), tip) for q, tip in zip(np.linspace(-0.5, 0.5, 6), evenly([(3.6, -0.9), (4.6, 0.0), (3.9, 0.9)], 6))]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(-1.1, 1.1, 6), evenly([(3.6, -2.0), (4.7, -0.9), (4.9, 0.5), (4.2, 1.9)], 6))]
    return {"pectoral": Fin(pectoral, [0, 3, 7], pad=0.3, embed=0.8), "blind": Fin(blind, [0, 5], pad=0.3, embed=0.6), "pelvic": Fin(pelvic, [0, 2, 5], pad=0.3, embed=1.2)}


# How the paired fins stand: shape, origin (d, x, y), direction of the rays and across them (x, y, z).
PAIRED = {
    "pectoral_right": ("pectoral", (19.0, 0.3, 6.05), (-0.42, 0.24, 0.88), (0.86, -0.30, 0.42)),
    "pectoral_left": ("blind", (18.5, 0.5, 0.05), (-0.20, 0.0, 0.98), (0.98, 0.0, 0.20)),
    "pelvic_right": ("pelvic", (14.7, 9.1, 1.45), (0.72, 0.02, 0.69), (0.69, 0.04, -0.72)),
    "pelvic_left": ("pelvic", (14.3, 8.6, 0.65), (0.70, -0.03, 0.71), (0.71, 0.0, -0.70)),
}

UNDER_GAP = 0.28


def fin_height(d, share, knots):
    """The fringe slopes from the edge of the body and ripples along its own edge, straight between the knots, which all its stretches share."""
    ripple = np.interp(d, knots, 1.15 + 0.70 * np.sin(2 * np.pi * np.asarray(knots) / 17.0))
    return along(EDGE, d) * (1 - share) + ripple * share


def add_sheet(mesh, corners, far, below=None):
    """A piece of the fringe or the tail fin. Close beneath it lies a second one, for its lower side is pale; from afar there
    is only the first. `below` holds the corners of the lower one where they differ."""
    (d0, x0, _), (d1, x1, _), (d2, x2, _), _ = corners

    def turn(points):  # both sheets are folded along the same diagonal, or they would cross
        return [points[i] for i in (0, 3, 2, 1)]
    faces_up = (d1 - d0) * (x2 - x0) - (x1 - x0) * (d2 - d0) > 0
    below = below or corners
    above, below = (corners, turn(below)) if faces_up else (turn(corners), below)
    mesh.add([place(p) for p in above], [top_uv(d, x) for d, x, _ in above], island="fringe", mirrored=far)
    if not far:
        mesh.add([place((d, x, y - UNDER_GAP)) for d, x, y in below], [under_uv(d, x) for d, x, _ in below], island="under_fringe")


def add_fringe(model, side, far=False):
    """The fin's sheet, cut at the joints of the body so that each stretch moves with the bone beside it. It shows the
    texels right above it, so neighbours may overlap and nothing shows when they come apart."""
    rays = fringe(side)
    name = "dorsal_fin" if side < 0 else "anal_fin"
    contour = evenly(DORSAL_TIPS if side < 0 else ANAL_TIPS, 240)
    bases = rays[:, 0, 0]
    limits = [(1, bases[0], JOINTS[0]), (2, JOINTS[0], JOINTS[1]), (3, JOINTS[1], bases[-1])]
    pieces = ({1: 8, 2: 5, 3: 4} if side < 0 else {1: 5, 2: 5, 3: 4}) if not far else ({1: 4, 2: 2, 3: 2} if side < 0 else {1: 3, 2: 2, 3: 2})
    knots = np.unique(np.concatenate([np.linspace(start, end, pieces[number] + 1) for number, start, end in limits]))
    for number, start, end in limits:
        mesh = Mesh() if far else model.mesh(f"{name}_{number}")
        overlap = 1.2
        at = np.linspace(start - overlap * (number > 1), end + overlap * (number < 3), pieces[number] + 1)
        columns = np.interp(at, bases, np.arange(len(bases)))
        near = np.floor(columns).astype(int)
        following = np.minimum(near + 1, len(rays) - 1)
        picked = rays[near] * (1 - (columns - near))[:, None, None] + rays[following] * (columns - near)[:, None, None]
        way = picked[:, 1] - picked[:, 0]
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        inner, outer = picked[:, 0] - (0, side * 1.6), picked[:, 1] + 0.4 * way
        if number == 1:
            inner[0] -= (0.4, 0)
            outer[0] -= (0.6, 0) if side < 0 else (0.8, -0.6)
        if number == 3:
            outer[-1] += (0.7, 0)
        # push the outer edge out until no tip between two columns lies beyond it
        for _ in range(6):
            for a in range(len(outer) - 1):
                edge = unit(outer[a + 1] - outer[a])
                out = np.array([-edge[1], edge[0]])
                out *= np.sign(out @ (outer[a] - inner[a]))
                rel = contour - outer[a]
                beside = (rel @ edge > 0) & (rel @ edge < np.linalg.norm(outer[a + 1] - outer[a]))
                over = (rel[beside] @ out).max(initial=-1) + 0.35
                if over > 0:
                    outer[a] += over * out
                    outer[a + 1] += over * out
        rows = [(inner, 0.0), (outer, 1.0)]

        def tilt(b):
            b = max(b, 1)
            return (outer[b][1] - outer[b - 1][1]) / (outer[b][0] - outer[b - 1][0])

        def back(b):
            """The pale lower sheets do not overlap: one stretch beating higher than the next would show them from above."""
            return (b == 0 and number > 1) * overlap - (b == len(at) - 1 and number < 3) * overlap
        for (first, s1), (second, s2) in zip(rows, rows[1:]):
            for a in range(len(at) - 1):
                corners = [(first[a], s1), (first[a + 1], s1), (second[a + 1], s2), (second[a], s2)]
                below = [(d + back(b), x + back(b) * tilt(b), fin_height(d, s, knots)) for ((d, x), s), b in zip(corners, (a, a + 1, a + 1, a))]
                add_sheet(mesh, [(d, x, fin_height(d, s, knots)) for (d, x), s in corners], far, below)
        if far:
            model.far[f"{name}_{number}"] = mesh


def add_caudal(mesh, far=False):
    ds = (85.0, 93.5, 100.4) if far else (85.0, 93.0, 100.4)
    height = {85.0: 1.85, 93.0: 1.5, 93.5: 1.5, 100.4: 1.0}
    lines = [-1.0, 0.0, 1.0] if far else [-1.0, -0.5, 0.0, 0.5, 1.0]
    for a, b in zip(ds, ds[1:]):
        for s, t in zip(lines, lines[1:]):
            corners = [(a, s), (b, s), (b, t), (a, t)]
            add_sheet(mesh, [(d, np.interp(d, [85, 92, 100.4], [4.5, 7.6, 7.6]) * q, height[d] + 0.45 * abs(q) * (d > 90)) for d, q in corners], far)


# Where the feelers stand: from the snout along the lower edge of the head to the gill opening.
FEELERS = [(0.9, -3.4), (0.0, -0.6), (1.1, 2.2), (4.8, 5.0), (10.5, 7.8), (13.2, 9.1)]
FEELER_LENGTH, FEELER_DENSITY = 1.05, 5.0


def add_feelers(mesh, far=False):
    picked = [0, 1, 3, 5] if far else [0, 1, 2, 3, 4, 5]
    path = np.array(FEELERS)
    reach = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])[picked]
    path = path[picked]
    corner = np.array(LAYOUT["feelers"]) + 1
    way = np.gradient(path, axis=0)
    out = np.stack([-way[:, 1], way[:, 0]], axis=1) / np.linalg.norm(way, axis=1)[:, None]
    out *= np.sign(out @ (0.0, 1.0) - out @ (0.6, 0.0))[:, None]
    inner, outer = path - 0.35 * out, path + FEELER_LENGTH * out
    for a in range(len(path) - 1):
        corners = [(*inner[a], 1.45), (*inner[a + 1], 1.45), (*outer[a + 1], 0.5), (*outer[a], 0.5)]
        places = [(reach[b], v) for b, v in ((a, 0.0), (a + 1, 0.0), (a + 1, 1.0), (a, 1.0))]
        mesh.add([place(p) for p in corners], [corner + (t * FEELER_DENSITY, v * 7) for t, v in places], outward=(0, 1, 0), island="feelers", attrs=[(t / reach[-1], v) for t, v in places], mirrored=far)


def skin_height(upper, d, x):
    """Height of the upper side at a place; beside the body that of its edge."""
    for i in range(len(upper) - 1):
        for k in range(LINES - 1):
            quad = np.array([upper[i][k], upper[i + 1][k], upper[i + 1][k + 1], upper[i][k + 1]])
            for tri in (quad[[0, 1, 2]], quad[[0, 2, 3]]):
                matrix = np.array([tri[:, 0], tri[:, 1], np.ones(3)])
                if abs(np.linalg.det(matrix)) > 1e-9:
                    weights = np.linalg.solve(matrix, [d, x, 1])
                    if weights.min() > -1e-6:
                        return float(weights @ tri[:, 2])
    return float(along(EDGE, d))


def mouth_line(offset):
    """The slit of the mouth, moved by `offset` towards the cheek (or, negative, towards the snout)."""
    path = np.array(MOUTH)
    way = np.gradient(path, axis=0)
    out = np.stack([way[:, 1], -way[:, 0]], axis=1) / np.linalg.norm(way, axis=1)[:, None]
    return path + offset * out * np.sign(out @ (1.0, 0.35))[:, None]


def add_lip(mesh, upper, side, rise, breadth):
    """A roll of skin beside the slit of the mouth: a steep wall at the slit, a gentle slope away from it."""
    rows = []
    for offset, high in ((0.0, -0.10), (side * 0.30, rise), (side * breadth, -0.12)):
        line = mouth_line(offset)[1:]
        share = np.array([0.5, 1.0, 1.0, 0.7]) if high > 0 else np.ones(4)
        rows.append([np.array([d, x, skin_height(upper, d, x) + high * s]) for (d, x), s in zip(line, share)])
    for first, second in zip(rows, rows[1:]):
        for a in range(3):
            corners = [first[a], first[a + 1], second[a + 1], second[a]]
            mesh.add([place(p) for p in corners], [top_uv(p[0], p[1]) for p in corners], outward=(0, 1, 0), island="top", mirrored=True)


def add_eye(mesh, eye, first, upper, far=False):
    """A low knob whose sides run out into the skin of the head; the iris is a flat plate, tilted towards the glance."""
    look = unit(eye["look"])
    level = unit(np.cross(look, [0, 1, 0]))         # level across the glance
    level = level if level[2] > 0 else -level       # backwards on both, so that the texture mirrors
    rise = np.cross(look, level)
    rise = rise if rise[1] > 0 else -rise
    outer = np.sign(look[0])
    corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2
    count = 4 if far else 8
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    radius = IRIS_RADIUS * (1.15 if far else 1.0)
    d, x = eye["centre"]
    front, back, inwards, outwards = eye["spread"]
    centre = place((d, x + 0.25 * outer, skin_height(upper, d, x) + EYE_RISE)) - UNIT * IRIS_RADIUS * 0.5 * rise * (0, 1, 0)
    iris = [centre + UNIT * radius * (np.cos(a) * level + np.sin(a) * rise) for a in angles]
    foot = []
    for a in angles:
        behind, inside = np.cos(a), np.sin(a)
        at = d + behind * (back if behind > 0 else front), x - outer * inside * (inwards if inside > 0 else outwards)
        foot.append(place((*at, skin_height(upper, *at) - (0.5 if far else 0.15))))
    # halfway out the knob still has most of its height
    shoulder = [a * (0.5, 0.72, 0.5) + b * (0.5, 0.28, 0.5) for a, b in zip(iris, foot)]
    rings = []
    for points, reach in zip((iris, foot) if far else (iris, shoulder, foot), EYE_REACH[::2] if far else EYE_REACH):
        rings.append([(p, corner + EYE_DENSITY * reach * np.array([np.cos(a), -np.sin(a)]), (reach * np.cos(a), reach * np.sin(a))) for p, a in zip(points, angles)])
    inside = centre - (0, 0.25, 0)
    faces = [[rings[0][j] for j in quad] for quad in (((0, 1, 2, 3),) if far else ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)))]
    for near, wide in zip(rings, rings[1:]):
        faces += [[wide[j], wide[(j + 1) % count], near[(j + 1) % count], near[j]] for j in range(count)]
    for face in faces:
        mesh.add([p for p, _, _ in face], [uv for _, uv, _ in face], inside=inside, island="eye", attrs=[a for _, _, a in face], mirrored=not first or far)


def add_snout(mesh, upper, under, lines, far=False):
    """The rounded front of the head, from the edge of the snout down to the blind side."""
    ring = upper[0]
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))])
    floor = np.array([[np.interp(k, UNDER_LINES, under[0][:, i]) for i in range(3)] for k in range(LINES)])
    corner = np.array(LAYOUT["snout"]) + 1
    for k, m in zip(lines, lines[1:]):
        for high, low, a, b in ((ring, NOSE, 0.0, 0.5), (NOSE, floor, 0.5, 1.0)):
            mesh.add([place(high[k]), place(high[m]), place(low[m]), place(low[k])], [corner + (way[i] * 4, v * 10) for i, v in ((k, a), (m, a), (m, b), (k, b))],
                     outward=(0, 0.6 - a, -1), island="snout", attrs=[(k, a), (m, a), (m, b), (k, b)], mirrored=far)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    upper = upper_rings()
    under = [under_ring(ring, i) for i, ring in enumerate(upper)]
    under[-1][:, 2] = 1.75

    def axis(d):
        return place((d, 0.0, 0.55 * float(along(RIDGE, d))))
    model.bone("root", None, place((50, 0, 4)))
    body = model.bone("body", "root", place((28, 0, 4)))
    rear = model.bone("rear", "body", axis(JOINTS[0]))
    tail = model.bone("tail", "rear", axis(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", axis(JOINTS[2]))
    cover = model.bone("gill_cover", "body", place((10.2, 3.5, 4.0)))
    jaw = model.bone("jaw", "body", place((6.4, 3.4, 3.2)))
    for name, table in (("dorsal_fin", DORSAL_EDGE), ("anal_fin", VENTRAL_EDGE)):
        for number, parent, d in ((1, "body", 25), (2, "rear", 52), (3, "tail", 75)):
            model.bone(f"{name}_{number}", parent, place((d, along(table, d), along(EDGE, d))))
    for name, (_, origin, *_) in PAIRED.items():
        model.bone(name, "body", place(origin))

    def bone_of(i, k=0):
        if i in (2, GILL) and k >= 3:
            return cover
        return body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal

    def top_quad(mesh, corners, borrowed=False, shown=None, before=0.0):
        """Quad over (ring, line) corners of the upper side. A sleeve gives its points as `shown`; the first and the last show the texels `before` them."""
        points = [place(upper[i][k]) for i, k in corners] if shown is None else shown
        mesh.add(points, [top_uv(upper[i][k][0] - before * (n in (0, 3)), upper[i][k][1]) for n, (i, k) in enumerate(corners)], outward=(0, 1, 0.05), island="top", attrs=[(*upper[i][k], k, i) for i, k in corners], mirrored=borrowed)

    def under_quad(mesh, corners, borrowed=False, shown=None, before=0.0):
        points = [place(under[i][k]) for i, k in corners] if shown is None else shown
        mesh.add(points, [under_uv(under[i][k][0] - before * (n in (0, 3)), under[i][k][1]) for n, (i, k) in enumerate(corners)], outward=(0, -1, 0), island="under", attrs=[(*under[i][k], k, i) for i, k in corners], mirrored=borrowed)

    for i in range(len(upper) - 1):
        for k in range(LINES - 1):
            if i == GILL:
                if k >= 2:  # the wall under the edge of the gill cover reaches into the body, so that nothing opens when it lifts
                    foot = [upper[GILL_FOOT][m] - (0, 0, 0.9 * (m > 2)) for m in (k, k + 1)]
                    points = [upper[GILL][k], upper[GILL][k + 1], foot[1], foot[0]]
                    shade = [top_uv(upper[GILL_FOOT][m][0] + 0.35, upper[GILL_FOOT][m][1]) for m in (k, k + 1, k + 1, k)]
                    (cover if k > 2 else body).add([place(p) for p in points], shade, outward=(0, 0.3, 1), island="top", mirrored=True)
                continue
            top_quad(bone_of(i, k), [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)])
    # and so do its two sides
    for k in (3, 6):
        a, b = upper[2][k], upper[GILL][k]
        corners = (a, b, b - (0, 0, 1.0))
        cover.add([place(p) for p in corners], [top_uv(d, x) for d, x, _ in corners], outward=(1 if k == 6 else -1, 0, 0), island="top", mirrored=True)
    solid = [i for i in range(len(upper)) if i not in (GILL_FOOT, 1)]
    for i, j in zip(solid, solid[1:]):
        for k in range(len(UNDER_LINES) - 1):
            under_quad(bone_of(i), [(i, k), (j, k), (j, k + 1), (i, k + 1)])

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, joint, mesh in ((FIRST_REAR, 0, rear), (FIRST_TAIL, 1, tail), (FIRST_CAUDAL, 2, caudal)):
        centre = axis(JOINTS[joint])
        reach = np.array([0, 0, 2.6 * UNIT])
        for rings, quad, count in ((upper, top_quad, 6), (under, under_quad, 4)):
            sunk = [(place(p) - centre) * (0.95, 0.86, 1) + centre - reach for p in rings[index]]
            for k in range(count):
                quad(mesh, [(index, k), (index, k), (index, k + 1), (index, k + 1)], True, [sunk[k], place(rings[index][k]), place(rings[index][k + 1]), sunk[k + 1]], 2.6)

    add_snout(body, upper, under, range(LINES))
    add_feelers(body)
    add_lip(jaw, upper, 1, 0.55, 1.7)
    add_lip(body, upper, -1, 0.42, 1.5)
    for index, eye in enumerate(EYES):
        add_eye(body, eye, index == 0, upper)
    parts = paired_fins()
    for name in PAIRED:
        add_paired(model.mesh(name), name, parts)
    for side in (-1, 1):
        add_fringe(model, side)
    add_caudal(caudal)
    add_far(model, upper, under)
    return model, parts


def add_paired(mesh, name, parts):
    kind, origin, p_axis, q_axis = PAIRED[name]
    parts[kind].add_to(mesh, place(origin), unit(p_axis) * UNIT, unit(q_axis) * UNIT, DENSITY, LAYOUT[name], name, outward=(0, 1, 0) if name.endswith("right") else (0, -1, 0))


def add_far(model, upper, under):
    """The version seen from afar: the same outline, dome and texels with fewer rings and lines."""
    lines, rings = range(LINES), [0, 1, 2, 5, FIRST_REAR, 9, FIRST_TAIL, FIRST_CAUDAL, 13]
    names = {0: "body", 1: "body", 2: "body", 5: "body", FIRST_REAR: "rear", 9: "rear", FIRST_TAIL: "tail", FIRST_CAUDAL: "caudal_fin"}
    for name in ("body", "rear", "tail", "caudal_fin", "jaw", "gill_cover", "pectoral_left", "pelvic_left"):
        model.far[name] = Mesh()
    for i, j in zip(rings, rings[1:]):
        mesh = model.far[names[i]]
        for k, m in zip(lines, lines[1:]):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            mesh.add([place(upper[r][c]) for r, c in corners], [top_uv(*upper[r][c][:2]) for r, c in corners], outward=(0, 1, 0), island="top", mirrored=True)
        if i == 1:
            continue
        j = 2 if i == 0 else j
        for k, m in ((0, 2), (2, 4)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            mesh.add([place(under[r][c]) for r, c in corners], [under_uv(*under[r][c][:2]) for r, c in corners], outward=(0, -1, 0), island="under", mirrored=True)
    add_snout(model.far["body"], upper, under, lines, far=True)
    add_feelers(model.far["body"], far=True)
    for eye in EYES:
        add_eye(model.far["body"], eye, False, upper, far=True)
    for side in (-1, 1):
        add_fringe(model, side, far=True)
    add_caudal(model.far["caudal_fin"], far=True)


# ---------------------------------------------------------------------------------------------
# Colours. Painters get the place on the animal of every texel: d, x, y, the line across k and the ring i.

SAND, DEEP, LIGHT = (141, 125, 98), (70, 55, 39), (178, 163, 133)
# Dark blotches in five loose rows: d, x, radius, strength. The larger ones look like several scales' worth of soot, not like discs.
BLOTCHES = [
    (24.0, 8.6, 1.5, 0.7), (33.5, 8.2, 2.3, 1.0), (40.0, 9.0, 1.2, 0.6), (47.0, 7.8, 2.4, 1.0), (56.0, 6.9, 2.2, 0.95), (66.0, 5.3, 1.7, 0.75), (76.0, 3.6, 1.4, 0.6),
    (24.5, 4.4, 1.7, 0.7), (31.0, 3.6, 1.9, 0.75), (38.0, 4.2, 1.6, 0.8), (43.0, 3.0, 1.7, 0.75), (52.5, 3.1, 1.7, 0.8), (61.0, 2.4, 1.5, 0.6), (71.0, 1.2, 1.6, 0.6),
    (27.5, -3.6, 2.6, 0.95), (36.5, -2.0, 1.3, 0.55), (44.5, -3.4, 2.7, 0.95), (55.5, -2.8, 2.6, 0.9), (65.5, -2.6, 1.8, 0.7), (75.0, -1.9, 1.7, 0.65), (82.5, -0.6, 1.3, 0.5),
    (17.5, -6.2, 1.7, 0.6), (23.5, -8.0, 1.6, 0.7), (34.0, -7.6, 1.6, 0.65), (40.5, -8.0, 1.5, 0.7), (50.0, -7.2, 1.8, 0.75), (60.0, -6.9, 1.9, 0.8), (70.0, -5.4, 1.5, 0.65),
    (22.0, -11.4, 1.5, 0.75), (30.5, -11.8, 2.3, 1.0), (42.0, -12.0, 2.2, 1.0), (49.5, -11.4, 2.1, 0.95), (58.5, -10.4, 1.6, 0.75), (67.0, -8.8, 1.4, 0.65), (12.0, -5.6, 1.3, 0.45), (12.5, 4.6, 1.3, 0.4),
]
LATERAL = [(18.5, -2.6), (24, -1.4), (30, -0.8), (87, 0.0)]


def picture_grid():
    return np.mgrid[0:HEIGHT, 0:WIDTH]


def blotches(d, x):
    """Strength of the dark blotches: ragged, soft and broken up by the scales."""
    ys, xs = picture_grid()
    ragged = 1.7 * (noise(d * 0.62, x * 0.62, 71) - 0.5) + 1.3 * (noise(d * 1.4, x * 1.4, 72) - 0.5)
    result = np.zeros(np.shape(d))
    for a, b, r, strength in BLOTCHES:
        away = np.hypot(d - a, (x - b) * 1.1) + ragged
        result = np.maximum(result, strength * step(r + 0.8, r - 0.9, away))
    return result * (0.80 + 0.30 * noise(xs / 2.1, ys / 2.1, 73))


def scales():
    """A hint of a net: -1 in the corners between the scales, up to 1 on them."""
    ys, xs = picture_grid()
    row = ys // 2
    place_in = (xs + 2 * (row % 2)) % 4
    luck = paintkit.cell_random((xs + 2 * (row % 2)) // 4, row, 7)
    return np.where(place_in == 0, -1.0, np.where(place_in == 2, 0.2 + 0.8 * luck, 0.0))


def ground(d, x):
    """The skin of the eyed side: soft clouds, sandy grains, blotches."""
    cloud = 0.6 * noise(d * 0.13, x * 0.13, 1) + 0.4 * noise(d * 0.31, x * 0.31, 2)
    colour = ramp(cloud, [0.15, 0.42, 0.60, 0.88], [(121, 106, 82), (134, 118, 92), SAND, (155, 139, 110)])
    dark = blotches(d, x)
    colour = mix(colour, DEEP, 0.72 * dark)
    # pale grains, a few scales wide, as if sand lay on it
    grain = noise(d * 0.42 + 9, x * 0.42, 3)
    colour = mix(colour, LIGHT, 0.45 * step(0.72, 0.86, grain) * (1 - dark) * step(15, 23, d))
    net = scales()
    colour = mix(colour, (88, 74, 54), 0.19 * (net < 0))
    return mix(colour, (184, 168, 136), 0.20 * np.maximum(net, 0))


def line(d, x, points, half, soft=0.25):
    return step(half + soft, half, paintkit.polyline_distance(d, x, points)[0])


def paint_top(attrs):
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    colour = ground(d, x)
    # Form: the light from above flattens every slope, so it is painted. Brightest along the ridge, dark towards the edge.
    colour *= np.interp(k, [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 5.5, 6.0], [0.80, 0.86, 0.93, 1.02, 1.09, 1.03, 0.94, 0.87, 0.80])[..., None]
    # the straight lateral line
    away = np.abs(x - along(LATERAL, d))
    on_line = (d > 19.5) * (d < 87)
    colour = mix(colour, (88, 72, 50), 0.26 * on_line * step(0.75, 0.30, away))
    colour = mix(colour, (178, 160, 126), 0.40 * on_line * (away < 0.13) * (np.sin(2 * np.pi * d / 1.9) > -0.5))
    # edge of the gill cover: a pale rim, a shadow behind it, both fading towards the back
    side = step(2.0, 2.9, k)
    colour = mix(colour, (206, 188, 156), 0.55 * side * step(GILL - 0.14, GILL - 0.03, ring) * (ring <= GILL))
    colour = mix(colour, (66, 52, 36), 0.55 * side * (ring > GILL_FOOT - 0.02) * step(GILL_FOOT + 0.16, GILL_FOOT, ring))
    # the head is a little warmer and plainer; dark skin round and between the eyes
    colour = mix(colour, (150, 124, 92), 0.30 * step(13, 6, d))
    for eye in EYES:
        a, b = eye["centre"]
        colour = mix(colour, (88, 70, 48), 0.38 * step(4.0, 2.3, np.hypot(d - a, x - b)))
    # paler, bare edge of the snout and of the lower side of the head, where the feelers stand
    colour = mix(colour, (205, 188, 160), 0.55 * step(0.75, 0.05, ring) + 0.55 * step(5.5, 6.0, k) * step(4.0, 3.0, ring) * (ring > 0.7))
    # mouth: pale lips along a dark crescent
    distance, _ = paintkit.polyline_distance(d, x, MOUTH)
    colour = mix(colour, (208, 178, 150), 0.72 * step(0.95, 0.45, distance))
    colour = mix(colour, (52, 34, 28), 0.88 * step(0.32, 0.14, distance))
    # the tube of the front nostril before the lower eye
    colour = mix(colour, (212, 192, 160), 0.7 * (np.hypot(d - 4.3, x - 0.55) < 0.36))
    colour = mix(colour, (60, 44, 34), 0.7 * (np.hypot(d - 3.75, x - 0.55) < 0.20))
    # fleshy base of the pectoral fin
    return mix(colour, (170, 148, 116), 0.55 * step(1.6, 0.7, np.hypot((d - 19.6) * 0.8, x - 0.3)))


def paint_fringe(rays, d, x):
    """Sandy membrane, a dark dash beside every ray, pale tips."""
    m = paintkit.FinMap(d, x, rays)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(128, 109, 80), (146, 126, 94), (160, 138, 104), (176, 154, 120)])
    number = np.round(m.position * (m.count - 1))
    luck = paintkit.cell_random(number, 0 * number, 33)
    colour = mix(colour, DEEP, 0.30 * step(0.56, 0.80, noise(d * 0.30, x * 0.30, 31)))
    ray = m.ray < 0.17
    dash = step(0.95, 0.60, m.along) * (0.55 + 0.45 * (noise(number * 0.9, m.along * 3.0, 34) > 0.45))
    colour = mix(colour, (92, 75, 52), 0.50 * ray * dash)
    colour = mix(colour, (184, 162, 124), 0.22 * ~ray)
    colour = mix(colour, (228, 214, 186), 0.72 * step(0.84, 0.95, m.along))
    colour *= (1 - 0.20 * step(0.14, 0.0, m.along) + 0.08 * (luck - 0.5))[..., None]
    # the rays reach a little beyond the membrane
    return colour, m.inside & (m.along <= 1 - 0.10 * np.sin(np.pi * m.across))


def paint_tail(d, x):
    m = paintkit.FinMap(d, x, caudal_rays())
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(130, 111, 82), (142, 122, 91), (146, 126, 95), (166, 146, 114)])
    twig = (np.abs(m.across - 0.5) * m.gap < 0.12) & (m.along > 0.5)
    ray = m.ray < 0.17
    colour = mix(colour, (180, 160, 124), 0.34 * ray + 0.20 * (twig & ~ray))
    # rows of dark flecks on the membrane
    fleck = noise(m.position * 34, m.along * 7, 35)
    colour = mix(colour, (82, 66, 46), 0.48 * step(0.52, 0.72, fleck) * ~ray * step(0.95, 0.85, m.along))
    colour = mix(colour, (228, 214, 186), 0.70 * step(0.93, 0.97, m.along))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_feelers(attrs):
    """White threads of unequal length, standing close together on a pale edge."""
    where, out = attrs[..., 0], attrs[..., 1]
    ys, xs = picture_grid()
    luck = paintkit.cell_random(xs, 0 * xs, 81)
    colour = ramp(out, [0.0, 0.4, 1.0], [(206, 186, 156), (228, 216, 194), (240, 234, 220)]) * (0.92 + 0.10 * luck)[..., None]
    long = 0.40 + (0.24 + 0.36 * luck) * step(1.02, 0.90, where) * step(-0.02, 0.12, where)
    return colour, out < np.where(xs % 2 == 0, long, 0.34)


def paint_under(attrs):
    """Creamy white: a cool sheen over the muscles, faint pink at the head with its fields of tiny feelers, the slit of the gills."""
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    ys, xs = picture_grid()
    colour = np.broadcast_to(np.array((245, 239, 226), float), d.shape + (3,)).copy()
    colour = mix(colour, (228, 230, 230), 0.50 * step(0.45, 0.75, noise(d * 0.10, x * 0.12, 41)))
    colour = mix(colour, (246, 220, 204), 0.50 * step(24, 8, d))
    segment = np.sin(2 * np.pi * (d + 0.40 * np.abs(x)) / 3.2)
    colour *= (1 + 0.020 * segment * step(22, 30, d))[..., None]
    colour = mix(colour, (208, 204, 198), 0.55 * (np.abs(x - along(LATERAL, d)) < 0.24) * (d > 21))
    # the belly cavity shines through, just behind the head
    colour = mix(colour, (218, 206, 204), 0.55 * step(1.0, 0.4, np.hypot((d - 21) / 6, (x - 6) / 5)))
    colour = mix(colour, (182, 152, 138), 0.70 * line(d, x, [(16.0, -5.0), (18.2, -1.0), (17.4, 3.6), (15.4, 7.0), (13.2, 9.1)], 0.15, 0.45))
    # feelers on the snout, and the mouth, larger on this side
    dots = (xs + 2 * ys) % 4 == 0
    colour = mix(colour, (206, 188, 172), 0.55 * dots * step(11, 7, d) * (paintkit.cell_random(xs, ys, 42) > 0.25))
    colour = mix(colour, (150, 92, 84), 0.80 * line(d, x, [(7.6, 1.6), (5.6, 1.5), (4.2, 2.6), (4.6, 4.6)], 0.15, 0.45))
    return mix(colour, (190, 168, 134), 0.45 * np.maximum(step(0.10, 0.0, k), step(3.90, 4.0, k)))


def paint_under_fins(d, x):
    """The fringe and the tail from below: whitish, with faint rays. Cut a little short, so that no white rim shows from above."""
    result = []
    for side in (-1, 1, 0):
        m = paintkit.FinMap(d, x, fringe(side) if side else caudal_rays())
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(236, 228, 212), (226, 214, 194), (210, 194, 168)])
        colour = mix(colour, (184, 166, 138), 0.30 * step(0.60, 0.40, noise(m.position * m.count * 0.55, m.along * 1.2, 45 + side)))
        result.append((colour, m.inside & (m.along <= (0.80 if side else 0.93)) & (np.abs(m.position - 0.5) < (0.495 if side else 0.46)), d > 86.6 if side == 0 else (np.sign(x) == side) & (d < 88)))
    return result


def paint_eye(attrs):
    """A dark pupil, a thin bright ring, a speckled greenish iris, and round it the knob of skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [1.1, 1.5, 2.2, 2.9], [(150, 134, 98), (142, 122, 88), (130, 110, 80), (112, 94, 67)])
    colour = mix(colour, (80, 64, 44), 0.45 * (noise(a * 2.6, b * 2.6, 51) > 0.64) * (r < 2.5))
    colour = mix(colour, (188, 170, 132), 0.45 * step(1.0, 1.9, b) * step(2.6, 1.9, r))
    colour = np.where((r < 1.22)[..., None], (72, 58, 40), colour)
    colour = np.where((r < 1.04)[..., None], mix(np.broadcast_to(np.array((134, 126, 92), float), colour.shape), (92, 82, 58), 0.8 * (noise(a * 3.4, b * 3.4, 52) > 0.55)), colour)
    colour = np.where((r < 0.76)[..., None], (214, 198, 140), colour)
    colour = np.where((r < 0.60)[..., None], (14, 18, 26), colour)
    return np.where((np.maximum(np.abs(a + 0.25), np.abs(b - 0.25)) < 0.125)[..., None], (206, 222, 226), colour)


def paint_snout(attrs):
    k, v = attrs[..., 0], attrs[..., 1]
    ys, xs = picture_grid()
    colour = ramp(v, [0.0, 0.35, 0.7, 1.0], [(176, 156, 124), (196, 176, 146), (226, 212, 190), (240, 230, 214)])
    return mix(colour, (150, 128, 100), 0.30 * ((xs % 2) == 0) * step(0.3, 0.6, v))


def paint_paired(name, p, q, fin):
    m = paintkit.FinMap(p, q, fin.rays)
    ray = m.ray < 0.16
    if name == "pectoral_right":
        # The mark of the species: a black spot on the hind end of the fin, with a narrow pale edge.
        colour = ramp(m.along, [0.0, 0.35, 0.55], [(160, 140, 110), (172, 153, 122), (190, 172, 142)])
        colour = mix(colour, (112, 92, 66), 0.45 * ~ray * step(0.1, 0.3, m.along))
        colour = mix(colour, (20, 16, 17), step(0.44, 0.52, m.along - 0.10 * np.abs(m.position - 0.5)))
        colour = mix(colour, (62, 50, 44), 0.55 * ray * (m.along > 0.52))
        colour = mix(colour, (236, 226, 206), 0.90 * step(0.91, 0.95, m.along))
    elif name == "pelvic_right":
        colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(148, 128, 96), (160, 140, 108), (182, 164, 132), (228, 216, 192)])
        colour = mix(colour, (96, 78, 54), 0.42 * ray * step(0.95, 0.7, m.along))
    else:
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(242, 234, 220), (234, 224, 208), (244, 238, 226)])
        colour = mix(colour, (198, 182, 162), 0.50 * ray)
    return colour, m.inside & (m.along <= 1 - 0.06 * np.sin(np.pi * m.across))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = picture_grid()
    d, x = (xs + 0.5 - LAYOUT["top"][0]) / DENSITY, (ys + 0.5 - LAYOUT["top"][1]) / DENSITY + TOP_X
    ud, ux = (xs + 0.5 - LAYOUT["under"][0]) / UNDER_DENSITY, (ys + 0.5 - LAYOUT["under"][1]) / UNDER_DENSITY + TOP_X
    # Body first, its colours spread a little; the fins fill what is left beside it.
    for name, painter in (("top", paint_top), ("under", paint_under), ("snout", paint_snout), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    body = ~paintkit.grow(~paintkit.grow(alpha, 1), 1)  # with the narrow strip under the edge of the gill cover
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painted = [("fringe", *paint_fringe(fringe(side), d, x), (np.sign(x) == side) & (d < 89)) for side in (-1, 1)]
    painted = [("fringe", *paint_tail(d, x), d > 87), *painted]
    painted += [("under_fringe", *layer) for layer in paint_under_fins(ud, ux)]
    empty = np.zeros((HEIGHT, WIDTH), bool)
    for island in ("fringe", "under_fringe"):
        empty |= paintkit.coverage([face for face in faces if face.island == island], WIDTH, HEIGHT) > 0
    empty &= ~body
    alpha[empty] = False
    for island, fin_colour, inside, where in painted:
        sheet = paintkit.coverage([face for face in faces if face.island == island], WIDTH, HEIGHT) > 0
        shown = sheet & where & inside & ~body
        colour[shown], alpha[shown] = fin_colour[shown], True
    mask, attrs = paintkit.bake(faces, "feelers", WIDTH, HEIGHT)
    fin_colour, inside = paint_feelers(attrs)
    colour[mask], alpha[mask] = fin_colour[mask], inside[mask]
    for name in PAIRED:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, inside = paint_paired(name, attrs[..., 0], attrs[..., 1], parts[PAIRED[name][0]])
        colour[mask], alpha[mask] = fin_colour[mask], inside[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Positive X rotation lifts what lies behind the pivot.

def pitch_wave(clip, chain):
    """The body waves up and down: (bone, amplitude, lag), as animkit.yaw_wave does sideways."""
    for bone, amplitude, lag in chain:
        clip.rotate(bone, lambda phase, a=amplitude, l=lag: (a * animkit.sine(phase, 1, l), 0, 0))


def flap(clip, amplitude, lag, step_lag):
    """The fringe follows the wave: its stretches beat up and down one after the other, both sides together."""
    for number in (1, 2, 3):
        for name, sign in (("dorsal_fin", -1), ("anal_fin", 1)):
            clip.rotate(f"{name}_{number}", lambda phase, s=sign, l=lag + step_lag * (number - 1): (0, 0, s * amplitude * animkit.sine(phase, 1, l)))


def animations():
    clips = {}

    # Lying on the bottom: only the gill cover breathes, the lower jaw with it, and the pectoral fin with the black spot lifts a little.
    idle = animkit.Clip(3.0, 30)

    def breath(phase, lag=0):
        return max(0.0, animkit.sine(phase, 1, lag)) ** 1.5
    idle.rotate("gill_cover", lambda phase: (3.2 * breath(phase), 0, 0))
    idle.rotate("jaw", lambda phase: (2.0 * breath(phase, -50), 0, 0))
    idle.rotate("pectoral_right", lambda phase: (7.0 * breath(phase, 60), 0, 0))
    clips["idle"] = idle

    # Gliding just above the ground: a wave runs along the whole body and its fringes.
    swim = animkit.Clip(0.64, 20)
    pitch_wave(swim, [("body", 4.4, 0), ("rear", 10.0, 85), ("tail", 13.0, 165), ("caudal_fin", 14.0, 235)])
    flap(swim, 7.0, 110, 65)
    swim.track("root", "position", lambda phase: (0, 0.46 + 0.09 * animkit.sine(phase, 1, 200), 0))
    swim.rotate("pectoral_right", lambda phase: (-5 + 2 * animkit.sine(phase, 1, 60), 0, 0))
    clips["swim"] = swim

    # Fleeing: more than five strong beats a second, up and down.
    dart = animkit.Clip(0.18, 12)
    pitch_wave(dart, [("body", 7.0, 0), ("rear", 15.0, 80), ("tail", 18.5, 155), ("caudal_fin", 19.5, 225)])
    flap(dart, 9.0, 110, 65)
    dart.track("root", "position", lambda phase: (0, 0.80 + 0.13 * animkit.sine(phase, 1, 200), 0))
    dart.hold("pectoral_right", "rotation", (-12, 0, 0))
    dart.hold("pelvic_right", "rotation", (0, 12, 0))
    dart.hold("pelvic_left", "rotation", (0, 12, 0))
    clips["dart"] = dart

    # Out of the water it stays flat and slaps head and tail up, twice hard, then once weakly.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = max(0.0, np.sin(2 * np.pi * 3 * phase)) ** 0.8
        return beat * (1.0 if phase < 2 / 3 else 0.35)
    flop.rotate("body", lambda phase: (-14 * curl(phase), 0, 0))
    flop.track("root", "position", lambda phase: (0, 0.10 * curl(phase), 0))
    for bone, degrees in (("rear", 20), ("tail", 18), ("caudal_fin", 14)):
        flop.rotate(bone, lambda phase, a=degrees: (a * curl(phase), 0, 0))
    for number in (1, 2, 3):
        for name, sign in (("dorsal_fin", -1), ("anal_fin", 1)):
            flop.rotate(f"{name}_{number}", lambda phase, s=sign: (0, 0, s * 8 * curl(phase)))
    flop.rotate("gill_cover", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (12 * curl(phase), 0, 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = picture_grid()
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
