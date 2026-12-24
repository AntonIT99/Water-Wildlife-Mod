"""Turbot (Scophthalmus maximus, with the Black Sea turbot): model, texture and animations.

    python tools/species/turbot.py            writes the three asset files
    python tools/species/turbot.py --layout   writes a texture that shows the layout instead

A fish of 50 cm total length at real size: 16 units to the block, so 8 units. Lengths below are hundredths of the
total length: `d` behind the tip of the lower jaw, `x` from the straight part of the lateral line, `y` above the ground.

It lies on its right side, so its left side is the upper one, as in the wide-eyed flounder: heading for -Z its back
with the long dorsal fin lies at +X; belly, pelvic fins and anal fin lie at -X. From above, with the head pointing up,
the dorsal fin is on the right.

The outline is measured on two photographs from straight above: body without fins 56 % of the total length broad (72 % of
the length without the tail fin), 77 % with them, the gill cover ends at 26 %, the tail stalk is 10 % broad. The dorsal
fin begins on the snout, before the upper eye; both long fins are highest at half the length and form a blunt corner there.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import mix, noise, ramp, step

NAME = "turbot"
WIDTH, HEIGHT = 512, 256
LENGTH = 8.0
SCALE = LENGTH / 100
DENSITY = 3.1        # texels per hundredth on the upper side: a texel is 1.6 mm of fish
UNDER_DENSITY = 1.6  # the plain white side needs fewer
EYE_DENSITY = 4.4


def place(point):
    d, x, y = point
    return np.array([x, y, d - 50.0]) * SCALE


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Outline, seen from above: (d, x), the back at positive x.

DORSAL_EDGE = [(2.6, 5.0), (5.2, 8.0), (8.0, 11.4), (10.5, 14.4), (15, 18.9), (20, 22.7), (25, 25.9), (30, 28.3), (35, 29.7), (40, 30.0), (45, 29.2), (50, 27.2), (55, 24.0),
               (60, 19.9), (65, 15.2), (69, 11.2), (72, 8.3), (75, 6.0), (78, 5.0), (85, 5.0)]
VENTRAL_EDGE = [(10.2, -11.0), (12, -11.9), (15.4, -15.1), (17.4, -16.6), (20, -18.7), (24, -21.4), (28, -23.8), (33, -25.6), (38, -26.1), (43, -25.5), (48, -23.7), (54, -20.3),
                (60, -16.2), (66, -11.9), (71, -8.1), (74.5, -5.9), (78, -5.0), (85, -5.0)]
# The line of the tips of the rays.
DORSAL_TIPS = [(1.7, 5.4), (3.0, 7.2), (5.0, 9.7), (7.4, 12.7), (10.2, 16.4), (14.5, 20.9), (20, 25.4), (25, 28.7), (30, 31.7), (36, 35.1), (42, 38.3), (46.5, 40.5), (50, 41.2),
               (53, 40.4), (56, 37.4), (60, 32.6), (64, 27.4), (68, 22.0), (72, 16.8), (75, 12.4), (77, 8.9), (77.8, 7.0)]
VENTRAL_TIPS = [(21.8, -21.2), (24, -23.2), (28, -25.9), (33, -28.8), (38, -31.4), (43, -34.0), (46.5, -35.8), (49.5, -36.0), (52.5, -34.4), (57, -30.4), (61, -26.2), (65, -21.6),
                (69, -16.8), (73, -12.0), (76, -8.6), (77.2, -7.0)]
DORSAL_RAYS, ANAL_RAYS = 64, 47


def along(table, d):
    table = np.asarray(table, float)
    return np.interp(d, table[:, 0], table[:, 1])


# Heights above the ground: ridge over the backbone and edge where the fins stand.
RIDGE = [(26, 11.3), (32, 11.9), (38, 11.6), (46, 10.4), (54, 8.9), (62, 7.2), (70, 5.6), (76, 4.6), (82, 4.0), (100, 3)]
EDGE = [(0, 1.9), (12, 1.7), (60, 1.7), (75, 1.8), (81, 2.0), (100, 2.0)]
UNDER = [(0, 0.9), (6, 0.6), (13, 0.25), (24, 0.0), (58, 0.0), (67, 0.2), (75, 0.7), (81, 1.1), (100, 1.4)]

# Upper side: nine lines from the back over the ridge to the belly. The muscles rise steeply from the fins.
ACROSS = (1.0, 0.86, 0.62, 0.32, 0.0, -0.32, -0.62, -0.86, -1.0)
DOME = (0.0, 0.40, 0.75, 0.94, 1.0, 0.95, 0.77, 0.42, 0.0)
LINES = 9
JOINTS = (38.0, 57.0, 73.0, 79.5)   # body | rear | tail | caudal fin; the last one ends the trunk

# The head, line by line: d, x, y. Ring 0 runs down the front to the tip of the snout and back along the oblique cleft of
# the mouth; the lower jaw lies on the belly side of it. Ring 1 is the ridge of the snout and of the upper jaw, ring 2
# crosses behind the eyes, ring 3 is the edge of the cheek, ring 4 that of the gill cover.
HEAD = [
    [(2.6, 5.0, 1.9), (1.8, 4.2, 3.1), (1.2, 3.3, 3.9), (0.8, 2.3, 4.3), (0.6, 1.2, 4.5), (3.2, -0.7, 5.1), (5.7, -3.3, 5.4), (7.9, -6.7, 4.7), (10.2, -11.0, 1.8)],
    [(5.2, 8.0, 1.9), (4.6, 6.9, 4.1), (4.0, 5.4, 5.5), (3.5, 3.7, 6.2), (3.5, 1.9, 6.5), (5.2, -0.1, 7.0), (7.4, -2.9, 7.2), (9.3, -6.5, 6.0), (11.0, -11.3, 1.8)],
    [(9.0, 12.6, 1.8), (9.8, 10.4, 5.0), (10.4, 7.6, 7.2), (10.8, 4.6, 8.2), (11.0, 1.6, 8.5), (11.2, -1.4, 8.5), (11.6, -4.6, 7.9), (12.2, -8.2, 6.0), (12.6, -12.5, 1.7)],
    [(13.8, 17.7, 1.7), (15.2, 15.0, 5.4), (16.4, 11.2, 8.2), (17.4, 7.0, 9.8), (18.0, 2.6, 10.5), (18.7, -1.6, 10.5), (19.0, -5.8, 9.6), (18.0, -10.2, 7.0), (15.4, -15.1, 1.7)],
    [(20.0, 22.7, 1.7), (20.8, 18.6, 5.9), (21.6, 12.8, 9.0), (23.6, 7.4, 10.9), (26.0, 2.6, 11.8), (25.8, -2.2, 11.8), (24.0, -7.2, 10.7), (21.2, -12.2, 7.6), (17.4, -16.6, 1.7)],
]
GILL, GILL_FOOT = 4, 5
GILL_STEP = (0.0, 0.0, 0.35, 0.85, 1.15, 1.15, 1.10, 0.80, 0.0)   # how deep the skin lies behind the edge of the gill cover
# The rings where the skin of a bone begins.
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 7, 10, 12
JOINT_RINGS = {FIRST_REAR: 0, FIRST_TAIL: 1, FIRST_CAUDAL: 2}

# The small eyes are low bumps, fairly close together. The lower one, a little before the other, looks up and towards the
# belly, the upper one up and towards the back. `spread`: how far the foot runs out to the front, the back, inwards and outwards.
EYES = [dict(centre=(7.6, 0.4), look=(-0.40, 0.88, -0.22), spread=(2.6, 3.2, 2.7, 2.5)), dict(centre=(8.6, 7.5), look=(0.45, 0.86, -0.22), spread=(2.7, 3.2, 2.7, 2.6))]
EYE_RISE = 1.25                     # from the skin of the head to the middle of the iris
IRIS_RADIUS = 1.6
EYE_REACH = (2.0, 3.5, 5.0)         # how far from the pupil the three rings lie on the texture
EYE_SIZE = int(np.ceil(EYE_REACH[2] * 2 * EYE_DENSITY)) + 2

# The strong lower jaw: sections from its tip to its joint. Points: inner edge of the lip, its outer edge, side, lower edge, inner lower edge.
JAW = np.array([
    [(0.7, 0.9, 4.0), (0.0, 0.0, 3.8), (0.2, -1.1, 2.5), (0.6, -1.0, 1.0), (1.5, 0.6, 1.0)],
    [(3.3, -0.9, 4.8), (2.6, -2.0, 4.6), (2.5, -4.1, 3.0), (3.0, -3.7, 0.9), (3.9, -1.2, 0.9)],
    [(5.8, -3.5, 5.1), (5.1, -4.8, 4.8), (5.2, -7.3, 2.9), (5.6, -6.8, 0.8), (6.4, -3.9, 0.8)],
    [(8.5, -7.2, 4.3), (8.0, -8.4, 3.9), (10.0, -10.9, 1.8), (9.8, -10.2, 0.7), (9.4, -7.6, 0.7)],
])
JAW_PIVOT = (9.0, -8.6, 2.4)

# The largest of the bony knobs, which stand out of the skin: d, x, radius, height.
KNOBS = [(31.0, 17.6, 0.95, 0.85), (37.0, -11.6, 0.95, 0.85), (44.0, 9.4, 1.0, 0.9), (29.6, -14.6, 0.85, 0.75), (52.5, -7.6, 0.9, 0.8), (54.0, 14.6, 0.85, 0.75), (42.0, 21.6, 0.85, 0.75),
         (46.4, -17.6, 0.8, 0.7), (63.0, 5.0, 0.8, 0.7)]

# Where each part lies on the texture: its top left corner. "top" is the whole upper side with its fringe and tail fin.
LAYOUT = {"top": (2, 3), "under": (322, 2), "eye": (456, 2), "jaw": (456, 52), "lip": (322, 172), "pectoral_left": (456, 86), "pelvic_left": (456, 116), "pectoral_right": (456, 156),
          "pelvic_right": (484, 116)}
TOP_X = 42.2    # the x at the upper border of "top"


def top_uv(d, x):
    return np.stack([LAYOUT["top"][0] + np.asarray(d) * DENSITY, LAYOUT["top"][1] + (TOP_X - np.asarray(x)) * DENSITY], axis=-1)


def under_uv(d, x):
    """The white side lies turned by 90 degrees beside the other."""
    return np.stack([LAYOUT["under"][0] + (TOP_X - np.asarray(x)) * UNDER_DENSITY, LAYOUT["under"][1] + np.asarray(d) * UNDER_DENSITY], axis=-1)


def trunk(ds):
    ds = np.broadcast_to(np.asarray(ds, float), (LINES,))
    edge = np.where(np.array(ACROSS) > 0, along(DORSAL_EDGE, ds), -along(VENTRAL_EDGE, ds))
    low, high = along(EDGE, ds), along(RIDGE, ds)
    return np.stack([ds, edge * ACROSS, low + (high - low) * DOME], axis=1)


def upper_rings():
    """Rings of points (d, x, y) over the upper side, head first."""
    head = [np.array(ring, float) for ring in HEAD]
    foot = head[GILL] + np.stack([np.array(GILL_STEP) * 0.45, np.zeros(LINES), -np.array(GILL_STEP)], axis=1)
    behind = trunk([25.5, 26.4, 28.0, 30.0, 31.6, 31.4, 29.8, 27.0, 24.0])
    behind[5:8, 2] += (0.15, 0.35, 0.30)  # the gut
    end = trunk(JOINTS[3])  # the flesh of the tail ends in a rounded edge on the middle of the fin
    end[:, 0] += (0.6, 1.7, 2.9, 3.7, 4.0, 3.7, 2.9, 1.7, 0.6)
    end[:, 2] = 2.05
    return [*head, foot, behind, trunk(JOINTS[0]), trunk(44.5), trunk(51.0), trunk(JOINTS[1]), trunk(65.0), trunk(JOINTS[2]), trunk(JOINTS[3]), end]


def front_foot(ring):
    """The lower edge of the front of the head, below ring 0: on the straight lines between the points of the underside."""
    foot = ring.copy()
    foot[3], foot[5] = (3.2, 2.8, 0.9), (4.8, -1.6, 0.9)
    for k, a, b, share in ((1, 0, 3, 1 / 3), (2, 0, 3, 2 / 3), (4, 3, 5, 1 / 2), (6, 5, 8, 1 / 3), (7, 5, 8, 2 / 3)):
        foot[k] = foot[a] * (1 - share) + foot[b] * share
    return foot


def under_ring(ring, i):
    """The underside below a ring: four points, flat in the middle, the edges shared with the upper side."""
    if i == 0:
        return front_foot(ring)[[0, 3, 5, 8]]
    points = [ring[0]]
    for share, line in ((0.72, 0), (0.72, -1)):
        points.append((ring[line, 0], ring[line, 1] * share, along(UNDER, ring[line, 0])))
    return np.array([*points, ring[-1]], float)


def evenly(contour, count):
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fringe(side):
    """Rays of the dorsal (1) or anal fin (-1) as (base, tip) pairs of (d, x)."""
    if side > 0:
        tips, start, end, edge, count = DORSAL_TIPS, 2.8, 76.8, DORSAL_EDGE, DORSAL_RAYS
    else:
        tips, start, end, edge, count = VENTRAL_TIPS, 21.4, 76.2, VENTRAL_EDGE, ANAL_RAYS
    base = evenly([(d, along(edge, d)) for d in np.linspace(start, end, 160)], count)
    return np.stack([base, evenly(tips, count)], axis=1)


def caudal_rays():
    """The tail fin: a rounded fan."""
    half = evenly([(100.0, 0.0), (99.7, 3.0), (98.8, 5.8), (97.0, 8.0), (94.4, 9.2)], 8)
    tips = [(d, h) for d, h in half[:0:-1]] + [(d, -h) for d, h in half]
    return np.array([((78.6, 4.7 * s), tip) for s, tip in zip(np.linspace(1, -1, 15), tips)])


def paired_fins():
    """Fins that stand off the body, in planes of their own: p along the fin, q across it."""
    share = np.linspace(0, 1, 10)
    tips = evenly([(9.0, 3.0), (10.8, 2.2), (11.4, 0.8), (10.6, -0.9), (8.6, -2.2), (6.4, -2.7)], 10)
    pectoral = [((0.0, q), tuple(t)) for q, t in zip(np.interp(share, [0, 1], [1.5, -1.5]), tips)]
    tips = evenly([(2.2, 2.0), (3.6, 0.2), (4.4, -2.0), (4.2, -4.2), (3.0, -5.6)], 7)
    pelvic = [((0.0, q), tuple(t)) for q, t in zip(np.linspace(2.9, -2.9, 7), tips)]
    return {"pectoral": Fin(pectoral, [0, 3, 6, 9], pad=0.4, embed=1.0), "pelvic": Fin(pelvic, [0, 2, 4, 6], pad=0.4, embed=1.2)}


# How the paired fins stand: origin, direction of the rays, direction across, density of the texture. The pelvic fins
# have a long base along the edge of the belly.
PAIRED = {
    "pectoral_left": ("pectoral", (26.6, -1.8, 11.0), (0.965, 0.14, 0.20), (-0.14, 0.98, 0.0), DENSITY),
    "pectoral_right": ("pectoral", (26.6, -1.8, 0.35), (1.0, 0.0, -0.012), (0.0, 1.0, 0.0), UNDER_DENSITY),
    "pelvic_left": ("pelvic", (17.4, -16.0, 1.7), (-0.63, -0.77, -0.05), (-0.77, 0.63, 0.0), DENSITY),
    "pelvic_right": ("pelvic", (18.0, -15.4, 0.9), (-0.63, -0.77, -0.02), (-0.77, 0.63, 0.0), UNDER_DENSITY),
}

UNDER_GAP = 0.28


def fin_height(d, x, share):
    """The fringe slopes down from the edge of the body and ripples along its own edge."""
    ripple = 0.95 + 0.40 * np.sin(2 * np.pi * (d + 0.35 * abs(x)) / 15.5)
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
        mesh.add([place(p - np.array([0, 0, UNDER_GAP])) for p in np.array(below)], [under_uv(d, x) for d, x, _ in below], island="under_fringe")


def fringe_strip(rays, tips, first, last, pieces):
    """Inner and outer corners of a strip over the rays `first` to `last` that covers every tip between."""
    columns = np.linspace(first, last, pieces + 1)
    near = np.clip(np.floor(columns).astype(int), 0, len(rays) - 2)
    share = (columns - near)[:, None, None]
    picked = rays[near] * (1 - share) + rays[near + 1] * share
    way = picked[:, 1] - picked[:, 0]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    inner, outer = picked[:, 0] - 2.4 * way, picked[:, 1] + 0.2 * way
    contour, share = evenly(tips, 300), np.linspace(0, len(rays) - 1, 300)
    for _ in range(6):
        for a in range(len(outer) - 1):
            edge = unit(outer[a + 1] - outer[a])
            out = np.array([-edge[1], edge[0]])
            out *= np.sign(out @ (outer[a] - inner[a]))
            rel = contour - outer[a]
            beside = (share >= columns[a]) & (share <= columns[a + 1])
            over = (rel[beside] @ out).max(initial=-1) + 0.2
            if over > 0:
                outer[a] += over * out
                outer[a + 1] += over * out
    return inner, outer


def add_fringe(model, side, far=False):
    """The fin's sheet, cut at the joints of the body so that each stretch moves with the bone beside it. It shows the
    texels right above it, so neighbours may overlap and nothing shows when they come apart."""
    rays = fringe(side)
    name, tips = ("dorsal_fin", DORSAL_TIPS) if side > 0 else ("anal_fin", VENTRAL_TIPS)
    count = len(rays) - 1
    joint = [float(np.interp(d, rays[:, 0, 0], np.arange(count + 1))) for d in JOINTS[:2]]
    limits = [(1, -0.3, joint[0]), (2, joint[0], joint[1]), (3, joint[1], count + 0.3)]
    pieces = {1: 8 if side > 0 else 4, 2: 6, 3: 4} if not far else {1: 4 if side > 0 else 2, 2: 2, 3: 2}
    overlap = 1.2
    for number, start, end in limits:
        mesh = Mesh() if far else model.mesh(f"{name}_{number}")
        inner, outer = fringe_strip(rays, tips, start - overlap * (number > 1), end + overlap * (number < 3), pieces[number])
        below_inner, below_outer = fringe_strip(rays, tips, start, end, pieces[number])  # these do not overlap: they would show from above
        for a in range(pieces[number]):
            corners, below = ([(*p, fin_height(*p, s)) for p, s in ((i[a], 0.0), (i[a + 1], 0.0), (o[a + 1], 1.0), (o[a], 1.0))] for i, o in ((inner, outer), (below_inner, below_outer)))
            add_sheet(mesh, corners, far, below)
        if far:
            model.far[f"{name}_{number}"] = mesh


def add_caudal(mesh, far=False):
    ds = (77.6, 90.0, 100.2)
    lines = [1.0, 0.0, -1.0] if far else [1.0, 0.5, 0.0, -0.5, -1.0]
    for a, b in zip(ds, ds[1:]):
        for s, t in zip(lines, lines[1:]):
            corners = []
            for d, q in ((a, s), (b, s), (b, t), (a, t)):
                corners.append((d, np.interp(d, [77.6, 90.0, 95.0], [4.6, 8.5, 9.8]) * q, np.interp(d, [77.6, 90.0, 100], [2.0, 1.9, 1.0]) + (0.55 * (1 - abs(q)) if d > 80 else 0)))
            add_sheet(mesh, corners, far)


def skin_height(upper, d, x):
    """Height of the upper side at a place."""
    for i in range(len(upper) - 1):
        for k in range(LINES - 1):
            quad = np.array([upper[i][k], upper[i + 1][k], upper[i + 1][k + 1], upper[i][k + 1]])
            for tri in (quad[[0, 1, 2]], quad[[0, 2, 3]]):
                matrix = np.array([tri[:, 0], tri[:, 1], np.ones(3)])
                if abs(np.linalg.det(matrix)) > 1e-6:
                    weights = np.linalg.solve(matrix, [d, x, 1])
                    if weights.min() > -1e-6:
                        return float(weights @ tri[:, 2])
    raise ValueError((d, x))


def add_eye(mesh, eye, first, upper, far=False):
    """A stalk of speckled skin with the iris as a flat plate on it, tilted towards the glance."""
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
    centre = place((d, x + 0.5 * outer, skin_height(upper, d, x) + EYE_RISE))
    iris = [centre + SCALE * radius * (np.cos(a) * level + np.sin(a) * rise) for a in angles]
    foot = []
    for a in angles:
        behind, inside = np.cos(a), np.sin(a)
        at = d + behind * (back if behind > 0 else front), x - outer * inside * (inwards if inside > 0 else outwards)
        foot.append(place((*at, skin_height(upper, *at) - (0.5 if far else 0.15))))
    # a stalk: it stays narrow most of the way down and then runs out into the skin
    shoulder = [a * (0.40, 0.66, 0.40) + b * (0.60, 0.34, 0.60) for a, b in zip(iris, foot)]
    rings = []
    for points, reach in zip((iris, shoulder, foot), EYE_REACH):
        rings.append([(p, corner + EYE_DENSITY * reach * np.array([np.cos(a), -np.sin(a)]), (reach * np.cos(a), reach * np.sin(a))) for p, a in zip(points, angles)])
    inside = centre - (0, 4 * SCALE, 0)
    faces = [[rings[0][j] for j in quad] for quad in (((0, 1, 2, 3),) if far else ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)))]
    for near, wide in zip(rings, rings[1:]):
        faces += [[wide[j], wide[(j + 1) % count], near[(j + 1) % count], near[j]] for j in range(count)]
    for face in faces:
        mesh.add([p for p, _, _ in face], [uv for _, uv, _ in face], inside=inside, island="eye", attrs=[a for _, _, a in face], mirrored=not first or far)


def jaw_uv():
    """The jaw unrolled: along it one way, round it the other."""
    way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(JAW.mean(axis=1), axis=0), axis=1))])
    arc = np.concatenate([np.zeros((len(JAW), 1)), np.cumsum(np.linalg.norm(np.diff(JAW, axis=1), axis=2), axis=1)], axis=1)
    return np.stack([np.repeat(way[:, None], JAW.shape[1], axis=1), arc], axis=2) * DENSITY + LAYOUT["jaw"] + 1


def top_quad(mesh, upper, corners, borrowed=False, shown=None):
    """Quad over (ring, line) corners of the upper side; `shown` moves its points without moving its texels."""
    points = [place(upper[i][k]) for i, k in corners] if shown is None else shown
    uvs = [top_uv(*upper[i][k][:2]) for i, k in corners]
    if corners[0][0] == GILL and corners[1][0] == GILL_FOOT:  # too narrow for texels of its own: it shows the shadow behind it
        uvs, borrowed = [uv + (1.6, 0) for uv in uvs], True
    mesh.add(points, uvs, outward=(0, 1, 0.05), island="top", attrs=[(*upper[i][k], k, i) for i, k in corners], mirrored=borrowed)


def under_quad(mesh, under, corners, borrowed=False, shown=None):
    points = [place(under[i][k]) for i, k in corners] if shown is None else shown
    mesh.add(points, [under_uv(*under[i][k][:2]) for i, k in corners], outward=(0, -1, 0), island="under", attrs=[(*under[i][k], k, i) for i, k in corners], mirrored=borrowed)


def add_skin(mesh_of, upper, under, rings, lines, borrowed=False):
    for i, j in zip(rings, rings[1:]):
        for k, m in zip(lines, lines[1:]):
            top_quad(mesh_of(i), upper, [(i, k), (j, k), (j, m), (i, m)], borrowed)


def add_under(mesh_of, under, rings, borrowed=False):
    for i, j in zip(rings, rings[1:]):
        for k in range(3):
            under_quad(mesh_of(i), under, [(i, k), (j, k), (j, k + 1), (i, k + 1)], borrowed)


def add_front(mesh, ring, lines, borrowed=False):
    """The steep front of the head from the edge of the upper side down, and the way into the mouth."""
    foot = front_foot(ring)
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))]) * DENSITY + LAYOUT["lip"][0] + 1
    low, high = LAYOUT["lip"][1] + 13, LAYOUT["lip"][1] + 1
    for k, m in zip(lines, lines[1:]):
        mesh.add([place(ring[k]), place(ring[m]), place(foot[m]), place(foot[k])], [(way[k], high), (way[m], high), (way[m], low), (way[k], low)],
                 outward=(-0.8 if k >= 4 else 0.4, 0.1, -1), island="lip", attrs=[(k, 0.0), (m, 0.0), (m, 1.0), (k, 1.0)], mirrored=borrowed)


def add_knobs(mesh_at, upper):
    """The largest tubercles as blunt little pyramids. They show the pale spot painted beneath them."""
    for d, x, r, height in KNOBS:
        base = [(d + r * a, x + r * b) for a, b in ((-1, 0), (0, 1), (1, 0), (0, -1))]
        points = [np.array([*p, skin_height(upper, *p) - 0.12]) for p in base]
        tip = np.array([d + 0.2 * r, x, skin_height(upper, d, x) + height])
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            corners = [points[a], points[b], tip]
            mesh_at(d).add([place(p) for p in corners], [top_uv(d + 0.55 * (p[0] - d), x + 0.55 * (p[1] - x)) for p in corners], inside=place((d, x, points[0][2] - 1)), island="top", mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    upper = upper_rings()
    under = [under_ring(ring, i) for i, ring in enumerate(upper)]
    axis = lambda d: tuple(place((d, 0.0, 0.62 * float(along(RIDGE, d)))))
    model.bone("root", None, place((50, 0, 5)))
    body = model.bone("body", "root", place((32, 0, 5)))
    rear = model.bone("rear", "body", axis(JOINTS[0]))
    tail = model.bone("tail", "rear", axis(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", axis(JOINTS[2]))
    jaw = model.bone("jaw", "body", place(JAW_PIVOT))
    for name, table in (("dorsal_fin", DORSAL_EDGE), ("anal_fin", VENTRAL_EDGE)):
        for number, parent, d in ((1, "body", 25 if table is DORSAL_EDGE else 31), (2, "rear", 48), (3, "tail", 65)):
            model.bone(f"{name}_{number}", parent, place((d, along(table, d), along(EDGE, d))))
    for name, (_, origin, *_) in PAIRED.items():
        model.bone(name, "body", place(origin))

    bone_of = lambda i: body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
    every = range(len(upper))
    add_skin(bone_of, upper, under, every, range(LINES))
    add_under(bone_of, under, [i for i in every if i not in (GILL_FOOT, 8)])
    add_front(body, upper[0], range(LINES))
    for index, eye in enumerate(EYES):
        add_eye(body, eye, index == 0, upper)
    add_knobs(lambda d: body if d < JOINTS[0] else rear if d < JOINTS[1] else tail, upper)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        centre = np.array(axis(JOINTS[JOINT_RINGS[index]]))
        for rings, quad, count in ((upper, top_quad, LINES - 1), (under, under_quad, 3)):
            sunk = [(place(p) - centre) * (0.90, 0.78, 1) + centre - (0, 0, 2.6 * SCALE) for p in rings[index]]
            for k in range(count):
                quad(mesh, rings, [(index, k), (index, k), (index, k + 1), (index, k + 1)], True, [sunk[k], place(rings[index][k]), place(rings[index][k + 1]), sunk[k + 1]])

    uvs, last = jaw_uv(), JAW.shape[1] - 1
    for i in range(len(JAW) - 1):
        for k in range(last):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            jaw.add([place(JAW[c]) for c in corners], [uvs[c] for c in corners], inside=place(JAW[i:i + 2].mean(axis=(0, 1))), island="jaw", attrs=[(c[0], c[1]) for c in corners])
        # its inner side, the floor of the mouth, is as dark as the cleft
        corners = [(i, 0), (i + 1, 0), (i + 1, last), (i, last)]
        dark = np.array(LAYOUT["lip"]) + (45, 11)
        jaw.add([place(JAW[c]) for c in corners], [dark + (a, b) for a, b in ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))], inside=place(JAW[i:i + 2].mean(axis=(0, 1))), island="lip", mirrored=True)
    for tip in ((0, 1, 2, 4), (2, 3, 4)):
        jaw.add([place(JAW[0, k]) for k in tip], [uvs[0, k] + (0.6, 0) for k in tip], outward=(0, 0, -1), island="jaw", mirrored=True)

    parts = paired_fins()
    for name, (kind, origin, p_axis, q_axis, density) in PAIRED.items():
        p_axis, q_axis = (unit((x, y, d)) * SCALE for d, x, y in (p_axis, q_axis))
        parts[kind].add_to(model.mesh(name), place(origin), p_axis, q_axis, density, LAYOUT[name], name, outward=(0, 1, 0) if name.endswith("left") else (0, -1, 0))
    for side in (1, -1):
        add_fringe(model, side)
    add_caudal(caudal)
    add_far(model, upper, under)
    return model, parts


def add_far(model, upper, under):
    """The version seen from afar: the same outline, dome and texels with fewer rings and lines."""
    for name in ("body", "rear", "tail", "caudal_fin", "jaw", "pectoral_right", "pelvic_right"):
        model.far[name] = Mesh()
    mesh_of = lambda i: model.far["body" if i < FIRST_REAR else "rear" if i < FIRST_TAIL else "tail" if i < FIRST_CAUDAL else "caudal_fin"]
    last = len(upper) - 1
    add_skin(mesh_of, upper, under, [0, 1, 2, GILL, 6, FIRST_REAR, 9, FIRST_TAIL, FIRST_CAUDAL, last], [0, 1, 2, 4, 6, 7, 8], True)
    add_under(mesh_of, under, [0, 2, 6, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL, last], True)
    add_front(model.far["body"], upper[0], (0, 3, 4, 6, 8), True)
    for eye in EYES:
        add_eye(model.far["body"], eye, False, upper, far=True)
    uvs = jaw_uv()
    for i, j, k, m in ((0, 2, 0, 2), (2, 3, 0, 2), (0, 2, 2, 4), (2, 3, 2, 4)):
        corners = [(i, k), (j, k), (j, m), (i, m)]
        model.far["jaw"].add([place(JAW[c]) for c in corners], [uvs[c] for c in corners], inside=place(JAW.mean(axis=(0, 1))), island="jaw", mirrored=True)
    for side in (1, -1):
        add_fringe(model, side, far=True)
    add_caudal(model.far["caudal_fin"], far=True)


# ---------------------------------------------------------------------------------------------
# Colours. Painters get the place on the animal of every texel: d, x, y, the line across k and the ring i.

SAND, DEEP, PALE = (156, 139, 108), (112, 95, 71), (208, 196, 166)
DARK, SPOT = (62, 48, 35), (82, 63, 43)
# The line makes a high arch over the pectoral fin and runs straight from there on.
LATERAL = [(23.6, 6.8), (25.2, 9.2), (28.0, 10.8), (31.4, 10.6), (34.4, 8.6), (37.0, 5.2), (39.4, 2.4), (42.4, 0.8), (46.0, 0.1), (82.0, 0.0)]
# Large blotches, each a crowd of dots: d, x, radius, strength.
BLOTCHES = [(47.5, 0.6, 2.7, 1.0), (33.0, 14.6, 2.2, 0.8), (34.0, -8.6, 2.2, 0.8), (57.6, 9.0, 2.3, 0.85), (58.4, -8.2, 2.3, 0.85), (44.6, 16.4, 2.0, 0.7), (45.4, -13.6, 2.0, 0.7), (26.0, 18.4, 1.7, 0.6),
            (27.4, -13.4, 1.7, 0.6), (38.6, 24.0, 1.9, 0.7), (37.0, -20.0, 1.9, 0.7), (66.4, 1.0, 2.0, 0.75), (53.0, 20.2, 1.7, 0.6), (53.6, -16.0, 1.7, 0.6), (16.4, 12.4, 1.5, 0.5), (74.0, -1.0, 1.4, 0.55),
            (39.6, 6.6, 1.5, 0.5), (65.0, 9.6, 1.5, 0.55), (15.0, -5.8, 1.5, 0.5)]


def crowd(d, x, cell, radius, seed, keep=1.0, soft=0.32):
    """Dots without order, one in each cell of a grid: 0..1. `radius` in hundredths, `keep` the share of cells with a dot."""
    d, x = 0.86 * d - 0.51 * x, 0.51 * d + 0.86 * x  # turned, or the rows of the grid would show between the texels
    gx, gy, best = np.floor(d / cell), np.floor(x / cell), np.zeros(np.shape(d))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            a, b = gx + i, gy + j
            luck = lambda n: paintkit.cell_random(a, b, seed + n)
            away = np.hypot(d - (a + 0.18 + 0.64 * luck(0)) * cell, x - (b + 0.18 + 0.64 * luck(1)) * cell)
            size = radius * (0.75 + 0.5 * luck(2))
            best = np.maximum(best, step(size + soft / 2, size - soft / 2, away) * (luck(3) < keep))
    return best


def ground(d, x):
    """Sand: soft clouds of grey and brown."""
    cloud = 0.65 * noise(d * 0.10, x * 0.10, 1) + 0.35 * noise(d * 0.27, x * 0.27, 2)
    colour = ramp(cloud, [0.18, 0.42, 0.60, 0.85], [(134, 118, 90), (148, 131, 101), SAND, (168, 152, 122)])
    return mix(colour, (150, 146, 130), 0.40 * step(0.45, 0.75, noise(d * 0.13 + 5, x * 0.13, 3)))


def pattern(colour, d, x):
    """Fine dots everywhere, larger spots between them, and blotches in which the dots stand close."""
    blotch = np.zeros(np.shape(d))
    for index, (a, b, r, strength) in enumerate(BLOTCHES):
        away = np.hypot(d - a, x - b) + 1.0 * (noise(d * 0.9 + index, x * 0.9, 26) - 0.5)
        blotch = np.maximum(blotch, strength * step(r + 0.4, 0.55 * r, away))
    colour = mix(colour, (186, 172, 142), 0.42 * crowd(d, x, 4.6, 1.0, 101, 0.45, 0.9) * (1 - blotch))
    colour = mix(colour, DEEP, 0.50 * blotch)
    colour = mix(colour, SPOT, 0.46 * crowd(d, x, 1.55, 0.42, 111, 0.92))
    colour = mix(colour, SPOT, 0.66 * crowd(d, x, 3.9, 0.82, 121, 0.72, 0.5))
    return mix(colour, DARK, 0.62 * blotch * crowd(d, x, 1.35, 0.52, 131))


def line(d, x, points, half, soft=0.25):
    return step(half + soft, half, paintkit.polyline_distance(d, x, points)[0])


def paint_top(attrs):
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    colour = pattern(ground(d, x), d, x)
    # Tubercles: small pale knobs with a shadow behind them, the largest where the model has them too.
    knob = crowd(d, x, 4.3, 0.50, 141, 0.62) * step(9, 14, d)
    colour = mix(colour, DARK, 0.30 * crowd(d - 0.45, x, 4.3, 0.62, 141, 0.62) * step(9, 14, d))
    colour = mix(colour, PALE, 0.62 * knob)
    for a, b, r, _ in KNOBS:
        away = np.hypot(d - a, x - b)
        colour = mix(colour, DEEP, 0.45 * step(r + 0.9, r + 0.1, away))
        colour = mix(colour, PALE, 0.72 * step(r, 0.45 * r, away))
    # Form: the light from above flattens every slope, so it is painted. Brightest along the ridge, dark towards the edge.
    colour *= np.interp(k, [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 7.5, 8], [0.80, 0.87, 0.93, 1.01, 1.06, 1.08, 1.06, 1.01, 0.93, 0.87, 0.80])[..., None]
    segment = np.sin(2 * np.pi * (d + 0.30 * np.abs(x)) / 3.0)
    colour *= (1 + 0.020 * segment * step(30, 38, d) * step(80, 73, d))[..., None]
    away = paintkit.polyline_distance(d, x, LATERAL)[0]
    colour = mix(colour, DARK, 0.42 * step(0.80, 0.35, away) * (d > 23.4))
    colour = mix(colour, (196, 181, 148), 0.62 * (away < 0.20) * (d > 23.4))

    # Head: the edges of cheek and gill cover, a paler rim and the shadow behind it.
    side = step(1.0, 2.0, k) * step(8.0, 7.3, k)
    colour = mix(colour, (198, 183, 150), 0.50 * side * step(GILL - 0.12, GILL - 0.03, ring) * (ring <= GILL))
    colour = mix(colour, (50, 39, 29), 0.66 * side * (ring > GILL + 0.01) * step(GILL_FOOT + 0.22, GILL_FOOT, ring))
    cheek = [(16.4, 9.0), (17.9, 4.0), (18.8, -1.4), (19.2, -5.6), (17.8, -9.6), (15.0, -12.2)]
    colour = mix(colour, DARK, 0.42 * line(d - 0.35, x, cheek, 0.16, 0.55))
    colour = mix(colour, (192, 177, 145), 0.34 * line(d + 0.35, x, cheek, 0.14, 0.28))
    for eye in EYES:
        a, b = eye["centre"]
        colour = mix(colour, DEEP, 0.45 * step(4.6, 2.8, np.hypot(d - a, x - b)))
    # The bone of the upper jaw lies as a plate along the cleft; behind it a groove. Two nostrils before the eyes.
    colour = mix(colour, DARK, 0.52 * line(d, x, [(4.6, 0.2), (7.4, -2.6), (9.6, -6.3), (10.6, -8.2)], 0.14, 0.42))
    colour = mix(colour, (178, 156, 124), 0.50 * step(0.55, 0.15, ring) * step(3.4, 4.3, k) * step(7.6, 6.8, k))
    for a, b in ((4.0, 3.6), (5.0, 4.5)):
        colour = mix(colour, (44, 34, 27), 0.72 * (np.hypot(d - a, x - b) < 0.42))
    return mix(colour, (170, 151, 118), 0.45 * step(1.9, 0.9, np.hypot((d - 27.4) * 1.4, x + 1.8)))  # fleshy base of the pectoral fin


def fin_spots(colour, along_ray, number, seed, rows, strength):
    """Spots drawn out along the rays, in loose rows."""
    shifted = along_ray * rows + 0.55 * (noise(number * 0.37, 0 * number, seed + 1) - 0.5)
    luck = noise(number * 0.80 + 0.5, np.floor(shifted) * 3.7, seed)
    spot = step(0.42, 0.18, np.abs(shifted % 1 - 0.5) + 0.10 * paintkit.cell_random(number, np.floor(shifted), seed + 2)) * step(0.50, 0.66, luck)
    return mix(colour, SPOT, strength * spot)


def in_flesh(rays, d, x):
    """The places on the body's side of the line on which a fin's rays stand."""
    side = np.sign(rays[0, 0, 1])
    return (d > rays[0, 0, 0]) & (d < rays[-1, 0, 0]) & (x * side <= np.interp(d, rays[:, 0, 0], rays[:, 0, 1] * side) + 0.1) & (x * side > 0)


def paint_fringe(rays, d, x):
    """Pale rays with a sandy membrane; the dots of the body thin out onto it and become streaks along the rays."""
    m = paintkit.FinMap(d, x, rays)
    colour = mix(ground(d, x), (166, 148, 116), 0.5)
    ray, number = m.ray < 0.22, np.round(m.position * (m.count - 1))
    colour = mix(colour, DEEP, 0.30 * ~ray)
    colour = mix(colour, (186, 170, 137), 0.40 * ray)
    colour = mix(colour, SPOT, 0.42 * crowd(d, x, 1.55, 0.42, 111, 0.92) * step(0.75, 0.1, m.along))
    colour = fin_spots(colour, m.along, number, 37 + int(rays[0, 0, 1] < 0), 5 if rays[0, 0, 1] > 0 else 4, 0.56 * step(8, 25, d))
    colour = mix(colour, (212, 199, 170), 0.62 * step(0.88, 0.97, m.along))
    colour *= (1 - 0.20 * step(0.14, 0.0, m.along))[..., None]
    # Between the straight edges of the skin and the curve on which the rays stand there is flesh.
    flesh = in_flesh(rays, d, x)
    colour = np.where(flesh[..., None], pattern(ground(d, x), d, x) * 0.80, colour)
    # the rays reach a little beyond the membrane
    return colour, (m.inside & (m.along <= 1 - 0.09 * np.sin(np.pi * m.across))) | flesh


def paint_tail(d, x):
    m = paintkit.FinMap(d, x, caudal_rays())
    colour = mix(ground(d, x), (160, 142, 111), 0.5)
    twig = (np.abs(m.across - 0.5) * m.gap < 0.17) & (m.along > 0.5)
    ray, number = m.ray < 0.24, np.round(m.position * (m.count - 1))
    colour = mix(colour, DEEP, 0.26 * ~ray)
    colour = mix(colour, (188, 172, 139), 0.42 * ray + 0.20 * (twig & ~ray))
    colour = mix(colour, SPOT, 0.36 * crowd(d, x, 1.55, 0.42, 111, 0.92) * step(0.5, 0.1, m.along))
    colour = fin_spots(colour, m.along, number, 43, 7, 0.70 * step(0.05, 0.2, m.along))
    colour = mix(colour, (212, 199, 170), 0.62 * step(0.92, 0.985, m.along))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_under(attrs):
    """White: a cool sheen over the muscles, faint pink at the head, the slit of the gills."""
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    colour = np.broadcast_to(np.array((243, 239, 231), float), d.shape + (3,)).copy()
    colour = mix(colour, (224, 229, 234), 0.50 * step(0.45, 0.75, noise(d * 0.09, x * 0.11, 51)))
    colour = mix(colour, (247, 226, 214), 0.45 * step(28, 8, d))
    segment = np.sin(2 * np.pi * (d + 0.32 * np.abs(x)) / 3.9)
    colour *= (1 + 0.020 * segment * step(30, 38, d))[..., None]
    colour = mix(colour, (208, 206, 206), 0.50 * step(0.7, 0.3, paintkit.polyline_distance(d, x, LATERAL)[0]) * (d > 23.4))
    colour = mix(colour, (214, 210, 216), 0.50 * step(1.0, 0.4, np.hypot((d - 29) / 7.5, (x + 11) / 7.0)))
    colour = mix(colour, (180, 152, 142), 0.70 * line(d, x, [(20.8, 13.0), (24.0, 7.0), (26.0, 2.4), (25.8, -2.4), (24.0, -7.4), (20.8, -12.4), (17.6, -15.6)], 0.28, 0.55))
    return mix(colour, (178, 160, 128), 0.55 * np.maximum(step(0.14, 0.0, k), step(2.86, 3.0, k)))


def paint_under_fins(d, x):
    """The fringe and the tail from below: whitish, with faint rays. Cut a little short, so that no white rim shows from above."""
    result = []
    for side in (1, -1, 0):
        m = paintkit.FinMap(d, x, fringe(side) if side else caudal_rays())
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(234, 228, 215), (225, 216, 198), (208, 195, 170)])
        colour = mix(colour, (188, 172, 146), 0.30 * step(0.60, 0.40, noise(m.position * m.count * 0.5, m.along * 1.2, 55 + side)))
        limit = m.inside & (m.along <= (0.86 if side else 0.93)) & (np.abs(m.position - 0.5) < (0.485 if side else 0.45))
        if side:
            limit |= in_flesh(fringe(side), d, x)
        result.append((colour, limit, d > 78.6 if side == 0 else (np.sign(x) == side) & (d < 78.6)))
    return result


def paint_eye(attrs):
    """Speckled skin with an iris of pale gold; a flap hangs from above into the pupil and leaves a dark crescent."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [1.9, 2.6, 3.6, 5.0], [(182, 165, 131), (164, 146, 114), (146, 129, 100), (130, 113, 86)])
    colour = mix(colour, SPOT, 0.50 * crowd(a + 20, b + 20, 1.3, 0.34, 71, 0.8))
    colour = np.where((r < 2.10)[..., None], (106, 87, 62), colour)
    colour = np.where((r < 1.66)[..., None], (176, 151, 98), colour)
    pupil = np.hypot(a / 1.15, b + 0.05) < 1.15
    flap = np.hypot(a / 0.72, b - 0.95) < 0.95
    colour = np.where(pupil[..., None], (14, 14, 20), colour)
    return np.where((pupil & flap)[..., None], (158, 136, 90), colour)


def paint_lip(attrs):
    """The front of the head: skin that pales downwards; at the mouth the lip and below it the dark of the cleft."""
    k, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0.0, 0.5, 1.0], [(136, 119, 91), (154, 137, 107), (200, 187, 161)])
    skin_lip = ramp(v, [0.0, 0.25, 0.6, 1.0], [(182, 156, 124), (172, 146, 116), (168, 148, 118), (208, 195, 170)])
    flesh = ramp(v, [0.0, 0.16, 0.34, 0.55, 1.0], [(182, 156, 124), (190, 156, 130), (150, 108, 92), (78, 44, 40), (64, 36, 34)])
    colour = mix(colour, skin_lip, step(2.6, 3.4, k))
    return mix(colour, flesh, step(3.95, 4.05, k))


def paint_jaw(attrs):
    """Pale roll of the lip, sandy chin with dots, white below."""
    i, k = attrs[..., 0], attrs[..., 1]
    colour = ramp(k, [0.0, 0.5, 1.0, 1.3, 2.0, 2.6, 3.0, 4.0], [(170, 141, 114), (178, 153, 123), (156, 137, 107), (138, 121, 92), (152, 135, 105), (206, 193, 168), (232, 225, 212), (236, 231, 220)])
    return mix(colour, SPOT, 0.48 * crowd(i * 3.9 + 20, k * 2.4 + 20, 1.55, 0.42, 81, 0.9) * (k > 1.05) * step(2.6, 2.1, k))


def paint_paired(name, p, q, fin):
    m = paintkit.FinMap(p, q, fin.rays)
    ray = m.ray < (0.20 if name.endswith("left") else 0.3)
    if name.endswith("right"):
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(240, 234, 222), (232, 224, 208), (242, 236, 226)])
        colour = mix(colour, (200, 186, 166), 0.45 * ray)
    else:
        colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(164, 146, 114), (152, 135, 105), (160, 143, 112), (204, 190, 160)])
        colour = mix(colour, (190, 174, 142), 0.42 * ray)
        colour = fin_spots(colour, m.along, np.round(m.position * (m.count - 1)) * 1.6, 91, 4, 0.70)
    return colour, m.inside & (m.along <= 1 - 0.07 * np.sin(np.pi * m.across))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d = (xs + 0.5 - LAYOUT["top"][0]) / DENSITY
    x = TOP_X - (ys + 0.5 - LAYOUT["top"][1]) / DENSITY
    # Body first, its colours spread a little; the fins fill what is left beside it.
    for name, painter in (("top", paint_top), ("under", paint_under), ("jaw", paint_jaw), ("lip", paint_lip), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs[mask][None])[0]
        alpha |= mask
    body = ~paintkit.grow(~paintkit.grow(alpha, 1), 1)  # with the narrow strip under the edge of the gill cover
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    ud, ux = (ys + 0.5 - LAYOUT["under"][1]) / UNDER_DENSITY, TOP_X - (xs + 0.5 - LAYOUT["under"][0]) / UNDER_DENSITY
    sheets = {island: (paintkit.coverage([face for face in faces if face.island == island], WIDTH, HEIGHT) > 0) & ~body for island in ("fringe", "under_fringe")}
    upper, lower = ((a[sheets[island]][None], b[sheets[island]][None]) for island, a, b in (("fringe", d, x), ("under_fringe", ud, ux)))
    d, x = upper
    painted = [("fringe", *paint_fringe(fringe(side), d, x), (np.sign(x) == side) & (d < 78.6)) for side in (1, -1)]
    painted.append(("fringe", *paint_tail(d, x), d > 78.6))
    painted += [("under_fringe", *layer) for layer in paint_under_fins(*lower)]
    for island, fin_colour, inside, where in painted:
        rows, columns = np.nonzero(sheets[island])
        for texels, seen in (((inside & where)[0], True), ((~inside & where)[0], False)):
            alpha[rows[texels], columns[texels]] = seen
            if seen:
                colour[rows[texels], columns[texels]] = fin_colour[0, texels]
    for name in PAIRED:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, inside = paint_paired(name, attrs[mask][None, :, 0], attrs[mask][None, :, 1], parts[PAIRED[name][0]])
        colour[mask], alpha[mask] = fin_colour[0], inside[0]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Positive X rotation lifts what lies behind the pivot; negative Y opens the jaw towards the belly.

FRINGES = [(f"{name}_{number}", sign, number) for number in (1, 2, 3) for name, sign in (("dorsal_fin", 1), ("anal_fin", -1))]


def pitch_wave(clip, chain):
    """The body waves up and down: (bone, amplitude, lag), as animkit.yaw_wave does sideways."""
    for bone, amplitude, lag in chain:
        clip.rotate(bone, lambda phase, a=amplitude, l=lag: (a * animkit.sine(phase, 1, l), 0, 0))


def flap(clip, amplitude, lag, step_lag):
    """The fringe follows the wave: its stretches beat up and down one after the other, both sides together."""
    for bone, sign, number in FRINGES:
        clip.rotate(bone, lambda phase, s=sign, l=lag + step_lag * (number - 1): (0, 0, s * amplitude * animkit.sine(phase, 1, l)))


def animations():
    clips = {}

    # Lying on the ground: a slow breath stirs the jaw, one stretch of the fringe after the other ripples, the pectoral lifts a little.
    idle = animkit.Clip(3.0, 36)
    breath = lambda phase, lag=0: max(0.0, animkit.sine(phase, 1, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (0, -3.5 * breath(phase), 0))
    idle.rotate("pectoral_left", lambda phase: (4.0 * breath(phase, 40), 0, 0))
    for bone, sign, number in FRINGES:
        idle.rotate(bone, lambda phase, s=sign, l=60 * number + (60 if sign > 0 else 100): (0, 0, 2.5 * s * breath(phase, l)))
    clips["idle"] = idle

    # Gliding just above the ground at half a length a second: a wave and a half each second.
    swim = animkit.Clip(0.7, 20)
    pitch_wave(swim, [("body", 2.6, 0), ("rear", 6.5, 65), ("tail", 9.5, 130), ("caudal_fin", 11.5, 195)])
    flap(swim, 5.5, 120, 55)
    swim.track("root", "position", lambda phase: (0, 0.75 + 0.09 * animkit.sine(phase, 1, 200), 0))
    swim.rotate("pectoral_left", lambda phase: (1 + 3 * animkit.sine(phase, 1, 60), 0, 0))
    clips["swim"] = swim

    # Fleeing: five waves a second, nearly twice as wide.
    dart = animkit.Clip(0.2, 12)
    pitch_wave(dart, [("body", 4.8, 0), ("rear", 12.0, 65), ("tail", 16.0, 130), ("caudal_fin", 18.0, 195)])
    flap(dart, 3.5, 120, 60)
    dart.track("root", "position", lambda phase: (0, 1.3 + 0.14 * animkit.sine(phase, 1, 200), 0))
    dart.hold("pectoral_left", "rotation", (-4, 0, 0))
    clips["dart"] = dart

    # Out of the water it stays flat and slaps head and tail up, twice hard, then once weakly.
    flop = animkit.Clip(1.8, 40)

    def curl(phase):
        beat = max(0.0, np.sin(2 * np.pi * 3 * phase)) ** 0.8
        return beat * (1.0 if phase < 2 / 3 else 0.35)
    flop.rotate("body", lambda phase: (-11 * curl(phase), 0, 0))
    flop.track("root", "position", lambda phase: (0, 0.12 * curl(phase), 0))
    for bone, degrees in (("rear", 18), ("tail", 15), ("caudal_fin", 13)):
        flop.rotate(bone, lambda phase, a=degrees: (a * curl(phase), 0, 0))
    for bone, sign, _ in FRINGES:
        flop.rotate(bone, lambda phase, s=sign: (0, 0, s * 6 * curl(phase)))
    flop.rotate("jaw", lambda phase: (0, -5 - 9 * max(0.0, animkit.sine(phase, 2, 40)), 0))
    flop.rotate("pectoral_left", lambda phase: (10 * curl(phase), 0, 0))
    clips["flop"] = flop

    # The mouth open to suck in a fish.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (0, -26, 0))
    clips["gape"] = gape
    return clips


def layout_picture(faces):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces}, reverse=True)):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces):
    """The fringe lies on the same sheet as the body and shares its edge; no other parts may touch."""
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
        check_layout(fish.faces())
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish.faces()) if args.layout else paint(fish, fin_parts)))
