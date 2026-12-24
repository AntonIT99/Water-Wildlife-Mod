"""Olive flounder (Paralichthys olivaceus, hirame): model, texture and animations.

    python tools/species/olive_flounder.py            writes the three asset files
    python tools/species/olive_flounder.py --layout   writes a texture that shows the layout instead

A fish of 55 cm total length at real size: 16 units to the block, so 8.8 units. Lengths below are hundredths of the
total length: `d` behind the tip of the lower jaw, `x` from the straight part of the lateral line, `y` above the ground.

It lies on its right side, so its left side is the upper one, as in the turbot, and has the same bones: heading for -Z its
back with the long dorsal fin lies at +X; belly, pelvic fins and anal fin lie at -X.

The outline is measured on a flat side view of a young fish and widened to the adults on five other photographs: a long
oval, 37 % of the total length broad without fins (43 % of the length without the tail fin), 49 % with them. The gill cover
ends at 24 %, the tail stalk is 9 % broad, both long fins are highest just behind the middle. The upper jaw reaches past
the rear edge of the lower eye. The dorsal fin begins above the upper eye.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import mix, noise, ramp, step

NAME = "olive_flounder"
WIDTH, HEIGHT = 512, 256
LENGTH = 8.8
SCALE = LENGTH / 100
DENSITY = 3.4        # texels per hundredth on the upper side: a texel is 1.6 mm of fish
UNDER_DENSITY = 1.7  # the plain white side needs fewer
EYE_DENSITY = 4.6


def place(point):
    d, x, y = point
    return np.array([x, y, d - 50.0]) * SCALE


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Outline, seen from above: (d, x), the back at positive x.

DORSAL_EDGE = [(3.4, 6.3), (5.4, 7.7), (8, 9.7), (12, 12.9), (16, 15.4), (20, 17.1), (24, 18.4), (28, 19.3), (32, 19.9), (36, 20.3), (40, 20.3), (44, 19.8), (48, 18.8), (52, 17.4),
               (56, 15.7), (60, 13.5), (64, 11.2), (68, 8.9), (72, 6.6), (75, 5.0), (77.5, 4.4), (80, 4.5), (84, 5.6)]
VENTRAL_EDGE = [(11.4, -9.0), (14, -10.0), (18, -11.4), (20, -12.4), (24, -14.1), (28, -15.3), (32, -16.1), (36, -16.6), (40, -16.7), (44, -16.5), (48, -15.9), (52, -14.9), (56, -13.6),
                (60, -11.9), (64, -10.0), (68, -8.0), (72, -6.1), (75, -4.8), (77.5, -4.3), (80, -4.5), (84, -5.6)]
# The line of the tips of the rays.
DORSAL_TIPS = [(6.2, 9.8), (7.6, 11.9), (10, 14.0), (14, 16.9), (20, 20.0), (28, 23.0), (36, 25.0), (43, 26.0), (49, 26.2), (53, 25.5), (57, 23.6), (62, 20.0), (67, 15.8), (72, 11.4), (75.4, 8.2), (77.3, 6.0)]
VENTRAL_TIPS = [(25.0, -16.2), (28, -18.0), (34, -20.3), (41, -21.9), (47, -22.4), (51.5, -21.9), (56, -20.2), (61, -17.1), (66, -13.5), (71, -9.9), (74.6, -7.4), (76.6, -5.7)]
DORSAL_RAYS, ANAL_RAYS = 68, 50     # it has about 77 and 58; more than this would blur into grey
TAIL = 78.6     # behind this the sheet beside the body is the tail fin


def along(table, d):
    table = np.asarray(table, float)
    return np.interp(d, table[:, 0], table[:, 1])


# Heights above the ground: ridge over the backbone and edge where the fins stand.
RIDGE = [(24, 10.9), (30, 11.4), (36, 11.1), (44, 10.1), (52, 8.8), (60, 7.3), (68, 5.7), (74, 4.7), (80, 4.0), (100, 3)]
EDGE = [(0, 1.9), (12, 1.7), (60, 1.7), (75, 1.8), (81, 2.0), (100, 2.0)]
UNDER = [(0, 0.9), (6, 0.6), (13, 0.25), (24, 0.0), (58, 0.0), (67, 0.2), (75, 0.7), (81, 1.1), (100, 1.4)]

# Upper side: nine lines from the back over the ridge to the belly. The muscles rise steeply from the fins.
ACROSS = (1.0, 0.86, 0.62, 0.32, 0.0, -0.32, -0.62, -0.86, -1.0)
DOME = (0.0, 0.40, 0.75, 0.94, 1.0, 0.95, 0.77, 0.42, 0.0)
LINES = 9
JOINTS = (38.0, 57.0, 73.0, 80.5)   # body | rear | tail | caudal fin; the last one ends the trunk

# The head, line by line: d, x, y. Ring 0 runs down the front to the tip of the snout and back along the oblique cleft of
# the mouth; the lower jaw lies on the belly side of it. Ring 1 is the ridge of the snout and of the upper jaw, ring 2
# crosses behind the eyes, ring 3 is the edge of the cheek, ring 4 that of the gill cover.
HEAD = [
    [(3.4, 6.3, 1.9), (2.5, 5.6, 3.2), (1.8, 4.8, 4.1), (1.2, 4.0, 4.5), (1.0, 3.0, 4.7), (3.2, 1.2, 5.2), (6.4, -1.8, 5.5), (9.4, -5.2, 4.9), (11.4, -9.0, 1.8)],
    [(5.4, 7.7, 1.9), (4.6, 7.0, 4.2), (4.0, 6.0, 5.5), (3.6, 4.9, 6.1), (3.6, 3.6, 6.4), (5.2, 1.9, 6.8), (7.9, -1.0, 7.0), (10.8, -4.9, 6.1), (12.4, -9.4, 1.8)],
    [(10.0, 11.3, 1.8), (10.6, 9.6, 5.0), (11.2, 7.2, 7.2), (11.6, 4.6, 8.2), (11.9, 1.8, 8.6), (12.1, -0.7, 8.5), (12.8, -3.4, 7.9), (13.8, -6.6, 6.0), (14.2, -10.1, 1.7)],
    [(14.0, 14.15, 1.7), (14.8, 12.0, 5.3), (15.6, 9.0, 7.9), (16.4, 5.6, 9.4), (17.0, 2.2, 10.1), (17.4, -1.2, 10.1), (17.6, -4.6, 9.2), (17.2, -8.0, 6.8), (15.8, -10.6, 1.7)],
    [(19.0, 16.7, 1.7), (19.6, 14.0, 5.8), (20.6, 10.0, 8.8), (22.2, 6.0, 10.6), (23.8, 2.2, 11.4), (23.8, -1.6, 11.4), (22.6, -5.6, 10.4), (20.6, -9.2, 7.6), (18.0, -11.4, 1.7)],
]
GILL, GILL_FOOT = 4, 5
GILL_STEP = (0.0, 0.0, 0.35, 0.85, 1.15, 1.15, 1.10, 0.80, 0.0)   # how deep the skin lies behind the edge of the gill cover
# The rings where the skin of a bone begins.
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 8, 11, 14
JOINT_RINGS = {FIRST_REAR: 0, FIRST_TAIL: 1, FIRST_CAUDAL: 2}

# The small eyes are low bumps, well apart, the upper one near the edge of the head. The lower one looks up and towards the
# belly, the upper one up and towards the back. `spread`: how far the foot runs out to the front, the back, inwards and outwards.
EYES = [dict(centre=(8.5, 1.5), look=(-0.38, 0.88, -0.22), spread=(2.5, 3.0, 2.6, 2.5)), dict(centre=(8.6, 7.2), look=(0.45, 0.86, -0.22), spread=(2.4, 3.1, 2.5, 1.6))]
EYE_RISE = 1.25                     # from the skin of the head to the middle of the iris
IRIS_RADIUS = 1.55
EYE_REACH = (2.0, 3.5, 5.0)         # how far from the pupil the three rings lie on the texture
EYE_SIZE = int(np.ceil(EYE_REACH[2] * 2 * EYE_DENSITY)) + 2

# The strong lower jaw: sections from its tip to its joint. Points: inner edge of the lip, its outer edge, side, lower edge, inner lower edge.
JAW = np.array([
    [(1.1, 2.9, 4.2), (0.1, 2.4, 4.0), (0.0, 1.2, 2.6), (0.5, 1.2, 1.0), (1.6, 2.5, 1.0)],
    [(3.4, 0.95, 4.9), (2.5, -0.3, 4.6), (2.7, -1.9, 3.0), (3.2, -1.6, 0.9), (4.1, 0.6, 0.9)],
    [(6.5, -2.0, 5.2), (5.6, -3.2, 4.9), (6.0, -5.0, 3.0), (6.4, -4.6, 0.8), (7.2, -2.4, 0.8)],
    [(9.7, -5.6, 4.5), (9.0, -6.6, 4.1), (11.0, -8.8, 1.8), (10.8, -8.2, 0.7), (10.4, -6.0, 0.7)],
])
JAW_PIVOT = (10.4, -7.2, 2.4)
# The bone of the upper jaw, a plate along the cleft that widens towards its end behind the lower eye: front and rear edge.
MAXILLA = [((2.5, 1.9), (3.6, 2.5)), ((6.3, -1.6), (7.5, -0.7)), ((9.8, -5.7), (11.8, -4.4)), ((11.3, -7.4), (12.5, -6.4))]
MAXILLA_RISE = (0.2, 0.65, 0.85, 0.3)
# Canine teeth, strongest in front: share of the way from the tip of the jaw to its joint, height.
LOWER_TEETH = [(0.06, 1.15), (0.17, 1.05), (0.29, 0.95), (0.42, 0.85), (0.56, 0.75), (0.70, 0.65)]
UPPER_TEETH = [(0.06, 0.95), (0.20, 0.85), (0.35, 0.75), (0.52, 0.65)]

# Where each part lies on the texture: its top left corner. "top" is the whole upper side with its fringe and tail fin.
LAYOUT = {"top": (2, 3), "under": (348, 2), "eye": (446, 2), "jaw": (446, 54), "lip": (2, 206), "pectoral_left": (446, 90), "pelvic_left": (446, 124), "pectoral_right": (446, 158),
          "pelvic_right": (480, 124), "tooth": (500, 180)}
TOP_X = 31.0    # the x at the upper border of "top"


# The band beside the long fins is steep. Its texels are spread by moving the fringe outwards on the texture by this much.
SPREAD = [(2, 0.5), (10, 1.3), (30, 1.7), (45, 1.6), (57, 1.1), (73, 0.4), (78, 0.0)]


def spread(d, x):
    return np.sign(x) * along(SPREAD, d)


def top_uv(d, x, k=None):
    """Place on the texture of a point of the upper side: on the line k of the skin, or, without one, on the inner part of it."""
    x = np.asarray(x) + (spread(d, x) if k in (0, LINES - 1) else 0)
    return np.stack([LAYOUT["top"][0] + np.asarray(d) * DENSITY, LAYOUT["top"][1] + (TOP_X - x) * DENSITY], axis=-1)


def fringe_uv(d, x):
    return top_uv(d, x + spread(d, x))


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
    behind = trunk([24.4, 25.0, 26.2, 28.0, 29.8, 29.8, 28.2, 25.4, 22.8])
    behind[5:8, 2] += (0.20, 0.55, 0.60)  # the gut
    end = trunk(JOINTS[3])  # the flesh of the tail ends in a rounded edge on the middle of the fin
    end[:, 0] += (0.6, 1.7, 2.9, 3.7, 4.0, 3.7, 2.9, 1.7, 0.6)
    end[:, 2] = 2.05
    return [*head, foot, behind, trunk(33.0), trunk(JOINTS[0]), trunk(44.5), trunk(51.0), trunk(JOINTS[1]), trunk(62.0), trunk(68.0), trunk(JOINTS[2]), trunk(JOINTS[3]), end]


def front_foot(ring):
    """The lower edge of the front of the head, below ring 0: on the straight lines between the points of the underside."""
    foot = ring.copy()
    foot[3], foot[5] = (3.4, 3.7, 0.9), (5.4, -0.6, 0.9)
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
        tips, start, end, edge, count = DORSAL_TIPS, 7.0, 76.4, DORSAL_EDGE, DORSAL_RAYS
    else:
        tips, start, end, edge, count = VENTRAL_TIPS, 23.6, 75.8, VENTRAL_EDGE, ANAL_RAYS
    base = evenly([(d, along(edge, d)) for d in np.linspace(start, end, 160)], count)
    return np.stack([base, evenly(tips, count)], axis=1)


def caudal_rays():
    """The tail fin: large, its rear edge a blunt point, as if cut off twice."""
    half = evenly([(100.0, 0.0), (99.6, 3.2), (98.2, 6.6), (95.8, 9.8), (93.4, 11.6)], 9)
    tips = [(d, h) for d, h in half[:0:-1]] + [(d, -h) for d, h in half]
    return np.array([((79.6, 4.5 * s), tip) for s, tip in zip(np.linspace(1, -1, 17), tips)])


def paired_fins():
    """Fins that stand off the body, in planes of their own: p along the fin, q across it."""
    share = np.linspace(0, 1, 10)
    tips = evenly([(10.6, 2.2), (12.6, 1.6), (13.0, 0.5), (11.4, -0.9), (8.8, -1.9), (6.2, -2.3)], 10)
    pectoral = [((0.0, q), tuple(t)) for q, t in zip(np.interp(share, [0, 1], [1.5, -1.5]), tips)]
    tips = evenly([(5.0, 1.0), (5.4, 0.0), (5.0, -1.4), (3.8, -2.6), (2.6, -3.0)], 7)
    pelvic = [((0.0, q), tuple(t)) for q, t in zip(np.linspace(1.1, -1.1, 7), tips)]
    return {"pectoral": Fin(pectoral, [0, 3, 6, 9], pad=0.4, embed=1.0), "pelvic": Fin(pelvic, [0, 2, 4, 6], pad=0.4, embed=1.2)}


# How the paired fins stand: origin, direction of the rays, direction across, density of the texture. The pelvic fins
# are small and stand before the anal fin.
PAIRED = {
    "pectoral_left": ("pectoral", (25.0, -1.2, 11.1), (0.92, 0.34, 0.17), (-0.34, 0.92, 0.0), DENSITY),
    "pectoral_right": ("pectoral", (25.4, -1.0, 0.35), (0.96, 0.28, -0.012), (-0.28, 0.96, 0.0), UNDER_DENSITY),
    "pelvic_left": ("pelvic", (19.4, -11.4, 1.8), (0.62, -0.78, -0.05), (0.78, 0.62, 0.0), DENSITY),
    "pelvic_right": ("pelvic", (19.9, -11.2, 0.9), (0.62, -0.78, -0.02), (0.78, 0.62, 0.0), UNDER_DENSITY),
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
    mesh.add([place(p) for p in above], [fringe_uv(d, x) for d, x, _ in above], island="fringe", mirrored=far)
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
    ds = (78.8, 90.0, 100.2)
    lines = [1.0, 0.0, -1.0] if far else [1.0, 0.5, 0.0, -0.5, -1.0]
    for a, b in zip(ds, ds[1:]):
        for s, t in zip(lines, lines[1:]):
            corners = []
            for d, q in ((a, s), (b, s), (b, t), (a, t)):
                corners.append((d, np.interp(d, [78.8, 90.0, 95.0], [4.5, 9.9, 12.0]) * q, np.interp(d, [78.8, 90.0, 100], [2.0, 1.9, 1.0]) + (0.55 * (1 - abs(q)) if d > 80 else 0)))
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
    uvs = [top_uv(*upper[i][k][:2], k) for i, k in corners]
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


def add_maxilla(mesh, upper):
    """The plate of the upper jaw stands out of the cheek. Its edges show the texels of the plate."""
    plate = [[np.array([*p, skin_height(upper, *p) + high]) for p in pair] for pair, high in zip(MAXILLA, MAXILLA_RISE)]
    sunk = [[p - (0, 0, high + 0.25) for p in pair] for pair, high in zip(plate, MAXILLA_RISE)]
    shown = lambda points, uvs, outward: mesh.add([place(p) for p in points], [top_uv(p[0], p[1]) for p in uvs], outward=outward, island="top", mirrored=True)
    for (a, b), (c, e), (sa, sb), (sc, se) in zip(plate, plate[1:], sunk, sunk[1:]):
        shown((a, b, e, c), (a, b, e, c), (0, 1, 0))
        shown((b, e, se, sb), (b, e, e, b), (0.5, 0.2, 0.6))
        shown((a, c, sc, sa), (a, c, c, a), (-0.6, 0.2, -0.6))
    (a, b), (sa, sb) = plate[-1], sunk[-1]
    shown((a, b, sb, sa), (a, b, b, a), (-0.2, 0.2, 1))


def add_teeth(body, jaw, ring):
    """Canines on both jaws, each a single narrow triangle seen from both sides. When the mouth is shut only the upper ones show."""
    corner = np.array(LAYOUT["tooth"]) + 1
    lines = (jaw, JAW[:, 0], LOWER_TEETH, (0.35, 0.45), 0.75), (body, np.asarray(ring[4:8], float), UPPER_TEETH, (-0.75, -0.75), -0.2)
    for mesh, line, teeth, lean, rise in lines:
        for share, height in teeth:
            at = lambda s: np.array([np.interp(s * (len(line) - 1), np.arange(len(line)), line[:, i]) for i in range(3)])
            way = unit(at(share + 0.05) - at(max(share - 0.05, 0)))
            foot = at(share) - (0, 0, 0.15)
            tip = foot + height * unit((*lean, rise))
            mesh.add([place(foot - 0.32 * way), place(foot + 0.32 * way), place(tip)], [corner + p for p in ((0, 4), (3, 4), (1.5, 0))], outward=(0, 1, -0.2), island="tooth", attrs=[(0,), (0,), (1,)], mirrored=bool(share > 0.1 or mesh is body))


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
        for number, parent, d in ((1, "body", 24 if table is DORSAL_EDGE else 31), (2, "rear", 48), (3, "tail", 65)):
            model.bone(f"{name}_{number}", parent, place((d, along(table, d), along(EDGE, d))))
    for name, (_, origin, *_) in PAIRED.items():
        model.bone(name, "body", place(origin))

    bone_of = lambda i: body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
    every = range(len(upper))
    add_skin(bone_of, upper, under, every, range(LINES))
    add_under(bone_of, under, [i for i in every if i not in (GILL_FOOT, 9)])
    add_front(body, upper[0], range(LINES))
    for index, eye in enumerate(EYES):
        add_eye(body, eye, index == 0, upper)
    add_maxilla(body, upper)
    add_teeth(body, jaw, upper[0])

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
        dark = np.array(LAYOUT["lip"]) + (42, 11)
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
    add_skin(mesh_of, upper, under, [0, 1, 2, GILL, 6, FIRST_REAR, 10, FIRST_TAIL, FIRST_CAUDAL, last], [0, 1, 2, 4, 6, 7, 8], True)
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

DEEP, DARK, OLIVE, PALE = (72, 61, 40), (42, 34, 24), (112, 98, 66), (146, 130, 92)
WHITE, FIN = (226, 220, 198), (142, 124, 84)
# The line makes a high arch over the pectoral fin and runs straight from there on.
LATERAL = [(21.6, 8.0), (24.4, 8.9), (27.0, 10.2), (29.4, 10.8), (31.6, 10.2), (33.4, 7.9), (35.2, 4.8), (37.6, 2.9), (41.0, 1.8), (46.0, 0.8), (53.0, 0.1), (86.0, 0.0)]
# The dark eyespots: d, x, radius. The largest lie on the lateral line behind the middle and before the tail.
OCELLI = [(58.0, 0.4, 2.1), (73.4, 0.2, 1.6), (38.4, 10.6, 1.75), (41.4, -5.6, 1.8), (55.6, 9.4, 1.4), (56.4, -7.6, 1.35)]
# Soft dark clouds: d, x, radius, strength.
CLOUDS = [(30.0, -6.6, 6.0, 0.42), (47.0, 7.5, 5.0, 0.34), (48.5, -9.0, 4.4, 0.32), (65.0, 3.4, 4.0, 0.34), (27.0, 13.6, 4.2, 0.32), (17.0, 3.4, 3.6, 0.28), (66.0, -4.2, 3.0, 0.28), (36.0, 2.2, 3.4, 0.24)]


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
    """Olive brown in soft clouds."""
    cloud = 0.62 * noise(d * 0.13, x * 0.13, 1) + 0.38 * noise(d * 0.36, x * 0.36, 2)
    colour = ramp(cloud, [0.16, 0.40, 0.60, 0.84], [(86, 74, 49), (101, 88, 59), OLIVE, (133, 117, 80)])
    return mix(colour, (104, 100, 62), 0.35 * step(0.45, 0.75, noise(d * 0.11 + 5, x * 0.11, 3)))


def specks(d, x):
    """White specks: few larger ones, with a paler court, and many small ones between. Strength of speck and court."""
    large, small = crowd(d, x, 6.6, 0.52, 201, 0.80, 0.45), crowd(d, x, 3.7, 0.30, 211, 0.62, 0.35)
    return np.maximum(0.88 * large, 0.60 * small), crowd(d, x, 6.6, 1.35, 201, 0.80, 1.2)


def pattern(colour, d, x):
    """Fine mottling, dark smudges, eyespots with a pale broken ring, and white specks over it all."""
    for index, (a, b, r, strength) in enumerate(CLOUDS):
        away = np.hypot(d - a, x - b) + 0.35 * r * (noise(d * 0.45 + index, x * 0.45, 26) - 0.5)
        colour = mix(colour, DEEP, strength * step(r, 0.35 * r, away))
    colour = mix(colour, PALE, 0.34 * crowd(d, x, 1.9, 0.62, 101, 0.70, 0.5))
    colour = mix(colour, DARK, 0.40 * crowd(d, x, 1.45, 0.40, 111, 0.85))
    smudge = crowd(d + 0.7 * noise(d * 0.8, x * 0.8, 31), x + 0.7 * noise(d * 0.8, x * 0.8, 32), 4.7, 1.0, 121, 0.72, 0.7)
    colour = mix(colour, DARK, 0.52 * smudge)
    colour = mix(colour, DEEP, 0.42 * step(0.56, 0.72, 0.7 * noise(d * 0.30 + x * 0.12, x * 0.30 - d * 0.12, 33) + 0.3 * noise(d * 0.9, x * 0.9, 34)))
    white, court = specks(d, x)
    colour = mix(colour, PALE, 0.35 * court)
    colour = mix(colour, WHITE, white)
    for index, (a, b, r) in enumerate(OCELLI):
        away = np.hypot(d - a, x - b) + 0.5 * (noise(d * 1.1 + index, x * 1.1, 27) - 0.5)
        ring = step(r + 0.95, r + 0.5, away) * step(0.30, 0.50, noise(d * 1.3, x * 1.3 + index, 28))
        colour = mix(colour, (158, 142, 98), 0.55 * ring)
        colour = mix(colour, (32, 27, 22), 0.86 * step(r + 0.2, r - 0.45, away))
    return colour


def line(d, x, points, half, soft=0.25):
    return step(half + soft, half, paintkit.polyline_distance(d, x, points)[0])


def paint_top(attrs):
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    u = x + spread(d, x) * np.maximum(1 - k, k - 7).clip(0, 1)     # the way over the skin, not as seen from above
    colour = pattern(ground(d, u), d, u)
    # Form: the light from above flattens every slope, so it is painted. Brightest along the ridge, dark towards the edge.
    colour *= np.interp(k, [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 7.5, 8], [0.78, 0.86, 0.93, 1.02, 1.08, 1.11, 1.08, 1.02, 0.93, 0.86, 0.78])[..., None]
    segment = np.sin(2 * np.pi * (d + 0.42 * np.abs(x)) / 2.7)
    colour *= (1 + 0.028 * segment * step(30, 38, d) * step(80, 73, d))[..., None]
    # Muscles of the long fins, set off by a furrow.
    colour = mix(colour, DARK, 0.20 * step(24, 32, d) * step(77, 70, d) * step(0.18, 0.0, np.minimum(np.abs(k - 1), np.abs(k - 7))))
    away = paintkit.polyline_distance(d, x, LATERAL)[0]
    on = (d > 21.4) * step(86, 83, d)
    colour = mix(colour, DARK, 0.36 * step(0.75, 0.30, away) * on)
    colour = mix(colour, (178, 160, 114), 0.42 * (away < 0.18) * on * (np.sin(2 * np.pi * d / 1.3) > -0.6))

    # Head: the edges of cheek and gill cover, a paler rim and the shadow behind it.
    side = step(1.0, 2.0, k) * step(8.0, 7.3, k)
    colour = mix(colour, (176, 156, 112), 0.50 * side * step(GILL - 0.12, GILL - 0.03, ring) * (ring <= GILL))
    colour = mix(colour, (28, 22, 16), 0.70 * side * (ring > GILL + 0.01) * step(GILL_FOOT + 0.22, GILL_FOOT, ring))
    cheek = [(15.0, 8.4), (16.4, 5.4), (17.1, 2.0), (17.5, -1.4), (17.5, -4.8), (16.2, -8.0), (13.4, -9.0)]
    colour = mix(colour, DARK, 0.55 * line(d - 0.35, x, cheek, 0.16, 0.55))
    colour = mix(colour, (168, 148, 104), 0.38 * line(d + 0.35, x, cheek, 0.14, 0.28))
    for eye in EYES:
        a, b = eye["centre"]
        colour = mix(colour, DEEP, 0.50 * step(4.2, 2.7, np.hypot(d - a, x - b)))
    # The plate of the upper jaw, paler and warm, with a dark groove round its rear edge; the lip in front of it. Two nostrils.
    front, rear = np.array([p for p, _ in MAXILLA]), np.array([p for _, p in MAXILLA])
    colour = mix(colour, (30, 23, 17), 0.62 * line(d, x, [*(rear + (0.30, 0.25)), (11.6, -8.0)], 0.15, 0.45))
    middle = (front + rear) / 2
    away = paintkit.polyline_distance(d, x, middle)[0] / np.interp(d, middle[:, 0], np.linalg.norm(front - rear, axis=1) / 2)
    colour = mix(colour, ramp(away, [0.0, 0.5, 1.0], [(136, 118, 80), (122, 105, 70), (98, 84, 56)]), 0.66 * step(1.15, 0.95, away) * (d < 12.8))
    colour = mix(colour, (150, 122, 86), 0.50 * step(0.45, 0.10, ring) * step(3.4, 4.3, k) * step(7.6, 6.8, k))
    for a, b in ((4.3, 4.6), (5.2, 5.2)):
        colour = mix(colour, (26, 20, 16), 0.78 * (np.hypot(d - a, x - b) < 0.40))
    return mix(colour, (134, 116, 80), 0.45 * step(1.9, 0.9, np.hypot((d - 25.8) * 1.4, x + 1.0)) * (ring > GILL))  # fleshy base of the pectoral fin


def fin_spots(colour, along_ray, number, seed, rows, strength):
    """Spots drawn out along the rays, in loose rows."""
    shifted = along_ray * rows + 0.55 * (noise(number * 0.37, 0 * number, seed + 1) - 0.5)
    luck = noise(number * 0.80 + 0.5, np.floor(shifted) * 3.7, seed)
    spot = step(0.42, 0.18, np.abs(shifted % 1 - 0.5) + 0.10 * paintkit.cell_random(number, np.floor(shifted), seed + 2)) * step(0.50, 0.66, luck)
    return mix(colour, DARK, strength * spot)


def in_flesh(rays, d, x):
    """The places on the body's side of the line on which a fin's rays stand."""
    side = np.sign(rays[0, 0, 1])
    return (d > rays[0, 0, 0]) & (d < rays[-1, 0, 0]) & (x * side <= np.interp(d, rays[:, 0, 0], rays[:, 0, 1] * side) + 0.1) & (x * side > 0)


def paint_fringe(rays, d, x):
    """Pale brown rays, a darker membrane; dark flecks drawn out along the rays, and the white specks of the body."""
    u = x + spread(d, x)
    m = paintkit.FinMap(d, x, rays)
    colour = mix(ground(d, u), FIN, 0.55)
    ray, number = m.ray < 0.20, np.round(m.position * (m.count - 1))
    colour = mix(colour, DEEP, 0.40 * ~ray)
    colour = mix(colour, (172, 152, 106), 0.42 * ray)
    colour = mix(colour, DARK, 0.34 * crowd(d, u, 1.45, 0.40, 111, 0.85) * step(0.6, 0.1, m.along))
    colour = fin_spots(colour, m.along, number, 37 + int(rays[0, 0, 1] < 0), 4, 0.60 * step(8, 22, d))
    colour = mix(colour, WHITE, 0.85 * specks(d, u)[0])
    colour = mix(colour, (196, 180, 138), 0.60 * step(0.90, 0.97, m.along))
    colour *= (1 - 0.24 * step(0.14, 0.0, m.along))[..., None]
    # Between the straight edges of the skin and the curve on which the rays stand there is flesh.
    flesh = in_flesh(rays, d, x)
    colour = np.where(flesh[..., None], pattern(ground(d, u), d, u) * 0.78, colour)
    # the rays reach a little beyond the membrane
    return colour, (m.inside & (m.along <= 1 - 0.10 * np.sin(np.pi * m.across))) | flesh


def paint_tail(d, x):
    m = paintkit.FinMap(d, x, caudal_rays())
    colour = mix(ground(d, x), FIN, 0.42)
    twig = (np.abs(m.across - 0.5) * m.gap < 0.16) & (m.along > 0.5)
    ray, number = m.ray < 0.22, np.round(m.position * (m.count - 1))
    colour = mix(colour, DEEP, 0.36 * ~ray)
    colour = mix(colour, (170, 150, 104), 0.42 * ray + 0.22 * (twig & ~ray))
    colour = mix(colour, DARK, 0.36 * crowd(d, x, 1.45, 0.40, 111, 0.85) * step(0.5, 0.1, m.along))
    colour = fin_spots(colour, m.along, number, 43, 6, 0.66 * step(0.05, 0.2, m.along))
    colour = mix(colour, WHITE, 0.80 * specks(d, x)[0])
    colour = mix(colour, (190, 172, 128), 0.60 * step(0.94, 0.985, m.along))
    return colour, m.inside & (m.along <= 1 - 0.025 * np.sin(np.pi * m.across))


def paint_under(attrs):
    """White: a cool sheen over the muscles, faint pink at the head, the slit of the gills."""
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    colour = np.broadcast_to(np.array((243, 239, 231), float), d.shape + (3,)).copy()
    colour = mix(colour, (224, 229, 234), 0.50 * step(0.45, 0.75, noise(d * 0.09, x * 0.11, 51)))
    colour = mix(colour, (247, 226, 214), 0.45 * step(28, 8, d))
    segment = np.sin(2 * np.pi * (d + 0.32 * np.abs(x)) / 3.9)
    colour *= (1 + 0.020 * segment * step(30, 38, d))[..., None]
    colour = mix(colour, (208, 206, 206), 0.50 * step(0.7, 0.3, paintkit.polyline_distance(d, x, LATERAL)[0]) * (d > 21.4))
    colour = mix(colour, (214, 210, 216), 0.50 * step(1.0, 0.4, np.hypot((d - 27) / 7.0, (x + 6) / 5.5)))
    colour = mix(colour, (180, 152, 142), 0.70 * line(d, x, [(20.4, 10.0), (22.2, 6.0), (23.8, 2.2), (23.8, -1.6), (22.6, -5.6), (20.4, -9.2), (18.0, -11.0)], 0.28, 0.55))
    return mix(colour, (150, 134, 100), 0.55 * np.maximum(step(0.14, 0.0, k), step(2.86, 3.0, k)))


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
        result.append((colour, limit, d > TAIL if side == 0 else (np.sign(x) == side) & (d < TAIL)))
    return result


def paint_eye(attrs):
    """Speckled skin with an iris of pale gold; a flap hangs from above into the pupil and leaves a dark crescent."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [1.9, 2.6, 3.6, 5.0], [(150, 131, 92), (128, 111, 76), (108, 93, 62), (92, 79, 53)])
    colour = mix(colour, DARK, 0.42 * crowd(a + 20, b + 20, 1.3, 0.36, 71, 0.8))
    colour = np.where((r < 2.12)[..., None], (58, 46, 32), colour)
    colour = np.where((r < 1.68)[..., None], (184, 154, 88), colour)
    pupil = np.hypot(a / 1.15, b + 0.05) < 1.15
    flap = np.hypot(a / 0.72, b - 0.95) < 0.95
    colour = np.where(pupil[..., None], (12, 13, 20), colour)
    return np.where((pupil & flap)[..., None], (146, 122, 74), colour)


def paint_lip(attrs):
    """The front of the head: skin that pales downwards; at the mouth the lip and below it the dark of the cleft."""
    k, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0.0, 0.5, 1.0], [(98, 84, 57), (118, 102, 70), (188, 174, 142)])
    skin_lip = ramp(v, [0.0, 0.25, 0.6, 1.0], [(160, 132, 98), (146, 120, 88), (140, 120, 88), (198, 184, 156)])
    flesh = ramp(v, [0.0, 0.16, 0.34, 0.55, 1.0], [(140, 114, 80), (166, 132, 108), (150, 104, 90), (78, 42, 40), (62, 34, 33)])
    colour = mix(colour, skin_lip, step(2.6, 3.4, k))
    return mix(colour, flesh, step(3.95, 4.05, k))


def paint_jaw(attrs):
    """Pale roll of the lip, mottled olive chin, white below."""
    i, k = attrs[..., 0], attrs[..., 1]
    colour = ramp(k, [0.0, 0.5, 1.0, 1.3, 2.0, 2.6, 3.0, 4.0], [(140, 112, 82), (142, 120, 84), (116, 100, 68), (106, 92, 62), (104, 90, 60), (180, 166, 134), (228, 221, 207), (234, 229, 218)])
    outer = (k > 0.9) * step(2.6, 2.1, k)
    colour = mix(colour, DARK, 0.44 * crowd(i * 4.4 + 20, k * 2.4 + 20, 1.45, 0.42, 81, 0.9) * outer)
    return mix(colour, WHITE, 0.70 * crowd(i * 4.4 + 20, k * 2.4 + 20, 3.4, 0.40, 82, 0.7) * outer)


def paint_tooth(attrs):
    return ramp(attrs[..., 0], [0.0, 1.0], [(222, 208, 180), (250, 247, 236)])


def paint_paired(name, p, q, fin):
    m = paintkit.FinMap(p, q, fin.rays)
    ray = m.ray < (0.20 if name.endswith("left") else 0.3)
    if name.endswith("right"):
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(240, 234, 222), (232, 224, 208), (242, 236, 226)])
        colour = mix(colour, (200, 186, 166), 0.45 * ray)
    else:
        colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(124, 108, 74), (110, 95, 64), (120, 104, 70), (178, 160, 116)])
        colour = mix(colour, (166, 146, 100), 0.44 * ray)
        colour = fin_spots(colour, m.along, np.round(m.position * (m.count - 1)) * 1.6, 91, 5, 0.70)
    return colour, m.inside & (m.along <= 1 - 0.07 * np.sin(np.pi * m.across))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d = (xs + 0.5 - LAYOUT["top"][0]) / DENSITY
    x = TOP_X - (ys + 0.5 - LAYOUT["top"][1]) / DENSITY
    # Body first, its colours spread a little; the fins fill what is left beside it.
    for name, painter in (("top", paint_top), ("under", paint_under), ("jaw", paint_jaw), ("lip", paint_lip), ("eye", paint_eye), ("tooth", paint_tooth)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs[mask][None])[0]
        alpha |= mask
    body = ~paintkit.grow(~paintkit.grow(alpha, 1), 1)  # with the narrow strip under the edge of the gill cover
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    ud, ux = (ys + 0.5 - LAYOUT["under"][1]) / UNDER_DENSITY, TOP_X - (xs + 0.5 - LAYOUT["under"][0]) / UNDER_DENSITY
    sheets = {island: (paintkit.coverage([face for face in faces if face.island == island], WIDTH, HEIGHT) > 0) & ~body for island in ("fringe", "under_fringe")}
    upper, lower = ((a[sheets[island]][None], b[sheets[island]][None]) for island, a, b in (("fringe", d, x), ("under_fringe", ud, ux)))
    d, x = upper
    fin_x = x - np.sign(x) * np.minimum(np.abs(spread(d, x)), np.abs(x))
    painted = [("fringe", *paint_fringe(fringe(side), d, fin_x), (np.sign(x) == side) & (d < TAIL)) for side in (1, -1)]
    painted.append(("fringe", *paint_tail(d, x), d > TAIL))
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
    idle.rotate("pectoral_left", lambda phase: (5.0 * breath(phase, 40), 0, 0))
    for bone, sign, number in FRINGES:
        idle.rotate(bone, lambda phase, s=sign, l=60 * number + (60 if sign > 0 else 100): (0, 0, 2.5 * s * breath(phase, l)))
    clips["idle"] = idle

    # Gliding just above the ground at half a length a second: a good wave each second. The pectoral stands up like a sail.
    swim = animkit.Clip(0.8, 20)
    pitch_wave(swim, [("body", 2.8, 0), ("rear", 7.0, 65), ("tail", 10.5, 130), ("caudal_fin", 12.5, 195)])
    flap(swim, 5.5, 120, 55)
    swim.track("root", "position", lambda phase: (0, 1.0 + 0.10 * animkit.sine(phase, 1, 200), 0))
    swim.rotate("pectoral_left", lambda phase: (14 + 4 * animkit.sine(phase, 1, 60), 0, 0))
    clips["swim"] = swim

    # Fleeing: six waves a second, nearly twice as wide.
    dart = animkit.Clip(0.1667, 12)
    pitch_wave(dart, [("body", 4.8, 0), ("rear", 12.0, 65), ("tail", 16.0, 130), ("caudal_fin", 18.0, 195)])
    flap(dart, 3.5, 120, 60)
    dart.track("root", "position", lambda phase: (0, 1.45 + 0.15 * animkit.sine(phase, 1, 200), 0))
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

    # The large mouth open to seize a fish.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (0, -30, 0))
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
