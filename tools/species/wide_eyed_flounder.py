"""Wide-eyed flounder (Bothus podas): model, textures of both sexes and animations.

    python tools/species/wide_eyed_flounder.py            writes the four asset files
    python tools/species/wide_eyed_flounder.py --layout   writes textures that show the layout instead

An adult of 16 cm total length at real size: 16 units to the block, so 2.56 units. Lengths below are hundredths of the
total length: `d` behind the tip of the snout, `x` from the straight part of the lateral line, `y` above the ground.

It lies on its right side, so its left side is the upper one, the mirror image of the plaice: heading for -Z its back
with the long dorsal fin lies at +X; belly, pelvic fins and anal fin lie at -X. From above, with the head pointing up,
the dorsal fin is on the right.

The outline is measured on two photographs from straight above, a female and a male: body without fins 46 % of the total
length broad (57 % of the length without the tail fin), 60 % with them, the gill cover ends at 21 %, the tail stalk is 10 %
broad. The dorsal fin begins before the upper eye, right above the mouth.

The male has eyes nearly twice as far apart, a hollow between them, a steeper front, a small spine on the snout and a
blue front edge. His head is part of `body`, so he has a bone `body_male`, and a texture of his own.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import mix, noise, ramp, step

NAME = "wide_eyed_flounder"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.56
SCALE = LENGTH / 100
DENSITY = 3.9         # texels per hundredth on the upper side: a texel is 0.4 mm of fish
UNDER_DENSITY = 1.85  # the plain white side needs fewer


def place(point):
    d, x, y = point
    return np.array([x, y, d - 50.0]) * SCALE


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Outline, seen from above: (d, x), the back at positive x.

DORSAL_EDGE = [(4.0, -0.3), (4.5, 2.0), (5.1, 4.5), (6.6, 8.6), (9.5, 12.8), (12.5, 15.7), (16.5, 18.3), (22, 20.6), (28, 22.1), (34, 22.9), (41, 23.2), (48, 22.6), (54, 20.9),
               (60, 18.2), (66, 14.7), (71, 11.2), (75, 8.0), (78, 5.7), (81, 4.9), (85, 5.0)]
VENTRAL_EDGE = [(6.0, -10.2), (8.0, -12.1), (11, -14.4), (16, -17.4), (22, -19.9), (28, -21.7), (34, -22.7), (41, -23.0), (48, -22.5), (54, -20.8), (60, -18.0), (66, -14.4),
                (71, -10.9), (75, -7.8), (78, -5.6), (81, -4.8), (85, -4.9)]
# The line of the tips of the rays.
DORSAL_TIPS = [(2.6, 0.9), (2.7, 4.0), (3.4, 8.0), (5.0, 12.2), (7.8, 16.0), (11.8, 19.6), (17, 23.0), (23, 26.0), (29, 28.2), (35, 29.7), (42, 30.6), (48, 30.5), (54, 29.0), (60, 26.2),
               (66, 22.0), (72, 16.8), (76, 12.8), (78.8, 9.4), (79.8, 7.2)]
VENTRAL_TIPS = [(20.6, -20.6), (22.2, -22.2), (25, -24.0), (29, -25.8), (34, -27.6), (40, -29.2), (46, -29.8), (52, -29.0), (58, -26.8), (64, -22.9), (70, -17.9), (75, -13.0), (78.4, -9.2), (79.6, -7.0)]
DORSAL_RAYS, ANAL_RAYS = 88, 66


def along(table, d):
    table = np.asarray(table, float)
    return np.interp(d, table[:, 0], table[:, 1])


# Heights above the ground: ridge over the backbone and edge where the fins stand.
RIDGE = [(21, 8.7), (28, 9.2), (36, 9.0), (48, 8.0), (58, 6.7), (67, 5.3), (75, 4.2), (81, 3.5), (100, 3)]
EDGE = [(0, 1.8), (12, 1.5), (60, 1.5), (75, 1.6), (81, 1.9), (100, 1.9)]
UNDER = [(0, 0.8), (6, 0.55), (13, 0.25), (24, 0.0), (58, 0.0), (67, 0.2), (75, 0.6), (81, 1.0), (100, 1.4)]

# Upper side: seven lines from the back over the ridge to the belly.
ACROSS = (1.0, 0.80, 0.46, 0.0, -0.46, -0.80, -1.0)
DOME = (0.0, 0.54, 0.87, 1.0, 0.88, 0.56, 0.0)
LINES = 7
JOINTS = (38.0, 58.0, 74.5, 80.5)   # body | rear | tail | caudal fin; the last one ends the trunk

# The head, line by line: d, x, y. Ring 0 runs down the steep front, over the upper lip to the tip of the snout and back
# along the cleft of the mouth, which seen from above is a short slit: the lower jaw lies on the belly side of it.
HEADS = {
    "female": [
        [(7.0, 8.4, 1.8), (5.5, 4.4, 2.8), (4.4, 0.4, 3.1), (2.0, -2.9, 3.3), (0.2, -4.7, 3.2), (3.2, -6.1, 4.5), (6.0, -10.2, 1.7)],
        [(9.0, 11.6, 1.7), (7.9, 7.0, 4.9), (6.8, 2.0, 6.3), (5.2, -2.4, 6.0), (4.2, -4.7, 5.5), (6.0, -8.2, 4.7), (8.2, -12.2, 1.6)],
        [(12.6, 15.4, 1.6), (12.8, 10.6, 5.6), (12.8, 4.8, 7.5), (12.4, -0.8, 7.7), (12.0, -6.2, 7.1), (11.8, -11.0, 5.4), (11.4, -14.6, 1.5)],
        [(17.0, 18.4, 1.5), (18.6, 14.2, 5.9), (20.2, 7.6, 8.1), (21.2, 0.0, 8.8), (21.2, -6.6, 8.2), (19.6, -13.0, 6.2), (16.0, -17.3, 1.5)],
    ],
    "male": [
        [(6.3, 9.0, 1.8), (4.9, 4.7, 2.7), (4.0, 0.4, 3.0), (1.9, -2.8, 3.3), (0.2, -4.7, 3.3), (3.2, -6.1, 4.5), (6.0, -10.2, 1.7)],
        [(8.3, 12.4, 1.7), (7.0, 8.2, 5.2), (6.0, 2.6, 5.0), (5.0, -2.2, 5.2), (4.2, -4.7, 5.4), (6.0, -8.2, 4.7), (8.2, -12.2, 1.6)],
        [(12.2, 16.2, 1.6), (12.6, 12.4, 5.6), (12.4, 6.0, 6.2), (12.0, -0.6, 6.2), (12.0, -6.4, 7.0), (11.8, -11.0, 5.4), (11.4, -14.6, 1.5)],
        [(17.0, 18.4, 1.5), (18.6, 14.2, 5.9), (20.2, 7.6, 8.1), (21.2, 0.0, 8.8), (21.2, -6.6, 8.2), (19.6, -13.0, 6.2), (16.0, -17.3, 1.5)],
    ],
}
GILL, GILL_FOOT = 3, 4
GILL_STEP = (0.0, 0.15, 0.35, 0.60, 0.75, 0.75, 0.0)   # how deep the skin lies behind the edge of the gill cover
# The rings where the skin of a bone begins.
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 8, 10
JOINT_RINGS = {FIRST_REAR: 0, FIRST_TAIL: 1, FIRST_CAUDAL: 2}

# The eyes sit on short stalks. The lower one, before the other, looks up and towards the belly, the upper one up and towards the back.
# `spread`: how far the foot of the stalk runs out to the front, the back, inwards and outwards.
EYES = {
    "female": [dict(centre=(6.9, -5.6), look=(-0.50, 0.82, -0.28), spread=(2.3, 3.6, 3.3, 2.8)), dict(centre=(10.0, 4.6), look=(0.50, 0.82, -0.28), spread=(2.8, 3.6, 3.3, 2.9))],
    "male": [dict(centre=(7.3, -6.0), look=(-0.55, 0.79, -0.28), spread=(2.6, 3.8, 3.2, 2.9)), dict(centre=(12.0, 12.0), look=(0.55, 0.79, -0.28), spread=(3.2, 3.8, 3.6, 2.7))],
}
EYE_RISE = 2.55                     # from the skin of the head to the middle of the iris
IRIS_RADIUS = 1.75
EYE_REACH = (2.0, 3.5, 5.0)         # how far from the pupil the three rings lie on the texture
EYE_SIZE = int(np.ceil(EYE_REACH[2] * 2 * DENSITY)) + 2

# The lower jaw: sections from its tip to its joint. Points: inner edge of the lip, its outer edge, side, lower edge, inner lower edge.
JAW = np.array([
    [(0.35, -5.0, 3.0), (0.0, -5.7, 2.9), (0.5, -6.6, 1.9), (0.9, -6.3, 0.9), (1.2, -5.2, 0.9)],
    [(2.0, -5.7, 3.75), (1.9, -6.6, 3.5), (2.4, -8.2, 2.3), (2.8, -7.7, 0.8), (2.9, -6.0, 0.8)],
    [(4.6, -7.1, 3.9), (4.7, -8.0, 3.35), (5.9, -10.1, 1.75), (6.0, -9.4, 0.7), (5.6, -7.2, 0.7)],
])
JAW_PIVOT = (4.8, -7.2, 2.4)

# Where each part lies on the texture: its top left corner. "top" is the whole upper side with its fringe and tail fin.
LAYOUT = {"top": (2, 3), "under": (396, 2), "eye": (346, 2), "jaw": (398, 212), "lip": (396, 194), "pectoral_left": (336, 46), "pelvic_left": (346, 172), "pectoral_right": (346, 212),
          "pelvic_right": (346, 234)}
TOP_X = 31.2    # the x at the upper border of "top"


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


def upper_rings(sex):
    """Rings of points (d, x, y) over the upper side, head first."""
    head = [np.array(ring, float) for ring in HEADS[sex]]
    foot = head[GILL] + np.stack([np.array(GILL_STEP) * 0.45, np.zeros(LINES), -np.array(GILL_STEP)], axis=1)
    end = trunk(JOINTS[3])  # the flesh of the tail ends in a rounded edge on the middle of the fin
    end[:, 0] += (0.8, 2.2, 3.4, 3.9, 3.4, 2.2, 0.8)
    end[:, 2] = 1.95
    return [*head, foot, trunk([26.5, 27.8, 29.0, 29.6, 29.0, 27.8, 26.0]), trunk(JOINTS[0]), trunk(48.5), trunk(JOINTS[1]), trunk(66.5), trunk(JOINTS[2]), trunk(JOINTS[3]), end]


def front_foot(ring):
    """The lower edge of the front of the head, below ring 0: on the straight lines between the points of the underside."""
    foot = ring.copy()
    foot[2], foot[4] = (4.9, 0.3, 0.8), (1.5, -4.6, 0.9)
    foot[1], foot[3], foot[5] = (foot[0] + foot[2]) / 2, (foot[2] + foot[4]) / 2, (foot[4] + foot[6]) / 2
    return foot


def under_ring(ring, i):
    """The underside below a ring: four points, flat in the middle, the edges shared with the upper side."""
    if i == 0:
        return front_foot(ring)[[0, 2, 4, 6]]
    points = [ring[0]]
    for share, line in ((0.70, 0), (0.70, 6)):
        points.append((ring[line, 0], ring[line, 1] * share, along(UNDER, ring[line, 0])))
    return np.array([*points, ring[6]], float)


def evenly(contour, count):
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fringe(side):
    """Rays of the dorsal (1) or anal fin (-1) as (base, tip) pairs of (d, x)."""
    if side > 0:
        tips, start, end, edge, count = DORSAL_TIPS, 4.1, 78.4, DORSAL_EDGE, DORSAL_RAYS
    else:
        tips, start, end, edge, count = VENTRAL_TIPS, 20.0, 78.2, VENTRAL_EDGE, ANAL_RAYS
    base = evenly([(d, along(edge, d)) for d in np.linspace(start, end, 160)], count)
    return np.stack([base, evenly(tips, count)], axis=1)


def caudal_rays():
    """The tail fin: a rounded fan."""
    half = evenly([(100.0, 0.0), (99.6, 2.6), (98.2, 5.2), (95.8, 7.6), (92.6, 9.2), (90.6, 9.5)], 9)
    tips = [(d, h) for d, h in half[:0:-1]] + [(d, -h) for d, h in half]
    return np.array([((79.6, 4.6 * s), tip) for s, tip in zip(np.linspace(1, -1, 17), tips)])


def paired_fins():
    """Fins that stand off the body, in planes of their own: p along the fin, q across it."""
    share = np.linspace(0, 1, 10)
    tips = evenly([(12.6, 3.4), (13.4, 1.8), (12.6, 0.0), (10.6, -1.8), (8.0, -3.0), (6.4, -3.2)], 10)
    pectoral = [((0.0, q), tuple(t)) for q, t in zip(np.interp(share, [0, 1], [1.6, -1.6]), tips)]
    tips = evenly([(4.8, 4.4), (5.6, 2.0), (5.4, -1.0), (4.4, -3.4), (3.4, -4.4)], 6)
    pelvic = [((0.0, q), tuple(t)) for q, t in zip(np.linspace(3.0, -3.0, 6), tips)]
    return {"pectoral": Fin(pectoral, [0, 3, 6, 9], pad=0.4, embed=1.0), "pelvic": Fin(pelvic, [0, 2, 5], pad=0.4, embed=1.4)}


# How the paired fins stand: origin, direction of the rays, direction across, density of the texture.
PAIRED = {
    "pectoral_left": ("pectoral", (21.6, -4.6, 7.9), (0.970, -0.10, 0.20), (0.10, 0.99, 0.10), DENSITY),
    "pectoral_right": ("pectoral", (21.6, -4.6, 0.35), (1.0, -0.06, -0.012), (0.06, 1.0, 0.0), UNDER_DENSITY),
    "pelvic_left": ("pelvic", (14.2, -15.9, 1.6), (0.52, -0.85, -0.07), (0.85, 0.52, 0.0), DENSITY),
    "pelvic_right": ("pelvic", (15.0, -15.2, 0.8), (0.62, -0.78, -0.03), (0.78, 0.62, 0.0), UNDER_DENSITY),
}

UNDER_GAP = 0.28


def fin_height(d, x, share):
    """The fringe slopes down from the edge of the body and ripples along its own edge."""
    ripple = 0.85 + 0.38 * np.sin(2 * np.pi * (d + 0.35 * abs(x)) / 13.5)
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
    pieces = {1: 9 if side > 0 else 4, 2: 5, 3: 4} if not far else {1: 4 if side > 0 else 2, 2: 2, 3: 2}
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
    ds = (78.5, 100.0) if far else (78.5, 91.5, 100.0)
    lines = [1.0, 0.0, -1.0] if far else [1.0, 0.45, -0.45, -1.0]
    for a, b in zip(ds, ds[1:]):
        for s, t in zip(lines, lines[1:]):
            corners = []
            for d, q in ((a, s), (b, s), (b, t), (a, t)):
                corners.append((d, np.interp(d, [78.5, 91.5], [4.6, 9.9]) * q, np.interp(d, [78.5, 91.5, 100], [1.95, 1.75, 0.9]) + (0.35 * (1 - q * q) if d > 80 else 0)))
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
        rings.append([(p, corner + DENSITY * reach * np.array([np.cos(a), -np.sin(a)]), (reach * np.cos(a), reach * np.sin(a))) for p, a in zip(points, angles)])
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
                 outward=(-0.6 if k >= 4 else 0.2, 0.1, -1), island="lip", attrs=[(k, 0.0), (m, 0.0), (m, 1.0), (k, 1.0)], mirrored=borrowed)


def add_spine(mesh, upper):
    """The male's bony point on the snout, above the mouth and turned forwards."""
    base = [(3.6, -1.0, 0.0), (5.4, -2.2, 0.0), (3.4, -3.6, 0.0)]
    base = [np.array([d, x, skin_height(upper, d, x) - 0.2]) for d, x, _ in base]
    tip = np.array([0.7, -2.0, 6.0])
    for a, b in zip(base, base[1:] + base[:1]):
        mesh.add([place(a), place(b), place(tip)], [top_uv(5.4, -1.4), top_uv(6.0, -2.6), top_uv(4.6, -3.0)], inside=place(np.mean(base, axis=0) - (0, 0, 0.6)), island="top", mirrored=True)


def add_front_part(mesh, sex):
    """Everything on the bone `body`, which differs between the sexes."""
    upper = upper_rings(sex)
    under = [under_ring(ring, i) for i, ring in enumerate(upper)]
    add_skin(lambda i: mesh, upper, under, range(FIRST_REAR + 1), range(LINES))
    add_under(lambda i: mesh, under, [i for i in range(FIRST_REAR + 1) if i != GILL_FOOT])
    add_front(mesh, upper[0], range(LINES))
    for index, eye in enumerate(EYES[sex]):
        add_eye(mesh, eye, index == 0, upper)
    if sex == "male":
        add_spine(mesh, upper)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    upper = upper_rings("female")
    under = [under_ring(ring, i) for i, ring in enumerate(upper)]
    axis = lambda d: tuple(place((d, 0.0, 0.62 * float(along(RIDGE, d)))))
    model.bone("root", None, place((50, 0, 4)))
    body = model.bone("body", "root", place((30, 0, 4)))
    rear = model.bone("rear", "body", axis(JOINTS[0]))
    tail = model.bone("tail", "rear", axis(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", axis(JOINTS[2]))
    jaw = model.bone("jaw", "body", place(JAW_PIVOT))
    for name, table in (("dorsal_fin", DORSAL_EDGE), ("anal_fin", VENTRAL_EDGE)):
        for number, parent, d in ((1, "body", 26 if table is DORSAL_EDGE else 30), (2, "rear", 48), (3, "tail", 66)):
            model.bone(f"{name}_{number}", parent, place((d, along(table, d), along(EDGE, d))))
    for name, (_, origin, *_) in PAIRED.items():
        model.bone(name, "body", place(origin))

    add_front_part(body, "female")
    model.male["body"] = Mesh()
    add_front_part(model.male["body"], "male")
    bone_of = lambda i: rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
    hind = range(FIRST_REAR, len(upper))
    add_skin(bone_of, upper, under, hind, range(LINES))
    add_under(bone_of, under, hind)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        centre = np.array(axis(JOINTS[JOINT_RINGS[index]]))
        for rings, quad, count in ((upper, top_quad, LINES - 1), (under, under_quad, 3)):
            sunk = [(place(p) - centre) * (0.95, 0.86, 1) + centre - (0, 0, 2.6 * SCALE) for p in rings[index]]
            for k in range(count):
                quad(mesh, rings, [(index, k), (index, k), (index, k + 1), (index, k + 1)], True, [sunk[k], place(rings[index][k]), place(rings[index][k + 1]), sunk[k + 1]])

    uvs, last = jaw_uv(), JAW.shape[1] - 1
    for i in range(len(JAW) - 1):
        for k in range(last):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            jaw.add([place(JAW[c]) for c in corners], [uvs[c] for c in corners], inside=place(JAW[i:i + 2].mean(axis=(0, 1))), island="jaw", attrs=[(c[0], c[1]) for c in corners])
        # its inner side, the floor of the mouth
        corners = [(i, 0), (i + 1, 0), (i + 1, last), (i, last)]
        jaw.add([place(JAW[c]) for c in corners], [uvs[0, 0] + (a, b) for a, b in ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))], inside=place(JAW[i:i + 2].mean(axis=(0, 1))), island="jaw", mirrored=True)
    tip = (0, 1, 2, 4)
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
    add_skin(mesh_of, upper, under, [0, 2, 4, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL, last], range(LINES), True)
    add_under(mesh_of, under, [0, 2, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL, last], True)
    add_front(model.far["body"], upper[0], (0, 2, 4, 6), True)
    for eye in EYES["female"]:
        add_eye(model.far["body"], eye, False, upper, far=True)
    uvs = jaw_uv()
    for k, m in ((0, 2), (2, 4)):
        corners = [(0, k), (2, k), (2, m), (0, m)]
        model.far["jaw"].add([place(JAW[c]) for c in corners], [uvs[c] for c in corners], inside=place(JAW.mean(axis=(0, 1))), island="jaw", mirrored=True)
    for side in (1, -1):
        add_fringe(model, side, far=True)
    add_caudal(model.far["caudal_fin"], far=True)


# ---------------------------------------------------------------------------------------------
# Colours. Painters get the place on the animal of every texel: d, x, y, the line across k and the ring i.

SAND, DEEP, LIGHT, PALE = (146, 127, 99), (106, 89, 67), (172, 154, 124), (214, 205, 180)
RUST, DARK = (160, 98, 54), (72, 57, 43)
BLUE, BLUE_LIGHT = (58, 120, 186), (126, 190, 226)
# The line makes a high arch over the pectoral fin and runs straight from there on.
LATERAL = [(20.6, 1.6), (21.8, 4.6), (23.8, 7.0), (26.4, 7.6), (28.8, 6.4), (31.0, 3.4), (33.2, 1.0), (36.0, 0.1), (40.0, 0.0), (82.0, 0.0)]
# Dark smudges on its straight part: d, x, radius, strength.
SMUDGES = [(41.0, 0.4, 1.9, 0.50), (57.4, 0.5, 2.7, 0.88), (71.5, 0.2, 1.8, 0.45)]


def scatter(seed, tries, radius, gap, taken=()):
    """Places without order on body, fringe left out, that keep apart: rows of d, x, r."""
    dice = np.random.RandomState(seed)
    kept = [tuple(t) for t in taken]
    own = []
    for _ in range(tries):
        d, x, r = dice.uniform(12, 81), dice.uniform(-23, 23), dice.uniform(*radius)
        inside = along(VENTRAL_EDGE, d) + r + 0.2 < x < along(DORSAL_EDGE, d) - r - 0.2
        if inside and all(np.hypot(d - a, x - b) > r + c + gap for a, b, c in kept):
            kept.append((d, x, r))
            own.append((d, x, r))
    return own


ROSETTES = scatter(11, 6000, (0.62, 1.75), 0.95, [(d, x, r) for d, x, r, _ in SMUDGES])
SPECKS = scatter(12, 4000, (0.50, 0.95), 0.35, [*ROSETTES, *((d, x, r) for d, x, r, _ in SMUDGES)])[:70]


def ground(d, x):
    """Sand: soft clouds of grey and brown, and a loose mosaic of scales a little lighter in their middle."""
    cloud = 0.65 * noise(d * 0.13, x * 0.13, 1) + 0.35 * noise(d * 0.33, x * 0.33, 2)
    colour = ramp(cloud, [0.18, 0.42, 0.60, 0.85], [(118, 101, 78), (138, 120, 93), SAND, (164, 147, 118)])
    grey = noise(d * 0.17 + 5, x * 0.17, 3)
    colour = mix(colour, (142, 135, 120), 0.45 * step(0.45, 0.75, grey))
    a, b = d * DENSITY / 4.0, x * DENSITY / 3.6
    a = a + 0.5 * (np.floor(b) % 2)
    off = np.maximum(np.abs(a - np.floor(a) - 0.5), np.abs(b - np.floor(b) - 0.5))
    luck = paintkit.cell_random(np.floor(a), np.floor(b), 7)
    colour = mix(colour, LIGHT, 0.42 * (off < 0.30) * step(0.30, 0.9, luck))
    return mix(colour, DEEP, 0.24 * (off < 0.30) * step(0.28, 0.05, luck))


def around(colour, d, x, places, margin, painter):
    """Lets `painter` colour the texels near each of the places."""
    colour = colour.copy()
    for index, (a, b, r) in enumerate(places):
        near = np.maximum(np.abs(d - a), np.abs(x - b)) < r + margin
        colour[near] = painter(index, colour[near], d[near] - a, x[near] - b, r)
    return colour


def rosette(index, colour, d, x, r):
    """A ring-like fleck: a soft grey middle, round it a wreath of light dots, outside a hint of shadow."""
    luck = lambda n: float(paintkit.cell_random(index, n, 21))
    angle, strength = np.arctan2(x, d), 0.40 + 0.55 * luck(1)
    # none is a perfect circle: a little oval, with a wavy edge
    away = np.hypot(d, x) * (1 + 0.11 * np.cos(2 * angle + 6.28 * luck(4)) + 0.06 * np.cos(3 * angle + 6.28 * luck(5))) + 0.30 * (noise(d * 1.4 + 7 * index, x * 1.4, 22) - 0.5)
    colour = mix(colour, DEEP, 0.30 * strength * step(r + 0.55, r + 0.1, away))
    colour = mix(colour, (166, 157, 134), 0.62 * strength * step(r + 0.10, r - 0.15, away))
    lobes = 0.5 + 0.5 * np.cos((5 + int(3 * luck(2))) * angle + 6.28 * luck(3))
    wreath = step(0.42, 0.18, np.abs(away - 0.76 * r) / max(r, 1.2)) * (0.25 + 0.75 * step(0.25, 0.65, lobes) * step(0.15, 0.55, noise(d * 0.8 + 3 * index, x * 0.8, 23) + 0.15))
    return mix(colour, PALE, 0.84 * strength * wreath)


def speck(index, colour, d, x, r):
    away = np.hypot(d * 1.15, x) + 0.35 * (noise(d * 1.3 + index, x * 1.3, 24) - 0.5)
    colour = mix(colour, RUST, 0.62 * step(r + 0.22, r - 0.15, away))
    return mix(colour, (110, 66, 38), 0.55 * step(0.45 * r + 0.1, 0.3 * r - 0.1, away))


def add_smudges(colour, d, x):
    for index, (a, b, r, strength) in enumerate(SMUDGES):
        away = np.hypot((d - a) * 0.95, x - b) + 1.3 * (noise(d * 0.8 + index, x * 0.8, 26) - 0.5)
        colour = mix(colour, DARK, strength * step(r + 0.35, 0.45 * r, away))
        colour = mix(colour, RUST, 0.45 * strength * (np.abs(away - 0.75 * r) < 0.28))
    return colour


def line(d, x, points, half, soft=0.25):
    return step(half + soft, half, paintkit.polyline_distance(d, x, points)[0])


def paint_top(sex):
    def painter(attrs):
        d, x, y, k, ring = (attrs[..., i] for i in range(5))
        colour = ground(d, x)
        # small light grains
        gx, gy = np.floor(d * DENSITY / 7), np.floor(x * DENSITY / 7)
        near = np.hypot(d * DENSITY / 7 - gx - 0.2 - 0.6 * paintkit.cell_random(gx, gy, 31), x * DENSITY / 7 - gy - 0.2 - 0.6 * paintkit.cell_random(gx, gy, 32)) * 7
        colour = mix(colour, PALE, 0.50 * (near < 1.05) * (paintkit.cell_random(gx, gy, 33) > 0.45))
        colour = around(colour, d, x, ROSETTES, 0.8, rosette)
        colour = around(colour, d, x, SPECKS, 0.8, speck)
        colour = add_smudges(colour, d, x)
        # Form: the light from above flattens every slope, so it is painted. Brightest along the ridge, dark towards the edge.
        colour *= np.interp(k, [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 5.5, 6.0], [0.78, 0.86, 0.93, 1.02, 1.08, 1.02, 0.93, 0.86, 0.78])[..., None]
        segment = np.sin(2 * np.pi * (d + 0.30 * np.abs(x)) / 2.9)
        colour *= (1 + 0.022 * segment * step(26, 33, d) * step(82, 74, d))[..., None]
        away = paintkit.polyline_distance(d, x, LATERAL)[0]
        colour = mix(colour, DARK, 0.38 * step(0.75, 0.30, away) * (d > 21.4))
        colour = mix(colour, (190, 174, 142), 0.62 * (away < 0.17) * (d > 21.4) * (np.sin(2 * np.pi * d / 1.7) > -0.5))

        # Head: the edges of cheek and gill cover, a paler rim and the shadow behind it.
        side = step(0.8, 1.8, k) * step(6.0, 5.3, k)
        colour = mix(colour, (196, 180, 148), 0.42 * side * step(GILL - 0.14, GILL - 0.04, ring) * (ring <= GILL))
        colour = mix(colour, (54, 42, 31), 0.58 * side * step(1.4, 3.0, k) * (ring > GILL + 0.01) * step(GILL_FOOT + 0.14, GILL_FOOT, ring))
        cheek = [(14.6, 1.5), (15.6, -3.0), (15.0, -8.0), (12.6, -11.6)]
        colour = mix(colour, DARK, 0.34 * line(d, x, cheek, 0.12, 0.45))
        colour = mix(colour, (188, 172, 140), 0.25 * line(d + 0.5, x, cheek, 0.10, 0.25))
        for eye in EYES[sex]:
            a, b = eye["centre"]
            colour = mix(colour, DEEP, 0.45 * step(5.0, 3.0, np.hypot(d - a, x - b)))
        # a groove behind the jaws, the lip, two nostrils
        colour = mix(colour, DARK, 0.40 * line(d, x, [(3.4, -6.3), (5.6, -7.9), (7.0, -10.6)], 0.12, 0.35))
        colour = mix(colour, (184, 152, 120), 0.65 * step(0.42, 0.10, ring) * step(2.6, 3.3, k) * step(5.4, 5.0, k))
        for a, b in ((3.6, -1.7), (4.6, -0.7)):
            colour = mix(colour, (48, 36, 28), 0.70 * (np.hypot(d - a, x - b) < 0.30))
        # fleshy base of the pectoral fin
        colour = mix(colour, (168, 148, 116), 0.55 * step(1.9, 0.9, np.hypot((d - 21.9) * 1.6, x + 4.6)))
        if sex == "male":
            colour = blue_head(colour, d, x, k, ring)
        return colour
    return painter


# Blue dots before and between the eyes and behind them: d, x, radius.
BLUE_DOTS = [(5.9, 1.2, 0.45), (6.3, 4.2, 0.50), (7.2, 7.2, 0.48), (7.9, 2.6, 0.42), (8.9, 5.2, 0.45), (8.0, -0.6, 0.42), (10.2, 1.6, 0.45), (10.9, 6.6, 0.40), (12.8, 3.4, 0.42), (13.0, -1.8, 0.40),
             (15.6, 1.2, 0.38), (16.0, 6.2, 0.42), (17.4, 11.6, 0.42), (15.4, 14.6, 0.40), (4.4, -9.0, 0.36), (8.8, -10.4, 0.40), (11.6, -9.8, 0.38), (11.8, -13.0, 0.38), (20.0, 15.4, 0.38)]


def blue_head(colour, d, x, k, ring):
    """The male's front edge is blue, lines run from it along the back and between the eyes, dots lie about them."""
    front = step(0.85, 0.05, ring) * step(4.3, 3.6, k)
    colour = mix(colour, BLUE, 0.80 * front)
    edge = [(7.4, 8.6), (9.6, 12.0), (13.0, 15.0), (17.5, 17.6), (23.0, 19.8), (30.0, 21.4)]
    colour = mix(colour, BLUE, 0.62 * line(d, x, edge, 0.35, 0.40) * step(32, 20, d) * (noise(d * 0.9, x * 0.9, 61) > 0.28))
    for way in ([(5.6, 2.6), (7.4, 1.0), (9.4, -0.4), (11.4, -1.0)], [(6.4, 6.0), (8.4, 6.6), (9.4, 8.6)], [(3.4, -6.0), (4.8, -6.9)], [(4.2, -3.2), (4.0, -1.4), (5.0, 0.4)]):
        colour = mix(colour, BLUE_LIGHT, 0.72 * line(d, x, way, 0.16, 0.16))
    for a, b, r in BLUE_DOTS:
        colour = mix(colour, BLUE_LIGHT, 0.68 * step(r + 0.12, r - 0.10, np.hypot(d - a, x - b)))
    return colour


def paint_fringe(rays, d, x, sex):
    """Pale rays, a sandy membrane between them darkened in patches, dots in rows and light tips."""
    m = paintkit.FinMap(d, x, rays)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(122, 106, 82), (142, 126, 99), (156, 140, 111), (188, 174, 144)])
    number = np.round(m.position * (m.count - 1))
    wave = noise(number * 0.21, 0 * number, 35 + int(rays[0, 0, 1] < -5))
    patch = step(0.50, 0.66, wave)
    colour = mix(colour, (92, 76, 57), 0.55 * patch * step(1.0, 0.7, m.along) * (0.65 + 0.35 * step(0.35, 0.65, noise(d * 0.35, x * 0.35, 36))))
    ray = m.ray < 0.17
    colour = mix(colour, (186, 171, 140), 0.42 * ray)
    colour = mix(colour, (92, 76, 57), 0.22 * ~ray)
    dots = (np.abs(m.along * 4 % 1 - 0.5) < 0.24) & (noise(number * 1.15 + 0.5, np.floor(m.along * 4) * 3.7, 37) > 0.66)
    colour = mix(colour, PALE, 0.50 * dots * step(0.1, 0.25, m.along))
    colour = mix(colour, (222, 213, 190), 0.75 * step(0.86, 0.96, m.along))
    colour *= (1 - 0.22 * step(0.12, 0.0, m.along))[..., None]
    if sex == "male":
        blue = step(16, 5, d) * (x > -3)
        colour = mix(colour, BLUE, 0.80 * blue * step(1.02, 0.70, m.along))
        colour = mix(colour, BLUE_LIGHT, 0.70 * blue * ((m.along < 0.20) | (ray & (number % 2 == 0))) * step(1.0, 0.8, m.along))
    # the rays reach a little beyond the membrane
    return colour, m.inside & (m.along <= 1 - 0.13 * np.sin(np.pi * m.across))


def paint_tail(d, x):
    m = paintkit.FinMap(d, x, caudal_rays())
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(138, 121, 94), (144, 127, 99), (136, 119, 92), (140, 124, 98)])
    for at, wide in ((0.42, 0.08), (0.74, 0.09)):   # two loose cross bands
        colour = mix(colour, (88, 72, 54), 0.52 * step(wide + 0.07, wide - 0.02, np.abs(m.along - at + 0.10 * (noise(x * 0.5, d * 0.1, 41) - 0.5))) * step(0.25, 0.45, noise(x * 0.7, d * 0.3, 42)))
    twig = (np.abs(m.across - 0.5) * m.gap < 0.13) & (m.along > 0.5)
    ray = m.ray < 0.18
    colour = mix(colour, (190, 175, 144), 0.44 * ray + 0.24 * (twig & ~ray))
    number = np.round(m.position * (m.count - 1))
    dots = (np.abs(m.along * 5 % 1 - 0.5) < 0.20) & (paintkit.cell_random(number, np.floor(m.along * 5), 43) > 0.55) & (m.ray < 0.32)
    colour = mix(colour, PALE, 0.55 * dots * (m.along > 0.25))
    colour = mix(colour, (222, 213, 190), 0.70 * step(0.93, 0.985, m.along))
    return colour, m.inside & (m.along <= 1 - 0.022 * np.sin(np.pi * m.across))


def paint_under(attrs):
    """Whitish: a cool sheen over the muscles, faint pink at the head, the slit of the gills."""
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    colour = np.broadcast_to(np.array((243, 239, 230), float), d.shape + (3,)).copy()
    colour = mix(colour, (222, 228, 234), 0.50 * step(0.45, 0.75, noise(d * 0.11, x * 0.14, 51)))
    colour = mix(colour, (248, 224, 210), 0.45 * step(24, 8, d))
    segment = np.sin(2 * np.pi * (d + 0.32 * np.abs(x)) / 3.4)
    colour *= (1 + 0.020 * segment * step(26, 34, d))[..., None]
    colour = mix(colour, (208, 206, 206), 0.50 * step(0.55, 0.2, paintkit.polyline_distance(d, x, LATERAL)[0]) * (d > 21))
    colour = mix(colour, (212, 208, 216), 0.50 * step(1.0, 0.4, np.hypot((d - 25) / 6.5, (x + 10) / 6.0)))
    colour = mix(colour, (178, 150, 140), 0.70 * line(d, x, [(17.5, 9.0), (20.5, 4.5), (21.4, -1.0), (20.6, -7.0), (17.6, -12.0), (14.4, -14.6)], 0.20, 0.45))
    return mix(colour, (176, 156, 124), 0.55 * np.maximum(step(0.16, 0.0, k), step(2.84, 3.0, k)))


def paint_under_fins(d, x):
    """The fringe and the tail from below: whitish, with faint rays. Cut a little short, so that no white rim shows from above."""
    result = []
    for side in (1, -1, 0):
        m = paintkit.FinMap(d, x, fringe(side) if side else caudal_rays())
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(232, 225, 211), (222, 212, 192), (204, 190, 164)])
        colour = mix(colour, (180, 163, 135), 0.30 * step(0.60, 0.40, noise(m.position * m.count * 0.4, m.along * 1.2, 55 + side)))
        limit = m.inside & (m.along <= (0.82 if side else 0.92)) & (np.abs(m.position - 0.5) < (0.485 if side else 0.45))
        result.append((colour, limit, d > 79.8 if side == 0 else (np.sign(x + 2) == side) & (d < 79.8)))
    return result


def paint_eye(sex):
    def painter(attrs):
        """Speckled skin with an iris of pale gold; a flap hangs from above into the pupil and leaves a dark crescent."""
        a, b = attrs[..., 0], attrs[..., 1]
        r = np.hypot(a, b)
        colour = ramp(r, [1.9, 2.6, 3.6, 5.0], [(178, 160, 126), (160, 141, 110), (142, 124, 96), (120, 104, 80)])
        colour = mix(colour, DARK, 0.42 * (noise(a * 0.95, b * 0.95, 71) > 0.64))
        colour = mix(colour, PALE, 0.38 * (noise(a * 0.95 + 9, b * 0.95, 72) > 0.66))
        if sex == "male":
            colour = mix(colour, BLUE_LIGHT, 0.45 * (np.abs(r - 3.0) < 0.22) * (noise(a, b, 73) > 0.42))
        colour = np.where((r < 2.10)[..., None], (112, 92, 66), colour)
        colour = np.where((r < 1.66)[..., None], (212, 176, 108), colour)
        pupil = np.hypot(a / 1.12, b + 0.05) < 1.25
        flap = np.hypot(a / 0.72, b - 0.95) < 1.0
        colour = np.where(pupil[..., None], (14, 14, 20), colour)
        return np.where((pupil & flap)[..., None], (190, 164, 112), colour)
    return painter


def paint_lip(sex):
    def painter(attrs):
        """The front of the head: skin that pales downwards; at the mouth the lip and below it the dark of the cleft."""
        k, v = attrs[..., 0], attrs[..., 1]
        colour = ramp(v, [0.0, 0.5, 1.0], [(130, 113, 87), (148, 130, 102), (196, 182, 156)])
        lip = step(2.5, 3.1, k)
        flesh = ramp(v, [0.0, 0.20, 0.40, 0.60, 1.0], [(188, 156, 124), (196, 160, 130), (150, 112, 90), (74, 44, 38), (64, 38, 34)])
        skin_lip = ramp(v, [0.0, 0.25, 0.6, 1.0], [(188, 156, 124), (178, 146, 116), (168, 146, 116), (206, 192, 166)])
        colour = mix(colour, skin_lip, lip)
        colour = mix(colour, flesh, step(3.95, 4.05, k))
        if sex == "male":
            colour = mix(colour, BLUE, 0.85 * step(4.0, 3.7, k) * step(1.0, 0.6, v))
            colour = mix(colour, BLUE_LIGHT, 0.75 * (v < 0.30) * step(5.2, 4.6, k))
        return colour
    return painter


def paint_jaw(sex):
    def painter(attrs):
        """Pale roll of the lip, sandy chin with specks, white below."""
        i, k = attrs[..., 0], attrs[..., 1]
        colour = ramp(k, [0.0, 0.5, 1.0, 1.4, 2.0, 2.6, 3.0, 4.0], [(190, 154, 124), (198, 164, 134), (158, 134, 104), (142, 124, 96), (156, 138, 109), (204, 190, 164), (232, 224, 210), (236, 230, 218)])
        colour = mix(colour, SAND, step(1.0, 1.9, i) * step(2.4, 1.8, k))
        colour = mix(colour, (120, 80, 50), 0.45 * (noise(i * 6, k * 4, 81) > 0.66) * (k > 1.0) * (k < 2.6))
        if sex == "male":
            colour = mix(colour, BLUE_LIGHT, 0.75 * (np.abs(k - 0.55) < 0.40) * step(1.8, 1.2, i))
        return colour
    return painter


def paint_paired(name, p, q, fin):
    m = paintkit.FinMap(p, q, fin.rays)
    ray = m.ray < (0.17 if name.endswith("left") else 0.3)
    if name.endswith("right"):
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(240, 234, 222), (232, 224, 208), (242, 236, 226)])
        colour = mix(colour, (198, 184, 164), 0.50 * ray)
    else:
        colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(164, 145, 114), (150, 132, 104), (158, 141, 112), (206, 194, 166)])
        band = step(0.13, 0.04, np.abs((m.along * 2.6) % 1 - 0.5) - 0.10)
        colour = mix(colour, (86, 70, 52), 0.34 * band * ~ray)
        colour = mix(colour, (200, 186, 156), 0.42 * ray)
    return colour, m.inside & (m.along <= 1 - 0.07 * np.sin(np.pi * m.across))


def faces_of(model, sex):
    """The faces seen from near on one sex."""
    if sex == "female":
        return model.faces()
    return [face for name, bone in model.bones.items() for face in model.male.get(name, bone.mesh).faces]


def paint(model, parts, sex):
    faces = faces_of(model, sex)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d = (xs + 0.5 - LAYOUT["top"][0]) / DENSITY
    x = TOP_X - (ys + 0.5 - LAYOUT["top"][1]) / DENSITY
    # Body first, its colours spread a little; the fins fill what is left beside it.
    for name, painter in (("top", paint_top(sex)), ("under", paint_under), ("jaw", paint_jaw(sex)), ("lip", paint_lip(sex)), ("eye", paint_eye(sex))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs[mask][None])[0]
        alpha |= mask
    body = ~paintkit.grow(~paintkit.grow(alpha, 1), 1)  # with the narrow strip under the edge of the gill cover
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    ud, ux = (ys + 0.5 - LAYOUT["under"][1]) / UNDER_DENSITY, TOP_X - (xs + 0.5 - LAYOUT["under"][0]) / UNDER_DENSITY
    sheets = {island: (paintkit.coverage([face for face in faces if face.island == island], WIDTH, HEIGHT) > 0) & ~body for island in ("fringe", "under_fringe")}
    upper, lower = ((a[sheets[island]][None], b[sheets[island]][None]) for island, a, b in (("fringe", d, x), ("under_fringe", ud, ux)))
    d, x = upper
    painted = [("fringe", *paint_fringe(fringe(side), d, x, sex), (np.sign(x + 2) == side) & (d < 79.9)) for side in (1, -1)]
    painted.append(("fringe", *paint_tail(d, x), (d > 79.9) | ((d > 79.0) & (np.abs(x) < 6.0))))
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
# Animations. Positive X rotation lifts what lies behind the pivot.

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

    # Lying on the sand: the jaw and one stretch of the fringe after the other stir, the pectoral lifts a little.
    idle = animkit.Clip(3.0, 36)
    breath = lambda phase, lag=0: max(0.0, animkit.sine(phase, 1, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (0, -5.0 * breath(phase), 0))
    idle.rotate("pectoral_left", lambda phase: (5.0 * breath(phase, 40), 0, 0))
    for bone, sign, number in FRINGES:
        idle.rotate(bone, lambda phase, s=sign, l=60 * number + (60 if sign > 0 else 100): (0, 0, 3.0 * s * breath(phase, l)))
    clips["idle"] = idle

    # Gliding just above the ground: two waves a second.
    swim = animkit.Clip(0.5, 20)
    pitch_wave(swim, [("body", 3.2, 0), ("rear", 7.5, 65), ("tail", 10.5, 130), ("caudal_fin", 12.5, 195)])
    flap(swim, 5.0, 120, 55)
    swim.track("root", "position", lambda phase: (0, 0.24 + 0.035 * animkit.sine(phase, 1, 200), 0))
    swim.rotate("pectoral_left", lambda phase: (1 + 3 * animkit.sine(phase, 1, 60), 0, 0))
    clips["swim"] = swim

    # Fleeing: six waves a second, nearly twice as wide.
    dart = animkit.Clip(0.1667, 12)
    pitch_wave(dart, [("body", 5.5, 0), ("rear", 13.0, 65), ("tail", 17.0, 130), ("caudal_fin", 19.0, 195)])
    flap(dart, 6.0, 120, 55)
    dart.track("root", "position", lambda phase: (0, 0.42 + 0.05 * animkit.sine(phase, 1, 200), 0))
    dart.hold("pectoral_left", "rotation", (-3, 0, 0))
    dart.hold("pelvic_left", "rotation", (0, -10, 0))
    dart.hold("pelvic_right", "rotation", (0, -10, 0))
    clips["dart"] = dart

    # Out of the water it stays flat and slaps head and tail up, twice hard, then once weakly.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = max(0.0, np.sin(2 * np.pi * 3 * phase)) ** 0.8
        return beat * (1.0 if phase < 2 / 3 else 0.35)
    flop.rotate("body", lambda phase: (-13 * curl(phase), 0, 0))
    flop.track("root", "position", lambda phase: (0, 0.05 * curl(phase), 0))
    for bone, degrees in (("rear", 20), ("tail", 16), ("caudal_fin", 14)):
        flop.rotate(bone, lambda phase, a=degrees: (a * curl(phase), 0, 0))
    for bone, sign, _ in FRINGES:
        flop.rotate(bone, lambda phase, s=sign: (0, 0, s * 6 * curl(phase)))
    flop.rotate("jaw", lambda phase: (0, -5 - 9 * max(0.0, animkit.sine(phase, 2, 40)), 0))
    flop.rotate("pectoral_left", lambda phase: (10 * curl(phase), 0, 0))
    clips["flop"] = flop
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, male {len(faces_of(fish, 'male'))}")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, file in (("female", NAME), ("male", f"{NAME}_male")):
        shown = faces_of(fish, sex)
        if not args.layout:
            check_layout(shown)
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(shown) if args.layout else paint(fish, fin_parts, sex)))
