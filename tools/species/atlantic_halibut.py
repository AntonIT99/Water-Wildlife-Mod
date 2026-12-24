"""Atlantic halibut (Hippoglossus hippoglossus): model, texture and animations.

    python tools/species/atlantic_halibut.py            writes the three asset files
    python tools/species/atlantic_halibut.py --layout   writes a texture that shows the layout instead

A fish of 130 cm total length at real size: 16 units to the block, so 20.8 units from the tip of the lower
jaw to the corners of the tail fin. The tables below are drawn 17.6 long, as those of the Pacific halibut, so that the two
can be compared number by number; `enlarge` brings the finished model to its size. Lengths are `d`, behind the tip of the jaw.

It lies on its left side as the Pacific halibut and the European plaice do, and has the same bones, so the game moves all
alike: the right, eyed side is up, the dorsal fin lies at -X, belly, pelvic fins and anal fin at +X. From above, with the
head pointing up, the dorsal fin is on the left.

Measured on photos of six fish: body without fins 30 to 34 % of the total length broad, 43 to 45 % with them, 23 % at the gill
cover, whose edge lies at 21 to 25 %; tail stalk 6.5 %; the lobes of the fins blunt, highest at 45 % (dorsal) and 49 % (anal);
tail fin 17 to 29 % broad, its edge hollowed by 3 to 3.5 %. From the Pacific halibut it differs in the deeper, thicker body, the rounder
fins, the more hollow tail, the longer lower jaw, eyes that stand out further, and a plainer skin: olive brown with
dark round spots and without white flecks, a pale seam round the fins and a pale edge on the gill cover.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_halibut"
WIDTH, HEIGHT = 512, 384
DENSITY = 28        # texels per unit of the upper side
UNDER_DENSITY = 16  # the plain white side needs fewer
EYE_DENSITY = 32
HEAD_DENSITY = 30   # jaw and lips
LENGTH = 17.6
SCALE = 20.8 / LENGTH


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def along(table, d):
    table = np.asarray(table, float)
    return np.interp(d, table[:, 0], table[:, 1])


# ---------------------------------------------------------------------------------------------
# Outline, seen from above: (d, x). The dorsal edge has negative x, the belly's positive.

DORSAL_EDGE = [(0.50, -0.55), (0.90, -0.88), (1.40, -1.20), (1.90, -1.46), (2.85, -1.90), (3.80, -2.28), (4.70, -2.58), (5.80, -2.84), (7.00, -2.94), (8.20, -2.80),
               (9.40, -2.42), (10.60, -1.90), (11.80, -1.30), (13.00, -0.76), (13.80, -0.56), (14.50, -0.58), (15.30, -0.80)]
VENTRAL_EDGE = [(1.25, 0.95), (1.90, 1.30), (2.85, 1.76), (3.80, 2.16), (4.70, 2.48), (5.80, 2.78), (7.00, 2.94), (8.20, 2.82),
                (9.40, 2.45), (10.60, 1.93), (11.80, 1.32), (13.00, 0.78), (13.80, 0.57), (14.50, 0.58), (15.30, 0.80)]
# The line of the tips of the rays: low in front, a broad blunt lobe in the middle, then a slightly hollow slope to the tail.
DORSAL_TIPS = [(1.55, -1.42), (2.00, -1.70), (2.90, -2.18), (3.80, -2.62), (4.80, -3.04), (5.80, -3.46), (6.60, -3.76), (7.20, -3.90), (7.90, -3.94), (8.50, -3.82),
               (9.15, -3.50), (10.40, -2.68), (11.40, -2.06), (12.40, -1.46), (13.30, -1.00), (14.05, -0.70)]
VENTRAL_TIPS = [(5.55, 2.80), (6.05, 3.05), (6.70, 3.38), (7.40, 3.72), (8.05, 3.91), (8.70, 3.91), (9.30, 3.62), (10.30, 2.90), (11.20, 2.24), (12.20, 1.56), (13.10, 1.04), (13.85, 0.72)]
DORSAL_START, ANAL_START, DORSAL_END, ANAL_END = 1.30, 5.20, 13.75, 13.55
DORSAL_RAYS, ANAL_RAYS = 84, 62     # it has about 102 and 77; more than this would blur into grey

# Heights above the ground: ridge over the backbone, edge where the fins stand, underside.
RIDGE = [(0.9, 1.16), (1.6, 1.34), (2.8, 1.62), (4.2, 1.90), (5.6, 2.04), (7.0, 1.99), (8.4, 1.79), (10.4, 1.40), (11.8, 1.10), (13.3, 0.82), (14.5, 0.62), (15.3, 0.46)]
EDGE = [(0.5, 0.54), (3.0, 0.60), (7.0, 0.62), (10.0, 0.53), (12.5, 0.44), (14.5, 0.38), (15.3, 0.35), (17.6, 0.24)]
UNDER = [(0.9, 0.22), (1.6, 0.16), (2.8, 0.08), (4.2, 0.06), (5.4, 0.05), (8.0, 0.05), (10.4, 0.06), (11.8, 0.09), (13.3, 0.13), (14.5, 0.16), (15.3, 0.26)]

# Nine lines run from the dorsal edge over the ridge to the ventral edge, on both sides of the fish. The flesh is a full
# lens; only the narrow band beside the fins, where their muscles lie, falls off steeply.
ACROSS = np.array((-1.0, -0.86, -0.62, -0.32, 0.0, 0.32, 0.62, 0.86, 1.0))
DOME = np.array((0.0, 0.50, 0.81, 0.965, 1.0, 0.965, 0.82, 0.52, 0.0))
KEEL = np.array((0.0, 0.52, 0.84, 0.97, 1.0, 0.97, 0.84, 0.52, 0.0))
LINES = len(ACROSS)
JOINTS = (6.60, 10.40, 13.30, 14.50)   # body | rear | tail | caudal fin; the last ones end the trunk

# The upper lip runs from the forehead round the tip of the snout and back along the slanting cleft of the mouth to its corner
# below the eye: d, x, height on the eyed side, height on the blind side.
LIP = np.array([(0.52, -0.55, 0.54, 0.54), (0.38, -0.42, 0.78, 0.37), (0.29, -0.27, 0.89, 0.30), (0.26, -0.10, 0.93, 0.27), (0.35, 0.06, 0.97, 0.25), (0.56, 0.24, 1.02, 0.23),
                (0.85, 0.47, 1.00, 0.23), (1.12, 0.73, 0.87, 0.28), (1.25, 0.95, 0.54, 0.54)])
# Where each ring crosses the nine lines. The cheek and the gill cover end in curved edges with a step down behind them.
RINGS = [
    [0.80, 0.72, 0.68, 0.72, 0.84, 1.00, 1.20, 1.38, 1.50],
    [1.55, 1.55, 1.55, 1.60, 1.66, 1.74, 1.84, 1.92, 1.95],
    [2.10, 2.30, 2.55, 2.76, 2.86, 2.82, 2.64, 2.40, 2.25],     # edge of the cheek
    [2.16, 2.37, 2.63, 2.85, 2.95, 2.91, 2.72, 2.47, 2.31],
    [3.00, 3.25, 3.58, 3.84, 3.95, 3.86, 3.56, 3.15, 2.80],     # edge of the gill cover
    [3.06, 3.32, 3.66, 3.94, 4.06, 3.97, 3.66, 3.23, 2.86],
    [4.40, 4.52, 4.70, 4.85, 4.90, 4.88, 4.78, 4.60, 4.40], 5.70, 6.60, 7.80, 9.10, 10.40, 11.80, 13.30, 14.50]
CHEEK, CHEEK_FOOT, GILL, GILL_FOOT = 3, 4, 5, 6
CHEEK_STEP = np.array((0, 0, 0.03, 0.06, 0.08, 0.09, 0.09, 0.07, 0))
GILL_STEP = np.array((0, 0, 0.05, 0.13, 0.19, 0.21, 0.21, 0.16, 0))
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 9, 12, 14     # the rings where the skin of a bone begins


def skin(ds, upper):
    """One ring over the upper or the blind side."""
    ds = np.broadcast_to(np.asarray(ds, float), (LINES,)).copy()
    edge = np.where(ACROSS < 0, -along(DORSAL_EDGE, ds), along(VENTRAL_EDGE, ds))
    dome = (DOME if upper else KEEL).copy()
    chin = np.interp(ds[-1], [1.5, 3.0, 5.0], [0.10, 0.10, 0.0])    # the throat has no fin and is round
    dome[-2] += chin
    if not upper:                                                     # the edges of the blind side are straighter
        straight = np.interp(ACROSS, [-1, 1], [ds[0], ds[-1]])
        ds = 0.5 * straight + 0.5 * ds
    ds[[0, -1]] = np.broadcast_to(ds, (LINES,))[[0, -1]]
    x = ACROSS * np.where(ACROSS < 0, -along(DORSAL_EDGE, ds), along(VENTRAL_EDGE, ds))
    low, high = along(EDGE, ds), along(RIDGE if upper else UNDER, ds)
    return np.stack([ds, x, low + (high - low) * dome], axis=1)


def rings(upper):
    result = [LIP[:, [0, 1, 2 if upper else 3]].copy()]
    result += [skin(ds, upper) for ds in RINGS]
    if upper:
        result[CHEEK_FOOT][:, 2] -= CHEEK_STEP
        result[GILL_FOOT][:, 2] -= GILL_STEP
    else:
        result[GILL_FOOT][:, 2] += 0.45 * GILL_STEP
    end = skin(JOINTS[3], upper)    # the flesh of the tail ends in a rounded edge on the middle of the fin
    end[:, 0] += (0.10, 0.25, 0.42, 0.55, 0.60, 0.55, 0.42, 0.25, 0.10)
    end[:, 1] *= 1.10
    end[:, 2] = along(EDGE, end[:, 0]) + (0.012 if upper else -0.05)
    return result + [end]


# The lower jaw: sections from its tip to its joint. Points: inner edge of the lip, its roll, outer edge, roll and inner edge of the blind side.
JAW = np.array([
    [(0.20, -0.14, 0.83), (0.06, -0.06, 0.79), (-0.03, 0.02, 0.54), (0.06, -0.05, 0.33), (0.20, -0.13, 0.29)],
    [(0.40, 0.09, 0.92), (0.28, 0.23, 0.89), (0.18, 0.38, 0.53), (0.26, 0.24, 0.25), (0.33, 0.09, 0.25)],
    [(0.74, 0.37, 0.95), (0.67, 0.54, 0.91), (0.60, 0.70, 0.52), (0.68, 0.55, 0.20), (0.75, 0.37, 0.21)],
    [(1.22, 0.72, 0.80), (1.26, 0.83, 0.72), (1.36, 0.97, 0.54), (1.26, 0.83, 0.32), (1.22, 0.72, 0.30)],
])
JAW_PIVOT = np.array([0.80, 0.54, z(1.24)])
# The bone of the upper jaw, a plate that lies on the cheek along the cleft and widens towards its end below the eye: front and rear edge.
MAXILLA = [((0.26, -0.10), (0.38, -0.22)), ((0.55, 0.235), (0.69, 0.08)), ((0.86, 0.475), (1.03, 0.25)), ((1.25, 0.75), (1.43, 0.42))]
MAXILLA_RISE = (0.015, 0.05, 0.075, 0.085)

# The eyes, wide apart: the right one looks up, the left one, which has wandered over, sits on the edge of the back.
# `spread`: how far the dome runs out to the front, back, inner and outer side.
EYES = [dict(centre=(1.27, -0.05), look=(0.34, 0.90, -0.25), spread=(0.38, 0.52, 0.38, 0.36)), dict(centre=(1.58, -0.87), look=(-0.58, 0.79, -0.18), spread=(0.40, 0.54, 0.36, 0.24))]
EYE_RISE = 0.27                     # from the skin of the head to the top of the eye
IRIS_RADIUS = 0.205
EYE_REACH = (0.225, 0.50, 0.74)     # how far from the pupil the three rings lie on the texture, in units
EYE_SIZE = int(np.ceil(EYE_REACH[2] * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. "top" is the whole upper side with its fringe and tail fin.
LAYOUT = {"top": (3, 2), "under": (3, 250), "eye": (292, 250), "jaw": (348, 250), "lip": (420, 250), "pelvic_right": (424, 282), "pelvic_left": (470, 282), "pectoral_right": (292, 326),
          "pectoral_left": (390, 326)}
TOP_X = -4.32       # the x at the upper border of "top"
UNDER_X = -4.10

# The band beside the fins is steep. Its texels are spread by moving the fringe outwards on the texture by this much.
DORSAL_SHIFT = [(0.5, 0.06), (3.0, 0.16), (6.0, 0.28), (9.0, 0.26), (12.0, 0.10), (13.5, 0.0)]
VENTRAL_SHIFT = [(1.2, 0.20), (3.0, 0.32), (6.0, 0.28), (9.0, 0.26), (12.0, 0.10), (13.5, 0.0)]


def shift(d, side):
    return np.where(np.asarray(side) < 0, -along(DORSAL_SHIFT, d), along(VENTRAL_SHIFT, d))


def top_uv(d, x, k=None):
    """Place on the texture of a point of the upper side: on the line k of the skin, or on the fringe beside it if there is none."""
    share = 1.0 if k is None else {0: 1.0, LINES - 1: 1.0, 1: 0.12, LINES - 2: 0.12}.get(k, 0.0)
    moved = np.asarray(x) + share * shift(d, np.sign(x))
    return np.stack([LAYOUT["top"][0] + np.asarray(d) * DENSITY, LAYOUT["top"][1] + (moved - TOP_X) * DENSITY], axis=-1)


def under_uv(d, x):
    """The white side lies below the other on the texture."""
    return np.stack([LAYOUT["under"][0] + (np.asarray(d) + 0.05) * UNDER_DENSITY, LAYOUT["under"][1] + (np.asarray(x) - UNDER_X) * UNDER_DENSITY], axis=-1)


def evenly(contour, count):
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fringe(side):
    """Rays of the dorsal (-1) or anal fin (1) as (base, tip) pairs of (d, x)."""
    if side < 0:
        tips, start, end, edge, count = DORSAL_TIPS, DORSAL_START, DORSAL_END, DORSAL_EDGE, DORSAL_RAYS
    else:
        tips, start, end, edge, count = VENTRAL_TIPS, ANAL_START, ANAL_END, VENTRAL_EDGE, ANAL_RAYS
    base = evenly([(d, along(edge, d)) for d in np.linspace(start, end, 60)], count)
    return np.stack([base, evenly(tips, count)], axis=1)


def caudal_rays():
    """The tail fin: broad, with pointed corners and a hollow edge."""
    half = evenly([(16.96, 0.0), (16.99, 0.50), (17.10, 1.05), (17.30, 1.60), (17.58, 2.10)], 10)
    tips = [(d, -h) for d, h in half[:0:-1]] + [(d, h) for d, h in half]
    return np.array([((14.42, 0.60 * s), tip) for s, tip in zip(np.linspace(-1, 1, 19), tips)])


def paired_fins():
    """Fins that stand off the body, in planes of their own: p along the fin, q across it."""
    share = np.linspace(0, 1, 12)
    tips = evenly([(1.35, -0.50), (1.95, -0.42), (2.25, -0.20), (2.26, 0.02), (1.95, 0.25), (1.45, 0.40)], 12)     # its first rays are the longest
    pectoral = [((0.0, q), tuple(t)) for q, t in zip(np.interp(share, [0, 1], [-0.23, 0.23]), tips)]
    tips = evenly([(0.92, -0.30), (1.08, -0.08), (1.00, 0.14), (0.74, 0.30)], 6)
    pelvic = [((0.0, q), tuple(t)) for q, t in zip(np.linspace(-0.12, 0.12, 6), tips)]
    return {"pectoral": Fin(pectoral, [0, 3, 7, 11], pad=0.05, embed=0.14), "pelvic": Fin(pelvic, [0, 2, 5], pad=0.05, embed=0.16)}


# How the paired fins stand: kind, origin, direction of the rays, direction across, density of the texture.
PAIRED = {
    "pectoral_right": ("pectoral", (0.42, 1.73, z(4.10)), (-0.34, 0.31, 0.90), (-0.93, 0.02, -0.34), DENSITY),
    "pectoral_left": ("pectoral", (0.50, 0.012, z(3.98)), (-0.28, 0.0, 0.96), (-0.95, 0.0, -0.30), 14),
    "pelvic_right": ("pelvic", (1.96, 1.00, z(4.05)), (0.42, 0.10, 0.90), (0.90, -0.25, -0.42), DENSITY),
    "pelvic_left": ("pelvic", (1.84, 0.30, z(3.98)), (0.48, 0.02, 0.88), (0.88, 0.22, -0.48), 14),
}

UNDER_GAP = 0.045


def fin_height(d, x):
    """The fringe slopes down from the edge of the body towards the ground and ripples along its own edge."""
    edges, tips = (DORSAL_EDGE, DORSAL_TIPS) if x < 0 else (VENTRAL_EDGE, VENTRAL_TIPS)
    base = abs(along(edges, d))
    share = np.clip((abs(x) - base) / max(abs(along(tips, d)) - base, 0.35), -1.0, 1.05)    # negative inside the body
    ripple = 0.22 + 0.075 * np.sin(2 * np.pi * d / 2.5)
    droop = np.interp(d, [1.2, 4.0, 6.5, 12.0, 14.0], [0.05, 0.35, 1.0, 1.0, 0.4]) * share
    return along(EDGE, d) * (1 - droop) + ripple * droop + 0.012


def add_sheet(mesh, corners, far, uv=top_uv, below=None):
    """A piece of the fringe or the tail fin. Close beneath it lies a second one, for its lower side is pale; from afar there is only the first.
    `below` holds the corners of the lower one where they differ."""
    (d0, x0, _), (d1, x1, _), (d2, x2, _), _ = corners
    turn = lambda points: [points[i] for i in (0, 3, 2, 1)]  # both sheets are folded along the same diagonal, or they would cross
    faces_up = (d1 - d0) * (x2 - x0) - (x1 - x0) * (d2 - d0) > 0
    below = below or corners
    above, below = (corners, turn(below)) if faces_up else (turn(corners), below)
    mesh.add([place(p) for p in above], [uv(d, x) for d, x, _ in above], island="fringe", mirrored=far)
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
    pieces = {1: 5 if side < 0 else 2, 2: 5, 3: 3 if side < 0 else 2} if not far else {1: 2 if side < 0 else 1, 2: 3, 3: 1}
    uv = lambda d, x: top_uv(d, x + shift(d, side) - shift(d, np.sign(x)))
    for number, start, end in limits:
        mesh = Mesh() if far else model.mesh(f"{name}_{number}")
        overlap = 0.24
        at = np.linspace(start - overlap * (number > 1), end + overlap * (number < 3), pieces[number] + 1)
        columns = np.interp(at, bases, np.arange(len(bases)))
        near, next_ = np.floor(columns).astype(int), np.minimum(np.floor(columns).astype(int) + 1, len(rays) - 1)
        picked = rays[near] * (1 - (columns - near))[:, None, None] + rays[next_] * (columns - near)[:, None, None]
        way = picked[:, 1] - picked[:, 0]
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        inner, outer = picked[:, 0] - (0, side * (0.40 if far else 0.07)), picked[:, 1] + 0.05 * way
        if number == 1:
            inner[0] -= (0.10, 0)
            outer[0] -= (0.14, 0) if side < 0 else (0.20, -0.14)
        if number == 3:
            outer[-1] += (0.10, 0)
        # push the outer edge out until no tip between two columns lies beyond it
        contour = evenly(tips, 200)
        for _ in range(6):
            for a in range(len(outer) - 1):
                edge = unit(outer[a + 1] - outer[a])
                out = np.array([-edge[1], edge[0]])
                out *= np.sign(out @ (outer[a] - inner[a]))
                rel = contour - outer[a]
                beside = (rel @ edge > 0) & (rel @ edge < np.linalg.norm(outer[a + 1] - outer[a]))
                over = (rel[beside] @ out).max(initial=-1) + 0.05
                if over > 0:
                    outer[a] += over * out
                    outer[a + 1] += over * out
        middle = inner * 0.45 + outer * 0.55
        tilt = lambda row, b: (row[max(b, 1)][1] - row[max(b, 1) - 1][1]) / (row[max(b, 1)][0] - row[max(b, 1) - 1][0])
        rows = [inner, outer] if far or number == 3 or side < 0 and number == 1 else [inner, middle, outer]
        for first, second in zip(rows, rows[1:]):
            for a in range(len(at) - 1):
                corners = [first[a], first[a + 1], second[a + 1], second[a]]
                # The pale lower sheets do not overlap: one stretch beating higher than the next would show them from above.
                back = lambda b: ((b == 0 and number > 1) - float(b == len(at) - 1 and number < 3)) * (overlap - 0.12)
                below = [row[b] + back(b) * np.array([1, tilt(row, b)]) for row, b in ((first, a), (first, a + 1), (second, a + 1), (second, a))]
                below = [(d, x, fin_height(d, x)) for d, x in below]
                add_sheet(mesh, [(d, x, fin_height(d, x)) for d, x in corners], far, uv, below)
        if far:
            model.far[f"{name}_{number}"] = mesh


def add_caudal(mesh, far=False):
    ds = (14.25, 17.66) if far else (14.25, 15.90, 17.66)
    height = {14.25: 0.36, 15.90: 0.32, 17.66: 0.22}
    lines = [-1.0, 0.0, 1.0] if far else [-1.0, -0.5, 0.0, 0.5, 1.0]
    half = lambda d: np.interp(d, [14.25, 15.90, 17.66], [0.62, 1.36, 2.25])
    flat = lambda d, x: top_uv(d, x, 4)
    for a, b in zip(ds, ds[1:]):
        for s, t in zip(lines, lines[1:]):
            corners = [(a, s), (b, s), (b, t), (a, t)]
            # the corners of the fin hang a little lower than its middle
            add_sheet(mesh, [(d, half(d) * q, height[d] - 0.06 * abs(q) * (d > 15)) for d, q in corners], far, flat)


def place(point):
    d, x, y = point
    return np.array([x, y, z(d)])


def height_at(upper, d, x):
    """Height of the upper side at a place, or at the nearest of its triangles if the place is just beside it."""
    best, height = -np.inf, 0.0
    for i in range(len(upper) - 1):
        for k in range(LINES - 1):
            quad = np.array([upper[i][k], upper[i + 1][k], upper[i + 1][k + 1], upper[i][k + 1]])
            for tri in (quad[[0, 1, 2]], quad[[0, 2, 3]]):
                matrix = np.array([tri[:, 0], tri[:, 1], np.ones(3)])
                if abs(np.linalg.det(matrix)) > 1e-4:
                    weights = np.linalg.solve(matrix, [d, x, 1])
                    if weights.min() > best:
                        best, height = weights.min(), float(weights @ tri[:, 2])
    if best < -0.12:
        raise ValueError((d, x))
    return height


def add_eye(mesh, eye, first, upper, far=False):
    """A dome whose sides run out into the skin of the head; the iris is a flat plate, tilted towards the glance."""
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
    centre = np.array([x + 0.05 * outer, height_at(upper, d, x) + EYE_RISE - 0.5 * IRIS_RADIUS * rise[1], z(d)])
    iris = [centre + radius * (np.cos(a) * level + np.sin(a) * rise) for a in angles]
    foot = []
    for a in angles:
        behind, inside = np.cos(a), np.sin(a)
        at = d + behind * (back if behind > 0 else front), x - outer * inside * (inwards if inside > 0 else outwards)
        foot.append(place((*at, height_at(upper, *at) - (0.08 if far else 0.02))))
    # halfway out the dome still has most of its height
    shoulder = [a * (0.52, 0.74, 0.52) + b * (0.48, 0.26, 0.48) for a, b in zip(iris, foot)]
    loops = []
    for points, reach in zip((iris, shoulder, foot), EYE_REACH):
        loops.append([(p, corner + EYE_DENSITY * reach * np.array([np.cos(a), -np.sin(a)]), (reach * np.cos(a), reach * np.sin(a))) for p, a in zip(points, angles)])
    inside = centre - (0, 0.6, 0)
    faces = [[loops[0][j] for j in quad] for quad in (((0, 1, 2, 3),) if far else ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)))]
    pairs = [(loops[0], loops[2])] if far else list(zip(loops, loops[1:]))
    for near, wide in pairs:
        faces += [[wide[j], wide[(j + 1) % count], near[(j + 1) % count], near[j]] for j in range(count)]
    for face in faces:
        mesh.add([p for p, _, _ in face], [uv for _, uv, _ in face], inside=inside, island="eye", attrs=[a for _, _, a in face], mirrored=not first or far)


def jaw_uv():
    """The jaw unrolled: along it one way, round it the other; the last row closes the ring."""
    closed = np.concatenate([JAW, JAW[:, :1]], axis=1)
    way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(JAW[:, 2], axis=0), axis=1))])
    arc = np.concatenate([np.zeros((4, 1)), np.cumsum(np.linalg.norm(np.diff(closed, axis=1), axis=2), axis=1)], axis=1)
    return np.stack([np.repeat(way[:, None], 6, axis=1), arc], axis=2) * HEAD_DENSITY + LAYOUT["jaw"] + 1


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    upper, under = rings(True), rings(False)
    axis = lambda d: (0.0, float(along(EDGE, d)) + 0.1, z(d))
    model.bone("root", None, (0, 0.7, 0))
    body = model.bone("body", "root", (0, 0.7, z(5.20)))
    rear = model.bone("rear", "body", axis(JOINTS[0]))
    tail = model.bone("tail", "rear", axis(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", axis(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    for name, table in (("dorsal_fin", DORSAL_EDGE), ("anal_fin", VENTRAL_EDGE)):
        for number, parent, d in ((1, "body", 4.7 if table is DORSAL_EDGE else 6.1), (2, "rear", 8.5), (3, "tail", 11.6)):
            model.bone(f"{name}_{number}", parent, (along(table, d), along(EDGE, d), z(d)))
    for name, (_, origin, *_) in PAIRED.items():
        model.bone(name, "body", origin)

    bone_of = lambda i: body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal

    def top_quad(mesh, corners, borrowed=False, shown=None):
        """Quad over (ring, line) corners of the upper side; `shown` moves its points without moving its texels."""
        points = [place(upper[i][k]) for i, k in corners] if shown is None else shown
        uvs = [top_uv(upper[i][k][0], upper[i][k][1], k) for i, k in corners]
        mesh.add(points, uvs, outward=(0, 1, 0.05), island="top", attrs=[(*upper[i][k], k, i) for i, k in corners], mirrored=borrowed)

    def under_quad(mesh, corners, borrowed=False, shown=None):
        points = [place(under[i][k]) for i, k in corners] if shown is None else shown
        mesh.add(points, [under_uv(*under[i][k][:2]) for i, k in corners], outward=(0, -1, 0), island="under", attrs=[(*under[i][k], k, i) for i, k in corners], mirrored=borrowed)

    for i in range(len(upper) - 1):
        for k in range(LINES - 1):
            top_quad(bone_of(i), [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)])
    solid = [i for i in range(len(under)) if i != CHEEK_FOOT]
    for i, j in zip(solid, solid[1:]):
        for k in range(LINES - 1):
            under_quad(bone_of(i), [(i, k), (j, k), (j, k + 1), (i, k + 1)])

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, d in ((FIRST_REAR, rear, JOINTS[0]), (FIRST_TAIL, tail, JOINTS[1]), (FIRST_CAUDAL, caudal, JOINTS[2])):
        centre = np.array(axis(d))
        for loop, quad, squeeze in ((upper, top_quad, (0.92, 0.80, 1)), (under, under_quad, (0.96, 0.90, 1))):
            sunk = [(place(p) - centre) * squeeze + centre - (0, 0, 0.42) for p in loop[index]]
            for k in range(LINES - 1):
                quad(mesh, [(index, k), (index, k), (index, k + 1), (index, k + 1)], True, [sunk[k], place(loop[index][k]), place(loop[index][k + 1]), sunk[k + 1]])

    # The front of the head: a rolled lip on both sides and between them the way into the mouth.
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(LIP[:, :2], axis=0).T))])
    fade = np.array((0, 0.6, 1, 1, 1, 1, 1, 0.7, 0))
    front = np.array([(-0.5, -0.5), (-0.7, -0.4), (-0.9, -0.1), (-0.9, 0.3), (-0.7, 0.6), (-0.6, 0.7), (-0.6, 0.7), (-0.5, 0.7), (0, 0)])
    rows = [upper[0]]
    for loop, down in ((upper, -1), (under, 1)):
        roll = loop[0].copy()
        roll[:, :2] += 0.055 * front * fade[:, None]
        roll[:, 2] += down * 0.10 * fade
        rows.append(roll)
    rows.append(under[0])
    corner = np.array(LAYOUT["lip"]) + 1
    lip_uv = lambda k, row: corner + (way[k] * HEAD_DENSITY, (0, 5, 16, 21)[row])
    for row, outward in ((0, (0.3, 0.8, -1)), (1, (0.3, 0, -1)), (2, (0.3, -0.8, -1))):
        for k in range(LINES - 1):
            corners = [(k, row), (k + 1, row), (k + 1, row + 1), (k, row + 1)]
            body.add([place(rows[r][j]) for j, r in corners], [lip_uv(j, r) for j, r in corners], outward=outward, island="lip", attrs=corners)

    # The bone of the upper jaw.
    plate = [[np.array([d, x, height_at(upper, d, x) + high]) for d, x in pair] for pair, high in zip(MAXILLA, MAXILLA_RISE)]
    sunk = [[p - (0, 0, high + 0.03) for p in pair] for pair, high in zip(plate, MAXILLA_RISE)]
    shown = lambda points, uvs, outward: body.add([place(p) for p in points], [top_uv(p[0], p[1], 4) for p in uvs], outward=outward, island="top", mirrored=True)
    for (a, b), (c, e), (sa, sb), (sc, se) in zip(plate, plate[1:], sunk, sunk[1:]):
        shown((a, b, e, c), (a, b, e, c), (0, 1, 0))
        shown((b, e, se, sb), (b, e, e, b), (-0.5, 0.2, 0.6))
        shown((a, c, sc, sa), (a, c, c, a), (0.6, 0.2, -0.6))
    (a, b), (sa, sb) = plate[-1], sunk[-1]
    shown((a, b, sb, sa), (a, b, b, a), (0.2, 0.2, 1))

    # Lower jaw, closed all round and at its tip.
    uvs = jaw_uv()
    for i in range(3):
        for k in range(5):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            jaw.add([place(JAW[r, c % 5]) for r, c in corners], [uvs[c] for c in corners], inside=place(JAW[i:i + 2].mean(axis=(0, 1))), island="jaw", attrs=corners)
    for tip in ((0, 1, 3, 4), (1, 2, 3)):
        jaw.add([place(JAW[0, k]) for k in tip], [uvs[0, k] + (0.6, 0) for k in tip], outward=(0, 0, -1), island="jaw", mirrored=True)

    for index, eye in enumerate(EYES):
        add_eye(body, eye, index == 0, upper)

    parts = paired_fins()
    for name, (kind, origin, p_axis, q_axis, density) in PAIRED.items():
        parts[kind].add_to(model.mesh(name), origin, unit(p_axis), unit(q_axis), density, LAYOUT[name], name, outward=(0, 1, 0) if name.endswith("right") else (0, -1, 0))
    for side in (-1, 1):
        add_fringe(model, side)
    add_caudal(caudal)
    add_far(model, upper, under)
    enlarge(model)
    return model, parts


def enlarge(model):
    """From the 17.6 units of the tables to the real size; `attrs` and with them the painters keep the drawn lengths."""
    for bone in model.bones.values():
        bone.pivot = tuple(SCALE * c for c in bone.pivot)
    for face in [*model.faces(), *(face for mesh in model.far.values() for face in mesh.faces)]:
        face.points = [tuple(SCALE * c for c in point) for point in face.points]


def add_far(model, upper, under):
    """The version seen from afar: the same outline, dome and texels with fewer rings and lines."""
    lines, below, kept = (0, 1, 2, 4, 6, 7, 8), (0, 1, 4, 7, 8), (0, 2, GILL, 8, FIRST_REAR, 11, FIRST_TAIL, FIRST_CAUDAL, 16)
    names = {0: "body", 2: "body", GILL: "body", 8: "body", FIRST_REAR: "rear", 11: "rear", FIRST_TAIL: "tail", FIRST_CAUDAL: "caudal_fin"}
    for name in ("body", "rear", "tail", "caudal_fin", "jaw", "pectoral_left", "pelvic_left"):
        model.far[name] = Mesh()
    for i, j in zip(kept, kept[1:]):
        mesh = model.far[names[i]]
        for k, m in zip(lines, lines[1:]):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            mesh.add([place(upper[r][c]) for r, c in corners], [top_uv(upper[r][c][0], upper[r][c][1], c) for r, c in corners], outward=(0, 1, 0), island="top", mirrored=True)
        for k, m in zip(below, below[1:]):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            mesh.add([place(under[r][c]) for r, c in corners], [under_uv(*under[r][c][:2]) for r, c in corners], outward=(0, -1, 0), island="under", mirrored=True)
    for eye in EYES:
        add_eye(model.far["body"], eye, False, upper, far=True)
    # the jaw as one wedge, which fills the cleft
    uvs = jaw_uv()
    for k, m in ((0, 2), (2, 4)):
        for i, j in ((0, 2), (2, 3)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            model.far["jaw"].add([place(JAW[c]) for c in corners], [uvs[c] for c in corners], inside=place(JAW.mean(axis=(0, 1))), island="jaw", mirrored=True)
    lips = [upper[0][3], upper[0][7], JAW[3][0], JAW[0][0]]
    model.far["jaw"].add([place(p) for p in lips], [uvs[0, 1], uvs[3, 1], uvs[3, 0], uvs[0, 0]], outward=(0, 1, 0), island="jaw", mirrored=True)
    for side in (-1, 1):
        add_fringe(model, side, far=True)
    add_caudal(model.far["caudal_fin"], far=True)


# ---------------------------------------------------------------------------------------------
# Colours. Painters get the place on the animal of every texel: d, x, y, the line across k and the ring i.

DEEP, DARK, BASE, PALE = (33, 28, 19), (52, 44, 28), (85, 72, 46), (111, 95, 62)
SEAM = (178, 156, 104)      # the pale margin of the fins
LATERAL = [(3.72, -0.52), (4.00, -0.86), (4.40, -1.06), (4.95, -1.08), (5.45, -0.88), (5.90, -0.46), (6.30, -0.14), (6.80, 0.0), (15.0, 0.0)]


def spots(d, x):
    """Dark round spots, a few large and many small, as if dabbed on: strength 0..1."""
    result = np.zeros(np.shape(d))
    ragged = 0.16 * (noise(d * 6, x * 6, 70) - 0.5)
    for cell, seed, chance, small, large, deep in ((0.62, 71, 0.60, 0.05, 0.15, 0.55), (1.55, 72, 0.62, 0.16, 0.30, 0.90)):
        a, b = d / cell, x / cell
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                ia, ib = np.floor(a) + da, np.floor(b) + db
                luck = [paintkit.cell_random(ia, ib, seed + 10 * i) for i in range(4)]
                away = np.hypot(a - ia - 0.15 - 0.7 * luck[0], b - ib - 0.15 - 0.7 * luck[1]) * cell + ragged
                radius = small + (large - small) * luck[2] ** 2
                result = np.maximum(result, deep * (luck[3] < chance) * step(radius + 0.07, radius - 0.05, away) * (0.55 + 0.45 * paintkit.cell_random(ia, ib, seed + 50)))
    return result


def ground(d, x):
    """Olive brown, nearly plain in a fish of this size: soft clouds and dark spots are what is left of the marbling of the young."""
    a, b = 0.8 * d + 0.6 * x, 0.8 * x - 0.6 * d     # askew, so that the grid of the noise does not follow the body
    warp = 0.5 * (noise(a * 1.3, b * 1.3, 11) - 0.5)
    cloud = 0.44 * noise(a * 0.55 + warp, b * 0.55, 12) + 0.34 * noise(a * 1.4, b * 1.4 + warp, 13) + 0.22 * noise(a * 3.4, b * 3.4, 14)
    colour = ramp(step(0.22, 0.78, cloud), [0.0, 0.35, 0.65, 1.0], [(60, 50, 32), (74, 62, 40), BASE, PALE])
    colour = mix(colour, (76, 76, 43), 0.24 * step(0.35, 0.80, noise(d * 0.36 + x * 0.27 + 5, x * 0.36 - d * 0.27, 15)))      # some parts greener
    colour = mix(colour, DEEP, 0.74 * spots(d, x))
    # a net of slightly darker skin between small paler islands
    colour = mix(colour, (118, 105, 68), 0.20 * step(0.58, 0.74, noise(a * 5.0, b * 5.0, 19)))
    return colour * (1 + 0.06 * (paintkit.cell_random(np.floor(d * DENSITY), np.floor(x * DENSITY), 17) - 0.5))[..., None]     # the fine grain of tiny scales


def line(d, x, points, half, soft=0.04):
    return step(half + soft, half, paintkit.polyline_distance(d, x, points)[0])


def paint_top(attrs):
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    colour = ground(d, x)
    # Form: the light from above flattens every slope, so it is painted. Brightest along the ridge, dark towards the edge.
    tail = step(15.0, 13.8, d)[..., None]
    colour *= np.interp(k, [0.0, 0.6, 0.95, 1.05, 2.0, 3.0, 4.0, 5.0, 6.0, 6.95, 7.05, 7.4, 8.0], [0.72, 0.80, 0.84, 0.92, 1.00, 1.08, 1.12, 1.06, 0.98, 0.90, 0.82, 0.78, 0.72])[..., None] * tail + 1 - tail
    trunk = step(4.2, 5.2, d)
    # the band of fin muscles is set off by a furrow
    furrow = np.minimum(np.abs(k - 1.0), np.abs(k - 7.0))
    colour = mix(colour, DEEP, 0.34 * trunk * step(14.0, 12.5, d) * step(0.16, 0.0, furrow))
    # the muscles on either side of the backbone, a hint of their segments
    segment = np.sin(2 * np.pi * (d + 0.42 * np.abs(x)) / 0.50)
    colour *= (1 + 0.030 * segment * trunk * step(14.4, 13.0, d))[..., None]
    colour = mix(colour, (64, 56, 36), 0.45 * step(3.9, 2.9, d))      # the head is darker and plainer
    # lateral line with its high arch
    away = paintkit.polyline_distance(d, x, LATERAL)[0]
    on = (d > 3.3) * step(15.0, 14.2, d)
    colour = mix(colour, DEEP, 0.46 * on * step(0.13, 0.03, away))
    colour = mix(colour, (124, 110, 72), 0.22 * on * step(0.05, 0.01, away))

    # Head: the plates of cheek and gill cover with a pale rim and a shadow behind them.
    side = step(0.7, 2.6, k) * step(8.0, 7.2, k)
    for edge, foot, light, dark in ((CHEEK, CHEEK_FOOT, 0.22, 0.42), (GILL, GILL_FOOT, 0.42, 0.72)):
        colour = mix(colour, (150, 130, 92), light * side * step(edge - 0.14, edge - 0.04, ring) * (ring <= edge))
        colour = mix(colour, (24, 18, 12), dark * side * (ring > edge + 0.02) * step(foot + (0.20 if edge == GILL else 0.10), foot, ring))
    # the skin that closes the gill cover shows as a pale seam along its lower half
    colour = mix(colour, (176, 160, 120), 0.78 * step(4.3, 5.4, k) * step(8.0, 7.6, k) * step(GILL - 0.13, GILL - 0.06, ring) * (ring <= GILL + 0.02))
    # the crease between the gill cover's upper and lower plate
    colour = mix(colour, DEEP, 0.40 * line(d, x, [(2.95, 0.62), (3.30, 0.85), (3.55, 0.92)], 0.02, 0.05))
    # dark skin between the eyes, a ridge between them
    colour = mix(colour, (120, 104, 72), 0.38 * line(d, x, [(0.75, -0.36), (1.30, -0.44), (2.30, -0.62)], 0.05, 0.09))
    for eye in EYES:
        colour = mix(colour, DEEP, 0.40 * step(0.75, 0.45, np.hypot(d - eye["centre"][0], x - eye["centre"][1])))
    for a, b in ((0.68, -0.28), (0.82, -0.44)):                     # nostrils
        colour = mix(colour, (140, 122, 90), 0.45 * step(0.13, 0.07, np.hypot(d - a, x - b)))
        colour = mix(colour, (18, 13, 9), 0.85 * (np.hypot(d - a, x - b) < 0.052))
    # The plate of the upper jaw: paler, with a dark groove behind it.
    front, rear = np.array([p for p, _ in MAXILLA]), np.array([p for _, p in MAXILLA])
    colour = mix(colour, (22, 16, 11), 0.62 * line(d, x, rear + (0.05, -0.05), 0.035, 0.05))
    colour = mix(colour, (22, 16, 11), 0.35 * line(d, x, [(1.50, 0.42), (1.47, 0.62), (1.38, 0.84)], 0.03, 0.05))
    colour = mix(colour, BASE, 0.55 * step(1.3, 1.6, d) * step(2.9, 2.3, d) * step(6.4, 7.2, k))     # the throat
    middle = (front + rear) / 2
    width = np.interp(d, middle[:, 0], np.linalg.norm(front - rear, axis=1) / 2)
    on_plate = step(1.02, 0.86, paintkit.polyline_distance(d, x, middle)[0] / width)
    colour = mix(colour, ramp((x - np.interp(d, middle[:, 0], middle[:, 1])) / 0.2, [-1, 0, 1], [(84, 72, 50), (104, 90, 64), (132, 114, 86)]), 0.85 * on_plate)
    # towards the tip of the snout the skin turns to the flesh colour of the lips
    colour = mix(colour, (120, 98, 74), 0.45 * step(0.6, 0.0, ring) * step(4.0, 2.5, k))
    # the flesh of the tail runs out into its fin
    colour = mix(colour, (72, 60, 41), 0.60 * step(13.9, 14.9, d))
    # fleshy base of the pectoral fin
    colour = mix(colour, DEEP, 0.35 * step(0.50, 0.25, np.hypot(d - 4.12, x - 0.40)))
    return colour


def paint_fringe(rays, d, x):
    """Brown membrane, duskier in the lobe, the rays paler, a pale seam."""
    m = paintkit.FinMap(d, x, rays)
    colour = mix(ground(d, x), ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(66, 56, 35), (92, 78, 48), (84, 70, 43), (66, 55, 35)]), 0.62)
    colour = mix(colour, DEEP, 0.34 * step(0.35, 0.85, m.along) * step(6.0, 7.4, d) * step(9.8, 8.4, d))
    ray = m.ray < np.minimum(0.030, 0.30 * m.gap)
    colour = mix(colour, (142, 122, 80), 0.32 * ray * step(0.05, 0.3, m.along))
    colour = mix(colour, DEEP, 0.24 * ~ray * step(0.95, 0.75, m.along))
    colour = mix(colour, SEAM, 0.80 * step(0.88, 0.94, m.along))
    colour *= (1 - 0.26 * step(0.14, 0.0, m.along))[..., None]
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_tail(d, x):
    """Dark brown, darkest before the hind edge, which has the pale seam of the other fins."""
    m = paintkit.FinMap(d, x, caudal_rays())
    colour = mix(ground(d, x), ramp(m.along, [0.0, 0.3, 0.72, 0.93, 1.0], [(72, 62, 39), (78, 67, 42), (62, 50, 33), (44, 34, 25), (44, 34, 25)]), 0.62)
    twig = (np.abs(m.across - 0.5) * m.gap < 0.024) & (m.along > 0.42)
    ray = m.ray < 0.030
    colour = mix(colour, (138, 116, 76), 0.32 * ray * step(0.08, 0.3, m.along) + 0.18 * (twig & ~ray))
    colour = mix(colour, DEEP, 0.22 * ~(ray | twig) * step(0.2, 0.5, m.along))
    colour = mix(colour, SEAM, 0.70 * step(0.955, 0.98, m.along))
    # the first and last ray are thick and pale outside
    colour = mix(colour, SEAM, 0.45 * step(0.035, 0.012, np.minimum(m.position, 1 - m.position)) * step(0.1, 0.4, m.along))
    return colour, m.inside & (m.along <= 1 - 0.012 * np.sin(np.pi * m.across))


def paint_under(attrs):
    """White, grey towards the edges, faint muscles; the head with mouth, cheek and gills."""
    d, x, y, k, ring = (attrs[..., i] for i in range(5))
    colour = np.broadcast_to(np.array((243, 242, 237), float), d.shape + (3,)).copy()
    colour = mix(colour, (216, 224, 230), 0.55 * step(0.40, 0.75, noise(d * 0.7, x * 0.8, 41)))
    segment = np.sin(2 * np.pi * (d - 0.55 * np.abs(x)) / 0.62)
    colour *= (1 + 0.022 * segment * step(4.8, 6.0, d))[..., None]
    rim = np.minimum(k, 8 - k)
    colour = mix(colour, (196, 193, 192), 0.60 * step(1.3, 0.2, rim + 0.5 * (noise(d * 1.2, x * 1.2, 42) - 0.5)))
    colour = mix(colour, (120, 108, 88), 0.55 * step(0.30, 0.0, rim))
    away = paintkit.polyline_distance(d, x, LATERAL)[0]
    colour = mix(colour, (190, 184, 184), 0.60 * (away < 0.06) * (d > 3.6) * (d < 14.3))
    # head: reddish cheek edge and gill cover, as the blood shines through, and the dark slit of the gills
    colour = mix(colour, (232, 200, 188), 0.35 * step(4.0, 3.2, d) * step(1.2, 2.2, d))
    colour = mix(colour, (206, 160, 148), 0.50 * line(d, x, [(2.05, -0.95), (2.60, -0.45), (2.80, 0.20), (2.55, 0.85), (2.10, 1.15)], 0.05, 0.16))
    colour = mix(colour, (122, 88, 80), 0.80 * line(d, x, [(3.45, -0.75), (3.80, -0.30), (3.92, 0.20), (3.72, 0.95), (3.20, 1.52), (2.85, 1.70)], 0.045, 0.07))
    colour = mix(colour, (164, 142, 134), 0.60 * line(d, x, [(0.34, -0.20), (0.70, 0.06), (1.10, 0.30), (1.46, 0.50), (1.42, 0.80)], 0.03, 0.07))    # upper jaw
    colour = mix(colour, (176, 164, 156), 0.50 * step(1.0, 0.4, ring))
    return mix(colour, (186, 180, 174), 0.85 * step(13.6, 15.0, d))


def paint_under_fin(side, d, x):
    """The fringe and the tail from below: pale at the base, grey towards the edge, with darker rays. Cut a little short, so that no pale rim shows from above."""
    m = paintkit.FinMap(d, x, fringe(side) if side else caudal_rays())
    colour = ramp(m.along, [0.0, 0.35, 1.0], [(206, 202, 197), (176, 168, 156), (134, 120, 97)])
    colour = mix(colour, (112, 100, 82), 0.32 * step(0.60, 0.40, noise(m.position * m.count * (0.45 if side else 0.9), m.along * 1.2, 45 + side)))
    return colour, m.inside & (m.along <= (0.90 if side else 0.96)) & (np.abs(m.position - 0.5) < (0.5 if side else 0.47))


def paint_eye(attrs):
    """A large black pupil, a thin ring of gold, and round it the knob of dark speckled skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [0.20, 0.30, 0.50, 0.74], [(120, 96, 60), (106, 87, 55), (86, 71, 45), (63, 53, 34)])
    colour = mix(colour, (52, 43, 28), 0.45 * (noise(a * 11, b * 11, 51) > 0.62) * (r > 0.30))
    colour = mix(colour, (150, 126, 84), 0.40 * step(0.12, 0.30, b) * step(0.46, 0.34, r) * (r > 0.24))
    colour *= (1 + 0.30 * step(0.0, -0.3, b) * step(0.27, 0.34, r))[..., None]     # the outer side of the knob is steep and gets little light
    colour = np.where((r < 0.262)[..., None], (40, 32, 20), colour)
    oval = np.hypot(a / 1.12, b)
    colour = np.where((oval < 0.215)[..., None], (170, 134, 72), colour)
    colour = np.where((oval < 0.158)[..., None], (12, 15, 28), colour)
    return np.where((np.maximum(np.abs(a + 0.055), np.abs(b - 0.065)) < 0.037)[..., None], (206, 220, 236), colour)


def paint_lip(attrs):
    """The lip of the eyed side dark, that of the blind side white; between them the mouth."""
    k, row = attrs[..., 0], attrs[..., 1]
    colour = ramp(row, [0.0, 0.8, 1.0, 1.25, 1.75, 2.0, 2.3, 3.0], [(120, 102, 76), (150, 126, 100), (148, 112, 98), (92, 50, 46), (92, 50, 46), (188, 150, 140), (216, 204, 194), (206, 198, 190)])
    outer = step(3.4, 2.7, k)       # beside the mouth there is skin
    return mix(colour, ramp(row, [0.0, 1.0, 2.0, 3.0], [(92, 77, 52), (92, 78, 56), (128, 114, 92), (190, 182, 172)]), outer)


def paint_jaw(attrs):
    """Dark skin above, white below, a pale fleshy lip along the cleft, the inside red."""
    i, k = attrs[..., 0], attrs[..., 1]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(k, [0.0, 0.35, 0.65, 1.0, 2.0, 2.4, 3.0, 4.0, 4.15, 5.0], [(156, 132, 106), (138, 116, 88), (100, 84, 58), (90, 75, 49), (66, 54, 36), (148, 138, 124), (212, 206, 198), (214, 200, 190), (120, 66, 60), (110, 58, 54)])
    colour = mix(colour, DEEP, 0.45 * (noise(xs / 3.4, ys / 3.4, 61) > 0.58) * step(0.6, 0.9, k) * step(2.2, 1.9, k))
    return mix(colour, PALE, 0.35 * step(0.60, 0.85, noise(xs / 3.0, ys / 3.0, 62)) * step(0.7, 0.9, k) * step(2.0, 1.8, k))


def paint_paired(name, p, q, fin):
    m = paintkit.FinMap(p, q, fin.rays)
    if name.endswith("left"):
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(226, 200, 188), (230, 220, 210), (238, 234, 226)])
        colour = mix(colour, (184, 164, 152), 0.50 * (m.ray < 0.036))
    else:
        ray = m.ray < 0.028
        colour = ramp(m.along, [0.0, 0.25, 0.8, 1.0], [(82, 70, 48), (62, 53, 37), (54, 47, 34), (92, 80, 56)])
        colour = mix(colour, (134, 118, 82), 0.24 * ray * step(0.10, 0.40, m.along))
        colour = mix(colour, DEEP, 0.12 * ~ray * step(0.2, 0.5, m.along))
        colour = mix(colour, SEAM, 0.45 * step(0.93, 0.98, m.along))
    return colour, m.inside & (m.along <= 1 - 0.04 * np.sin(np.pi * m.across))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d = (xs + 0.5 - LAYOUT["top"][0]) / DENSITY
    x = (ys + 0.5 - LAYOUT["top"][1]) / DENSITY + TOP_X
    fin_x = x - np.sign(x) * np.minimum(np.abs(shift(d, x)), np.abs(x))
    # Body first, its colours spread a little; the fins fill what is left beside it.
    for name, painter in (("top", paint_top), ("under", paint_under), ("jaw", paint_jaw), ("lip", paint_lip), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        # the two large parts are painted texel by texel, as a picture of one row, which saves most of the time
        colour[mask] = painter(attrs[mask][None])[0] if name in ("top", "under") else painter(attrs)[mask]
        alpha |= mask
    body = ~paintkit.grow(~paintkit.grow(alpha, 1), 1)
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    ud, ux = (xs + 0.5 - LAYOUT["under"][0]) / UNDER_DENSITY - 0.05, (ys + 0.5 - LAYOUT["under"][1]) / UNDER_DENSITY + UNDER_X
    sheets = {island: (paintkit.coverage([face for face in faces if face.island == island], WIDTH, HEIGHT) > 0) & ~body for island in ("fringe", "under_fringe")}
    layers = [("fringe", d, fin_x, (np.sign(x) == side) & (d < 14.2), lambda p, q, rays=fringe(side): paint_fringe(rays, p, q)) for side in (-1, 1)]
    layers.append(("fringe", d, x, d > 14.2, paint_tail))
    layers += [("under_fringe", ud, ux, (np.sign(ux) == side) & (ud < 14.2), lambda p, q, s=side: paint_under_fin(s, p, q)) for side in (-1, 1)]
    layers.append(("under_fringe", ud, ux, ud > 14.2, lambda p, q: paint_under_fin(0, p, q)))
    for island, p, q, where, painter in layers:
        place_for = sheets[island] & where
        fin_colour, inside = painter(p[place_for][None], q[place_for][None])
        colour[place_for], alpha[place_for] = np.where(inside[0][:, None], fin_colour[0], colour[place_for]), inside[0]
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

    # Lying on the bottom: the jaw opens a little with each breath, one stretch of the fringe after the other stirs, the pectoral lifts.
    idle = animkit.Clip(4.0, 40)
    breath = lambda phase, lag=0: max(0.0, animkit.sine(phase, 1, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (0, 5.0 * breath(phase), 0))
    idle.rotate("pectoral_right", lambda phase: (4.0 * breath(phase, 40), 0, 0))
    for number in (1, 2, 3):
        idle.rotate(f"dorsal_fin_{number}", lambda phase, l=60 * number: (0, 0, -4.0 * breath(phase, 60 + l)))
        idle.rotate(f"anal_fin_{number}", lambda phase, l=60 * number: (0, 0, 4.0 * breath(phase, 100 + l)))
    clips["idle"] = idle

    # Cruising: one slow, powerful wave a second, most of it in the tail.
    swim = animkit.Clip(2.0, 48)
    pitch_wave(swim, [("body", 2.6, 0), ("rear", 6.5, 60), ("tail", 10.5, 125), ("caudal_fin", 13.5, 190)], 2)
    flap(swim, 4.0, 2, 120, 55)
    swim.track("root", "position", lambda phase: (0, 0.90 + 0.18 * animkit.sine(phase, 2, 200), 0))
    swim.rotate("pectoral_right", lambda phase: (-0.5 + 2.5 * animkit.sine(phase, 2, 60), 0, 0))
    clips["swim"] = swim

    # Fleeing: four waves a second, nearly twice as wide.
    dart = animkit.Clip(0.25, 16)
    pitch_wave(dart, [("body", 4.5, 0), ("rear", 11.5, 60), ("tail", 16.5, 125), ("caudal_fin", 19.0, 190)], 1)
    flap(dart, 5.0, 1, 120, 55)
    dart.track("root", "position", lambda phase: (0, 1.60 + 0.30 * animkit.sine(phase, 1, 200), 0))
    dart.hold("pectoral_right", "rotation", (-2, 0, 0))
    dart.hold("pelvic_right", "rotation", (0, 10, 0))
    dart.hold("pelvic_left", "rotation", (0, 10, 0))
    clips["dart"] = dart

    # Out of the water it stays flat and slaps head and tail up, twice hard, then once weakly.
    flop = animkit.Clip(1.8, 45)

    def curl(phase):
        beat = max(0.0, np.sin(2 * np.pi * 3 * phase)) ** 0.8
        return beat * (1.0 if phase < 2 / 3 else 0.35)
    flop.rotate("body", lambda phase: (-11 * curl(phase), 0, 0))
    flop.track("root", "position", lambda phase: (0, 0.25 * curl(phase), 0))
    for bone, degrees in (("rear", 17), ("tail", 15), ("caudal_fin", 14)):
        flop.rotate(bone, lambda phase, a=degrees: (a * curl(phase), 0, 0))
    for number in (1, 2, 3):
        for name, sign in (("dorsal_fin", -1), ("anal_fin", 1)):
            flop.rotate(f"{name}_{number}", lambda phase, s=sign: (0, 0, s * 6 * curl(phase)))
    flop.rotate("jaw", lambda phase: (0, 5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0))
    flop.rotate("pectoral_right", lambda phase: (10 * curl(phase), 0, 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (0, 24, 0))
    clips["gape"] = gape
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2.4, 1.2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
