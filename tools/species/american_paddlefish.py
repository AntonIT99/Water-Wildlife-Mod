"""American paddlefish (Polyodon spathula): model, texture and animations.

    python tools/species/american_paddlefish.py            writes the three asset files
    python tools/species/american_paddlefish.py --layout   writes a texture that shows the layout instead

A fish of 130 cm total length at real size: 16 units to the block, so 20.8 units from the tip of the paddle to
the tip of the upper lobe of the tail. Proportions are shares of that length, `d` behind the tip of the paddle
and `y` above the ground, measured on photographs of whole fish in side view, one of them of a fish that swims and
feeds. The paddle of that one is shorter than those of the others; the model stands between them.

The mouth opens as in feeding: the bone `jaw` drops and comes forward, the skin at its corners is stretched
out by the scale of the bone `cheeks`, behind which it lies folded in the head, and the long flaps of the gill
covers, `gill_left` and `gill_right`, spread.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "american_paddlefish"
WIDTH, HEIGHT = 512, 512
DENSITY = 40      # texels per unit: 832 along the fish
FIN_DENSITY = 32
EYE_DENSITY = 60
MOUTH_DENSITY = 14
LENGTH = 20.8
LIFT = 0.026      # the tips of the lower fins reach the ground, the belly lies higher


def z(d):
    return (d - 0.5) * LENGTH


# Outline of paddle, head, trunk and the flesh in the upper lobe of the tail: height of the middle of the back
# and of the belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.1195, 0.1140, 0.0120),
    (0.010, 0.1203, 0.1130, 0.0235),
    (0.026, 0.1208, 0.1118, 0.0302),
    (0.055, 0.1210, 0.1098, 0.0338),
    (0.090, 0.1208, 0.1078, 0.0334),
    (0.145, 0.1198, 0.1045, 0.0300),
    (0.215, 0.1185, 0.0990, 0.0245),
    (0.288, 0.1220, 0.0900, 0.0250),
    (0.306, 0.1255, 0.0660, 0.0310),
    (0.326, 0.1295, 0.0545, 0.0430),
    (0.354, 0.1350, 0.0410, 0.0525),
    (0.388, 0.1405, 0.0290, 0.0585),
    (0.422, 0.1450, 0.0205, 0.0620),
    (0.455, 0.1480, 0.0155, 0.0635),
    (0.500, 0.1500, 0.0120, 0.0635),
    (0.545, 0.1505, 0.0120, 0.0610),
    (0.590, 0.1500, 0.0145, 0.0570),
    (0.640, 0.1480, 0.0195, 0.0505),
    (0.695, 0.1430, 0.0295, 0.0415),
    (0.745, 0.1340, 0.0405, 0.0330),
    (0.800, 0.1205, 0.0510, 0.0245),
    (0.845, 0.1105, 0.0565, 0.0185),
    (0.885, 0.1080, 0.0610, 0.0140),
    (0.915, 0.1215, 0.0780, 0.0095),
    (0.945, 0.1420, 0.1100, 0.0062),
    (0.972, 0.1630, 0.1430, 0.0036),
    (0.993, 0.1810, 0.1740, 0.0012),
])
JOINTS = (0.590, 0.800, 0.885)  # body | rear | tail | tail fin
LIP, BELLY = 4, 8  # points of the ring: edge of the paddle, mouth line, widest place; middle of the belly
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. The paddle needs only every other point: the rest lie on them.
FLAT = [(0.0, 0.0), (0.50, 0.24), (1.00, 0.50), (1.00, 0.50), (1.00, 0.50), (0.50, 0.80), (0.0, 1.0)]
SHAPES = {
    0.000: FLAT,
    0.288: FLAT,
    0.306: [(0.36, 0.06), (0.66, 0.20), (0.88, 0.42), (1.00, 0.63), (0.95, 0.78), (0.72, 0.93), (0.38, 1.00)],
    0.422: [(0.35, 0.05), (0.66, 0.19), (0.89, 0.45), (1.00, 0.75), (0.93, 0.87), (0.70, 0.96), (0.36, 1.00)],
    0.500: [(0.39, 0.05), (0.73, 0.19), (0.94, 0.38), (1.00, 0.57), (0.93, 0.76), (0.70, 0.91), (0.36, 0.98)],
    0.695: [(0.38, 0.05), (0.72, 0.18), (0.94, 0.36), (1.00, 0.53), (0.91, 0.72), (0.66, 0.88), (0.34, 0.98)],
    0.850: [(0.42, 0.05), (0.76, 0.19), (0.96, 0.35), (1.00, 0.50), (0.92, 0.68), (0.68, 0.85), (0.34, 0.97)],
}
SHAPE_AT, SHAPE = np.array(list(SHAPES)), np.array(list(SHAPES.values()))
MOUTH_LINE = ([0.306, 0.326, 0.354, 0.388, 0.422], [0.0885, 0.0830, 0.0720, 0.0600, 0.0500])


def top(d):
    return OUTLINE("top", d) + LIFT


def bot(d):
    return OUTLINE("bot", d) + LIFT


def half_width(d):
    return OUTLINE("w", d)


def lip(d):
    return np.interp(d, *MOUTH_LINE) + LIFT


def section(d):
    """Half ring across the body, in units. In the tail fin every other point lies on its neighbour, as in the
    paddle, which saves the faces between them."""
    shape = [tuple(np.interp(d, SHAPE_AT, SHAPE[:, k, c]) for c in (0, 1)) for k in range(SHAPE.shape[1])]
    if MOUTH_LINE[0][0] <= d <= MOUTH_LINE[0][-1]:  # the points below the lip share what is left of the depth
        before, line = shape[LIP - 1][1], float((top(d) - lip(d)) / (top(d) - bot(d)))
        shape = [(fx, fy * line / before if k < LIP - 1 else line + (fy - before) * (1 - line) / (1 - before)) for k, (fx, fy) in enumerate(shape)]
    ring = np.array([(fx * half_width(d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])
    if d > JOINTS[2] - 0.001:
        ring[1], ring[3], ring[5], ring[7] = ring[0], ring[4], ring[4], ring[8]
    if d < 0.001:  # the end of the paddle is a round arc
        ring[:, 2] += np.interp(ring[:, 0], [0, ring[:, 0].max()], [0, 0.0035 * LENGTH])
    return ring


FRONT = (0.000, 0.010, 0.026, 0.055, 0.090, 0.145, 0.215, 0.288, 0.306, 0.326, 0.354, 0.388, 0.422, 0.455, 0.500, 0.545, 0.590)
BACK = (0.590, 0.640, 0.695, 0.745, 0.800, 0.845, 0.885, 0.915, 0.945, 0.972, 0.993)
SPLIT = len(FRONT)  # the skin is two pieces on the texture, so the ring between them is there twice
STATIONS = np.array(FRONT + BACK)
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = SPLIT, SPLIT + BACK.index(JOINTS[1]), SPLIT + BACK.index(JOINTS[2])
BASE, MOUTH, HINGE = (FRONT.index(d) for d in (0.288, 0.306, 0.422))  # rings: foot of the paddle, front of the mouth, joint of the jaw
RINGS = [section(d) for d in STATIONS]

EYE = dict(d=0.3135, y=0.1050 + LIFT, long=0.100, high=0.094)  # half axes in units
EYE_RIM = 1.40

LAYOUT = {"skin": (3, 3), "skin_back": (3, 200), "flap": (352, 200), "caudal": (412, 325), "dorsal": (3, 370), "anal": (106, 370),
          "pectoral": (3, 446), "pelvic": (188, 370), "palate": (270, 370), "floor": (270, 415), "throat": (310, 370), "cheek": (310, 415), "eye": (350, 370)}


# ---------------------------------------------------------------------------------------------
# Fins.

def smooth(points, count):
    """A curve through the points, evenly spread between them (Catmull and Rom)."""
    p = np.asarray(points, float)
    p = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for at in np.linspace(0, len(points) - 1, count):
        i = min(int(at), len(points) - 2)
        t, (a, b, c, d) = at - i, p[i:i + 4]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


def fan(pairs, columns, between=4, **more):
    """A fin from its main rays; `columns` names those at which the sheet has an edge."""
    count = (len(pairs) - 1) * between + 1
    rays = np.stack([smooth([pair[side] for pair in pairs], count) for side in (0, 1)], axis=1) * LENGTH
    return Fin(rays, [c * between for c in columns], **more)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    back = lambda d: (d, float(top(d)) - 0.001)
    belly = lambda d: (d, float(bot(d)) + 0.001)
    dorsal = [(back(0.672), (0.688, 0.1810)), (back(0.683), (0.708, 0.1965)), (back(0.696), (0.729, 0.2130)), (back(0.710), (0.750, 0.2260)), (back(0.725), (0.7655, 0.2310)),
              (back(0.742), (0.7690, 0.2140)), (back(0.760), (0.7740, 0.1920)), (back(0.778), (0.7850, 0.1730)), (back(0.795), (0.8060, 0.1540))]
    anal = [(belly(0.742), (0.752, 0.0540)), (belly(0.752), (0.770, 0.0330)), (belly(0.763), (0.790, 0.0140)), (belly(0.775), (0.808, 0.0010)), (belly(0.788), (0.823, -0.0020)),
            (belly(0.802), (0.829, 0.0160)), (belly(0.816), (0.834, 0.0370)), (belly(0.828), (0.841, 0.0560)), (belly(0.838), (0.848, 0.0740))]
    y = lambda at: at + LIFT
    caudal = [((0.866, y(0.0640)), (0.880, y(0.0480))), ((0.873, y(0.0660)), (0.902, y(0.0240))), ((0.880, y(0.0680)), (0.926, y(-0.0030))), ((0.887, y(0.0710)), (0.950, y(-0.0230))),
              ((0.893, y(0.0750)), (0.964, y(-0.0270))), ((0.899, y(0.0800)), (0.960, y(0.0020))), ((0.906, y(0.0860)), (0.950, y(0.0350))), ((0.914, y(0.0930)), (0.944, y(0.0640))),
              ((0.924, y(0.1020)), (0.950, y(0.0870))), ((0.938, y(0.1160)), (0.967, y(0.1100))), ((0.954, y(0.1330)), (0.983, y(0.1370))), ((0.970, y(0.1500)), (0.995, y(0.1640))),
              ((0.984, y(0.1670)), (1.0000, y(0.1850))), ((0.990, y(0.1760)), (0.9985, y(0.1900)))]
    # Paired fins: p runs outwards from the flank, q forwards. Broad, cut off almost straight.
    pectoral = [((0.0, 0.0), (0.030, -0.0060)), ((0.0, -0.004), (0.063, -0.0180)), ((0.0, -0.009), (0.085, -0.0330)), ((0.0, -0.014), (0.0920, -0.0470)),
                ((0.0, -0.020), (0.077, -0.0560)), ((0.0, -0.026), (0.056, -0.0620)), ((0.0, -0.032), (0.035, -0.0640)), ((0.0, -0.037), (0.016, -0.0640))]
    pelvic = [((0.0, 0.0), (0.018, -0.0090)), ((0.0, -0.006), (0.042, -0.0260)), ((0.0, -0.013), (0.060, -0.0450)), ((0.0, -0.021), (0.062, -0.0580)),
              ((0.0, -0.029), (0.045, -0.0660)), ((0.0, -0.037), (0.025, -0.0700)), ((0.0, -0.044), (0.009, -0.0660))]
    return {
        "dorsal": fan(dorsal, [0, 2, 4, 6, 8], embed=0.25),
        "anal": fan(anal, [0, 2, 4, 6, 8], embed=0.22),
        "caudal": fan(caudal, [0, 2, 4, 6, 7, 9, 11, 13], embed=0.12),
        "pectoral": fan(pectoral, [0, 2, 3, 5, 7], embed=0.30),
        "pelvic": fan(pelvic, [0, 2, 3, 6], embed=0.25),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def paired(d, x, y, droop, pitch):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = np.array([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = np.array([0, np.sin(np.radians(pitch)), -np.cos(np.radians(pitch))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    up = np.cross(ahead, out)
    return np.array([x * LENGTH, y * LENGTH, z(d)]), out, ahead, up * np.sign(up[1])


PECTORAL = paired(0.488, 0.0400, 0.0480, 27.0, 5.0)
PELVIC = paired(0.640, 0.0300, 0.0600, 36.0, -8.0)


# ---------------------------------------------------------------------------------------------
# Places on the skin.

def on_skin(d, k, lift=0.0):
    """The point of the right side at a length and a place round the ring, `lift` units above the skin."""
    i = int(np.clip(np.searchsorted(STATIONS, d, side="right") - 1, 0, len(STATIONS) - 2))
    i -= STATIONS[i + 1] == STATIONS[i]
    share = (d - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
    ring = RINGS[i] * (1 - share) + RINGS[i + 1] * share
    j = min(int(k), BELLY - 1)
    point = ring[j] * (1 - k + j) + ring[j + 1] * (k - j)
    along, across = RINGS[i + 1][j] - RINGS[i][j], ring[j + 1] - ring[j]
    normal = unit(np.cross(along, across))
    if normal[0] < 0 or (abs(normal[0]) < 0.05 and normal[1] * (0.5 - k / BELLY) < 0):
        normal = -normal
    return point + normal * lift, normal


# ---- the mouth

JAW_DOWN, JAW_SHIFT = 40.0, np.array([0, -0.014 * LENGTH, -0.022 * LENGTH])  # degrees and units when wide open
FOLD, SPREAD = 16.0, 1.38  # how far the scale of `cheeks` stretches them in height and breadth
SINK = 0.044 * LENGTH      # how far above the hinge they lie folded up, inside the head
FLARE = 13.0               # degrees by which the gill covers spread
PIVOT = RINGS[HINGE][LIP]
JAW_WIDE = 0.965           # the lower jaw closes just inside the upper one


def turned(point):
    """A point of the right side after the jaw has dropped."""
    a = np.radians(JAW_DOWN)
    y, ahead = point[1] - PIVOT[1], PIVOT[2] - point[2]
    return np.array([point[0], PIVOT[1] + y * np.cos(a) - ahead * np.sin(a), PIVOT[2] - ahead * np.cos(a) - y * np.sin(a)]) + JAW_SHIFT


def jaw_ring(i):
    """The lower part of a ring of the head, from the lip to the middle of the throat."""
    share = np.interp(i, [MOUTH, HINGE - 1, HINGE], [JAW_WIDE, JAW_WIDE, 1.0])
    return RINGS[i][LIP:] * (share, 1, 1)


def add_mouth(model, loft, corner):
    body, jaw, cheeks = (model.mesh(name) for name in ("body", "jaw", "cheeks"))
    centre_of = lambda i: (0, (float(lip(STATIONS[i])) + float(bot(STATIONS[i]))) / 2 * LENGTH)

    # The lower jaw outside: the skin of the head below the mouth line, and its blunt round tip.
    for i in range(MOUTH, HINGE):
        a, b = jaw_ring(i), jaw_ring(i + 1)
        for k in range(BELLY - LIP):
            at = [(0, k), (1, k), (1, k + 1), (0, k + 1)]
            for side in (1, -1):
                jaw.add([(a, b)[r][j] * (side, 1, 1) for r, j in at], [loft.flat[i + r][LIP + j] + corner for r, j in at], inside=(*centre_of(i), (a[0, 2] + b[0, 2]) / 2), island="skin",
                        attrs=[(*(a, b)[r][j], LIP + j, i + r, loft.girth[i + r][LIP + j]) for r, j in at], mirrored=side < 0)
    first = jaw_ring(MOUTH)
    tip = first * (0.52, 1, 1) + (0, 0, -0.0085 * LENGTH)
    tip[:, 1] = np.interp(tip[:, 1], [first[-1, 1], first[0, 1]], [first[-1, 1] + 0.0060 * LENGTH, first[0, 1] + 0.0008 * LENGTH])
    painted = [loft.flat[MOUTH][LIP + j] + corner for j in range(len(first))]
    for side in (1, -1):
        for j in range(len(first) - 1):
            jaw.add([p * (side, 1, 1) for p in (tip[j], first[j], first[j + 1], tip[j + 1])], [painted[j] - (6, 0), painted[j], painted[j + 1], painted[j + 1] - (6, 0)],
                    inside=(0, first[:, 1].mean(), first[0, 2] + 0.3), island="skin", mirrored=True)
        front = [tip[0] * (0, 1, 1), *tip]
        for names in ((0, 1, 2, 3), (0, 3, 4, 5)):
            jaw.add([front[j] * (side, 1, 1) for j in names], [painted[max(j - 1, 0)] - (8, 0) for j in names], outward=(0, 0, -1), island="skin", mirrored=True)
    # What follows the jaw out of the throat when it comes forward.
    last = jaw_ring(HINGE)
    hidden = last * (0.93, 1, 1) + (0, 0.012 * LENGTH, 0.034 * LENGTH)
    for side in (1, -1):
        for j in (0, 2):
            jaw.add([p * (side, 1, 1) for p in (last[j], hidden[j], hidden[j + 2], last[j + 2])],
                    [loft.flat[HINGE][LIP + j] + corner, loft.flat[HINGE][LIP + j] + corner + (20, 0), loft.flat[HINGE][LIP + j + 2] + corner + (20, 0), loft.flat[HINGE][LIP + j + 2] + corner],
                    inside=(*centre_of(HINGE), last[0, 2]), island="skin", mirrored=True)

    # Palate and floor: a shallow vault each, from the lips to the hinge.
    def vault(mesh, island, sign, rows):
        x0, y0 = LAYOUT[island]
        uv = lambda p: (x0 + 1 + p[0] * MOUTH_DENSITY, y0 + 1 + (p[2] - z(STATIONS[BASE])) * MOUTH_DENSITY)
        for side in (1, -1):
            for a, b in zip(rows, rows[1:]):
                for j in range(2):
                    corners = [a[j], b[j], b[j + 1], a[j + 1]]
                    mesh.add([p * (side, 1, 1) for p in corners], [uv(p) for p in corners], outward=(0, -sign, 0), island=island,
                             attrs=[(p[0] / LENGTH, p[2] / LENGTH + 0.5) for p in corners], mirrored=side < 0)

    def row(at, height):
        return [at, at * (0.62, 1, 1) + (0, 0.8 * height * LENGTH, 0), at * (0, 1, 1) + (0, height * LENGTH, 0)]
    roof = [RINGS[BASE][[4, 6, 8]]] + [row(RINGS[i][LIP], h) for i, h in zip(range(MOUTH, HINGE + 1), (0.005, 0.013, 0.024, 0.036, 0.042))]
    vault(body, "palate", 1, roof)
    ground = [row(tip[0], -0.001)] + [row(jaw_ring(i)[0], -h) for i, h in zip(range(MOUTH, HINGE + 1), (0.006, 0.014, 0.018, 0.020, 0.018))]
    ground.append([p * (0.95, 1, 1) + (0, 0.004 * LENGTH, 0.036 * LENGTH) for p in ground[-1]])
    vault(jaw, "floor", -1, ground)

    # The throat, a funnel with the arches of the gills and their long fine rakers.
    x0, y0 = LAYOUT["throat"]
    low = [None, PIVOT * (0.80, 1, 1) + (0, -0.0165 * LENGTH, 0.1), PIVOT * (0, 1, 1) + (0, -0.0265 * LENGTH, 0.1)]
    rim = [roof[-1][2], roof[-1][1], PIVOT, low[1], low[2]]
    middle = PIVOT * (0, 1, 1) + (0, 0, 0.045 * LENGTH)
    end = [middle + (p - PIVOT * (0, 1, 1)) * (0.62, 0.62, 0) for p in rim]
    uvs = lambda row_, j: (x0 + 1 + row_ * 18, y0 + 1 + j * 9)
    for side in (1, -1):
        for j in range(4):
            body.add([p * (side, 1, 1) for p in (rim[j], end[j], end[j + 1], rim[j + 1])], [uvs(r, c) for r, c in ((0, j), (1, j), (1, j + 1), (0, j + 1))],
                     outward=(middle - (rim[j] + rim[j + 1]) / 2) * (side, 1, 0), island="throat", attrs=[(r, c / 4) for r, c in ((0, j), (1, j), (1, j + 1), (0, j + 1))], mirrored=side < 0)
        for names in ((0, 1, 2), (0, 2, 3, 4)):
            body.add([end[j] * (side, 1, 1) for j in names], [uvs(1 + 0.55 * (end[2][0] - end[j][0]) / end[2][0], j) for j in names], outward=(0, 0, -1), island="throat",
                     attrs=[(1 + 0.55 * (end[2][0] - end[j][0]) / end[2][0], j / 4) for j in names], mirrored=side < 0)

    # The skin at the corners. Where it must be with the mouth open is known; folded up it is that, divided by the scale.
    def fold(point):
        return np.array([point[0] * 0.985 / SPREAD, PIVOT[1] + SINK + (point[1] - PIVOT[1]) / FOLD, point[2]])
    x0, y0 = LAYOUT["cheek"]
    rows = []  # from the upper lip to the lower one, bulging in between
    for i in range(MOUTH + 1, HINGE + 1):
        above, below = RINGS[i][LIP], turned(jaw_ring(i)[0]) - (0, 0.0025 * LENGTH, 0)  # tucked in behind the lower lip
        bulge = np.interp(i, [MOUTH + 1, HINGE - 1, HINGE], [0.0075, 0.0060, 0.0]) * LENGTH
        rows.append([above, (above + below) / 2 + (bulge, 0, 0.8 * bulge * (i == MOUTH + 1)), below])
    sheets = [[(rows[c][v], c, v / 2) for c, v in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))] for i in range(HINGE - MOUTH - 1) for j in (0, 1)]
    # behind the corner, between the throat and the jaw that has come forward
    for j in (0, 1):
        sheets.append([(RINGS[HINGE][LIP + j], 3 - j / 2, 0.5), (turned(jaw_ring(HINGE)[j]), 3 - j / 2, 1), (turned(jaw_ring(HINGE)[j + 1]), 2.5 - j / 2, 1), (RINGS[HINGE][LIP + j + 1], 2.5 - j / 2, 0.5)])
    for side in (1, -1):
        for index, corners in enumerate(sheets):
            cheeks.add([fold(p) * (side, 1, 1) for p, _, _ in corners], [(x0 + 1 + u * 9, y0 + 1 + v * 26) for _, u, v in corners], outward=(side, 0, 0), island="cheek",
                       attrs=[(u / 3, v) for _, u, v in corners], mirrored=side < 0 or index >= len(sheets) - 2)


# ---- the gill covers: columns of the flap with the places of its upper and lower edge round the ring, and how far it
# stands off the skin. In front it grows out of the head.
FLAP = [(0.4290, 1.50, 6.40, 0.01), (0.4550, 1.95, 6.45, 0.09), (0.5000, 2.80, 6.35, 0.13), (0.5450, 3.75, 6.05, 0.14), (0.5900, 4.75, 5.60, 0.14), (0.6070, 5.16, 5.32, 0.12)]


def flap_edges(d):
    at = [row[0] for row in FLAP]
    return np.interp(d, at, [row[1] for row in FLAP]), np.interp(d, at, [row[2] for row in FLAP])


def add_gill_covers(model):
    x0, y0 = LAYOUT["flap"]
    columns = []
    for d, upper, lower, lift in FLAP:
        # its edges run along those of the skin below it, so that the two never cut through each other
        ks = [upper, *np.clip(np.arange(2, 7), upper, lower), lower]
        columns.append([(on_skin(d, k, lift)[0], float(k)) for k in ks])
    flat = [[((d - FLAP[0][0]) * LENGTH * DENSITY, float(way(d, k) - way(d, 4.6)) * DENSITY) for _, k in column] for (d, *_), column in zip(FLAP, columns)]
    lowest = min(v for column in flat for _, v in column)
    for name, side in (("right", 1), ("left", -1)):
        mesh = model.mesh(f"gill_{name}")
        for i in range(len(columns) - 1):
            for j in range(6):
                at = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                points = [columns[a][b][0] for a, b in at]
                mesh.add([p * (side, 1, 1) for p in points], [(x0 + 1 + flat[a][b][0], y0 + 1 + flat[a][b][1] - lowest) for a, b in at],
                         inside=(0, 0.09 * LENGTH, points[0][2]), island="flap", attrs=[(*columns[a][b][0], columns[a][b][1], 0, b / 6) for a, b in at], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.5)[1], 0))
    meshes = [model.bone("body", "root", middle_of(BODY_PIVOT))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    for name in ("jaw", "cheeks"):
        model.bone(name, "body", (0, PIVOT[1], PIVOT[2]))
    for name, side in (("left", -1), ("right", 1)):
        model.bone(f"gill_{name}", "body", (side * 0.055 * LENGTH, 0.10 * LENGTH, z(FLAP[0][0])))
    model.bone("dorsal_fin_2", "rear", (0, float(top(0.735)) * LENGTH, z(0.735)))
    model.bone("anal_fin", "rear", (0, float(bot(0.79)) * LENGTH, z(0.79)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])
    parts = fins()

    loft = Loft(RINGS, DENSITY, anchor=LIP)
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[SPLIT:]).min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]
    joints = (0, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL)
    mesh_at = lambda i: meshes[sum(i >= first for first in joints[1:])]
    extra = []  # skin that is seen only from afar, where the mouth is part of it; it needs its paint too

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SPLIT - 1:
            continue
        if BASE <= i < HINGE and k >= LIP:
            if side > 0 and i == BASE:
                extra.append(Face(points, [uv + corner for uv in flat], "skin", attrs))
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        if BASE <= i < HINGE:
            inside = (0, float(lip(STATIONS[i + 1])) * LENGTH, inside[2])
        skin(mesh_at(i), points, flat, attrs, side, inside)
    ring, flat = loft.rings[0], loft.flat[0]  # the edge of the paddle
    for side in (1, -1):
        body.add([ring[j] * (side, 1, 1) for j in (0, 2, 4)], [flat[j] + corner + (0.6, 0) for j in (0, 2, 4)], outward=(0, 0, -1), island="skin", mirrored=True)
        body.add([ring[j] * (side, 1, 1) for j in (0, 4, 6, 8)], [flat[j] + corner + (0.6, 0) for j in (0, 4, 4, 4)], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:], meshes[1:]):
        chosen = [0, 2, 4, 6, 8]
        ring = loft.rings[index][chosen]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.40 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.93, 0.96, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=2)
        painted = loft.flat[index][chosen]
        sleeve.flat = [painted + (DENSITY * reach, 0), painted]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    add_mouth(model, loft, corner)
    add_gill_covers(model)
    eye_far = add_eyes(body)

    model.add_far(loft, corner, {"body": (0, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=LIP, eye=eye_far, without=("jaw", "cheeks", "gill_left", "gill_right"), tolerance=FAR_TOLERANCE)

    upright = ((0, 0, z(0)), (0, 0, 1), (0, 1, 0), FIN_DENSITY)
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), *upright, LAYOUT[name], name, (1, 0, 0))
        if bone in model.far:
            parts[name].add_to(model.far[bone], *upright, LAYOUT[name], name, (1, 0, 0), mirrored=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        origin, out, ahead, up = frame
        for side, more in (("right", {}), ("left", dict(mirror=True, mirrored=True))):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, out, ahead, FIN_DENSITY, LAYOUT[name], name, up, **more)
    return model, parts, extra


BODY_PIVOT = 0.36
FAR_TOLERANCE = 0.0075


def add_eyes(mesh):
    """Tiny eyes, slightly domed. Returns the four corners that stand for the right one from afar."""
    ks = np.linspace(0.5, LIP, 200)
    k = float(ks[np.argmin([abs(on_skin(EYE["d"], k)[0][1] - EYE["y"] * LENGTH) for k in ks])])
    spot, normal = on_skin(EYE["d"], k)
    along = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    up = up if up[1] > 0 else -up
    reach = np.array([EYE["long"], EYE["high"]]) * EYE_RIM
    centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, centre + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(6) * 60)
    outer, inner = [point(1.0, a, -0.015) for a in angles], [point(0.66, a, 0.060) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            mesh.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

step, mix, ramp, noise = paintkit.step, paintkit.mix, paintkit.ramp, paintkit.noise
# from the ridge of the back to the middle of the belly, by the points of the ring
ROUND = ([0.0, 1.0, 2.0, 3.0, 3.9, 4.7, 5.5, 6.3, 8.0],
         [(60, 68, 80), (65, 74, 86), (77, 87, 99), (97, 106, 117), (124, 131, 139), (160, 164, 168), (199, 201, 201), (224, 224, 221), (234, 233, 229)])
WHITE = (233, 231, 226)
DARK = (52, 59, 70)


def way(d, k):
    """How far round the body, in units, a place lies from the middle of the back."""
    at, table = STATIONS[UNIQUE], GIRTHS[UNIQUE]
    d, k = np.asarray(d, float), np.clip(k, 0, BELLY - 1e-6)
    i = np.clip(np.searchsorted(at, d, side="right") - 1, 0, len(at) - 2)
    u, j = np.clip((d - at[i]) / (at[i + 1] - at[i]), 0, 1), k.astype(int)
    row = lambda i: table[i, j] * (1 - k + j) + table[i, j + 1] * (k - j)
    return row(i) * (1 - u) + row(i + 1) * u


UNIQUE = np.unique(STATIONS, return_index=True)[1]
GIRTHS = np.array([np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))]) for ring in RINGS])


def specks(a, b, size, seed, chance):
    """Scattered small sense organs in the skin, a dark star each: one at most in each cell, 0 beside and 1 on them."""
    out = np.zeros(np.shape(a))
    ca, cb = np.floor(a / size), np.floor(b / size)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            x, y = ca + i, cb + j
            here = paintkit.cell_random(x, y, seed) < chance
            px, py = (x + 0.2 + 0.6 * paintkit.cell_random(x, y, seed + 1)) * size, (y + 0.2 + 0.6 * paintkit.cell_random(x, y, seed + 2)) * size
            radius = 0.0011 + 0.0009 * paintkit.cell_random(x, y, seed + 3)
            out = np.maximum(out, here * step(radius + 0.0006, radius - 0.0006, np.hypot(a - px, b - py)))
    return out


def cover_colour(d, k, y, a, b):
    """The gill cover: slate above and towards its tip, paler in front below, sprinkled with dark stars."""
    share = np.clip((d - 0.430) / 0.176, 0, 1)
    level = k - 1.35 * step(0.15, 0.95, share) + 0.5 * step(0.25, 0.0, share)
    colour = ramp(level + 0.5 * (noise(a * 0.9, b * 1.1, 7) - 0.5), [1.2, 2.6, 3.8, 4.8, 5.8, 6.8], [(70, 79, 91), (86, 95, 107), (114, 121, 130), (146, 150, 155), (186, 188, 189), (218, 217, 213)])
    colour = mix(colour, (74, 82, 94), 0.55 * step(0.72, 1.0, share))
    colour = mix(colour, (222, 219, 214), 0.90 * step(4.1, 5.6, k) * step(0.60, 0.0, share))  # runs into the white of the jaw
    star = specks(d, b / LENGTH, 0.0074, 23, 0.66) * step(6.0, 4.9, k) * step(1.6, 2.4, k)
    return mix(colour, (62, 69, 82), 0.62 * star)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    a, b = d * LENGTH, way(d, k)
    paddle = step(BASE + 1.0, BASE - 1.0, ring)
    trunk = step(HINGE, HINGE + 1.0, ring)

    # The trunk: smooth naked skin, the dark of the back running out over the flank in soft clouds.
    level = k * np.interp(d, [0.0, 0.70, 0.88, 1.0], [1.0, 1.0, 0.86, 0.52])
    level = level + (0.85 * (noise(a * 0.55, b * 1.0, 3) - 0.5) + 0.35 * (noise(a * 2.2, b * 1.3, 4) - 0.5)) * step(0.4, 2.2, k) * step(6.8, 5.0, k)
    colour = ramp(level, *ROUND)
    colour = mix(colour, (112, 106, 104), 0.13 * step(1.5, 3.0, k) * step(5.5, 4.0, k) * noise(a * 0.7, b * 0.7, 9))
    # the folds of the muscles, faint and slanting
    fold = np.abs(((d + 0.10 * np.abs(k - 3.6) / 4) * 52) % 1 - 0.5)
    colour *= (1 - 0.045 * step(0.13, 0.04, fold) * trunk * step(1.2, 2.2, k) * step(6.4, 5.4, k) * step(0.90, 0.86, d))[..., None]
    # the sense line, a fine pale thread high on the flank
    thread = np.abs(k - np.interp(d, [0.45, 0.60, 0.80, 0.90], [2.35, 2.6, 3.2, 3.9]))
    colour = mix(colour, (150, 157, 164), 0.20 * step(0.13, 0.05, thread) * step(0.45, 0.47, d) * step(0.90, 0.87, d))

    # The paddle: dark above with a rib down its middle, a pale thin edge; grey with a touch of flesh below.
    upper = ramp(np.abs(x), [0.0, 0.006, 0.020, 0.034], [(78, 86, 98), (62, 70, 83), (68, 77, 90), (84, 92, 104)])
    under = ramp(np.abs(x), [0.0, 0.008, 0.026, 0.034], [(188, 183, 181), (166, 163, 164), (146, 147, 152), (122, 127, 135)])
    flat = np.where((k > LIP)[..., None], under, upper)
    edge = np.interp(d, OUTLINE.at, OUTLINE.columns["w"]) - np.abs(x)
    flat = mix(flat, (146, 150, 156), 0.55 * step(0.0032, 0.0006, edge) + 0.25 * step(0.012, 0.0, d))
    net = specks(d, x + 0.4 * (k > LIP), 0.0066, 13, 0.60)
    flat = mix(flat, np.where((k > LIP)[..., None], (108, 111, 120), (45, 52, 64)), 0.52 * net)
    colour = mix(colour, flat, paddle)

    colour = paint_head(colour, x, y, d, k, ring, a, b)

    # Below the flap of the gill cover lies the same colour, which is what is seen from afar; the shadow of its edge.
    first, last = flap_edges(d)
    behind = (d > FLAP[0][0]) * (d < FLAP[-1][0])
    inside = behind * (k > first) * (k < last)
    colour = np.where((inside > 0)[..., None], cover_colour(d, k, y, a, b), colour)
    off = np.where(k < first, first - k, k - last)
    tail = np.hypot((d - FLAP[-1][0]) * 60, (k - 5.28))
    shade = np.maximum(behind * (inside == 0) * step(0.55, 0.05, off), (d >= FLAP[-1][0]) * step(0.7, 0.1, tail))
    colour = mix(colour, (46, 50, 60), 0.60 * shade * step(7.4, 6.6, k))

    colour *= (1 + 0.08 * (noise(a * 1.1, b * 1.2, 1) - 0.5) + 0.05 * (noise(a * 5, b * 5, 2) - 0.5) + 0.035 * (noise(a * 16, b * 16, 5) - 0.5))[..., None]
    # soft shadow at the foot of the dorsal fin
    return colour * (1 - 0.12 * step(0.9, 0.2, k) * step(0.672, 0.690, d) * step(0.80, 0.785, d))[..., None]


def paint_head(colour, x, y, d, k, ring, a, b):
    head = step(BASE + 0.2, BASE + 0.9, ring) * step(FLAP[1][0], FLAP[0][0], d)
    line = lip(d)
    upper = head * (k <= LIP + 0.001)
    # Cheek and roof: slate above, paler along the upper jaw, full of dark stars.
    cheek = ramp(k + 0.5 * (noise(a * 1.2, b * 1.2, 21) - 0.5), [0.0, 1.0, 2.0, 2.9, 3.6, 4.0], [(62, 70, 82), (67, 76, 88), (82, 91, 103), (112, 119, 128), (142, 146, 152), (158, 160, 163)])
    star = specks(d, b / LENGTH, 0.0072, 29, 0.66) * step(1.1, 1.8, k)
    cheek = mix(cheek, (58, 65, 78), 0.58 * star)
    colour = mix(colour, cheek, upper)
    # a crest of bone from the eye back to the shoulder, light above and shaded below
    crest = k - np.interp(d, [0.32, 0.36, 0.43], [2.1, 1.75, 1.5])
    colour *= (1 + upper * (0.10 * np.exp(-((crest + 0.18) / 0.15) ** 2) - 0.10 * np.exp(-((crest - 0.18) / 0.18) ** 2)))[..., None]
    # the bulge of the cheek muscle above the corner of the mouth
    bulge = np.hypot((d - 0.388) / 0.030, (y - 0.106) / 0.016)
    colour *= (1 + upper * (0.07 * step(1.0, 0.3, bulge) - 0.08 * np.exp(-((bulge - 1.12) / 0.16) ** 2)))[..., None]
    # upper lip: a pale hem over the dark slit
    above = (y - line) * upper
    colour = mix(colour, (196, 193, 190), 0.72 * upper * step(0.0072, 0.0046, above))
    colour = mix(colour, (52, 44, 50), 0.85 * upper * (above > 0.0006) * step(0.0030, 0.0020, above) * step(0.422, 0.404, d))

    # Lower jaw: white, faintly flushed, grey where it runs into the gill cover.
    lower = head * (k > LIP + 0.001)
    chin = ramp(k + 0.3 * (noise(a, b, 25) - 0.5), [4.0, 4.6, 5.4, 6.4, 8.0], [(222, 218, 213), (228, 225, 220), (218, 217, 213), (228, 227, 223), (236, 234, 230)])
    chin = mix(chin, (222, 200, 196), 0.24 * noise(a * 0.8, b * 0.8, 27))
    colour = mix(colour, chin, lower)
    # the fold that goes on behind the corner of the mouth, up round the cheek
    crease, _ = paintkit.polyline_distance(d, y, [(0.402, float(lip(0.402))), (0.418, float(lip(0.422)) - 0.001), (0.427, float(lip(0.422)) + 0.007), (0.428, float(lip(0.422)) + 0.020)])
    colour = mix(colour, (92, 92, 99), 0.55 * head * step(0.0026, 0.0010, crease))

    # The step where the gill cover begins.
    joint = np.abs(d - 0.4285)
    colour *= (1 - 0.16 * step(0.0045, 0.0008, joint) * step(1.8, 2.8, k) * step(7.2, 6.2, k))[..., None]
    # socket of the eye; before it two nostrils close to each other, behind it the small spiracle
    side = (k > 0.8) * (k < 3.9)
    socket = np.hypot((d - EYE["d"]) * LENGTH / EYE["long"], (y - EYE["y"]) * LENGTH / EYE["high"])
    colour = mix(colour, (150, 154, 160), 0.40 * side * step(2.6, 1.7, socket))
    holes = np.minimum(np.hypot((d - 0.3010) / 0.0024, (y - EYE["y"] - 0.0040) / 0.0026), np.hypot((d - 0.3065) / 0.0020, (y - EYE["y"] - 0.0085) / 0.0024))
    spiracle = np.hypot((d - 0.3480) / 0.0044, (y - 0.1465 + 0.2 * (d - 0.3480)) / 0.0019)
    colour = np.where((side * (np.minimum(holes, spiracle) < 1.0) > 0)[..., None], (30, 32, 40), colour)
    return colour


def paint_flap(attrs):
    x, y, d, k, _, across = (attrs[..., i] for i in range(6))
    d = d / LENGTH + 0.5
    a, b = d * LENGTH, way(d, k)
    colour = cover_colour(d, k, y / LENGTH, a, b)
    first, last = flap_edges(d)
    hem = np.minimum(k - first, last - k)
    colour = mix(colour, (70, 78, 90), 0.45 * step(0.55, 0.15, hem) * step(0.45, 0.50, d) * step(6.4, 5.8, k))  # a soft, darker hem
    colour *= (1 + 0.08 * np.exp(-((hem - 0.75) / 0.35) ** 2) * step(0.45, 0.50, d) - 0.16 * step(0.4345, 0.4308, d))[..., None]
    return colour * (1 + 0.07 * (noise(a * 1.1, b * 1.2, 1) - 0.5) + 0.05 * (noise(a * 5, b * 5, 2) - 0.5))[..., None]


def paint_palate(attrs):
    """Pale flesh, darker towards the throat; grey under the foot of the paddle."""
    x, d = attrs[..., 0], attrs[..., 1]
    colour = ramp(d, [0.288, 0.304, 0.316, 0.360, 0.422], [(168, 164, 164), (190, 182, 179), (206, 188, 183), (178, 150, 148), (120, 90, 92)])
    return colour * (1 - 0.10 * (np.abs((x * 150) % 1 - 0.5) < 0.14) * (d > 0.325))[..., None]


def paint_floor(attrs):
    x, d = attrs[..., 0], attrs[..., 1]
    colour = ramp(d, [0.297, 0.315, 0.360, 0.422], [(230, 222, 216), (216, 200, 194), (188, 160, 157), (126, 94, 96)])
    return mix(colour, (232, 226, 220), 0.6 * step(0.006, 0.002, np.interp(d, [0.306, 0.326, 0.354, 0.388, 0.422], [0.030, 0.0415, 0.0507, 0.0565, 0.062]) - np.abs(x)))


def paint_throat(attrs):
    """The arches of the gills: pale hoops one behind the other with the dark of the rakers between them."""
    deep = attrs[..., 0]
    colour = ramp(deep, [0.0, 1.0, 1.6], [(96, 70, 74), (58, 42, 48), (34, 26, 32)])
    return mix(colour, (190, 172, 168), (0.75 - 0.30 * deep) * (np.abs((deep * 3.2 + 0.35) % 1 - 0.5) < 0.20))


def paint_cheek(attrs):
    """Stretched skin between the jaws: grey at the upper lip, white at the lower one."""
    back, down = attrs[..., 0], attrs[..., 1]
    colour = ramp(down, [0.0, 0.10, 0.35, 0.75, 1.0], [(186, 184, 182), (138, 142, 149), (158, 160, 164), (200, 198, 195), (224, 220, 215)])
    return colour * (1 - 0.06 * (np.abs((back * 5 + 0.3 * down) % 1 - 0.5) < 0.15))[..., None]


def paint_eye(attrs):
    """A tiny silvery iris round a dark pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = ramp(b / EYE["high"], [-1, 0.0, 1.0], [(196, 198, 194), (170, 174, 174), (134, 140, 146)])
    colour = np.where((rim < 0.58)[..., None], (17, 18, 23), colour)
    colour = np.where((rim > 0.98)[..., None], (66, 73, 84), colour)
    colour = np.where((rim > 1.22)[..., None], (112, 119, 128), colour)
    return np.where((np.maximum(np.abs(a + 0.030), np.abs(b - 0.030)) < 0.0170)[..., None], (226, 230, 232), colour)


def paint_fin(name, m):
    """Slate skin over many fine rays, a little flesh coloured where it is thin."""
    ramps = {"dorsal": [(74, 82, 94), (92, 98, 109), (108, 109, 118)], "anal": [(150, 149, 152), (132, 130, 137), (112, 112, 121)], "caudal": [(92, 100, 112), (112, 114, 123), (118, 114, 121)],
             "pectoral": [(110, 116, 125), (104, 109, 119), (96, 101, 112)], "pelvic": [(152, 152, 155), (130, 131, 138), (112, 114, 123)]}
    along = np.clip(m.along, 0, 1)
    colour = ramp(along, [0.0, 0.45, 1.0], ramps[name])
    colour = mix(colour, (150, 118, 118), 0.22 * step(0.25, 0.85, along) * noise(m.position * 9, along * 3, 44))
    colour *= (1 + 0.10 * (noise(m.position * 24, along * 4, 41) - 0.5) + 0.05 * (noise(m.position * 90, along * 24, 42) - 0.5))[..., None]
    lines = 2 if name == "caudal" else 1
    beat = np.abs((m.across * lines) % 1 - 0.5) * m.gap / lines
    colour *= (1 - 0.10 * (beat < 0.028) * (m.gap / lines > 0.09) * step(0.04, 0.16, along))[..., None]
    colour = mix(colour, (168, 164, 167), 0.45 * step(0.88, 0.99, along))
    lead = {"dorsal": 0.10, "anal": 0.10, "caudal": 0.07, "pectoral": 0.16, "pelvic": 0.12}[name]  # the stiff leading edge
    colour = mix(colour, (148, 151, 157), 0.55 * step(lead, lead * 0.45, m.position) * (0.5 + 0.5 * along))
    colour *= (1 - 0.13 * step(0.20, 0.0, along))[..., None]
    return colour, m.inside & (m.along <= 1.0 - 0.014 * np.sin(np.pi * m.across))


def paint(model, parts, extra):
    faces = model.faces() + extra
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("flap", paint_flap), ("palate", paint_palate), ("floor", paint_floor), ("throat", paint_throat), ("cheek", paint_cheek), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs[mask][:, None])[:, 0], True
    # The front of the jaw shows what lies before the first ring of its skin.
    x0, y0 = JAW_FRONT
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    colour[y0 + 1:y0 + 62, x0 - 9:x0], alpha[y0 + 1:y0 + 62, x0 - 9:x0] = colour[y0 + 1:y0 + 62, x0 + 2][:, None], True
    for name in parts:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        at = attrs[mask][:, None]
        fin_colour, fin_alpha = paint_fin(name, paintkit.FinMap(at[..., 0], at[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[:, 0], fin_alpha[:, 0]
    return colour, alpha


def jaw_front():
    """Texel of the lip at the first ring of the mouth."""
    loft = Loft(RINGS, DENSITY, anchor=LIP)
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    return tuple(int(round(v)) for v in loft.flat[MOUTH][LIP] + corner)


JAW_FRONT = jaw_front()

# ---------------------------------------------------------------------------------------------
# Animations.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
SWING_AT = [0, 0.36, 0.59, 0.70, 0.80, 0.885, 1.0]


def undulate(clip, amplitude, wave, cycles=1):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return np.interp(d, *amplitude) * np.sin(2 * np.pi * (cycles * phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (0, heading(i, phase) - (heading(i - 1, phase) if i else 0), 0))
    # animated positions count X the other way round; the body turns about a point between its ends
    share = BODY_PIVOT / JOINTS[0]
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * (1 - share) + swing(JOINTS[0], phase) * share), 0.0, 0))


def animations():
    clips = {}

    # It never rests: slow strokes of the tail, the pectoral fins held out and trimming.
    idle = animkit.Clip(3.0, 30)
    undulate(idle, (SWING_AT, [0.005, 0.002, 0.007, 0.012, 0.018, 0.025, 0.038]), 1.15)
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (5 * animkit.sine(phase, 1, 70), 0, s * (3 + 8 * animkit.sine(phase, 1))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * (2 + 4 * animkit.sine(phase, 1, 120))))
        idle.rotate(f"gill_{side}", lambda phase, s=sign: (0, s * (1.5 + 1.5 * animkit.sine(phase, 1, 60)), 0))
    clips["idle"] = idle

    # Cruising for plankton: steady beats of the hind half, the paddle swaying a little.
    swim = animkit.Clip(0.9, 24)
    undulate(swim, (SWING_AT, [0.014, 0.005, 0.017, 0.030, 0.045, 0.060, 0.088]), 1.2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (4 + 1.5 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 4, 0))
    clips["swim"] = swim

    dart = animkit.Clip(0.28, 12)
    undulate(dart, (SWING_AT, [0.026, 0.009, 0.028, 0.047, 0.066, 0.084, 0.118]), 1.25)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 42, sign * 12))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 18, sign * 8))
    clips["dart"] = dart

    # On land it lies on its side, the lower fins pressed under it, and beats head and tail off the ground.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_DOWN + 0.70 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -16), ("tail", -15), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (1 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    # the lower fins lie flat on the ground beside the belly, the upper ones hang a little
    flop.hold("pectoral_left", "rotation", (0, 0, 60))
    flop.hold("pelvic_left", "rotation", (0, 0, 50))
    flop.rotate("pectoral_right", lambda phase: (0, 26, -44 + 12 * curl(phase)))
    flop.hold("pelvic_right", "rotation", (0, 15, -34))
    clips["flop"] = flop

    # Feeding, played on top of the others: it swims with the mouth wide open and strains the water through its gills.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (JAW_DOWN, 0, 0))
    gape.hold("jaw", "position", tuple(JAW_SHIFT))
    gape.hold("cheeks", "scale", (SPREAD, FOLD, 1))
    gape.hold("cheeks", "position", (0, -SINK * FOLD, 0))
    for side, sign in (("right", 1), ("left", -1)):
        gape.hold(f"gill_{side}", "rotation", (0, sign * FLARE, 0))
    clips["gape"] = gape
    return clips


FLOP_DOWN = -0.60


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    paddlefish, fin_parts, far_skin = build()
    print(f"{len(paddlefish.faces())} faces, {paddlefish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in paddlefish.faces()}):
            corners = np.concatenate([face.uvs for face in paddlefish.faces() if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1), sum(face.island == part for face in paddlefish.faces()))
    else:
        check_layout(paddlefish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", paddlefish.json(bounds=(2.5, 1.5, 0.25)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(paddlefish) if args.layout else paint(paddlefish, fin_parts, far_skin)))
