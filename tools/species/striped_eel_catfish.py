"""Striped eel catfish (Plotosus lineatus): model, texture and animations.

    python tools/species/striped_eel_catfish.py            writes the three asset files
    python tools/species/striped_eel_catfish.py --layout   writes a texture that shows the layout instead

A fish of 25 cm total length at real size: 16 units to the block, so 4 units from the snout to the tip of the
tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. The outline is
measured on a living fish photographed exactly from the side, the head and the stripes on fish in their shoals.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "striped_eel_catfish"
WIDTH, HEIGHT = 512, 192
DENSITY = 104       # texels per unit: a texel is about 0.6 mm of fish
EYE_DENSITY = 150
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the flesh behind the gill cover, without the fins: height of back and belly, half width. Deepest under
# the first dorsal fin, then it tapers evenly into a thin point, as in an eel.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.80, 0.758, 0.205, 0.262),
    (1.12, 0.772, 0.200, 0.248),
    (1.55, 0.750, 0.216, 0.204),
    (2.02, 0.708, 0.247, 0.156),
    (2.55, 0.646, 0.288, 0.108),
    (3.00, 0.582, 0.326, 0.072),
    (3.45, 0.512, 0.368, 0.040),
    (3.88, 0.440, 0.424, 0.0),
])
CHAIN = ("body", "rear", "tail", "caudal_fin")
JOINTS = (1.55, 2.55, 3.45)
BENDS = (18, 28, 30)            # degrees each of these joints may turn
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back.
FRONT_SHAPE = np.array([(0.48, 0.045), (0.86, 0.225), (1.00, 0.530), (0.84, 0.810), (0.44, 0.962)])
REAR_SHAPE = np.array([(0.52, 0.070), (0.88, 0.265), (1.00, 0.530), (0.80, 0.800), (0.40, 0.955)])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 3         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Broad and flattened, with a blunt, rounded
# snout and a wide mouth low at its front. Between points 2 and 3 lies the side that carries the eye. Rings 0 and 1
# are the upper jaw.
HEAD = [
    [(0.028, 0.000, 0.552), (0.034, 0.078, 0.543), (0.056, 0.130, 0.505), (0.078, 0.148, 0.418),
     (0.060, 0.100, 0.415), (0.045, 0.050, 0.414), (0.040, 0.000, 0.414)],
    [(0.105, 0.000, 0.610), (0.108, 0.094, 0.598), (0.122, 0.162, 0.544), (0.140, 0.186, 0.404),
     (0.135, 0.120, 0.402), (0.130, 0.060, 0.401), (0.130, 0.000, 0.401)],
    # corner of the mouth: the last points are the lower jaw
    [(0.200, 0.000, 0.650), (0.200, 0.106, 0.636), (0.202, 0.183, 0.573), (0.210, 0.212, 0.392),
     (0.210, 0.194, 0.336), (0.210, 0.110, 0.292), (0.210, 0.000, 0.282)],
    # front and rear edge of the eye
    [(0.285, 0.000, 0.678), (0.285, 0.112, 0.663), (0.285, 0.195, 0.598), (0.285, 0.226, 0.415),
     (0.285, 0.208, 0.312), (0.285, 0.118, 0.262), (0.285, 0.000, 0.250)],
    [(0.480, 0.000, 0.718), (0.480, 0.120, 0.702), (0.480, 0.214, 0.632), (0.480, 0.247, 0.440),
     (0.470, 0.224, 0.292), (0.450, 0.125, 0.233), (0.440, 0.000, 0.222)],
    # rear edge of the gill cover, swept forward to the throat
    [(0.780, 0.000, 0.757), (0.785, 0.127, 0.737), (0.805, 0.231, 0.648), (0.820, 0.272, 0.450),
     (0.770, 0.242, 0.286), (0.680, 0.130, 0.216), (0.620, 0.000, 0.207)],
]
STEP = (0.0, 0.0, 0.014, 0.022, 0.020, 0.008, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.06, 0.14, 0.21], [0.418, 0.404, 0.392])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0.005, -0.004, 0)], axis=1)
    return [
        *head,
        shoulder,
        section([1.14, 1.14, 1.15, 1.15, 1.13, 1.09, 1.06], FRONT_SHAPE),
        section(JOINTS[0], (FRONT_SHAPE + REAR_SHAPE) / 2),
        section(2.02, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(3.00, REAR_SHAPE),
        section(JOINTS[2], REAR_SHAPE),
        section(3.88, REAR_SHAPE),
    ]


MOUTH_RING, GILL_RING = 2, 5
STRETCHES = {"body": (0, 8), "rear": (8, 10), "tail": (10, 12), "caudal_fin": (12, 13)}
EYE = dict(d=0.375, y=0.543, radius=0.055)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "upper": (2, 116), "lower": (2, 154), "caudal": (210, 116), "dorsal": (416, 2), "pectoral": (416, 64), "pelvic": (456, 126),
          "jaw": (284, 116), "eye": (284, 170), "barbel": (340, 116), "mouth": (320, 170), "gills": (328, 170), "lip": (320, 180)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def curve_through(points, count):
    """A smooth curve through points of any dimension, sampled at `count` even shares of its parameter."""
    line = np.array(points, float)
    ends = np.vstack([2 * line[0] - line[1], line, 2 * line[-1] - line[-2]])
    result = []
    for u in np.linspace(0, len(line) - 1, count):
        i = min(int(u), len(line) - 2)
        t = u - i
        a, b, c, e = ends[i:i + 4]
        result.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3))
    return np.array(result)


# The one low fin round the tail, as pairs of the foot and the tip of a ray: along the back, round the pointed end
# and forward along the underside to its front behind the pelvic fins.
SEAM_FIN = [
    (1.62, top(1.62), 1.70, 0.800), (1.76, top(1.76), 1.88, 0.868), (2.02, top(2.02), 2.17, 0.880), (2.40, top(2.40), 2.57, 0.838),
    (2.80, top(2.80), 2.98, 0.772), (3.20, top(3.20), 3.38, 0.692), (3.55, top(3.55), 3.71, 0.608), (3.78, top(3.78), 3.91, 0.520),
    (3.88, 0.432, 4.00, 0.428), (3.78, bot(3.78), 3.90, 0.342), (3.55, bot(3.55), 3.70, 0.258), (3.20, bot(3.20), 3.36, 0.196),
    (2.80, bot(2.80), 2.95, 0.152), (2.40, bot(2.40), 2.53, 0.122), (2.08, bot(2.08), 2.18, 0.108), (1.86, bot(1.86), 1.93, 0.112),
    (1.74, bot(1.74), 1.77, 0.150)]
SEAM_RAYS = curve_through(SEAM_FIN, 97).reshape(-1, 2, 2)


def strip(points, columns, base, up, embed, pad=0.015):
    """Upright strips that hold the part of the fin above or below the flesh: at every column the height in the body and
    the height just outside the fin. The body bends about upright axes, so a fin cut exactly at a joint keeps touching there."""
    sign = 1 if up else -1
    fine = np.linspace(columns[0], columns[-1], 500)
    order = points[np.argsort(points[:, 0])]
    reach = np.interp(fine, order[:, 0], order[:, 1] * sign, left=-9) + pad
    outer = np.interp(columns, fine, reach)
    outer = np.maximum(outer, np.array([base(c) for c in columns]) * sign - 0.01)
    for _ in range(24):  # lift the straight edges until the rounded outline lies inside them
        over = reach - np.interp(fine, columns, outer)
        for i in range(len(columns) - 1):
            more = over[(fine >= columns[i]) & (fine <= columns[i + 1])].max()
            if more > 1e-6:
                outer[i:i + 2] += 0.6 * more
    inner = np.array([float(base(c)) for c in columns]) - sign * embed
    return inner, outer * sign


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the first dorsal fin that plane is (d, y)."""
    # First dorsal: a strong spine and four soft rays on a short base, high and narrow, leaning back.
    bases = np.linspace(1.00, 1.24, 6)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(1.190, 1.105), (1.255, 1.180), (1.350, 1.205), (1.445, 1.175), (1.505, 1.095), (1.500, 0.980), (1.440, 0.870)], 6))]
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.400, 0.105), (0.470, 0.090), (0.505, 0.030), (0.490, -0.055), (0.430, -0.130), (0.340, -0.170), (0.235, -0.160)], 8)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.050, -0.055, 8), tips)]
    tips = along_contour([(0.180, 0.095), (0.250, 0.100), (0.300, 0.055), (0.310, -0.010), (0.285, -0.075), (0.230, -0.110), (0.165, -0.105)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.036, -0.036, 6), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 1, 3, 5], pad=0.014, embed=0.06),
        "pectoral": Fin(pectoral, [0, 2, 5, 7], pad=0.014, embed=0.08),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.012, embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are held out like
# wings, low on the body, the leading edge a little higher.
PECTORAL_ORIGIN = np.array([0.215, 0.315, z(0.870)])
PECTORAL_ALONG = unit([0.62, -0.26, 0.74])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 0.75, -0.50]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.085, 0.245, z(1.480)])
PELVIC_ALONG = unit([0.44, -0.46, 0.72])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, 0.65, -0.45]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. Its tip lies behind that of the snout.
JAW = [(0.060, 0.098, 0.413, 0.366), (0.140, 0.176, 0.403, 0.322), (0.230, 0.208, 0.390, 0.288)]

# Barbels of the right side, as points (d, x, y) from root to tip, and their width there: one at the nostril, one at
# the corner of the mouth, two under the chin. The width is more than the real one, or they would vanish.
BARBELS = {
    "nasal": ([(0.055, 0.112, 0.520), (0.012, 0.185, 0.632), (0.040, 0.275, 0.730)], (0.034, 0.028, 0.014)),
    "maxillary": ([(0.125, 0.182, 0.425), (0.170, 0.300, 0.345), (0.310, 0.375, 0.225)], (0.040, 0.032, 0.014)),
    "chin_outer": ([(0.165, 0.150, 0.330), (0.180, 0.205, 0.205), (0.280, 0.235, 0.085)], (0.036, 0.029, 0.014)),
    "chin_inner": ([(0.135, 0.065, 0.330), (0.140, 0.085, 0.195), (0.215, 0.100, 0.075)], (0.036, 0.029, 0.014)),
}
BARBEL_ROW = {name: 9 * i for i, name in enumerate(BARBELS)}  # height of each one's strip on the texture


def add_barbel(mesh, name, side, crossed=True, stations=None, wide=1.0, mirrored=False):
    """The two crossed strips of one barbel, or a single one that lies aslant."""
    points, widths = BARBELS[name]
    points = np.array([(x, y, z(d)) for d, x, y in points])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    stations = range(len(points)) if stations is None else stations
    flip, x, y = np.array([side, 1, 1]), LAYOUT["barbel"][0], LAYOUT["barbel"][1] + BARBEL_ROW[name] + 4
    course = np.gradient(points, axis=0)
    for index in range(2 if crossed else 1):
        rows = []
        for i in stations:
            ahead = unit(course[i])
            level = unit(np.cross(ahead, (0.3, 0, 1)))
            upright = np.cross(level, ahead)
            # both strips aslant catch the same light, so that no stripes show along the barbel
            across = unit(level + upright * (1, -1)[index])
            rows.append([((points[i] + w * wide * across) * flip, (x + arc[i] * DENSITY, y + 2 * np.sign(w)), (arc[i] / arc[-1], np.sign(w), list(BARBELS).index(name)))
                         for w in (-widths[i] / 2, widths[i] / 2)])
        for (a, b), (c, e) in zip(rows, rows[1:]):
            quad = [a, c, e, b]
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0.3 * side, 1, -0.2), island="barbel", attrs=[k for _, _, k in quad],
                     mirrored=mirrored or side < 0 or index > 0)


# The pieces of the fin round the tail sway about common heights, so that they stay one fin.
UPPER_AXIS, LOWER_AXIS = 0.62, 0.32
UPPER_PIECES = ("dorsal_fin_2", "dorsal_fin_3")     # on rear, tail
LOWER_PIECES = ("anal_fin", "anal_fin_2")
LAP = 0.025     # how far a piece reaches under the one before it


def add_seam_fin(model):
    tips = SEAM_RAYS[:, 1]
    last = int(np.argmax(tips[:, 0]))
    joints = [JOINTS[0] - 0.01, *JOINTS[1:]]
    edges = []
    for island, pieces, columns, points, base, up in (
            ("upper", UPPER_PIECES, [1.61, 1.90, 2.55, 3.45], tips[:last + 1], top, True),
            ("lower", LOWER_PIECES, [1.72, 1.92, 2.55, 3.45], tips[last:], bot, False)):
        inner, outer = strip(points, columns, base, up, 0.045)
        x, y = LAYOUT[island]
        # The strip lies level on the texture, though the edge of the body slopes: that saves half of the room.
        crest = max(abs(outer - inner))

        def corner(d, share):
            low, high = (np.interp(d, columns, side) for side in (inner, outer))
            foot = y + (crest * DENSITY + 1 if up else 1)
            v = foot - share * (high - low) * DENSITY
            height = low + share * (high - low)
            return (0.0, height, z(d)), (x + 4 + (d - columns[0]) * DENSITY, v), (d, height)
        for i in range(len(columns) - 1):
            piece = next(p for p, (a, b) in enumerate(zip(joints, joints[1:])) if a <= columns[i] < b)
            start = columns[i] - (LAP if i > 0 and columns[i] in JOINTS else 0.0)
            quad = [corner(start, 0), corner(columns[i + 1], 0), corner(columns[i + 1], 1), corner(start, 1)]
            model.mesh(pieces[piece]).add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(-1, 0, 0), island=island, attrs=[a for _, _, a in quad])
        edges.append(outer[-1])
    # The end of the fin is one sheet from its upper to its lower edge: the flesh lies in the middle of it.
    columns = [JOINTS[2] - LAP, 3.74, 3.92, 4.0]
    high, low = [edges[0] + 0.006, 0.612, 0.530, 0.440], [edges[1] - 0.006, 0.250, 0.330, 0.416]
    x, y = LAYOUT["caudal"]
    for i in range(3):
        quad = [(columns[i], low[i]), (columns[i + 1], low[i + 1]), (columns[i + 1], high[i + 1]), (columns[i], high[i])]
        model.mesh("caudal_fin").add([(0, h, z(d)) for d, h in quad], [(x + 1 + (d - columns[0]) * DENSITY, y + 1 + (max(high) - h) * DENSITY) for d, h in quad],
                                     outward=(-1, 0, 0), island="caudal", attrs=quad)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.48, 0))
    body = model.bone("body", "root", (0, 0.48, z(BODY_PIVOT)))
    for name, parent, joint in zip(CHAIN[1:], CHAIN, JOINTS):
        model.bone(name, parent, middle(joint))
    jaw = model.bone("jaw", "body", (0, 0.385, z(0.225)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.0)) - 0.01, z(1.01)))
    for name, parent, start in zip(UPPER_PIECES, CHAIN[1:], JOINTS):
        model.bone(name, parent, (0, UPPER_AXIS, z(start)))
    for name, parent, start in zip(LOWER_PIECES, CHAIN[1:], JOINTS):
        model.bone(name, parent, (0, LOWER_AXIS, z(start)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "body", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)
    for bone, barbel in (("barbel", "maxillary"), ("nasal_barbel", "nasal")):
        d, x, y = BARBELS[barbel][0][0]
        model.bone(f"{bone}_left", "body", (-x, y, z(d)))
        model.bone(f"{bone}_right", "body", (x, y, z(d)))
    model.bone("chin_barbels", "jaw", (0, 0.335, z(0.15)))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        # The painter also gets the height on the unrolled skin, on which the stripes keep their width.
        attrs = [(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)]
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = next(model.mesh(name) for name, (first, last) in STRETCHES.items() if first <= i < last)
        if i < MOUTH_RING and k >= LIP:  # underside of the snout in front of the lower jaw, then the palate
            mesh.add(points, patch("lip" if i == 0 else "mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if k >= 1:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges a little, with its foremost point halfway up.
    tip = {j: (loft.rings[0][j], loft.flat[0][min(j, LIP)]) for j in range(POINTS)}
    for name, j, (d, x, y) in (("n0", 0, (0.0, 0.0, 0.475)), ("n1", 1, (0.008, 0.080, 0.472))):
        tip[name] = np.array([x, y, z(d)]), (loft.flat[0][j] + loft.flat[0][LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, "n1", "n0"), (1, 2, 3, "n1"), ("n0", "n1", 5, 6), ("n1", 3, 4, 5)):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # The gap grows with the distance from the middle, so every point reaches forward by its own share of that.
    for name, bend in zip(CHAIN[1:], np.radians(BENDS)):
        ring = loft.rings[STRETCHES[name][0]]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 * ring[:, 0].max() + 1.2 * np.sin(bend) * ring[:, 0]
        narrow = (1 - 1.2 * np.sin(bend) ** 2) / np.cos(bend) - 0.015
        sleeve = Loft([(ring - centre) * (narrow, 0.965, 1) + centre - reach[:, None] * (0, 0, 1), ring], DENSITY, anchor=WIDEST)
        # It shows exactly the skin that lies over it, or a line would appear where the joint opens.
        sleeve.flat[0] = sleeve.flat[1] - reach[:, None] * (DENSITY, 0)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(model.mesh(name), points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw: a shallow trough of its own, so that the mouth can move; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.030 if d < 0.1 else 0.0
        return [(0, lip + 0.006, z(d)), (w, lip - 0.001, z(d + sweep)), (0.88 * w, chin + 0.36 * depth, z(d + sweep)), (0.48 * w, chin + 0.05 * depth, z(d + 0.4 * sweep)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            if i == 0:
                jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 2, 4)], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0], 0) + chin_corner + (4, 0) for j in (0, 1, 2, 4)],
                outward=(0, 0, -1), island="jaw", mirrored=True)

    # Barbels.
    for name, side in (("right", 1), ("left", -1)):
        add_barbel(model.mesh(f"barbel_{name}"), "maxillary", side)
        add_barbel(model.mesh(f"nasal_barbel_{name}"), "nasal", side)
        add_barbel(model.mesh("chin_barbels"), "chin_outer", side)
        add_barbel(model.mesh("chin_barbels"), "chin_inner", side)

    # Eyes: a low six-sided dome high on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 3), (3, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.006) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.018) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    add_seam_fin(model)
    parts["dorsal"].add_to(model.mesh("dorsal_fin_1"), (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["dorsal"], "dorsal", outward=(-1, 0, 0))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.3, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, STRETCHES, mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.0075)
    # From afar one strip is enough for a barbel, a little wider, and the inner pair under the chin merges with the outer one.
    model.far["chin_barbels"] = Mesh()
    for name, side in (("right", 1), ("left", -1)):
        for bone, barbel in (("barbel", "maxillary"), ("nasal_barbel", "nasal")):
            far = model.far[f"{bone}_{name}"] = Mesh()
            add_barbel(far, barbel, side, crossed=False, stations=(0, 2), wide=1.5, mirrored=True)
        add_barbel(model.far["chin_barbels"], "chin_outer", side, crossed=False, stations=(0, 2), wide=1.5, mirrored=True)
    return model, parts, loft


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

UPPER_STRIPE, LOWER_STRIPE = (246, 236, 172), (255, 250, 226)
FIN_EDGE = (20, 16, 16)
# Dark chocolate brown, nearly black on the back; `k` counts the points of a ring from the back to the belly.
SIDES = [0.0, 1.0, 2.0, 3.0, 3.6, 4.1, 4.6, 6.0]
FRONT_COLOURS = [(48, 38, 34), (50, 39, 35), (62, 47, 41), (72, 54, 47), (96, 76, 68), (176, 164, 154), (226, 219, 208), (236, 230, 220)]
REAR_COLOURS = [(46, 37, 34), (48, 38, 35), (58, 44, 39), (66, 50, 44), (82, 65, 57), (116, 98, 88), (138, 122, 110), (140, 124, 112)]


def stripe(loft, places, along, q, width):
    """How much a texel belongs to a stripe that runs through the given places: pairs of a ring and a point of it, which may
    lie between two. It is laid out on the unrolled skin, so it runs on across every edge of the mesh and every joint."""
    line = []
    for at, k in places:
        i, j = min(int(at), len(loft.flat) - 2), np.arange(POINTS)
        (u0, v0), (u1, v1) = ([np.interp(k, j, loft.flat[n][:, c]) for c in (0, 1)] for n in (i, i + 1))
        line.append((u0 + (at - i) * (u1 - u0), v0 + (at - i) * (v1 - v0)))
    u, v = np.array(line).T
    middle = np.interp(along * DENSITY, u, v) / DENSITY
    # The edges waver a little, as in life; hard enough to stay crisp.
    waver = 0.007 * (noise(along * 7, 2 * np.sign(q + middle), 31) - 0.5)
    return step(0.004, -0.004, np.abs(-q - middle) + waver - width / 2)


def paint_skin(attrs, loft):
    x, y, along, k, ring, t, q = (attrs[..., i] for i in range(7))
    d = along + LENGTH / 2

    # The edge to the pale belly runs in slow waves.
    place = np.clip(k + (0.50 * (noise(d * 4, t * 3, 1) - 0.5) + 0.24 * (noise(d * 13, t * 8, 2) - 0.5)) * step(2.6, 4.0, k) + 0.45 * step(1.1, 0.7, d) * step(3.0, 3.5, k), 0, 6)
    colour = mix(ramp(place, SIDES, FRONT_COLOURS), ramp(place, SIDES, REAR_COLOURS), step(1.35, 1.95, d))
    colour *= (1 + 0.14 * (noise(d * 3 + t * 2, t * 4, 4) - 0.5) + 0.07 * (noise(d * 12, q * 12, 5) - 0.5))[..., None]

    # The head: cheek and throat turn reddish and then white, the lips are pale.
    head = step(0.95, 0.70, d)
    flush = step(3.0, 3.7, k) * step(4.9, 4.2, k)
    colour = mix(colour, (140, 106, 96), 0.50 * flush * head)
    lip = y - mouth(d)
    ahead = step(0.25, 0.19, d) * (k > 1.8)
    colour = mix(colour, (206, 186, 174), 0.85 * step(0.056, 0.040, lip) * ahead)
    colour = mix(colour, (58, 42, 38), 0.65 * step(0.014, 0.004, np.abs(lip)) * ahead)

    # Relief: the groove behind the cheek, the shadow of the gill cover on the shoulder, a pale edge on the cover.
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.32 * step(0.20, 0.02, behind) * (behind >= 0) * step(1.2, 2.2, k) * step(5.4, 4.6, k))[..., None]
    rim = GILL_RING - ring
    colour = mix(colour, (150, 124, 112), 0.35 * step(0.13, 0.05, np.abs(rim - 0.08)) * (rim >= 0) * step(3.1, 3.6, k) * step(5.4, 4.8, k))
    for at in (0.55, 0.80):
        colour *= (1 - 0.10 * step(0.08, 0.02, np.abs(rim - at)) * step(3.6, 4.2, k))[..., None]

    # The skin darkens to the foot of the first dorsal fin; at the end of the tail it passes into the fin.
    colour = mix(colour, (34, 27, 25), 0.45 * step(0.7, 0.0, k) * step(0.90, 1.00, d) * step(1.35, 1.24, d))
    colour = mix(colour, (52, 41, 37), 0.55 * step(3.45, 3.80, d))

    # The dark socket of the eye and the nostril.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    side = (k > 1.6) & (k < 3.4)
    colour = mix(colour, (30, 23, 22), 0.60 * step(1.55, 1.15, socket) * side)
    colour = mix(colour, (22, 16, 16), 0.75 * step(0.024, 0.012, np.hypot(d - 0.150, y - 0.555)) * side)

    # A third, faint pale line along the foot of the anal fin.
    low = stripe(loft, [(8.3, 4.95), (9.0, 4.8), (12.0, 4.7), (12.4, 4.6)], along, q, 0.026) * step(1.68, 1.85, d) * step(3.55, 3.30, d)
    colour = mix(colour, (212, 198, 176), 0.60 * low)

    # The two stripes: the upper from the snout above the eye along the back, the lower from the corner of the mouth below
    # the eye along the middle of the flank. Both run unbroken to the end of the tail.
    width = np.interp(d, [0.03, 0.3, 0.8, 2.6, 3.4, 3.86], [0.032, 0.050, 0.068, 0.066, 0.050, 0.024])
    high = stripe(loft, UPPER_LINE, along, q, width)
    colour = mix(colour, UPPER_STRIPE, high * (k < 2.4) * step(0.068, 0.090, d))
    width = np.interp(d, [0.08, 0.3, 0.8, 1.5, 2.6, 3.4, 3.80], [0.034, 0.056, 0.074, 0.080, 0.070, 0.052, 0.024])
    colour = mix(colour, LOWER_STRIPE, stripe(loft, LOWER_LINE, along, q, width) * (k > 1.9) * step(0.07, 0.10, d))
    return colour


UPPER_LINE = [(0.0, 1.55), (1.0, 1.50), (2.0, 1.45), (3.0, 1.40), (4.0, 1.38), (5.0, 1.42), (7.0, 1.48), (8.0, 1.48), (9.0, 1.48), (10.0, 1.48), (11.0, 1.50), (12.0, 1.60), (12.9, 1.9)]
LOWER_LINE = [(0.6, 2.62), (1.0, 2.68), (2.0, 2.80), (3.0, 3.02), (4.0, 3.02), (5.0, 2.80), (7.0, 2.72), (8.0, 2.76), (9.0, 2.82), (10.0, 2.90), (11.0, 3.00), (12.0, 3.10), (12.9, 3.2)]


def paint_jaw(attrs):
    """A thick pale lip, the chin behind it white."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.4, 1.8, 2.3, 4.0], [(196, 172, 160), (216, 196, 184), (184, 160, 148), (222, 212, 202), (236, 230, 220)])
    return colour * (1 + 0.05 * (noise(d * 18, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """A thin orange-brown iris round a large black pupil, in a dark rim; one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(190, 134, 96), (160, 104, 74), (104, 68, 52)])
    colour = np.where((radius < 0.60)[..., None], (12, 13, 20), colour)
    colour = np.where((radius > 0.93)[..., None], (32, 24, 23), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.12)[..., None], (232, 238, 246), colour)
    return colour, radius <= 1.02


def paint_barbel(attrs):
    """Whitish; that at the nostril is dusky, that at the mouth greyish at its root."""
    s, kind = attrs[..., 0], np.rint(attrs[..., 2])
    nasal = ramp(s, [0.0, 0.5, 1.0], [(104, 84, 78), (150, 132, 126), (190, 178, 172)])
    mouth_ = ramp(s, [0.0, 0.3, 1.0], [(168, 146, 136), (212, 198, 188), (232, 224, 216)])
    pale = ramp(s, [0.0, 0.3, 1.0], [(236, 228, 218), (244, 239, 232), (238, 232, 226)])
    return np.where((kind == 0)[..., None], nasal, np.where((kind == 1)[..., None], mouth_, pale))


def polygon(p, q, outline):
    """Whether points lie inside a closed outline."""
    outline, result = np.asarray(outline, float), np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def membrane(m, p, q, seed, colours, strength=0.36, thickness=0.0055):
    """Dusky skin between darker rays, darkest along the outer edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.84, 1.0], colours)
    colour *= (1 + 0.14 * (noise(p * 14, q * 14, seed) - 0.5))[..., None]
    return mix(colour, (38, 30, 28), strength * step(thickness * 1.7, thickness * 0.6, m.ray) * step(0.0, 0.15, m.along))


def rounded(m, depth):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_seam(p, q):
    """The fin round the tail: dark at its foot like the back, dusky and paler in the middle, with a black edge."""
    m = paintkit.FinMap(p, q, SEAM_RAYS)
    m.along = np.where(m.inside, np.clip(m.along, 0, 1), 0.0)
    colour = membrane(m, p, q, 41, [(66, 52, 46), (114, 97, 86), (134, 116, 104), (86, 71, 64), FIN_EDGE], 0.32)
    return colour, polygon(p, q, SEAM_RAYS[:, 1])


def spine(colour, p, q, ray, width):
    """The strong spine in front of a fin, pale horn on the dark skin."""
    off, along = paintkit.segment_distance(p, q, *ray)
    hit = off < width * (1 - 0.45 * along)
    return mix(colour, ramp(along, [0.0, 0.6, 1.0], [(168, 146, 128), (146, 124, 108), (88, 72, 64)]), 0.92 * hit), hit


def paint_dorsal(m, p, q, fin):
    colour = membrane(m, p, q, 51, [(64, 50, 44), (110, 93, 82), (126, 108, 97), (76, 62, 56), FIN_EDGE])
    colour, hit = spine(colour, p, q, fin.rays[0], 0.015)
    return colour, rounded(m, 0.02) | hit


def paint_pectoral(m, p, q, fin):
    colour = membrane(m, p, q, 61, [(98, 78, 70), (104, 86, 78), (94, 78, 71), (62, 50, 46), FIN_EDGE])
    colour, hit = spine(colour, p, q, fin.rays[0], 0.017)
    return colour, rounded(m, 0.03) | hit


def paint_pelvic(m, p, q, fin):
    return membrane(m, p, q, 71, [(176, 158, 146), (134, 114, 104), (106, 89, 81), (74, 61, 56), (36, 29, 28)]), rounded(m, 0.03)


FIN_PAINTERS = {"dorsal": paint_dorsal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts, loft):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda attrs: paint_skin(attrs, loft)), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 108, 100)), ("gills", (70, 50, 46)), ("lip", (212, 192, 180))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name in ("upper", "lower", "caudal", *FIN_PAINTERS):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        if name in FIN_PAINTERS:
            fin = parts[name]
            fin_colour, fin_alpha = FIN_PAINTERS[name](paintkit.FinMap(p, q, fin.rays), p, q, fin)
            fin_alpha = fin_alpha & polygon(p, q, np.concatenate([fin.inner, fin.rays[::-1, 1]]))
        else:
            fin_colour, fin_alpha = paint_seam(p, q)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

BODY_PIVOT = 1.05


def travelling_wave(clip, reach, waves, cycles=1.0):
    """Bends the chain of bones along a wave that runs from the head to the tail. `reach` gives how far the
    middle of the body swings to the side at places (d, units), `waves` how many waves the body holds.
    Every joint is put on the curve, which keeps four stiff pieces looking like one smooth body."""
    places, widths = np.array(reach, float).T

    def curve(d, phase):
        return np.interp(d, places, widths) * np.sin(2 * np.pi * (waves * d / LENGTH - cycles * phase))

    def pose(phase):
        """Sideways shift of the body's pivot, and the direction of every bone in degrees."""
        ahead, last = 0.3, JOINTS[0]
        slope = (curve(last, phase) - curve(ahead, phase)) / (last - ahead)
        shift = curve(ahead, phase) + slope * (BODY_PIVOT - ahead)
        at, where, directions = curve(last, phase), last, [np.arctan(slope)]
        for d in (*JOINTS[1:], 3.95):
            turn = np.arcsin(np.clip((curve(d, phase) - at) / (d - where), -0.9, 0.9))
            directions.append(turn)
            at, where = at + (d - where) * np.sin(turn), d
        return shift, np.degrees(directions)

    clip.track("root", "position", lambda phase: (-pose(phase)[0], 0, 0))
    clip.rotate("body", lambda phase: (0, -pose(phase)[1][0], 0))
    for i, bone in enumerate(CHAIN[1:], 1):
        clip.rotate(bone, lambda phase, i=i: (0, pose(phase)[1][i - 1] - pose(phase)[1][i], 0))


def ripple(clip, degrees, cycles, lag=40):
    """The long fin sways, its rear piece a little later than the front one."""
    for i, (upper, lower) in enumerate(zip(UPPER_PIECES, LOWER_PIECES)):
        calm = (1.0, 0.5)[i]      # the last piece must meet the stiff end of the tail
        clip.rotate(upper, lambda phase, i=i, c=calm: (0, 0, c * degrees * animkit.sine(phase, cycles, lag * i)))
        clip.rotate(lower, lambda phase, i=i, c=calm: (0, 0, 1.3 * c * degrees * animkit.sine(phase, cycles, lag * i + 60)))


def animations():
    clips = {}
    sine = animkit.sine
    sides = (("right", 1), ("left", -1))

    # Close above the bottom: the pectoral fins stroke slowly, the long fin ripples, the barbels feel about.
    idle = animkit.Clip(2.4, 36)
    travelling_wave(idle, [(0, 0.008), (1.55, 0.012), (2.55, 0.045), (4.0, 0.13)], 0.9)
    del idle.bones["root"]
    idle.track("root", "position", lambda phase: (0, 0.012 + 0.012 * sine(phase, 1, 30), 0))
    ripple(idle, 3.0, 2)
    for side, sign in sides:
        lag = 0 if sign > 0 else 150
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * sine(phase, 2, l + 80), s * (-3 + 8 * sine(phase, 2, l)), s * (2 + 9 * sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 5 * sine(phase, 1, l + 60)))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 1, l + 40), s * 8 * sine(phase, 1, l), 0))
        idle.rotate(f"nasal_barbel_{side}", lambda phase, s=sign, l=lag: (7 * sine(phase, 1, l + 110), 0, s * 6 * sine(phase, 1, l + 20)))
    idle.rotate("chin_barbels", lambda phase: (8 * sine(phase, 2, 100), 0, 4 * sine(phase, 1, 20)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-3 + 3 * sine(phase, 1, 70), 0, 0))
    clips["idle"] = idle

    # Cruising with two and a half beats a second: the head stays stiff, the rear two thirds carry the wave.
    swim = animkit.Clip(0.4, 16)
    travelling_wave(swim, [(0, 0.035), (0.8, 0.020), (1.55, 0.055), (2.55, 0.165), (3.45, 0.275), (4.0, 0.345)], 1.0)
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 2.5 * sine(phase, 1, 90 * s)), s * (3 + 3 * sine(phase, 1, 40))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4, s * 5, s * (3 + 2 * sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (4 + 2 * sine(phase, 1, 60), s * 9 + 4 * sine(phase, 1, 120), 0))
        swim.rotate(f"nasal_barbel_{side}", lambda phase: (-22 + 3 * sine(phase, 1, 90), 0, 3 * sine(phase, 1, 120)))
    swim.rotate("chin_barbels", lambda phase: (-14 + 3 * sine(phase, 1, 60), 0, 4 * sine(phase, 1, 160)))
    swim.hold("dorsal_fin_1", "rotation", (-10, 0, 0))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, the first dorsal fin laid back, paired fins and barbels swept back.
    dart = animkit.Clip(0.17, 10)
    travelling_wave(dart, [(0, 0.07), (0.8, 0.035), (1.55, 0.09), (2.55, 0.23), (3.45, 0.36), (4.0, 0.44)], 0.9)
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 34, sign * -6))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 20, 0))
        dart.hold(f"barbel_{side}", "rotation", (10, sign * 16, 0))
        dart.hold(f"nasal_barbel_{side}", "rotation", (-62, 0, 0))
    dart.hold("chin_barbels", "rotation", (-38, 0, 0))
    dart.hold("dorsal_fin_1", "rotation", (-42, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: the tail curls up and slaps down three times, then it lies and gasps.
    flop = animkit.Clip(1.4, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.21 + 0.06 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -17), ("tail", -23), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in sides:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (30 - 6 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (6, sign * 16, 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (8, s * 14 + 4 * curl(phase), 0))
        flop.rotate(f"nasal_barbel_{side}", lambda phase: (-50, 0, 4 * curl(phase)))
    flop.hold("chin_barbels", "rotation", (-24, 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (-20, 0, 0))
    clips["flop"] = flop
    return clips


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


def check_bends(clips):
    """The sleeves inside the joints are cut for the angles in BENDS."""
    for name, clip in clips.items():
        for bone, bend in zip(CHAIN[1:], BENDS):
            most = max(abs(value[1]) for value in clip.bones[bone]["rotation"].values())
            assert most <= bend, f"{bone} turns by {most} degrees in {name}"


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
    fish, fin_parts, trunk = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 0.6, 0.03)))
    motions = animations()
    check_bends(motions)
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, motions)
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, trunk)))
