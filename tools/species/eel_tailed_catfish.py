"""Eel-tailed catfish (Tandanus tandanus): model, texture and animations.

    python tools/species/eel_tailed_catfish.py            writes the three asset files
    python tools/species/eel_tailed_catfish.py --layout   writes a texture that shows the layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the snout to the tip
of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. The
anal fin hangs below the belly, so its edge is at 0 and the belly at 0.42. The outline is measured on an
engraving made exactly from the side, the proportions of head and fins checked on living fish.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "eel_tailed_catfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 58        # texels per unit: a texel is about a millimetre of fish
EYE_DENSITY = 96
LENGTH = 7.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the flesh behind the gill cover, without the fins: height of back and belly, half width. Deepest and
# nearly round at the shoulders, then it tapers evenly into a thin point.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.45, 1.850, 0.480, 0.570),
    (2.10, 1.950, 0.420, 0.565),
    (2.95, 1.940, 0.450, 0.470),
    (4.05, 1.815, 0.590, 0.325),
    (5.20, 1.545, 0.775, 0.190),
    (6.25, 1.235, 0.965, 0.075),
    (6.52, 1.110, 1.090, 0.0),
])
CHAIN = ("body", "rear", "rear_2", "tail", "caudal_fin")
JOINTS = (2.95, 4.05, 5.20, 6.25)
BENDS = (12, 18, 21, 22)            # degrees each of these joints may turn
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back.
FRONT_SHAPE = np.array([(0.37, 0.028), (0.69, 0.120), (0.92, 0.310), (1.00, 0.580), (0.86, 0.805), (0.50, 0.955)])
REAR_SHAPE = np.array([(0.56, 0.085), (0.56, 0.085), (0.92, 0.310), (1.00, 0.560), (0.66, 0.815), (0.66, 0.815)])
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. A broad, high cone with a rounded snout and
# a small mouth low at its front. Between points 3 and 4 lies the side that carries the eye. Rings 0 to 2 are the
# upper jaw.
HEAD = [
    [(0.045, 0.000, 1.225), (0.055, 0.115, 1.215), (0.085, 0.215, 1.180), (0.125, 0.262, 1.110), (0.140, 0.285, 0.965),
     (0.100, 0.190, 0.960), (0.060, 0.100, 0.956), (0.050, 0.000, 0.956)],
    [(0.130, 0.000, 1.350), (0.138, 0.135, 1.338), (0.165, 0.232, 1.292), (0.210, 0.305, 1.195), (0.230, 0.345, 0.935),
     (0.230, 0.230, 0.933), (0.230, 0.115, 0.933), (0.230, 0.000, 0.933)],
    [(0.250, 0.000, 1.450), (0.250, 0.158, 1.437), (0.262, 0.265, 1.384), (0.290, 0.342, 1.280), (0.310, 0.392, 0.900),
     (0.310, 0.262, 0.898), (0.310, 0.130, 0.898), (0.310, 0.000, 0.898)],
    # corner of the mouth: the last points are the lower jaw
    [(0.400, 0.000, 1.535), (0.400, 0.172, 1.520), (0.400, 0.290, 1.465), (0.400, 0.378, 1.350), (0.400, 0.435, 0.862),
     (0.400, 0.390, 0.785), (0.400, 0.240, 0.735), (0.400, 0.000, 0.722)],
    # front and rear edge of the eye
    [(0.540, 0.000, 1.592), (0.540, 0.182, 1.577), (0.540, 0.305, 1.520), (0.540, 0.398, 1.408), (0.540, 0.478, 0.960),
     (0.540, 0.440, 0.775), (0.540, 0.272, 0.685), (0.540, 0.000, 0.665)],
    [(0.880, 0.000, 1.698), (0.880, 0.200, 1.682), (0.880, 0.340, 1.618), (0.880, 0.446, 1.478), (0.870, 0.536, 1.010),
     (0.840, 0.500, 0.730), (0.800, 0.305, 0.608), (0.770, 0.000, 0.582)],
    # the bulge of the cheek muscle, then the rear edge of the gill cover, swept forward to the throat
    [(1.150, 0.000, 1.778), (1.155, 0.208, 1.762), (1.170, 0.365, 1.690), (1.190, 0.490, 1.520), (1.170, 0.585, 1.050),
     (1.090, 0.550, 0.705), (0.990, 0.332, 0.540), (0.920, 0.000, 0.514)],
    [(1.420, 0.000, 1.845), (1.430, 0.210, 1.829), (1.465, 0.385, 1.748), (1.510, 0.522, 1.575), (1.515, 0.608, 1.050),
     (1.400, 0.574, 0.680), (1.230, 0.342, 0.508), (1.110, 0.000, 0.474)],
]
STEP = (0.0, 0.0, 0.010, 0.032, 0.046, 0.040, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.10, 0.23, 0.31, 0.40], [0.965, 0.935, 0.900, 0.862])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.006, 0)], axis=1)
    return [
        *head,
        shoulder,
        section([2.10, 2.10, 2.12, 2.14, 2.14, 2.08, 1.98, 1.92], FRONT_SHAPE),
        section(JOINTS[0], 0.75 * FRONT_SHAPE + 0.25 * np.array([(0.42, 0.045), (0.76, 0.17), (0.96, 0.35), (1.0, 0.56), (0.88, 0.78), (0.5, 0.95)])),
        section(JOINTS[1], REAR_SHAPE),
        section(JOINTS[2], REAR_SHAPE),
        section(JOINTS[3], REAR_SHAPE),
        section(6.52, REAR_SHAPE),
    ]


MOUTH_RING, GILL_RING = 3, 7
STRETCHES = {"body": (0, 10), "rear": (10, 11), "rear_2": (11, 12), "tail": (12, 13), "caudal_fin": (13, 14)}
EYE = dict(d=0.700, y=1.355, radius=0.102)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "upper": (2, 150), "lower": (2, 194), "caudal": (200, 146), "dorsal": (388, 2), "pectoral": (388, 72), "pelvic": (388, 130),
          "jaw": (264, 146), "eye": (322, 146), "barbel": (264, 206), "mouth": (356, 146), "gills": (366, 146), "lip": (356, 156)}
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


# The one fin round the tail, as pairs of the foot and the tip of a ray: along the back, round the point of the
# tail and forward along the underside to its steep front behind the pelvic fins. The upper part rises slowly out of the back.
SEAM_FIN = [
    (3.42, top(3.42), 3.52, 1.885), (3.78, top(3.78), 3.98, 1.925), (4.25, top(4.25), 4.54, 1.945), (4.85, top(4.85), 5.22, 1.880),
    (5.45, top(5.45), 5.87, 1.735), (6.00, top(6.00), 6.45, 1.555), (6.30, top(6.30), 6.84, 1.390), (6.46, 1.140, 7.09, 1.235),
    (6.52, 1.100, 7.20, 1.060), (6.46, 1.060, 7.09, 0.880), (6.30, bot(6.30), 6.84, 0.700), (6.00, bot(6.00), 6.45, 0.525),
    (5.45, bot(5.45), 5.87, 0.350), (4.85, bot(4.85), 5.22, 0.195), (4.25, bot(4.25), 4.54, 0.070), (3.80, bot(3.80), 3.98, 0.008),
    (3.46, bot(3.46), 3.54, 0.006), (3.22, bot(3.22), 3.25, 0.090), (3.08, bot(3.08), 3.09, 0.260)]
SEAM_RAYS = curve_through(SEAM_FIN, 91).reshape(-1, 2, 2)


def strip(points, columns, base, up, embed, pad=0.03):
    """Upright strips that hold the part of the fin above or below the flesh: at every column the height in the body and
    the height just outside the fin. The body bends about upright axes, so a fin cut exactly at a joint keeps touching there."""
    sign = 1 if up else -1
    fine = np.linspace(columns[0], columns[-1], 500)
    order = points[np.argsort(points[:, 0])]
    reach = np.interp(fine, order[:, 0], order[:, 1] * sign, left=-9) + pad
    outer = np.interp(columns, fine, reach)
    outer = np.maximum(outer, np.array([base(c) for c in columns]) * sign - 0.02)
    for _ in range(24):  # lift the straight edges until the rounded outline lies inside them
        over = reach - np.interp(fine, columns, outer)
        for i in range(len(columns) - 1):
            more = over[(fine >= columns[i]) & (fine <= columns[i + 1])].max()
            if more > 1e-6:
                outer[i:i + 2] += 0.6 * more
    inner = np.array([float(base(c)) for c in columns]) - sign * embed
    return inner, outer * sign


def along_contour(contour, count, start=0.0):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(start * arc[-1], arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the flag on the back that plane is (d, y)."""
    # First dorsal: a stout spine and six soft rays on a short base, tall, narrow, rounded at the tip.
    bases = np.linspace(1.86, 2.28, 8)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(2.215, 2.690), (2.320, 2.810), (2.450, 2.855), (2.590, 2.835), (2.700, 2.745), (2.740, 2.600), (2.710, 2.420), (2.620, 2.250)], 8))]
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.84, 0.260), (1.01, 0.250), (1.12, 0.160), (1.16, 0.020), (1.12, -0.140), (1.00, -0.290), (0.83, -0.390), (0.63, -0.415), (0.45, -0.360)], 10)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.120, -0.120, 10), tips)]
    tips = along_contour([(0.42, 0.230), (0.58, 0.240), (0.69, 0.155), (0.73, 0.010), (0.69, -0.140), (0.59, -0.235), (0.43, -0.255)], 8)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.080, -0.080, 8), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 7], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9], embed=0.20),
        "pelvic": Fin(pelvic, [0, 3, 5, 7], embed=0.10),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are held out like
# wings, low on the body, the leading edge a little higher.
PECTORAL_ORIGIN = np.array([0.385, 0.715, z(1.560)])
PECTORAL_ALONG = unit([0.66, -0.20, 0.72])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 0.75, -0.50]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.165, 0.555, z(2.530)])
PELVIC_ALONG = unit([0.44, -0.42, 0.72])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, 0.65, -0.45]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. Its tip lies behind that of the snout.
JAW = [(0.115, 0.205, 0.955, 0.870), (0.225, 0.330, 0.932, 0.805), (0.310, 0.382, 0.897, 0.765), (0.440, 0.440, 0.855, 0.705)]

# Barbels of the right side, as points (d, x, y) from root to tip, and their width there: one at the nostril on the
# edge of the snout, one at the corner of the mouth, two under the chin. All of moderate length. The width is more
# than the real one, or they would vanish.
BARBELS = {
    "maxillary": ([(0.250, 0.330, 0.975), (0.340, 0.475, 0.820), (0.560, 0.580, 0.625), (0.840, 0.630, 0.480)], (0.080, 0.062, 0.048, 0.024)),
    "chin_outer": ([(0.330, 0.270, 0.790), (0.390, 0.330, 0.590), (0.560, 0.375, 0.390)], (0.058, 0.046, 0.024)),
    "chin_inner": ([(0.270, 0.120, 0.800), (0.310, 0.145, 0.610), (0.430, 0.170, 0.440)], (0.052, 0.042, 0.024)),
    "nasal": ([(0.120, 0.185, 1.165), (0.030, 0.265, 1.380), (0.040, 0.360, 1.610)], (0.058, 0.044, 0.024)),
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
            rows.append([((points[i] + w * wide * across) * flip, (x + arc[i] * DENSITY, y + 3 * np.sign(w)), (arc[i] / arc[-1], np.sign(w), list(BARBELS).index(name)))
                         for w in (-widths[i] / 2, widths[i] / 2)])
        for (a, b), (c, e) in zip(rows, rows[1:]):
            quad = [a, c, e, b]
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0.3 * side, 1, -0.2), island="barbel", attrs=[k for _, _, k in quad],
                     mirrored=mirrored or side < 0 or index > 0)


# The pieces of the fin round the tail sway about common heights, so that they stay one fin.
UPPER_AXIS, LOWER_AXIS = 1.45, 0.80
UPPER_PIECES = ("dorsal_fin_2", "dorsal_fin_3", "dorsal_fin_4")     # on rear, rear_2, tail
LOWER_PIECES = ("anal_fin", "anal_fin_2", "anal_fin_3")
LAP = 0.04      # how far a piece reaches under the one before it


def add_seam_fin(model):
    tips = SEAM_RAYS[:, 1]
    last = int(np.argmax(tips[:, 0]))
    joints = [JOINTS[0] - 0.01, *JOINTS[1:]]
    for island, pieces, columns, points, base, up in (
            ("upper", UPPER_PIECES, [3.40, 4.05, 4.62, 5.20, 6.25], tips[:last + 1], top, True),
            ("lower", LOWER_PIECES, [3.03, 3.32, 4.05, 5.20, 6.25], tips[last:], bot, False)):
        inner, outer = strip(points, columns, base, up, 0.12 if up else 0.14)
        x, y = LAYOUT[island]
        # The strip lies level on the texture, though the edge of the body slopes: that saves half of the room.
        crest = max(abs(outer - inner))

        def corner(d, share):
            low, high = (np.interp(d, columns, side) for side in (inner, outer))
            foot = y + (crest * DENSITY + 1 if up else 1)
            v = foot - share * (high - low) * DENSITY
            height = low + share * (high - low)
            return (0.0, height, z(d)), (x + 1 + (d - columns[0]) * DENSITY, v), (d, height)
        for i in range(len(columns) - 1):
            piece = next(p for p, (a, b) in enumerate(zip(joints, joints[1:])) if a <= columns[i] < b)
            start = columns[i] - (LAP if i > 0 and columns[i] in JOINTS else 0.0)
            quad = [corner(start, 0), corner(columns[i + 1], 0), corner(columns[i + 1], 1), corner(start, 1)]
            model.mesh(pieces[piece]).add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(-1, 0, 0), island=island, attrs=[a for _, _, a in quad])
            if i == len(columns) - 2:
                end = outer[-1]
        if up:
            crown = end
        else:
            keel = end
    # The end of the fin is one sheet from its upper to its lower edge: the flesh lies in the middle of it.
    columns = [JOINTS[3] - LAP, 6.80, 7.08, 7.23]
    high, low = [crown + 0.012, 1.475, 1.315, 1.135], [keel - 0.012, 0.620, 0.795, 0.985]
    x, y = LAYOUT["caudal"]
    for i in range(3):
        quad = [(columns[i], low[i]), (columns[i + 1], low[i + 1]), (columns[i + 1], high[i + 1]), (columns[i], high[i])]
        model.mesh("caudal_fin").add([(0, h, z(d)) for d, h in quad], [(x + 1 + (d - columns[0]) * DENSITY, y + 1 + (max(high) - h) * DENSITY) for d, h in quad],
                                     outward=(-1, 0, 0), island="caudal", attrs=quad)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.10, 0))
    body = model.bone("body", "root", (0, 1.15, z(BODY_PIVOT)))
    for name, parent, joint in zip(CHAIN[1:], CHAIN, JOINTS):
        model.bone(name, parent, middle(joint))
    jaw = model.bone("jaw", "body", (0, 0.850, z(0.43)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.86)) - 0.02, z(1.88)))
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
    model.bone("chin_barbels", "jaw", (0, 0.80, z(0.30)))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        # The painter also gets the height on the unrolled skin, on which a pattern keeps its scale.
        attrs = [(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)]
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = next(model.mesh(name) for name, (first, last) in STRETCHES.items() if first <= i < last)
        if i < MOUTH_RING and k >= LIP:  # underside of the snout in front of the lower jaw, then the palate
            mesh.add(points, patch("lip" if i == 0 else "mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 1 <= k <= 6:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    tip = {j: (loft.rings[0][j], loft.flat[0][min(j, LIP)]) for j in range(POINTS)}
    for name, j, (d, x, y) in (("n0", 0, (0.0, 0.0, 1.085)), ("n1", 1, (0.010, 0.120, 1.080)), ("n2", 2, (0.050, 0.220, 1.065))):
        tip[name] = np.array([x, y, z(d)]), (loft.flat[0][j] + loft.flat[0][LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, "n1", "n0"), (1, 2, "n2", "n1"), (2, 3, 4, "n2"), ("n0", "n1", 6, 7), ("n1", "n2", 5, 6), ("n2", 4, 5)):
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

    # Lower jaw: a shallow trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.05 if d < 0.2 else 0.0
        return [(0, lip + 0.015, z(d)), (w, lip - 0.002, z(d + sweep)), (0.95 * w, chin + 0.46 * depth, z(d + sweep)), (0.58 * w, chin + 0.09 * depth, z(d + 0.4 * sweep)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0], 0) + chin_corner + (4, 0) for j in corners],
                    outward=(0, 0, -1), island="jaw", mirrored=True)

    # Barbels.
    for name, side in (("right", 1), ("left", -1)):
        add_barbel(model.mesh(f"barbel_{name}"), "maxillary", side)
        add_barbel(model.mesh(f"nasal_barbel_{name}"), "nasal", side)
        add_barbel(model.mesh("chin_barbels"), "chin_outer", side)
        add_barbel(model.mesh("chin_barbels"), "chin_inner", side)

    # Eyes: a low eight-sided dome high on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((4, 3), (5, 3), (5, 4), (4, 4))])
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

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.036) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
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

    model.add_far(loft, corner, STRETCHES, mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.0085)
    # From afar one strip is enough for a barbel, a little wider.
    model.far["chin_barbels"] = Mesh()
    for name, side in (("right", 1), ("left", -1)):
        for bone, barbel, stations in (("barbel", "maxillary", (0, 1, 3)), ("nasal_barbel", "nasal", (0, 2))):
            far = model.far[f"{bone}_{name}"] = Mesh()
            add_barbel(far, barbel, side, crossed=False, stations=stations, wide=1.4, mirrored=True)
        add_barbel(model.far["chin_barbels"], "chin_outer", side, crossed=False, stations=(0, 2), wide=1.4, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Olive-brown from the back downwards; in front a wide off-white belly, behind the vent only a paler lower flank.
STOPS = [0.00, 0.10, 0.22, 0.36, 0.50, 0.62, 0.72, 0.82, 1.00]
FRONT_COLOURS = [(92, 86, 66), (100, 94, 72), (118, 111, 85), (139, 131, 101), (155, 147, 115), (172, 164, 133), (203, 196, 170), (230, 224, 204), (240, 235, 218)]
REAR_COLOURS = [(88, 82, 62), (98, 91, 68), (116, 108, 80), (138, 129, 95), (150, 141, 105), (156, 147, 111), (166, 157, 122), (184, 175, 140), (190, 181, 146)]
FLECK = (196, 184, 130)     # the yellowish ones
DARK = (66, 58, 43)         # the dark ones
FIN = (104, 93, 70)
FIN_EDGE = (58, 49, 39)


def mottling(d, q):
    """The fine marbling of the skin: how much of the yellowish and of the dark flecks lies at a place. Large soft clouds
    thin them out here and crowd them there. The fins use it too, so that it runs on across their base."""
    warp = 0.05 * (noise(d * 7, q * 7, 31) - 0.5)
    cloud = noise(d * 2.1, q * 2.6, 32)
    pale = 0.60 * noise((d + warp) * 17, q * 19, 33) + 0.40 * noise(d * 31, (q + warp) * 33, 34)
    dark = 0.60 * noise((d - warp) * 15, q * 18, 35) + 0.40 * noise(d * 29, (q - warp) * 31, 36)
    return step(0.56, 0.70, pale + 0.14 * (cloud - 0.5)), step(0.54, 0.70, dark - 0.14 * (cloud - 0.5))


def marbled(colour, d, q, strength):
    pale, dark = mottling(d, q)
    colour = mix(colour, DARK, 0.44 * strength * dark)
    return mix(colour, FLECK, 0.46 * strength * pale * (1 - 0.7 * dark))


def paint_skin(attrs):
    x, y, d, k, ring, t, q = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2

    # The edge to the pale belly runs in slow waves.
    place = np.clip(t + (0.060 * (noise(d * 2.1, t * 3, 1) - 0.5) + 0.030 * (noise(d * 7, t * 8, 2) - 0.5)) * step(0.2, 0.5, t), 0, 1)
    colour = mix(ramp(place, STOPS, FRONT_COLOURS), ramp(place, STOPS, REAR_COLOURS), step(2.6, 3.7, d + 0.3 * (noise(d * 3, t * 5, 3) - 0.5)))
    cloud = noise(d * 1.5 + t * 2, t * 3.4, 4)
    colour *= (1 + 0.12 * (cloud - 0.5) + 0.05 * (noise(d * 5, q * 6, 5) - 0.5))[..., None]
    # The marbling is dense on flank and tail, fine and faint on the head, and none is on the belly.
    strength = np.interp(d, [0.3, 1.2, 2.0, 3.2, 6.2, 6.5], [0.30, 0.60, 0.80, 1.0, 1.0, 0.8]) * (1 - step(0.68, 0.80, place) * step(3.6, 2.8, d)) * np.interp(t, [0, 0.15], [0.60, 1.0])
    colour = marbled(colour, d, q, strength)
    colour *= np.interp(k, [0.0, 0.5, 1.5, 3.0, 4.0, 5.0, 6.0, 7.0], [0.90, 0.95, 0.98, 0.99, 1.02, 1.13, 1.09, 1.0])[..., None]

    # A pale band runs along the foot of the anal fin, the last of the white belly.
    band = np.exp(-((t - 0.80) / 0.060) ** 2) * step(2.9, 3.5, d) * step(5.9, 4.6, d) * (0.65 + 0.35 * noise(d * 5, 3, 7))
    colour = mix(colour, (206, 198, 166), 0.50 * band)

    # The lateral line: a fine dark thread along the middle of the tail, rising to the shoulder.
    line = np.interp(d, [1.55, 2.0, 2.95, 4.05, 5.2, 6.4], [1.46, 1.40, 1.27, 1.20, 1.15, 1.10])
    colour *= (1 - 0.20 * step(0.022, 0.004, np.abs(y - line)) * (d > 1.56) * (d < 6.4))[..., None]

    # Where the upper fin begins the skin grows darker; so it does at the foot of the flag. Along the anal fin it looks
    # down and gets little light, so there it stays pale.
    colour = mix(colour, FIN, 0.45 * step(0.13, 0.0, t) * step(3.3, 3.9, d))
    colour = mix(colour, FIN, 0.45 * step(0.08, 0.0, t) * step(1.70, 1.90, d) * step(2.60, 2.30, d))
    colour = mix(colour, FIN, 0.55 * step(6.20, 6.50, d))
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.36 * step(0.22, 0.02, behind) * (behind >= 0) * step(1.4, 2.4, k) * step(6.4, 5.4, k))[..., None]

    # The gill cover takes on the colours of the shoulder behind it.
    head = mix(paint_head(x, y, d, k, ring, t, q), colour, 0.60 * step(GILL_RING - 1.0, GILL_RING - 0.3, ring))
    return np.where((ring <= GILL_RING)[..., None], gill_edge(head, y, k, ring), colour)


def gill_edge(head, y, k, ring):
    """The soft membrane along the rear edge of the gill cover, and its folds on the throat."""
    rim = GILL_RING - ring
    side = step(1.8, 2.8, k) * step(6.8, 5.8, k)
    head = mix(head, (104, 94, 72), 0.55 * side * step(0.16, 0.04, rim))
    head = mix(head, (196, 187, 156), 0.30 * side * step(0.12, 0.03, np.abs(rim - 0.28)))
    for at in (0.60, 0.85):
        head *= (1 - 0.08 * step(0.08, 0.02, np.abs(rim - at)) * step(4.8, 5.4, k) * step(7.0, 6.4, k))[..., None]
    return head


def paint_head(x, y, d, k, ring, t, q):
    """Olive-brown above, paler on the cheek, off-white below; the snout and its fleshy lips are darker and reddish."""
    crown = np.interp(d, [0.0, 0.13, 0.25, 0.40, 0.54, 0.88, 1.15, 1.45, 1.6], [1.20, 1.350, 1.450, 1.535, 1.592, 1.698, 1.778, 1.85, 1.87])
    pale = np.interp(d, [0.0, 0.40, 0.60, 1.0, 1.5], [0.82, 0.82, 0.80, 0.74, 0.74]) + 0.07 * (noise(d * 4, y * 3, 21) - 0.5)
    share = (y - pale) / (crown - pale)   # 0 where the white begins, 1 on the crown
    head = ramp(share, [-0.25, 0.0, 0.14, 0.32, 0.55, 0.78, 1.0],
                [(238, 232, 214), (216, 208, 184), (184, 175, 145), (156, 147, 116), (134, 126, 97), (110, 103, 79), (96, 90, 69)])
    cloud = noise(d * 3.4, q * 3.4, 22)
    head *= (1 + 0.12 * (cloud - 0.5) + 0.05 * (noise(d * 9, q * 10, 23) - 0.5))[..., None]
    head = marbled(head, d, q, np.interp(d, [0.2, 0.6, 1.4], [0.15, 0.45, 0.62]) * step(-0.05, 0.2, share))
    head = mix(head, (112, 92, 74), 0.55 * step(0.40, 0.08, d) * step(-0.15, 0.2, share))

    # The upper lip is a thick roll: a paler, reddish band over the dark slit of the mouth.
    lip = y - mouth(d)
    ahead = step(0.50, 0.38, d) * (k > 2.6)
    head = mix(head, (168, 134, 112), 0.60 * step(0.105, 0.075, lip) * ahead)
    head *= (1 - 0.24 * step(0.035, 0.010, np.abs(lip - 0.115)) * ahead)[..., None]
    head = mix(head, (62, 48, 40), 0.70 * step(0.030, 0.008, np.abs(lip)) * ahead)

    # Relief: the muscle of the cheek and a shallow groove behind it.
    cheek = step(1.0, 0.15, np.hypot((d - 1.02) / 0.34, (y - 1.10) / 0.30))
    head = mix(head, (178, 168, 134), 0.24 * cheek)
    groove, _ = paintkit.polyline_distance(d, y, [(1.24, 1.55), (1.30, 1.30), (1.26, 1.00), (1.14, 0.78), (0.98, 0.64)])
    head *= (1 - 0.13 * step(0.07, 0.012, groove))[..., None]

    # The eye sits in a dark ring, paler skin below it. Nostrils.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (186, 176, 142), 0.30 * step(2.0, 1.2, socket) * step(EYE["y"], EYE["y"] - 0.1, y))
    head = mix(head, (64, 57, 44), 0.55 * step(1.42, 1.12, socket))
    return mix(head, (44, 37, 30), 0.60 * step(0.040, 0.020, np.hypot(d - 0.34, x - 0.19)) * (y > 1.2))


def paint_jaw(attrs):
    """The lower lip is as thick and reddish as the upper one, the chin behind it off-white."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 1.9, 2.3, 3.0, 4.0], [(150, 116, 96), (176, 142, 119), (164, 134, 110), (204, 192, 168), (222, 213, 191), (230, 222, 202)])
    colour = mix(colour, (150, 128, 106), 0.70 * step(0.34, 0.16, d))
    return colour * (1 + 0.06 * (noise(d * 9, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """Grey-blue iris with a dusky top, a thin pale ring round the black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.5, 0.9], [(166, 186, 198), (136, 160, 178), (98, 118, 136), (66, 78, 90)])
    colour = np.where((radius < 0.62)[..., None], (164, 172, 168), colour)
    colour = np.where((radius < 0.53)[..., None], (14, 16, 22), colour)
    colour = np.where((radius > 0.92)[..., None], (46, 42, 36), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.09)[..., None], (240, 246, 250), colour)
    return colour, radius <= 1.0


def paint_barbel(attrs):
    """Reddish brown at nostril and mouth, pale ones under the chin."""
    s, kind = attrs[..., 0], np.rint(attrs[..., 2])
    dark = ramp(s, [0.0, 0.25, 1.0], [(140, 110, 88), (112, 84, 66), (76, 58, 47)])
    pale = ramp(s, [0.0, 0.3, 1.0], [(214, 200, 174), (198, 180, 150), (150, 128, 104)])
    return np.where(((kind == 0) | (kind == 3))[..., None], dark, pale)


def polygon(p, q, outline):
    """Whether points lie inside a closed outline."""
    outline, result = np.asarray(outline, float), np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def membrane(m, p, q, seed, colours, strength=0.34, thickness=0.0090):
    """Brown skin between darker rays, darkest along the outer edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.86, 1.0], colours)
    colour *= (1 + 0.14 * (noise(p * 9, q * 9, seed) - 0.5))[..., None]
    return mix(colour, (52, 43, 34), strength * step(thickness * 1.7, thickness * 0.6, m.ray) * step(0.0, 0.15, m.along))


FIN_COLOURS = [(136, 125, 96), (134, 121, 93), (122, 108, 83), (96, 82, 64), FIN_EDGE]


def rounded(m, depth):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_seam(p, q):
    """The fin round the tail. At its foot it has the colour and the marbling of the flank and loses both outwards; its edge is dark."""
    m = paintkit.FinMap(p, q, SEAM_RAYS)
    along = np.where(m.inside, np.clip(m.along, 0, 1), 0.0)
    m.along = along
    colour = membrane(m, p, q, 41, FIN_COLOURS, 0.30)
    flesh = marbled(np.broadcast_to(np.array([140.0, 130.0, 98.0]), colour.shape), p, q, 1.0)
    colour = mix(colour, flesh, 0.75 * step(0.30, 0.0, along))
    colour = marbled(colour, p, q, 0.60 * step(0.95, 0.25, along))
    return colour, polygon(p, q, SEAM_RAYS[:, 1])


def paint_dorsal(m, p, q, fin):
    colour = membrane(m, p, q, 51, FIN_COLOURS)
    colour = marbled(colour, p, q, 0.75 * step(1.0, 0.45, m.along))
    off, along = paintkit.segment_distance(p, q, *fin.rays[0])
    hit = off < 0.026 * (1 - 0.45 * along)      # the spine
    colour = mix(colour, ramp(along, [0.0, 0.6, 1.0], [(150, 137, 108), (128, 114, 88), (84, 72, 56)]), 0.90 * hit)
    return colour, rounded(m, 0) | hit


def paint_pectoral(m, p, q, fin):
    colour = membrane(m, p, q, 61, [(142, 128, 100), (130, 113, 88), (114, 97, 76), (88, 73, 58), (58, 48, 39)])
    colour = marbled(colour, p, q + 5, 0.40 * step(0.9, 0.3, m.along))
    off, along = paintkit.segment_distance(p, q, *fin.rays[0])
    hit = off < 0.030 * (1 - 0.45 * along)
    colour = mix(colour, ramp(along, [0.0, 0.6, 1.0], [(158, 143, 114), (142, 125, 98), (92, 77, 60)]), 0.90 * hit)
    return colour, rounded(m, 0.025) | hit


def paint_pelvic(m, p, q, fin):
    return membrane(m, p, q, 71, [(176, 162, 134), (142, 124, 98), (118, 99, 77), (88, 72, 57), (58, 47, 38)]), rounded(m, 0.025)


FIN_PAINTERS = {"dorsal": paint_dorsal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (128, 92, 82)), ("gills", (112, 92, 74)), ("lip", (170, 136, 114))):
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

BODY_PIVOT = 1.90


def travelling_wave(clip, reach, waves, cycles=1.0):
    """Bends the chain of bones along a wave that runs from the head to the tail. `reach` gives how far the
    middle of the body swings to the side at places (d, units), `waves` how many waves the body holds.
    Every joint is put on the curve, which keeps five stiff pieces looking like one smooth body."""
    places, widths = np.array(reach, float).T

    def curve(d, phase):
        return np.interp(d, places, widths) * np.sin(2 * np.pi * (waves * d / LENGTH - cycles * phase))

    def pose(phase):
        """Sideways shift of the body's pivot, and the direction of every bone in degrees."""
        ahead, last = 0.5, JOINTS[0]
        slope = (curve(last, phase) - curve(ahead, phase)) / (last - ahead)
        shift = curve(ahead, phase) + slope * (BODY_PIVOT - ahead)
        at, where, directions = curve(last, phase), last, [np.arctan(slope)]
        for d in (*JOINTS[1:], 7.0):
            turn = np.arcsin(np.clip((curve(d, phase) - at) / (d - where), -0.9, 0.9))
            directions.append(turn)
            at, where = at + (d - where) * np.sin(turn), d
        return shift, np.degrees(directions)

    clip.track("root", "position", lambda phase: (-pose(phase)[0], 0, 0))
    clip.rotate("body", lambda phase: (0, -pose(phase)[1][0], 0))
    for i, bone in enumerate(CHAIN[1:], 1):
        clip.rotate(bone, lambda phase, i=i: (0, pose(phase)[1][i - 1] - pose(phase)[1][i], 0))


def ripple(clip, degrees, cycles, lag=25):
    """The long fin sways, each piece a little later than the one before it."""
    for i, (upper, lower) in enumerate(zip(UPPER_PIECES, LOWER_PIECES)):
        calm = (1.0, 0.8, 0.35)[i]      # the last piece must meet the stiff end of the tail
        clip.rotate(upper, lambda phase, i=i, c=calm: (0, 0, c * degrees * animkit.sine(phase, cycles, lag * i)))
        clip.rotate(lower, lambda phase, i=i, c=calm: (0, 0, 1.3 * c * degrees * animkit.sine(phase, cycles, lag * i + 60)))


def animations():
    clips = {}
    sine = animkit.sine
    sides = (("right", 1), ("left", -1))

    # Close above the bottom: the pectoral fins stroke slowly, the long fin ripples, the barbels feel about, each in its own time.
    idle = animkit.Clip(3.0, 40)
    travelling_wave(idle, [(0, 0.012), (2.95, 0.02), (5.2, 0.07), (7.2, 0.19)], 0.8)
    del idle.bones["root"]
    idle.track("root", "position", lambda phase: (0, 0.02 + 0.02 * sine(phase, 1, 30), 0))
    ripple(idle, 2.6, 2)
    for side, sign in sides:
        lag = 0 if sign > 0 else 150
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * sine(phase, 2, l + 80), s * (-3 + 8 * sine(phase, 2, l)), s * (2 + 9 * sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 5 * sine(phase, 1, l + 60)))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 1, l + 40), s * 7 * sine(phase, 1, l) + 3 * sine(phase, 3, l), 0))
        idle.rotate(f"nasal_barbel_{side}", lambda phase, s=sign, l=lag: (7 * sine(phase, 1, l + 110), 0, s * 6 * sine(phase, 2, l + 20)))
    idle.rotate("chin_barbels", lambda phase: (8 * sine(phase, 2, 100), 0, 4 * sine(phase, 1, 20)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-3 + 3 * sine(phase, 1, 70), 0, 0))
    clips["idle"] = idle

    # Cruising at half a length a second: the stout front stays nearly straight, the tapering rear carries the wave. The flag leans back.
    swim = animkit.Clip(0.7, 20)
    travelling_wave(swim, [(0, 0.09), (1.8, 0.04), (2.95, 0.10), (4.05, 0.21), (5.2, 0.36), (6.25, 0.50), (7.2, 0.62)], 0.95)
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 2.5 * sine(phase, 1, 90 * s)), s * (3 + 3 * sine(phase, 1, 40))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4, s * 5, s * (3 + 2 * sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (4 + 2 * sine(phase, 1, 60), s * 9 + 4 * sine(phase, 1, 120), 0))
        swim.rotate(f"nasal_barbel_{side}", lambda phase: (-22 + 3 * sine(phase, 1, 90), 0, 3 * sine(phase, 1, 120)))
    swim.rotate("chin_barbels", lambda phase: (-14 + 3 * sine(phase, 1, 60), 0, 4 * sine(phase, 1, 160)))
    swim.hold("dorsal_fin_1", "rotation", (-14, 0, 0))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, the flag laid flat on the back, paired fins and barbels swept back.
    dart = animkit.Clip(0.17, 10)
    travelling_wave(dart, [(0, 0.16), (1.8, 0.07), (2.95, 0.15), (4.05, 0.29), (5.2, 0.47), (6.25, 0.63), (7.2, 0.78)], 0.85)
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 34, sign * -6))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 20, 0))
        dart.hold(f"barbel_{side}", "rotation", (10, sign * 16, 0))
        dart.hold(f"nasal_barbel_{side}", "rotation", (-62, 0, 0))
    dart.hold("chin_barbels", "rotation", (-38, 0, 0))
    dart.hold("dorsal_fin_1", "rotation", (-60, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: the tail curls up and slaps down three times, then it lies and gasps.
    flop = animkit.Clip(1.6, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.50 + 0.10 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -11), ("rear_2", -16), ("tail", -17), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in sides:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (30 - 6 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (6, sign * 16, 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (8, s * 14 + 4 * curl(phase), 0))
        flop.rotate(f"nasal_barbel_{side}", lambda phase: (-50, 0, 4 * curl(phase)))
    flop.hold("chin_barbels", "rotation", (-24, 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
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
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    motions = animations()
    check_bends(motions)
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, motions)
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
