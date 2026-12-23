"""Channel catfish (Ictalurus punctatus): model, texture and animations.

    python tools/species/channel_catfish.py            writes the three asset files
    python tools/species/channel_catfish.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's
origin, with the belly at 0.2. The outline and the fins are measured on a photograph taken exactly from
the side, the colours and the deeper fork of the tail follow a younger, silvery and spotted fish.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "channel_catfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 60        # texels per unit: a texel is about a millimetre of fish
EYE_DENSITY = 104
LENGTH = 8.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. High and broad at the
# shoulders, then ever narrower: the tail is a blade.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.80, 1.570, 0.250, 0.640),
    (2.30, 1.705, 0.200, 0.640),
    (3.00, 1.765, 0.212, 0.595),
    (3.60, 1.775, 0.262, 0.520),
    (4.25, 1.740, 0.330, 0.428),
    (4.90, 1.672, 0.432, 0.338),
    (5.55, 1.575, 0.542, 0.252),
    (6.15, 1.345, 0.642, 0.182),
    (6.60, 1.282, 0.652, 0.112),
    (7.00, 1.330, 0.608, 0.030),
])
JOINTS = (3.00, 4.25, 6.15, 7.00)   # body | middle | rear | tail | caudal fin
AXIS = 0.970                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The belly is broad and flat in
# front, the tail an upright oval.
BODY_SHAPE = [(0.36, 0.026), (0.68, 0.120), (0.905, 0.300), (1.00, 0.590), (0.90, 0.800), (0.55, 0.955)]
TAIL_SHAPE = [(0.42, 0.040), (0.74, 0.150), (0.93, 0.320), (1.00, 0.550), (0.92, 0.740), (0.58, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. It is broad and flat: wider than
# deep up to the gill cover, with a blunt snout rounded in plan. Between points 3 and 4 lies the side that
# carries the eye. Rings 0 to 2 are the upper jaw, which juts out over the lower one.
HEAD = [
    [(0.050, 0.000, 0.816), (0.056, 0.125, 0.808), (0.084, 0.230, 0.776), (0.124, 0.305, 0.712), (0.142, 0.318, 0.596),
     (0.092, 0.210, 0.588), (0.050, 0.105, 0.584), (0.040, 0.000, 0.584)],
    [(0.150, 0.000, 0.898), (0.157, 0.150, 0.888), (0.185, 0.285, 0.842), (0.245, 0.380, 0.750), (0.270, 0.405, 0.555),
     (0.270, 0.270, 0.553), (0.270, 0.135, 0.553), (0.270, 0.000, 0.553)],
    [(0.340, 0.000, 0.986), (0.340, 0.180, 0.973), (0.350, 0.335, 0.912), (0.385, 0.440, 0.800), (0.400, 0.462, 0.508),
     (0.400, 0.310, 0.506), (0.400, 0.155, 0.506), (0.400, 0.000, 0.506)],
    # corner of the mouth: the last points are the lower jaw
    [(0.530, 0.000, 1.070), (0.530, 0.195, 1.055), (0.530, 0.368, 0.988), (0.530, 0.478, 0.868), (0.530, 0.505, 0.466),
     (0.530, 0.455, 0.386), (0.530, 0.280, 0.332), (0.530, 0.000, 0.320)],
    # front and rear edge of the eye
    [(0.680, 0.000, 1.146), (0.680, 0.205, 1.130), (0.680, 0.392, 1.060), (0.680, 0.490, 0.965), (0.680, 0.552, 0.640),
     (0.680, 0.520, 0.430), (0.680, 0.320, 0.306), (0.680, 0.000, 0.290)],
    [(1.050, 0.000, 1.306), (1.050, 0.220, 1.288), (1.050, 0.430, 1.206), (1.050, 0.532, 1.060), (1.040, 0.604, 0.680),
     (1.000, 0.572, 0.440), (0.960, 0.350, 0.284), (0.930, 0.000, 0.264)],
    # the bulge of the cheek muscle, then the rear edge of the gill cover, swept forward to the throat
    [(1.400, 0.000, 1.430), (1.410, 0.225, 1.412), (1.430, 0.446, 1.322), (1.460, 0.572, 1.150), (1.440, 0.655, 0.735),
     (1.360, 0.622, 0.468), (1.240, 0.372, 0.280), (1.150, 0.000, 0.256)],
    [(1.780, 0.000, 1.564), (1.800, 0.225, 1.546), (1.860, 0.456, 1.448), (1.950, 0.602, 1.245), (1.960, 0.690, 0.790),
     (1.800, 0.654, 0.490), (1.560, 0.385, 0.274), (1.400, 0.000, 0.246)],
]
STEP = (0.0, 0.0, 0.012, 0.040, 0.054, 0.046, 0.016, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.10, 0.27, 0.40, 0.53], [0.596, 0.555, 0.508, 0.466])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.006, 0)], axis=1)
    # the flesh of the tail thins out to nothing between the rays, reaching further along the two lobes
    end = section(JOINTS[3], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.18
    end[:, 2] += (0.22, 0.21, 0.17, 0.12, 0.10, 0.13, 0.18, 0.22)
    return [
        *head,
        shoulder,
        section([2.30, 2.30, 2.32, 2.36, 2.36, 2.28, 2.14, 2.06], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.60, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(4.90, BODY_SHAPE),
        section(5.55, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        section(6.60, TAIL_SHAPE),
        section(JOINTS[3], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 7, 10, 12, 15, 17
EYE = dict(d=0.850, y=0.842, radius=0.116)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (440, 2), "adipose": (440, 68), "pelvic": (440, 106), "caudal": (411, 144), "anal": (2, 146), "pectoral": (142, 146),
          "jaw": (214, 146), "eye": (4, 4), "barbel": (2, 200), "mouth": (250, 146), "gills": (260, 146), "lip": (270, 146)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count, start=0.0):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(start * arc[-1], arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Dorsal: a spine and six or seven soft rays, short at the base, tall and pointed.
    bases = np.linspace(2.30, 2.86, 8)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(2.625, 2.440), (2.700, 2.545), (2.790, 2.470), (2.885, 2.300), (2.960, 2.110), (3.000, 1.940), (2.990, 1.830)], 8))]
    # Anal: 26 rays, the outer edge an even curve.
    bases = np.linspace(4.22, 6.10, 26)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(4.32, 0.235), (4.52, 0.130), (4.78, 0.045), (5.06, 0.004), (5.34, 0.006), (5.62, 0.066), (5.88, 0.180), (6.10, 0.325), (6.25, 0.470), (6.28, 0.575)], 26))]
    # Adipose fin: a fleshy lobe without rays, its rear free over the back.
    bases = np.linspace(5.48, 5.98, 9)
    adipose = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(5.62, 1.650), (5.84, 1.735), (6.06, 1.770), (6.20, 1.730), (6.27, 1.625), (6.26, 1.505), (6.18, 1.415), (6.06, 1.385)], 9))]

    # Tail fin: deeply forked, the lobes long, their tips a little rounded.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    knots = [0.0, 0.12, 0.28, 0.44, 0.60, 0.74, 0.85, 0.93, 1.0]
    reach = np.interp(share, knots, [7.29, 7.35, 7.55, 7.73, 7.86, 7.95, 8.00, 7.97, 7.79])
    height = np.interp(share, knots, [0.0, 0.095, 0.245, 0.395, 0.545, 0.675, 0.775, 0.830, 0.815])
    height = np.where(spread > 0, height * 1.03, height)
    caudal = [((7.02 - 0.32 * abs(s) ** 3, AXIS + 0.325 * s), (r, AXIS + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.70, 0.200), (0.82, 0.175), (0.88, 0.080), (0.84, -0.050), (0.74, -0.180), (0.60, -0.280), (0.44, -0.320), (0.30, -0.290)], 10)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.095, -0.095, 10), pectoral_tips)]
    pelvic_tips = along_contour([(0.46, 0.150), (0.60, 0.150), (0.68, 0.080), (0.69, -0.030), (0.63, -0.140), (0.51, -0.210), (0.36, -0.215)], 8)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.075, -0.075, 8), pelvic_tips)]
    return {
        # from the last ray to the first: where the short front rays overlap the next ones, the longer ray counts
        "dorsal": Fin(dorsal, [0, 2, 4, 7], embed=0.10),
        "anal": Fin(anal, [0, 4, 9, 14, 19, 25], embed=0.10),
        "adipose": Fin(adipose, [0, 3, 5, 8], embed=0.12),
        "caudal": Fin(caudal, [0, 3, 7, 10, 13, 17, 20], embed=0.14, pad=0.02),
        "pectoral": Fin(pectoral, [0, 3, 6, 9], embed=0.12),
        "pelvic": Fin(pelvic, [0, 3, 7], embed=0.10),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are held out like
# wings, the leading edge a little higher.
PECTORAL_ORIGIN = np.array([0.545, 0.430, z(1.990)])
PECTORAL_ALONG = unit([0.64, -0.12, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.58, 0.55, -0.60]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.205, 0.300, z(3.480)])
PELVIC_ALONG = unit([0.42, -0.30, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.50, -0.50]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. Its tip lies behind that of the snout.
JAW = [(0.145, 0.240, 0.588, 0.508), (0.270, 0.394, 0.556, 0.428), (0.400, 0.456, 0.506, 0.362), (0.570, 0.522, 0.462, 0.306)]

# Barbels of the right side, as points (d, x, y) from root to tip, and their width there: the long one at the
# corner of the mouth, two under the chin, one at the rear nostril. The width is more than the real one,
# or they would vanish; it is a flat pair of crossed strips.
BARBELS = {
    "maxillary": ([(0.450, 0.445, 0.515), (0.740, 0.640, 0.440), (1.180, 0.790, 0.310), (1.660, 0.890, 0.180), (2.120, 0.945, 0.085)], (0.095, 0.080, 0.062, 0.046, 0.026)),
    "chin_outer": ([(0.430, 0.285, 0.375), (0.520, 0.325, 0.190), (0.690, 0.365, 0.030)], (0.050, 0.042, 0.026)),
    "chin_inner": ([(0.350, 0.120, 0.400), (0.420, 0.135, 0.240), (0.540, 0.155, 0.110)], (0.046, 0.038, 0.024)),
    "nasal": ([(0.330, 0.200, 0.930), (0.290, 0.240, 1.110), (0.300, 0.290, 1.260)], (0.050, 0.042, 0.026)),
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
    for strip in range(2 if crossed else 1):
        rows = []
        for i in stations:
            ahead = unit(course[i])
            level = unit(np.cross(ahead, (0.15, 1, 0.1) if name == "maxillary" else (0.3, 0, 1)))
            upright = np.cross(level, ahead)
            if crossed and name == "maxillary":
                across = (level, upright)[strip]
            else:  # both strips aslant catch the same light, so that no stripes show along the barbel
                across = unit(level + upright * (1, -1)[strip])
            rows.append([((points[i] + w * wide * across) * flip, (x + arc[i] * DENSITY, y + 3 * np.sign(w)), (arc[i] / arc[-1], np.sign(w), list(BARBELS).index(name)))
                         for w in (-widths[i] / 2, widths[i] / 2)])
        for (a, b), (c, e) in zip(rows, rows[1:]):
            quad = [a, c, e, b]
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0.3 * side, 1, -0.2), island="barbel", attrs=[k for _, _, k in quad],
                     mirrored=mirrored or side < 0 or strip > 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.90, 0))
    body = model.bone("body", "root", (0, 0.90, z(2.4)))
    trunk = model.bone("middle", "body", middle(JOINTS[0]))
    rear = model.bone("rear", "middle", middle(JOINTS[1]))
    tail = model.bone("tail", "rear", middle(JOINTS[2]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[3]))
    jaw = model.bone("jaw", "body", (0, 0.45, z(0.56)))
    model.bone("dorsal_fin_1", "body", (0, top(2.30), z(2.30)))
    model.bone("adipose_fin", "rear", (0, top(5.48), z(5.48)))
    model.bone("anal_fin", "rear", (0, bot(4.22), z(4.22)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "middle", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)
    d, x, y = BARBELS["maxillary"][0][0]
    model.bone("barbel_left", "body", (-x, y, z(d)))
    model.bone("barbel_right", "body", (x, y, z(d)))
    model.bone("chin_barbels", "jaw", (0, 0.40, z(0.40)))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_MIDDLE else trunk if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:  # underside of the snout in front of the lower jaw, then the palate
            mesh.add(points, patch("lip" if i == 0 else "mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 1 <= k <= 6:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    tip = {j: (loft.rings[0][j], loft.flat[0][min(j, LIP)], j, loft.girth[0][j]) for j in range(POINTS)}
    for name, j, (d, x, y) in (("n0", 0, (0.0, 0.0, 0.692)), ("n1", 1, (0.009, 0.130, 0.688)), ("n2", 2, (0.050, 0.240, 0.672))):
        tip[name] = np.array([x, y, z(d)]), (loft.flat[0][j] + loft.flat[0][LIP]) / 2, (j + LIP) / 2, (loft.girth[0][j] + loft.girth[0][LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, "n1", "n0"), (1, 2, "n2", "n1"), (2, 3, 4, "n2"), ("n0", "n1", 6, 7), ("n1", "n2", 5, 6), ("n2", 4, 5)):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint
    # bends, so it reaches further forward the wider the body is. It narrows only as much as a bend of 20 degrees
    # needs: a steeper one would catch other light than the flank and show as a stripe.
    for index, mesh, slope in ((FIRST_MIDDLE, trunk, 0.29), (FIRST_REAR, rear, 0.19), (FIRST_TAIL, tail, 0.21), (FIRST_CAUDAL, caudal, 0.20)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.03 + 0.37 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a shallow trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.06 if d < 0.2 else 0.0
        return [(0, lip + 0.015, z(d)), (w, lip - 0.002, z(d + sweep)), (0.92 * w, chin + 0.46 * depth, z(d + sweep)), (0.56 * w, chin + 0.09 * depth, z(d + 0.4 * sweep)), (0, chin, z(d))]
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
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0], 0) + chin_corner + (5, 0) for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # Barbels.
    for name, side in (("right", 1), ("left", -1)):
        add_barbel(model.mesh(f"barbel_{name}"), "maxillary", side)
        add_barbel(model.mesh("chin_barbels"), "chin_outer", side)
        add_barbel(model.mesh("chin_barbels"), "chin_inner", side)
        add_barbel(body, "nasal", side, crossed=False)

    # Eyes: a low eight-sided dome on the side of the head, looking where that face looks.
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
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.034) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "adipose_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.3, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0085)
    # From afar one strip is enough for a barbel, a little wider; the small ones at the nose vanish.
    model.far["chin_barbels"] = Mesh()
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        add_barbel(far, "maxillary", side, crossed=False, stations=(0, 2, 4), wide=1.4, mirrored=True)
        add_barbel(model.far["chin_barbels"], "chin_outer", side, crossed=False, stations=(0, 2), wide=1.4, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.08, 0.18, 0.29, 0.40, 0.52, 0.63, 0.74, 0.84, 1.00],
                 [(74, 73, 62), (82, 83, 73), (98, 102, 98), (126, 135, 141), (160, 169, 173), (193, 198, 196), (215, 217, 209), (231, 232, 221), (240, 240, 231), (252, 251, 246)])
DARK = (52, 56, 60)
LATERAL = ([1.98, 2.6, 3.3, 4.3, 5.3, 6.3, 7.2], [1.17, 1.235, 1.225, 1.140, 1.035, 0.975, 0.970])


def spots():
    """The spots of one flank: d, share of the girth, radius, how drawn out, slant, strength. Mostly tiny, uneven in
    size and distance, somewhat denser on the rear half, none on the belly."""
    found, i = [], 0
    while len(found) < 40:
        chance = [float(paintkit.cell_random(i, 7, seed)) for seed in range(40, 49)]
        i += 1
        d, t = 2.16 + 4.35 * chance[0] ** 0.80, 0.36 + 0.31 * (chance[1] + chance[2] - 1)
        radius = 0.013 + 0.024 * chance[3] ** 2.6
        if t > 0.12 and all(np.hypot(d - e[0], (t - e[1]) * 2.0) > 0.09 + 0.16 * chance[4] for e in found):
            found.append((d, t, radius, 1.0 + 0.9 * chance[5], np.pi * chance[6], 0.50 + 0.32 * chance[7]))
    return found


def half_girth(d):
    """Length of the skin from the middle of the back to the middle of the belly."""
    stations = [2.0, 2.4, 3.0, 3.6, 4.25, 4.9, 5.55, 6.15, 6.6, 7.0]
    lengths = [np.sum(np.hypot(*np.diff(section(at, BODY_SHAPE)[:, :2], axis=0).T)) for at in stations]
    return np.interp(d, stations, lengths)


def mottling(d, y):
    """Soft clouds in the naked skin, hardly darker than their surroundings."""
    return 0.075 * (noise(d * 4.5, y * 6, 4) - 0.5) + 0.05 * (noise(d * 11, y * 13, 9) - 0.5)


def tail_root(d, y):
    """Colour of the skin where it runs out over the tail fin. The painters of both use it, so no edge shows."""
    colour = ramp((y - AXIS) / 0.42, [-1.0, -0.5, 0.0, 0.5, 1.0], [(128, 130, 124), (136, 139, 136), (124, 130, 132), (104, 110, 112), (84, 87, 82)])
    return colour * (1 + mottling(d, y))[..., None]


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2

    # Ground: naked, wet skin, so nothing but wide soft gradients. The edge to the white belly runs in slow waves.
    wave = 0.050 * (noise(d * 1.9, t * 3, 1) - 0.5) + 0.018 * (noise(d * 6, t * 6, 2) - 0.5)
    # The tail has no white belly: towards it the colours of the flank reach further down.
    place = t * np.interp(d, [3.6, 5.0, 6.4], [1.0, 0.92, 0.76]) + wave * step(0.2, 0.5, t)
    colour = ramp(np.clip(place, 0, 1), *BACK_TO_BELLY)
    # olive on the back and shoulders, a breath of yellow above the pectoral fin, a hint of blue on the upper flank only
    cloud = noise(d * 1.6 + t * 2, t * 3.4, 3)
    colour = mix(colour, (94, 88, 60), 0.46 * step(0.26, 0.10, t) * step(0.15, 0.75, cloud) * step(5.4, 3.0, d))
    colour = mix(colour, (176, 172, 142), 0.34 * step(1.0, 0.2, np.hypot((d - 2.35) / 0.65, (t - 0.42) / 0.15)))
    colour = mix(colour, (116, 134, 156), 0.26 * step(2.6, 4.2, d) * step(0.16, 0.26, t) * step(0.46, 0.34, t))
    colour *= (1 + 0.07 * (cloud - 0.5) + mottling(d, y))[..., None]

    # The sheen of wet skin: a broad pale band high on the flank, and a darker ridge on the back.
    colour = mix(colour, (204, 209, 206), 0.20 * step(0.16, 0.0, np.abs(t - 0.42 - 0.02 * (noise(d * 1.4, 5, 5) - 0.5))) * (0.6 + 0.4 * noise(d * 1.1, 3, 6)))
    colour *= np.interp(k, [0.0, 0.5, 1.5, 3.0, 4.0, 5.0, 6.0, 7.0], [0.86, 0.94, 1.0, 1.0, 1.02, 1.05, 1.04, 1.0])[..., None]

    # The lateral line is a fine dark thread with a pale edge.
    line = np.interp(d, *LATERAL)
    on_line = (d > 1.98) & (d < 7.12)
    colour = mix(colour, (88, 92, 92), 0.34 * step(0.018, 0.004, np.abs(y - line)) * on_line)
    colour = mix(colour, (222, 224, 216), 0.16 * step(0.018, 0.004, np.abs(y - line + 0.022)) * on_line)

    girth = half_girth(d)
    ragged = 0.030 * (noise(d * 26, t * girth * 26, 12) - 0.5)
    for at, share, radius, drawn, slant, strength in spots():
        p, q = d - at, (t - share) * girth
        off = np.hypot((p * np.cos(slant) + q * np.sin(slant)) / drawn, q * np.cos(slant) - p * np.sin(slant)) + ragged * min(1.0, radius / 0.02)
        colour = mix(colour, DARK, strength * step(radius + 0.012, radius - 0.006, off))

    # Where fins stand on the body: darker skin along the base.
    colour *= (1 - 0.10 * step(0.05, 0.0, t) * step(2.15, 2.4, d) * step(3.1, 2.8, d) - 0.14 * step(0.06, 0.0, t) * step(5.3, 5.6, d) * step(6.2, 5.9, d))[..., None]
    colour = mix(colour, (140, 143, 138), 0.55 * step(0.11, 0.01, 1 - t) * step(4.05, 4.60, d) * step(6.50, 5.90, d))
    colour = mix(colour, (232, 208, 204), 0.55 * step(1.0, 0.4, np.hypot((d - 2.02) / 0.20, (y - 0.43) / 0.12)))
    # the stalk of the tail darkens into the fin
    colour = mix(colour, tail_root(d, y), step(6.20, 6.95, d + 0.10 * (noise(d * 7, t * 9, 8) - 0.5)))
    # Just before the tail fin the flesh still has an upper and a lower side, which catch more and less light than
    # the flat skin behind them: evened out here.
    even = step(FIRST_CAUDAL - 1, FIRST_CAUDAL - 0.6, ring) * step(FIRST_CAUDAL, FIRST_CAUDAL - 0.06, ring)
    colour *= (1 + 0.28 * even * step(4.8, 5.6, k) - 0.24 * even * step(1.5, 0.7, k))[..., None]
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.32 * step(0.26, 0.02, behind) * step(1.4, 2.4, k) * step(6.4, 5.4, k))[..., None]

    # The gill cover takes on the colours of the shoulder behind it.
    head = mix(paint_head(x, y, d, k, ring, t), colour, 0.65 * step(GILL_RING - 1.0, GILL_RING - 0.3, ring))
    return np.where((ring <= GILL_RING)[..., None], gill_edge(head, y, k, ring), colour)


def gill_edge(head, y, k, ring):
    """The pale membrane along the rear edge of the gill cover, and its folds on the throat."""
    rim = GILL_RING - ring
    side = step(1.8, 2.8, k) * step(6.8, 5.8, k)
    head = mix(head, (238, 238, 230), 0.42 * side * step(0.24, 0.08, rim) * step(1.18, 0.95, y))
    head *= (1 - 0.05 * side * step(0.13, 0.03, np.abs(rim - 0.36)))[..., None]
    for at in (0.60, 0.85):
        head *= (1 - 0.08 * step(0.08, 0.02, np.abs(rim - at)) * step(4.8, 5.4, k) * step(7.0, 6.4, k))[..., None]
    return head


def paint_head(x, y, d, k, ring, t):
    """Slate and olive above, a white lower face and throat, the edge between them soft and slanting from the
    corner of the mouth to the gill cover. The bones hardly show under the skin."""
    crown = np.interp(d, [0.0, 0.17, 0.34, 0.53, 0.68, 1.05, 1.40, 1.80, 2.0], [0.775, 0.888, 0.986, 1.07, 1.146, 1.306, 1.43, 1.57, 1.62])
    pale = np.interp(d, [0.0, 0.40, 0.60, 1.0, 1.5, 1.95], [0.44, 0.44, 0.47, 0.56, 0.60, 0.60]) + 0.05 * (noise(d * 4, y * 3, 21) - 0.5)
    share = (y - pale) / (crown - pale)   # 0 where the white begins, 1 on the crown
    head = ramp(share, [-0.22, 0.0, 0.14, 0.30, 0.50, 0.74, 1.0],
                [(250, 250, 244), (236, 237, 228), (212, 214, 206), (174, 180, 178), (136, 143, 144), (99, 102, 96), (76, 76, 65)])
    cloud = noise(d * 3.2, t * 5, 22)
    head = mix(head, (96, 90, 62), 0.44 * step(0.52, 0.85, share) * step(0.25, 0.8, cloud))
    head *= (1 + 0.08 * (cloud - 0.5) + 0.05 * (noise(d * 9, t * 14, 23) - 0.5))[..., None]
    # the snout is darker, down to its lip
    head = mix(head, (90, 95, 94), 0.60 * step(0.42, 0.10, d) * step(-0.05, 0.25, share))

    # From the corner of the mouth a dark band runs up under the eye; the root of the long barbel lies in it.
    band, _ = paintkit.polyline_distance(d, y, [(0.16, 0.66), (0.42, 0.56), (0.62, 0.55), (0.80, 0.60)])
    head = mix(head, (76, 80, 80), 0.58 * step(0.075, 0.020, band) * step(0.88, 0.60, d) * (k > 2.4))
    head = mix(head, (66, 68, 68), 0.60 * step(0.050, 0.006, np.abs(y - mouth(d) - 0.012)) * (d < 0.60) * (k > 3))

    # Relief: the muscle of the cheek and a shallow groove behind it.
    cheek = step(1.0, 0.15, np.hypot((d - 1.22) / 0.42, (y - 0.80) / 0.34))
    head = mix(head, (200, 203, 197), 0.24 * cheek)
    groove, _ = paintkit.polyline_distance(d, y, [(1.62, 1.22), (1.66, 0.95), (1.60, 0.70), (1.46, 0.50), (1.26, 0.38)])
    head *= (1 - 0.05 * step(0.10, 0.012, groove) + 0.03 * step(0.13, 0.07, groove) * step(0.04, 0.07, groove))[..., None]

    # The eye sits in a dark ring, paler skin below it. Nostrils.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (208, 211, 204), 0.32 * step(2.0, 1.2, socket) * step(0.80, 0.70, y))
    head = mix(head, (66, 69, 70), 0.55 * step(1.30, 1.10, socket))
    for at_d, at_x, size in ((0.165, 0.180, 0.022), (0.335, 0.205, 0.030)):
        head = mix(head, (28, 32, 42), 0.88 * (np.hypot(d - at_d, x - at_x) < size * 1.15) * (y > 0.7))
    return head


def paint_jaw(attrs):
    """White like the throat, a little darker towards the lip and at the tip, which looks forward into the light."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 4.0], [(178, 176, 167), (206, 205, 196), (228, 227, 218), (244, 243, 236), (250, 249, 243)])
    colour = mix(colour, (164, 163, 155), 0.80 * step(0.55, 0.20, d) * step(3.6, 1.6, k))
    colour *= (1 - 0.30 * step(0.46, 0.22, d) * step(3.8, 2.4, k))[..., None]
    colour = mix(colour, (112, 111, 105), step(0.38, 0.23, d) * np.interp(k, [1, 4], [0.45, 0.90]))
    return colour * (1 + 0.05 * (noise(d * 7, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """Silver iris with a dusky top, a bright ring round the black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.5, 0.9], [(204, 212, 212), (182, 191, 195), (138, 146, 152), (96, 104, 114)])
    colour = np.where((radius < 0.64)[..., None], (226, 214, 172), colour)
    colour = np.where((radius < 0.55)[..., None], (12, 14, 22), colour)
    colour = np.where((radius > 0.92)[..., None], (42, 48, 60), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.09)[..., None], (246, 250, 252), colour)
    return colour, radius <= 1.0


def paint_barbel(attrs):
    """The long ones blackish from a slate root; those of the chin white at the root and dusky towards the tip."""
    s, w, kind = attrs[..., 0], attrs[..., 1], np.rint(attrs[..., 2])
    long = ramp(s, [0.0, 0.10, 0.30, 1.0], [(80, 85, 86), (60, 63, 66), (44, 46, 50), (34, 35, 39)])
    chin = ramp(s, [0.0, 0.25, 0.60, 1.0], [(188, 186, 178), (158, 157, 151), (116, 117, 115), (82, 84, 86)])
    colour = np.where((kind == 0)[..., None], long, np.where((kind == 3)[..., None], long * 0.95, chin))
    return colour * np.where(kind == 0, 1.10 - 0.16 * step(0.0, 0.7, -w), 1.0)[..., None]


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rounded(m, depth):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def membrane(m, colours, seed, rays=(65, 69, 74), strength=0.42, thickness=0.0085, branch=0.5):
    """Dusky slate, darkest along the outer edge, with darker rays that split in two."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 0.84, 1.0], colours)
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & (m.gap > 0.055)
    return mix(colour, rays, strength * ((m.ray < thickness) | twig) * step(0.0, 0.12, m.along))


def spine(p, q, fin, colour, alpha, tint, half=0.020):
    """The stout bony ray in front."""
    off, along = paintkit.segment_distance(p, q, *fin.rays[0])
    hit = off < half * (1 - 0.45 * along)
    return mix(colour, ramp(along, [0.0, 0.6, 1.0], tint), 0.90 * hit), alpha | hit


def paint_dorsal(m, p, q, fin):
    colour = membrane(m, [(123, 129, 135), (131, 138, 145), (116, 123, 130), (82, 87, 93), (57, 61, 65)], 41, branch=2)
    return spine(p, q, fin, colour, rounded(m, 0.05), [(122, 127, 132), (105, 110, 115), (68, 72, 77)])


def paint_anal(m, p, q, fin):
    return membrane(m, [(185, 193, 200), (162, 170, 179), (129, 137, 145), (86, 91, 98), (58, 61, 66)], 51, strength=0.34), rounded(m, 0.03)


def paint_adipose(m, p, q, fin):
    """Flesh without rays: slate like the back, dark towards its free end, with a thin pale hem."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(94, 100, 102), (103, 109, 113), (75, 80, 84), (55, 58, 62)])
    colour = mix(colour, (50, 53, 56), 0.45 * step(0.5, 0.9, m.position) * step(0.2, 0.6, m.along))
    colour *= (1 + 0.10 * (noise(p * 7, q * 7, 61) - 0.5))[..., None]
    return mix(colour, (142, 147, 152), 0.40 * (m.along > 0.93)), m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    colour = membrane(m, [(117, 123, 131), (119, 126, 134), (114, 121, 129), (84, 89, 96), (55, 59, 63)], 71, strength=0.34, branch=2)
    # the skin of the stalk runs out over the first quarter of the fin, further along the lobes
    colour = mix(colour, tail_root(p, q), step(0.42, 0.06, p - 7.04 - 0.12 * np.minimum(1.0, np.abs(q - AXIS) / 0.42)))
    edge = np.minimum(m.position, 1 - m.position)
    return mix(colour, (53, 57, 61), 0.55 * step(0.07, 0.02, edge)), rounded(m, 0.035)


def paint_pectoral(m, p, q, fin):
    colour = membrane(m, [(172, 174, 175), (129, 134, 138), (101, 106, 111), (72, 76, 81), (55, 58, 62)], 81)
    return spine(p, q, fin, colour, rounded(m, 0.05), [(233, 230, 227), (210, 211, 212), (133, 138, 142)], 0.026)


def paint_pelvic(m, p, q, fin):
    colour = membrane(m, [(210, 211, 212), (160, 164, 167), (121, 126, 131), (87, 92, 97), (65, 69, 73)], 91)
    return mix(colour, (216, 217, 218), 0.55 * step(0.10, 0.04, m.position)), rounded(m, 0.05)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "adipose": paint_adipose, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda attrs: paint_skin(None, attrs)), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (122, 106, 104)), ("gills", (112, 114, 110)), ("lip", (150, 150, 144))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Close above the bottom: the pectoral fins stroke slowly, the barbels feel about, each in its own time.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("middle", 0.9, 30), ("rear", 1.8, 75), ("tail", 3.0, 120), ("caudal_fin", 4.5, 170)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 2, l + 80), s * (-4 + 9 * sine(phase, 2, l)), s * (2 + 11 * sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 5 * sine(phase, 1, l + 60)))
    idle.rotate("barbel_right", lambda phase: (4 * sine(phase, 1, 40) + 3 * sine(phase, 2, 200), -5 + 9 * sine(phase, 1, 0) + 3 * sine(phase, 3, 70), 0))
    idle.rotate("barbel_left", lambda phase: (5 * sine(phase, 1, 230) + 2 * sine(phase, 3, 20), 4 + 8 * sine(phase, 1, 130) + 4 * sine(phase, 2, 310), 0))
    idle.rotate("chin_barbels", lambda phase: (7 * sine(phase, 2, 100), 3 * sine(phase, 1, 250), 4 * sine(phase, 1, 20)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 1, 100), -3 * sine(phase, 1, 160)))
    idle.rotate("adipose_fin", lambda phase: (0, 2 * sine(phase, 1, 130), 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 1.3 beats a second. The wave starts right behind the head and grows evenly to the tail.
    swim = animkit.Clip(0.76, 19)
    animkit.yaw_wave(swim, [("body", -2.6, 0), ("middle", 5.0, 35), ("rear", 8.0, 85), ("tail", 11.0, 140), ("caudal_fin", 13.0, 200)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (14 + 2.5 * sine(phase, 1, l)), s * (3 + 3 * sine(phase, 1, l + 60))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, 0, s * (3 + 2 * sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (3 + 2 * sine(phase, 1, l + 30), s * 7 + 5 * sine(phase, 1, 150), 0))
    swim.rotate("chin_barbels", lambda phase: (22 + 3 * sine(phase, 1, 60), 4 * sine(phase, 1, 160), 0))
    swim.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 1, 120), -4 * sine(phase, 1, 150)))
    swim.rotate("adipose_fin", lambda phase: (0, 3 * sine(phase, 1, 140), 0))
    clips["swim"] = swim

    # Fleeing: the whole fish whips, the barbels lie along the body, the dorsal fin is folded.
    dart = animkit.Clip(0.18, 9)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("middle", 8.5, 30), ("rear", 13.0, 80), ("tail", 17.0, 130), ("caudal_fin", 19.0, 190)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 32, sign * -6))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 18, 0))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (3, s * 13 + 2 * sine(phase, 1, 150), 0))
    dart.hold("chin_barbels", "rotation", (46, 0, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.42, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.6, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.24 + 0.06 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 8), ("middle", -10), ("rear", -14), ("tail", -17), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    # the barbels are limp: the lower one is pressed on the head, the upper one falls across it
    flop.rotate("barbel_left", lambda phase: (0, -14 + 3 * curl(phase), 0))
    flop.rotate("barbel_right", lambda phase: (0, 14 + 6 * curl(phase), 0))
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
