"""Black bullhead (Ameiurus melas): model, texture and animations.

    python tools/species/black_bullhead.py            writes the three asset files
    python tools/species/black_bullhead.py --layout   writes a texture that shows the layout instead

An adult of 26 cm total length at real size: 16 units to the block, so 4.16 units from the snout to the
end of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's
origin, with the belly at 0.2. The outline and the fins are measured on photographs taken exactly from the
side, the width on one from above; the trunk is deeper than on those slender young ones, as on grown fish.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "black_bullhead"
WIDTH, HEIGHT = 512, 256
DENSITY = 112       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 190
LENGTH = 4.16


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. The back rises in one line
# from the snout to a hump at the dorsal fin; behind the belly the body gets narrow quickly, but stays deep.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.95, 1.000, 0.203, 0.440),
    (1.28, 1.092, 0.200, 0.412),
    (1.76, 1.068, 0.208, 0.338),
    (2.30, 1.000, 0.255, 0.250),
    (2.64, 0.945, 0.318, 0.194),
    (2.96, 0.868, 0.374, 0.140),
    (3.24, 0.828, 0.386, 0.092),
    (3.48, 0.846, 0.366, 0.024),
])
JOINTS = (1.76, 2.96, 3.48)     # body | rear | tail | caudal fin
AXIS = 0.606                    # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The belly is broad and flat in
# front, the tail an upright oval.
BODY_SHAPE = [(0.36, 0.028), (0.68, 0.125), (0.905, 0.305), (1.00, 0.590), (0.90, 0.800), (0.55, 0.955)]
TAIL_SHAPE = [(0.42, 0.040), (0.74, 0.150), (0.93, 0.320), (1.00, 0.550), (0.92, 0.740), (0.58, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. It is broad and flat, the snout a wide
# arc in plan with the mouth at its very end. Between points 3 and 4 lies the side that carries the eye. Rings 0
# and 1 are the upper jaw.
HEAD = [
    [(0.026, 0.000, 0.560), (0.032, 0.100, 0.555), (0.062, 0.195, 0.538), (0.108, 0.258, 0.505), (0.122, 0.268, 0.426),
     (0.080, 0.175, 0.421), (0.036, 0.088, 0.418), (0.026, 0.000, 0.418)],
    [(0.140, 0.000, 0.628), (0.145, 0.112, 0.622), (0.160, 0.222, 0.600), (0.195, 0.305, 0.560), (0.205, 0.324, 0.402),
     (0.205, 0.215, 0.401), (0.205, 0.108, 0.401), (0.205, 0.000, 0.401)],
    # corner of the mouth: the last points are the lower jaw
    [(0.300, 0.000, 0.716), (0.300, 0.122, 0.709), (0.300, 0.242, 0.682), (0.300, 0.330, 0.632), (0.300, 0.366, 0.376),
     (0.300, 0.330, 0.306), (0.300, 0.200, 0.262), (0.300, 0.000, 0.252)],
    [(0.490, 0.000, 0.812), (0.490, 0.130, 0.804), (0.490, 0.260, 0.772), (0.490, 0.358, 0.712), (0.490, 0.406, 0.430),
     (0.480, 0.375, 0.312), (0.460, 0.225, 0.236), (0.440, 0.000, 0.225)],
    # the bulge of the cheek muscle, then the rear edge of the gill cover, swept forward to the throat
    [(0.760, 0.000, 0.924), (0.765, 0.136, 0.914), (0.775, 0.280, 0.868), (0.790, 0.386, 0.780), (0.780, 0.440, 0.505),
     (0.740, 0.412, 0.328), (0.680, 0.246, 0.219), (0.640, 0.000, 0.207)],
    [(0.930, 0.000, 0.994), (0.940, 0.138, 0.983), (0.970, 0.290, 0.932), (1.010, 0.402, 0.822), (1.015, 0.456, 0.545),
     (0.940, 0.430, 0.345), (0.820, 0.256, 0.218), (0.740, 0.000, 0.203)],
]
STEP = (0.0, 0.0, 0.007, 0.022, 0.030, 0.026, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.03, 0.12, 0.205, 0.30], [0.420, 0.426, 0.402, 0.376])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail thins out to nothing between the rays
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.16
    end[:, 2] += (0.085, 0.088, 0.095, 0.100, 0.100, 0.098, 0.092, 0.085)
    return [
        *head,
        shoulder,
        section([1.28, 1.28, 1.29, 1.30, 1.30, 1.26, 1.20, 1.16], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.30, BODY_SHAPE),
        section(2.64, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.24, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 11, 13
EYE = dict(d=0.385, y=0.592, radius=0.060)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. The jaw begins lower, its inside shows a plain patch.
LAYOUT = {"skin": (2, 2), "dorsal": (432, 2), "adipose": (432, 66), "pelvic": (432, 98), "caudal": (397, 162), "anal": (2, 167), "pectoral": (128, 167),
          "jaw": (218, 131), "eye": (4, 4), "barbel": (2, 219), "mouth": (260, 167), "gills": (270, 167), "lip": (280, 167)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count, start=0.0):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(start * arc[-1], arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Dorsal: a spine and six soft rays, short at the base, high and rounded.
    bases = np.linspace(1.29, 1.62, 7)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(1.490, 1.400), (1.560, 1.495), (1.650, 1.510), (1.745, 1.450), (1.810, 1.340), (1.815, 1.230), (1.765, 1.150)], 7))]
    # Anal: 20 rays, the outer edge an even, full curve.
    bases = np.linspace(2.08, 2.92, 20)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(2.130, 0.170), (2.220, 0.090), (2.350, 0.030), (2.520, 0.006), (2.700, 0.012), (2.870, 0.052), (2.990, 0.120), (3.060, 0.205), (3.065, 0.290), (3.020, 0.345)], 20))]
    # Adipose fin: a fleshy lobe without rays, its rear free over the back.
    bases = np.linspace(2.50, 2.80, 9)
    adipose = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(2.580, 1.010), (2.700, 1.055), (2.820, 1.068), (2.910, 1.045), (2.955, 0.990), (2.940, 0.940), (2.885, 0.905)], 9))]

    # Tail fin: its rear edge nearly straight, only a little notched, the corners rounded.
    spread = np.linspace(-1, 1, 19)
    share = np.abs(spread)
    knots = [0.0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0]
    reach = np.interp(share, knots, [4.085, 4.090, 4.112, 4.138, 4.152, 4.140, 4.085, 3.990])
    height = np.interp(share, knots, [0.0, 0.062, 0.150, 0.236, 0.306, 0.356, 0.376, 0.368])
    caudal = [((3.450 - 0.13 * abs(s) ** 3, AXIS + 0.215 * s), (r, AXIS + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.400, 0.115), (0.470, 0.105), (0.510, 0.045), (0.495, -0.040), (0.440, -0.125), (0.360, -0.180), (0.260, -0.195), (0.180, -0.170)], 9)
    pectoral = [((0.0, q), tuple(1.1 * tip)) for q, tip in zip(np.linspace(0.056, -0.056, 9), pectoral_tips)]
    pelvic_tips = along_contour([(0.290, 0.090), (0.370, 0.090), (0.415, 0.045), (0.420, -0.020), (0.380, -0.090), (0.305, -0.130), (0.215, -0.130)], 8)
    pelvic = [((0.0, q), tuple(1.08 * tip)) for q, tip in zip(np.linspace(0.044, -0.044, 8), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 1, 3, 6], embed=0.055),
        "anal": Fin(anal, [0, 4, 9, 14, 19], embed=0.055, pad=0.015),
        "adipose": Fin(adipose, [0, 3, 5, 8], embed=0.065, pad=0.015),
        "caudal": Fin(caudal, [0, 2, 6, 9, 12, 16, 18], embed=0.075, pad=0.012),
        "pectoral": Fin(pectoral, [0, 2, 5, 8], embed=0.065, pad=0.015),
        "pelvic": Fin(pelvic, [0, 3, 7], embed=0.055, pad=0.015),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are held out like
# wings, the leading edge a little higher.
PECTORAL_ORIGIN = np.array([0.370, 0.315, z(1.030)])
PECTORAL_ALONG = unit([0.66, -0.13, 0.74])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.58, 0.55, -0.60]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.140, 0.236, z(1.690)])
PELVIC_ALONG = unit([0.46, -0.30, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.50, -0.50]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It is nearly as long as the upper one.
JAW = [(0.050, 0.200, 0.424, 0.362), (0.200, 0.316, 0.402, 0.292), (0.325, 0.392, 0.373, 0.240)]

# Barbels of the right side, as points (d, x, y) from root to tip, and their width there: the long one at the
# corner of the mouth, two under the chin, one at the rear nostril. The width is more than the real one,
# or they would vanish; it is a flat pair of crossed strips.
BARBELS = {
    "maxillary": ([(0.185, 0.300, 0.425), (0.330, 0.455, 0.385), (0.610, 0.590, 0.280), (0.940, 0.660, 0.155)], (0.064, 0.050, 0.037, 0.018)),
    "chin_outer": ([(0.240, 0.205, 0.300), (0.290, 0.245, 0.170), (0.400, 0.290, 0.050)], (0.034, 0.027, 0.015)),
    "chin_inner": ([(0.190, 0.085, 0.310), (0.225, 0.100, 0.200), (0.300, 0.115, 0.105)], (0.032, 0.025, 0.015)),
    "nasal": ([(0.195, 0.165, 0.600), (0.208, 0.205, 0.735), (0.250, 0.255, 0.860)], (0.036, 0.028, 0.015)),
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
    model.bone("root", None, (0, 0.60, 0))
    body = model.bone("body", "root", (0, 0.60, z(1.25)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.36, z(0.32)))
    model.bone("dorsal_fin_1", "body", (0, top(1.29), z(1.29)))
    model.bone("adipose_fin", "rear", (0, top(2.50), z(2.50)))
    model.bone("anal_fin", "rear", (0, bot(2.08), z(2.08)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "body", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)
    d, x, y = BARBELS["maxillary"][0][0]
    model.bone("barbel_left", "body", (-x, y, z(d)))
    model.bone("barbel_right", "body", (x, y, z(d)))
    model.bone("chin_barbels", "jaw", (0, 0.31, z(0.22)))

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
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:  # underside of the snout in front of the lower jaw, then the palate
            mesh.add(points, patch("lip" if i == 0 else "mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 1 <= k <= 6:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    tip = {j: (loft.rings[0][j], loft.flat[0][min(j, LIP)], j, loft.girth[0][j]) for j in range(POINTS)}
    for name, j, (d, x, y) in (("n0", 0, (0.0, 0.0, 0.482)), ("n1", 1, (0.007, 0.103, 0.480)), ("n2", 2, (0.042, 0.206, 0.474))):
        tip[name] = np.array([x, y, z(d)]), (loft.flat[0][j] + loft.flat[0][LIP]) / 2, (j + LIP) / 2, (loft.girth[0][j] + loft.girth[0][LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, "n1", "n0"), (1, 2, "n2", "n1"), (2, 3, 4, "n2"), ("n0", "n1", 6, 7), ("n1", "n2", 5, 6), ("n2", 4, 5)):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint
    # bends, so it reaches further forward the wider the body is. It narrows only as much as a bend of 20 degrees
    # needs: a steeper one would catch other light than the flank and show as a stripe.
    for index, mesh, slope in ((FIRST_REAR, rear, 0.24), (FIRST_TAIL, tail, 0.21), (FIRST_CAUDAL, caudal, 0.20)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.015 + 0.37 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a shallow trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.055 if d < 0.1 else 0.0
        return [(0, lip + 0.004, z(d)), (w, lip - 0.001, z(d + sweep)), (0.92 * w, chin + 0.46 * depth, z(d + sweep)), (0.56 * w, chin + 0.09 * depth, z(d + 0.4 * sweep)), (0, chin, z(d))]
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.006) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.017) for a in angles]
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

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.010)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0085)
    # From afar one strip is enough for a barbel, a little wider; the small ones at the nose vanish.
    model.far["chin_barbels"] = Mesh()
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        add_barbel(far, "maxillary", side, crossed=False, stations=(0, 1, 3), wide=1.4, mirrored=True)
        add_barbel(model.far["chin_barbels"], "chin_outer", side, crossed=False, stations=(0, 2), wide=1.4, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.08, 0.18, 0.29, 0.40, 0.52, 0.63, 0.74, 0.84, 1.00],
                 [(50, 47, 32), (57, 54, 34), (76, 72, 39), (107, 101, 48), (150, 139, 62), (182, 168, 78), (210, 195, 106), (233, 219, 146), (245, 236, 180), (242, 236, 198)])
LATERAL = ([1.02, 1.35, 1.80, 2.30, 2.90, 3.45], [0.745, 0.762, 0.735, 0.685, 0.628, 0.606])


def mottling(d, y):
    """Soft clouds in the naked skin, hardly darker than their surroundings."""
    return 0.10 * (noise(d * 8, y * 11, 4) - 0.5) + 0.07 * (noise(d * 21, y * 25, 9) - 0.5)


def tail_root(d, y):
    """Colour of the skin where it runs out over the tail fin: dusky, then the pale bar at the base of the rays. The
    painters of both use it, so no edge shows."""
    colour = ramp((y - AXIS) / 0.23, [-1.0, -0.5, 0.0, 0.5, 1.0], [(118, 108, 62), (106, 98, 54), (90, 83, 47), (72, 67, 40), (52, 49, 32)])
    bar = np.abs(d - 3.475 + 0.045 * ((y - AXIS) / 0.23) ** 2 - 0.014 * (noise(y * 14, 2, 77) - 0.5))
    colour = mix(colour, (190, 178, 126), 0.58 * step(0.062, 0.016, bar))
    return colour * (1 + mottling(d, y))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2

    # Ground: naked, wet skin, so nothing but wide soft gradients. The edge to the pale belly runs in slow waves.
    wave = 0.050 * (noise(d * 3.6, t * 3, 1) - 0.5) + 0.020 * (noise(d * 11, t * 6, 2) - 0.5)
    # Towards the tail the colours of the flank reach further down.
    place = t * np.interp(d, [1.7, 2.5, 3.3], [1.0, 0.90, 0.72]) + wave * step(0.2, 0.5, t)
    colour = ramp(np.clip(place, 0, 1), *BACK_TO_BELLY)
    cloud = noise(d * 3.0 + t * 2, t * 3.4, 3)
    colour = mix(colour, (84, 88, 42), 0.35 * step(0.12, 0.24, t) * step(0.60, 0.40, t) * step(0.30, 0.80, cloud))
    colour *= (1 + 0.10 * (cloud - 0.5) + mottling(d, y))[..., None]

    # The brassy sheen of wet skin: a broad band along the middle of the flank.
    sheen = step(0.17, 0.0, np.abs(t - 0.46 - 0.03 * (noise(d * 2.6, 5, 5) - 0.5)))
    colour = mix(colour, (206, 188, 96), 0.38 * sheen * (0.55 + 0.45 * noise(d * 2.2, 3, 6)) * step(3.3, 2.7, d))
    colour *= np.interp(k, [0.0, 0.5, 1.5, 3.0, 4.0, 5.0, 6.0, 7.0], [0.88, 0.95, 1.0, 1.06, 1.05, 1.05, 1.04, 1.0])[..., None]

    # The segments of the muscles show through the skin as faint chevrons, their points forward at the lateral line.
    line = np.interp(d, *LATERAL)
    chevron = (d - 0.55 * np.abs(y - line)) / 0.082
    fold = np.abs((chevron % 1.0) - 0.5) * 2
    where = step(1.35, 1.80, d) * step(3.30, 3.00, d) * step(0.14, 0.26, t) * step(0.72, 0.56, t)
    colour *= (1 - 0.15 * where * step(0.45, 0.95, fold))[..., None]

    # The lateral line is a fine dark thread with a pale edge.
    on_line = (d > 1.02) & (d < 3.36)
    colour = mix(colour, (58, 54, 32), 0.40 * step(0.011, 0.003, np.abs(y - line)) * on_line)
    colour = mix(colour, (212, 198, 120), 0.20 * step(0.011, 0.003, np.abs(y - line + 0.012)) * on_line)

    # A dusky shoulder behind the gill cover, above the pectoral fin.
    colour = mix(colour, (54, 50, 33), 0.55 * step(1.0, 0.25, np.hypot((d - 1.07) / 0.19, (y - 0.66) / 0.21)))
    # The shoulders are as dark as the head and lighten slowly.
    colour = mix(colour, (62, 58, 35), 0.50 * step(1.65, 1.02, d) * step(0.38, 0.20, t))
    # Where fins stand on the body: darker skin along the base.
    colour *= (1 - 0.16 * step(0.06, 0.0, t) * step(1.2, 1.35, d) * step(1.8, 1.6, d) - 0.16 * step(0.06, 0.0, t) * step(2.4, 2.55, d) * step(2.95, 2.8, d))[..., None]
    colour = mix(colour, (112, 103, 62), 0.50 * step(0.10, 0.01, 1 - t) * step(2.02, 2.25, d) * step(3.05, 2.80, d))
    # the stalk of the tail darkens before the fin
    colour = mix(colour, tail_root(d, y), step(3.02, 3.36, d + 0.06 * (noise(d * 13, t * 9, 8) - 0.5)))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * step(0.24, 0.02, behind) * step(1.4, 2.4, k) * step(6.4, 5.4, k))[..., None]

    # The gill cover takes on the colours of the shoulder behind it.
    head = mix(paint_head(x, y, d, k, ring, t), colour, 0.45 * step(GILL_RING - 0.8, GILL_RING - 0.2, ring))
    return np.where((ring <= GILL_RING)[..., None], gill_edge(head, y, k, ring), colour)


def gill_edge(head, y, k, ring):
    """The membrane along the rear edge of the gill cover, and its folds on the throat."""
    rim = GILL_RING - ring
    side = step(1.8, 2.8, k) * step(6.8, 5.8, k)
    head = mix(head, (66, 61, 38), 0.50 * side * step(0.30, 0.10, rim) * step(0.34, 0.50, y))
    head *= (1 - 0.10 * side * step(0.13, 0.03, np.abs(rim - 0.40)))[..., None]
    for at in (0.55, 0.85):
        head *= (1 - 0.09 * step(0.08, 0.02, np.abs(rim - at)) * step(4.8, 5.4, k) * step(7.0, 6.4, k))[..., None]
    return head


def paint_head(x, y, d, k, ring, t):
    """Blackish olive above, brassy cheeks, a yellow lower face and pale throat, the edges between them soft. The bones
    hardly show under the skin."""
    crown = np.interp(d, [0.0, 0.14, 0.30, 0.49, 0.76, 1.02], [0.545, 0.628, 0.716, 0.812, 0.924, 1.02])
    pale = np.interp(d, [0.0, 0.20, 0.35, 0.60, 0.80, 1.02], [0.385, 0.385, 0.385, 0.360, 0.345, 0.335]) + 0.03 * (noise(d * 8, y * 6, 21) - 0.5)
    share = (y - pale) / (crown - pale)   # 0 where the pale throat begins, 1 on the crown
    head = ramp(share, [-0.30, 0.0, 0.14, 0.30, 0.50, 0.74, 1.0],
                [(240, 232, 188), (222, 206, 128), (186, 168, 84), (138, 124, 58), (92, 84, 43), (60, 56, 34), (49, 46, 31)])
    cloud = noise(d * 6, t * 5, 22)
    head *= (1 + 0.14 * (cloud - 0.5) + 0.07 * (noise(d * 17, t * 14, 23) - 0.5))[..., None]
    # the snout is dark down to its lip, which is yellow
    head = mix(head, (62, 57, 34), 0.75 * step(0.34, 0.14, d) * step(0.445, 0.485, y))
    head = mix(head, (196, 178, 92), 0.80 * step(0.036, 0.018, np.abs(y - mouth(d) - 0.022)) * step(0.33, 0.27, d) * (k < 4.01))
    head = mix(head, (58, 50, 30), 0.60 * step(0.012, 0.003, np.abs(y - mouth(d))) * (d < 0.31) * (k > 3))

    # Relief: the muscle of the cheek and a shallow groove behind it.
    cheek = step(1.0, 0.15, np.hypot((d - 0.65) / 0.20, (y - 0.50) / 0.17))
    head = mix(head, (184, 160, 74), 0.34 * cheek)
    groove, _ = paintkit.polyline_distance(d, y, [(0.86, 0.80), (0.88, 0.62), (0.84, 0.45), (0.74, 0.32), (0.62, 0.25)])
    head *= (1 - 0.14 * step(0.050, 0.006, groove))[..., None]

    # The eye sits in a dark ring. Nostrils.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (40, 37, 26), 0.60 * step(1.38, 1.12, socket))
    for at_d, at_x, size in ((0.095, 0.120, 0.012), (0.185, 0.160, 0.015)):
        head = mix(head, (20, 18, 14), 0.85 * (np.hypot(d - at_d, x - at_x) < size * 1.15) * (y > 0.5))
    return head


def paint_jaw(attrs):
    """Yellow at the lip, whitish below."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 4.0], [(206, 188, 100), (218, 202, 118), (228, 214, 144), (238, 229, 180), (240, 232, 188)])
    colour = mix(colour, (108, 97, 56), 0.85 * step(0.20, 0.07, d) * step(4.6, 2.6, k))
    return colour * (1 + 0.07 * (noise(d * 13, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """A bright ring round the black pupil, the iris dusky outside it, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.5, 0.9], [(146, 140, 112), (122, 116, 90), (92, 86, 64), (62, 58, 42)])
    colour = np.where((radius < 0.74)[..., None], (226, 220, 190), colour)
    colour = np.where((radius < 0.54)[..., None], (12, 13, 16), colour)
    colour = np.where((radius > 0.92)[..., None], (36, 33, 24), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.10)[..., None], (246, 250, 252), colour)
    return colour, radius <= 1.0


def paint_barbel(attrs):
    """All of them black, those of the chin too: the mark against the yellow bullhead. Only the roots are paler."""
    s, w, kind = attrs[..., 0], attrs[..., 1], np.rint(attrs[..., 2])
    long = ramp(s, [0.0, 0.12, 0.35, 1.0], [(66, 60, 40), (46, 42, 32), (32, 30, 27), (24, 23, 23)])
    chin = ramp(s, [0.0, 0.18, 0.45, 1.0], [(104, 94, 62), (60, 55, 41), (38, 35, 31), (26, 25, 24)])
    colour = np.where(((kind == 0) | (kind == 3))[..., None], long, chin)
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


def membrane(m, colours, seed, rays=(150, 136, 94), strength=0.56, thickness=0.0065, branch=0.55):
    """Blackish skin between paler rays that split in two; the rays darken towards the edge."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 0.84, 1.0], colours)
    colour *= (1 + 0.12 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < thickness * 0.8) & (m.along > branch) & (m.gap > 0.045)
    return mix(colour, rays, strength * ((m.ray < thickness) | twig) * step(0.0, 0.12, m.along) * (1 - 0.45 * m.along))


def spine(p, q, fin, colour, alpha, tint, half=0.013):
    """The stout bony ray in front."""
    off, along = paintkit.segment_distance(p, q, *fin.rays[0])
    hit = off < half * (1 - 0.45 * along)
    return mix(colour, ramp(along, [0.0, 0.6, 1.0], tint), 0.90 * hit), alpha | hit


DUSK = [(96, 88, 55), (78, 72, 50), (60, 56, 43), (44, 41, 34), (33, 31, 28)]


def paint_dorsal(m, p, q, fin):
    return spine(p, q, fin, membrane(m, DUSK, 41), rounded(m, 0.04), [(94, 86, 54), (78, 71, 47), (48, 45, 34)])


def paint_anal(m, p, q, fin):
    return membrane(m, [(124, 114, 70), (88, 81, 54), (58, 54, 41), (40, 38, 32), (31, 30, 28)], 51), rounded(m, 0.04)


def paint_adipose(m, p, q, fin):
    """Flesh without rays: like the back, black towards its free end."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(56, 53, 34), (60, 56, 36), (45, 42, 31), (33, 31, 26)])
    colour *= (1 + 0.12 * (noise(p * 14, q * 14, 61) - 0.5))[..., None]
    return colour, m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    colour = membrane(m, [(90, 82, 51), (78, 72, 48), (62, 58, 43), (45, 42, 34), (32, 31, 28)], 71)
    colour = mix(colour, tail_root(p, q), step(0.27, 0.07, p - 3.50 + 0.06 * ((q - AXIS) / 0.23) ** 2))
    edge = np.minimum(m.position, 1 - m.position)
    return mix(colour, (36, 34, 28), 0.55 * step(0.07, 0.02, edge) * step(3.50, 3.60, p)), rounded(m, 0.035)


def paint_pectoral(m, p, q, fin):
    return spine(p, q, fin, membrane(m, DUSK, 81), rounded(m, 0.05), [(142, 129, 82), (112, 102, 66), (62, 57, 42)], 0.016)


def paint_pelvic(m, p, q, fin):
    return membrane(m, [(150, 138, 88), (98, 90, 60), (62, 58, 44), (42, 40, 34), (33, 32, 29)], 91), rounded(m, 0.05)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "adipose": paint_adipose, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (112, 90, 58)), ("gills", (58, 48, 34)), ("lip", (140, 124, 76))):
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
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 60), ("tail", 3.2, 115), ("caudal_fin", 4.8, 170)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 2, l + 80), s * (-4 + 9 * sine(phase, 2, l)), s * (2 + 11 * sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 5 * sine(phase, 1, l + 60)))
    idle.rotate("barbel_right", lambda phase: (4 * sine(phase, 1, 40) + 3 * sine(phase, 2, 200), -5 + 9 * sine(phase, 1, 0) + 3 * sine(phase, 3, 70), 0))
    idle.rotate("barbel_left", lambda phase: (5 * sine(phase, 1, 230) + 2 * sine(phase, 3, 20), 4 + 8 * sine(phase, 1, 130) + 4 * sine(phase, 2, 310), 0))
    idle.rotate("chin_barbels", lambda phase: (7 * sine(phase, 2, 100), 3 * sine(phase, 1, 250), 4 * sine(phase, 1, 20)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 1, 100), -3 * sine(phase, 1, 160)))
    idle.rotate("adipose_fin", lambda phase: (0, 2 * sine(phase, 1, 130), 0))
    idle.track("root", "position", lambda phase: (0, 0.018 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising slowly, 1.6 beats a second: head and trunk stay calm, the wave runs through the rear half.
    swim = animkit.Clip(0.62, 18)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 8.0, 50), ("tail", 12.5, 115), ("caudal_fin", 14.0, 180)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (14 + 2.5 * sine(phase, 1, l)), s * (3 + 3 * sine(phase, 1, l + 60))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, 0, s * (3 + 2 * sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (3 + 2 * sine(phase, 1, l + 30), s * 7 + 5 * sine(phase, 1, 150), 0))
    swim.rotate("chin_barbels", lambda phase: (22 + 3 * sine(phase, 1, 60), 4 * sine(phase, 1, 160), 0))
    swim.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 1, 120), -4 * sine(phase, 1, 150)))
    swim.rotate("adipose_fin", lambda phase: (0, 3 * sine(phase, 1, 140), 0))
    clips["swim"] = swim

    # Fleeing: the whole fish whips, the barbels lie along the body, the dorsal fin is folded.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 15.0, 45), ("tail", 19.0, 110), ("caudal_fin", 20.0, 175)])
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
    flop.track("root", "position", lambda phase: (0, -0.13 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -18), ("tail", -17), ("caudal_fin", -15)):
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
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
