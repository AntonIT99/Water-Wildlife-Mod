"""Nassau grouper (Epinephelus striatus): model, texture and animations.

    python tools/species/nassau_grouper.py            writes the three asset files
    python tools/species/nassau_grouper.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions and the place of every bar are measured on
photographs of living fish taken from the side: head 32 % of the total length, greatest depth 30 %, tail
stalk 10 %, dorsal fin from 30 to 73 %, anal fin from 61 to 71 %, black saddle from 75 to 81 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "nassau_grouper"
WIDTH, HEIGHT = 512, 256
DENSITY = 46        # texels per unit: a texel is about 1.4 mm of fish
EYE_DENSITY = 66
LENGTH = 9.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.40, 2.850, 0.245, 0.720),
    (2.85, 2.970, 0.215, 0.740),
    (3.40, 3.045, 0.200, 0.745),
    (4.00, 3.040, 0.200, 0.735),
    (4.60, 2.960, 0.225, 0.700),
    (5.20, 2.825, 0.295, 0.635),
    (5.65, 2.690, 0.385, 0.570),
    (6.15, 2.510, 0.540, 0.480),
    (6.70, 2.300, 0.755, 0.370),
    (7.25, 2.120, 0.985, 0.270),
    (7.68, 2.055, 1.095, 0.195),
    (8.05, 2.085, 1.085, 0.125),
    (8.50, 2.085, 1.085, 0.125),
])
JOINTS = (5.65, 7.25, 8.05)         # body | rear | tail | caudal fin
AXIS = 1.585                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.35, 0.026), (0.67, 0.108), (0.89, 0.245), (1.00, 0.45), (0.97, 0.64), (0.80, 0.825), (0.45, 0.960)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.140), (0.91, 0.290), (1.00, 0.48), (0.96, 0.66), (0.78, 0.825), (0.45, 0.950)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides. On rings 0 to 4 the upper jaw has a crease (4), a rolled lip (5) and the lip's lower edge
# (6); the palate behind it is vaulted. Between points 2 and 3 lies the flat that carries the eye.
# The forehead rises nearly straight to the dorsal fin, and the chin falls as steeply: the snout is a wedge.
HEAD = [
    [(0.260, 0.000, 1.740), (0.225, 0.000, 1.705), (0.200, 0.000, 1.665), (0.185, 0.000, 1.620), (0.200, 0.000, 1.575),
     (0.105, 0.000, 1.510), (0.135, 0.000, 1.410), (0.220, 0.000, 1.420), (0.280, 0.000, 1.430)],
    [(0.355, 0.000, 1.800), (0.345, 0.120, 1.780), (0.330, 0.200, 1.730), (0.315, 0.250, 1.650), (0.325, 0.275, 1.545),
     (0.235, 0.325, 1.455), (0.265, 0.305, 1.335), (0.335, 0.155, 1.385), (0.365, 0.000, 1.410)],
    [(0.570, 0.000, 1.935), (0.570, 0.145, 1.915), (0.565, 0.250, 1.850), (0.550, 0.345, 1.680), (0.535, 0.410, 1.375),
     (0.495, 0.470, 1.255), (0.520, 0.440, 1.120), (0.550, 0.230, 1.250), (0.590, 0.000, 1.300)],
    [(0.780, 0.000, 2.040), (0.780, 0.160, 2.018), (0.765, 0.290, 1.945), (0.750, 0.415, 1.600), (0.780, 0.490, 1.225),
     (0.775, 0.540, 1.090), (0.780, 0.510, 0.955), (0.780, 0.265, 1.130), (0.780, 0.000, 1.200)],
    [(1.200, 0.000, 2.300), (1.200, 0.190, 2.273), (1.200, 0.365, 2.150), (1.200, 0.550, 1.560), (1.185, 0.620, 1.055),
     (1.170, 0.635, 0.840), (1.140, 0.600, 0.690), (1.170, 0.310, 0.850), (1.170, 0.000, 0.920)],
    # behind the corner of the mouth: the last points are the throat
    [(1.470, 0.000, 2.450), (1.470, 0.215, 2.420), (1.460, 0.435, 2.262), (1.450, 0.620, 1.640), (1.480, 0.675, 1.155),
     (1.460, 0.660, 0.820), (1.360, 0.550, 0.550), (1.280, 0.320, 0.470), (1.240, 0.000, 0.460)],
    # edge of the preopercle, then the crease behind it
    [(1.830, 0.000, 2.625), (1.830, 0.245, 2.590), (1.790, 0.505, 2.395), (1.770, 0.680, 1.800), (1.930, 0.745, 1.360),
     (2.020, 0.735, 0.920), (1.900, 0.610, 0.500), (1.750, 0.340, 0.330), (1.680, 0.000, 0.320)],
    [(1.885, 0.000, 2.650), (1.885, 0.250, 2.615), (1.845, 0.515, 2.420), (1.820, 0.680, 1.805), (1.980, 0.710, 1.363),
     (2.070, 0.698, 0.922), (1.945, 0.583, 0.503), (1.790, 0.337, 0.328), (1.710, 0.000, 0.315)],
    # the gill cover: its bulge, then its edge with the blunt point
    [(2.200, 0.000, 2.775), (2.200, 0.262, 2.738), (2.170, 0.550, 2.520), (2.210, 0.720, 1.900), (2.450, 0.780, 1.450),
     (2.440, 0.765, 0.970), (2.230, 0.635, 0.515), (1.960, 0.360, 0.300), (1.810, 0.000, 0.295)],
    [(2.460, 0.000, 2.868), (2.460, 0.268, 2.830), (2.475, 0.575, 2.580), (2.590, 0.740, 1.930), (3.050, 0.785, 1.470),
     (2.850, 0.775, 0.990), (2.500, 0.645, 0.520), (2.140, 0.365, 0.275), (1.945, 0.000, 0.270)],
]
STEP = (0.0, 0.0, 0.009, 0.062, 0.088, 0.084, 0.062, 0.026, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.20, 0.32, 0.46, 0.56, 0.60, 0.56, 0.46, 0.32, 0.20)
    return [
        *head,
        shoulder,
        section([2.95, 2.95, 2.98, 3.16, 3.50, 3.37, 3.10, 2.85, 2.78], BODY_SHAPE),
        section([3.85, 3.85, 3.85, 3.90, 4.00, 3.96, 3.85, 3.74, 3.70], BODY_SHAPE),
        section(4.70, BODY_SHAPE),
        section(5.20, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(6.20, BODY_SHAPE),
        section(6.75, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(7.68, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 9, 15, 18, 20
EYE = dict(d=0.975, y=1.840, radius=0.175)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (410, 2), "pectoral": (410, 95), "jaw": (410, 162), "dorsal_1": (2, 176), "dorsal_2": (162, 176),
          "anal": (260, 176), "pelvic": (344, 176), "maxilla": (344, 207), "eye": (4, 4), "mouth": (498, 100), "gills": (498, 112)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 11


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin in two parts, which share the last spine: eleven stout spines, the third the longest, then the soft lobe.
    bases = np.linspace(2.88, 5.60, SPINES)
    lengths = [0.40, 0.74, 0.90, 0.88, 0.82, 0.77, 0.72, 0.69, 0.67, 0.66, 0.66]
    angles = np.radians(np.linspace(34, 50, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(6.22, 3.17), (6.50, 3.19), (6.80, 3.13), (7.08, 2.98), (7.30, 2.76), (7.41, 2.54), (7.40, 2.36), (7.27, 2.24)], 16)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(5.72, 7.02, 16), soft))]
    # three spines, eight soft rays
    bases = np.concatenate([[5.86, 5.93, 6.01], np.linspace(6.10, 6.84, 8)])
    tips = np.concatenate([[(6.08, 0.27), (6.34, 0.14), (6.60, 0.05)], along_contour([(6.80, 0.01), (7.02, 0.02), (7.22, 0.12), (7.35, 0.29), (7.39, 0.50), (7.33, 0.70), (7.18, 0.86)], 8)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: broad, its edge only slightly rounded, as in a grown fish.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.012, 0.30), (LENGTH - 0.050, 0.58), (LENGTH - 0.105, 0.78), (LENGTH - 0.190, 0.89), (LENGTH - 0.310, 0.925), (LENGTH - 0.460, 0.895)], 10)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((8.12, AXIS + 0.475 * s), t) for s, t in zip(np.linspace(-1, 1, 19), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a big round fan.
    tips = along_contour([(0.86, 0.56), (1.08, 0.60), (1.25, 0.51), (1.36, 0.33), (1.40, 0.09), (1.36, -0.16), (1.24, -0.38), (1.06, -0.55), (0.83, -0.64), (0.60, -0.63), (0.43, -0.54)], 17)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.19, -0.19, 17), tips)]
    tips = along_contour([(0.92, 0.25), (1.06, 0.22), (1.13, 0.10), (1.10, -0.06), (0.99, -0.21), (0.80, -0.29), (0.61, -0.28)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.09, -0.09, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 4, 6, 8, 10], embed=0.19),
        "dorsal_2": Fin(dorsal_2, [0, 3, 6, 9, 12, 14, 16], embed=0.19),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 8, 10], embed=0.17),
        "caudal": Fin(caudal, [0, 2, 5, 9, 13, 16, 18], embed=0.17),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 14, 16], embed=0.10),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.09),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.690, 0.800, z(3.02)])
PECTORAL_ALONG = unit([0.58, -0.30, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.290, 0.270, z(3.12)])
PELVIC_ALONG = unit([0.34, -0.07, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 0.66, 0]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.320, 0.000, 1.350), (0.170, 0.000, 1.460), (0.000, 0.000, 1.330), (0.035, 0.000, 1.190), (0.100, 0.000, 1.080), (0.200, 0.000, 0.990)],
    [(0.360, 0.000, 1.300), (0.255, 0.200, 1.430), (0.110, 0.295, 1.300), (0.160, 0.260, 1.130), (0.240, 0.180, 1.000), (0.330, 0.000, 0.915)],
    [(0.510, 0.000, 1.110), (0.480, 0.345, 1.240), (0.410, 0.450, 1.115), (0.450, 0.400, 0.945), (0.490, 0.270, 0.825), (0.520, 0.000, 0.775)],
    [(0.810, 0.000, 0.880), (0.800, 0.445, 0.970), (0.770, 0.540, 0.860), (0.790, 0.490, 0.730), (0.820, 0.330, 0.645), (0.840, 0.000, 0.610)],
    [(1.160, 0.000, 0.720), (1.140, 0.540, 0.700), (1.130, 0.595, 0.630), (1.130, 0.550, 0.560), (1.150, 0.350, 0.490), (1.160, 0.000, 0.475)],
    [(1.560, 0.000, 0.700), (1.440, 0.540, 0.600), (1.410, 0.550, 0.555), (1.410, 0.520, 0.520), (1.410, 0.310, 0.465), (1.380, 0.000, 0.445)],
]
JAW_PIVOT = np.array([0.0, 0.70, z(1.36)])
GAPE = 30  # degrees of a wide strike

# The maxilla, the broad plate over the corner of the mouth, which ends below the rear edge of the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.52, 1.420), (0.55, 1.310), 0.012), ((0.86, 1.220), (0.85, 1.015), 0.040), ((1.19, 0.985), (1.10, 0.740), 0.050), ((1.38, 0.790), (1.27, 0.560), 0.045)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 7), range(0, 6), sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), y, 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.55, 0))
    body = model.bone("body", "root", (0, 1.55, z(3.4)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.88), z(2.88)))
    model.bone("dorsal_fin_2", "rear", (0, top(5.60), z(5.60)))
    model.bone("anal_fin", "rear", (0, bot(5.86), z(5.86)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 5 and k >= LIP:          # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.06 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for p in JAW_CENTRES[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.22 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.510, 0.790, z(0.98)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.455, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.540, 0.620, z(1.29)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        return np.array([wall(loft, d, y) + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][0][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.09, 0, 0), p[1], p[2])
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(3)]
    edges = [([upper[i], upper[i + 1], sunk(upper[i + 1]), sunk(upper[i])], (0.2, 1, 0)) for i in range(3)]
    edges += [([lower[i], lower[i + 1], sunk(lower[i + 1]), sunk(lower[i])], (0.2, -1, 0)) for i in range(3)]
    edges += [([upper[3], lower[3], sunk(lower[3]), sunk(upper[3])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward in [(plate, (1, 0, 0)) for plate in plates] + edges:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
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

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.015) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.050) for a in angles]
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
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=5, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.04)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0170)
    return model, parts


JAW_CENTRES = [(0.0, (ring[1][2] + ring[5][2]) / 2) for ring in JAW]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The pattern is the same in every fish of this species, so each mark has its place: in `d` along the fish and
# `s`, the way along the skin from the middle of the back. There both sides meet, so bars run on across it.

BACK_TO_BELLY = ([0.00, 0.10, 0.26, 0.42, 0.55, 0.68, 0.80, 0.90, 1.00],
                 [(68, 48, 32), (76, 55, 36), (92, 68, 44), (118, 92, 61), (146, 118, 82), (176, 146, 110), (200, 172, 138), (214, 192, 164), (220, 202, 178)])
HEAD_TO_THROAT = ([0.00, 0.18, 0.36, 0.52, 0.66, 0.80, 1.00],
                  [(74, 50, 34), (86, 58, 40), (112, 78, 54), (152, 110, 80), (178, 130, 99), (194, 146, 117), (208, 170, 144)])
PALE = (236, 229, 206)
PALE_LOW = (238, 227, 203)
SADDLE = (15, 13, 15)
FIN_BROWN = (104, 86, 62)

# Pale marks as strips: the middle line in (d, s) with half its width at each point.
EYEBROW = [(0.37, 0.215, 0.040), (0.62, 0.24, 0.060), (0.95, 0.31, 0.085), (1.35, 0.46, 0.115), (1.75, 0.55, 0.135), (2.10, 0.50, 0.125), (2.30, 0.26, 0.120), (2.38, 0.00, 0.100)]
UNDER_EYE = [(1.22, 0.96, 0.050), (1.55, 1.24, 0.110), (1.95, 1.42, 0.150), (2.35, 1.42, 0.190), (2.70, 1.16, 0.200), (2.90, 0.75, 0.170), (2.98, 0.35, 0.140), (3.02, 0.00, 0.130)]
CROWN = [(1.12, 0.00, 0.012), (1.45, 0.00, 0.065), (1.90, 0.00, 0.105), (2.36, 0.00, 0.130)]
TRUNK = [
    [(3.82, 0.00, 0.130), (3.84, 0.50, 0.140), (3.80, 1.00, 0.150), (3.70, 1.45, 0.175), (3.58, 1.85, 0.170), (3.52, 2.08, 0.110)],
    [(4.62, 0.00, 0.220), (4.66, 0.50, 0.200), (4.74, 1.05, 0.215), (4.80, 1.65, 0.270), (4.82, 2.20, 0.300), (4.86, 2.70, 0.280), (4.90, 3.10, 0.220)],
    # the pale island that the third and fourth bar enclose, and a second one behind it
    [(5.30, 0.42, 0.150), (5.50, 0.54, 0.220), (5.72, 0.70, 0.150)],
    [(6.16, 0.44, 0.130), (6.32, 0.54, 0.165), (6.44, 0.64, 0.110)],
    # below it the narrow gap between these two bars
    [(5.90, 1.06, 0.110), (5.92, 1.30, 0.150), (5.88, 1.60, 0.120), (5.84, 1.95, 0.140), (5.80, 2.40, 0.190), (5.78, 2.80, 0.170)],
    [(6.98, 0.00, 0.120), (6.96, 0.45, 0.170), (6.90, 0.95, 0.190), (6.82, 1.45, 0.210), (6.80, 2.00, 0.200)],
    # the end of the tail stalk
    [(7.92, 0.00, 0.120), (7.90, 0.42, 0.150), (7.82, 0.80, 0.260), (7.72, 1.20, 0.220)],
    [(8.10, 0.20, 0.140), (8.14, 0.60, 0.180), (8.10, 1.00, 0.180)],
]
EYE_BAND = [(0.28, 1.610, 0.055), (0.62, 1.730, 0.085), (0.97, 1.840, 0.120), (1.30, 1.880, 0.130)]  # before the eye; in (d, y)
# Blotches of cheek, gill cover and shoulder: d, y, length, height, slope.
BLOTCHES = [(1.96, 1.10, 0.115, 0.060, -0.5), (2.24, 1.20, 0.150, 0.080, -0.5), (2.50, 1.02, 0.120, 0.055, -0.4), (2.02, 0.74, 0.090, 0.050, 0.0), (2.34, 0.76, 0.070, 0.050, 0.0),
            (1.58, 1.42, 0.075, 0.040, -0.7), (1.68, 1.14, 0.045, 0.035, 0.0), (1.52, 1.12, 0.035, 0.050, 0.0), (1.74, 0.90, 0.055, 0.035, 0.0), (1.56, 0.80, 0.040, 0.030, 0.0),
            (1.30, 1.46, 0.030, 0.090, -0.4), (1.16, 1.38, 0.028, 0.100, -0.3), (1.02, 1.42, 0.028, 0.090, -0.2), (1.42, 1.22, 0.035, 0.045, 0.0), (0.74, 1.46, 0.035, 0.070, -0.2),
            (1.78, 0.62, 0.070, 0.035, 0.2), (2.10, 0.50, 0.080, 0.040, 0.0), (1.84, 1.40, 0.060, 0.040, -0.4), (2.72, 1.32, 0.070, 0.050, -0.4),
            (3.66, 0.86, 0.210, 0.085, -0.4), (3.98, 0.62, 0.130, 0.065, -0.3), (3.34, 1.32, 0.045, 0.045, 0.0), (4.18, 1.16, 0.050, 0.050, 0.0), (4.30, 1.74, 0.035, 0.035, 0.0),
            (3.26, 1.92, 0.030, 0.045, 0.0), (5.30, 1.62, 0.090, 0.045, 0.0), (5.52, 1.10, 0.050, 0.040, 0.0), (6.36, 1.36, 0.050, 0.060, 0.0), (6.24, 0.92, 0.045, 0.040, 0.0), (5.42, 0.70, 0.055, 0.045, 0.0)]


def strip(a, b, points):
    """How deep places lie inside a strip: positive inside, in units, 0 on its edge."""
    best = np.full(np.shape(a), -np.inf)
    for (ax, ay, aw), (bx, by, bw) in zip(points, points[1:]):
        away, share = paintkit.segment_distance(a, b, (ax, ay), (bx, by))
        best = np.maximum(best, aw + (bw - aw) * share - away)
    return best


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def pale_marks(d, y, s):
    """Whether a place is pale. The edges are frayed like those of the real marks, but the marks stay where they are."""
    fray = 0.060 * (noise(d * 7, s * 7, 1) - 0.5) + 0.055 * (noise(d * 15, s * 15, 2) - 0.5)
    sway = 0.20 * (noise(d * 1.7, s * 1.9, 3) - 0.5) + 0.10 * (noise(d * 4, s * 4, 4) - 0.5)
    depth = np.maximum(strip(d, s, EYEBROW), strip(d, s, UNDER_EYE)) + fray
    depth = np.maximum(depth, strip(d, s, CROWN) + 0.5 * fray)
    for points in TRUNK:
        depth = np.maximum(depth, strip(d + sway, s, points) + 1.5 * fray)
    for at, height, long, tall, slope in BLOTCHES:
        # along the slope of the blotch and across it
        a, b = d - at, y - height
        turn = np.hypot(1, slope)
        away = np.hypot((a + b * slope) / turn / (1.18 * long), (b - a * slope) / turn / (1.18 * tall))
        depth = np.maximum(depth, (1 - away) * min(long, tall) + 0.7 * fray)
    return depth > 0


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    s = t * girth
    on_head = ring <= GILL_RING

    wave = 0.07 * (noise(d * 2.0, t * 5, 5) - 0.5) + 0.04 * (noise(d * 6, t * 12, 6) - 0.5)
    trunk = ramp(np.clip(t + wave, 0, 1), *BACK_TO_BELLY)
    # the end of the tail passes into the fin and shares its spots
    trunk = mix(trunk, (180, 160, 128), 0.90 * step(7.85, 8.20, d))
    trunk = mix(trunk, (222, 214, 192), 0.78 * (spots(d, y, 0.100, 137, 0.95) & (d > 8.2)))
    # on the head by height, so that the snout is not painted by its own short girth
    low = np.interp(d, [0.2, 0.8, 1.4, 2.2, 3.0], [0.95, 0.60, 0.42, 0.28, 0.22])
    high = np.interp(d, [0.3, 0.62, 1.2, 1.83, 2.46, 3.0], [1.72, 1.93, 2.30, 2.62, 2.87, 3.00])
    fall = np.clip((high - y) / (high - low), 0, 1)
    head = ramp(np.clip(fall + wave, 0, 1), *HEAD_TO_THROAT)
    # the snout is reddish
    head = mix(head, (134, 80, 58), 0.45 * step(1.3, 0.5, d) * step(0.1, 0.35, fall))
    # the band through the eye stays dark on the lighter cheek
    band = strip(d, y, EYE_BAND) + 0.035 * (noise(d * 14, y * 14, 7) - 0.5) > 0
    head = mix(head, (84, 54, 38), 0.80 * band * on_head)
    colour = np.where(on_head[..., None], head, trunk)
    colour *= (1 + 0.10 * (noise(d * 9, s * 9, 8) - 0.5) + 0.05 * (paintkit.cell_random(xs, ys, 9) - 0.5))[..., None]
    # bars are darkest at their edges, as if the pigment had drawn back from the pale marks
    pale = pale_marks(d, y, s) & mask
    near = paintkit.grow(pale, 2) & ~pale & mask
    colour *= (1 - 0.10 * near * step(0.75, 0.55, t))[..., None]
    cream = mix(np.broadcast_to(np.array(PALE, float), colour.shape), PALE_LOW, step(0.4, 0.7, t))
    cream = cream * (1 - 0.07 * noise(d * 5, s * 5, 10) - 0.05 * paintkit.cell_random(xs, ys, 11))[..., None]
    cream = mix(cream, colour, 0.14 * (noise(d * 11, s * 11, 12) > 0.66))
    colour = np.where(pale[..., None], cream, colour)

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [0.92, 0.96, 1.00, 1.02, 1.04, 1.06, 1.07, 1.03, 1.00])[..., None]

    # Small rough scales on the trunk, and the arched lateral line.
    row = np.floor(ys / 3)
    rim = (np.floor(xs + 1.5 * (row % 2)) % 3 == 2) & (ys % 3 != 0)
    colour *= (1 - 0.055 * rim * ~on_head * step(0.97, 0.85, t))[..., None]
    line_at = np.interp(d, [2.6, 3.7, 4.9, 6.0, 7.2, 8.2], [0.250, 0.225, 0.245, 0.290, 0.400, 0.480])
    colour *= (1 - 0.12 * (np.abs(t - line_at) * girth < 0.014) * ~on_head)[..., None]

    # The mark of the species: the jet black saddle on the tail stalk.
    ragged = 0.07 * (noise(d * 9, s * 9, 14) - 0.5) + 0.05 * (noise(d * 18, s * 18, 15) - 0.5)
    saddle = (np.abs(d - 7.46 + 0.04 * s) + ragged < 0.29) & (s + 1.6 * ragged < 0.44 - 0.35 * np.abs(d - 7.46))
    colour = np.where((saddle & ~on_head)[..., None], np.array(SADDLE, float), colour)

    # A dark line where the dorsal and anal fins stand on the body.
    colour *= (1 - 0.35 * (s < 0.030) * (d > 2.86) * (d < 7.05))[..., None]
    colour *= (1 - 0.18 * ((girth - s) < 0.035) * (d > 5.85) * (d < 6.88))[..., None]
    # Shadow under the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.45 * (behind >= 0) * step(0.22, 0.02, behind) * step(1.9, 2.8, k) * step(7.8, 7.0, k))[..., None]
    colour = np.where(on_head[..., None], relief(colour, x, y, d, k, ring), colour)
    return colour


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def relief(head, x, y, d, k, ring):
    """Cheek, gill cover, lips, nostrils and the dots round the eye, painted over the pattern of the head."""
    behind_edge = ring - PREOPERCLE
    side = step(1.9, 2.5, k)
    head *= (1 + 0.08 * (ring < PREOPERCLE) * side * step(0.65, 0.10, np.hypot(d - 1.45, (y - 1.10) * 0.8)))[..., None]
    # edge of the preopercle with the crease behind it
    head *= (1 + 0.10 * step(2.7, 3.3, k) * step(-0.16, -0.05, behind_edge) * (behind_edge < 0) * step(7.6, 6.8, k))[..., None]
    head *= (1 - 0.27 * step(2.7, 3.3, k) * (behind_edge >= 0) * (behind_edge < 1.05) * step(7.9, 7.2, k))[..., None]
    plate = (ring > PREOPERCLE + 1) * side
    head *= (1 + 0.05 * plate * step(0.45, 0.10, np.hypot(d - 2.42, (y - 1.20) * 0.8)))[..., None]
    # flat spine of the gill cover, and the reddish skin along its rear edge
    head *= (1 - 0.22 * plate * line(d, y, [(2.50, 1.46), (2.76, 1.40), (2.95, 1.42)], 0.012))[..., None]
    head = mix(head, (166, 108, 84), 0.60 * step(GILL_RING - 0.14, GILL_RING - 0.08, ring) * step(3.2, 4.0, k) * step(7.7, 7.0, k))
    head *= (1 - 0.14 * step(5.6, 6.2, k) * (ring > PREOPERCLE + 1) * step(0.10, 0.04, np.abs(ring - (GILL_RING - 0.55))))[..., None]

    # Pale skin round the eye with its ring of small black dots.
    a, b = d - EYE["d"], y - EYE["y"]
    socket = np.hypot(a, b) / EYE["radius"]
    head = mix(head, (196, 150, 118), 0.55 * (socket < 1.26) * (k > 1.4))
    for angle in (20, 62, 118, 160, 205, 242, 278, 316, 345):
        at = 1.36 * EYE["radius"] * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        head = np.where((np.maximum(np.abs(a - at[0]), np.abs(b - at[1])) < 0.019)[..., None] & (k > 1.0)[..., None], np.array((24, 17, 16), float), head)
    # two nostrils
    for at, size in (((0.690, 1.775), 0.030), ((0.600, 1.735), 0.020)):
        head = mix(head, (34, 18, 16), 0.90 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.2))

    # The upper jaw: a crease, then the thick rolled lip, reddish with white blotches.
    jaw = ring < 5
    lip = jaw * (k > 4) * (k <= LIP + 0.01)
    lips = ramp(k, [4.0, 4.35, 4.9, 5.4, 6.0], [(104, 66, 52), (150, 100, 82), (176, 124, 104), (160, 106, 88), (120, 70, 60)])
    lips = np.where((noise(d * 4.5 + 3, y * 4.5 + x * 3, 41) > 0.66)[..., None] & (k > 4.3)[..., None], np.array((226, 210, 192), float), lips)
    head = mix(head, lips, lip * step(5.0, 4.4, ring))
    head = mix(head, (70, 42, 34), 0.60 * jaw * step(0.28, 0.10, np.abs(k - 4.0)) * step(4.6, 3.6, ring))
    # shade behind the end of the maxilla
    head *= (1 - 0.28 * line(d, y, [(1.41, 0.80), (1.39, 0.68), (1.29, 0.53)], 0.012, 0.045) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs):
    """Reddish lip with white blotches, a crease under it, fawn chin with pale blotches."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.35, 1.9, 2.4, 2.85, 3.05, 3.5, 4.2, 5.0],
                  [(118, 66, 58), (156, 102, 86), (182, 128, 110), (174, 118, 98), (124, 80, 66), (150, 104, 82), (184, 138, 112), (204, 164, 140), (212, 178, 156)])
    colour *= (1 + 0.10 * (noise(d * 8, k * 2.5 + x * 5, 6) - 0.5))[..., None]
    blotch = (noise(d * 4.4 + x * 2.6, y * 4.4 - x * 2, 47) > 0.68) & (np.abs(k - 2.95) > 0.22) & (k > 1.3)
    return np.where(blotch[..., None], np.array((232, 218, 202), float), colour)


def paint_maxilla(attrs):
    """The plate: lighter along its middle, a dark edge above, pale blotches as on the lips."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.0, 0.16, 0.40, 0.75, 1.0], [(98, 62, 48), (142, 96, 76), (170, 120, 98), (158, 108, 88), (112, 70, 58)])
    colour *= (1 + 0.10 * (noise(d * 8, y * 8, 51) - 0.5))[..., None]
    spots = np.zeros(d.shape, bool)
    for at, height, size in ((0.72, 1.27, 0.040), (0.93, 1.06, 0.055), (1.10, 0.95, 0.045), (1.20, 0.74, 0.060), (1.31, 0.72, 0.035)):
        spots |= np.hypot(d - at, y - height) < size
    return np.where(spots[..., None], np.array((224, 206, 186), float), colour)


def paint_eye(attrs):
    """Orange-gold iris round a big dark pupil, brown towards the lid, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(198, 128, 62), (180, 104, 48), (134, 76, 42)])
    colour = np.where((radius < 0.70)[..., None], (232, 172, 70), colour)
    colour = np.where((radius < 0.56)[..., None], (12, 14, 24), colour)
    colour = mix(colour, (34, 44, 70), 0.6 * (radius < 0.55) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.93)[..., None], (74, 46, 36), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.095)[..., None], (240, 242, 238), colour)
    return colour, radius <= 1.04


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0095):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def edge_of(p, q, fin):
    """Distance from the free edge of a fin, in model units."""
    return paintkit.polyline_distance(p, q, fin.rays[:, 1])[0]


def rounded(m, depth=0.018):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def spots(p, q, size, seed, chance):
    """Whether places lie in small pale spots, drawn out along the fin; `chance` may differ from place to place."""
    ix, iy, hit = np.floor(p / size / 1.5), np.floor(q / size), np.zeros(p.shape, bool)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            a, b, c, big = (paintkit.cell_random(cx, cy, seed + i) for i in range(4))
            away = np.hypot((p - (cx + 0.12 + 0.76 * a) * size * 1.5) / 1.5, q - (cy + 0.12 + 0.76 * b) * size)
            hit |= (c < chance) & (away < size * (0.24 + 0.16 * big))
    return hit


def paint_spines(m, p, q, fin):
    """Eleven stout spines, the membrane between them deeply cut, with yellow tips. The bars of the back run on into its base."""
    colour = ramp(m.along, [0.0, 0.40, 0.75, 1.0], [(104, 83, 57), (134, 111, 79), (154, 130, 86), (184, 152, 78)])
    colour *= (1 + 0.14 * (noise(m.position * 24, m.along * 4, 61) - 0.5))[..., None]
    foot = p - 0.45 * (q - top(p))  # where the ray through this place stands on the back
    bars = np.zeros(p.shape, bool)
    for at, half in ((3.02, 0.13), (3.82, 0.13), (4.62, 0.21), (5.36, 0.13)):
        bars |= np.abs(foot - at) + 0.10 * (noise(p * 9, q * 9, 62) - 0.5) < half
    colour = mix(colour, (216, 206, 178), 0.72 * bars * step(1.0, 0.75, m.along))
    thick = np.interp(m.along, [0.0, 1.0], [0.036, 0.014])
    spines = (m.ray < thick) & (m.along <= 1.0)
    spine = ramp(m.along, [0.0, 0.55, 0.82, 1.0], [(120, 96, 68), (162, 136, 94), (214, 178, 78), (240, 206, 74)])
    colour = np.where(spines[..., None], spine, colour)
    colour *= (1 - 0.25 * step(0.14, 0.0, m.along))[..., None]
    # behind each spine a flag of membrane rises almost to its tip and falls away to the next one; the cuts are deepest in front
    deep = np.interp(m.position, [0.0, 0.35, 1.0], [0.56, 0.66, 0.84])
    limit = np.interp(m.across, [0.0, 0.18, 0.60, 1.0], [0.97, 0.92, 0.0, 0.0]) + np.interp(m.across, [0.0, 0.18, 0.60, 1.0], [0.0, 0.0, 1.0, 1.0]) * deep
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, fin, seed, base, outer, chance, front=False):
    """A soft-rayed fin: greyish brown, sown with small whitish spots that run together towards the body."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [base, mix(np.array(base, float), outer, 0.6), outer, tuple(0.88 * c for c in outer)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.18 * step(0.10, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (150, 130, 100), 0.30, thickness=0.012)
    mark = spots(p, q, 0.100, seed + 10, np.interp(m.along, *chance))
    colour = mix(colour, (222, 214, 192), 0.78 * mark)
    if front:  # the pale islands of the back reach into the base, and the first rays take over from the spiny part
        foot = p - 0.45 * (q - top(p))
        islands = (np.abs(foot - 5.72) + 0.12 * (noise(p * 9, q * 9, 63) - 0.5) < 0.10) | (np.abs(foot - 6.36) + 0.12 * (noise(p * 9, q * 9, 64) - 0.5) < 0.11)
        colour = mix(colour, (216, 206, 178), 0.65 * islands * step(0.62, 0.42, m.along))
        colour = mix(colour, ramp(m.along, [0.0, 0.6, 1.0], [(100, 80, 54), (134, 110, 72), (170, 140, 74)]), 0.75 * step(0.14, 0.02, m.position))
    edge = edge_of(p, q, fin)
    colour = mix(colour, (190, 178, 146), 0.60 * (edge < 0.026))
    return colour, rounded(m, 0.015)


def paint_pectoral(m, p, q, fin):
    """Fawn fan, reddish towards its base, with darker membranes and light rays."""
    colour = ramp(m.along, [0.0, 0.18, 0.45, 0.80, 1.0], [(206, 176, 146), (180, 138, 106), (152, 114, 84), (134, 104, 78), (124, 98, 76)])
    colour *= (1 + 0.10 * (noise(m.position * 22, m.along * 5, 71) - 0.5) - 0.14 * step(0.10, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (196, 160, 124), 0.38, branch=2, thickness=0.013)
    colour = mix(colour, (212, 192, 160), 0.60 * (edge_of(p, q, fin) < 0.026))
    return colour, rounded(m, 0.020)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, p, q, fin, 81, (120, 99, 70), (130, 115, 92), ([0.0, 0.5, 0.9], [0.55, 0.40, 0.10]), front=True),
    "anal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 104, (176, 152, 120), (138, 119, 93), ([0.0, 0.5, 0.95], [0.80, 0.60, 0.15])),
    "caudal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 127, (184, 164, 132), (136, 121, 98), ([0.0, 0.35, 0.65, 0.95], [1.0, 0.90, 0.55, 0.12])),
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_soft(m, p, q, fin, 150, (208, 180, 150), (168, 140, 110), ([0.0, 1.0], [0.40, 0.20])),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 74, 66)), ("gills", (82, 40, 36))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        inside = True if name == "dorsal_1" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

# Height at which the fish lies on its side: half its width instead of its middle above the ground.
FLOP_LOW = -0.76


def animations():
    clips = {}

    # Hanging still over the bottom: the big pectorals scull slowly in turn, the hind fins ripple, it breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.0, 50), ("tail", 1.8, 100), ("caudal_fin", 3.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * animkit.sine(phase, 2, l + 80), s * (-4 + 17 * animkit.sine(phase, 2, l)), s * 11 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at half its length a second: 1.2 beats. The heavy front stays stiff, the wave grows behind the anal fin's origin.
    swim = animkit.Clip(0.84, 20)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 55), ("tail", 8.5, 110), ("caudal_fin", 11.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (16 + 3 * animkit.sine(phase, 1, 90 * s)), s * 5))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    # the spiny fin is half laid down; scaled alone it would lift off behind, so it also turns with the slope of the back
    swim.hold("dorsal_fin_1", "scale", (1, 0.80, 1))
    swim.hold("dorsal_fin_1", "rotation", (-1.0, 0, 0))
    clips["swim"] = swim

    # Fleeing: four hard beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.25, 12)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (18, sign * 32, 0))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 16, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.50, 1))
    dart.hold("dorsal_fin_1", "rotation", (-3.5, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.90, 1))
    dart.hold("dorsal_fin_2", "rotation", (-2, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_LOW + 0.34 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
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
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.6, 1.6, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
