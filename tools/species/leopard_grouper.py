"""Leopard grouper (Mycteroperca rosacea): model, textures and animations.

    python tools/species/leopard_grouper.py            writes the four asset files
    python tools/species/leopard_grouper.py --layout   writes a texture that shows the layout instead

An adult of 55 cm total length at real size: 16 units to the block, so 8.8 units from the tip of the
lower jaw to the corners of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
with the belly at 0.2, and the finished animal is lifted by LIFT, so that its lower fins end near 0.
Proportions are the mean of three photographs of living fish taken from the side, turned level: head
30 % of the total length, greatest depth 28 %, tail stalk 10 %, dorsal fin from 31 to 76 %, anal fin
from 57 to 72 %.

The same model has two textures: the usual one, spotted and netted, and the rare golden one.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "leopard_grouper"
WIDTH, HEIGHT = 512, 256
DENSITY = 52        # texels per unit: a spot is four to five texels wide
EYE_DENSITY = 84
LENGTH = 8.8
LIFT = 0.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.30, 2.555, 0.235, 0.590),
    (2.75, 2.620, 0.205, 0.612),
    (3.20, 2.630, 0.200, 0.618),
    (3.80, 2.585, 0.200, 0.605),
    (4.40, 2.480, 0.205, 0.565),
    (4.90, 2.350, 0.250, 0.510),
    (5.40, 2.175, 0.355, 0.440),
    (5.90, 1.945, 0.490, 0.350),
    (6.35, 1.720, 0.600, 0.265),
    (6.75, 1.580, 0.640, 0.200),
    (7.00, 1.555, 0.640, 0.160),
    (7.20, 1.580, 0.615, 0.130),
    (7.80, 1.600, 0.595, 0.110),
])
JOINTS = (5.40, 6.75, 7.20)         # body | rear | tail | caudal fin
AXIS = 1.10                         # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.34, 0.030), (0.64, 0.112), (0.87, 0.260), (1.00, 0.49), (0.95, 0.68), (0.75, 0.840), (0.41, 0.960)]
TAIL_SHAPE = [(0.38, 0.040), (0.68, 0.135), (0.89, 0.290), (1.00, 0.48), (0.96, 0.66), (0.78, 0.825), (0.45, 0.950)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides. On rings 0 to 4 the upper jaw has a crease (4), a rolled lip (5) and the lip's lower edge
# (6); the palate behind it is vaulted. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.290, 0.000, 1.545), (0.255, 0.000, 1.505), (0.225, 0.000, 1.455), (0.205, 0.000, 1.400), (0.205, 0.000, 1.350),
     (0.135, 0.000, 1.295), (0.160, 0.000, 1.190), (0.220, 0.000, 1.205), (0.280, 0.000, 1.215)],
    [(0.400, 0.000, 1.645), (0.390, 0.105, 1.625), (0.370, 0.175, 1.570), (0.340, 0.212, 1.470), (0.335, 0.232, 1.335),
     (0.262, 0.270, 1.245), (0.285, 0.255, 1.135), (0.340, 0.130, 1.170), (0.380, 0.000, 1.190)],
    [(0.610, 0.000, 1.795), (0.605, 0.130, 1.775), (0.595, 0.220, 1.710), (0.575, 0.295, 1.500), (0.550, 0.340, 1.205),
     (0.500, 0.390, 1.105), (0.520, 0.366, 0.990), (0.550, 0.190, 1.070), (0.580, 0.000, 1.100)],
    [(0.790, 0.000, 1.910), (0.790, 0.145, 1.885), (0.780, 0.256, 1.810), (0.770, 0.352, 1.480), (0.790, 0.405, 1.080),
     (0.780, 0.450, 0.978), (0.790, 0.420, 0.868), (0.790, 0.220, 0.980), (0.790, 0.000, 1.020)],
    [(1.250, 0.000, 2.170), (1.250, 0.176, 2.140), (1.250, 0.326, 2.020), (1.250, 0.450, 1.480), (1.240, 0.498, 0.930),
     (1.220, 0.512, 0.775), (1.190, 0.484, 0.660), (1.200, 0.250, 0.780), (1.200, 0.000, 0.820)],
    # behind the corner of the mouth: the last points are the throat
    [(1.520, 0.000, 2.300), (1.520, 0.190, 2.265), (1.520, 0.374, 2.110), (1.500, 0.494, 1.480), (1.540, 0.552, 0.990),
     (1.510, 0.538, 0.720), (1.420, 0.442, 0.545), (1.340, 0.258, 0.490), (1.290, 0.000, 0.480)],
    # edge of the preopercle, then the crease behind it
    [(1.900, 0.000, 2.440), (1.900, 0.210, 2.405), (1.860, 0.418, 2.225), (1.850, 0.533, 1.610), (1.990, 0.604, 1.180),
     (2.050, 0.596, 0.830), (1.920, 0.500, 0.500), (1.760, 0.288, 0.345), (1.680, 0.000, 0.330)],
    [(1.945, 0.000, 2.452), (1.945, 0.213, 2.417), (1.905, 0.421, 2.240), (1.893, 0.524, 1.615), (2.033, 0.568, 1.183),
     (2.093, 0.560, 0.832), (1.960, 0.476, 0.502), (1.795, 0.284, 0.340), (1.710, 0.000, 0.324)],
    # the gill cover: its bulge, then its edge with the blunt point, from which it runs far forward to the throat
    [(2.220, 0.000, 2.525), (2.220, 0.220, 2.487), (2.230, 0.440, 2.305), (2.300, 0.558, 1.690), (2.410, 0.626, 1.250),
     (2.370, 0.616, 0.870), (2.180, 0.522, 0.505), (1.940, 0.300, 0.302), (1.810, 0.000, 0.292)],
    [(2.460, 0.000, 2.580), (2.460, 0.224, 2.538), (2.510, 0.454, 2.350), (2.655, 0.574, 1.720), (2.750, 0.630, 1.280),
     (2.620, 0.620, 0.890), (2.350, 0.528, 0.512), (2.080, 0.306, 0.278), (1.930, 0.000, 0.264)],
]
STEP = (0.0, 0.0, 0.004, 0.032, 0.070, 0.070, 0.050, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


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
    # the flesh of the tail thins out to nothing on the fin in a blunt curve
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.14
    end[:, 2] += (0.26, 0.33, 0.44, 0.54, 0.57, 0.54, 0.44, 0.33, 0.26)
    return [
        *head,
        shoulder,
        section([2.95, 2.95, 2.98, 3.12, 3.32, 3.22, 3.02, 2.82, 2.74], BODY_SHAPE),
        section([3.85, 3.85, 3.85, 3.90, 3.98, 3.95, 3.85, 3.76, 3.74], BODY_SHAPE),
        section(4.45, BODY_SHAPE),
        section(4.95, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.90, BODY_SHAPE),
        section(6.35, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 9, 15, 18, 19
EYE = dict(d=1.035, y=1.700, radius=0.140)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (409, 2), "jaw": (418, 126), "pectoral": (418, 194), "dorsal_1": (2, 161), "dorsal_2": (174, 161), "anal": (268, 161),
          "maxilla": (2, 217), "pelvic": (60, 222), "eye": (140, 222), "mouth": (172, 222), "gills": (182, 222), "rim": (192, 222)}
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
    # One long dorsal fin in two parts, which share the last spine: eleven slender spines, then the higher soft
    # lobe, whose rear corner is bluntly angular.
    bases = np.linspace(2.74, 5.45, SPINES)
    lengths = [0.26, 0.46, 0.60, 0.62, 0.60, 0.57, 0.54, 0.52, 0.51, 0.51, 0.52]
    angles = np.radians(np.linspace(40, 50, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(5.96, 2.505), (6.18, 2.480), (6.45, 2.395), (6.74, 2.270), (6.97, 2.140), (7.065, 2.040), (7.060, 1.920), (7.000, 1.780), (6.930, 1.660)], 16)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(5.56, 6.70, 16), soft))]
    # three spines, eleven soft rays
    bases = np.concatenate([[5.02, 5.12, 5.23], np.linspace(5.35, 6.33, 11)])
    tips = np.concatenate([[(5.27, 0.110), (5.50, 0.035), (5.73, -0.030)],
                           along_contour([(5.96, -0.095), (6.22, -0.165), (6.46, -0.205), (6.62, -0.195), (6.695, -0.110), (6.690, 0.060), (6.630, 0.290), (6.550, 0.490)], 11)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: broad, its edge a little hollow between corners that are hardly rounded.
    half = along_contour([(LENGTH - 0.120, 0.0), (LENGTH - 0.112, 0.30), (LENGTH - 0.080, 0.62), (LENGTH - 0.030, 0.90), (LENGTH, 1.050), (LENGTH - 0.012, 1.125), (LENGTH - 0.075, 1.155), (LENGTH - 0.30, 1.105)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((7.14, AXIS + 0.42 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.98, 0.520), (1.18, 0.500), (1.32, 0.390), (1.385, 0.200), (1.380, -0.020), (1.310, -0.235), (1.170, -0.420), (0.970, -0.525), (0.740, -0.545), (0.520, -0.470)], 16)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.155, -0.155, 16), tips)]
    tips = along_contour([(1.05, 0.235), (1.17, 0.180), (1.20, 0.050), (1.12, -0.110), (0.92, -0.225), (0.68, -0.245)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.080, -0.080, 7), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 6, 8, 10], embed=0.12),
        "dorsal_2": Fin(dorsal_2, [0, 3, 6, 9, 12, 14, 16], embed=0.12),
        "anal": Fin(anal[::-1], [0, 2, 5, 8, 10, 13], embed=0.12),
        "caudal": Fin(caudal, [0, 2, 4, 8, 12, 14, 16], embed=0.07),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15], embed=0.10),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], embed=0.09),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.560, 0.800, z(2.76)])
PECTORAL_ALONG = unit([0.46, -0.10, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.225, 0.270, z(2.86)])
PELVIC_ALONG = unit([0.26, -0.34, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.36, 0.93, 0]), PELVIC_ALONG))

# The lower jaw: a trough that juts out beyond the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, the crease under it, side of
# the chin, middle of the chin.
JAW = [
    [(0.240, 0.000, 1.110), (0.120, 0.000, 1.200), (0.000, 0.000, 1.105), (0.025, 0.000, 1.000), (0.090, 0.000, 0.925), (0.200, 0.000, 0.860)],
    [(0.270, 0.000, 1.070), (0.200, 0.170, 1.175), (0.085, 0.235, 1.070), (0.130, 0.215, 0.950), (0.210, 0.150, 0.860), (0.300, 0.000, 0.810)],
    [(0.500, 0.000, 0.920), (0.460, 0.300, 1.045), (0.390, 0.378, 0.930), (0.430, 0.340, 0.800), (0.480, 0.230, 0.710), (0.540, 0.000, 0.680)],
    [(0.850, 0.000, 0.720), (0.830, 0.395, 0.850), (0.800, 0.460, 0.750), (0.830, 0.415, 0.640), (0.870, 0.280, 0.570), (0.900, 0.000, 0.550)],
    [(1.550, 0.000, 0.560), (1.440, 0.440, 0.590), (1.400, 0.455, 0.545), (1.400, 0.420, 0.505), (1.420, 0.250, 0.465), (1.420, 0.000, 0.448)],
]
JAW_CENTRES = [(ring[1][2] + ring[5][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.600, z(1.36)])
GAPE = 32  # degrees of a wide strike

# The maxilla, the broad plate that ends behind the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.58, 1.185), (0.62, 1.050), 0.026), ((0.84, 1.085), (0.82, 0.880), 0.040), ((1.16, 0.940), (1.07, 0.695), 0.046), ((1.40, 0.790), (1.26, 0.585), 0.042)]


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
    model.bone("root", None, (0, 1.35, 0))
    body = model.bone("body", "root", (0, 1.35, z(3.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.74), z(2.74)))
    model.bone("dorsal_fin_2", "rear", (0, top(5.45), z(5.45)))
    model.bone("anal_fin", "rear", (0, bot(5.02), z(5.02)))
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
        elif i == GILL_RING and 3 <= k <= 6:  # the edge of the gill cover; on the nape the skin runs on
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
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw. Where it juts out its floor shows from above, so that is painted like the rest.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0 and i > 1:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
            continue
        inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0))
        where = dict(outward=(0, 1, 0)) if k == 0 else dict(inside=inside)
        jaw.add(points, [uv + chin_corner for uv in flat], **where, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.420, 0.760, z(0.96)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.370, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.440, 0.555, z(1.30)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        # below the lip there is no skin to lie on: the plate hangs straight down from its edge
        skin_at = next(x for x in (wall(loft, d, y + 0.01 * i) for i in range(30)) if x > 0)
        return np.array([skin_at + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][0][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, 0.7 * out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    # below and behind, where the plate stands free, it has a narrow rim of one colour
    sunk = lambda p: p[0] - (0.10, 0, 0)
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(3)]
    edges = [([a[0], b[0], sunk(b), sunk(a)], (0.2, -1, 0)) for a, b in zip(lower, lower[1:])]
    edges += [([upper[3][0], lower[3][0], sunk(lower[3]), sunk(upper[3])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners in plates:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(side, 0, 0), island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)
        for corners, outward in edges:
            body.add([p * flip for p in corners], patch("rim"), outward=np.array(outward) * flip, island="rim")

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.014) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.046) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    # they take their light from the side that lies up when the fish flops
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across, light in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, (1, 0.2, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, (0, 1, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=light,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=5, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.014)
    lift(model)
    return model, parts


def lift(model):
    """Raises the finished animal. What the painters know of each place keeps the heights of the tables above."""
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():  # near and far share the tail fin
        face.points = [np.asarray(point, float) + (0, LIFT, 0) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = np.asarray(bone.pivot, float) + (0, LIFT, 0)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The two
# colours of the species share relief and shading; a painter asks `golden` only for its colours.

GROUND = ([0.00, 0.07, 0.22, 0.40, 0.56, 0.70, 0.83, 0.92, 1.00],
          [(88, 86, 66), (98, 95, 73), (122, 118, 91), (142, 137, 108), (156, 149, 120), (170, 162, 133), (184, 176, 149), (202, 194, 168), (210, 202, 178)])
GOLD = ([0.00, 0.07, 0.22, 0.40, 0.56, 0.70, 0.83, 0.92, 1.00],
        [(242, 150, 10), (250, 166, 10), (255, 180, 16), (255, 182, 20), (255, 177, 24), (255, 172, 32), (255, 173, 46), (255, 182, 64), (255, 192, 84)])
SADDLE = (62, 56, 44)
PALE = (204, 202, 168)
PALE_DIM = (180, 176, 142)
SPOT, SPOT_LOW = (92, 48, 36), (136, 84, 62)
GOLD_DEEP = (222, 104, 8)
WHITE = (236, 242, 236)


def shade(colour, amount, golden):
    """Darkens. Yellow that only loses light turns olive, so gold turns orange instead."""
    return colour * (1 - np.asarray(amount, float)[..., None] * (np.array([0.35, 1.0, 1.2]) if golden else 1.0))


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def scatter(mask, spacing, seed=7):
    """Places for spots on the texture, which shows the skin at its true size: random, but nowhere closer to each
    other than `spacing` (texels, an array) and nowhere further apart than that allows. Returns x, y."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(mask)
    order = rng.permutation(len(ys))
    free, found = mask.copy(), []
    for i in order:
        x, y = xs[i], ys[i]
        if not free[y, x]:
            continue
        found.append((x, y))
        reach = spacing[y, x]
        r = int(np.ceil(reach))
        y0, x0 = max(y - r, 0), max(x - r, 0)
        window = free[y0:y + r + 1, x0:x + r + 1]
        gy, gx = np.mgrid[y0:y0 + window.shape[0], x0:x0 + window.shape[1]]
        window &= np.hypot(gx - x, gy - y) >= reach
    return np.array(found)


def net(d, s, seed=40):
    """Strength 0..1 of the pale lines: the borders between irregular cells, which stand upright on the back and
    are frayed and torn by noise, so that only pieces of the net remain. `s` is the distance from the back."""
    px = d + 0.16 * s + 0.30 * (noise(d * 2.6, s * 2.6, seed) - 0.5) + 0.12 * (noise(d * 7, s * 7, seed + 1) - 0.5)
    py = s + 0.30 * (noise(d * 2.6, s * 2.6, seed + 2) - 0.5)
    wide, tall = 0.50, 0.72
    ix, iy = np.floor(px / wide), np.floor(py / tall)
    first, second = np.full(px.shape, 9.0), np.full(px.shape, 9.0)
    for ox in (-2, -1, 0, 1, 2):
        for oy in (-2, -1, 0, 1, 2):
            cx, cy = ix + ox, iy + oy
            mx = (cx + 0.5 + 0.62 * (paintkit.cell_random(cx, cy, seed + 3) - 0.5)) * wide
            my = (cy + 0.5 + 0.35 * (cx % 2) + 0.60 * (paintkit.cell_random(cx, cy, seed + 4) - 0.5)) * tall
            away = np.hypot(px - mx, (py - my) * 0.85)
            second = np.where(away < first, first, np.minimum(second, away))
            first = np.minimum(first, away)
    border = second - first
    torn = noise(d * 3.0, s * 2.6, seed + 5)
    return step(0.088, 0.044, border + 0.13 * (noise(d * 9, s * 9, seed + 6) - 0.5) + 0.20 * step(0.33, 0.18, torn))


def blocks(mask, size):
    """A function that gives all texels of a small block the value at its middle, which keeps marks crisp."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    by, bx = np.clip(ys // size * size + size // 2, 0, HEIGHT - 1), np.clip(xs // size * size + size // 2, 0, WIDTH - 1)
    return lambda values: np.where(mask[by, bx], values[by, bx], values)


def spotted(colour, mask, spacing, radius, strength, tint, seed):
    """Lays round spots of whole texels over a part; the arrays give size and depth of colour at each place."""
    for x, y in scatter(mask, spacing, seed):
        r = radius[y, x]
        # a spot has its middle on a texel or between four of them, whichever fits its size
        half = 0.5 if (int(round(2 * r)) % 2 == 0) else 0.0
        reach = int(np.ceil(r + 1))
        ys, xs = np.mgrid[max(y - reach, 0):min(y + reach + 1, HEIGHT), max(x - reach, 0):min(x + reach + 1, WIDTH)]
        away = np.hypot(xs - x - half, ys - y - half)
        inside = (away <= r) & mask[ys, xs]
        share = strength[y, x] * np.where(away > max(r - 0.6, 1.1), 0.60, 1.0)
        colour[ys[inside], xs[inside]] = mix(colour[ys[inside], xs[inside]], tint[y, x], share[inside])
    return colour


def line(d, y, points, half, soft=0.016):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(mask, attrs, golden):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    block = blocks(mask, 2)
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    head = ring <= GILL_RING

    # On the head the share of the girth means little, as the rings of the snout are short: height counts instead.
    low = np.interp(d, [0.2, 0.7, 1.4, 2.2, 2.8], [1.05, 0.72, 0.42, 0.26, 0.20])
    high = np.interp(d, [0.2, 0.4, 0.8, 1.25, 1.9, 2.46, 2.8], [1.48, 1.64, 1.91, 2.17, 2.44, 2.58, 2.62])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    down = np.where(ring < 5, 0.92 * fall, np.where(head, 0.5 * fall + 0.5 * t, t))
    down = np.clip(down + 0.05 * (noise(d * 1.8, t * 4, 1) - 0.5) + 0.02 * (noise(d * 6, t * 9, 2) - 0.5), 0, 1)
    colour = ramp(down, *(GOLD if golden else GROUND))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    form = np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0, 8.0],
                     [0.88, 0.94, 0.98, 1.02, 0.98, 1.06, 1.05, 1.09, 1.06, 1.12, 1.08, 1.10, 1.04, 1.0])
    colour *= (1 + (0.5 if golden else 1.0) * (form - 1))[..., None]

    bd, bs = block(d), block(arc)
    cloud = noise(d * 1.4, arc * 1.8, 3)
    if golden:
        # deeper orange on the back and in broad soft clouds; a few pale scales, and here and there a dark fleck
        colour = mix(colour, (246, 146, 8), 0.40 * step(0.50, 0.80, cloud) * step(0.80, 0.55, t))
        colour = mix(colour, (255, 206, 60), 0.35 * step(0.46, 0.20, cloud) * step(0.05, 0.25, t))
        colour = mix(colour, (255, 218, 96), 0.42 * net(bd, bs) * step(1.5, 0.7, arc) * step(2.0, 3.0, d))
        flecks = ((3.62, 0.62, 0.050), (3.73, 0.70, 0.034), (4.86, 1.32, 0.040), (2.16, 0.50, 0.030))
        for at, below, size in flecks:
            colour = mix(colour, (120, 62, 22), 0.75 * (np.hypot(d - at, arc - below) < size))
    else:
        colour = mix(colour, (88, 80, 58), 0.26 * step(0.50, 0.80, cloud) * step(0.86, 0.62, t))
        # Dark saddles under the dorsal fin, which the upright pale lines part from each other.
        saddle = step(1.02, 0.62, arc + 0.40 * (noise(d * 2.2, arc * 2.2, 4) - 0.5)) * step(2.1, 2.7, d) * step(6.7, 5.9, d)
        colour = mix(colour, SADDLE, 0.56 * saddle)
        # The net of pale lines, strongest on the upper flank. Lower down it dissolves into flecks between the spots.
        reach = step(2.10, 0.80, arc) * step(6.9, 5.9, d) * step(1.3, 2.3, d) * (0.55 + 0.45 * step(2.2, 3.0, d))
        lines = net(bd, bs) * reach
        colour = mix(colour, np.where((noise(bd * 2.6, bs * 2.6, 31) > 0.40)[..., None], PALE, PALE_DIM), 0.74 * lines)
        ragged = step(0.56, 0.64, noise(bd * 7.0, bs * 7.0, 33)) * step(0.7, 1.2, arc) * step(0.86, 0.70, t) * step(2.3, 3.0, d) * step(7.0, 6.2, d)
        colour = mix(colour, (184, 180, 146), 0.54 * ragged)

    # Fine rough scales: only a hint, as they are smaller than the spots.
    row = np.floor(ys / 3)
    along = xs / 3 + 0.5 * (row % 2)
    grain = paintkit.cell_random(np.floor(along), row, 5) - 0.5
    colour *= (1 + (0.030 if golden else 0.055) * grain)[..., None]
    line_at = np.interp(d, [2.6, 3.6, 4.6, 5.6, 6.6, 7.5], [0.275, 0.235, 0.250, 0.300, 0.400, 0.480])
    colour *= (1 - (0.10 if golden else 0.13) * (np.abs(t - line_at) * girth < 0.013) * (along % 1 < 0.7) * (d > 2.85))[..., None]

    colour = relief(colour, x, y, d, k, ring, t, golden)

    if not golden:
        # The spots cover the whole fish: small and close on the head, larger behind, faint at the belly.
        socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
        lips = (ring < 4.6) & (k > 3.75)
        open_skin = mask & (socket > 1.55) & ~lips & (np.abs(ring - PREOPERCLE - 0.5) > 0.42) & (ring < FIRST_CAUDAL + 0.75)
        open_skin &= ~((ring > GILL_RING - 0.10) & (ring < GILL_RING + 1.06) & (k > 2.6))
        size = np.interp(d, [0.3, 1.2, 2.4, 3.6, 6.0, 8.0], [1.0, 1.42, 1.5, 2.0, 2.0, 1.8])
        space = np.interp(d, [0.3, 1.2, 2.4, 3.6, 6.0, 8.0], [4.6, 5.8, 6.6, 7.6, 7.6, 7.0])
        jitter = paintkit.cell_random(xs, ys, 9)
        size = np.where(t > 0.80, np.minimum(size, 1.42), size + 0.5 * (jitter > 0.55) * (d > 3.2) - 0.5 * (jitter < 0.12) * (d > 3.2))
        strength = 0.68 * step(1.02, 0.80, down) * np.where(head, 0.92, 1.0)
        tint = ramp(np.clip(down, 0, 1), [0.0, 0.3, 0.6, 0.9], [(56, 32, 26), (82, 44, 33), SPOT, SPOT_LOW])
        colour = spotted(colour, open_skin, space, size, strength, tint, 7)

    # A dark line where fins stand on the body, shadow under the gill cover.
    dark = 0.5 if golden else 1.0
    colour = shade(colour, 0.26 * dark * (arc < 0.04) * (d > 2.75) * (d < 6.75), golden)
    colour = shade(colour, 0.20 * dark * ((girth - arc) < 0.04) * (d > 5.0) * (d < 6.35), golden)
    behind = ring - (GILL_RING + 1)
    colour = shade(colour, 0.44 * (behind >= 0) * step(0.22, 0.02, behind) * step(2.2, 4.0, k) * step(7.8, 7.0, k), golden)
    if golden:  # the root of the pectoral fin and the tail glow deeper
        colour = mix(colour, (244, 134, 14), 0.55 * step(1.0, 0.4, np.hypot((d - 2.84) / 0.34, (y - 0.80) / 0.30)) * (ring > GILL_RING))
        colour = mix(colour, (248, 150, 14), 0.6 * step(6.9, 7.8, d))
    else:
        colour = mix(colour, (104, 97, 75), 0.80 * step(7.0, 7.7, d))
    return colour


def relief(colour, x, y, d, k, ring, t, golden):
    """The bones of the head, drawn as light and shade: brow, cheek, preopercle, gill cover, jaw, nostrils."""
    dark = (150, 62, 4) if golden else (38, 30, 24)
    light = (255, 214, 84) if golden else (176, 170, 134)
    side = step(1.9, 2.5, k)
    # cheek: it bulges and falls to the preopercle, which has a pale rim and a dark crease behind it
    behind_edge = ring - PREOPERCLE
    cheek = (ring < PREOPERCLE) * side
    colour = colour * (1 + 0.10 * cheek * step(0.62, 0.08, np.hypot(d - 1.52, (y - 1.18) * 0.8)))[..., None]
    colour = mix(colour, light, 0.34 * step(2.7, 3.3, k) * step(-0.14, -0.06, behind_edge) * (behind_edge < 0) * step(7.6, 6.8, k))
    colour = mix(colour, dark, 0.34 * step(2.7, 3.3, k) * (behind_edge >= 0) * (behind_edge < 1.08) * step(7.9, 7.0, k))
    plate = (ring > PREOPERCLE + 1) & (ring <= GILL_RING)
    colour = colour * (1 + 0.08 * plate * side * step(0.45, 0.08, np.hypot(d - 2.32, (y - 1.10) * 0.8)))[..., None]
    # the gill cover: its upper edge, the flat spine, the pale skin along the rear edge
    colour = mix(colour, dark, 0.34 * plate * line(d, y, [(2.12, 1.76), (2.36, 1.74), (2.54, 1.62), (2.68, 1.46)], 0.014, 0.024))
    colour = mix(colour, light, 0.34 * plate * line(d, y, [(2.38, 1.36), (2.56, 1.30), (2.72, 1.27)], 0.016, 0.02))
    colour = mix(colour, light, 0.42 * plate * step(GILL_RING - 0.16, GILL_RING - 0.08, ring) * step(2.7, 3.2, k) * step(7.7, 7.0, k))
    # Under the edge of the skull lies the socket. The brow over it, dark in front and behind, gives the hunter's look.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, dark, (0.30 if golden else 0.52) * step(1.50, 1.18, socket) * (k > 1.6) * (ring < 6))
    colour = mix(colour, dark, (0.22 if golden else 0.42) * line(d, y, [(0.72, 1.76), (0.92, 1.885), (1.12, 1.91), (1.32, 1.86)], 0.012, 0.030) * (ring < 6) * (k > 1.2))
    colour = mix(colour, light, 0.16 * line(d, y, [(0.90, 1.52), (1.05, 1.49), (1.22, 1.54)], 0.010, 0.024) * (ring < 6))
    for at, size in (((0.770, 1.735), 0.024), ((0.690, 1.690), 0.017)):
        away = np.hypot(d - at[0], y - at[1])
        colour = mix(colour, (52, 28, 10) if golden else (18, 14, 12), 0.88 * (away < size) * (k > 1.0) * (ring < 5))
    # Upper jaw: the crease over the lip, the rolled lip itself, the groove in which the maxilla slides.
    jaw = ring < 5
    lip = jaw * (k > 4) * (k <= LIP + 0.01)
    tones = [(214, 104, 8), (244, 140, 16), (255, 172, 40), (246, 146, 24), (206, 96, 12)] if golden else [(66, 58, 44), (98, 90, 68), (134, 126, 98), (118, 108, 82), (74, 60, 48)]
    colour = mix(colour, ramp(k, [4.0, 4.3, 4.9, 5.4, 6.0], tones), 0.88 * lip * step(5.0, 4.4, ring))
    colour = mix(colour, dark, 0.55 * jaw * step(0.28, 0.08, np.abs(k - 4.0)) * step(4.6, 3.6, ring))
    away, share = paintkit.polyline_distance(d, y, [(0.38, 1.30), (0.82, 1.115), (1.20, 0.92), (1.43, 0.70)])
    colour = mix(colour, dark, 0.60 * step(0.052, 0.012, away / np.interp(share, [0.0, 0.35, 0.8, 1.0], [0.5, 1.0, 1.0, 0.9])) * (k > 2.5) * (ring < 6))
    return colour


def paint_jaw(attrs, golden):
    """The heavy lower lip with a sheen on its roll, a crease under it, a pale chin. Its floor turns into the mouth."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    if golden:
        tones = [(168, 58, 30), (232, 126, 16), (250, 156, 28), (255, 178, 44), (246, 152, 26), (208, 100, 10), (250, 164, 30), (252, 178, 48), (254, 188, 66)]
    else:
        tones = [(104, 52, 46), (92, 80, 62), (124, 116, 92), (146, 138, 112), (128, 118, 94), (84, 74, 57), (144, 136, 109), (166, 158, 130), (180, 172, 146)]
    colour = ramp(k, [0.35, 0.75, 1.3, 1.9, 2.5, 2.95, 3.12, 4.0, 5.0], tones)
    colour *= (1 + 0.08 * (noise(d * 6, k * 2.5 + x * 4, 6) - 0.5))[..., None]
    if not golden:  # small spots on the lip and in rows on the chin
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
        dots = (paintkit.cell_random(xs // 2, ys // 2, 91) > 0.80) & ((xs // 2 + ys // 2) % 2 == 0)
        colour = mix(colour, (96, 60, 48), 0.50 * dots * (k > 1.2) * (np.abs(k - 3) > 0.25) * step(4.9, 4.2, k) * (d > 0.30))
    return colour


def paint_maxilla(attrs, golden):
    """The plate: lighter along its middle, dark at both edges, pale at its broad blunt end."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    tones = [(214, 104, 8), (246, 144, 16), (255, 174, 36), (250, 158, 26), (212, 104, 12)] if golden else [(66, 58, 44), (104, 96, 74), (134, 126, 100), (122, 114, 88), (74, 64, 50)]
    colour = ramp(v, [0.0, 0.18, 0.45, 0.78, 1.0], tones)
    colour *= (1 + 0.08 * (noise(d * 6, y * 6, 51) - 0.5))[..., None]
    if not golden:
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
        dots = (paintkit.cell_random(xs // 2, ys // 2, 93) > 0.74) & ((xs // 2 + ys // 2) % 2 == 0)
        colour = mix(colour, (92, 54, 42), 0.50 * dots * (v > 0.2) * (v < 0.85))
    return mix(colour, (255, 200, 80) if golden else (164, 156, 126), 0.30 * step(1.10, 1.32, d))


def paint_eye(attrs, golden):
    """Brown iris, a thin pale golden ring round the big dark pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    tones = [(166, 96, 18), (140, 78, 16), (104, 56, 16)] if golden else [(140, 104, 62), (112, 82, 50), (74, 56, 38)]
    colour = ramp(b, [-0.9, 0.0, 0.9], tones)
    colour = np.where((radius < 0.66)[..., None], (255, 226, 130) if golden else (222, 190, 126), colour)
    colour = np.where((np.hypot(a / 1.08 + 0.02, b) < 0.55)[..., None], (14, 14, 20), colour)
    colour = mix(colour, (36, 44, 62), 0.6 * (radius < 0.50) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.88)[..., None], (112, 56, 12) if golden else (40, 32, 24), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (240, 242, 238), colour)
    return colour, radius <= 1.0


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


def rows_of_spots(m, colour, rows, tint, strength, first=0.06, last=1.0, seed=0, long=0.34):
    """Spots between the rays: one to each membrane and row, every second membrane set off by half a row. Towards the
    edge of the fin they stretch along the rays until they are streaks."""
    share = (m.along - first) / (last - first) * rows + 0.5 * (m.cell % 2) + 0.35 * (paintkit.cell_random(m.cell, 0 * m.cell, seed) - 0.5)
    number = np.floor(share)
    inside = share - number - 0.5
    kept = paintkit.cell_random(m.cell, number, seed + 1) > 0.10
    width = 0.26 + 0.08 * paintkit.cell_random(m.cell, number, seed + 2)
    size = np.hypot(inside / (long + 0.10 * m.along), (m.across - 0.5) / width)
    return mix(colour, tint, strength * kept * step(1.10, 0.85, size) * (m.along > first) * (m.along < last) * m.inside)


def paint_spines(m, p, q, fin, golden):
    """Eleven slender spines; the membrane between them is cut in behind each and has pale tips."""
    if golden:
        tones, bone = [(246, 158, 14), (244, 146, 12), (232, 118, 10), (218, 92, 10)], [(250, 172, 28), (246, 150, 20), (232, 108, 14)]
    else:
        tones, bone = [(94, 88, 67), (106, 98, 75), (92, 78, 61), (74, 58, 48)], [(116, 108, 82), (148, 138, 108), (186, 176, 144)]
    colour = ramp(m.along, [0.0, 0.35, 0.7, 1.0], tones)
    colour *= (1 + 0.12 * (noise(m.position * 30, m.along * 4, 61) - 0.5))[..., None]
    if not golden:
        colour = rows_of_spots(m, colour, 2.2, (70, 38, 30), 0.72, first=0.10, last=0.72, seed=63)
        colour = mix(colour, (150, 146, 116), 0.42 * step(0.58, 0.64, noise(p * 5, q * 5, 62)) * step(0.55, 0.30, m.along))
    thick = np.interp(m.along, [0.0, 1.0], [0.026, 0.012])
    spines = (m.ray < thick) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 1.0], bone), colour)
    colour = shade(colour, 0.22 * step(0.14, 0.0, m.along), golden)
    # behind each spine a flag of membrane rises almost to its tip and falls away to the next one
    limit = np.interp(m.across, [0.0, 0.16, 0.55, 1.0], [0.96, 0.90, 0.68, 0.72])
    colour = mix(colour, (255, 190, 70) if golden else (196, 190, 160), 0.55 * (m.along > limit - 0.12) * ~spines)
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, fin, golden, seed, rows, rim=0.026, front=False, dusk=1.0):
    """A soft-rayed fin: spots at its base that turn into dark streaks between pale rays, then a dark band and a
    narrow white edge. The golden one deepens to orange instead."""
    if golden:
        colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(254, 178, 20), (250, 160, 14), (238, 126, 10), (216, 84, 10)])
        colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, seed) - 0.5))[..., None]
        colour = rays_of(m, colour, (212, 98, 8), 0.42, thickness=0.0105)
        colour = mix(colour, (190, 66, 12), 0.6 * (edge_of(p, q, fin) < rim))
    else:
        colour = ramp(m.along, [0.0, 0.40, 0.80, 1.0], [(126, 119, 94), (124, 116, 92), (106, 94, 76), (82, 66, 57)])
        colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, seed) - 0.5))[..., None]
        colour = rays_of(m, colour, (148, 138, 110), 0.46, branch=2.0, thickness=0.0105)
        colour = rows_of_spots(m, colour, rows, (76, 42, 33), 0.68 * dusk, last=0.92, seed=seed, long=0.32)
        if front:
            colour = mix(colour, (88, 78, 60), 0.4 * step(0.14, 0.03, m.position))
        edge = edge_of(p, q, fin)
        colour = mix(colour, (52, 40, 40), 0.45 * step(0.16, 0.05, edge))
        colour = mix(colour, WHITE, 0.90 * (edge < rim))
    colour = shade(colour, 0.18 * step(0.12, 0.0, m.along), golden)
    return colour, rounded(m, 0.012)


def paint_pectoral(m, p, q, fin, golden):
    """Clear greyish membrane, painted pale, with dark rays; a dusky reddish band before the white margin."""
    edge = edge_of(p, q, fin)
    if golden:
        colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(244, 132, 12), (250, 152, 18), (252, 168, 32), (244, 140, 20)])
        colour = rays_of(m, colour, (222, 104, 10), 0.46, branch=0.62, thickness=0.0105)
        colour = mix(colour, (226, 100, 14), 0.55 * (edge < 0.028))
    else:
        colour = ramp(m.along, [0.0, 0.22, 0.60, 0.80, 1.0], [(128, 116, 90), (152, 144, 118), (146, 138, 116), (112, 86, 72), (96, 64, 54)])
        colour = rays_of(m, colour, (84, 68, 55), 0.52, branch=0.62, thickness=0.0105)
        colour = mix(colour, WHITE, 0.90 * (edge < 0.036))
    colour = shade(colour, 0.08 * (noise(m.position * 22, m.along * 5, 71) - 0.5) + 0.16 * step(0.10, 0.0, m.along), golden)
    return colour, rounded(m, 0.018)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin, golden: paint_soft(m, p, q, fin, golden, 81, 4, front=True),
    "anal": lambda m, p, q, fin, golden: paint_soft(m, p, q, fin, golden, 84, 4),
    "caudal": lambda m, p, q, fin, golden: paint_soft(m, p, q, fin, golden, 87, 8, rim=0.034),
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin, golden: paint_soft(m, p, q, fin, golden, 90, 6, dusk=0.7),
}


def paint(model, parts, golden=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs, gold: paint_jaw(attrs, gold)), ("maxilla", lambda mask, attrs, gold: paint_maxilla(attrs, gold))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs, golden)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 60, 34) if golden else (112, 60, 52)), ("gills", (150, 60, 12) if golden else (52, 34, 28)), ("rim", (206, 100, 12) if golden else (78, 68, 54))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs, golden)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin, golden)
        inside = True if name == "dorsal_1" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Standing in the water above the rocks: the pectorals scull in turn, the hind fins ripple, it breathes.
    idle = animkit.Clip(2.6, 36)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 2.4, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-8 + 15 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.6 lengths a second with a calm, long beat; the pectorals lie half folded, the spines low.
    swim = animkit.Clip(0.65, 16)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 4.6, 55), ("tail", 7.4, 110), ("caudal_fin", 10.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (18 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 5))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 1.5 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.72, 1))
    swim.hold("dorsal_fin_1", "rotation", (-3.0, 0, 0))
    clips["swim"] = swim

    # Darting: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.34, 24)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 10.0, 55), ("tail", 15.0, 110), ("caudal_fin", 18.0, 170)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (10, sign * 30, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 14, 0))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    dart.hold("dorsal_fin_1", "rotation", (-5.0, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    dart.hold("dorsal_fin_2", "rotation", (-4, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.5, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.92 + 0.40 * max(0.0, -curl(phase)), 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.5, 1.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
        paintkit.save(ASSETS / f"textures/entity/{NAME}_golden.png", *paint(fish, fin_parts, golden=True))
