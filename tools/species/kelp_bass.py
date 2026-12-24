"""Kelp bass or calico bass (Paralabrax clathratus): model, texture and animations.

    python tools/species/kelp_bass.py            writes the three asset files
    python tools/species/kelp_bass.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the tip of the
lower jaw to the corners of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the lowest point of the anal fin less LIFT, with the belly at 0.2. Proportions are measured on two
fish photographed flat from the side, with the deeper body of an adult seen in the water: head 30 % of the
total length, greatest depth 25 %, tail stalk 10 %, dorsal fin from 30 to 71 %, anal fin from 55 to 66 %.
The third and fourth dorsal spines are the longest. Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "kelp_bass"
WIDTH, HEIGHT = 512, 256
DENSITY = 71        # texels per unit: a scale is three texels wide
EYE_DENSITY = 100
LENGTH = 6.4
LIFT = 0.12


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.60, 1.625, 0.208, 0.385),
    (1.85, 1.725, 0.202, 0.400),
    (2.20, 1.795, 0.200, 0.406),
    (2.60, 1.805, 0.200, 0.398),
    (3.05, 1.755, 0.225, 0.372),
    (3.45, 1.660, 0.275, 0.335),
    (4.00, 1.475, 0.385, 0.262),
    (4.42, 1.300, 0.468, 0.200),
    (4.80, 1.180, 0.505, 0.148),
    (5.12, 1.155, 0.495, 0.108),
    (5.60, 1.170, 0.480, 0.080),
])
JOINTS = (3.45, 4.80, 5.12)         # body | rear | tail | caudal fin
AXIS = 0.825                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.52, 0.070), (0.85, 0.245), (1.00, 0.49), (0.95, 0.68), (0.75, 0.840), (0.41, 0.960)]
TAIL_SHAPE = [(0.58, 0.090), (0.88, 0.270), (1.00, 0.48), (0.96, 0.66), (0.78, 0.825), (0.45, 0.950)]
POINTS = 8      # of a half ring
WIDEST = 3      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides. On rings 0 to 4 the upper jaw has a crease (3), a rolled lip (4) and the lip's lower edge
# (5); the palate behind it is vaulted. Between points 1 and 2 lies the flat that carries the eye.
HEAD = [
    [(0.215, 0.000, 0.900), (0.165, 0.000, 0.850), (0.138, 0.000, 0.810), (0.135, 0.000, 0.775),
     (0.078, 0.000, 0.735), (0.095, 0.000, 0.658), (0.175, 0.000, 0.675), (0.220, 0.000, 0.680)],
    [(0.330, 0.000, 0.960), (0.300, 0.112, 0.905), (0.275, 0.143, 0.825), (0.255, 0.156, 0.745),
     (0.188, 0.182, 0.700), (0.205, 0.172, 0.625), (0.270, 0.088, 0.655), (0.300, 0.000, 0.665)],
    [(0.460, 0.000, 1.035), (0.450, 0.142, 0.975), (0.440, 0.200, 0.800), (0.430, 0.230, 0.665),
     (0.390, 0.262, 0.615), (0.405, 0.247, 0.545), (0.430, 0.128, 0.595), (0.450, 0.000, 0.612)],
    [(0.590, 0.000, 1.110), (0.585, 0.166, 1.050), (0.580, 0.244, 0.770), (0.600, 0.274, 0.600),
     (0.595, 0.302, 0.540), (0.600, 0.284, 0.475), (0.600, 0.148, 0.545), (0.600, 0.000, 0.565)],
    [(0.970, 0.000, 1.328), (0.970, 0.200, 1.248), (0.970, 0.306, 0.760), (0.900, 0.324, 0.530),
     (0.820, 0.328, 0.440), (0.760, 0.310, 0.385), (0.770, 0.155, 0.450), (0.770, 0.000, 0.470)],
    # behind the corner of the mouth: the last points are the throat
    [(1.130, 0.000, 1.413), (1.130, 0.228, 1.325), (1.110, 0.332, 0.820), (1.080, 0.364, 0.560),
     (1.020, 0.356, 0.410), (0.930, 0.290, 0.320), (0.870, 0.170, 0.300), (0.840, 0.000, 0.292)],
    # edge of the preopercle
    [(1.340, 0.000, 1.513), (1.320, 0.256, 1.405), (1.310, 0.356, 0.930), (1.370, 0.396, 0.660),
     (1.390, 0.390, 0.460), (1.290, 0.328, 0.295), (1.180, 0.188, 0.235), (1.120, 0.000, 0.240)],
    # the gill cover: its bulge, then its edge with the blunt point, from which it runs far forward to the throat
    [(1.550, 0.000, 1.603), (1.555, 0.268, 1.488), (1.600, 0.366, 1.020), (1.660, 0.406, 0.740),
     (1.620, 0.401, 0.500), (1.480, 0.340, 0.300), (1.310, 0.196, 0.213), (1.220, 0.000, 0.215)],
    [(1.730, 0.000, 1.679), (1.755, 0.276, 1.555), (1.850, 0.376, 1.060), (1.910, 0.412, 0.800),
     (1.800, 0.404, 0.530), (1.600, 0.345, 0.305), (1.410, 0.200, 0.206), (1.310, 0.000, 0.207)],
]
STEP = (0.0, 0.002, 0.020, 0.046, 0.046, 0.033, 0.013, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.004)], axis=1)
    # the flesh of the tail thins out to nothing on the fin in a blunt curve
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.12
    end[:, 2] += (0.16, 0.24, 0.34, 0.38, 0.36, 0.28, 0.20, 0.16)
    return [
        *head,
        shoulder,
        section([2.10, 2.12, 2.20, 2.32, 2.26, 2.12, 1.96, 1.90], BODY_SHAPE),
        section([2.80, 2.80, 2.82, 2.86, 2.84, 2.80, 2.74, 2.72], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.00, BODY_SHAPE),
        section(4.42, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 8, 12, 15, 16
EYE = dict(d=0.775, y=0.905, radius=0.150)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (400, 2), "jaw": (418, 134), "pectoral": (418, 194), "dorsal_1": (2, 152), "dorsal_2": (174, 161), "anal": (290, 161),
          "maxilla": (2, 222), "pelvic": (60, 222), "eye": (140, 217), "mouth": (180, 222), "gills": (190, 222), "rim": (200, 222)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 10


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One dorsal fin in two parts, which share the last spine. Ten spines: two short ones, then the tall third and
    # fourth, from which the fin falls to a notch before the higher, rounded soft part.
    bases = np.linspace(1.92, 3.36, SPINES)
    lengths = [0.17, 0.33, 0.66, 0.67, 0.59, 0.49, 0.40, 0.34, 0.30, 0.31]
    angles = np.radians([20, 20, 21, 25, 29, 33, 37, 40, 42, 42])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(3.68, 2.025), (3.84, 2.090), (4.02, 2.070), (4.24, 1.960), (4.48, 1.800), (4.70, 1.640), (4.785, 1.545), (4.780, 1.460), (4.700, 1.365), (4.620, 1.310)], 14)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(3.45, 4.52, 14), soft))]
    # three spines, the second stout, and seven soft rays
    bases = np.concatenate([[3.50, 3.57, 3.65], np.linspace(3.74, 4.24, 7)])
    tips = np.concatenate([[(3.62, 0.170), (3.76, 0.055), (3.88, 0.025)],
                           along_contour([(4.02, -0.045), (4.20, -0.105), (4.36, -0.118), (4.48, -0.070), (4.545, 0.030), (4.540, 0.160), (4.480, 0.280)], 7)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: broad, its edge hardly hollow between corners that are a little rounded.
    half = along_contour([(LENGTH - 0.130, 0.0), (LENGTH - 0.122, 0.24), (LENGTH - 0.085, 0.48), (LENGTH - 0.030, 0.68), (LENGTH, 0.780), (LENGTH - 0.012, 0.830), (LENGTH - 0.060, 0.850), (LENGTH - 0.23, 0.800)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((5.08, AXIS + 0.32 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour(np.array([(0.98, 0.520), (1.18, 0.500), (1.32, 0.390), (1.385, 0.200), (1.380, -0.020), (1.310, -0.235), (1.170, -0.420), (0.970, -0.525), (0.740, -0.545), (0.520, -0.470)]) * 0.68, 16)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.115, -0.115, 16), tips)]
    tips = along_contour(np.array([(1.05, 0.235), (1.17, 0.180), (1.20, 0.050), (1.12, -0.110), (0.92, -0.225), (0.68, -0.245)]) * 0.70, 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.060, -0.060, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 5, 9], embed=0.14),
        "dorsal_2": Fin(dorsal_2, [0, 3, 7, 11, 14], embed=0.09),
        "anal": Fin(anal[::-1], [0, 2, 5, 9], embed=0.09),
        "caudal": Fin(caudal, [0, 3, 8, 13, 16], embed=0.05),
        "pectoral": Fin(pectoral, [0, 5, 10, 15], embed=0.07),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.365, 0.590, z(1.93)])
PECTORAL_ALONG = unit([0.46, -0.14, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.150, 0.250, z(2.04)])
PELVIC_ALONG = unit([0.26, -0.34, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.36, 0.93, 0]), PELVIC_ALONG))

# The lower jaw: a trough that juts out a little beyond the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, the crease under it, side of
# the chin, middle of the chin.
JAW = [
    [(0.170, 0.000, 0.615), (0.090, 0.000, 0.668), (0.000, 0.000, 0.612), (0.020, 0.000, 0.545), (0.060, 0.000, 0.505), (0.130, 0.000, 0.468)],
    [(0.200, 0.000, 0.600), (0.145, 0.112, 0.655), (0.060, 0.158, 0.598), (0.090, 0.146, 0.525), (0.145, 0.100, 0.470), (0.210, 0.000, 0.440)],
    [(0.420, 0.000, 0.500), (0.385, 0.208, 0.575), (0.330, 0.258, 0.508), (0.360, 0.234, 0.432), (0.400, 0.158, 0.380), (0.440, 0.000, 0.358)],
    [(0.930, 0.000, 0.340), (0.870, 0.292, 0.365), (0.840, 0.306, 0.332), (0.840, 0.280, 0.306), (0.860, 0.165, 0.287), (0.860, 0.000, 0.280)],
]
JAW_CENTRES = [(ring[1][2] + ring[5][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.365, z(0.83)])
GAPE = 32  # degrees of a wide strike

# The maxilla, the broad plate that ends below the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.42, 0.632), (0.44, 0.552), 0.018), ((0.62, 0.572), (0.58, 0.440), 0.028), ((0.855, 0.485), (0.775, 0.325), 0.030)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 7), range(0, 5), sides=(1,)):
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
    model.bone("root", None, (0, 0.95, 0))
    body = model.bone("body", "root", (0, 0.95, z(2.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.92), z(1.92)))
    model.bone("dorsal_fin_2", "rear", (0, top(3.36), z(3.36)))
    model.bone("anal_fin", "rear", (0, bot(3.50), z(3.50)))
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 5 and k >= LIP:          # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING and 2 <= k <= 5:  # the edge of the gill cover; on the nape the skin runs on
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is. It does
    # without the point beside the middle of the belly, which is hardly missed.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = np.delete(loft.rings[index], 6, axis=0)
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.06 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw. Where it juts out its floor shows from above, so that is painted like the rest.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0 and i > 1:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
            continue
        inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.14 if i == 0 else 0))
        where = dict(outward=(0, 1, 0)) if k == 0 else dict(inside=inside)
        jaw.add(points, [uv + chin_corner for uv in flat], **where, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.272, 0.462, z(0.62)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.240, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.286, 0.345, z(0.80)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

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
    sunk = lambda p: p[0] - (0.07, 0, 0)
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(len(MAXILLA) - 1)]
    edges = [([a[0], b[0], sunk(b), sunk(a)], (0.2, -1, 0)) for a, b in zip(lower[1:], lower[2:])]
    edges += [([upper[-1][0], lower[-1][0], sunk(lower[-1]), sunk(upper[-1])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners in plates:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(side, 0, 0), island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)
        for corners, outward in edges:
            body.add([p * flip for p in corners], patch("rim"), outward=np.array(outward) * flip, island="rim")

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 1), (4, 1), (4, 2), (3, 2))])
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
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.036) for a in angles]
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
                  mouth=5, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.022)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0125)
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
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The skin by the share of the girth from the back: once where it is dark, once in the pale blotches between.
DARK = ([0.00, 0.10, 0.25, 0.40, 0.55, 0.70, 1.00],
        [(62, 59, 38), (68, 62, 40), (74, 65, 43), (76, 65, 43), (92, 80, 56), (134, 124, 100), (168, 160, 140)])
LIGHT = ([0.00, 0.10, 0.25, 0.42, 0.56, 0.68, 0.82, 1.00],
         [(166, 168, 134), (196, 193, 154), (238, 230, 184), (246, 237, 194), (222, 214, 182), (218, 212, 188), (230, 226, 208), (240, 237, 222)])
CHEEK = ([0.0, 0.12, 0.30, 0.50, 0.70, 0.86, 1.0],
         [(78, 72, 46), (92, 84, 52), (142, 129, 84), (190, 176, 122), (206, 192, 136), (212, 201, 152), (218, 208, 168)])
INK = (40, 35, 25)
OLIVE = (118, 106, 66)
CREAM = (222, 212, 162)
YELLOW = (178, 162, 90)

# The pale blotches, set by eye as they stand on living fish: place along the body, share of the girth from the
# back, half length, half height (as a share of the girth), strength. Two broken rows, whose blotches are nowhere
# the same size nor quite above each other, and dim ones along the foot of the dorsal fin.
BLOTCHES = [
    (1.36, 0.170, 0.06, 0.030, 0.55), (1.58, 0.110, 0.08, 0.030, 0.60), (1.62, 0.235, 0.09, 0.040, 0.65),
    (2.16, 0.065, 0.11, 0.030, 0.55), (2.66, 0.055, 0.17, 0.034, 0.80), (3.17, 0.060, 0.10, 0.028, 0.60), (3.60, 0.080, 0.21, 0.046, 0.90), (4.20, 0.085, 0.12, 0.050, 0.75), (4.56, 0.075, 0.09, 0.050, 0.60),
    (1.93, 0.250, 0.11, 0.070, 0.75), (2.12, 0.180, 0.05, 0.026, 0.65), (2.36, 0.245, 0.14, 0.068, 1.00), (2.61, 0.165, 0.05, 0.026, 0.80), (2.70, 0.300, 0.04, 0.026, 0.60), (2.95, 0.225, 0.12, 0.042, 0.90),
    (3.10, 0.270, 0.08, 0.038, 0.85), (3.43, 0.215, 0.07, 0.055, 0.95), (3.62, 0.285, 0.05, 0.034, 0.70), (3.87, 0.235, 0.12, 0.050, 0.85), (4.17, 0.290, 0.07, 0.060, 0.90), (4.36, 0.215, 0.05, 0.036, 0.65), (4.60, 0.285, 0.10, 0.055, 0.80), (4.98, 0.225, 0.08, 0.060, 0.70),
    (2.07, 0.420, 0.10, 0.080, 0.88), (2.24, 0.500, 0.07, 0.050, 0.75), (2.52, 0.440, 0.17, 0.076, 1.00), (2.60, 0.540, 0.08, 0.050, 0.85), (2.98, 0.455, 0.12, 0.086, 1.00), (3.20, 0.420, 0.10, 0.046, 0.85), (3.24, 0.540, 0.05, 0.060, 0.70),
    (3.53, 0.465, 0.15, 0.070, 1.00), (3.84, 0.430, 0.07, 0.044, 0.80), (3.97, 0.505, 0.09, 0.060, 0.92), (4.30, 0.445, 0.13, 0.064, 0.92), (4.48, 0.530, 0.06, 0.050, 0.80), (4.73, 0.465, 0.10, 0.066, 0.85), (5.03, 0.420, 0.08, 0.050, 0.70), (5.16, 0.520, 0.08, 0.060, 0.70),
]


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def scales(mask):
    """The lattice of the scales, three texels wide and set off by half in every second row: a function that gives every
    texel of a scale the value at its middle, the number of the scale, and the texels of its rear edge."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = ys // 3
    shift = np.where(row % 2 == 1, 2, 0)
    column = (xs + shift) // 3
    my, mx = np.clip(row * 3 + 1, 0, HEIGHT - 1), np.clip(column * 3 - shift + 1, 0, WIDTH - 1)
    edge = ((xs + shift) % 3 == 2) | (((xs + shift) % 3 == 1) & (ys % 3 == 2))
    return lambda values: np.where(mask[my, mx], values[my, mx], values), column, row, edge


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def flecks(d, s, size, share, seed):
    """Strength 0..1 of round flecks, one in some cells of a grid, each in a place and size of its own."""
    best = np.zeros(d.shape)
    ix, iy = np.floor(d / size), np.floor(s / size)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            random = [paintkit.cell_random(cx, cy, seed + i) for i in range(4)]
            away = np.hypot(d - (cx + 0.2 + 0.6 * random[0]) * size, s - (cy + 0.2 + 0.6 * random[1]) * size)
            radius = size * (0.22 + 0.16 * random[2])
            best = np.maximum(best, step(radius * 1.25, radius * 0.75, away) * (random[3] < share))
    return best


def paleness(d, t):
    """How far a place belongs to one of the pale blotches: 1 in its middle, 0 outside. Their outlines are frayed."""
    pd = d + 0.16 * (t - 0.4) + 0.14 * (noise(d * 3.4, t * 9, 11) - 0.5) + 0.09 * (noise(d * 9, t * 22, 12) - 0.5)
    pt = t + 0.080 * (noise(d * 3.4, t * 9, 13) - 0.5) + 0.036 * (noise(d * 9, t * 22, 14) - 0.5)
    best = np.zeros(d.shape)
    for at, share, long, high, strength in BLOTCHES:
        long, high = 1.10 * long, 1.12 * high  # the fraying takes away about as much
        away = ((np.abs(pd - at) / long) ** 2.4 + (np.abs(pt - share) / high) ** 2.4) ** (1 / 2.4)
        best = np.maximum(best, strength * step(1.35, 0.75, away))
    return best


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    scale, column, row, rear = scales(mask)
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    sd, st = scale(d), scale(t)
    chance = paintkit.cell_random(column, row, 5)

    # The trunk. The dark of the back ends below the middle in a fringe, longest between the blotches.
    pale = paleness(sd, st)
    columns = 0.5 + 0.5 * np.cos(2 * np.pi * (sd - 2.30 + 0.16 * noise(sd * 1.7, st * 3, 15)) / 0.50)
    limit = 0.545 + 0.085 * columns + 0.15 * (noise(sd * 4.2, st * 5, 16) - 0.5) + 0.05 * step(4.2, 5.0, sd)
    dark = step(limit + 0.055, limit - 0.055, st) * (1 - pale)
    dark = np.clip(dark + 0.80 * (chance - 0.5) * step(0.0, 0.25, dark) * step(1.0, 0.80, dark), 0, 1)
    # single pale scales strewn over the dark, single dark ones over the pale
    dark *= 1 - 0.62 * (paintkit.cell_random(column, row, 6) > 0.90 - 0.10 * (noise(sd * 2, st * 5, 24) > 0.6)) * step(0.08, 0.16, st)
    ground = ramp(t, *LIGHT)
    deep = ramp(t, *DARK)
    deep = mix(deep, OLIVE, 0.42 * step(0.42, 0.72, noise(d * 2.2, arc * 3.0, 17)))
    deep = mix(deep, INK, 0.36 * step(0.50, 0.78, noise(d * 2.6, arc * 3.4, 18)) * step(0.60, 0.40, t))
    colour = mix(ground, deep, dark)
    # On the pale flank each scale keeps a dark rear edge close to the dark parts: the net at the rim of the blotches.
    near = step(limit + 0.16, limit + 0.02, t) * step(0.10, 0.20, t)
    colour = mix(colour, (96, 82, 56), 0.44 * rear * near * (1 - dark) * step(0.98, 0.55, pale + 0.35 * (chance - 0.5)))
    # faint dusky bars and clouds on the lower flank
    dusk = step(0.50, 0.80, noise(d * 2.4, t * 4, 19)) * step(0.56, 0.64, t) * step(0.90, 0.72, t)
    colour = mix(colour, (150, 142, 120), 0.30 * dusk)
    colour *= (1 + 0.055 * (chance - 0.5) - 0.045 * rear * (1 - 0.5 * dark))[..., None]
    line_at = np.interp(d, [1.9, 2.6, 3.4, 4.2, 5.2], [0.300, 0.270, 0.290, 0.355, 0.460])
    colour *= (1 - 0.14 * (np.abs(t - line_at) * girth < 0.010) * ((column % 2) == 0) * (d > 1.95))[..., None]
    # The tail stalk dissolves into flecks and turns into the colour of the fin.
    colour = mix(colour, (112, 103, 72), 0.72 * step(5.08, 5.42, d))

    # The head: olive on top, brassy on cheek and gill cover, with the clouds that run down from the nape.
    low = np.interp(d, [0.15, 0.45, 0.9, 1.4, 1.9], [0.62, 0.46, 0.31, 0.22, 0.20])
    high = np.interp(d, [0.15, 0.3, 0.6, 1.0, 1.4, 1.75], [0.84, 0.94, 1.115, 1.34, 1.54, 1.69])
    fall = np.clip((high - y) / (high - low), 0, 1)
    fall = np.clip(fall + 0.10 * (noise(d * 3, y * 4, 1) - 0.5), 0, 1)
    face = ramp(fall, *CHEEK)
    smudge = step(0.50, 0.72, noise(d * 5.0 + y * 2.2, y * 2.4 - d * 1.0, 21)) * step(0.86, 0.62, fall) * step(0.85, 1.10, d)
    face = mix(face, (82, 72, 48), 0.80 * smudge)
    face = mix(face, CREAM, 0.42 * flecks(d, arc, 0.098, 0.52, 35) * step(0.42, 0.20, fall) * step(0.35, 0.55, d))
    face = mix(face, (126, 92, 50), 0.46 * flecks(d + 0.03, y, 0.080, 0.38, 26) * step(0.22, 0.36, fall) * step(0.86, 0.70, fall))
    face *= (1 + 0.06 * (chance - 0.5) - 0.04 * rear * (d > 1.0))[..., None]
    head = np.where(ring <= GILL_RING, step(1.0, 0.55, step(1.18, 1.62, d + 0.25 * (noise(d * 5, y * 5, 25) - 0.5)) * step(0.58, 0.28, fall)), 0.0)
    colour = mix(colour, face, head)

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    form = np.interp(k, [0.0, 0.95, 1.05, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0],
                     [0.92, 0.97, 1.00, 0.98, 1.05, 1.04, 1.08, 1.06, 1.11, 1.08, 1.10, 1.05, 1.0])
    colour *= form[..., None]

    colour = relief(colour, d, y, k, ring)

    # Shadow where fins stand on the body and under the gill cover.
    colour *= (1 - 0.24 * (arc < 0.03) * (d > 1.95) * (d < 4.5))[..., None]
    colour *= (1 - 0.18 * ((girth - arc) < 0.03) * (d > 3.5) * (d < 4.25))[..., None]
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.46 * (behind >= 0) * step(0.26, 0.02, behind) * step(1.2, 3.0, k) * step(6.8, 6.0, k))[..., None]
    # the dark skin at the root of the pectoral fin
    colour = mix(colour, (92, 78, 52), 0.55 * step(1.0, 0.5, np.hypot((d - 1.97) / 0.12, (y - 0.60) / 0.20)) * (ring > GILL_RING))
    return colour


def relief(colour, d, y, k, ring):
    """The bones of the head, drawn as light and shade: brow, cheek, preopercle, gill cover, jaw, nostrils."""
    dark, light = (52, 44, 28), (218, 206, 150)
    side = step(0.9, 1.5, k)
    behind_edge = ring - PREOPERCLE
    colour = colour * (1 + 0.08 * (ring < PREOPERCLE) * side * step(0.42, 0.06, np.hypot(d - 1.10, (y - 0.66) * 0.8)))[..., None]
    # the preopercle: a pale rim and behind it a crease, darkest at its middle height
    colour = mix(colour, light, 0.36 * step(1.6, 2.2, k) * step(-0.22, -0.10, behind_edge) * (behind_edge < 0) * step(6.6, 5.8, k))
    colour = mix(colour, dark, 0.66 * step(1.6, 2.3, k) * (behind_edge >= 0) * step(0.24, 0.10, behind_edge) * step(6.6, 5.4, k))
    plate = (ring > PREOPERCLE + 0.3) & (ring <= GILL_RING)
    colour = colour * (1 + 0.07 * plate * side * step(0.32, 0.06, np.hypot(d - 1.64, (y - 0.72) * 0.8)))[..., None]
    # the gill cover: its upper edge, its flat spines, the skin along the rear edge
    colour = mix(colour, dark, 0.40 * plate * line(d, y, [(1.48, 1.14), (1.64, 1.12), (1.77, 1.04), (1.86, 0.93)], 0.010, 0.018))
    colour = mix(colour, light, 0.36 * plate * line(d, y, [(1.66, 0.86), (1.78, 0.83), (1.88, 0.80)], 0.010, 0.016))
    colour = mix(colour, (124, 108, 62), 0.55 * plate * step(GILL_RING - 0.24, GILL_RING - 0.10, ring) * step(1.7, 2.2, k) * step(6.7, 6.0, k))
    # the dark streak behind the mouth and a fainter one from the eye to the gill cover
    colour = mix(colour, dark, 0.72 * line(d, y, [(0.90, 0.575), (1.00, 0.52), (1.10, 0.465)], 0.014, 0.022) * (ring < PREOPERCLE))
    colour = mix(colour, dark, 0.34 * line(d, y, [(0.97, 0.86), (1.12, 0.84), (1.28, 0.78)], 0.016, 0.040) * (ring < PREOPERCLE))
    # The socket, and over it the brow, which gives the hunter's look.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, dark, 0.46 * step(1.42, 1.16, socket) * (k > 0.7) * (ring < 6))
    colour = mix(colour, light, 0.24 * line(d, y, [(0.62, 0.705), (0.76, 0.685), (0.92, 0.730)], 0.008, 0.018) * (ring < 6))
    for at, size in (((0.555, 0.955), 0.018), ((0.490, 0.925), 0.013)):
        colour = mix(colour, (24, 20, 14), 0.85 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 0.5) * (ring < 5))
    # Upper jaw: the crease over the lip, the rolled lip itself, the groove in which the maxilla slides.
    jaw = ring < 5
    lip = jaw * (k > 3) * (k <= LIP + 0.01)
    tones = [(78, 68, 42), (116, 102, 62), (152, 137, 86), (138, 122, 74), (84, 68, 42)]
    colour = mix(colour, ramp(k, [3.0, 3.3, 3.9, 4.4, 5.0], tones), 0.88 * lip * step(5.0, 4.4, ring))
    colour = mix(colour, dark, 0.50 * jaw * step(0.28, 0.08, np.abs(k - 3.0)) * step(4.6, 3.6, ring))
    away, share = paintkit.polyline_distance(d, y, [(0.28, 0.715), (0.58, 0.595), (0.80, 0.510), (0.885, 0.440)])
    colour = mix(colour, dark, 0.50 * step(0.036, 0.008, away / np.interp(share, [0.0, 0.35, 0.8, 1.0], [0.5, 1.0, 1.0, 0.9])) * (k > 1.5) * (ring < 6))
    return colour


def paint_jaw(attrs):
    """The heavy lower lip with a sheen on its roll, a crease under it, a yellowish chin. Its floor turns into the mouth."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    tones = [(120, 80, 62), (104, 88, 54), (118, 104, 64), (164, 149, 96), (166, 151, 96), (118, 104, 62), (184, 170, 112), (202, 190, 138), (212, 202, 158)]
    colour = ramp(k, [0.35, 0.75, 1.3, 1.9, 2.5, 2.95, 3.12, 4.0, 5.0], tones)
    colour = mix(colour, (116, 98, 58), 0.26 * step(0.50, 0.85, noise(d * 8, k * 1.6 + x * 5, 6)) * (k > 1.0) * (k < 4.6))
    return colour * (1 + 0.06 * (noise(d * 9, k * 2.5 + x * 6, 7) - 0.5))[..., None]


def paint_maxilla(attrs):
    """The plate: lighter along its middle, dark at both edges, pale at its broad blunt end."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.0, 0.18, 0.45, 0.78, 1.0], [(92, 80, 48), (146, 130, 78), (182, 166, 104), (166, 148, 90), (98, 84, 50)])
    colour *= (1 + 0.08 * (noise(d * 9, y * 9, 51) - 0.5))[..., None]
    return mix(colour, (208, 194, 130), 0.40 * step(0.62, 0.78, d))


def paint_eye(attrs):
    """Amber iris, darker above, a thin bright ring round the big dark pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.1, 0.9], [(214, 156, 72), (194, 128, 52), (122, 82, 40)])
    colour = np.where((radius < 0.62)[..., None], (232, 190, 104), colour)
    colour = np.where((np.hypot(a / 1.08 + 0.02, b) < 0.52)[..., None], (14, 15, 20), colour)
    colour = mix(colour, (36, 46, 62), 0.6 * (radius < 0.47) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.88)[..., None], (58, 44, 26), colour)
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


def blotched(m, colour, tint, strength, seed, wide=9.0, high=3.2):
    """Cloudy blotches on a fin, crossing its rays."""
    return mix(colour, tint, strength * step(0.52, 0.66, noise(m.position * wide, m.along * high, seed)))


def paint_spines(m, p, q, fin):
    """Ten stout spines; the membrane between them is cut in behind each and carries pale blotches on dusky olive."""
    colour = ramp(m.along, [0.0, 0.35, 0.7, 1.0], [(82, 74, 48), (100, 90, 58), (104, 90, 58), (80, 66, 44)])
    colour = blotched(m, colour, (184, 174, 126), 0.62, 61, wide=11.0, high=2.6)
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 4, 62) - 0.5))[..., None]
    thick = np.interp(m.along, [0.0, 1.0], [0.020, 0.009])
    spines = (m.ray < thick) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(108, 96, 60), (142, 126, 80), (156, 140, 92)]), colour)
    colour *= (1 - 0.20 * step(0.14, 0.0, m.along))[..., None]
    # behind each spine a flag of membrane rises almost to its tip and falls away to the next one
    limit = np.interp(m.across, [0.0, 0.16, 0.55, 1.0], [0.96, 0.88, 0.66, 0.68])
    colour = mix(colour, (52, 42, 28), 0.55 * (m.along > limit - 0.13) * ~spines)
    # From afar the back lies a little lower than from near, so the part of the fin sunk into it is painted too.
    sunk = (q < top(p)) & (p > fin.rays[0, 0, 0]) & (p < fin.rays[-1, 0, 0])
    colour = np.where((sunk & ~m.inside)[..., None], (66, 59, 38), colour)
    return colour, (m.inside & (m.along <= limit)) | spines | sunk


def paint_soft(m, p, q, fin, tones, ray, seed, rim=0.05, rim_colour=YELLOW, clouds=0.4, branch=0.55, strength=0.5):
    """A soft-rayed fin: dusky olive between lighter rays, clouded, with a yellowish edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], tones)
    colour = blotched(m, colour, (76, 66, 40), clouds, seed)
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, seed + 1) - 0.5))[..., None]
    colour = rays_of(m, colour, ray, strength, branch=branch, thickness=0.0075)
    colour = mix(colour, rim_colour, 0.62 * step(rim, rim * 0.4, edge_of(p, q, fin)))
    colour *= (1 - 0.18 * step(0.12, 0.0, m.along))[..., None]
    return colour, rounded(m, 0.014)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda *at: paint_soft(*at, [(82, 74, 50), (110, 99, 64), (130, 115, 70), (146, 128, 70)], (164, 148, 96), 81),
    "anal": lambda *at: paint_soft(*at, [(134, 124, 90), (128, 117, 76), (140, 126, 76), (150, 136, 76)], (170, 157, 106), 84),
    "caudal": lambda *at: paint_soft(*at, [(112, 103, 72), (100, 94, 70), (110, 103, 72), (136, 124, 72)], (164, 154, 114), 87, rim=0.09, clouds=0.30, branch=0.40, strength=0.58),
    "pectoral": lambda *at: paint_soft(*at, [(132, 118, 76), (156, 143, 94), (168, 155, 102), (172, 158, 98)], (112, 100, 62), 71, rim=0.03, clouds=0.10, branch=0.62, strength=0.46),
    "pelvic": lambda *at: paint_soft(*at, [(170, 160, 120), (148, 136, 88), (140, 126, 72), (156, 141, 74)], (180, 167, 114), 90, clouds=0.30),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 104, 82)), ("gills", (66, 44, 34)), ("rim", (104, 90, 54))):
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
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.7 lengths a second with a calm, long beat; the pectorals lie half folded, the spines low.
    swim = animkit.Clip(0.55, 16)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 4.6, 55), ("tail", 7.4, 110), ("caudal_fin", 10.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (18 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 5))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 1.5 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.72, 1))
    swim.hold("dorsal_fin_1", "rotation", (-3.0, 0, 0))
    clips["swim"] = swim

    # Darting: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.34, 24)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 10.0, 55), ("tail", 15.0, 110), ("caudal_fin", 15.0, 170)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (10, sign * 21, 0))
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
    flop.track("root", "position", lambda phase: (0, -0.52 + 0.28 * max(0.0, -curl(phase)), 0))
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
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.1, 1.1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
