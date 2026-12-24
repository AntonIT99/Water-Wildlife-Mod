"""Coral hind (Cephalopholis miniata): model, textures and animations.

    python tools/species/coral_hind.py            writes the asset files, with a second texture for the young
    python tools/species/coral_hind.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on a photograph of a living
fish taken exactly from the side: head 35 % of the total length, greatest depth 30 %, tail stalk 11 %,
dorsal fin from 31 to 72 %, anal fin from 60 to 73 %.
"""
import argparse
import copy

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "coral_hind"
WIDTH, HEIGHT = 512, 200
DENSITY = 72        # texels per unit: a spot of the pattern is five texels wide
EYE_DENSITY = 116
LENGTH = 4.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.95, 1.465, 0.205, 0.330),
    (1.42, 1.632, 0.200, 0.352),
    (1.75, 1.672, 0.200, 0.368),
    (2.10, 1.662, 0.206, 0.368),
    (2.45, 1.608, 0.228, 0.350),
    (2.75, 1.520, 0.262, 0.318),
    (3.05, 1.400, 0.345, 0.272),
    (3.30, 1.290, 0.465, 0.230),
    (3.52, 1.208, 0.580, 0.190),
    (3.74, 1.174, 0.628, 0.142),
    (3.98, 1.176, 0.626, 0.080),
])
JOINTS = (2.75, 3.52, 3.98)         # body | rear | tail | caudal fin
AXIS = 0.900                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.42, 0.036), (0.77, 0.145), (0.96, 0.325), (1.00, 0.535), (0.84, 0.765), (0.52, 0.935)]
TAIL_SHAPE = [(0.44, 0.045), (0.78, 0.165), (0.96, 0.335), (1.00, 0.530), (0.84, 0.760), (0.52, 0.930)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the
# eye; between 4 and 5 the thick upper lip rolls outwards.
HEAD = [
    [(0.170, 0.000, 0.895), (0.132, 0.000, 0.852), (0.098, 0.000, 0.800), (0.070, 0.000, 0.752), (0.066, 0.000, 0.722),
     (0.030, 0.000, 0.652), (0.110, 0.000, 0.655), (0.150, 0.000, 0.662)],
    [(0.280, 0.000, 1.004), (0.272, 0.098, 0.988), (0.250, 0.158, 0.938), (0.196, 0.196, 0.800), (0.176, 0.200, 0.712),
     (0.138, 0.216, 0.628), (0.200, 0.110, 0.650), (0.260, 0.000, 0.660)],
    [(0.460, 0.000, 1.165), (0.458, 0.128, 1.146), (0.448, 0.204, 1.092), (0.440, 0.276, 0.790), (0.440, 0.286, 0.640),
     (0.430, 0.302, 0.545), (0.460, 0.150, 0.590), (0.480, 0.000, 0.610)],
    [(0.790, 0.000, 1.378), (0.790, 0.148, 1.352), (0.790, 0.236, 1.284), (0.800, 0.340, 0.830), (0.800, 0.350, 0.560),
     (0.790, 0.334, 0.400), (0.790, 0.170, 0.460), (0.790, 0.000, 0.480)],
    # the edge of the preopercle, whose lower points are the throat behind the mouth; then the crease behind it
    [(1.120, 0.000, 1.545), (1.120, 0.166, 1.512), (1.135, 0.268, 1.410), (1.265, 0.386, 0.960), (1.300, 0.402, 0.680),
     (1.140, 0.348, 0.400), (0.980, 0.205, 0.262), (0.910, 0.000, 0.232)],
    [(1.142, 0.000, 1.553), (1.142, 0.168, 1.520), (1.156, 0.270, 1.418), (1.287, 0.370, 0.962), (1.322, 0.380, 0.680),
     (1.160, 0.330, 0.396), (0.998, 0.199, 0.257), (0.926, 0.000, 0.228)],
    # the rear edge of the gill cover, with its blunt point
    [(1.420, 0.000, 1.632), (1.420, 0.168, 1.594), (1.490, 0.292, 1.478), (1.690, 0.400, 0.985), (1.645, 0.404, 0.710),
     (1.430, 0.344, 0.425), (1.180, 0.205, 0.262), (1.010, 0.000, 0.206)],
]
STEP = (0.0, 0.0, 0.008, 0.042, 0.052, 0.046, 0.026, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.zeros(POINTS)], axis=1)
    # the flesh of the tail thins out to nothing on the fin and spreads with it, so that no edge crosses the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.32
    end[:, 2] += 0.24
    return [
        *head,
        shoulder,
        section([1.82, 1.82, 1.86, 2.00, 2.00, 1.86, 1.70, 1.60], BODY_SHAPE),
        section([2.28, 2.28, 2.28, 2.34, 2.34, 2.28, 2.22, 2.20], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.14, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.74, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 10, 12, 14
EYE = dict(d=0.612, y=0.985, radius=0.122)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (332, 2), "pectoral": (402, 2), "pelvic": (402, 64), "jaw": (302, 126), "dorsal_1": (2, 139), "dorsal_2": (123, 139),
          "anal": (214, 139), "maxilla": (402, 92), "eye": (456, 90), "mouth": (480, 64), "gills": (488, 64), "rim": (496, 64), "lip": (480, 74)}
LIP_LENGTH = 24  # of the strip on which the colour of the lip passes into that of the mouth
NOSTRILS = ((0.400, 0.985), (0.325, 0.925))
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 9


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin in two parts, which share the last spine: nine spines, then the higher soft lobe.
    bases = np.linspace(1.50, 2.70, SPINES)
    lengths = [0.21, 0.31, 0.36, 0.37, 0.37, 0.37, 0.37, 0.38, 0.39]
    angles = np.radians(np.linspace(38, 50, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(3.05, 1.835), (3.20, 1.872), (3.36, 1.862), (3.52, 1.800), (3.65, 1.690), (3.725, 1.545), (3.735, 1.400), (3.685, 1.285), (3.590, 1.225)], 14)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(2.76, 3.46, 14), soft))]
    # three spines, nine soft rays
    bases = np.concatenate([[2.86, 2.91, 2.97], np.linspace(3.03, 3.49, 9)])
    tips = np.concatenate([[(2.99, 0.205), (3.10, 0.125), (3.21, 0.070)],
                           along_contour([(3.32, 0.045), (3.48, 0.030), (3.64, 0.065), (3.77, 0.160), (3.830, 0.300), (3.815, 0.440), (3.735, 0.545), (3.630, 0.585)], 9)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: a fan, evenly rounded.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.008, 0.13), (LENGTH - 0.036, 0.27), (LENGTH - 0.092, 0.40), (LENGTH - 0.178, 0.505), (LENGTH - 0.300, 0.575), (LENGTH - 0.435, 0.580), (LENGTH - 0.56, 0.520)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((4.03, AXIS + 0.275 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.56, 0.31), (0.72, 0.325), (0.85, 0.265), (0.925, 0.150), (0.945, 0.010), (0.905, -0.135), (0.805, -0.260), (0.665, -0.335), (0.50, -0.350), (0.35, -0.290)], 15)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.115, -0.115, 15), tips)]
    tips = along_contour([(0.62, 0.115), (0.70, 0.075), (0.69, 0.005), (0.60, -0.095), (0.46, -0.165), (0.30, -0.160)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.050, -0.050, 9), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 5, 8], embed=0.08),
        "dorsal_2": Fin(dorsal_2, [0, 3, 6, 9, 11, 14], embed=0.08),
        "anal": Fin(anal[::-1], [0, 2, 4, 7, 9, 11], embed=0.08),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 14], embed=0.07),
        "pelvic": Fin(pelvic, [0, 2, 5, 8], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.355, 0.690, z(1.70)])
PECTORAL_ALONG = unit([0.44, -0.16, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.28, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.135, 0.245, z(1.72)])
PELVIC_ALONG = unit([0.30, -0.27, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.50, 0.85, 0]), PELVIC_ALONG))

# The lower jaw: a trough that projects a little beyond the snout. Ring 0 is again the profile on the plane
# of symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(0.150, 0.000, 0.570), (0.072, 0.000, 0.672), (0.000, 0.000, 0.592), (0.022, 0.000, 0.505), (0.110, 0.000, 0.435)],
    [(0.170, 0.000, 0.545), (0.132, 0.156, 0.655), (0.042, 0.176, 0.562), (0.080, 0.146, 0.466), (0.160, 0.000, 0.396)],
    [(0.420, 0.000, 0.430), (0.360, 0.254, 0.588), (0.336, 0.284, 0.474), (0.360, 0.222, 0.376), (0.400, 0.000, 0.322)],
    [(0.720, 0.000, 0.330), (0.680, 0.304, 0.468), (0.660, 0.320, 0.366), (0.670, 0.250, 0.290), (0.700, 0.000, 0.254)],
    [(1.010, 0.000, 0.300), (0.950, 0.268, 0.372), (0.940, 0.266, 0.318), (1.010, 0.186, 0.256), (0.945, 0.000, 0.226)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.405, z(0.900)])
GAPE = 34  # degrees of a wide strike

# The maxilla, the plate whose broad blunt end lies behind the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.215, 0.722), (0.225, 0.618), 0.006), ((0.480, 0.668), (0.470, 0.530), 0.020), ((0.800, 0.572), (0.765, 0.378), 0.034), ((0.925, 0.480), (0.880, 0.326), 0.040)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 5), range(0, 6), sides=(1,)):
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
    model.bone("root", None, (0, 0.9, 0))
    body = model.bone("body", "root", (0, 0.9, z(1.95)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.50), z(1.50)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.72), z(2.72)))
    model.bone("anal_fin", "rear", (0, bot(2.88), z(2.88)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    loft.flat[0][0][0] = loft.flat[0][1][0] + 0.8  # keeps the first quad of the forehead convex on the texture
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
        if i < THROAT and k >= LIP and (i, k) != (THROAT - 1, LIP):  # palate; the last of its faces is the skin at the corner of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            if (i, k) != (THROAT - 1, LIP):
                skin(mesh, points, flat, attrs, side, axis(i, points))
            else:  # the corner of the mouth, once more on the inside for the open mouth; triangles, so that all of them fold the same way
                for fold in ((0, 1, 2), (0, 2, 3)):
                    skin(mesh, *([part[j] for j in fold] for part in (points, flat, attrs)), side, axis(i, points))
                centre = np.mean(points, axis=0)
                a, b, c, e = [centre + 1.15 * (p - centre) - (0.034 * side, -0.010, 0.042) for p in points]
                for corners in ((a, b, c), (a, c, e)):
                    mesh.add(corners, patch("mouth", 3), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.04 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            # in front it is the lip, which shows from above where the jaw projects beyond the snout
            x, y = LAYOUT["lip"]
            front, back = [(x + 1.5, x + 2.5), (x + 2.5, x + LIP_LENGTH - 1.5)][min(i, 1)]
            lip_uv = [(front, y + 1.5), (back, y + 1.5), (back, y + 4.5), (front, y + 4.5)]
            jaw.add(points, lip_uv if i < 2 else patch("mouth"), outward=(0, 1, 0), island="lip" if i < 2 else "mouth")
        else:
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.268, 0.520, z(0.560)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.250, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.300, 0.365, z(0.850)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        # below the lip there is no skin to lie on: the plate hangs straight down from its edge
        skin_at = next(x for x in (wall(loft, d, y + 0.01 * i) for i in range(20)) if x > 0)
        return np.array([skin_at + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][0][0]), MAXILLA[0][0][1] - y]) * DENSITY, (skin_at + out, y, z(d))
    upper = [plate_point(a, 0.7 * out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    # below and behind, where the plate stands free, it has a narrow rim of one colour
    sunk = lambda p: p[0] - (0.06, 0, 0)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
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
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.040) for a in angles]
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
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0165)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

FRONT = ([0.00, 0.10, 0.28, 0.48, 0.66, 0.82, 1.00],
         [(222, 62, 22), (236, 74, 22), (250, 90, 22), (255, 104, 24), (255, 122, 30), (255, 146, 58), (255, 164, 92)])
HIND = ([0.00, 0.12, 0.32, 0.52, 0.72, 0.88, 1.00],
        [(168, 26, 18), (182, 30, 18), (208, 44, 20), (224, 56, 22), (232, 66, 24), (234, 72, 28), (226, 66, 30)])
DEEP = (132, 14, 18)            # the shade below the soft dorsal fin
FIN_RED = (186, 32, 22)         # the soft fins at their base
FIN_DARK = (128, 18, 22)        # and towards their edge
EDGE_BLUE = (74, 158, 255)
EDGE_DARK = (62, 10, 28)
SPOT_HEAD, SPOT_BODY, SPOT_FIN = (134, 190, 232), (160, 216, 248), (134, 210, 255)
SPOT_RIM = (92, 20, 34)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


class Spots:
    """The light blue spots, scattered over the skin itself: each has a place in space, so it runs on over
    every seam between skin, jaw and fins. They keep a distance from each other, which makes them even
    without a grid, and some are drawn out into dashes."""

    def __init__(self, places, seed=5):
        """`places` are the points on the right half of the fish that may carry the middle of a spot."""
        rng = np.random.default_rng(seed)
        places = places[rng.permutation(len(places))]
        d = places[:, 2] + LENGTH / 2
        apart = np.interp(d, [0.0, 0.35, 0.9, 1.6, 2.8, 3.9, 4.8], [0.078, 0.090, 0.112, 0.126, 0.120, 0.112, 0.108])
        free, chosen = np.ones(len(d), bool), []
        while free.any():
            i = int(np.argmax(free))
            chosen.append(i)
            away = places - places[i]
            free &= np.sqrt(away[:, 0] ** 2 + away[:, 1] ** 2 + (0.90 * away[:, 2]) ** 2) > apart[i]
        self.at, d = places[chosen], d[chosen]
        self.size = np.interp(d, [0.0, 0.35, 0.9, 1.6, 4.8], [0.0185, 0.0225, 0.0285, 0.0335, 0.0340]) * rng.uniform(0.86, 1.14, len(d))
        # where there is room, about one in seven is a dash along the body
        self.reach = np.zeros((len(d), 3))
        for i in np.nonzero((rng.random(len(d)) < 0.26) & (d > 0.40) & (d < 3.8) & (self.at[:, 0] > 0.06))[0]:
            reach = rng.uniform(0.026, 0.044) * unit([0, np.interp(d[i], [0.4, 1.4, 2.4], [0.45, 0.12, -0.04]), 1])
            others = np.delete(np.arange(len(d)), i)
            # the ends of the neighbours count as well, as they may be dashes themselves
            ends = np.concatenate([self.at[others] + share * self.reach[others] for share in (-1, 0, 1)])
            if (self.distance(ends, [i], reach)[0] - np.tile(self.size[others], 3) - self.size[i]).min() > 0.024:
                self.reach[i], self.size[i] = reach, 0.86 * self.size[i]

    def distance(self, points, chosen, reach=None):
        """Distance of every point from the nearest of the chosen spots' middles or middle lines, and which one it is."""
        best, which = np.full(len(points), np.inf), np.zeros(len(points), int)
        for i in chosen:
            line = self.reach[i] if reach is None else reach
            away = points - self.at[i]
            if line.any():
                away = away - np.clip(away @ line / (line @ line), -1, 1)[:, None] * line
            far = np.linalg.norm(away, axis=1)
            nearer = far < best
            best[nearer], which[nearer] = far[nearer], i
        return best, which

    def paint(self, colour, mask, x, y, zed, tone, strength=1.0, rim=0.45):
        """Draws the spots on the masked texels: a clear middle, one soft texel, a faint dark edge."""
        points = np.stack([x[mask], y[mask], zed[mask]], axis=1)
        far, which = self.distance(points, range(len(self.at)))
        inside = (self.size[which] - far) * DENSITY  # in texels from the edge of the spot
        strength, rim = np.broadcast_to(strength, mask.shape)[mask], np.broadcast_to(rim, mask.shape)[mask]
        tone = np.broadcast_to(np.asarray(tone, float), colour.shape)[mask]
        done = mix(colour[mask], SPOT_RIM, rim * strength * step(-1.9, -0.9, inside))
        done = mix(done, tone * (1 + 0.05 * step(0.6, 1.8, inside))[:, None], 0.96 * strength * step(-0.7, 0.55, inside))
        colour = colour.copy()
        colour[mask] = done
        return colour


def ground(d, y, t):
    """The colour under the spots: glowing orange in front, deep red behind, darkest below the soft dorsal fin."""
    wave = 0.22 * (noise(d * 2.6, y * 3.4, 1) - 0.5) + 0.12 * (noise(d * 6, y * 7, 2) - 0.5)
    t = np.clip(t + 0.06 * (noise(d * 2.2, y * 4, 3) - 0.5), 0, 1)
    # the red reaches further forward on the back than on the belly
    behind = step(2.05, 3.55, d + 0.55 * (0.5 - t) + wave)
    colour = mix(ramp(t, *FRONT), ramp(t, *HIND), behind)
    shade = np.exp(-((d - 3.02) / 0.42) ** 2 - ((y - 1.28) / 0.21) ** 2) + 0.55 * np.exp(-((d - 2.25) / 0.45) ** 2 - ((y - 1.56) / 0.12) ** 2)
    return mix(colour, DEEP, np.clip(0.72 * shade * (0.75 + 0.5 * noise(d * 5, y * 6, 4)), 0, 0.8))


def tail_root(d, y):
    """Colour where the body runs out into the tail fin. The skin of the stalk and the fin both take it
    from here, so that nothing shows where one ends on the other."""
    reach = 0.274 + 0.36 * np.clip(d - JOINTS[2], 0, None)
    share = np.clip(0.5 - (y - AXIS) / (2 * reach), 0, 1)
    return mix(ground(d, y, share), FIN_RED, step(3.80, 4.22, d + 0.14 * (noise(d * 7, y * 9, 8) - 0.5)))


def paint_skin(mask, attrs, spots):
    x, y, zed, k, ring, t = (attrs[..., i] for i in range(6))
    d = zed + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    colour = ground(d, y, t)
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.76, 0.88, 1.0], [0.88, 0.94, 1.0, 1.05, 1.05, 1.02, 0.97, 0.98, 1.0])[..., None]
    # tiny scales, no more than a grain
    row = np.floor(ys / 2.0)
    column = np.floor(xs / 3.0 + 0.5 * (row % 2))
    colour *= (1 + step(0.97, 0.85, t) * 0.075 * (paintkit.cell_random(column, row, 5) - 0.5))[..., None]
    # lateral line, arched like the back
    line_at = np.interp(d, [1.5, 2.2, 2.9, 3.4, 3.8, 4.0], [0.250, 0.235, 0.270, 0.340, 0.440, 0.480])
    colour *= (1 - 0.10 * (np.abs(t - line_at) * girth < 0.010) * (d > 1.55) * (xs % 4 < 3))[..., None]
    # A dark line where fins stand on the body.
    colour *= (1 - 0.26 * (arc < 0.026) * (d > 1.48) * (d < 3.48) - 0.16 * ((girth - arc) < 0.028) * (d > 2.84) * (d < 3.50))[..., None]
    colour = mix(colour, tail_root(d, y), step(3.66, 3.95, d))
    # Shadow under the gill cover, clear orange skin where the pectoral fin grows.
    behind = ring - (GILL_RING + 1)
    base = step(1.0, 0.5, np.hypot((d - 1.73) / 0.13, (y - 0.690) / 0.17))
    colour = mix(colour, (255, 138, 44), 0.75 * base)

    head = paint_head(x, y, d, k, ring, t, xs, ys)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(THROAT + 0.6, GILL_RING - 0.1, ring) * step(2.35, 1.7, k))
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)

    tone = mix(np.broadcast_to(np.array(SPOT_HEAD, float), colour.shape), SPOT_BODY, step(1.0, 1.9, d))
    tone = mix(tone, SPOT_FIN, step(3.4, 4.1, d))
    colour = spots.paint(colour, mask, x, y, zed, tone, strength=1 - base, rim=np.interp(t, [0.0, 0.4, 0.8], [0.62, 0.48, 0.25]))
    # the shadow falls on spots as well
    colour *= (1 - 0.44 * step(0.24, 0.02, behind) * (behind >= 0) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]
    return colour


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def head_reach(d):
    """Lower and upper edge of the head."""
    return (np.interp(d, [0.03, 0.45, 0.8, 1.2, 1.7], [0.44, 0.33, 0.25, 0.21, 0.20]),
            np.interp(d, [0.03, 0.28, 0.46, 0.79, 1.12, 1.42], [0.82, 1.00, 1.165, 1.378, 1.545, 1.632]))


def paint_head(x, y, d, k, ring, t, xs, ys):
    """Orange, reddest on the crown and paler towards jaws and throat, with the relief of cheek and gill cover."""
    # colour by height above the lower edge of the head, so that the snout is not painted by its own short girth
    low, high = head_reach(d)
    fall = np.clip(1 - (y - low) / (high - low), 0, 1) + 0.08 * (noise(d * 4.0, y * 4.5, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), *FRONT)
    head *= (1 + 0.08 * (noise(d * 11, y * 11 + x * 8, 12) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - THROAT
    side = step(1.9, 2.4, k)
    cheek = (ring < THROAT) * side
    plate = (ring > THROAT + 1) * side
    head = mix(head, (255, 150, 60), 0.34 * cheek * step(0.36, 0.06, np.hypot(d - 1.02, (y - 0.80) * 0.85)))
    head = mix(head, (255, 146, 56), 0.26 * plate * step(0.30, 0.06, np.hypot(d - 1.48, (y - 0.80) * 0.7)))
    head = mix(head, (255, 176, 96), 0.40 * step(2.75, 3.4, k) * step(-0.15, -0.08, behind_edge) * (behind_edge < -0.03) * step(5.5, 4.9, k))
    head = mix(head, (166, 40, 18), 0.44 * step(2.6, 3.4, k) * (behind_edge >= -0.03) * (behind_edge < 1.08) * step(5.7, 5.0, k))
    # upper edge of the gill cover with its flat spine, pale skin along the rear edge, folds at the throat
    head = mix(head, (178, 40, 18), 0.42 * plate * line(d, y, [(1.28, 1.150), (1.42, 1.205), (1.54, 1.165), (1.61, 1.080)], 0.006, 0.016))
    head = mix(head, (255, 172, 92), 0.40 * plate * line(d, y, [(1.44, 0.985), (1.56, 0.950), (1.66, 0.940)], 0.010, 0.014))
    head = mix(head, (255, 168, 88), 0.50 * step(GILL_RING - 0.11, GILL_RING - 0.05, ring) * step(2.6, 3.1, k) * step(6.9, 6.2, k))
    head *= (1 - 0.12 * step(4.9, 5.3, k) * (ring > THROAT + 1) * step(0.09, 0.04, np.abs(ring - (GILL_RING - 0.45))))[..., None]

    # The eye sits in a fleshy socket under the edge of the skull. Two nostrils before it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (166, 34, 20), 0.55 * step(1.52, 1.12, socket) * (k > 1.6))
    for at, size in zip(NOSTRILS, (0.018, 0.013)):
        head = mix(head, (92, 14, 14), 0.9 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.0))

    # The thick upper lip below its crease, and the shadow above the maxilla that sets the plate off.
    jaw = ring < THROAT
    lip = ramp(k, [4.0, 4.22, 4.6, 5.0], [(170, 40, 22), (238, 92, 44), (255, 134, 78), (226, 92, 56)])
    head = mix(head, lip, 0.90 * jaw * (k > 4) * step(3.0, 1.8, ring))
    head = mix(head, (150, 30, 18), 0.50 * jaw * step(0.26, 0.06, np.abs(k - 4.0)) * step(2.6, 1.6, ring))
    head *= (1 - 0.35 * jaw * (k > 4.55) * step(1.9, 2.7, ring) * step(3.60, 3.25, ring))[..., None]
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(0.890, 0.318)])
    return mix(head, (128, 22, 14), 0.60 * step(0.044, 0.010, away) * step(0.0, 0.22, share) * (k > 2.5))


def paint_jaw(mask, attrs, spots):
    """Thick orange lip, a groove under it, salmon chin."""
    x, y, zed, k, ring, t = (attrs[..., i] for i in range(6))
    d = zed + LENGTH / 2
    colour = ramp(k, [1.0, 1.22, 1.5, 1.95, 2.15, 2.35, 2.6, 3.2, 4.0], [(132, 28, 20), (206, 72, 40), (255, 126, 66), (255, 146, 88), (238, 112, 62), (206, 84, 46), (250, 134, 74), (255, 156, 98), (255, 170, 118)])
    # the soft skin of the throat between the two bones of the jaw
    seam = np.interp(d, [0.08, 0.25, 0.55, 0.95], [0.026, 0.070, 0.125, 0.150])
    colour *= (1 - 0.18 * step(0.020, 0.008, np.abs(x - seam)) * (k > 2.6) * step(0.08, 0.20, d))[..., None]
    colour *= (1 + 0.07 * (noise(d * 12, k * 4 + x * 6, 7) - 0.5))[..., None]
    return spots.paint(colour, mask, x, y, zed, SPOT_HEAD, strength=0.92, rim=0.22)


def paint_maxilla(mask, attrs, spots):
    """The plate: brightest along its middle, with a darker edge."""
    x, y, zed = (attrs[..., i] for i in range(3))
    d = zed + LENGTH / 2
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.05, 0.22, 0.45, 0.80, 0.96], [(196, 58, 24), (248, 108, 38), (255, 130, 52), (248, 112, 46), (176, 50, 26)])
    colour *= (1 + 0.06 * (noise(d * 12, y * 12, 51) - 0.5))[..., None]
    return spots.paint(colour, mask, x, y, zed, SPOT_HEAD, rim=0.35)


def paint_eye(attrs):
    """A fleshy orange ring, a thin golden one, and the dark pupil, a little longer than high."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, pupil = np.hypot(a, b), np.hypot(a * 0.92, b * 1.08)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(255, 128, 54), (250, 100, 38), (222, 70, 28)])
    colour = np.where((pupil < 0.70)[..., None], (255, 206, 74), colour)
    colour = np.where((pupil < 0.58)[..., None], (20, 14, 22), colour)
    colour = np.where((radius > 0.90)[..., None], (176, 44, 24), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.24)) < 0.090)[..., None], (246, 248, 246), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0085):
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


def spine_limit(across):
    """How high the membrane reaches behind a spine, as a share of the spines' length."""
    return np.interp(across, [0.0, 0.20, 0.60, 1.0], [0.97, 0.89, 0.76, 0.80])


def paint_spines(m, p, q, fin):
    """Nine spines; the membrane between them is cut in, and red with an orange tip behind each."""
    red = mix(ramp(m.along, [0.0, 0.5, 1.0], [(214, 54, 22), (226, 64, 24), (240, 92, 30)]), ramp(m.along, [0.0, 0.5, 1.0], [(176, 30, 20), (184, 34, 22), (196, 48, 28)]), step(1.9, 2.8, p))
    colour = red * (1 + 0.12 * (noise(m.position * 30, m.along * 4, 61) - 0.5) - 0.24 * step(0.16, 0.0, m.along))[..., None]
    limit = spine_limit(m.across)
    colour = mix(colour, (112, 16, 20), 0.55 * step(0.16, 0.05, limit - m.along) * (m.across > 0.1))
    spines = (m.ray < 0.0120) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(236, 88, 34), (250, 124, 48), (255, 160, 80)]), colour)
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, fin, seed, stops, ray, front=False, depth=0.022):
    """A soft-rayed fin: red, darker outwards, with a dark line and a narrow blue one along its edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], stops)
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.18 * step(0.10, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, 0.34)
    edge = edge_of(p, q, fin) + (0.10 * step(0.10, 0.04, m.position) if front else 0)
    colour = mix(colour, EDGE_DARK, 0.55 * step(0.060, 0.034, edge))
    colour = mix(colour, EDGE_BLUE, 0.92 * (edge < 0.019))
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


SOFT = [FIN_RED, (176, 28, 22), (152, 22, 22), FIN_DARK]


def paint_tail_fin(m, p, q, fin):
    """The tail fin, whose first part still wears the colours of the body."""
    colour, alpha = paint_soft(m, p, q, fin, 87, SOFT, (104, 12, 20))
    # a little brighter, because the skin of the stalk is turned more towards the light
    root = step(4.12, 4.42, p + 0.10 * (noise(p * 9, q * 16, 88) - 0.5))
    return mix(1.05 * tail_root(p, q), colour, np.maximum(root, step(0.06, 0.04, edge_of(p, q, fin)))), alpha


def paint_pectoral(m, p, q, fin):
    """A clear orange-yellow fan without spots."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.88, 1.0], [(255, 124, 34), (255, 140, 36), (255, 158, 40), (250, 150, 44), (232, 122, 40)])
    colour *= (1 + 0.08 * (noise(m.position * 22, m.along * 5, 90) - 0.5) - 0.14 * step(0.10, 0.0, m.along))[..., None]
    return rays_of(m, colour, (232, 98, 28), 0.38, branch=0.45), m.inside & (m.along <= 1 - 0.018 * np.sin(np.pi * m.across))


def paint_pelvic(m, p, q, fin):
    """Orange-red and pointed, with a blue line along the leading edge."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(255, 122, 44), (246, 88, 32), (222, 58, 28), (184, 38, 28)])
    colour *= (1 + 0.08 * (noise(m.position * 18, m.along * 5, 93) - 0.5))[..., None]
    colour = rays_of(m, colour, (182, 44, 24), 0.45, branch=0.45)
    front = paintkit.segment_distance(p, q, fin.rays[0, 0], fin.rays[0, 1])[0]
    colour = mix(colour, EDGE_BLUE, 0.85 * (front < 0.022) * step(0.25, 0.45, m.along))
    return colour, m.inside & (m.along <= 1 - 0.025 * np.sin(np.pi * m.across))


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, p, q, fin, 81, SOFT, (104, 12, 20), front=True),
    "anal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 84, [(222, 56, 26), (196, 36, 22), (160, 24, 22), FIN_DARK], (112, 14, 20)),
    "caudal": paint_tail_fin,
    "pectoral": paint_pectoral,
    "pelvic": paint_pelvic,
}
SPOTTED = ("dorsal_1", "dorsal_2", "anal", "caudal")


# ---------------------------------------------------------------------------------------------
# The young, up to about 12 cm: plain glowing orange that turns yellow behind and on the fins, with a violet-blue ring
# round the eye. Relief, scales and folds are those of the adult: its painters draw them without spots, and only how much
# lighter or darker than their ground they are is laid on the new colours.

YOUNG_RING = (112, 92, 255)
YOUNG_EDGE = (150, 128, 40)


class FaintSpots:
    """Of the adult's spots only a few on cheek and gill cover, no more than a breath of blue."""

    def __init__(self, spots):
        d = spots.at[:, 2] + LENGTH / 2
        self.spots = copy.copy(spots)
        chosen = np.nonzero((d > 0.75) & (d < 1.75) & (spots.at[:, 1] < 1.15))[0][::2]
        self.spots.at, self.spots.size, self.spots.reach = spots.at[chosen], 0.8 * spots.size[chosen], 0 * spots.reach[chosen]

    def paint(self, colour, mask, x, y, zed, tone, strength=1.0, rim=0.45):
        return colour

    def paint_faint(self, colour, mask, x, y, zed):
        return self.spots.paint(colour, mask, x, y, zed, (214, 176, 214), strength=0.42, rim=0.0)


def light(colour):
    return colour @ np.array((0.30, 0.59, 0.11))


def young_ground(d, y):
    """Orange, with a yellow face and rear. It follows the side view alone, so that the fins can go on with it."""
    share = np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)
    wave = 0.18 * (noise(d * 2.4, y * 3.0, 101) - 0.5)
    flank = ramp(share, [0.0, 0.12, 0.35, 0.60, 0.82, 1.0], [(250, 112, 14), (255, 118, 16), (255, 124, 24), (255, 128, 28), (255, 144, 34), (255, 168, 50)])
    yellow = ramp(share, [0.0, 0.5, 1.0], [(250, 182, 20), (255, 192, 28), (255, 202, 48)])
    rear = step(2.55, 4.05, d + 0.45 * np.abs(share - 0.45) + wave)
    face = 0.55 * step(0.75, 0.10, d + wave)
    return mix(flank, yellow, np.maximum(rear, face))


def paint_young_skin(mask, attrs, faint):
    x, y, zed, k, ring, t = (attrs[..., i] for i in range(6))
    d = zed + LENGTH / 2
    # the adult's head has a ground of its own, by height and not by girth, and its tail root the red of the fin
    low, high = head_reach(d)
    head = ramp(np.clip(1 - (y - low) / (high - low), 0, 1), *FRONT)
    under = mix(ground(d, y, t), tail_root(d, y), step(3.66, 3.95, d))
    under = np.where((ring <= GILL_RING)[..., None], mix(head, under, step(THROAT + 0.6, GILL_RING - 0.1, ring) * step(2.35, 1.7, k)), under)
    relief = np.clip(light(paint_skin(mask, attrs, faint)) / light(under), 0.45, 1.12)
    # softer than on the adult, whose red bears deeper shade than yellow does
    return faint.paint_faint(young_ground(d, y) * (relief ** 0.8)[..., None], mask, x, y, zed)


def paint_young_plate(painter, mask, attrs, faint):
    """Jaw and maxilla."""
    y, d = attrs[..., 1], attrs[..., 2] + LENGTH / 2
    lit = light(painter(mask, attrs, faint))
    return mix(young_ground(d, y), (255, 190, 60), 0.35) * (np.clip(lit / np.percentile(lit[mask], 70), 0.45, 1.10) ** 0.8)[..., None]


def paint_young_eye(attrs):
    """A large dark pupil in a golden iris, and round it the violet-blue ring."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, pupil = np.hypot(a, b), np.hypot(a * 0.92, b * 1.08)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(255, 196, 120), (255, 168, 84), (238, 134, 60)])
    colour = np.where((pupil < 0.54)[..., None], (18, 14, 26), colour)
    colour = np.where((radius > 0.76)[..., None], ramp(b, [-0.9, 0.9], [(150, 134, 255), YOUNG_RING]), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.24)) < 0.090)[..., None], (246, 248, 246), colour)
    return colour, radius <= 1.0


def paint_young_fin(name, m, p, q, fin):
    """Yellow, from the colour of the body at the root, with the adult's outline."""
    alpha = FIN_PAINTERS[name](m, p, q, fin)[1]
    clear = ramp(m.along, [0.0, 0.5, 1.0], [(255, 186, 28), (255, 200, 34), (255, 212, 58)])
    if name in ("pectoral", "pelvic"):
        colour = mix(clear, (255, 170, 34), 0.7 * step(0.35, 0.0, m.along))
    else:
        colour = mix(young_ground(p, q), clear, step(0.05, 0.55, m.along))
    colour = rays_of(m, colour, (222, 150, 24), 0.36)
    colour *= (1 - 0.12 * step(0.10, 0.0, m.along) * (name != "caudal"))[..., None]
    if name in ("dorsal_2", "anal", "caudal"):
        colour = mix(colour, YOUNG_EDGE, 0.60 * step(0.036, 0.018, edge_of(p, q, fin)))
    return colour, alpha


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    # First the shape of the fins and the places for spots: everywhere but on eye, fin bases and the very bottom.
    baked, places = {}, []
    for name in FIN_PAINTERS:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q, fin = attrs[..., 0], attrs[..., 1], parts[name]
        m = paintkit.FinMap(p, q, fin.rays)
        baked[name] = mask, p, q, m
        if name in SPOTTED:
            outline = spine_limit(m.across) if name == "dorsal_1" else 1.0
            fits = mask & m.inside & (m.along > 0.02) & (m.along < outline - 0.10) & (edge_of(p, q, fin) > 0.062)
            fits &= p > (4.20 if name == "caudal" else 0)
            places.append(np.stack([0 * p[fits], q[fits], z(p[fits])], axis=1))
    for name in ("skin", "jaw", "maxilla"):
        mask, attrs = baked[name] = paintkit.bake(faces, name, WIDTH, HEIGHT)
        x, y, d = attrs[..., 0], attrs[..., 1], attrs[..., 2] + LENGTH / 2
        fits = mask & (np.hypot(d - EYE["d"], y - EYE["y"]) > EYE["radius"] * 1.30)
        fits &= np.minimum(*(np.hypot(d - a, y - b) for a, b in NOSTRILS)) > 0.042
        if name == "skin":
            k, ring, t = (attrs[..., i] for i in (3, 4, 5))
            fits &= ~((d > 0.9) & (d < 2.8) & (t > 0.90))                              # throat and belly are clear
            fits &= np.hypot((d - 1.73) / 0.13, (y - 0.690) / 0.17) > 1                # the root of the pectoral fin
            fits &= ~((ring > THROAT - 0.12) & (ring < THROAT + 1.1) & (k > 2.8))      # the crease of the preopercle
            fits &= ~((np.abs(ring - GILL_RING - 0.5) < 0.62) & (k > 2.2))             # the edge of the gill cover
            fits &= ~((ring < THROAT) & (k > 3.6))                                     # under the maxilla
            fits &= ~((d > 1.46) & (d < 3.48) & (x < 0.045) & (y > 1.0))               # the root of the dorsal fin
            fits &= ~((ring < 1.2) & (k < 2.5) & (x < 0.035))                          # the ridge of the snout, too narrow for round ones
            fits &= ~((x > 0.012) & (x < 0.065) & (np.abs(t - 0.5) > 0.38))            # not half across the middle of the back
        elif name == "jaw":
            fits &= (attrs[..., 3] > 1.55) & (attrs[..., 3] < 3.3) & (d < 0.85)
        places.append(np.stack([x, y, z(d)], axis=-1)[fits])
    spots = Spots(np.concatenate(places))
    faint = FaintSpots(spots)

    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("maxilla", paint_maxilla)):
        mask, attrs = baked[name]
        if young:
            done = paint_young_skin(mask, attrs, faint) if name == "skin" else paint_young_plate(painter, mask, attrs, faint)
        else:
            done = painter(mask, attrs, spots)
        colour[mask] = done[mask]
        alpha |= mask
    for name, plain in (("mouth", (232, 150, 128)), ("gills", (150, 70, 24) if young else (120, 30, 22)), ("rim", (236, 134, 34) if young else (206, 74, 38))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["lip"]
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [(246, 160, 48) if young else (236, 98, 50), (232, 150, 128)])
    alpha[py:py + PATCH, px:px + LIP_LENGTH] = True
    # Wide, because the long faces of the far version cut across the dips in the outline, but not up to
    # the fins, whose faces would show it beside their own outline.
    painted = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 6)
    fin_area = paintkit.coverage([face for face in faces if face.island in parts], WIDTH, HEIGHT) > 0
    alpha &= painted | ~paintkit.grow(fin_area, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = (paint_young_eye if young else paint_eye)(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, p, q, m = baked[name]
        fin_colour, fin_alpha = paint_young_fin(name, m, p, q, parts[name]) if young else painter(m, p, q, parts[name])
        if name in SPOTTED and not young:
            fin_colour = spots.paint(fin_colour, mask, 0 * p, q, z(p), SPOT_FIN, rim=0.45)
        inside = True if name == "dorsal_1" else within(p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Lurking above the coral, all but motionless: the pectorals fan in turn, soft fins ripple, it breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.2, 50), ("tail", 2.2, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * animkit.sine(phase, 3, l + 80), s * (-8 + 16 * animkit.sine(phase, 3, l)), s * 10 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 3.5 * animkit.sine(phase, 2, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3.5 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.6 lengths a second: the broad pectorals row in turn, the tail follows with a slow beat.
    swim = animkit.Clip(1.4, 32)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 4.2, 55), ("tail", 7.0, 110), ("caudal_fin", 10.0, 170)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (9 * animkit.sine(phase, 2, l + 85), s * (-2 + 20 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 85)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (7, 0, s * (3 + 2 * animkit.sine(phase, 2, 60))))
    # The rear of its base lies lower than its joint, so folding alone would lift it off the back: the turn lays it down again.
    swim.hold("dorsal_fin_1", "scale", (1, 0.72, 1))
    swim.hold("dorsal_fin_1", "rotation", (-2.6, 0, 0))
    clips["swim"] = swim

    # The rush: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 25, 0))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 14, sign * 6))
    # the fins follow the slope of the back: scaled alone they would lift off behind, so they also turn down
    dart.hold("dorsal_fin_1", "scale", (1, 0.34, 1))
    dart.hold("dorsal_fin_1", "rotation", (-5.2, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.86, 1))
    dart.hold("dorsal_fin_2", "rotation", (-3, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.50 + 0.25 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 10 * max(0.0, curl(phase))), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.06)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
