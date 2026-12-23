"""Largemouth bass (Micropterus nigricans): model, texture and animations.

    python tools/species/largemouth_bass.py            writes the three asset files
    python tools/species/largemouth_bass.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the tip of the
lower jaw to the tips of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of a living
fish and a fresh one taken from the side: head 28 % of the total length, greatest depth 26 %, tail
stalk 10 %, spiny dorsal fin from 34 to 50 %, soft one to 67 %, anal fin from 57 to 67 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "largemouth_bass"
WIDTH, HEIGHT = 512, 256
DENSITY = 72        # texels per unit: a texel is about 0.9 mm of fish
EYE_DENSITY = 116
LENGTH = 6.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.14, 1.680, 0.305, 0.420),
    (1.62, 1.810, 0.212, 0.470),
    (2.10, 1.862, 0.200, 0.482),
    (2.70, 1.872, 0.200, 0.470),
    (3.00, 1.855, 0.200, 0.445),
    (3.35, 1.800, 0.215, 0.400),
    (3.60, 1.728, 0.250, 0.360),
    (3.85, 1.628, 0.300, 0.318),
    (4.15, 1.465, 0.395, 0.268),
    (4.45, 1.325, 0.510, 0.220),
    (4.87, 1.240, 0.592, 0.122),
    (5.30, 1.262, 0.588, 0.034),
])
JOINTS = (3.35, 4.45, 5.30)         # body | rear | tail | caudal fin
AXIS = 0.925                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.41, 0.038), (0.755, 0.155), (0.955, 0.330), (1.00, 0.530), (0.81, 0.752), (0.52, 0.925)]
TAIL_SHAPE = [(0.42, 0.045), (0.76, 0.165), (0.95, 0.335), (1.00, 0.530), (0.82, 0.750), (0.52, 0.918)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper jaw on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.200, 0.000, 1.135), (0.160, 0.000, 1.108), (0.118, 0.000, 1.068), (0.088, 0.000, 1.020), (0.076, 0.000, 0.980),
     (0.086, 0.000, 0.932), (0.160, 0.000, 0.935), (0.200, 0.000, 0.945)],
    [(0.300, 0.000, 1.203), (0.290, 0.095, 1.190), (0.268, 0.165, 1.140), (0.215, 0.208, 1.020), (0.185, 0.224, 0.928),
     (0.180, 0.212, 0.858), (0.250, 0.110, 0.890), (0.300, 0.000, 0.910)],
    [(0.520, 0.000, 1.343), (0.518, 0.125, 1.328), (0.508, 0.226, 1.268), (0.500, 0.310, 0.975), (0.500, 0.338, 0.775),
     (0.500, 0.325, 0.685), (0.520, 0.160, 0.760), (0.540, 0.000, 0.790)],
    [(0.860, 0.000, 1.542), (0.860, 0.150, 1.515), (0.860, 0.283, 1.395), (0.865, 0.402, 0.985), (0.870, 0.428, 0.680),
     (0.860, 0.396, 0.500), (0.860, 0.200, 0.570), (0.860, 0.000, 0.600)],
    # the edge of the preopercle, whose lower points are the throat behind the mouth; then the crease behind it
    [(1.160, 0.000, 1.688), (1.160, 0.176, 1.655), (1.165, 0.330, 1.495), (1.195, 0.450, 1.080), (1.225, 0.470, 0.755),
     (1.120, 0.414, 0.470), (0.980, 0.245, 0.385), (0.920, 0.000, 0.375)],
    [(1.180, 0.000, 1.695), (1.180, 0.178, 1.662), (1.184, 0.332, 1.502), (1.217, 0.434, 1.083), (1.247, 0.446, 0.755),
     (1.141, 0.394, 0.465), (0.998, 0.238, 0.377), (0.938, 0.000, 0.368)],
    # the rear edge of the gill cover, with its blunt point
    [(1.620, 0.000, 1.810), (1.620, 0.192, 1.772), (1.665, 0.368, 1.592), (1.840, 0.486, 1.110), (1.770, 0.500, 0.760),
     (1.560, 0.436, 0.440), (1.300, 0.260, 0.278), (1.140, 0.000, 0.306)],
]
STEP = (0.0, 0.0, 0.006, 0.046, 0.056, 0.050, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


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
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.34
    end[:, 2] += 0.34
    return [
        *head,
        shoulder,
        section([2.06, 2.06, 2.08, 2.18, 2.18, 2.06, 1.90, 1.80], BODY_SHAPE),
        section(2.72, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.85, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.87, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 10, 12, 14
EYE = dict(d=0.655, y=1.128, radius=0.124)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (418, 2), "pectoral": (418, 124), "pelvic": (418, 182), "jaw": (301, 178), "dorsal_1": (2, 178), "dorsal_2": (99, 178),
          "anal": (208, 178), "maxilla": (4, 134), "eye": (4, 4), "mouth": (480, 182), "gills": (480, 192), "lip": (480, 202)}
LIP_LENGTH = 24  # of the strip on which the colour of the lip passes into that of the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Ten low spines in an arc that sinks almost to the back again, then the tall rounded soft part.
    bases = np.linspace(2.16, 3.22, 10)
    lengths = [0.19, 0.31, 0.40, 0.44, 0.44, 0.41, 0.36, 0.29, 0.22, 0.18]
    angles = np.radians(np.linspace(26, 54, 10))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    tips = along_contour([(3.44, 2.02), (3.62, 2.15), (3.88, 2.235), (4.14, 2.225), (4.37, 2.12), (4.54, 1.93), (4.62, 1.72), (4.60, 1.53), (4.50, 1.42)], 14)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(3.29, 4.30, 14), tips)]
    # three short spines, eleven soft rays
    bases = np.concatenate([[3.62, 3.67, 3.73], np.linspace(3.79, 4.28, 11)])
    tips = np.concatenate([[(3.76, 0.150), (3.89, 0.040), (4.02, -0.045)], along_contour([(4.14, -0.10), (4.34, -0.145), (4.53, -0.10), (4.66, 0.03), (4.72, 0.20), (4.70, 0.36), (4.61, 0.48)], 11)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: broad, shallowly notched, with rounded lobes.
    half = along_contour([(LENGTH - 0.150, 0.0), (LENGTH - 0.125, 0.18), (LENGTH - 0.055, 0.38), (LENGTH - 0.008, 0.52), (LENGTH, 0.60), (LENGTH - 0.030, 0.68), (LENGTH - 0.110, 0.735), (LENGTH - 0.230, 0.735), (LENGTH - 0.36, 0.69)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((5.35, AXIS + 0.32 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.56, 0.27), (0.70, 0.25), (0.80, 0.17), (0.85, 0.05), (0.83, -0.08), (0.75, -0.20), (0.62, -0.285), (0.48, -0.31), (0.35, -0.27)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.095, -0.095, 13), tips)]
    tips = along_contour([(0.55, 0.155), (0.65, 0.135), (0.70, 0.045), (0.68, -0.07), (0.59, -0.175), (0.45, -0.225), (0.33, -0.20)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.055, -0.055, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 6, 9], embed=0.08),
        "dorsal_2": Fin(dorsal_2, [0, 3, 6, 9, 11, 13], embed=0.08),
        "anal": Fin(anal[::-1], [0, 2, 5, 8, 11, 13], embed=0.08),
        "caudal": Fin(caudal, [0, 2, 4, 8, 12, 14, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.06),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.445, 0.665, z(1.83)])
PECTORAL_ALONG = unit([0.40, -0.10, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.185, 0.245, z(1.88)])
PELVIC_ALONG = unit([0.30, -0.42, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 0.95, 0]), PELVIC_ALONG))

# The lower jaw: a trough that projects beyond the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(0.200, 0.000, 0.870), (0.085, 0.000, 0.968), (0.000, 0.000, 0.915), (0.040, 0.000, 0.810), (0.150, 0.000, 0.728)],
    [(0.220, 0.000, 0.830), (0.130, 0.150, 0.930), (0.070, 0.168, 0.862), (0.115, 0.138, 0.755), (0.190, 0.000, 0.705)],
    [(0.500, 0.000, 0.660), (0.420, 0.292, 0.760), (0.400, 0.326, 0.672), (0.430, 0.252, 0.582), (0.470, 0.000, 0.552)],
    [(0.780, 0.000, 0.500), (0.730, 0.368, 0.585), (0.720, 0.390, 0.520), (0.730, 0.305, 0.452), (0.760, 0.000, 0.432)],
    [(1.060, 0.000, 0.470), (0.990, 0.372, 0.480), (0.970, 0.372, 0.440), (0.960, 0.262, 0.384), (0.940, 0.000, 0.370)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.530, z(0.930)])
GAPE = 34  # degrees of a wide strike

# The maxilla, the broad pale plate that ends behind the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.235, 0.950), (0.250, 0.850), 0.006), ((0.540, 0.832), (0.530, 0.668), 0.020), ((0.850, 0.715), (0.800, 0.500), 0.026), ((0.985, 0.610), (0.925, 0.455), 0.022)]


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
    model.bone("root", None, (0, 1.0, 0))
    body = model.bone("body", "root", (0, 1.0, z(2.3)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.16), z(2.16)))
    model.bone("dorsal_fin_2", "rear", (0, top(3.40), z(3.40)))
    model.bone("anal_fin", "rear", (0, bot(3.64), z(3.64)))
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
                a, b, c, e = [centre + 1.15 * (p - centre) - (0.040 * side, -0.010, 0.050) for p in points]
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
    lip = np.array([0.315, 0.665, z(0.585)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.290, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.365, 0.480, z(0.880)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        # below the lip there is no skin to lie on: the plate hangs straight down from its edge
        skin_at = next(x for x in (wall(loft, d, y + 0.01 * i) for i in range(20)) if x > 0)
        return np.array([skin_at + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][0][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, 0.7 * out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    # Below and behind, where the plate stands free, it has a narrow rim. It shows texels a little inside the plate, so that it never meets those beyond its edge
    rim = lambda p, q: (p[0], p[1] + 0.12 * (q[1] - p[1]), p[2])
    sunk = lambda p: (p[0] - (0.06, 0, 0), p[1], p[2])
    above, below = [rim(p, q) for p, q in zip(upper, lower)], [rim(q, p) for p, q in zip(upper, lower)]
    ends = [rim(above[3], above[2]), rim(below[3], below[2])]
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(3)]
    edges = [([below[i], below[i + 1], sunk(below[i + 1]), sunk(below[i])], (0.2, -1, 0)) for i in range(3)]
    edges += [([*ends, sunk(ends[1]), sunk(ends[0])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward, own in [(plate, (1, 0, 0), side > 0) for plate in plates] + [(*edge, False) for edge in edges]:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=not own)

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
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0145)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.07, 0.17, 0.29, 0.42, 0.54, 0.66, 0.78, 0.90, 1.00],
                 [(48, 54, 32), (64, 71, 39), (92, 100, 52), (138, 143, 77), (180, 178, 104), (208, 203, 131), (233, 224, 162), (247, 238, 184), (254, 245, 197), (255, 246, 203)])
HEAD_TO_THROAT = ([0.00, 0.12, 0.26, 0.42, 0.56, 0.70, 0.84, 1.00],
                  [(54, 60, 34), (71, 79, 41), (102, 110, 56), (148, 153, 84), (188, 186, 120), (222, 214, 158), (246, 236, 196), (254, 245, 212)])
STRIPE = (30, 48, 32)
FIN_ROOT = (108, 116, 68)
SCALE = (4.0, 4.0)  # texels: about 65 scales along the lateral line


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def stripe_height(d):
    return np.interp(d, [1.7, 2.2, 3.3, 4.2, 5.0, 5.4], [1.175, 1.140, 1.045, 0.985, 0.955, 0.945])


def stripe(d, y):
    """Strength 0..1 of the ragged stripe: upright blotches of their own size and height, loosely joined
    behind the gill cover, which crowd together towards the tail until they are one even band."""
    even = step(2.9, 4.6, d)
    away = y - stripe_height(d)
    reach = np.interp(d, [1.7, 2.3, 3.0, 3.8, 4.6, 5.3], [0.145, 0.165, 0.145, 0.105, 0.070, 0.058])
    fray = 0.60 * (noise(d * 13, y * 9, 43) - 0.5) + 0.45 * (noise(d * 27, y * 20, 45) - 0.5)
    lean, pace = d + 0.22 * away, 0.185  # they lean forward on the way down, as the rows of scales do
    cell, best = np.floor(lean / pace), np.zeros(np.shape(d))
    for offset in (-1, 0, 1):
        at = cell + offset
        a, b, c, e = (paintkit.cell_random(at, 0 * at, 70 + i) for i in range(4))
        middle = (at + 0.30 + 0.40 * a) * pace
        half = pace * (0.30 + 0.26 * b + 0.45 * even)
        tall = reach * (1.12 - (0.62 - 0.52 * even) * c ** 1.5)
        shift = (e - 0.5) * 0.09 * (1 - 0.8 * even)
        size = np.hypot((lean - middle) / half, (away - shift) / tall * 0.98) + 0.55 * fray * (1 - 0.45 * even)
        best = np.maximum(best, step(1.12, 0.84, size))
    joined = step(1.15, 0.65, np.abs(away) / (0.62 * reach) + 0.9 * fray) * np.interp(d, [2.0, 3.0, 4.0], [0.38, 0.62, 1.0])
    return np.maximum(best, joined)


def flecks(d, y, t):
    """Strength of the loose dark marks above the stripe: smaller ones, thinning out towards the back."""
    above = y - stripe_height(d)
    lean = d + 0.35 * above
    cloud = 0.50 * noise(lean * 10.0, y * 6.0, 51) + 0.50 * noise(lean * 19, y * 12, 52)
    return step(0.55, 0.66, cloud + 0.07 * step(0.45, 0.10, above)) * step(0.09, 0.17, above) * step(0.08, 0.20, t) * step(4.9, 4.0, d)


def tail_root(d, y):
    """Colour where the body runs out into the tail fin. The skin of the stalk and the fin both take it
    from here, so that nothing shows where one ends on the other."""
    reach = 0.337 + 0.42 * np.clip(d - 5.30, 0, None)  # the fin spreads, and the colours of the body with it
    share = np.clip(0.5 - (y - AXIS) / (2 * reach), 0, 1)
    colour = ramp(share, *BACK_TO_BELLY)
    band = step(1.35, 0.55, np.abs(y - stripe_height(d)) / 0.062 + 0.8 * (noise(d * 16, y * 16, 44) - 0.5))
    colour = mix(colour, STRIPE, 0.86 * band * step(5.84, 5.44, d))
    return mix(colour, FIN_ROOT, step(5.12, 5.74, d + 0.16 * (noise(d * 7, y * 14, 8) - 0.5)))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    # Scales: every second row is shifted by half a scale. A pattern may take the value at a scale's middle.
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    centre_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    centre_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    whole = mask[centre_y, centre_x]
    scale_wise = lambda values: np.where(whole, values[centre_y, centre_x], values)
    chance = paintkit.cell_random(column, row, 5)

    # Ground: dark green back, brassy upper flank, pale lower flank, white belly.
    colour = ramp(np.clip(t + 0.05 * (noise(d * 2.0, t * 5, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    brass = step(0.40, 0.75, noise(d * 2.4, t * 6, 9)) * step(0.10, 0.24, t) * step(0.70, 0.50, t)
    colour = mix(colour, (194, 184, 82), 0.24 * brass)
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.74, 0.86, 1.0], [0.84, 0.92, 1.0, 1.06, 1.04, 1.02, 0.97, 0.99, 1.0])[..., None]

    # the flank darkens towards the edge of the belly, which gets less light
    colour *= np.interp(k, [4.0, 5.0, 5.7], [1.0, 0.93, 1.0])[..., None]

    # The pattern: half of it follows the texels, half the scales, which frays its edges without specks.
    at_d, at_y, at_t = scale_wise(d), scale_wise(y), scale_wise(t)
    band = 0.45 * stripe(d, y) + 0.55 * stripe(at_d, at_y)
    loose = 0.4 * flecks(d, y, t) + 0.6 * flecks(at_d, at_y, at_t)
    # faint spots on single scales below the stripe, in loose groups that thin out downwards
    below = stripe_height(at_d) - at_y
    fade = step(0.08, 0.15, below) * step(0.46, 0.14, below)
    likely = 0.62 * fade * step(0.36, 0.62, noise(at_d * 5.0, at_y * 9.0, 57))
    luck = [paintkit.cell_random(column, row, seed) for seed in (6, 7, 8, 10)]
    spot = step(1.25, 0.55, np.hypot((cx - 0.35 - 0.3 * luck[1]) / (0.26 + 0.22 * luck[2]), (cy - 0.35 - 0.3 * luck[3]) / 0.40))
    colour = mix(colour, (122, 122, 74), (0.20 + 0.26 * luck[0]) * (0.4 + 0.6 * fade) * spot * (chance < likely))
    colour = mix(colour, (52, 72, 38), 0.55 * loose)
    colour = mix(colour, STRIPE, 0.86 * band)

    # a darker rim behind each scale, a glint on some
    scaled = step(0.97, 0.82, t)
    rim = step(0.42, 0.78, np.hypot(cx - 0.26, (cy - 0.5) * 0.95))
    glint = (chance > 0.90) * step(0.15, 0.3, t) * step(0.75, 0.6, t)
    colour *= (1 + scaled * (0.05 - 0.13 * rim * (1 + 0.5 * step(0.35, 0.15, t)) + 0.07 * (chance - 0.5) + 0.08 * glint))[..., None]
    # lateral line, arched like the back above the stripe
    line_at = np.interp(d, [1.8, 2.6, 3.4, 4.2, 4.9, 5.4], [0.285, 0.275, 0.300, 0.350, 0.430, 0.480])
    colour *= (1 + 0.13 * (np.abs(t - line_at) * girth < 0.012) * (cx < 0.7) * (d > 1.8))[..., None]

    # A dark line where fins stand on the body.
    colour *= (1 - 0.28 * (arc < 0.03) * (d > 2.14) * (d < 4.32) - 0.14 * ((girth - arc) < 0.03) * (d > 3.6) * (d < 4.3))[..., None]
    # the tail runs out into the fin
    colour = mix(colour, tail_root(d, y), step(5.02, 5.26, d))
    # its last faces stand upright, unlike those before them: evens out the light where they begin
    even = np.interp(y - AXIS, [-0.12, 0.12], [-0.08, 0.10]) * step(5.56, JOINTS[2], d) * (d > JOINTS[2])
    colour *= (1 + even)[..., None]
    # Shadow under the gill cover, pale skin where the pectoral fin grows.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (222, 214, 158), 0.6 * step(1.0, 0.5, np.hypot((d - 1.84) / 0.10, (y - 0.665) / 0.15)))
    colour *= (1 - 0.42 * step(0.26, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(THROAT + 0.6, GILL_RING - 0.1, ring) * step(2.35, 1.7, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Olive crown, brassy green cheek and gill cover, silvery white jaws and throat."""
    bx, by = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[by, bx], values[by, bx], values)
    bd, bh, bt = block(d), block(y), block(t)
    # colour by height above the lower edge of the head, so that the snout is not painted by its own short girth
    low = np.interp(d, [0.08, 0.5, 0.92, 1.3, 1.8], [0.70, 0.48, 0.34, 0.27, 0.21])
    high = np.interp(d, [0.08, 0.3, 0.52, 0.86, 1.16, 1.62], [1.09, 1.20, 1.34, 1.54, 1.69, 1.81])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    fall = fall + 0.07 * (noise(d * 4.5, y * 5, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), *HEAD_TO_THROAT)
    head *= (1 + 0.10 * (noise(bd * 12, bh * 12 + block(x) * 8, 12) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    head = mix(head, (50, 70, 36), 0.40 * step(0.56, 0.66, noise(bd * 7, bt * 9, 14)) * step(0.34, 0.16, fall))

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - THROAT
    side = step(1.9, 2.4, k)
    cheek = (ring < THROAT) * side
    plate = (ring > THROAT + 1) * side
    head = mix(head, (206, 204, 104), 0.26 * cheek * step(0.36, 0.08, np.hypot(d - 0.98, (y - 0.92) * 0.8)))
    head *= (1 + 0.07 * cheek * step(0.30, 0.05, np.hypot(d - 0.98, (y - 0.90) * 0.8)))[..., None]
    sheen = step(0.45, 0.70, noise(bd * 8, bh * 9, 15))
    head = mix(head, (204, 208, 110), 0.34 * plate * sheen * step(0.58, 0.72, y) * step(1.40, 1.25, y))
    head = mix(head, (150, 196, 146), 0.24 * plate * (1 - sheen) * step(0.80, 0.95, y) * step(1.45, 1.30, y))
    # small scales on cheek and gill cover
    row = np.floor(ys / 3.0)
    at = xs / 4.0 + 0.5 * (row % 2)
    rim = step(0.40, 0.75, np.hypot(at - np.floor(at) - 0.28, (ys / 3.0 - row - 0.5) * 0.9))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 + step(0.80, 0.90, d) * side * step(0.80, 0.70, fall) * (0.03 - 0.08 * rim))[..., None]

    # Dark marks: oblique lines behind the eye, one before it, and the blotch at the point of the gill cover.
    fray = 0.030 * (noise(bd * 14, bh * 14, 16) - 0.5)
    wide = 0.75 * (noise(d * 15, y * 11, 18) - 0.5) + 0.45 * (noise(d * 30, y * 26, 19) - 0.5)
    for points, half, strength in (([(0.76, 1.155), (1.18, 1.085)], 0.052, 0.70), ([(0.84, 0.950), (1.17, 0.840)], 0.036, 0.58), ([(0.98, 0.765), (1.18, 0.690)], 0.026, 0.46),
                                   ([(1.27, 1.165), (1.66, 1.175)], 0.070, 0.66), ([(0.52, 1.075), (0.20, 1.005)], 0.030, 0.55)):
        away = paintkit.polyline_distance(d, y, points)[0] / half + 1.5 * wide
        gap = 0.30 + 0.70 * step(0.36, 0.56, noise(d * 10, y * 7, 17))
        head = mix(head, (44, 62, 36), strength * gap * step(1.20, 0.50, away) * (k > 1.6) * (socket > 1.15))
    head = mix(head, STRIPE, 0.86 * step(1.15, 0.80, np.hypot((d - 1.745) / 0.085, (y - 1.110) / 0.095) + 0.5 * wide) * (ring > THROAT + 1))

    head = mix(head, (238, 238, 190), 0.42 * step(2.75, 3.5, k) * step(-0.13, -0.07, behind_edge) * (behind_edge < -0.03) * step(5.5, 4.9, k))
    head *= (1 - 0.34 * step(2.75, 3.6, k) * (behind_edge >= -0.03) * (behind_edge < 1.08) * step(5.7, 5.0, k))[..., None]
    # seam between the two bones of the gill cover, pale skin along its rear edge, folds at the throat
    head *= (1 - 0.18 * plate * line(d, y, [(1.27, 0.700), (1.50, 0.660), (1.68, 0.640)], 0.006))[..., None]
    head = mix(head, (240, 240, 214), 0.55 * step(GILL_RING - 0.10, GILL_RING - 0.05, ring) * step(2.6, 3.1, k) * step(6.9, 6.2, k))
    head *= (1 - 0.10 * step(4.9, 5.3, k) * (ring > THROAT + 1) * step(0.09, 0.04, np.abs(ring - (GILL_RING - 0.45))))[..., None]

    # The eye sits in a dark ring. Two nostrils before it.
    head *= (1 - 0.40 * step(1.38, 1.12, socket) * (k > 1.6))[..., None]
    for at in ((0.400, 1.175), (0.335, 1.125)):
        head = mix(head, (30, 38, 24), 0.9 * (np.hypot(d - at[0], y - at[1]) < 0.017))

    # The upper lip, and the shadow above the maxilla that sets the plate off.
    jaw = ring < THROAT
    head = mix(head, (206, 206, 150), 0.60 * jaw * (k > 4) * step(3.6, 2.2, ring))
    head *= (1 - 0.35 * jaw * (k > 4.55) * step(3.4, 2.6, ring))[..., None]
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(0.940, 0.445)])
    head *= (1 - 0.46 * step(0.046, 0.012, away) * step(0.0, 0.22, share) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs):
    """Olive tip, pale lip, silvery white chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    # the lip shows below the shadow of the cleft; a groove parts it from the chin
    colour = ramp(k, [1.0, 1.22, 1.45, 1.95, 2.12, 2.32, 2.6, 3.2, 4.0], [(74, 62, 44), (112, 106, 70), (194, 194, 138), (222, 222, 172), (196, 198, 148), (160, 166, 116), (224, 219, 166), (247, 239, 190), (255, 246, 204)])
    colour = mix(colour, (112, 124, 64), 0.72 * step(0.34, 0.02, d + 0.10 * (noise(d * 9 + x * 6, k * 3, 6) - 0.5)) * step(3.5, 2.0, k))
    # the two bones of the jaw, with the soft skin of the throat between them
    seam = np.interp(d, [0.10, 0.30, 0.60, 1.00], [0.030, 0.085, 0.150, 0.180])
    colour *= (1 - 0.20 * step(0.022, 0.008, np.abs(x - seam)) * (k > 2.6) * step(0.10, 0.24, d))[..., None]
    colour = mix(colour, (232, 222, 184), 0.45 * (x < seam) * (k > 2.6) * step(0.10, 0.30, d))
    colour *= (1 + 0.08 * (noise(d * 12, k * 4 + x * 6, 7) - 0.5))[..., None]
    return colour


def paint_maxilla(attrs):
    """The plate: pale olive silver, brightest along its middle, with a seam and a dark edge below."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.10, 0.22, 0.45, 0.80, 0.94], [(128, 136, 84), (230, 225, 160), (252, 243, 190), (236, 228, 168), (120, 110, 76)])
    colour *= (1 - 0.13 * (np.abs(v - 0.36) < 0.07) * (d > 0.50) * (d < 0.90))[..., None]
    colour = mix(colour, (130, 148, 78), 0.50 * step(0.50, 0.25, d))
    return colour * (1 + 0.06 * (noise(d * 12, y * 12, 51) - 0.5))[..., None]


def paint_eye(attrs):
    """Golden brown iris, a bright ring round the pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(214, 178, 74), (184, 142, 54), (134, 104, 44)])
    colour = np.where((radius < 0.60)[..., None], (252, 226, 122), colour)
    colour = np.where((radius < 0.50)[..., None], (14, 15, 20), colour)
    colour = np.where((radius > 0.88)[..., None], (42, 50, 30), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (246, 248, 242), colour)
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


def paint_spines(m, p, q, fin):
    """Low spines, pale against a dusky olive membrane that is cut in behind each of them."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(98, 112, 62), (88, 100, 60), (64, 76, 50)])
    colour *= (1 + 0.14 * (noise(m.position * 30, m.along * 4, 61) - 0.5) - 0.28 * step(0.18, 0.0, m.along))[..., None]
    spines = (m.ray < 0.0125) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(148, 154, 96), (176, 178, 118), (196, 194, 140)]), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.96, 0.84, 0.70, 0.78])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, seed, stops, ray, strength=0.42, branch=0.5, depth=0.03):
    """A soft-rayed fin: a membrane shaded from base to edge under rays of another tone."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], stops)
    colour *= (1 + 0.11 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.20 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, strength, branch)
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_tail_fin(m, p, q):
    """The tail fin, whose first fifth still wears the colours of the body."""
    colour, alpha = paint_soft(m, 87, [FIN_ROOT, (120, 128, 74), (102, 110, 68), (60, 68, 52)], (66, 76, 46))
    # a little brighter, because the skin of the stalk is turned more towards the light
    return mix(1.06 * tail_root(p, q), colour, step(5.62, 5.98, p + 0.10 * (noise(p * 9, q * 16, 88) - 0.5))), alpha


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, 81, [(128, 140, 76), (138, 148, 84), (116, 126, 76), (76, 86, 60)], (74, 86, 50)),
    "anal": lambda m, p, q, fin: paint_soft(m, 84, [(204, 206, 138), (164, 170, 104), (124, 134, 82), (80, 90, 62)], (88, 98, 58)),
    "caudal": lambda m, p, q, fin: paint_tail_fin(m, p, q),
    "pectoral": lambda m, p, q, fin: paint_soft(m, 90, [(226, 220, 150), (206, 208, 136), (196, 202, 130), (178, 186, 118)], (138, 148, 80), 0.50, 0.6),
    "pelvic": lambda m, p, q, fin: paint_soft(m, 93, [(236, 234, 192), (214, 214, 158), (170, 174, 118), (124, 132, 88)], (134, 140, 88), 0.45, 0.45),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (196, 150, 132)), ("gills", (92, 52, 44))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["lip"]
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [(140, 146, 88), (196, 150, 132)])
    alpha[py:py + PATCH, px:px + LIP_LENGTH] = True
    # Wide, because the long faces of the far version cut across the dips in the outline, but not up to
    # the fins, whose faces would show it beside their own outline.
    painted = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 6)
    fin_area = paintkit.coverage([face for face in faces if face.island in parts], WIDTH, HEIGHT) > 0
    alpha &= painted | ~paintkit.grow(fin_area, 2)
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

    # Hovering, as it does for most of the day: the pectorals scull in turn, soft dorsal fin and tail ripple, it breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 2.6, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 3, l + 80), s * (-8 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 4.0 * animkit.sine(phase, 2, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3.5 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: one and a half beats a second. The front stays stiff, the wave grows behind the middle.
    swim = animkit.Clip(0.66, 14)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 6.0, 55), ("tail", 10.0, 110), ("caudal_fin", 13.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (13 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (7, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.80, 1))
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 23, 0))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 6))
    # the fins follow the slope of the back: scaled alone they would lift off behind, so they also turn down
    dart.hold("dorsal_fin_1", "scale", (1, 0.32, 1))
    dart.hold("dorsal_fin_1", "rotation", (-2.5, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    dart.hold("dorsal_fin_2", "rotation", (-3, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.52 + 0.32 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.2, 1.2, 0.08)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
