"""Speckled peacock bass (Cichla temensis): model, texture and animations.

    python tools/species/speckled_peacock_bass.py            writes the three asset files
    python tools/species/speckled_peacock_bass.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of fish seen
from the side: head 30 % of the total length, greatest depth 24.5 %, tail stalk 9.5 %, spiny dorsal
fin from 32 to 56 %, soft one to 74 %, anal fin from 62 to 75 %.

The dress lies between the two this fish wears in turn: the three bars and the black band behind the eye of
the breeding season, with the rows of pale dashes of the rest of the year showing through.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "speckled_peacock_bass"
WIDTH, HEIGHT = 512, 256
DENSITY = 57        # texels per unit: a texel is about 1.1 mm of fish
EYE_DENSITY = 88
LENGTH = 8.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.65, 1.930, 0.325, 0.460),
    (2.30, 2.080, 0.225, 0.515),
    (2.80, 2.145, 0.200, 0.535),
    (3.50, 2.160, 0.200, 0.530),
    (4.00, 2.135, 0.205, 0.500),
    (4.40, 2.080, 0.225, 0.462),
    (4.95, 1.940, 0.305, 0.390),
    (5.30, 1.815, 0.415, 0.335),
    (5.65, 1.675, 0.545, 0.275),
    (6.15, 1.500, 0.700, 0.165),
    (6.65, 1.500, 0.700, 0.045),
])
JOINTS = (4.40, 5.65, 6.65)         # body | rear | tail | caudal fin
AXIS = 1.10                         # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.036), (0.755, 0.150), (0.965, 0.340), (1.00, 0.560), (0.83, 0.775), (0.50, 0.940)]
TAIL_SHAPE = [(0.42, 0.045), (0.76, 0.165), (0.95, 0.335), (1.00, 0.540), (0.82, 0.755), (0.52, 0.920)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper jaw on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.300, 0.000, 1.372), (0.240, 0.000, 1.334), (0.180, 0.000, 1.280), (0.138, 0.000, 1.212), (0.118, 0.000, 1.165),
     (0.130, 0.000, 1.105), (0.240, 0.000, 1.105), (0.300, 0.000, 1.115)],
    [(0.460, 0.000, 1.468), (0.450, 0.120, 1.450), (0.420, 0.212, 1.388), (0.340, 0.262, 1.215), (0.290, 0.285, 1.105),
     (0.280, 0.270, 1.020), (0.390, 0.140, 1.060), (0.460, 0.000, 1.085)],
    [(0.950, 0.000, 1.692), (0.945, 0.155, 1.670), (0.930, 0.285, 1.585), (0.910, 0.392, 1.215), (0.900, 0.425, 0.965),
     (0.900, 0.405, 0.848), (0.930, 0.200, 0.935), (0.960, 0.000, 0.970)],
    [(1.500, 0.000, 1.878), (1.500, 0.185, 1.848), (1.500, 0.345, 1.745), (1.500, 0.475, 1.235), (1.500, 0.505, 0.860),
     (1.300, 0.455, 0.700), (1.310, 0.230, 0.785), (1.320, 0.000, 0.820)],
    # the edge of the preopercle, whose lower points are the throat behind the mouth; then the crease behind it
    [(1.850, 0.000, 1.980), (1.850, 0.200, 1.945), (1.860, 0.385, 1.790), (1.900, 0.525, 1.300), (1.930, 0.550, 0.870),
     (1.640, 0.478, 0.550), (1.430, 0.285, 0.450), (1.370, 0.000, 0.436)],
    [(1.875, 0.000, 1.986), (1.875, 0.202, 1.951), (1.886, 0.387, 1.796), (1.932, 0.503, 1.303), (1.962, 0.522, 0.870),
     (1.668, 0.456, 0.542), (1.455, 0.278, 0.440), (1.395, 0.000, 0.426)],
    # the rear edge of the gill cover, with its blunt point
    [(2.300, 0.000, 2.080), (2.300, 0.212, 2.040), (2.340, 0.412, 1.858), (2.470, 0.552, 1.360), (2.400, 0.575, 0.900),
     (2.150, 0.495, 0.510), (1.850, 0.300, 0.300), (1.650, 0.000, 0.325)],
]
STEP = (0.0, 0.0, 0.006, 0.050, 0.062, 0.056, 0.034, 0.0)  # how far the gill cover stands out from the shoulder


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
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.30
    end[:, 2] += 0.42
    return [
        *head,
        shoulder,
        section([2.74, 2.74, 2.76, 2.88, 2.88, 2.74, 2.54, 2.42], BODY_SHAPE),
        section(3.60, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.05, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(6.15, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 10, 12, 14
EYE = dict(d=1.215, y=1.478, radius=0.155)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (418, 2), "pectoral": (418, 112), "pelvic": (418, 166), "jaw": (328, 172), "dorsal_1": (2, 172), "dorsal_2": (134, 172),
          "anal": (238, 172), "maxilla": (4, 134), "eye": (4, 4), "mouth": (480, 212), "gills": (480, 222), "lip": (480, 232)}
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
    # Fourteen spines, the fourth the longest, sinking in a low arc to the notch; then the tall rounded soft part.
    bases = np.linspace(2.54, 4.50, 14)
    lengths = [0.30, 0.50, 0.62, 0.66, 0.65, 0.61, 0.56, 0.50, 0.44, 0.39, 0.35, 0.31, 0.28, 0.27]
    angles = np.radians(np.linspace(26, 52, 14))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    tips = along_contour([(4.84, 2.42), (5.10, 2.60), (5.42, 2.70), (5.74, 2.70), (5.99, 2.55), (6.14, 2.32), (6.14, 2.06), (6.04, 1.81)], 15)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(4.56, 5.90, 15), tips)]
    # three short spines, ten soft rays
    bases = np.concatenate([[4.95, 5.01, 5.08], np.linspace(5.16, 5.96, 10)])
    tips = np.concatenate([[(5.12, 0.180), (5.28, 0.060), (5.44, -0.050)], along_contour([(5.60, -0.13), (5.84, -0.18), (6.08, -0.12), (6.25, 0.04), (6.32, 0.25), (6.28, 0.45), (6.16, 0.59)], 10)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: broad, its edge almost straight, with rounded corners.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.005, 0.25), (LENGTH - 0.035, 0.48), (LENGTH - 0.090, 0.70), (LENGTH - 0.200, 0.83), (LENGTH - 0.360, 0.87), (LENGTH - 0.58, 0.80)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((6.72, AXIS + 0.38 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.98, 0.30), (1.20, 0.27), (1.32, 0.17), (1.34, 0.03), (1.25, -0.13), (1.08, -0.27), (0.85, -0.36), (0.62, -0.36), (0.44, -0.30)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.115, -0.115, 13), tips)]
    tips = along_contour([(0.80, 0.20), (0.97, 0.13), (0.96, -0.02), (0.84, -0.19), (0.64, -0.31), (0.44, -0.29)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.075, -0.075, 9), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 6, 9, 13], embed=0.09),
        "dorsal_2": Fin(dorsal_2, [0, 3, 6, 9, 12, 14], embed=0.09),
        "anal": Fin(anal[::-1], [0, 2, 5, 8, 10, 12], embed=0.09),
        "caudal": Fin(caudal, [0, 2, 4, 8, 12, 14, 16], embed=0.12),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.07),
        "pelvic": Fin(pelvic, [0, 2, 5, 8], embed=0.07),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.500, 0.840, z(2.56)])
PECTORAL_ALONG = unit([0.38, -0.10, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.205, 0.255, z(2.60)])
PELVIC_ALONG = unit([0.28, -0.40, 0.87])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 0.95, 0]), PELVIC_ALONG))

# The lower jaw: a trough that projects beyond the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(0.250, 0.000, 1.060), (0.100, 0.000, 1.185), (0.000, 0.000, 1.120), (0.035, 0.000, 0.965), (0.170, 0.000, 0.835)],
    [(0.300, 0.000, 1.000), (0.190, 0.190, 1.130), (0.100, 0.218, 1.035), (0.150, 0.185, 0.870), (0.250, 0.000, 0.765)],
    [(0.760, 0.000, 0.820), (0.660, 0.348, 0.960), (0.640, 0.392, 0.850), (0.680, 0.312, 0.695), (0.740, 0.000, 0.600)],
    [(1.150, 0.000, 0.660), (1.080, 0.422, 0.795), (1.060, 0.455, 0.690), (1.080, 0.360, 0.560), (1.120, 0.000, 0.500)],
    [(1.500, 0.000, 0.560), (1.400, 0.440, 0.620), (1.380, 0.446, 0.545), (1.440, 0.300, 0.436), (1.410, 0.000, 0.416)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.680, z(1.300)])
GAPE = 34  # degrees of a wide strike

# The maxilla, the broad plate that ends below the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.360, 1.130), (0.385, 1.000), 0.007), ((0.850, 1.010), (0.830, 0.815), 0.024), ((1.250, 0.875), (1.190, 0.640), 0.034), ((1.450, 0.745), (1.360, 0.560), 0.030)]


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
    model.bone("root", None, (0, 1.15, 0))
    body = model.bone("body", "root", (0, 1.15, z(2.9)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.54), z(2.54)))
    model.bone("dorsal_fin_2", "rear", (0, top(4.60), z(4.60)))
    model.bone("anal_fin", "rear", (0, bot(4.98), z(4.98)))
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
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2) if index == FIRST_CAUDAL else None):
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
    lip = np.array([0.375, 0.880, z(0.860)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.342, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.440, 0.625, z(1.240)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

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
    far_jaw(model, chin, chin_corner)
    return model, parts


def far_jaw(model, chin, chin_corner):
    """From afar the lower jaw is a thin copy of the throat. This one is deep in the chin: gives it its depth and its own colours."""
    lip = np.array([ring[LIP] for ring in HEAD[:THROAT + 1]])
    for face in model.far["body"].faces:
        points = np.array(face.points)
        d = points[:, 2] + LENGTH / 2
        under = np.interp(d, lip[:, 0], lip[:, 2]) - points[:, 1]
        if face.island != "skin" or d.max() > lip[-1, 0] + 1e-6 or under.min() < -1e-3:
            continue
        rows = np.where(under < 1e-3, 2, np.where(np.abs(points[:, 0]) > 1e-3, 3, 4))  # the points of the jaw's rings
        points[:, 1] -= 0.15 * (rows > 2) * step(lip[-1, 0] - 0.25, lip[-2, 0], d)
        face.points = [tuple(float(c) for c in point) for point in points]
        flat, at = np.array(chin.flat), np.array(chin.rings)[:, :, 2] + LENGTH / 2
        face.uvs = [tuple(float(np.interp(along, at[:, row], flat[:, row, c])) + chin_corner[c] for c in (0, 1)) for along, row in zip(d, rows)]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.07, 0.17, 0.29, 0.42, 0.54, 0.66, 0.76, 0.88, 1.00],
                 [(62, 70, 40), (76, 85, 46), (104, 110, 55), (156, 154, 68), (204, 186, 80), (234, 204, 90), (249, 212, 106), (253, 228, 148), (252, 240, 196), (253, 245, 212)])
HEAD_TO_THROAT = ([0.00, 0.12, 0.26, 0.42, 0.56, 0.70, 0.84, 1.00],
                  [(62, 69, 38), (80, 87, 45), (114, 117, 53), (176, 163, 60), (220, 190, 64), (240, 200, 76), (246, 176, 88), (232, 118, 66)])
BAR = (34, 36, 24)
BLACK = (22, 23, 20)
DASH = (246, 230, 142)
FIN_DUSK = (84, 92, 66)
FIN_RED = (206, 78, 34)
SCALE = (3.0, 3.0)  # texels: about 100 scales along the flank
# middle of each bar where it is widest, half its width, share of the girth at which it ends
BARS = ((2.90, 0.170, 0.660), (3.92, 0.165, 0.640), (5.02, 0.115, 0.560))
EYESPOT = dict(d=7.02, y=1.300, radius=0.118)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def bars(d, t):
    """Strength 0..1 of the three upright bars. They fade in below the back and taper out above the belly."""
    best = np.zeros(np.shape(d))
    for index, (middle, half, end) in enumerate(BARS):
        fray = 0.075 * (noise(d * 6, t * 16, 41 + index) - 0.5) + 0.050 * (noise(d * 15, t * 34, 44 + index) - 0.5)
        wide = half * np.interp(t, [0.0, 0.10, 0.30, end - 0.12, end], [0.70, 0.90, 1.0, 0.86, 0.45])
        across = step(wide + 0.030, wide - 0.030, np.abs(d - middle - 0.10 * (t - 0.3) + fray))
        best = np.maximum(best, across * step(end + 0.02, end - 0.07, t + fray) * np.interp(t, [0.0, 0.07, 0.16], [0.35, 0.65, 1.0]))
    return best


def dashes(d, t):
    """Strength 0..1 of the pale dashes, which stand in rows along the flank, those of one row between those of the next."""
    best = np.zeros(np.shape(d))
    for index, (row, pace, strength) in enumerate(((0.155, 0.270, 0.80), (0.270, 0.300, 1.0), (0.385, 0.285, 1.0), (0.500, 0.310, 0.85))):
        # behind the middle the rows draw together with the body, and the third runs on to the tail fin
        cell = np.floor(d / pace + 0.5 * (index % 2))
        a, b, c = (cell_random(cell, 0 * cell + index, 70 + i) for i in range(3))
        middle = (cell + 0.36 + 0.28 * a - 0.5 * (index % 2)) * pace
        size = np.hypot((d - middle) / (0.056 + 0.030 * b), (t - row - 0.030 * (c - 0.5)) / 0.0165)
        best = np.maximum(best, step(1.35, 0.75, size) * strength * (0.60 + 0.40 * c))
    return best * step(2.50, 2.75, d)


def eyespot(colour, d, y):
    """The black spot in its broken yellow ring. It lies half on the stalk, half on the fin, so both paint it from here."""
    a, b = d - EYESPOT["d"], y - EYESPOT["y"]
    away = np.hypot(a * 1.10, b * 0.92) / EYESPOT["radius"]
    angle = np.arctan2(b, a)
    ring = step(1.60, 1.42, away) * step(0.90, 1.05, away) * (0.55 + 0.45 * step(-0.6, -0.1, np.cos(2 * angle - 0.5)))
    colour = mix(colour, (250, 214, 84), 0.95 * ring)
    return mix(colour, BLACK, step(1.10, 0.92, away))


def lower_red(d, y):
    """Where the red lower half of the tail fin begins."""
    return step(AXIS + 0.075, AXIS - 0.045, y + 0.05 * (noise(d * 9, y * 9, 31) - 0.5) + 0.05 * (d - 7.0))


def tail_root(d, y):
    """Colour where the body runs out into the tail fin. The skin of the stalk and the fin both take it
    from here, so that nothing shows where one ends on the other."""
    reach = 0.40 + 0.286 * np.clip(d - JOINTS[2], 0, None)  # the fin spreads, and the colours of the body with it
    share = np.clip(0.5 - (y - AXIS) / (2 * reach), 0, 1)
    colour = ramp(np.clip(share * 0.92, 0, 1), *BACK_TO_BELLY)
    fin = mix(np.broadcast_to(np.array(FIN_DUSK, float), (*np.shape(d), 3)), FIN_RED, lower_red(d, y))
    return mix(colour, fin, step(6.58, 7.12, d + 0.20 * (noise(d * 6, y * 12, 8) - 0.5) + 0.10 * step(0.05, 0.4, AXIS - y)))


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
    chance = cell_random(column, row, 5)

    # Ground: green-olive back, golden flank, white-yellow belly, warmest along the lower flank in front.
    colour = ramp(np.clip(t + 0.05 * (noise(d * 1.6, t * 5, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    colour = mix(colour, (238, 160, 52), 0.42 * step(0.50, 0.66, t) * step(0.86, 0.74, t) * step(5.2, 3.0, d))
    colour = mix(colour, (196, 176, 62), 0.22 * step(0.40, 0.75, noise(d * 1.9, t * 6, 9)) * step(0.12, 0.26, t) * step(0.70, 0.50, t))
    # behind the bars the fish turns greener and duller
    colour = mix(colour, (132, 136, 74), 0.30 * step(5.0, 6.3, d) * step(0.80, 0.60, t))
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.74, 0.86, 1.0], [0.86, 0.93, 1.0, 1.06, 1.05, 1.03, 0.98, 0.99, 1.0])[..., None]
    colour *= np.interp(k, [4.0, 5.0, 5.7], [1.0, 0.94, 1.0])[..., None]

    # A darker rim behind each scale, a glint on some.
    scaled = step(0.95, 0.78, t)
    rim = step(0.40, 0.80, np.hypot(cx - 0.22, (cy - 0.5) * 0.95))
    colour *= (1 + scaled * (0.045 - 0.115 * rim + 0.07 * (chance - 0.5) + 0.07 * (chance > 0.90) * step(0.15, 0.3, t)))[..., None]
    # The lateral line breaks off behind the middle and goes on lower down, as in all cichlids.
    upper = np.interp(d, [2.5, 3.4, 4.6, 5.2], [0.330, 0.300, 0.300, 0.330])
    line_at = np.where(d < 5.1, upper, np.interp(d, [5.1, 6.6], [0.470, 0.500]))
    colour *= (1 - 0.12 * (np.abs(t - line_at) * girth < 0.013) * (cx < 0.7) * (d > 2.5))[..., None]

    # The pattern: half of it follows the texels, half the scales, which frays its edges without specks.
    bar = 0.5 * bars(d, t) + 0.5 * bars(scale_wise(d), scale_wise(t))
    colour = mix(colour, BAR, 0.88 * bar)
    colour = mix(colour, DASH, 0.70 * dashes(d, t) * (1 - 0.55 * bar) * step(6.75, 6.45, d))

    # A dark line where fins stand on the body.
    colour *= (1 - 0.28 * (arc < 0.035) * (d > 2.52) * (d < 5.92) - 0.08 * ((girth - arc) < 0.035) * (d > 4.93) * (d < 5.98))[..., None]
    colour = mix(colour, tail_root(d, y), step(6.30, 6.62, d))
    # its last faces stand upright, unlike those before them: evens out the light where they begin
    even = np.interp(y - AXIS, [-0.30, -0.14, 0.14], [0.02, 0.10, 0.10]) * step(6.98, JOINTS[2], d) * (d > JOINTS[2])
    under = 0.19 * step(6.72, 7.02, d) * step(4.8, 5.2, k)  # and those below look down
    colour *= (1 + even + under)[..., None]
    colour = eyespot(colour, d, y)
    # Shadow under the gill cover, pale skin where the pectoral fin grows.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (236, 186, 92), 0.55 * step(1.0, 0.5, np.hypot((d - 2.56) / 0.12, (y - 0.840) / 0.18)))
    colour *= (1 - 0.40 * step(0.24, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(THROAT + 0.6, GILL_RING - 0.1, ring) * step(2.35, 1.7, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.015):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# The black band behind the eye: patches run together along the top, loose ones below. Middle, half length, half height.
BLOTCHES = ((1.560, 1.395, 0.115, 0.055), (1.710, 1.375, 0.120, 0.085), (1.830, 1.290, 0.085, 0.080), (2.040, 1.325, 0.130, 0.095), (2.190, 1.285, 0.115, 0.115),
            (2.330, 1.270, 0.075, 0.060), (1.770, 1.170, 0.045, 0.060), (1.620, 1.240, 0.040, 0.030), (2.110, 1.120, 0.060, 0.045), (2.290, 1.110, 0.050, 0.060),
            (1.680, 1.080, 0.030, 0.035), (2.030, 1.010, 0.035, 0.030), (1.840, 1.020, 0.035, 0.050), (2.200, 0.960, 0.030, 0.035))


def band(d, y):
    """Strength 0..1 of the black band on cheek and gill cover."""
    fray = 0.80 * (noise(d * 13, y * 13, 18) - 0.5) + 0.35 * (noise(d * 27, y * 27, 19) - 0.5)
    best = np.zeros(np.shape(d))
    for at_d, at_y, long, high in BLOTCHES:
        best = np.maximum(best, step(1.16, 0.92, np.hypot((d - at_d) / long, (y - at_y) / high) + fray))
    return best


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Olive crown, golden cheek and gill cover, orange-red throat."""
    bx, by = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[by, bx], values[by, bx], values)
    bd, bh = block(d), block(y)
    # colour by height above the lower edge of the head, so that the snout is not painted by its own short girth
    low = np.interp(d, [0.12, 0.7, 1.4, 1.8, 2.5], [0.82, 0.60, 0.38, 0.29, 0.22])
    high = np.interp(d, [0.12, 0.45, 0.95, 1.5, 1.85, 2.3], [1.28, 1.43, 1.67, 1.88, 1.98, 2.08])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    fall = fall + 0.07 * (noise(d * 3.6, y * 4, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), *HEAD_TO_THROAT)
    head *= (1 + 0.10 * (noise(bd * 10, bh * 10 + block(x) * 7, 12) - 0.5) + 0.04 * (cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - THROAT
    side = step(1.9, 2.4, k)
    cheek = (ring < THROAT) * side
    plate = (ring > THROAT + 1) * side
    swell = np.hypot(d - 1.62, (y - 1.05) * 0.8)
    head = mix(head, (232, 200, 70), 0.42 * cheek * step(0.42, 0.08, swell))
    head *= (1 + 0.06 * cheek * step(0.36, 0.05, swell))[..., None]
    sheen = step(0.45, 0.70, noise(bd * 6, bh * 7, 15))
    head = mix(head, (236, 208, 84), 0.40 * plate * sheen * step(0.62, 0.85, y) * step(1.72, 1.45, y))
    # small scales on cheek and gill cover
    row = np.floor(ys / 3.0)
    at = xs / 3.0 + 0.5 * (row % 2)
    rim = step(0.40, 0.78, np.hypot(at - np.floor(at) - 0.24, (ys / 3.0 - row - 0.5) * 0.9))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 + step(1.36, 1.50, d) * side * step(0.80, 0.70, fall) * (0.03 - 0.075 * rim))[..., None]

    head = mix(head, (250, 226, 128), 0.45 * step(2.75, 3.5, k) * step(-0.12, -0.06, behind_edge) * (behind_edge < -0.03) * step(5.5, 4.9, k))
    head *= (1 - 0.32 * step(2.75, 3.6, k) * (behind_edge >= -0.03) * (behind_edge < 1.08) * step(5.7, 5.0, k))[..., None]
    # seam between the two bones of the gill cover, pale skin along its rear edge, folds at the throat
    head *= (1 - 0.18 * plate * line(d, y, [(1.98, 0.800), (2.20, 0.740), (2.36, 0.720)], 0.008))[..., None]
    head = mix(head, (250, 214, 140), 0.50 * step(GILL_RING - 0.10, GILL_RING - 0.05, ring) * step(2.6, 3.1, k) * step(6.9, 6.2, k))
    head *= (1 - 0.12 * step(4.9, 5.3, k) * (ring > THROAT + 1) * (step(0.10, 0.04, np.abs(ring - (GILL_RING - 0.35))) + step(0.10, 0.04, np.abs(ring - (GILL_RING - 0.65)))))[..., None]
    head = mix(head, BLACK, 0.94 * band(d, y) * (k > 1.9) * (socket > 1.30))

    # The eye sits in a dark ring. One nostril on each side before it, as in all cichlids.
    head *= (1 - 0.36 * step(1.36, 1.12, socket) * (k > 1.6))[..., None]
    head = mix(head, (34, 38, 22), 0.9 * (np.hypot(d - 0.700, y - 1.455) < 0.027))

    # The upper lip, and the shadow above the maxilla that sets the plate off.
    jaw = ring < THROAT
    head = mix(head, (204, 190, 104), 0.60 * jaw * (k > 4) * step(3.6, 2.2, ring))
    head *= (1 - 0.35 * jaw * (k > 4.55) * step(3.4, 2.6, ring))[..., None]
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(1.400, 0.550)])
    head *= (1 - 0.40 * step(0.055, 0.015, away) * step(0.0, 0.22, share) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs):
    """Olive tip, pale lip, whitish chin that turns orange-red towards the throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    # the lip shows below the shadow of the cleft; a groove parts it from the chin
    colour = ramp(k, [1.0, 1.22, 1.45, 1.95, 2.12, 2.32, 2.6, 3.2, 4.0], [(74, 58, 36), (122, 108, 58), (206, 190, 108), (232, 214, 138), (206, 184, 112), (178, 156, 86), (232, 208, 146), (246, 228, 184), (250, 236, 200)])
    colour = mix(colour, (128, 128, 60), 0.66 * step(0.44, 0.03, d + 0.12 * (noise(d * 7 + x * 5, k * 3, 6) - 0.5)) * step(3.5, 2.0, k))
    colour = mix(colour, (232, 116, 62), 0.85 * step(0.55, 1.35, d + 0.20 * (noise(d * 6, x * 8, 9) - 0.5)) * step(2.2, 3.0, k))
    # the two bones of the jaw, with the soft skin of the throat between them
    seam = np.interp(d, [0.12, 0.38, 0.75, 1.50], [0.035, 0.105, 0.185, 0.225])
    colour *= (1 - 0.18 * step(0.027, 0.010, np.abs(x - seam)) * (k > 2.6) * step(0.12, 0.30, d))[..., None]
    colour *= (1 + 0.08 * (noise(d * 10, k * 4 + x * 5, 7) - 0.5))[..., None]
    return colour


def paint_maxilla(attrs):
    """The plate: yellow olive, brightest along its middle, with a seam and a dark edge below."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.10, 0.22, 0.45, 0.80, 0.94], [(138, 128, 60), (220, 196, 92), (242, 218, 118), (222, 192, 96), (124, 104, 58)])
    colour *= (1 - 0.13 * (np.abs(v - 0.36) < 0.07) * (d > 0.75) * (d < 1.28))[..., None]
    colour = mix(colour, (140, 138, 62), 0.45 * step(0.75, 0.40, d))
    return colour * (1 + 0.06 * (noise(d * 10, y * 10, 51) - 0.5))[..., None]


def paint_eye(attrs):
    """Red iris, a golden ring round the pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(214, 74, 36), (186, 46, 28), (128, 32, 24)])
    colour = np.where((radius < 0.62)[..., None], (244, 190, 82), colour)
    colour = np.where((radius < 0.50)[..., None], (14, 14, 18), colour)
    colour = np.where((radius > 0.90)[..., None], (50, 42, 26), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (246, 246, 240), colour)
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


def spots(m, rows, columns, seed):
    """Strength 0..1 of pale spots on the membranes between the rays, in rows across the fin."""
    a, b = m.position * columns, m.along * rows
    shift = 0.5 * (np.floor(b) % 2)
    column = np.floor(a + shift)
    luck = cell_random(column, np.floor(b), seed)
    away = np.hypot(a + shift - column - 0.5, (b - np.floor(b) - 0.5) * 1.1)
    return step(0.36, 0.20, away) * (0.45 + 0.55 * luck) * (luck > 0.12) * (m.along > 0.08)


def paint_spines(m, p, q, fin):
    """Spines against a dusky membrane with pale streaks, cut in behind each of them."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(104, 112, 62), (86, 92, 60), (54, 60, 46)])
    colour *= (1 + 0.12 * (noise(m.position * 30, m.along * 4, 61) - 0.5) - 0.25 * step(0.18, 0.0, m.along))[..., None]
    colour = mix(colour, (188, 186, 124), 0.50 * spots(m, 3, 13, 62))
    spines = (m.ray < 0.0155) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(134, 138, 82), (156, 156, 98), (182, 178, 122)]), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.96, 0.86, 0.74, 0.80])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, seed, stops, ray, strength=0.42, branch=0.5, depth=0.03):
    """A soft-rayed fin: a membrane shaded from base to edge under rays of another tone."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], stops)
    colour *= (1 + 0.11 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.18 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, strength, branch, 0.0105)
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_soft_dorsal(m, p, q, fin):
    colour, alpha = paint_soft(m, 81, [(110, 118, 66), (100, 108, 68), (84, 92, 62), (58, 66, 50)], (62, 70, 44))
    return mix(colour, (204, 204, 144), 0.50 * spots(m, 6, 11, 82)), alpha


def paint_tail_fin(m, p, q, fin):
    """The tail fin: dusky with pale spots above, red-orange below; its root still wears the colours of the body."""
    dark, alpha = paint_soft(m, 87, [FIN_DUSK, (90, 98, 70), (78, 86, 64), (54, 62, 50)], (56, 64, 44), depth=0.02)
    dark = mix(dark, (200, 202, 152), 0.46 * spots(m, 7, 17, 88) * step(7.12, 7.25, p))
    red, _ = paint_soft(m, 89, [FIN_RED, (214, 82, 34), (206, 66, 30), (172, 46, 26)], (150, 44, 24), 0.40, depth=0.02)
    colour = mix(dark, red, lower_red(p, q))
    # a little brighter, because the skin of the stalk is turned more towards the light
    colour = mix(1.05 * tail_root(p, q), colour, step(7.00, 7.35, p + 0.12 * (noise(p * 7, q * 12, 88) - 0.5)))
    return eyespot(colour, p, q), alpha


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": paint_soft_dorsal,
    "anal": lambda m, p, q, fin: paint_soft(m, 84, [(236, 176, 84), (232, 142, 54), (222, 108, 42), (196, 78, 34)], (176, 84, 36)),
    "caudal": paint_tail_fin,
    "pectoral": lambda m, p, q, fin: paint_soft(m, 90, [(246, 188, 88), (232, 178, 86), (220, 172, 88), (204, 164, 90)], (158, 122, 58), 0.50, 0.6),
    "pelvic": lambda m, p, q, fin: paint_soft(m, 93, [(240, 150, 66), (230, 104, 40), (216, 76, 34), (190, 56, 30)], (166, 56, 28), 0.42, 0.45),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (214, 152, 126)), ("gills", (104, 50, 40))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["lip"]
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [(156, 146, 78), (214, 152, 126)])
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

    # Hovering beside cover: the pectorals scull in turn, soft fins and tail ripple, it breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.3, 50), ("tail", 2.4, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 3, l + 80), s * (-6 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 4.0 * animkit.sine(phase, 2, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3.5 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.8 lengths a second, with 1.7 strong beats. The front stays stiff, the wave grows behind the middle.
    swim = animkit.Clip(0.6, 14)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 55), ("tail", 9.5, 110), ("caudal_fin", 12.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (7, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.75, 1))
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 21, 0))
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
    flop.track("root", "position", lambda phase: (0, -0.62 + 0.40 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.4, 1.4, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
