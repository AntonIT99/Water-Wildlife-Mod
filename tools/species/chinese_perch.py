"""Chinese perch, the freshwater mandarin fish (Siniperca chuatsi): model, texture and animations.

    python tools/species/chinese_perch.py            writes the three asset files
    python tools/species/chinese_perch.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on two photographs of adults
lying flat on their side, the fins on young fish with all fins spread, the width on fish seen from above:
gill cover to 32 % of the total length, greatest depth 31 % at the start of the dorsal fin, tail stalk
10 %, spiny dorsal fin from 31 to 61 %, soft one to 75 %, anal fin from 62 to 74 %, width 16 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "chinese_perch"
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
    (1.15, 1.770, 0.500, 0.390),
    (1.66, 2.065, 0.370, 0.465),
    (2.00, 2.180, 0.300, 0.490),
    (2.35, 2.205, 0.245, 0.502),
    (2.75, 2.180, 0.208, 0.500),
    (3.15, 2.115, 0.200, 0.475),
    (3.55, 2.010, 0.225, 0.425),
    (3.95, 1.860, 0.310, 0.355),
    (4.30, 1.670, 0.440, 0.290),
    (4.62, 1.480, 0.575, 0.228),
    (4.92, 1.350, 0.675, 0.165),
    (5.22, 1.320, 0.700, 0.092),
])
JOINTS = (3.55, 4.62, 5.22)         # body | rear | tail | caudal fin
AXIS = 1.010                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The back is a narrow ridge.
BODY_SHAPE = [(0.37, 0.036), (0.72, 0.155), (0.945, 0.340), (1.00, 0.560), (0.84, 0.770), (0.52, 0.930)]
TAIL_SHAPE = [(0.42, 0.045), (0.76, 0.165), (0.95, 0.335), (1.00, 0.530), (0.82, 0.750), (0.52, 0.918)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper jaw on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
# The forehead dips a little above the eye before it climbs to the hump.
HEAD = [
    [(0.255, 0.000, 1.200), (0.215, 0.000, 1.172), (0.172, 0.000, 1.130), (0.150, 0.000, 1.085), (0.142, 0.000, 1.045),
     (0.152, 0.000, 0.992), (0.220, 0.000, 0.995), (0.260, 0.000, 0.995)],
    [(0.340, 0.000, 1.252), (0.330, 0.070, 1.242), (0.310, 0.125, 1.200), (0.265, 0.160, 1.095), (0.235, 0.174, 1.020),
     (0.228, 0.162, 0.948), (0.290, 0.080, 0.960), (0.340, 0.000, 0.970)],
    [(0.470, 0.000, 1.330), (0.470, 0.100, 1.318), (0.465, 0.182, 1.268), (0.458, 0.242, 1.060), (0.455, 0.262, 0.930),
     (0.455, 0.250, 0.868), (0.480, 0.120, 0.905), (0.500, 0.000, 0.925)],
    [(0.840, 0.000, 1.545), (0.840, 0.128, 1.520), (0.840, 0.244, 1.412), (0.840, 0.338, 1.070), (0.840, 0.358, 0.810),
     (0.830, 0.330, 0.728), (0.830, 0.160, 0.780), (0.830, 0.000, 0.800)],
    # the edge of the preopercle, whose lower points are the throat behind the mouth; then the crease behind it
    [(1.270, 0.000, 1.840), (1.270, 0.165, 1.805), (1.280, 0.325, 1.630), (1.320, 0.428, 1.170), (1.345, 0.444, 0.840),
     (1.200, 0.388, 0.610), (1.030, 0.215, 0.552), (0.960, 0.000, 0.555)],
    [(1.290, 0.000, 1.852), (1.290, 0.167, 1.817), (1.300, 0.328, 1.641), (1.342, 0.412, 1.175), (1.367, 0.422, 0.840),
     (1.221, 0.370, 0.604), (1.048, 0.209, 0.544), (0.978, 0.000, 0.548)],
    # the rear edge of the gill cover, with its blunt point
    [(1.660, 0.000, 2.065), (1.660, 0.192, 2.022), (1.700, 0.366, 1.810), (2.030, 0.484, 1.270), (1.950, 0.500, 0.900),
     (1.700, 0.432, 0.575), (1.360, 0.240, 0.462), (1.180, 0.000, 0.492)],
]
STEP = (0.0, 0.0, 0.006, 0.050, 0.058, 0.050, 0.028, 0.0)  # how far the gill cover stands out from the shoulder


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
    # the flesh of the tail thins out to nothing on the fin and ends there in a rounded edge
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.04
    end[:, 2] += (0.10, 0.22, 0.36, 0.45, 0.45, 0.36, 0.22, 0.10)
    return [
        *head,
        shoulder,
        section([2.25, 2.25, 2.27, 2.38, 2.38, 2.25, 2.06, 1.95], BODY_SHAPE),
        section(2.92, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.08, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.94, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 10, 12, 14
EYE = dict(d=0.645, y=1.278, radius=0.116)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (418, 2), "pectoral": (418, 102), "pelvic": (341, 2), "dorsal_1": (2, 180), "anal": (146, 180), "jaw": (244, 178),
          "dorsal_2": (330, 170), "maxilla": (4, 150), "eye": (4, 4), "mouth": (480, 200), "gills": (480, 210), "lip": (480, 220)}
LIP_LENGTH = 24  # of the strip on which the colour of the lip passes into that of the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES, FRONT_SPINES = 12, 10  # of the dorsal fin; those that stand on the front part of the body


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin in two parts, which share a spine: twelve strong spines, then the higher rounded soft part.
    bases = np.linspace(2.00, 3.90, SPINES)
    lengths = [0.24, 0.42, 0.57, 0.63, 0.63, 0.60, 0.56, 0.52, 0.48, 0.45, 0.43, 0.46]
    angles = np.radians(np.linspace(20, 47, SPINES))
    spines = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    tips = along_contour([(4.36, 2.36), (4.56, 2.44), (4.80, 2.43), (5.02, 2.31), (5.16, 2.10), (5.19, 1.86), (5.12, 1.64), (5.00, 1.50)], 13)
    soft = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(3.99, 4.80, 13), tips)]
    # three spines, the second the strongest, and nine soft rays
    bases = np.concatenate([[3.94, 4.01, 4.09], np.linspace(4.16, 4.70, 9)])
    tips = np.concatenate([[(4.08, 0.165), (4.30, 0.010), (4.44, 0.010)], along_contour([(4.60, -0.075), (4.80, -0.080), (4.98, 0.020), (5.09, 0.190), (5.10, 0.380), (5.00, 0.530)], 9)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: a rounded fan.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.012, 0.17), (LENGTH - 0.055, 0.34), (LENGTH - 0.130, 0.48), (LENGTH - 0.245, 0.580), (LENGTH - 0.390, 0.620), (LENGTH - 0.540, 0.585)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((5.27, AXIS + 0.30 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.62, 0.32), (0.79, 0.30), (0.92, 0.20), (0.98, 0.05), (0.95, -0.11), (0.86, -0.25), (0.71, -0.34), (0.54, -0.37), (0.40, -0.32)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.110, -0.110, 13), tips)]
    tips = along_contour([(0.64, 0.165), (0.78, 0.145), (0.86, 0.045), (0.83, -0.08), (0.72, -0.19), (0.55, -0.24), (0.41, -0.21)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.060, -0.060, 6), tips)]
    return {
        "dorsal_1": Fin(spines[:FRONT_SPINES], [0, 1, 3, 6, 9], embed=0.08),
        "dorsal_2": Fin(spines[FRONT_SPINES - 1:] + soft, [0, 3, 6, 9, 12, 15], embed=0.08),
        "anal": Fin(anal[::-1], [0, 3, 6, 8, 10, 11], embed=0.08),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.06),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.455, 0.850, z(2.02)])
PECTORAL_ALONG = unit([0.42, -0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.200, 0.335, z(2.10)])
PELVIC_ALONG = unit([0.30, -0.34, 0.89])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 0.95, 0]), PELVIC_ALONG))

# The lower jaw: a trough that projects far beyond the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(0.200, 0.000, 0.930), (0.070, 0.000, 1.040), (0.000, 0.000, 0.990), (0.030, 0.000, 0.905), (0.120, 0.000, 0.835)],
    [(0.230, 0.000, 0.895), (0.140, 0.112, 1.005), (0.080, 0.130, 0.940), (0.115, 0.104, 0.845), (0.170, 0.000, 0.805)],
    [(0.480, 0.000, 0.790), (0.400, 0.232, 0.895), (0.385, 0.262, 0.820), (0.410, 0.200, 0.742), (0.440, 0.000, 0.708)],
    [(0.780, 0.000, 0.690), (0.740, 0.315, 0.770), (0.730, 0.338, 0.712), (0.740, 0.258, 0.645), (0.760, 0.000, 0.614)],
    [(1.120, 0.000, 0.650), (1.150, 0.352, 0.668), (1.190, 0.374, 0.624), (1.080, 0.236, 0.574), (1.005, 0.000, 0.566)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.715, z(0.930)])
GAPE = 34  # degrees of a wide strike

# The maxilla, the broad plate that ends behind the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.250, 1.035), (0.262, 0.935), 0.006), ((0.530, 0.960), (0.520, 0.812), 0.020), ((0.790, 0.890), (0.750, 0.692), 0.026), ((0.930, 0.810), (0.875, 0.655), 0.022)]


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
    body = model.bone("body", "root", (0, 1.15, z(2.3)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.00), z(2.00)))
    model.bone("dorsal_fin_2", "rear", (0, top(3.55), z(3.55)))
    model.bone("anal_fin", "rear", (0, bot(3.94), z(3.94)))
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
                a, b, c, e = [centre + 1.06 * (p - centre) + (-0.040 * side, 0.030, -0.030) for p in points]
                for corners in ((a, b, c), (a, c, e)):
                    mesh.add(corners, patch("mouth", 3), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.04 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(0, POINTS - 1) if index < FIRST_CAUDAL else range(1, POINTS - 2)):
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
    # The skin of the throat runs on inside the jaw, so that nothing gapes behind the chin when the jaw drops.
    throat = [(loft.rings[THROAT][k], loft.flat[THROAT][k] + corner) for k in (LIP, LIP + 1, LIP + 2)]
    ahead = [np.array(p) for p in ((0.315, 0.622, z(0.980)), (0.170, 0.600, z(0.860)), (0.000, 0.602, z(0.820)))]
    for (a, uv_a), (b, uv_b), front_a, front_b in zip(throat, throat[1:], ahead, ahead[1:]):
        for side in (1, -1):
            body.add([p * (side, 1, 1) for p in (a, b, front_b, front_a)], [uv_a + (3, -2), uv_b + (3, -2), uv_b + (9, -2), uv_a + (9, -2)], outward=(0, -1, 0), island="skin", mirrored=True)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.255, 0.835, z(0.560)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.225, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.312, 0.690, z(0.860)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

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
    sunk = lambda p: (p[0] - (0.034, 0, 0), p[1], p[2])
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
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0150)
    # From afar, too, the lower jaw projects beyond the snout: two faces on each side.
    for side in (1, -1):
        for corners, outward in ((((0, 1), (2, 1), (2, 4), (1, 4)), (side, -0.5, -0.5)), (((2, 1), (4, 1), (4, 4), (2, 4)), (side, -0.5, 0))):
            model.far["body"].add([chin.rings[i][k] * (side, 1, 1) for i, k in corners], [chin.flat[i][k] + chin_corner for i, k in corners], outward=outward, island="jaw", mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.06, 0.16, 0.28, 0.42, 0.55, 0.68, 0.80, 0.91, 1.00],
                 [(72, 65, 36), (90, 82, 44), (124, 114, 62), (172, 158, 90), (204, 189, 114), (218, 205, 136), (230, 220, 164), (242, 234, 192), (252, 247, 220), (255, 250, 228)])
HEAD_TO_THROAT = ([0.00, 0.12, 0.28, 0.44, 0.58, 0.72, 0.86, 1.00],
                  [(76, 70, 38), (98, 91, 47), (134, 123, 64), (180, 165, 92), (210, 194, 122), (232, 218, 168), (248, 238, 206), (254, 246, 224)])
BLOTCH = (62, 42, 26)
BLOTCH_DIM = (112, 88, 46)
FIN_GROUND = (206, 188, 104)

# The dark blotches of the trunk: length `d`, share `t` of the way from back to belly, half length, half
# height along the skin, strength. A row on the back, larger ones on the flank, tighter near the tail.
BLOTCHES = [
    (3.36, 0.050, 0.170, 0.140, 0.86), (3.80, 0.060, 0.150, 0.150, 0.88), (4.20, 0.060, 0.130, 0.110, 0.86), (4.98, 0.080, 0.110, 0.090, 0.80),
    (2.14, 0.235, 0.120, 0.150, 0.46), (3.30, 0.330, 0.085, 0.130, 0.42), (3.72, 0.375, 0.165, 0.250, 0.86), (4.06, 0.250, 0.085, 0.100, 0.60),
    (4.46, 0.245, 0.150, 0.170, 0.90), (4.18, 0.500, 0.110, 0.130, 0.66), (3.42, 0.630, 0.120, 0.090, 0.36), (4.02, 0.700, 0.150, 0.100, 0.48),
    (4.52, 0.590, 0.110, 0.095, 0.66), (4.78, 0.420, 0.095, 0.105, 0.84), (4.82, 0.720, 0.090, 0.070, 0.54), (5.06, 0.560, 0.075, 0.070, 0.62),
]


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def fray(d, s, seed):
    """Noise around 0 that makes the outline of a mark ragged; `s` runs along the skin across the fish."""
    return 0.62 * (noise(d * 8, s * 6.5, seed) - 0.5) + 0.42 * (noise(d * 17, s * 14, seed + 1) - 0.5)


def bar(d, t, arc):
    """Strength 0..1 of the one broad bar below the middle of the spiny dorsal fin: widest on the back, a
    little further behind and loosening on its way down the flank."""
    middle = np.interp(t, [0.0, 0.3, 0.66], [2.78, 2.82, 2.93])
    half = np.interp(t, [0.0, 0.25, 0.45, 0.60, 0.70], [0.225, 0.195, 0.165, 0.120, 0.050])
    return step(1.12, 0.86, np.abs(d - middle) / half + 0.75 * fray(d, arc, 40)) * step(0.72, 0.62, t + 0.10 * fray(d, arc, 42)) * np.interp(t, [0.35, 0.68], [1.0, 0.66])


def blotches(d, t, girth):
    """Strength 0..1 of the dark blotches, each with its own ragged outline."""
    best = np.zeros(np.shape(d))
    arc = t * girth
    ragged = 0.85 * fray(d, arc, 50)
    for at, share, long, tall, strength in BLOTCHES:
        size = np.hypot((d - at) / long, (arc - share * girth) / tall) + ragged
        best = np.maximum(best, strength * step(1.16, 0.88, size))
    return best


def freckles(d, t, arc):
    """Small upright flecks between the blotches, few in front and many towards the tail."""
    wide, tall, best = 0.125, 0.170, np.zeros(np.shape(d))
    ix, iy = np.floor(d / wide), np.floor(arc / tall)
    ragged = 1.5 * fray(d, arc, 57)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            a, b, big, chance = (paintkit.cell_random(cx, cy, 160 + i) for i in range(4))
            mx, my = (cx + 0.2 + 0.6 * a) * wide, (cy + 0.2 + 0.6 * b) * tall
            likely = np.interp(mx, [1.7, 2.6, 3.4, 4.4, 5.3], [0.12, 0.22, 0.42, 0.60, 0.55])
            size = 0.024 + 0.026 * big
            best = np.maximum(best, (chance < likely) * step(1.25, 0.80, np.hypot((d - mx + 0.15 * (arc - my)) / size, (arc - my) / ((1.3 + 1.5 * a) * size)) + ragged) * (0.35 + 0.65 * big))
    return best * step(0.80, 0.62, t)


EYE_STRIPE = [(0.150, 1.090), (0.330, 1.150), (0.645, 1.285), (0.900, 1.420), (1.200, 1.600), (1.560, 1.835), (1.830, 2.030), (2.020, 2.170)]


def eye_stripe(d, y):
    """Strength 0..1 of the stripe that runs from the snout through the eye up to the front of the dorsal fin."""
    away, share = paintkit.polyline_distance(d, y, EYE_STRIPE)
    half = np.interp(share, [0.0, 0.2, 0.42, 0.7, 1.0], [0.030, 0.040, 0.058, 0.080, 0.100])
    rough = 0.55 * (noise(d * 10, y * 10, 61) - 0.5) + 0.45 * (noise(d * 21, y * 21, 62) - 0.5)
    return step(1.14, 0.84, away / half + 0.75 * rough)


def tail_root(d, y):
    """Colour where the body runs out into the tail fin, with two dark blotches one above the other. The skin
    of the stalk and the fin both take it from here, so that nothing shows where one ends on the other."""
    reach = 0.310 + 0.17 * np.clip(d - JOINTS[2], 0, None)
    colour = ramp(np.clip(0.5 - (y - AXIS) / (2 * reach), 0, 1) * 0.86, *BACK_TO_BELLY)
    colour = mix(colour, FIN_GROUND, step(5.16, 5.72, d))
    rough = 0.6 * (noise(d * 13, y * 13, 44) - 0.5)
    for at, height, strength in ((5.44, AXIS + 0.140, 0.86), (5.42, AXIS - 0.130, 0.80)):
        colour = mix(colour, (88, 52, 32), strength * step(1.14, 0.86, np.hypot((d - at) / 0.115, (y - height) / 0.095) + rough))
    return colour


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    # Ground: dark olive back, golden flank, whitish belly.
    colour = ramp(np.clip(t + 0.06 * (noise(d * 2.0, t * 5, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    gold = step(0.38, 0.72, noise(d * 2.2, t * 6, 9)) * step(0.10, 0.24, t) * step(0.72, 0.52, t)
    colour = mix(colour, (218, 188, 84), 0.26 * gold)
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.74, 0.86, 1.0], [0.86, 0.93, 1.0, 1.06, 1.05, 1.02, 0.97, 0.99, 1.0])[..., None]
    colour *= np.interp(k, [4.0, 5.0, 5.7], [1.0, 0.94, 1.0])[..., None]  # the edge of the belly gets less light

    # The marks. Dusky clouds hang between the blotches of the upper flank.
    cloud = step(0.52, 0.70, noise(d * 3.4, arc * 3.2, 53)) * step(0.62, 0.40, t) * step(1.9, 2.4, d)
    colour = mix(colour, BLOTCH_DIM, 0.34 * cloud)
    dark = np.maximum(blotches(d, t, girth), 0.62 * freckles(d, t, arc))
    dark = np.maximum(dark, 0.92 * bar(d, t, arc))
    dark = np.maximum(dark, 0.88 * eye_stripe(d, y) * (d < 2.2))
    speckle = paintkit.cell_random(xs // 2, ys // 2, 31)
    colour = mix(colour, BLOTCH, np.clip(dark * (0.95 + 0.10 * speckle), 0, 1))

    # The scales are too small to be seen one by one: only a fine grain, stronger where the skin is dark.
    grain = 0.6 * paintkit.cell_random(xs // 2 + (ys // 2) % 2, ys // 2, 5) + 0.4 * paintkit.cell_random(xs, ys, 6)
    colour *= (1 + step(0.97, 0.80, t) * 0.11 * (grain - 0.5))[..., None]
    # lateral line, arched like the back
    line_at = np.interp(d, [1.9, 2.6, 3.4, 4.2, 4.9, 5.4], [0.255, 0.235, 0.250, 0.310, 0.420, 0.480])
    colour = mix(colour, (216, 200, 122), 0.24 * (np.abs(t - line_at) * girth < 0.010) * (xs % 4 < 3) * (d > 1.95) * (1 - 0.7 * dark))

    # A dark line where fins stand on the body.
    colour *= (1 - 0.26 * (arc < 0.03) * (d > 1.98) * (d < 4.82) - 0.14 * ((girth - arc) < 0.03) * (d > 3.92) * (d < 4.72))[..., None]
    # the tail runs out into the fin
    colour = mix(colour, tail_root(d, y), step(5.00, 5.24, d))
    # Shadow under the gill cover, pale skin where the pectoral fin grows.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (232, 206, 148), 0.6 * step(1.0, 0.5, np.hypot((d - 2.04) / 0.11, (y - 0.850) / 0.17)))
    colour *= (1 - 0.42 * step(0.26, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(THROAT + 0.6, GILL_RING - 0.1, ring) * step(2.35, 1.7, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Olive crown, golden cheek and gill cover, whitish jaws and throat, and the stripe through the eye."""
    bx, by = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[by, bx], values[by, bx], values)
    bd, bh, bt = block(d), block(y), block(t)
    # colour by height above the lower edge of the head, so that the snout is not painted by its own short girth
    low = np.interp(d, [0.14, 0.5, 0.95, 1.4, 2.0], [0.82, 0.70, 0.54, 0.43, 0.30])
    high = np.interp(d, [0.14, 0.34, 0.47, 0.84, 1.27, 1.66, 2.0], [1.12, 1.25, 1.33, 1.545, 1.84, 2.065, 2.18])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    fall = fall + 0.07 * (noise(d * 4.5, y * 5, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), *HEAD_TO_THROAT)
    head *= (1 + 0.09 * (noise(bd * 12, bh * 12 + block(x) * 8, 12) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    head = mix(head, BLOTCH_DIM, 0.30 * step(0.56, 0.68, noise(bd * 6, bt * 8, 14)) * step(0.50, 0.25, fall))

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - THROAT
    side = step(1.9, 2.4, k)
    cheek = (ring < THROAT) * side
    plate = (ring > THROAT + 1) * side
    head = mix(head, (226, 196, 104), 0.30 * cheek * step(0.36, 0.08, np.hypot(d - 1.06, (y - 1.05) * 0.8)))
    head *= (1 + 0.07 * cheek * step(0.30, 0.05, np.hypot(d - 1.06, (y - 1.00) * 0.8)))[..., None]
    sheen = step(0.42, 0.70, noise(bd * 7, bh * 8, 15))
    head = mix(head, (222, 194, 92), 0.40 * plate * sheen * step(0.72, 0.90, y) * step(1.75, 1.55, y))
    head = mix(head, (150, 146, 82), 0.24 * plate * (1 - sheen) * step(0.95, 1.10, y) * step(1.75, 1.60, y))

    # The dark patch at the edge of the gill cover, with the lower, longer one of its two flat spines.
    rough = 0.6 * (noise(d * 15, y * 13, 18) - 0.5)
    head = mix(head, BLOTCH, 0.66 * plate * step(1.20, 0.75, np.hypot((d - 1.880 + 0.45 * (y - 1.38)) / 0.070, (y - 1.390) / 0.150) + 0.8 * rough))
    head = mix(head, (226, 204, 128), 0.55 * plate * line(d, y, [(1.84, 1.235), (2.01, 1.225)], 0.008) * step(1.80, 1.94, d))

    head = mix(head, (244, 230, 178), 0.42 * step(2.75, 3.5, k) * step(-0.13, -0.07, behind_edge) * (behind_edge < -0.03) * step(5.5, 4.9, k))
    head *= (1 - 0.34 * step(2.75, 3.6, k) * (behind_edge >= -0.03) * (behind_edge < 1.08) * step(5.7, 5.0, k))[..., None]
    # seam between the two bones of the gill cover, pale skin along its rear edge, folds at the throat
    head *= (1 - 0.18 * plate * line(d, y, [(1.38, 0.800), (1.64, 0.790), (1.90, 0.850)], 0.006))[..., None]
    head = mix(head, (248, 238, 210), 0.60 * step(GILL_RING - 0.11, GILL_RING - 0.05, ring) * step(2.8, 3.2, k) * step(6.9, 6.2, k))
    head *= (1 - 0.10 * step(4.9, 5.3, k) * (ring > THROAT + 1) * step(0.09, 0.04, np.abs(ring - (GILL_RING - 0.45))))[..., None]

    # The stripe through the eye, and the eye's narrow dark ring. Two nostrils before it.
    head = mix(head, BLOTCH, 0.90 * eye_stripe(d, y))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.34 * step(1.34, 1.12, socket) * (k > 1.6))[..., None]
    for at in ((0.425, 1.235), (0.355, 1.190)):
        head = mix(head, (30, 24, 16), 0.9 * (np.hypot(d - at[0], y - at[1]) < 0.015))

    # The upper lip, and the shadow above the maxilla that sets the plate off.
    jaw = ring < THROAT
    head = mix(head, (188, 168, 104), 0.60 * jaw * (k > 4) * step(3.6, 2.2, ring))
    head *= (1 - 0.35 * jaw * (k > 4.55) * step(3.4, 2.6, ring))[..., None]
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(0.895, 0.640)])
    head *= (1 - 0.42 * step(0.046, 0.012, away) * step(0.0, 0.22, share) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs):
    """Dark olive tip, pale lip, whitish chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    # the lip shows below the shadow of the cleft; a groove parts it from the chin
    colour = ramp(k, [1.0, 1.22, 1.45, 1.95, 2.12, 2.32, 2.6, 3.2, 4.0], [(84, 62, 42), (126, 106, 66), (208, 190, 134), (232, 216, 166), (206, 188, 142), (170, 150, 104), (232, 218, 176), (250, 240, 206), (255, 247, 220)])
    colour = mix(colour, (104, 88, 46), 0.78 * step(0.36, 0.05, d + 0.08 * (noise(d * 9 + x * 6, k * 3, 6) - 0.5)) * step(5.4, 2.6, k))
    # the two bones of the jaw, with the soft skin of the throat between them
    seam = np.interp(d, [0.10, 0.30, 0.60, 1.00], [0.025, 0.065, 0.120, 0.150])
    colour *= (1 - 0.18 * step(0.022, 0.008, np.abs(x - seam)) * (k > 2.6) * step(0.10, 0.24, d))[..., None]
    colour *= (1 + 0.08 * (noise(d * 12, k * 4 + x * 6, 7) - 0.5))[..., None]
    return colour


def paint_maxilla(attrs):
    """The plate: pale golden olive, brightest along its middle, with a seam and a dark edge below."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.10, 0.22, 0.45, 0.74, 0.84], [(136, 118, 70), (214, 194, 134), (240, 224, 172), (222, 204, 148), (160, 138, 92)])
    colour *= (1 - 0.13 * (np.abs(v - 0.36) < 0.07) * (d > 0.48) * (d < 0.84))[..., None]
    colour = mix(colour, (128, 112, 60), 0.55 * step(0.56, 0.27, d))
    return colour * (1 + 0.06 * (noise(d * 12, y * 12, 51) - 0.5))[..., None]


def paint_eye(attrs):
    """Reddish golden iris, a bright ring round the pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(222, 158, 76), (196, 118, 56), (146, 82, 44)])
    colour = np.where((radius < 0.62)[..., None], (250, 212, 120), colour)
    colour = np.where((radius < 0.52)[..., None], (14, 14, 20), colour)
    colour = np.where((radius > 0.88)[..., None], (54, 36, 24), colour)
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


def spotted(m, rows, columns, seed, first=0.16, size=0.36):
    """Strength 0..1 of rows of round dark spots across the rays of a fin, every second row shifted."""
    across = m.position * columns
    along = (m.along - first) / (1.0 - first) * rows
    best = np.zeros(m.along.shape)
    for offset in (-1, 0, 1):
        row = np.floor(along) + offset
        shift = 0.5 * (row % 2)
        column = np.floor(across + shift)
        a, b, big = (paintkit.cell_random(column, row, seed + i) for i in range(3))
        at_x, at_y = column + 0.5 - shift + 0.42 * (a - 0.5), row + 0.5 + 0.44 * (b - 0.5)
        reach = size * (0.68 + 0.62 * big)
        best = np.maximum(best, step(1.18, 0.82, np.hypot(1.16 * (across - at_x), 0.74 * (along - at_y)) / reach) * (row >= 0) * (row < rows))
    return best


def paint_spines(m, p, q, fin):
    """Strong pale spines; the dusky membrane between them is cut in deeply behind each."""
    # the map knows no place beyond the first and the last spine, whose outer halves lie there
    ends = [paintkit.segment_distance(p, q, *fin.rays[i]) for i in (0, -1)]
    beyond = np.where(ends[0][0] < ends[1][0], ends[0][1], ends[1][1])
    along = np.where(m.inside, m.along, np.where(beyond < 1, beyond, 2.0))
    colour = ramp(along, [0.0, 0.45, 1.0], [(134, 118, 70), (116, 100, 68), (92, 78, 60)])
    colour *= (1 + 0.14 * (noise(p * 9, q * 9, 61) - 0.5) - 0.26 * step(0.16, 0.0, along))[..., None]
    colour = mix(colour, BLOTCH, 0.50 * step(0.54, 0.66, noise(p * 6, q * 6, 63)) * step(0.85, 0.6, along))
    spines = (m.ray < np.interp(along, [0.0, 1.0], [0.022, 0.011])) & (along <= 1.0)
    colour = np.where(spines[..., None], ramp(along, [0.0, 0.7, 1.0], [(188, 170, 104), (224, 208, 150), (242, 232, 190)]), colour)
    limit = np.interp(m.across, [0.0, 0.16, 0.50, 1.0], [0.92, 0.74, 0.60, 0.68])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, seed, stops, ray, strength=0.42, branch=0.5, depth=0.03):
    """A soft-rayed fin: a membrane shaded from base to edge under rays of another tone."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], stops)
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.20 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, strength, branch)
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


YELLOWISH = [(186, 166, 84), (208, 190, 108), (210, 194, 122), (170, 152, 98)]
SPOT = (58, 42, 32)


def paint_dorsal_2(m, p, q, fin):
    """The last spines, as the front part has them, then the soft part with its rows of spots."""
    share = SPINES - FRONT_SPINES
    front = m.position * (len(fin.rays) - 1) < share
    spiny, spiny_alpha = paint_spines(m, p, q, fin)
    soft, soft_alpha = paint_soft(m, 81, YELLOWISH, (150, 132, 74), 0.40)
    soft = mix(soft, SPOT, 0.88 * spotted(m, 5, 9, 200, size=0.31) * np.interp(m.position, [0.86, 0.97], [1.0, 0.45]) * (m.position * (len(fin.rays) - 1) > share + 0.4))
    # the membrane behind the last spine rises to the first soft ray
    last = np.clip(m.position * (len(fin.rays) - 1) - share, 0, 1)
    spine = (paintkit.segment_distance(p, q, *fin.rays[share])[0] < 0.013) & (m.along <= 1.0)
    soft = np.where(spine[..., None], (224, 208, 150), soft)
    soft_alpha &= m.along <= np.interp(last, [0.0, 0.12, 0.45, 1.0], [0.94, 0.86, 0.84, 1.0])
    # the first ray is the last spine of the front part, which draws it
    spiny_alpha &= paintkit.segment_distance(p, q, *fin.rays[0])[0] > 0.014
    # the map of the fin has a hole at the root of the last spine, where two rays lie nearly parallel
    away, up = paintkit.segment_distance(p, q, *fin.rays[share])
    root = ~m.inside & (away < 0.10) & (up < 0.6)
    soft[root] = (150, 132, 74)
    outline = within(p, q, fin)
    return np.where(front[..., None] & ~root[..., None], spiny, soft), np.where(front & ~root, spiny_alpha, ((soft_alpha | root) & outline) | spine)


def paint_anal(m, p, q, fin):
    colour, alpha = paint_soft(m, 84, [(214, 196, 124), (212, 194, 118), (204, 186, 118), (160, 142, 94)], (150, 132, 78), 0.40)
    colour = mix(colour, SPOT, 0.84 * spotted(m, 4, 7, 220, size=0.31) * step(0.80, 0.70, m.position))
    # the three spines stand last in the strip, because it runs from the tail forwards
    for index in (-1, -2, -3):
        spine = paintkit.segment_distance(p, q, *fin.rays[index])[0] < (0.018 if index == -2 else 0.014)
        colour = np.where(spine[..., None], (238, 226, 180), colour)
    return colour, alpha & within(p, q, fin)


def paint_tail_fin(m, p, q, fin):
    """The tail fin, whose first part still wears the colours of the body."""
    colour, alpha = paint_soft(m, 87, YELLOWISH, (150, 132, 74), 0.40)
    colour = mix(colour, SPOT, 0.88 * spotted(m, 6, 10, 240, first=0.24, size=0.31))
    return mix(1.04 * tail_root(p, q), colour, step(5.50, 5.66, p + 0.06 * (noise(p * 9, q * 16, 88) - 0.5))), alpha & within(p, q, fin)


def paint_pectoral(m, p, q, fin):
    """Pale amber fan without spots; a darker mark at its root."""
    colour, alpha = paint_soft(m, 90, [(214, 180, 112), (220, 196, 126), (214, 192, 126), (192, 170, 110)], (160, 134, 78), 0.46, 0.6)
    return mix(colour, (150, 104, 56), 0.45 * step(0.20, 0.04, m.along)), alpha & within(p, q, fin)


def paint_pelvic(m, p, q, fin):
    colour, alpha = paint_soft(m, 93, [(240, 226, 186), (224, 206, 156), (198, 178, 124), (160, 140, 96)], (162, 142, 94), 0.45, 0.45)
    spine = paintkit.segment_distance(p, q, *fin.rays[0])[0] < 0.016
    return np.where(spine[..., None], (242, 232, 194), colour), alpha & within(p, q, fin)


FIN_PAINTERS = {"dorsal_1": paint_spines, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "caudal": paint_tail_fin, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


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
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [(132, 114, 66), (196, 150, 132)])
    alpha[py:py + PATCH, px:px + LIP_LENGTH] = True
    # Wide, because the long faces of the far version cut across the dips in the outline, but not up to
    # the fins, whose faces would show it beside their own outline.
    painted = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 6)
    fin_area = paintkit.coverage([face for face in faces if face.island in parts], WIDTH, HEIGHT) > 0
    alpha &= painted | ~paintkit.grow(fin_area, 2)
    # what was carried over the edge of the picture comes back on the other side
    alpha[-6:], alpha[:, -6:] = painted[-6:], painted[:, -6:]
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hanging in wait, nearly still: the pectorals scull slowly in turn, soft fins and tail edge ripple, it breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.3, 0), ("rear", 0.9, 50), ("tail", 1.7, 100), ("caudal_fin", 3.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 2, l + 80), s * (-6 + 13 * animkit.sine(phase, 2, l)), s * 8 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 2, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 1.3 calm beats a second. The front stays stiff, the wave grows behind the middle.
    swim = animkit.Clip(0.76, 16)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 5.5, 55), ("tail", 9.0, 110), ("caudal_fin", 12.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (13 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (7, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.88, 1))
    swim.hold("dorsal_fin_2", "scale", (1, 0.92, 1))
    swim.hold("dorsal_fin_2", "rotation", (-2, 0, 0))
    clips["swim"] = swim

    # Fleeing or striking, explosive: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -4.2, 0), ("rear", 12.0, 55), ("tail", 17.0, 110), ("caudal_fin", 20.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 23, 0))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 6))
    # the fins follow the slope of the back: scaled alone they would lift off behind, so they also turn down
    dart.hold("dorsal_fin_1", "scale", (1, 0.38, 1))
    dart.hold("dorsal_fin_1", "rotation", (-3.5, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.58, 1))
    dart.hold("dorsal_fin_2", "rotation", (-10, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.63 + 0.34 * max(0.0, -curl(phase)), 0))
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
