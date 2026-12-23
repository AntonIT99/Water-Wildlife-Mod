"""Golden perch (Macquaria ambigua): model, texture and animations.

    python tools/species/golden_perch.py            writes the three asset files
    python tools/species/golden_perch.py --layout   writes a texture that shows the layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on a scientific plate drawn
from the side and checked on photographs of fresh fish: head 23 % of the total length, greatest depth
35 %, tail stalk 11 %, spiny dorsal fin from 32 to 53 %, soft one to 68 %, anal fin from 56 to 68 %.
The hollow over the eye and the hump behind it are what the species is known by. Females grow larger; no other difference is known to us.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "golden_perch"
WIDTH, HEIGHT = 512, 256
DENSITY = 60        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 110
LENGTH = 7.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.42, 2.395, 0.560, 0.480),
    (1.80, 2.600, 0.435, 0.512),
    (2.10, 2.675, 0.352, 0.530),
    (2.42, 2.705, 0.288, 0.538),
    (3.10, 2.690, 0.212, 0.520),
    (3.50, 2.630, 0.200, 0.488),
    (3.85, 2.545, 0.215, 0.446),
    (4.50, 2.330, 0.410, 0.345),
    (5.15, 1.990, 0.795, 0.238),
    (5.65, 1.815, 0.955, 0.158),
    (6.15, 1.785, 0.985, 0.040),
])
JOINTS = (3.85, 5.15, 6.15)         # body | rear | tail | caudal fin
AXIS = 1.385                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. A tall oval, flattened at the sides.
BODY_SHAPE = [(0.36, 0.026), (0.71, 0.125), (0.94, 0.310), (1.00, 0.530), (0.87, 0.775), (0.56, 0.955)]
TAIL_SHAPE = [(0.42, 0.045), (0.76, 0.165), (0.95, 0.335), (1.00, 0.530), (0.82, 0.750), (0.52, 0.918)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper jaw on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.170, 0.000, 1.395), (0.130, 0.000, 1.372), (0.095, 0.000, 1.340), (0.070, 0.000, 1.300), (0.065, 0.000, 1.265),
     (0.080, 0.000, 1.225), (0.150, 0.000, 1.225), (0.190, 0.000, 1.235)],
    [(0.230, 0.000, 1.430), (0.225, 0.085, 1.418), (0.210, 0.145, 1.375), (0.175, 0.180, 1.285), (0.155, 0.190, 1.225),
     (0.155, 0.180, 1.170), (0.200, 0.090, 1.200), (0.240, 0.000, 1.210)],
    [(0.370, 0.000, 1.505), (0.365, 0.110, 1.490), (0.360, 0.205, 1.430), (0.360, 0.268, 1.230), (0.360, 0.282, 1.120),
     (0.360, 0.270, 1.040), (0.380, 0.130, 1.100), (0.400, 0.000, 1.120)],
    [(0.740, 0.000, 1.710), (0.740, 0.135, 1.685), (0.740, 0.268, 1.575), (0.740, 0.368, 1.230), (0.740, 0.388, 1.000),
     (0.700, 0.352, 0.860), (0.700, 0.180, 0.920), (0.700, 0.000, 0.940)],
    # the edge of the preopercle, whose lower points are the throat behind the mouth; then the crease behind it,
    # which on the nape runs apart from it and gives the start of the hump a ring of its own
    [(0.930, 0.000, 1.862), (0.935, 0.150, 1.827), (0.990, 0.300, 1.685), (1.060, 0.420, 1.290), (1.100, 0.440, 1.000),
     (0.980, 0.382, 0.810), (0.880, 0.220, 0.752), (0.830, 0.000, 0.745)],
    [(1.150, 0.000, 2.130), (1.140, 0.166, 2.085), (1.080, 0.312, 1.780), (1.082, 0.403, 1.293), (1.122, 0.415, 1.000),
     (1.000, 0.362, 0.803), (0.900, 0.213, 0.745), (0.850, 0.000, 0.738)],
    # the rear edge of the gill cover, with its blunt point
    [(1.420, 0.000, 2.395), (1.420, 0.186, 2.340), (1.470, 0.368, 2.060), (1.680, 0.500, 1.350), (1.610, 0.512, 1.020),
     (1.380, 0.430, 0.735), (1.140, 0.250, 0.652), (0.990, 0.000, 0.690)],
]
STEP = (0.0, 0.0, 0.008, 0.050, 0.060, 0.052, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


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
    end[:, 2] += 0.36
    return [
        *head,
        shoulder,
        section([1.80, 1.80, 1.84, 2.00, 2.00, 1.86, 1.68, 1.54], BODY_SHAPE),
        section(2.42, BODY_SHAPE),
        section(3.10, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.50, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(5.65, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 11, 13, 15
EYE = dict(d=0.530, y=1.362, radius=0.112)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (428, 2), "pectoral": (428, 120), "pelvic": (428, 174), "jaw": (340, 200), "dorsal_1": (2, 200), "dorsal_2": (124, 192),
          "anal": (216, 198), "maxilla": (4, 150), "eye": (4, 4), "mouth": (450, 230), "gills": (436, 230), "lip": (436, 242)}
LIP_LENGTH = 24  # of the strip on which the colour of the lip passes into that of the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# The two threads in which the first soft ray of the pelvic fin ends: from the edge of the membrane to the tip.
THREADS = [((0.66, 0.150), (1.06, 0.190)), ((0.70, 0.105), (0.96, 0.115))]


def pelvic_rays(threads):
    """A strong spine and five soft rays; with `threads` the second and third reach to the ends of the threads."""
    soft = along_contour([(0.70, 0.140), (0.77, 0.050), (0.76, -0.060), (0.67, -0.165), (0.53, -0.225), (0.38, -0.215)], 6)
    tips = [(0.62, 0.225), *soft]
    if threads:
        tips[1], tips[2] = THREADS[0][1], (0.97, 0.060)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.070, -0.070, 7), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Ten strong spines, the fourth and fifth the longest, then the taller rounded soft part.
    bases = np.linspace(2.34, 3.84, 10)
    lengths = [0.22, 0.38, 0.53, 0.60, 0.60, 0.56, 0.50, 0.43, 0.38, 0.40]
    angles = np.radians(np.linspace(24, 50, 10))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    tips = along_contour([(4.14, 2.86), (4.30, 2.985), (4.54, 3.005), (4.80, 2.925), (5.02, 2.760), (5.15, 2.540), (5.17, 2.330), (5.06, 2.190)], 13)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(3.90, 4.90, 13), tips)]
    # three spines, nine soft rays
    bases = np.concatenate([[4.02, 4.09, 4.17], np.linspace(4.25, 4.90, 9)])
    tips = np.concatenate([[(4.13, 0.075), (4.32, -0.045), (4.50, -0.095)], along_contour([(4.66, -0.135), (4.86, -0.130), (5.06, -0.030), (5.20, 0.150), (5.24, 0.350), (5.17, 0.520)], 9)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: a broad fan with a gently rounded edge.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.012, 0.22), (LENGTH - 0.055, 0.44), (LENGTH - 0.130, 0.63), (LENGTH - 0.230, 0.755), (LENGTH - 0.350, 0.790), (LENGTH - 0.490, 0.740), (LENGTH - 0.62, 0.670)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((6.20, AXIS + 0.42 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.62, 0.31), (0.84, 0.30), (0.98, 0.22), (1.05, 0.08), (1.02, -0.08), (0.92, -0.22), (0.76, -0.325), (0.58, -0.36), (0.42, -0.30)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.115, -0.115, 13), tips)]
    return {
        # set deep, because the back is lower in the version seen from afar
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 6, 9], embed=0.17),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 8, 10, 12], embed=0.08),
        "anal": Fin(anal[::-1], [0, 2, 5, 8, 10, 11], embed=0.08),
        "caudal": Fin(caudal, [0, 2, 4, 8, 12, 14, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.06),
        "pelvic": Fin(pelvic_rays(True), [0, 1, 2, 4, 6], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.480, 0.985, z(1.86)])
PECTORAL_ALONG = unit([0.40, -0.08, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.190, 0.445, z(1.90)])
PELVIC_ALONG = unit([0.24, -0.58, 0.78])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 0.95, 0]), PELVIC_ALONG))

# The lower jaw: a trough that projects a little beyond the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(0.180, 0.000, 1.170), (0.050, 0.000, 1.252), (0.000, 0.000, 1.205), (0.035, 0.000, 1.120), (0.130, 0.000, 1.055)],
    [(0.200, 0.000, 1.130), (0.115, 0.130, 1.205), (0.065, 0.146, 1.140), (0.100, 0.120, 1.045), (0.170, 0.000, 1.000)],
    [(0.450, 0.000, 0.980), (0.380, 0.248, 1.058), (0.360, 0.272, 0.985), (0.385, 0.205, 0.900), (0.420, 0.000, 0.870)],
    [(0.960, 0.000, 0.800), (0.930, 0.352, 0.850), (0.920, 0.366, 0.828), (0.930, 0.245, 0.768), (0.880, 0.000, 0.750)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.860, z(0.800)])

# The maxilla, the plate beside the mouth that ends below the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.170, 1.270), (0.185, 1.180), 0.005), ((0.360, 1.165), (0.345, 1.020), 0.018), ((0.575, 1.050), (0.525, 0.905), 0.024)]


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
    model.bone("root", None, (0, 1.4, 0))
    body = model.bone("body", "root", (0, 1.4, z(2.6)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.34), z(2.34)))
    model.bone("dorsal_fin_2", "rear", (0, top(3.95), z(3.95)))
    model.bone("anal_fin", "rear", (0, bot(4.05), z(4.05)))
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
        if i < THROAT and k >= LIP and i < THROAT - 1:  # palate; behind it the skin of the throat closes in over the jaw
            # beside the corner of the mouth a sliver of it shows from below: that one has the colour of the lip
            part = "lip" if (i, k) == (THROAT - 2, LIP) else "mouth"
            mesh.add(points, [(LAYOUT["lip"][0] + 1.5 + j % 2, LAYOUT["lip"][1] + 1.5 + j) for j in range(4)] if part == "lip" else patch("mouth"), outward=(0, -1, -0.3), island=part)
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.04 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.84, 0.94, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(0, POINTS - 2)):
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
    last = len(MAXILLA) - 1
    ends = [rim(above[last], above[last - 1]), rim(below[last], below[last - 1])]
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(last)]
    edges = [([below[i], below[i + 1], sunk(below[i + 1]), sunk(below[i])], (0.2, -1, 0)) for i in range(last)]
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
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
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.016)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.08, 0.18, 0.30, 0.42, 0.54, 0.66, 0.78, 0.90, 1.00],
                 [(48, 43, 22), (64, 56, 26), (98, 84, 34), (168, 135, 54), (216, 172, 67), (240, 192, 77), (253, 206, 86), (255, 213, 94), (255, 217, 100), (255, 218, 104)])
HEAD_TO_THROAT = ([0.00, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 1.00],
                  [(56, 50, 27), (78, 69, 34), (116, 101, 46), (168, 139, 64), (212, 176, 82), (240, 200, 98), (254, 217, 118), (255, 224, 134)])
GOLD = (255, 222, 104)
DARK = (58, 50, 26)
FIN_ROOT = (92, 84, 46)
SCALE = (4.0, 4.0)  # texels: about 70 scales along the lateral line


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def clouds(d, t):
    """Strength 0..1 of the vague dark patches along the middle of the flank."""
    patch = 0.40 * noise(d * 2.0 + 1.1 * t, t * 6.0, 33) + 0.34 * noise(d * 5.0, t * 13.0, 32) + 0.26 * noise(d * 11.0, t * 26.0, 34)
    return step(0.44, 0.72, patch) * step(0.14, 0.28, t) * step(0.70, 0.52, t) * step(1.7, 2.3, d)


def tail_root(d, y):
    """Colour where the body runs out into the tail fin. The skin of the stalk and the fin both take it
    from here, so that nothing shows where one ends on the other."""
    reach = 0.40 + 0.38 * np.clip(d - JOINTS[2], 0, None)  # the fin spreads, and the colours of the body with it
    share = np.clip(0.5 - (y - AXIS) / (2 * reach), 0, 1)
    colour = ramp(0.90 * share, *BACK_TO_BELLY)
    return mix(colour, FIN_ROOT, step(5.95, 6.62, d + 0.18 * (noise(d * 7, y * 12, 8) - 0.5)))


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

    # Ground: olive bronze back, gold flank, bright yellow belly.
    colour = ramp(np.clip(t + 0.07 * (noise(d * 1.7, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # Metal: broad soft sheens of paler gold, and between them a greener bronze.
    sheen = noise(d * 1.9, t * 5.5, 9)
    flank = step(0.16, 0.32, t) * step(0.86, 0.66, t)
    colour = mix(colour, GOLD, 0.30 * step(0.50, 0.80, sheen) * flank)
    colour = mix(colour, (134, 128, 56), 0.26 * step(0.46, 0.20, sheen) * flank)
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.74, 0.86, 1.0], [0.88, 0.94, 1.0, 1.06, 1.05, 1.02, 0.98, 0.99, 1.0])[..., None]

    # The clouds follow half the texels, half the scales, which frays their edges without specks.
    cloud = 0.4 * clouds(d, t) + 0.6 * clouds(scale_wise(d), scale_wise(t))
    colour = mix(colour, DARK, 0.38 * cloud)

    # Each scale has a dark hind edge and a bright middle; the rows are finest seen on the upper flank.
    scaled = step(0.99, 0.84, t) * step(0.02, 0.08, t)
    rim = step(0.40, 0.78, np.hypot(cx - 0.26, (cy - 0.5) * 0.95))
    edge = np.interp(t, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], [0.20, 0.27, 0.25, 0.18, 0.10, 0.05])
    colour *= (1 + scaled * (0.07 - edge * rim + 0.07 * (chance - 0.5)))[..., None]
    glint = (chance > 0.86) * step(0.16, 0.30, t) * step(0.80, 0.62, t) * (1 - rim) * (1 - cloud)
    colour = mix(colour, (255, 230, 144), 0.19 * glint)
    # lateral line, arched like the back
    line_at = np.interp(d, [1.7, 2.6, 3.6, 4.6, 5.4, 6.2], [0.300, 0.290, 0.305, 0.360, 0.450, 0.490])
    colour *= (1 - 0.11 * (np.abs(t - line_at) * girth < 0.013) * (cx < 0.7) * (d > 1.75) * step(6.2, 6.0, d))[..., None]

    # A dark line where fins stand on the body.
    colour *= (1 - 0.28 * (arc < 0.03) * (d > 2.3) * (d < 4.95) - 0.16 * ((girth - arc) < 0.03) * (d > 4.0) * (d < 4.95))[..., None]
    # the tail runs out into the fin
    colour = mix(colour, tail_root(d, y), step(5.75, 6.12, d))
    # its last faces stand upright, unlike those before them: evens out the light where they begin
    even = np.interp(k, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], [1.30, 1.20, 1.08, 1.00, 0.92, 0.88, 0.76])
    colour *= (1 + (even - 1) * step(6.50, JOINTS[2], d) * (d > JOINTS[2]))[..., None]
    # Shadow under the gill cover, bare skin where the pectoral fin grows.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (150, 122, 54), 0.55 * step(1.0, 0.5, np.hypot((d - 1.86) / 0.11, (y - 0.985) / 0.17)))
    colour *= (1 - 0.42 * step(0.30, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(THROAT + 0.2, GILL_RING - 0.3, ring) * step(2.45, 1.7, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.014):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Olive crown, bronze cheek and gill cover with a silken shine, pale yellow jaws and throat."""
    bx, by = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[by, bx], values[by, bx], values)
    bd, bh = block(d), block(y)
    # colour by height above the lower edge of the head, so that the snout is not painted by its own short girth
    low = np.interp(d, [0.06, 0.4, 0.8, 1.2, 1.7], [0.98, 0.84, 0.74, 0.64, 0.52])
    high = np.interp(d, [0.06, 0.23, 0.37, 0.74, 0.95, 1.15, 1.42], [1.30, 1.43, 1.505, 1.710, 1.870, 2.12, 2.37])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    fall = fall + 0.08 * (noise(d * 3.6, y * 4, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), *HEAD_TO_THROAT)
    head *= (1 + 0.10 * (noise(bd * 11, bh * 11 + block(x) * 8, 12) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - THROAT
    side = step(1.9, 2.4, k)
    cheek = (ring < THROAT) * side
    plate = (ring > THROAT + 1) * side
    bulge = step(0.36, 0.05, np.hypot(d - 0.88, (y - 1.13) * 0.8))
    head = mix(head, (232, 204, 112), 0.24 * cheek * bulge)
    head *= (1 + 0.06 * cheek * bulge)[..., None]
    sheen = noise(bd * 6, bh * 7, 15)
    head = mix(head, (240, 210, 116), 0.34 * plate * step(0.45, 0.72, sheen) * step(0.80, 0.95, y) * step(1.85, 1.60, y))
    head = mix(head, (112, 104, 54), 0.28 * plate * step(0.48, 0.25, sheen) * step(0.95, 1.10, y))
    # small scales on cheek and gill cover
    row = np.floor(ys / 3.0)
    at = xs / 4.0 + 0.5 * (row % 2)
    rim = step(0.40, 0.75, np.hypot(at - np.floor(at) - 0.28, (ys / 3.0 - row - 0.5) * 0.9))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 + step(0.68, 0.80, d) * side * step(0.90, 0.78, fall) * (0.04 - 0.12 * rim))[..., None]

    # a dusky smear behind the eye, and the dark skin above the point of the gill cover
    fray = 0.6 * (noise(d * 12, y * 10, 18) - 0.5)
    head = mix(head, DARK, 0.34 * step(1.2, 0.4, paintkit.polyline_distance(d, y, [(0.66, 1.42), (1.02, 1.50)])[0] / 0.085 + fray) * (k > 1.5) * (socket > 1.2))
    head = mix(head, DARK, 0.50 * step(1.2, 0.5, np.hypot((d - 1.57) / 0.10, (y - 1.50) / 0.17) + fray) * plate)

    head = mix(head, (250, 226, 142), 0.44 * step(2.6, 3.3, k) * step(-0.17, -0.09, behind_edge) * (behind_edge < -0.03) * step(5.5, 4.9, k))
    head *= (1 - 0.38 * step(2.5, 3.2, k) * (behind_edge >= -0.03) * (behind_edge < 1.10) * step(5.7, 5.0, k))[..., None]
    # seam between the two bones of the gill cover, pale skin along its rear edge, folds at the throat
    head *= (1 - 0.12 * plate * line(d, y, [(1.14, 0.98), (1.38, 0.93), (1.56, 0.90)], 0.007))[..., None]
    head = mix(head, (250, 232, 164), 0.50 * step(GILL_RING - 0.12, GILL_RING - 0.05, ring) * step(2.9, 3.3, k) * step(6.9, 6.2, k))
    head *= (1 - 0.10 * step(4.9, 5.3, k) * (ring > THROAT + 1) * step(0.09, 0.04, np.abs(ring - (GILL_RING - 0.45))))[..., None]

    # The eye sits in a dark ring. Two nostrils before it.
    head *= (1 - 0.36 * step(1.42, 1.12, socket) * (k > 1.6))[..., None]
    for at in ((0.330, 1.405), (0.262, 1.372)):
        head = mix(head, (38, 33, 20), 0.9 * (np.hypot(d - at[0], y - at[1]) < 0.018))

    # The fleshy upper lip, and the shadow above the maxilla that sets the plate off.
    jaw = ring < THROAT
    head = mix(head, (226, 184, 116), 0.70 * jaw * (k > 3.9) * step(3.2, 2.0, ring))
    head *= (1 - 0.24 * jaw * (k > 3.6) * (k < 3.95) * step(2.4, 1.6, ring))[..., None]
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(0.545, 0.890)])
    head *= (1 - 0.30 * step(0.046, 0.012, away) * step(0.0, 0.22, share) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs):
    """Olive tip, fleshy lip, pale yellow chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    # the lip shows below the shadow of the cleft; a groove parts it from the chin
    colour = ramp(k, [1.0, 1.22, 1.45, 1.95, 2.12, 2.32, 2.6, 3.2, 4.0], [(84, 58, 36), (132, 104, 62), (222, 182, 116), (236, 200, 132), (206, 176, 112), (176, 152, 92), (232, 210, 142), (248, 232, 172), (254, 240, 186)])
    colour = mix(colour, (134, 118, 62), 0.50 * step(0.26, 0.02, d + 0.10 * (noise(d * 9 + x * 6, k * 3, 6) - 0.5)) * step(3.5, 2.0, k))
    # the two bones of the jaw, with the soft skin of the throat between them
    seam = np.interp(d, [0.10, 0.25, 0.45, 0.85], [0.030, 0.070, 0.115, 0.150])
    colour *= (1 - 0.18 * step(0.022, 0.008, np.abs(x - seam)) * (k > 2.6) * step(0.10, 0.22, d))[..., None]
    colour *= (1 + 0.08 * (noise(d * 12, k * 4 + x * 6, 7) - 0.5))[..., None]
    return colour


def paint_maxilla(attrs):
    """The plate: pale bronze, brightest along its middle, with a dark edge below."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.10, 0.24, 0.45, 0.78, 0.94], [(188, 158, 90), (230, 198, 116), (248, 218, 136), (232, 198, 118), (164, 132, 74)])
    return colour * (1 + 0.06 * (noise(d * 12, y * 12, 51) - 0.5))[..., None]


def paint_eye(attrs):
    """Whitish iris with a breath of yellow, dusky above, a gold ring round the pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.55, 0.85], [(250, 240, 200), (242, 230, 184), (206, 186, 126), (136, 118, 70)])
    colour = np.where((radius < 0.54)[..., None], (232, 186, 74), colour)
    colour = np.where((radius < 0.48)[..., None], (14, 14, 18), colour)
    colour = np.where((radius > 0.92)[..., None], (52, 46, 28), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.085)[..., None], (248, 248, 242), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0095):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, base, tips):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([base, tips[::-1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_spines(m, p, q, fin):
    """Strong pale spines; the smoky membrane is cut in deeply behind each of them, less so towards the soft part."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(118, 102, 50), (112, 104, 66), (84, 82, 62)])
    colour *= (1 + 0.14 * (noise(m.position * 30, m.along * 4, 61) - 0.5) - 0.26 * step(0.18, 0.0, m.along))[..., None]
    spines = (m.ray < np.interp(m.along, [0, 1], [0.017, 0.010])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(150, 130, 70), (186, 168, 104), (214, 200, 146)]), colour)
    limit = np.interp(m.across, [0.0, 0.15, 0.55, 0.85, 1.0], [0.94, 0.72, 0.55, 0.60, 0.70])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, seed, stops, ray, strength=0.42, branch=0.5, depth=0.015, edge=None):
    """A soft-rayed fin: a membrane shaded from base to edge under rays of another tone, with a thin pale edge if asked for."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], stops)
    colour *= (1 + 0.11 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.20 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, strength, branch)
    if edge is not None:
        colour = mix(colour, edge, 0.75 * (m.along > 0.945))
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_anal(m, *more, **options):
    """A soft-rayed fin whose last rays, which are its foremost, are three strong pale spines."""
    colour, alpha = paint_soft(m, *more, **options)
    spines = (m.ray < 0.013) & (m.along <= 1.0) & (m.position > 1 - 2.5 / (m.count - 1))
    return np.where(spines[..., None], (232, 196, 108), colour), alpha


def paint_tail_fin(m, p, q):
    """The tail fin, whose first fifth still wears the colours of the body."""
    colour, alpha = paint_soft(m, 87, [FIN_ROOT, (98, 94, 58), (80, 82, 62), (62, 66, 58)], (54, 52, 36), 0.50, edge=(134, 132, 104))
    return mix(tail_root(p, q), colour, step(6.44, 6.86, p + 0.12 * (noise(p * 8, q * 14, 88) - 0.5))), alpha


def paint_pelvic(p, q):
    """Yellow at the base, orange pink towards the edge; a pale spine, and two white threads."""
    m = paintkit.FinMap(p, q, pelvic_rays(False))
    colour, alpha = paint_soft(m, 93, [(238, 204, 96), (242, 188, 94), (244, 162, 86), (240, 146, 88)], (250, 216, 150), 0.55, 0.45)
    colour = mix(colour, (252, 226, 168), 0.8 * (m.cell == 0) * step(0.35, 0.20, m.across))
    thread = np.min([paintkit.segment_distance(p, q, a, b)[0] for a, b in THREADS], axis=0) < 0.0125
    return np.where(thread[..., None], (250, 224, 190), colour), alpha, thread


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, 81, [(128, 110, 52), (116, 110, 64), (98, 98, 70), (80, 82, 68)], (66, 62, 38), edge=(150, 146, 112)),
    "anal": lambda m, p, q, fin: paint_anal(m, 84, [(238, 202, 86), (206, 170, 78), (150, 132, 74), (104, 100, 70)], (124, 100, 48), edge=(168, 156, 112)),
    "caudal": lambda m, p, q, fin: paint_tail_fin(m, p, q),
    "pectoral": lambda m, p, q, fin: paint_soft(m, 90, [(214, 162, 60), (252, 200, 78), (255, 212, 92), (248, 210, 108)], (190, 142, 58), 0.34, 0.7),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 150, 128)), ("gills", (92, 48, 34))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["lip"]
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [(204, 166, 104), (206, 150, 128)])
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
    for name, fin in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        if name == "pelvic":
            fin_colour, fin_alpha, thread = paint_pelvic(p, q)
            tips = np.array([tip for _, tip in pelvic_rays(False)])
            fin_alpha = (fin_alpha & within(p, q, fin.inner, tips)) | thread
        else:
            fin_colour, fin_alpha = FIN_PAINTERS[name](paintkit.FinMap(p, q, fin.rays), p, q, fin)
            if name != "dorsal_1":
                fin_alpha &= within(p, q, fin.inner, fin.rays[:, 1])
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering beside its snag: the pectorals scull in turn, soft fins and tail ripple, it breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 2.6, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 3, l + 80), s * (-8 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 3.5 * animkit.sine(phase, 2, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3.5 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.6 body lengths a second. The deep front stays stiff, the wave grows behind the middle.
    swim = animkit.Clip(0.60, 14)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 5.0, 55), ("tail", 9.5, 110), ("caudal_fin", 12.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.80, 1))
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 55), ("tail", 16.0, 110), ("caudal_fin", 18.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 23, 0))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 10, sign * 5))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.32, 1))
    dart.hold("dorsal_fin_1", "rotation", (-4.5, 0, 0))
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
    flop.track("root", "position", lambda phase: (0, -0.86 + 0.34 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 10 * max(0.0, curl(phase))), 0))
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
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.3, 1.3, 0.09)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
