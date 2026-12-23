"""Creole perch (Percichthys trucha): model, texture and animations.

    python tools/species/creole_perch.py            writes the three asset files
    python tools/species/creole_perch.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the
tips of the tail fin. Lengths below are `d`, units behind the snout; heights are `y` above the entity's
origin, with the belly at 0.2. Proportions are measured on photographs of fish seen from the side: head
27 % of the total length, greatest depth 24 to 25 %, tail stalk 9.5 % and long, spiny dorsal fin from
32 to 52 %, soft one to 66 %, anal fin from 55 to 66 %. No visible difference between the sexes is known to us.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "creole_perch"
WIDTH, HEIGHT = 512, 256
DENSITY = 76        # texels per unit: a texel is about 0.8 mm of fish
EYE_DENSITY = 110
LENGTH = 5.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.30, 1.508, 0.300, 0.385),
    (1.65, 1.558, 0.240, 0.408),
    (2.00, 1.572, 0.210, 0.412),
    (2.40, 1.556, 0.200, 0.400),
    (2.75, 1.520, 0.208, 0.376),
    (3.00, 1.478, 0.228, 0.350),
    (3.45, 1.352, 0.320, 0.282),
    (3.90, 1.185, 0.448, 0.205),
    (4.30, 1.065, 0.520, 0.138),
    (4.73, 1.052, 0.512, 0.040),
])
JOINTS = (3.00, 3.90, 4.73)         # body | rear | tail | caudal fin
AXIS = 0.782                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. An oval with a broad back, widest at half height.
BODY_SHAPE = [(0.40, 0.030), (0.75, 0.135), (0.96, 0.310), (1.00, 0.510), (0.88, 0.735), (0.55, 0.935)]
TAIL_SHAPE = [(0.44, 0.045), (0.78, 0.165), (0.96, 0.330), (1.00, 0.520), (0.86, 0.735), (0.55, 0.915)]
ROOT_SHAPE = [(0.20, 0.050), (0.52, 0.180), (0.88, 0.340), (1.00, 0.520), (0.74, 0.720), (0.28, 0.930)]  # sharp above and below, like the fin it runs into
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper jaw on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.100, 0.000, 0.992), (0.064, 0.000, 0.970), (0.034, 0.000, 0.940), (0.008, 0.000, 0.898), (0.000, 0.000, 0.860),
     (0.022, 0.000, 0.828), (0.090, 0.000, 0.826), (0.130, 0.000, 0.832)],
    [(0.170, 0.000, 1.034), (0.164, 0.066, 1.022), (0.146, 0.114, 0.984), (0.112, 0.142, 0.892), (0.100, 0.148, 0.842),
     (0.100, 0.140, 0.802), (0.140, 0.070, 0.822), (0.180, 0.000, 0.830)],
    [(0.320, 0.000, 1.124), (0.312, 0.088, 1.111), (0.300, 0.162, 1.064), (0.300, 0.213, 0.875), (0.300, 0.226, 0.790),
     (0.300, 0.216, 0.732), (0.320, 0.110, 0.772), (0.340, 0.000, 0.788)],
    [(0.740, 0.000, 1.320), (0.740, 0.110, 1.302), (0.740, 0.208, 1.232), (0.740, 0.286, 0.895), (0.740, 0.306, 0.715),
     (0.700, 0.282, 0.600), (0.700, 0.150, 0.630), (0.700, 0.000, 0.640)],
    # the edge of the preopercle, whose lower points are the throat behind the mouth; then the crease behind it
    [(0.900, 0.000, 1.385), (0.905, 0.123, 1.362), (0.950, 0.240, 1.262), (1.010, 0.328, 0.930), (1.040, 0.346, 0.735),
     (0.930, 0.306, 0.545), (0.830, 0.172, 0.455), (0.780, 0.000, 0.445)],
    [(1.060, 0.000, 1.440), (1.055, 0.134, 1.416), (1.035, 0.247, 1.300), (1.034, 0.309, 0.934), (1.064, 0.322, 0.735),
     (0.952, 0.287, 0.540), (0.850, 0.166, 0.450), (0.800, 0.000, 0.440)],
    # the rear edge of the gill cover, with its blunt point
    [(1.300, 0.000, 1.508), (1.300, 0.148, 1.478), (1.340, 0.288, 1.342), (1.520, 0.392, 0.985), (1.465, 0.400, 0.755),
     (1.270, 0.346, 0.500), (1.060, 0.206, 0.358), (0.920, 0.000, 0.385)],
]
STEP = (0.0, 0.0, 0.006, 0.040, 0.048, 0.042, 0.024, 0.0)  # how far the gill cover stands out from the shoulder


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
    end = section(JOINTS[2], ROOT_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.24
    end[:, 2] += 0.28
    return [
        *head,
        shoulder,
        section([1.66, 1.66, 1.70, 1.84, 1.84, 1.72, 1.56, 1.42], BODY_SHAPE),
        section(2.08, BODY_SHAPE),
        section(2.55, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.45, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.30, TAIL_SHAPE),
        section(JOINTS[2], ROOT_SHAPE),
        end,
    ]


THROAT, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 11, 13, 15
EYE = dict(d=0.555, y=1.036, radius=0.118)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (424, 2), "pectoral": (436, 106), "pelvic": (436, 152), "jaw": (330, 196), "dorsal_1": (2, 182), "dorsal_2": (110, 176),
          "anal": (208, 186), "maxilla": (4, 140), "eye": (4, 4), "mouth": (470, 236), "gills": (456, 236), "lip": (480, 236)}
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
    # Ten spines, the fourth the longest; behind them the fin is cut down almost to the back, then the soft part rises again.
    bases = np.linspace(1.80, 2.88, 10)
    lengths = [0.17, 0.31, 0.42, 0.455, 0.44, 0.40, 0.345, 0.28, 0.215, 0.16]
    angles = np.radians(np.linspace(26, 52, 10))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # one spine, eleven soft rays
    tips = along_contour([(3.17, 1.800), (3.29, 1.862), (3.43, 1.850), (3.60, 1.765), (3.76, 1.645), (3.88, 1.510), (3.90, 1.400), (3.83, 1.290)], 11)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(2.97, 3.68, 12), [(3.09, 1.735), *tips])]
    # three spines, nine soft rays
    bases = np.concatenate([[3.08, 3.13, 3.19], np.linspace(3.25, 3.70, 9)])
    tips = np.concatenate([[(3.16, 0.125), (3.31, 0.030), (3.45, -0.005)], along_contour([(3.55, -0.020), (3.69, -0.005), (3.82, 0.075), (3.90, 0.190), (3.91, 0.300), (3.85, 0.390)], 9)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: hardly forked, with rounded corners.
    end = LENGTH + 0.014  # the texels of the lobes end a little inside the outline
    half = along_contour([(end - 0.120, 0.0), (end - 0.100, 0.14), (end - 0.055, 0.28), (end - 0.010, 0.39), (end, 0.430), (end - 0.008, 0.470), (end - 0.040, 0.510), (end - 0.095, 0.538), (end - 0.170, 0.540), (end - 0.270, 0.510)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((4.77, AXIS + 0.285 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.46, 0.205), (0.60, 0.195), (0.69, 0.135), (0.72, 0.045), (0.70, -0.055), (0.63, -0.150), (0.52, -0.220), (0.40, -0.240), (0.30, -0.205)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.080, -0.080, 13), tips)]
    # a strong spine and five soft rays
    soft = along_contour([(0.60, 0.125), (0.62, 0.050), (0.58, -0.035), (0.50, -0.110), (0.40, -0.155), (0.29, -0.155)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.055, -0.055, 7), [(0.46, 0.160), *soft])]
    return {
        # set deep, because the back is lower in the version seen from afar
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 6, 9], embed=0.10),
        "dorsal_2": Fin(dorsal_2, [0, 1, 3, 6, 9, 11], embed=0.07),
        "anal": Fin(anal[::-1], [0, 2, 5, 8, 10, 11], embed=0.07),
        "caudal": Fin(caudal, [0, 2, 4, 8, 12, 14, 16], embed=0.08),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.05),
        "pelvic": Fin(pelvic, [0, 1, 2, 4, 6], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)

# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.372, 0.700, z(1.64)])
PECTORAL_ALONG = unit([0.40, -0.10, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.150, 0.315, z(1.62)])
PELVIC_ALONG = unit([0.24, -0.42, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 0.95, 0]), PELVIC_ALONG))

# The lower jaw: a trough that closes just behind the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(0.160, 0.000, 0.800), (0.062, 0.000, 0.836), (0.030, 0.000, 0.804), (0.058, 0.000, 0.750), (0.130, 0.000, 0.708)],
    [(0.180, 0.000, 0.775), (0.118, 0.104, 0.806), (0.088, 0.122, 0.764), (0.118, 0.098, 0.698), (0.165, 0.000, 0.668)],
    [(0.380, 0.000, 0.680), (0.330, 0.196, 0.758), (0.312, 0.204, 0.700), (0.332, 0.166, 0.604), (0.360, 0.000, 0.580)],
    [(0.760, 0.000, 0.560), (0.780, 0.250, 0.642), (0.800, 0.268, 0.578), (0.870, 0.200, 0.466), (0.860, 0.000, 0.441)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.590, z(0.640)])

# The maxilla, the plate beside the mouth that ends below the front of the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.110, 0.868), (0.122, 0.808), 0.004), ((0.265, 0.812), (0.250, 0.706), 0.014), ((0.490, 0.752), (0.448, 0.622), 0.018)]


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
    model.bone("root", None, (0, 0.85, 0))
    body = model.bone("body", "root", (0, 0.85, z(1.95)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.80), z(1.80)))
    model.bone("dorsal_fin_2", "rear", (0, top(3.00), z(3.00)))
    model.bone("anal_fin", "rear", (0, bot(3.10), z(3.10)))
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0.0)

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
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.12 if i == 0 else 0))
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
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.008)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.016)
    return model, parts

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.08, 0.18, 0.30, 0.42, 0.54, 0.66, 0.78, 0.90, 1.00],
                 [(78, 76, 52), (92, 90, 61), (138, 134, 92), (194, 186, 130), (224, 214, 156), (240, 229, 176), (248, 238, 194), (252, 244, 210), (254, 247, 218), (254, 248, 220)])
HEAD_TO_THROAT = ([0.00, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 1.00],
                  [(82, 79, 56), (104, 100, 69), (154, 146, 100), (202, 190, 136), (230, 217, 162), (244, 232, 186), (250, 242, 206), (253, 247, 218)])
SILVER = (246, 246, 226)
FLECK = (62, 58, 36)
FIN_ROOT = (176, 166, 112)
SCALE = (5.0, 4.0)  # texels: about 50 scales along the lateral line


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def saddles(d, t):
    """Strength 0..1 of the vague dusky clouds that hang down from the back."""
    sway = d + 0.10 * (noise(d * 3.0, t * 5.0, 31) - 0.5) + 0.10 * t
    bars = 0.5 + 0.5 * np.cos(2 * np.pi * (sway - 1.86) / 0.56)
    patch = 0.62 * bars + 0.38 * noise(d * 6.0, t * 11.0, 32)
    reach = 0.44 + 0.16 * noise(d * 1.8, 0.5, 34)
    return step(0.50, 0.82, patch) * step(0.02, 0.14, t) * step(reach, reach - 0.20, t)


def tail_root(d, y):
    """Colour where the body runs out into the tail fin. The skin of the stalk and the fin both take it
    from here, so that nothing shows where one ends on the other."""
    reach = 0.272 + 0.34 * np.clip(d - JOINTS[2], 0, None)  # the fin spreads, and the colours of the body with it
    share = np.clip(0.5 - (y - AXIS) / (2 * reach), 0, 1)
    colour = ramp(0.86 * share, *BACK_TO_BELLY)
    return mix(colour, FIN_ROOT, step(4.42, 5.10, d + 0.14 * (noise(d * 9, y * 15, 8) - 0.5)))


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
    cx, cy = along - column, (ys + 0.5) / SCALE[1] - row
    centre_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    centre_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    whole = mask[centre_y, centre_x]
    scale_wise = lambda values: np.where(whole, values[centre_y, centre_x], values)
    chance = paintkit.cell_random(column, row, 5)

    # Ground: olive grey back, silvery flank with a breath of yellow, pale belly.
    colour = ramp(np.clip(t + 0.07 * (noise(d * 2.2, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    sheen = noise(d * 2.4, t * 5.5, 9)
    flank = step(0.20, 0.36, t) * step(0.90, 0.70, t)
    colour = mix(colour, SILVER, 0.34 * step(0.50, 0.80, sheen) * flank)
    colour = mix(colour, (222, 196, 104), 0.32 * step(0.48, 0.20, sheen) * flank)
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.74, 0.86, 1.0], [0.88, 0.94, 1.0, 1.05, 1.05, 1.02, 0.98, 0.99, 1.0])[..., None]

    # The clouds follow half the texels, half the scales, which frays their edges without specks.
    cloud = 0.4 * saddles(d, t) + 0.6 * saddles(scale_wise(d), scale_wise(t))
    colour = mix(colour, (72, 72, 46), 0.22 * cloud)

    # Each scale has a dark hind edge and a bright middle; the rows are finest seen on the upper flank.
    scaled = step(0.97, 0.80, t) * step(0.02, 0.08, t)
    rim = step(0.40, 0.78, np.hypot(cx - 0.26, (cy - 0.5) * 0.95))
    edge = np.interp(t, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], [0.16, 0.20, 0.18, 0.13, 0.08, 0.04])
    colour *= (1 + scaled * (0.05 - edge * rim + 0.06 * (chance - 0.5)))[..., None]

    # The small dark flecks between the scales, which are what the fish is sprinkled with: of several shapes, dense on
    # the upper flank and lost towards the belly.
    flecked = np.interp(scale_wise(t), [0.04, 0.16, 0.34, 0.52, 0.66, 0.76, 0.84], [0.45, 0.66, 0.72, 0.60, 0.38, 0.13, 0.0])
    flecked = flecked + 0.75 * (noise(scale_wise(d) * 5.5, scale_wise(t) * 10, 41) - 0.5) + 0.20 * cloud
    # a core of two texels by two and a paler neighbour on a side that chance chooses, so that no two rows look alike
    shift, turn = np.floor(2 * paintkit.cell_random(column, row, 43)), np.floor(5 * paintkit.cell_random(column, row, 44))
    ix, iy = np.floor(cx * SCALE[0] + 0.01) - shift, np.floor(cy * SCALE[1])
    core = (ix >= 2) & (ix < 4) & (iy >= 1) & (iy < 3)
    core &= ~((turn == 4) & (ix == 2))
    beside = np.select([turn == 0, turn == 1, turn == 2, turn == 3], [(ix == 1) & (iy == 1), (ix == 3) & (iy == 0), (ix == 2) & (iy == 3), (ix == 1) & (iy == 2)], (ix == 2) & (iy == 2))
    shape = np.where(core, 1.0, 0.5 * beside) * (0.62 + 0.50 * paintkit.cell_random(column, row, 45))
    fleck = shape * (paintkit.cell_random(column, row, 42) < flecked) * step(1.35, 1.60, d) * whole
    colour = mix(colour, FLECK, fleck * np.interp(t, [0.0, 0.2, 0.45, 0.8], [0.34, 0.50, 0.52, 0.36]))

    # lateral line, a fine pale thread arched like the back, dark below
    line_at = np.interp(d, [1.4, 2.0, 2.8, 3.5, 4.1, 4.75], [0.330, 0.305, 0.315, 0.370, 0.450, 0.490])
    off = (t - line_at) * girth
    lined = (d > 1.42) * step(4.75, 4.6, d) * (cx < 0.8)
    colour = mix(colour, (244, 238, 196), 0.42 * lined * (np.abs(off) < 0.0075))
    colour *= (1 - 0.14 * lined * (np.abs(off - 0.0145) < 0.007))[..., None]

    # A dark line where fins stand on the body.
    colour *= (1 - 0.24 * (arc < 0.024) * (d > 1.76) * (d < 3.72) - 0.14 * ((girth - arc) < 0.024) * (d > 3.05) * (d < 3.74))[..., None]
    # the tail runs out into the fin
    colour = mix(colour, tail_root(d, y), step(4.30, 4.66, d))
    # and its last faces are painted as the fin whose sheet they pass into, rays and all
    fin = paint_tail_fin(paintkit.FinMap(d, y, fins()["caudal"].rays), d, y)[0]
    colour = np.where((d > JOINTS[2])[..., None], fin, colour)
    even = np.interp(k, [0.3, 1.0, 2.0, 3.5, 5.0, 6.0, 6.7], [0.86, 0.94, 0.98, 1.00, 1.04, 1.08, 1.14])
    colour *= (1 + (even - 1) * (d > JOINTS[2]))[..., None]
    # Shadow under the gill cover, bare yellowish skin where the pectoral fin grows, a smoky blotch above it.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (206, 184, 104), 0.60 * step(1.0, 0.5, np.hypot((d - 1.66) / 0.10, (y - 0.700) / 0.125)))
    fray = 0.7 * (noise(d * 16, y * 14, 19) - 0.5)
    colour = mix(colour, (58, 56, 40), 0.42 * step(1.1, 0.4, np.hypot((d - 1.57) / 0.12, (y - 0.985) / 0.13) + fray))
    colour *= (1 - 0.34 * step(0.30, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(THROAT + 0.2, GILL_RING - 0.3, ring) * step(2.45, 1.7, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Olive crown, pale cheek and gill cover with a silken shine and small spots, whitish jaws and throat."""
    bx, by = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[by, bx], values[by, bx], values)
    bd, bh = block(d), block(y)
    # colour by height above the lower edge of the head, so that the snout is not painted by its own short girth
    low = np.interp(d, [0.02, 0.3, 0.7, 1.0, 1.5], [0.70, 0.60, 0.50, 0.44, 0.36])
    high = np.interp(d, [0.02, 0.17, 0.32, 0.74, 0.90, 1.06, 1.30], [0.96, 1.034, 1.124, 1.320, 1.385, 1.440, 1.508])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    fall = fall + 0.08 * (noise(d * 4.6, y * 5, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), *HEAD_TO_THROAT)
    head *= (1 + 0.08 * (noise(bd * 14, bh * 14 + block(x) * 10, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # Relief: the cheek bulges and falls to the preopercle, which has a pale toothed rim and a dark crease behind it.
    behind_edge = ring - THROAT
    side = step(1.9, 2.4, k)
    cheek = (ring < THROAT) * side
    plate = (ring > THROAT + 1) * side
    bulge = step(0.27, 0.04, np.hypot(d - 0.80, (y - 0.80) * 0.85))
    head = mix(head, (240, 230, 176), 0.40 * cheek * bulge)
    head *= (1 + 0.05 * cheek * bulge)[..., None]
    sheen = noise(bd * 8, bh * 9, 15)
    head = mix(head, SILVER, 0.36 * plate * step(0.45, 0.72, sheen) * step(0.60, 0.70, y))
    head = mix(head, (176, 160, 92), 0.30 * plate * step(0.48, 0.25, sheen) * step(0.62, 0.74, y))
    # small scales on cheek and gill cover
    row = np.floor(ys / 3.0)
    at = xs / 4.0 + 0.5 * (row % 2)
    rim = step(0.40, 0.75, np.hypot(at - np.floor(at) - 0.28, (ys / 3.0 - row - 0.5) * 0.9))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 + step(0.60, 0.72, d) * side * step(0.90, 0.78, fall) * (0.03 - 0.09 * rim))[..., None]

    # small round spots, thick on the crown and fewer down the cheek and the gill cover
    column, line_ = np.floor(xs / 6 + 0.5 * (np.floor(ys / 5) % 2)), np.floor(ys / 5)
    in_x, in_y = np.floor(xs - (column - 0.5 * (line_ % 2)) * 6), ys - line_ * 5
    shift = np.floor(3 * paintkit.cell_random(column, line_, 71))
    spot = (in_x >= 1 + shift) * (in_x < 3 + shift) * (in_y >= 1) * (in_y < 3)
    often = np.interp(fall, [0.0, 0.25, 0.50, 0.66, 0.76], [0.55, 0.75, 0.62, 0.30, 0.0])
    head = mix(head, FLECK, 0.42 * spot * (paintkit.cell_random(column, line_, 72) < often) * (socket > 1.35) * (d > 0.20) * (ring < GILL_RING - 0.15) * (np.abs(behind_edge - 0.3) > 0.45))

    # a dusky smear from the eye to the nape, and the dark skin on the upper corner of the gill cover
    fray = 0.6 * (noise(d * 15, y * 13, 18) - 0.5)
    head = mix(head, (74, 70, 44), 0.30 * step(1.2, 0.4, paintkit.polyline_distance(d, y, [(0.68, 1.09), (0.98, 1.13)])[0] / 0.070 + fray) * (k > 1.5) * (socket > 1.2))
    head = mix(head, (60, 57, 40), 0.52 * step(1.2, 0.5, np.hypot((d - 1.40) / 0.11, (y - 1.070) / 0.11) + fray) * plate)

    rimmed = step(2.6, 3.3, k) * (behind_edge < -0.02) * step(5.5, 4.9, k)
    teeth = 0.75 + 0.25 * (ys % 3 < 1.5)
    head = mix(head, (252, 246, 212), 0.62 * rimmed * step(-0.16, -0.08, behind_edge) * teeth)
    head *= (1 - 0.32 * step(2.5, 3.2, k) * (behind_edge >= -0.02) * (behind_edge < 1.10) * step(5.7, 5.0, k))[..., None]
    # seam between the two bones of the gill cover, pale skin along its rear edge, folds at the throat
    head *= (1 - 0.13 * plate * line(d, y, [(1.09, 0.705), (1.28, 0.675), (1.42, 0.650)], 0.006))[..., None]
    head = mix(head, (252, 244, 206), 0.50 * step(GILL_RING - 0.13, GILL_RING - 0.05, ring) * step(2.9, 3.3, k) * step(6.9, 6.2, k))
    head *= (1 - 0.10 * step(4.9, 5.3, k) * (ring > THROAT + 1) * step(0.09, 0.04, np.abs(ring - (GILL_RING - 0.45))))[..., None]

    # The eye sits in a dark ring. Two nostrils before it.
    head *= (1 - 0.32 * step(1.40, 1.12, socket) * (k > 1.6))[..., None]
    for at in ((0.300, 1.030), (0.236, 0.996)):
        head = mix(head, (48, 44, 30), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.0135))

    # The fleshy upper lip, and the shadow above the maxilla that sets the plate off.
    jaw = ring < THROAT
    head = mix(head, (236, 216, 164), 0.70 * jaw * (k > 3.9) * step(3.2, 2.0, ring))
    head *= (1 - 0.22 * jaw * (k > 3.6) * (k < 3.95) * step(2.4, 1.6, ring))[..., None]
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(0.470, 0.610)])
    head *= (1 - 0.28 * step(0.036, 0.010, away) * step(0.0, 0.22, share) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs):
    """Dusky tip, fleshy lip, whitish chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    # the lip shows below the shadow of the cleft; a groove parts it from the chin
    colour = ramp(k, [1.0, 1.22, 1.45, 1.95, 2.12, 2.32, 2.6, 3.2, 4.0], [(92, 70, 48), (140, 118, 80), (228, 206, 156), (240, 222, 174), (212, 194, 146), (188, 172, 126), (236, 226, 186), (248, 242, 212), (252, 247, 224)])
    colour = mix(colour, (164, 152, 104), 0.45 * step(0.22, 0.02, d + 0.08 * (noise(d * 11 + x * 8, k * 3, 6) - 0.5)) * step(3.5, 2.0, k))
    # the two bones of the jaw, with the soft skin of the throat between them
    seam = np.interp(d, [0.08, 0.20, 0.36, 0.72], [0.024, 0.056, 0.092, 0.120])
    colour *= (1 - 0.16 * step(0.017, 0.006, np.abs(x - seam)) * (k > 2.6) * step(0.08, 0.18, d))[..., None]
    colour *= (1 + 0.07 * (noise(d * 15, k * 4 + x * 8, 7) - 0.5))[..., None]
    return colour


def paint_maxilla(attrs):
    """The plate: pale horn, brightest along its middle, with a dark edge below."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.10, 0.24, 0.45, 0.78, 0.94], [(196, 182, 128), (232, 220, 168), (248, 240, 196), (234, 218, 168), (172, 152, 106)])
    return colour * (1 + 0.06 * (noise(d * 15, y * 15, 51) - 0.5))[..., None]


def paint_eye(attrs):
    """Pale yellow iris, dusky above, a gold ring round the pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.55, 0.85], [(226, 212, 158), (218, 200, 138), (186, 168, 106), (128, 116, 74)])
    colour = np.where((radius < 0.62)[..., None], (234, 194, 88), colour)
    colour = np.where((radius < 0.53)[..., None], (16, 17, 22), colour)
    colour = np.where((radius > 0.92)[..., None], (60, 55, 36), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.085)[..., None], (248, 248, 242), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0075):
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


def paint_spines(m):
    """Strong pale spines; the grey membrane is cut in behind each of them."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(178, 170, 122), (170, 165, 130), (134, 132, 112)])
    colour *= (1 + 0.14 * (noise(m.position * 30, m.along * 4, 61) - 0.5) - 0.24 * step(0.18, 0.0, m.along))[..., None]
    spines = (m.ray < np.interp(m.along, [0, 1], [0.0135, 0.0080])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(180, 170, 116), (212, 202, 150), (232, 224, 184)]), colour)
    limit = np.interp(m.across, [0.0, 0.15, 0.55, 0.85, 1.0], [0.94, 0.80, 0.68, 0.70, 0.78])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, seed, stops, ray, strength=0.42, branch=0.5, depth=0.015, edge=None, spines=None):
    """A soft-rayed fin: a membrane shaded from base to edge under rays of another tone, with a thin pale edge
    if asked for. `spines` tells by the position of a texel where the rays are strong pale spines."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], stops)
    colour *= (1 + 0.11 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.18 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, strength, branch)
    if edge is not None:
        colour = mix(colour, edge, 0.70 * (m.along > 0.945))
    if spines is not None:
        colour = np.where(((m.ray < 0.0115) & (m.along <= 1.0) & spines(m.position * (m.count - 1)))[..., None], (236, 220, 158), colour)
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_tail_fin(m, p, q):
    """The tail fin, whose first fifth still wears the colours of the body."""
    colour, alpha = paint_soft(m, 87, [FIN_ROOT, (170, 162, 116), (146, 141, 110), (112, 111, 94)], (100, 95, 68), 0.50, 0.45, edge=(172, 167, 138))
    return mix(tail_root(p, q), colour, step(4.78, 5.22, p + 0.10 * (noise(p * 10, q * 18, 88) - 0.5))), alpha


FIN_PAINTERS = {
    "dorsal_1": lambda m, p, q: paint_spines(m),
    "dorsal_2": lambda m, p, q: paint_soft(m, 81, [(180, 171, 120), (178, 170, 126), (156, 151, 120), (130, 128, 108)], (112, 106, 76), edge=(192, 186, 152), spines=lambda i: i < 0.5),
    "anal": lambda m, p, q: paint_soft(m, 84, [(238, 226, 160), (222, 206, 132), (186, 174, 114), (146, 139, 102)], (150, 134, 80), edge=(204, 194, 150), spines=lambda i: i > 8.5),
    "caudal": paint_tail_fin,
    "pectoral": lambda m, p, q: paint_soft(m, 90, [(236, 218, 146), (230, 214, 152), (210, 198, 146), (180, 172, 134)], (150, 138, 92), 0.42, 0.6),
    "pelvic": lambda m, p, q: paint_soft(m, 93, [(242, 230, 172), (238, 222, 150), (226, 206, 132), (198, 182, 124)], (178, 158, 98), 0.42, 0.45, spines=lambda i: i < 0.5),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (222, 180, 160)), ("gills", (104, 60, 46))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["lip"]
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [(222, 200, 150), (222, 180, 160)])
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
        fin_colour, fin_alpha = FIN_PAINTERS[name](paintkit.FinMap(p, q, fin.rays), p, q)
        if name != "dorsal_1":
            fin_alpha &= within(p, q, fin.inner, fin.rays[:, 1])
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering just above the bottom: the pectorals scull in turn, soft fins and tail ripple, it breathes.
    idle = animkit.Clip(2.8, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.5, 50), ("tail", 2.8, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 3, l + 80), s * (-8 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 3.5 * animkit.sine(phase, 2, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3.5 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising calmly at 0.7 body lengths a second, a little less than two beats in it.
    swim = animkit.Clip(0.54, 14)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.4, 55), ("tail", 9.5, 110), ("caudal_fin", 12.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.75, 1))
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 10.5, 55), ("tail", 16.0, 110), ("caudal_fin", 18.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 23, 0))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 10, sign * 5))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.32, 1))
    dart.hold("dorsal_fin_1", "rotation", (-2.5, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    dart.hold("dorsal_fin_2", "rotation", (-3, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.3, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.44 + 0.27 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (26, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.0, 1.0, 0.06)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
