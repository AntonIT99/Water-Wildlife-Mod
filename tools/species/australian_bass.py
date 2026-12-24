"""Australian bass (Percalates novemaculeatus): model, texture and animations.

    python tools/species/australian_bass.py            writes the three asset files
    python tools/species/australian_bass.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the tip of the
lower jaw to the tips of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of a preserved
and of two fresh fish lying flat: head 28 % of the total length, greatest depth 31 %, tail stalk 11 %, spiny
dorsal fin from 32 to 52 %, soft one to 65 %, anal fin from 56 to 66 %, tail fin forked to 93 %.
The profile runs straight from the snout to the nape, without the hollow of the golden perch.
Females grow larger; the sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "australian_bass"
WIDTH, HEIGHT = 512, 256
DENSITY = 96        # texels per unit: a texel is about two thirds of a millimetre of fish
EYE_DENSITY = 140
LENGTH = 4.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.12, 1.552, 0.262, 0.335),
    (1.34, 1.632, 0.232, 0.355),
    (1.60, 1.682, 0.210, 0.365),
    (1.90, 1.690, 0.200, 0.362),
    (2.25, 1.660, 0.203, 0.342),
    (2.58, 1.585, 0.238, 0.308),
    (3.00, 1.405, 0.370, 0.240),
    (3.42, 1.225, 0.560, 0.165),
    (3.75, 1.160, 0.630, 0.116),
    (4.06, 1.155, 0.630, 0.036),
])
JOINTS = (2.58, 3.42, 4.06)         # body | rear | tail | caudal fin
AXIS = 0.893                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. An oval with a rather sharp back.
BODY_SHAPE = [(0.34, 0.030), (0.69, 0.130), (0.94, 0.300), (1.00, 0.520), (0.88, 0.755), (0.54, 0.945)]
SHOULDER_SHAPE = [(0.35, 0.030), (0.70, 0.150), (0.95, 0.375), (1.00, 0.580), (0.88, 0.775), (0.54, 0.945)]  # leads over from the gill cover
TAIL_SHAPE = [(0.42, 0.045), (0.76, 0.165), (0.95, 0.335), (1.00, 0.530), (0.82, 0.750), (0.52, 0.918)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper jaw on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.135, 0.000, 0.795), (0.105, 0.000, 0.775), (0.078, 0.000, 0.748), (0.055, 0.000, 0.715), (0.050, 0.000, 0.690),
     (0.060, 0.000, 0.655), (0.110, 0.000, 0.655), (0.140, 0.000, 0.660)],
    [(0.195, 0.000, 0.852), (0.190, 0.062, 0.843), (0.175, 0.108, 0.808), (0.150, 0.136, 0.745), (0.130, 0.143, 0.690),
     (0.130, 0.137, 0.638), (0.165, 0.070, 0.655), (0.195, 0.000, 0.660)],
    [(0.310, 0.000, 0.955), (0.305, 0.082, 0.944), (0.300, 0.152, 0.900), (0.300, 0.198, 0.735), (0.300, 0.208, 0.660),
     (0.300, 0.200, 0.590), (0.320, 0.100, 0.630), (0.335, 0.000, 0.640)],
    [(0.600, 0.000, 1.200), (0.600, 0.100, 1.180), (0.600, 0.198, 1.100), (0.600, 0.270, 0.768), (0.600, 0.284, 0.635),
     (0.570, 0.258, 0.510), (0.570, 0.130, 0.545), (0.570, 0.000, 0.560)],
    # the edge of the preopercle, whose lower points are the throat behind the mouth; then the crease behind it
    [(0.790, 0.000, 1.350), (0.795, 0.114, 1.324), (0.815, 0.226, 1.215), (0.860, 0.308, 0.830), (0.885, 0.321, 0.630),
     (0.800, 0.282, 0.465), (0.720, 0.165, 0.405), (0.680, 0.000, 0.395)],
    [(0.930, 0.000, 1.448), (0.925, 0.124, 1.418), (0.884, 0.234, 1.262), (0.882, 0.294, 0.832), (0.907, 0.303, 0.628),
     (0.818, 0.267, 0.460), (0.736, 0.160, 0.400), (0.696, 0.000, 0.390)],
    # the rear edge of the gill cover: the flat spine is its hindmost point, below it the edge runs forward to the throat
    [(1.120, 0.000, 1.552), (1.125, 0.128, 1.514), (1.155, 0.254, 1.345), (1.345, 0.350, 0.985), (1.270, 0.366, 0.680),
     (1.110, 0.312, 0.445), (0.950, 0.190, 0.330), (0.840, 0.000, 0.335)],
]
STEP = (0.0, 0.0, 0.007, 0.036, 0.044, 0.038, 0.022, 0.0)  # how far the gill cover stands out from the shoulder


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
    # the flesh of the tail thins out to nothing on the fin and spreads with it, in a blunt point as the scales do
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.16
    end[:, 2] += (0.12, 0.13, 0.17, 0.22, 0.22, 0.17, 0.13, 0.12)
    return [
        *head,
        shoulder,
        section([1.42, 1.42, 1.45, 1.58, 1.54, 1.44, 1.32, 1.22], SHOULDER_SHAPE),
        section(1.90, BODY_SHAPE),
        section(2.25, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.00, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.75, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 11, 13, 15
EYE = dict(d=0.448, y=0.880, radius=0.116)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (421, 2), "pectoral": (428, 142), "pelvic": (428, 190), "jaw": (300, 192), "dorsal_1": (2, 180), "dorsal_2": (126, 180),
          "anal": (222, 186), "maxilla": (4, 146), "eye": (4, 4), "mouth": (450, 240), "gills": (436, 240), "lip": (396, 240)}
LIP_LENGTH = 24  # of the strip on which the colour of the lip passes into that of the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Nine strong spines, the third to fifth the longest; the last ones are so short that a deep notch parts them from the soft fin.
    bases = np.linspace(1.56, 2.46, 9)
    lengths = [0.17, 0.38, 0.54, 0.56, 0.50, 0.41, 0.32, 0.25, 0.24]
    angles = np.radians(np.linspace(16, 48, 9))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # The soft part is angular: a steep front edge, a corner, and a hind edge that falls almost straight.
    tips = along_contour([(2.74, 1.90), (2.83, 2.000), (2.92, 1.980), (3.10, 1.820), (3.24, 1.640), (3.33, 1.470), (3.32, 1.385)], 11)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(2.50, 3.10, 11), tips)]
    # three spines, eight soft rays; angular too
    bases = np.concatenate([[2.69, 2.735, 2.785], np.linspace(2.84, 3.17, 8)])
    tips = np.concatenate([[(2.755, 0.135), (2.855, 0.030), (2.950, -0.020)], along_contour([(3.05, -0.090), (3.16, -0.130), (3.24, -0.060), (3.33, 0.130), (3.36, 0.290), (3.33, 0.380)], 8)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: moderately forked, the lobes with blunt corners.
    half = along_contour([(4.500, 0.0), (4.550, 0.16), (4.645, 0.34), (4.740, 0.50), (LENGTH, 0.595), (4.770, 0.650), (4.64, 0.620), (4.45, 0.510)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((4.08, AXIS + 0.265 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.44, 0.175), (0.58, 0.165), (0.66, 0.110), (0.675, 0.03), (0.64, -0.065), (0.56, -0.145), (0.45, -0.195), (0.34, -0.205), (0.25, -0.17)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.075, -0.075, 13), tips)]
    # a strong spine and five soft rays
    tips = [(0.47, 0.150), *along_contour([(0.70, 0.105), (0.735, 0.030), (0.68, -0.075), (0.57, -0.150), (0.43, -0.185), (0.30, -0.165)], 6)]
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.050, -0.050, 7), tips)]
    return {
        # set deep, because the back is lower in the version seen from afar
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 4, 8], pad=0.018, embed=0.11),
        "dorsal_2": Fin(dorsal_2, [0, 2, 4, 7, 10], pad=0.018, embed=0.055),
        "anal": Fin(anal[::-1], [0, 3, 6, 8, 10], pad=0.018, embed=0.055),
        "caudal": Fin(caudal, [0, 1, 3, 8, 13, 15, 16], pad=0.018, embed=0.07),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], pad=0.016, embed=0.04),
        "pelvic": Fin(pelvic, [0, 1, 3, 6], pad=0.016, embed=0.04),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.335, 0.690, z(1.42)])
PECTORAL_ALONG = unit([0.38, -0.03, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.130, 0.275, z(1.46)])
PELVIC_ALONG = unit([0.24, -0.50, 0.83])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 0.95, 0]), PELVIC_ALONG))

# The lower jaw: a trough that projects a little beyond the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(0.130, 0.000, 0.605), (0.030, 0.000, 0.672), (0.000, 0.000, 0.640), (0.022, 0.000, 0.585), (0.085, 0.000, 0.545)],
    [(0.145, 0.000, 0.580), (0.084, 0.095, 0.655), (0.048, 0.106, 0.608), (0.070, 0.088, 0.540), (0.115, 0.000, 0.512)],
    [(0.360, 0.000, 0.500), (0.312, 0.182, 0.600), (0.300, 0.202, 0.548), (0.315, 0.152, 0.480), (0.340, 0.000, 0.452)],
    [(0.785, 0.000, 0.425), (0.762, 0.258, 0.494), (0.752, 0.269, 0.478), (0.760, 0.180, 0.426), (0.720, 0.000, 0.398)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.500, z(0.640)])

# The maxilla, the plate beside the mouth that ends below the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.150, 0.712), (0.160, 0.648), 0.004), ((0.300, 0.662), (0.288, 0.570), 0.013), ((0.510, 0.612), (0.462, 0.486), 0.018)]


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
    model.bone("root", None, (0, 0.95, 0))
    body = model.bone("body", "root", (0, 0.95, z(1.75)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.56), z(1.56)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.58), z(2.58)))
    model.bone("anal_fin", "rear", (0, bot(2.72), z(2.72)))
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.13 if i == 0 else 0.0)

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
        reach = 0.03 + 0.42 * ring[:, 0].max()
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
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.10 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        # below the lip there is no skin to lie on: the plate hangs straight down from its edge
        skin_at = next(x for x in (wall(loft, d, y + 0.007 * i) for i in range(20)) if x > 0)
        return np.array([skin_at + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][0][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, 0.7 * out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    # Below and behind, where the plate stands free, it has a narrow rim. It shows texels a little inside the plate, so that it never meets those beyond its edge
    rim = lambda p, q: (p[0], p[1] + 0.12 * (q[1] - p[1]), p[2])
    sunk = lambda p: (p[0] - (0.04, 0, 0), p[1], p[2])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.007) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.034) for a in angles]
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
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.016)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.08, 0.18, 0.30, 0.42, 0.54, 0.66, 0.78, 0.90, 1.00],
                 [(46, 48, 30), (60, 62, 36), (88, 88, 48), (132, 124, 66), (172, 156, 84), (198, 180, 104), (222, 206, 134), (238, 226, 166), (248, 240, 192), (250, 244, 200)])
HEAD_TO_THROAT = ([0.00, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 1.00],
                  [(50, 52, 34), (66, 67, 40), (92, 90, 52), (138, 130, 76), (184, 172, 108), (212, 202, 146), (232, 226, 184), (242, 238, 208)])
GOLD = (236, 206, 118)
SILVER = (218, 222, 190)
DARK = (44, 44, 26)
FIN_ROOT = (104, 96, 52)
SCALE = (7.0, 4.0)  # texels: about 50 oblique rows of scales along the lateral line
SCALE_RADIUS = 4.6


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def tail_root(d, y):
    """Colour where the body runs out into the tail fin. The skin of the stalk and the fin both take it
    from here, so that nothing shows where one ends on the other."""
    reach = 0.27 + 0.45 * np.clip(d - JOINTS[2], 0, None)  # the fin spreads, and the colours of the body with it
    share = np.clip(0.5 - (y - AXIS) / (2 * reach), 0, 1)
    colour = ramp(0.10 + 0.66 * share, *BACK_TO_BELLY)
    # the scales end in a blunt point on the middle of the fin
    return mix(colour, FIN_ROOT, step(4.10, 4.30, d + 0.5 * np.abs(y - AXIS) + 0.08 * (noise(d * 14, y * 20, 8) - 0.5)))


def scales(xs, ys):
    """Which scale each texel shows. The scales are discs in rows shifted by half a scale, and each covers the front of
    the one behind it, so that a rounded hind edge is seen of all. Returns the distance from the middle of the
    scale, 1 at its edge, how far the texel lies behind that middle in texels, and a random number of the scale."""
    best = np.full(xs.shape, np.inf)
    distance, behind, chance = np.ones(xs.shape), np.zeros(xs.shape), np.zeros(xs.shape)
    for r in range(-1, 3):
        row = np.floor(ys / SCALE[1]) + r
        shift = 0.5 * (row % 2)
        for c in range(-2, 2):
            column = np.floor(xs / SCALE[0] - shift) + c
            x, y = (column + shift + 0.5) * SCALE[0], (row + 0.5) * SCALE[1]
            away = np.hypot(xs + 0.5 - x, ys + 0.5 - y) / SCALE_RADIUS
            front = (away <= 1) & (x < best)
            best = np.where(front, x, best)
            distance, behind = np.where(front, away, distance), np.where(front, xs + 0.5 - x, behind)
            chance = np.where(front, paintkit.cell_random(column, row, 5), chance)
    return distance, behind, chance


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    from_middle, behind_middle, chance = scales(xs, ys)

    # Ground: green bronze back, brassy flank, whitish belly.
    colour = ramp(np.clip(t + 0.06 * (noise(d * 2.6, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # Metal: broad soft sheens of gold and of cool silver, and between them a greener bronze.
    sheen, cool = noise(d * 2.7, t * 5.5, 9), noise(d * 2.1 + 7, t * 4.5, 19)
    flank = step(0.14, 0.32, t) * step(0.90, 0.68, t)
    colour = mix(colour, GOLD, 0.34 * step(0.50, 0.80, sheen) * flank)
    colour = mix(colour, SILVER, 0.20 * step(0.52, 0.85, cool) * flank)
    colour = mix(colour, (112, 112, 60), 0.24 * step(0.44, 0.18, sheen) * flank)
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.74, 0.86, 1.0], [0.90, 0.95, 1.0, 1.06, 1.07, 1.03, 0.99, 0.99, 1.0])[..., None]

    # Each scale is a small mirror: a bright middle, a dark hind edge and dark corners. Above the lateral line the
    # dark net is broad and the middles stand out as spots; towards the belly only a fine edge is left.
    scaled = step(0.97, 0.80, t) * step(0.015, 0.06, t)
    rim, middle = step(0.62, 0.92, from_middle), step(0.70, 0.35, from_middle)
    net = np.interp(t, [0.0, 0.15, 0.35, 0.55, 0.75, 0.95], [0.34, 0.44, 0.42, 0.32, 0.18, 0.06])
    colour *= (1 + scaled * (0.08 - net * rim + 0.12 * (chance - 0.5)))[..., None]
    shine = np.interp(t, [0.03, 0.15, 0.35, 0.55, 0.8], [0.16, 0.26, 0.34, 0.26, 0.08])
    colour = mix(colour, np.where((cool > 0.62)[..., None], (226, 230, 210), (248, 224, 142)), scaled * shine * middle * (0.45 + 0.75 * chance))
    # lateral line, arched like the back
    line_at = np.interp(d, [1.2, 1.7, 2.3, 3.0, 3.5, 4.1], [0.265, 0.265, 0.275, 0.340, 0.430, 0.490])
    colour *= (1 - 0.24 * (np.abs(t - line_at) * girth < 0.0105) * (behind_middle < 2.5) * (d > 1.2) * step(4.1, 4.0, d))[..., None]

    # A dark line where fins stand on the body.
    colour *= (1 - 0.28 * (arc < 0.02) * (d > 1.52) * (d < 3.14) - 0.16 * ((girth - arc) < 0.02) * (d > 2.65) * (d < 3.20))[..., None]
    # the tail runs out into the fin
    colour = mix(colour, tail_root(d, y), step(4.05, 4.17, d + 0.3 * np.abs(y - AXIS)))
    # its last faces stand upright, unlike those before them: evens out the light where they begin
    even = np.interp(k, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], [1.20, 1.14, 1.06, 1.00, 0.98, 0.98, 0.95])
    colour *= (1 + (even - 1) * step(4.24, JOINTS[2], d) * (d > JOINTS[2]))[..., None]
    # Shadow under the gill cover, bare skin where the pectoral fin grows.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (150, 132, 78), 0.60 * step(1.0, 0.5, np.hypot((d - 1.41) / 0.075, (y - 0.690) / 0.11)))
    colour *= (1 - 0.42 * step(0.34, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(THROAT + 0.2, GILL_RING - 0.3, ring) * step(2.45, 1.7, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Dark olive crown, brassy cheek and gill cover with a silver shine, whitish jaws and throat."""
    bx, by = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[by, bx], values[by, bx], values)
    bd, bh = block(d), block(y)
    # colour by height above the lower edge of the head, so that the snout is not painted by its own short girth
    low = np.interp(d, [0.05, 0.3, 0.6, 0.85, 1.3], [0.52, 0.47, 0.41, 0.34, 0.24])
    high = np.interp(d, [0.05, 0.195, 0.31, 0.60, 0.79, 0.93, 1.12], [0.72, 0.852, 0.955, 1.200, 1.350, 1.448, 1.552])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    fall = fall + 0.07 * (noise(d * 5.4, y * 6, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), *HEAD_TO_THROAT)
    head *= (1 + 0.09 * (noise(bd * 16, bh * 16 + block(x) * 12, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - THROAT
    side = step(1.9, 2.4, k)
    cheek = (ring < THROAT) * side
    plate = (ring > THROAT + 1) * side
    bulge = step(0.24, 0.04, np.hypot(d - 0.68, (y - 0.74) * 0.8))
    head = mix(head, (228, 208, 132), 0.40 * cheek * bulge)
    head *= (1 + 0.06 * cheek * bulge)[..., None]
    sheen, cool = noise(bd * 9, bh * 10, 15), noise(bd * 7 + 3, bh * 8, 16)
    metal = step(0.40, 0.52, y) * step(1.30, 1.10, y)
    head = mix(head, (240, 214, 130), 0.42 * (plate + 0.6 * cheek * (d > 0.58)) * step(0.45, 0.72, sheen) * metal)
    head = mix(head, SILVER, 0.36 * (plate + 0.7 * cheek * (d > 0.58)) * step(0.52, 0.76, cool) * metal)
    head = mix(head, (104, 102, 58), 0.26 * plate * step(0.46, 0.22, sheen) * step(0.60, 0.75, y))
    # small scales on cheek and gill cover
    row = np.floor(ys / 4.0)
    at = xs / 4.0 + 0.5 * (row % 2)
    rim = step(0.40, 0.72, np.hypot(at - np.floor(at) - 0.26, (ys + 0.5) / 4.0 - row - 0.5))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 + step(0.58, 0.66, d) * side * step(0.92, 0.80, fall) * (0.05 - 0.17 * rim))[..., None]

    # the dark skin above the flat spine of the gill cover
    fray = 0.5 * (noise(d * 18, y * 15, 18) - 0.5)
    head = mix(head, DARK, 0.62 * step(1.2, 0.5, np.hypot((d - 1.22) / 0.11, (y - 1.085) / 0.10) + fray) * plate)

    head = mix(head, (240, 226, 170), 0.26 * step(2.6, 3.3, k) * step(-0.24, -0.10, behind_edge) * (behind_edge < -0.03) * step(5.5, 4.9, k))
    head *= (1 - np.interp(behind_edge, [-0.03, 0.0, 0.45, 1.3], [0.0, 0.36, 0.24, 0.0]) * step(2.3, 3.0, k) * step(5.7, 5.0, k))[..., None]
    # seam between the two bones of the gill cover, pale skin along its rear edge, folds at the throat
    head *= (1 - 0.20 * plate * line(d, y, [(0.93, 0.70), (1.08, 0.64), (1.22, 0.60)], 0.006))[..., None]
    head = mix(head, (244, 236, 196), 0.55 * step(GILL_RING - 0.14, GILL_RING - 0.06, ring) * step(2.9, 3.3, k) * step(6.9, 6.2, k))
    head *= (1 - 0.12 * step(4.9, 5.3, k) * (ring > THROAT + 1) * step(0.09, 0.04, np.abs(ring - (GILL_RING - 0.45))))[..., None]

    # The eye sits in a dark ring. Two nostrils before it.
    head *= (1 - 0.34 * step(1.40, 1.12, socket) * (k > 1.6))[..., None]
    for at in ((0.262, 0.862), (0.215, 0.826)):
        head = mix(head, (34, 32, 20), 0.9 * (np.hypot(d - at[0], y - at[1]) < 0.0125))

    # The fleshy upper lip, and the shadow above the maxilla that sets the plate off.
    jaw = ring < THROAT
    head = mix(head, (206, 188, 142), 0.70 * jaw * (k > 3.9) * step(3.2, 2.0, ring))
    head *= (1 - 0.24 * jaw * (k > 3.6) * (k < 3.95) * step(2.4, 1.6, ring))[..., None]
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(0.478, 0.476)])
    head *= (1 - 0.32 * step(0.032, 0.008, away) * step(0.0, 0.22, share) * (k > 2.5))[..., None]
    # what the open mouth shows at its back
    head = mix(head, (150, 96, 84), step(THROAT - 0.15, THROAT - 0.45, ring) * jaw * step(5.05, 5.35, k))
    return head


def paint_jaw(attrs):
    """Olive tip, fleshy lip, whitish chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    # the lip shows below the shadow of the cleft; a groove parts it from the chin
    colour = ramp(k, [1.0, 1.22, 1.45, 1.95, 2.12, 2.32, 2.6, 3.2, 4.0], [(74, 58, 42), (118, 102, 72), (200, 182, 138), (216, 202, 160), (184, 172, 126), (160, 150, 106), (216, 208, 164), (238, 233, 200), (244, 240, 212)])
    colour = mix(colour, (112, 108, 66), 0.50 * step(0.17, 0.01, d + 0.07 * (noise(d * 14 + x * 9, k * 3, 6) - 0.5)) * step(3.5, 2.0, k))
    # behind the maxilla the lip runs out into the cheek
    colour = mix(colour, (98, 92, 62), 0.9 * step(0.33, 0.42, d) * step(2.9, 2.4, k))
    # the two bones of the jaw, with the soft skin of the throat between them
    seam = np.interp(d, [0.07, 0.18, 0.32, 0.65], [0.020, 0.048, 0.080, 0.110])
    colour *= (1 - 0.18 * step(0.016, 0.006, np.abs(x - seam)) * (k > 2.6) * step(0.07, 0.15, d))[..., None]
    colour *= (1 + 0.08 * (noise(d * 18, k * 4 + x * 9, 7) - 0.5))[..., None]
    return colour


def paint_maxilla(attrs):
    """The plate: pale bronze, brightest along its middle, with a dark edge below."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.10, 0.24, 0.45, 0.78, 0.94], [(152, 140, 92), (194, 180, 124), (218, 206, 152), (196, 182, 130), (132, 120, 80)])
    return colour * (1 + 0.06 * (noise(d * 18, y * 18, 51) - 0.5))[..., None]


def paint_eye(attrs):
    """A dark eye: large pupil in a ring of reddish gold, a brown iris that darkens to its edge, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.55, 0.85], [(108, 78, 46), (90, 64, 40), (66, 50, 34), (50, 40, 30)])
    colour = np.where((radius < 0.73)[..., None], (204, 128, 62), colour)
    colour = np.where((radius < 0.61)[..., None], (14, 14, 20), colour)
    colour = np.where((radius > 0.90)[..., None], (40, 34, 24), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.24)) < 0.095)[..., None], (240, 244, 244), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0062):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, base, tips):
    """Whether points lie inside the outline of a fin. The rays of a fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([base, tips[::-1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_spines(m, p, q, fin):
    """Strong pale spines; the smoky membrane is cut in deeply behind each of them."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(104, 98, 60), (92, 90, 64), (66, 66, 54)])
    colour *= (1 + 0.14 * (noise(m.position * 27, m.along * 4, 61) - 0.5) - 0.26 * step(0.18, 0.0, m.along))[..., None]
    spines = (m.ray < np.interp(m.along, [0, 1], [0.0115, 0.0070])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(138, 126, 78), (164, 152, 104), (192, 184, 142)]), colour)
    limit = np.interp(m.across, [0.0, 0.15, 0.55, 0.85, 1.0], [0.95, 0.78, 0.62, 0.62, 0.70])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, seed, stops, ray, strength=0.42, branch=0.5, depth=0.015, edge=None):
    """A soft-rayed fin: a membrane shaded from base to edge under rays of another tone, with a thin pale edge if asked for."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], stops)
    colour *= (1 + 0.11 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.20 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, strength, branch)
    if edge is not None:
        colour = mix(colour, edge, 0.75 * (m.along > 0.955))
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


PALE = (236, 232, 208)  # the narrow leading edge of the pelvic and anal fins


def paint_anal(m):
    """A dusky olive fin whose last rays, which are its foremost, are three pale spines."""
    colour, alpha = paint_soft(m, 84, [(176, 160, 92), (154, 142, 80), (128, 122, 74), (108, 106, 74)], (88, 82, 46), 0.46, edge=(176, 170, 134))
    front = m.position > 1 - 2.0 / (m.count - 1)
    colour = mix(colour, (190, 180, 134), 0.70 * front)
    spines = (m.ray < 0.0095) & (m.along <= 1.0) & (m.position > 1 - 2.5 / (m.count - 1))
    # the front edge of the soft part, from the third spine to the corner
    lead = (m.cell == m.count - 4) & (m.along > 0.60) & (m.across > 0.60)
    return np.where((spines | lead)[..., None], np.where(lead[..., None], PALE, (214, 204, 160)), colour), alpha


def paint_pelvic(m):
    """Dusky, with a narrow whitish spine and front edge."""
    colour, alpha = paint_soft(m, 93, [(204, 192, 140), (176, 164, 112), (144, 138, 98), (126, 122, 94)], (98, 92, 58), 0.46, 0.45, edge=(170, 166, 134))
    return mix(colour, PALE, 0.92 * (m.cell == 0)), alpha


def paint_tail_fin(m, p, q):
    """The tail fin, at whose root the colours of the body run out."""
    colour, alpha = paint_soft(m, 87, [FIN_ROOT, (104, 98, 56), (82, 82, 54), (62, 64, 50)], (58, 56, 34), 0.50, edge=(122, 118, 88))
    return mix(tail_root(p, q), colour, step(4.20, 4.42, p + 0.08 * (noise(p * 12, q * 20, 88) - 0.5))), alpha


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, 81, [(108, 100, 58), (98, 94, 58), (84, 84, 58), (70, 72, 56)], (60, 58, 36), edge=(134, 130, 100)),
    "anal": lambda m, p, q, fin: paint_anal(m),
    "caudal": lambda m, p, q, fin: paint_tail_fin(m, p, q),
    "pectoral": lambda m, p, q, fin: paint_soft(m, 90, [(184, 158, 84), (206, 184, 106), (212, 194, 122), (204, 190, 130)], (132, 114, 60), 0.42, 0.7),
    "pelvic": lambda m, p, q, fin: paint_pelvic(m),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (186, 136, 118)), ("gills", (92, 48, 34))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["lip"]
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [(196, 180, 136), (186, 136, 118)])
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
        fin_colour, fin_alpha = FIN_PAINTERS[name](paintkit.FinMap(p, q, fin.rays), p, q, fin)
        if name != "dorsal_1":
            fin_alpha &= within(p, q, fin.inner, fin.rays[:, 1])
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering beside a sunken log: the pectorals scull in turn, soft fins and tail ripple, it breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 2.6, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 3, l + 80), s * (-8 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 3.5 * animkit.sine(phase, 2, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3.5 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.7 body lengths a second. The front stays stiff, the wave grows behind the middle.
    swim = animkit.Clip(0.50, 12)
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
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 16, 0))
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
    flop.track("root", "position", lambda phase: (0, -0.585 + 0.24 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Snapping at prey: held by the game for the moment of the bite.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (30, 0, 0))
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
