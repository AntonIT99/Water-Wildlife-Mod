"""Copper rockfish (Sebastes caurinus): model, texture and animations.

    python tools/species/copper_rockfish.py            writes the three asset files
    python tools/species/copper_rockfish.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on photographs taken from the
side, one of a landed fish and two of living ones, which differ a little: head 30 % of the total length,
greatest depth 29 %, tail stalk 9 %, dorsal fin from 24 to 76 %, anal fin from 60 to 76 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "copper_rockfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 73        # texels per unit: a texel is about 0.85 mm of fish
EYE_DENSITY = 104
LENGTH = 5.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.30, 1.745, 0.215, 0.440),
    (1.60, 1.835, 0.200, 0.450),
    (1.90, 1.855, 0.200, 0.445),
    (2.30, 1.830, 0.200, 0.425),
    (2.80, 1.740, 0.225, 0.370),
    (3.25, 1.605, 0.295, 0.300),
    (3.75, 1.410, 0.450, 0.215),
    (4.20, 1.225, 0.610, 0.145),
    (4.45, 1.150, 0.660, 0.112),
    (4.66, 1.145, 0.655, 0.082),
    (5.10, 1.145, 0.655, 0.082),
])
JOINTS = (3.25, 4.20, 4.66)         # body | rear | tail | caudal fin
AXIS = 0.900                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.032), (0.76, 0.130), (0.96, 0.300), (1.00, 0.51), (0.86, 0.720), (0.51, 0.930)]
TAIL_SHAPE = [(0.44, 0.045), (0.78, 0.155), (0.96, 0.320), (1.00, 0.51), (0.88, 0.715), (0.54, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the point after it is the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides. On rings 0 to 3 the upper jaw has a crease (4), a rolled lip (5) and the lip's lower edge
# (6). Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.220, 0.000, 0.900), (0.180, 0.000, 0.870), (0.150, 0.000, 0.835), (0.135, 0.000, 0.805), (0.140, 0.000, 0.775),
     (0.060, 0.000, 0.735), (0.080, 0.000, 0.655), (0.170, 0.000, 0.690)],
    [(0.290, 0.000, 0.975), (0.285, 0.085, 0.962), (0.270, 0.140, 0.925), (0.250, 0.175, 0.865), (0.245, 0.190, 0.780),
     (0.175, 0.228, 0.705), (0.200, 0.212, 0.605), (0.280, 0.000, 0.660)],
    [(0.410, 0.000, 1.080), (0.410, 0.100, 1.072), (0.400, 0.190, 1.035), (0.395, 0.265, 0.820), (0.420, 0.300, 0.680),
     (0.405, 0.342, 0.600), (0.420, 0.318, 0.505), (0.420, 0.000, 0.590)],
    [(0.800, 0.000, 1.410), (0.800, 0.140, 1.392), (0.800, 0.275, 1.300), (0.790, 0.372, 0.850), (0.790, 0.398, 0.620),
     (0.790, 0.402, 0.500), (0.765, 0.375, 0.405), (0.780, 0.000, 0.490)],
    # behind the corner of the mouth: the last points are the throat
    [(1.020, 0.000, 1.572), (1.020, 0.155, 1.550), (1.010, 0.320, 1.430), (0.980, 0.415, 0.930), (1.010, 0.435, 0.660),
     (0.980, 0.412, 0.450), (0.900, 0.285, 0.300), (0.850, 0.000, 0.262)],
    # edge of the preopercle, then the crease behind it
    [(1.250, 0.000, 1.705), (1.250, 0.170, 1.680), (1.220, 0.355, 1.540), (1.200, 0.438, 1.050), (1.300, 0.468, 0.740),
     (1.320, 0.446, 0.490), (1.210, 0.310, 0.275), (1.100, 0.000, 0.228)],
    [(1.290, 0.000, 1.725), (1.290, 0.173, 1.700), (1.260, 0.360, 1.555), (1.235, 0.436, 1.055), (1.335, 0.446, 0.742),
     (1.355, 0.424, 0.492), (1.240, 0.300, 0.272), (1.120, 0.000, 0.225)],
    # edge of the gill cover with its flat point
    [(1.520, 0.000, 1.812), (1.520, 0.182, 1.785), (1.530, 0.375, 1.610), (1.690, 0.452, 1.130), (1.670, 0.468, 0.790),
     (1.560, 0.446, 0.500), (1.370, 0.310, 0.255), (1.220, 0.000, 0.215)],
]
STEP = (0.0, 0.0, 0.008, 0.040, 0.050, 0.046, 0.028, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), (0, 0, -0.005, -0.005, -0.005, -0.005, -0.005, 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.09, 0.15, 0.22, 0.27, 0.28, 0.24, 0.17, 0.09)
    return [
        *head,
        shoulder,
        section([1.90, 1.90, 1.92, 2.03, 2.08, 1.98, 1.85, 1.78], BODY_SHAPE),
        section([2.36, 2.36, 2.36, 2.40, 2.42, 2.38, 2.32, 2.30], BODY_SHAPE),
        section(2.82, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.73, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 7, 12, 14, 15
MOUTH = 4       # the first ring behind the mouth
EYE = dict(d=0.560, y=1.025, radius=0.190)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (377, 1), "pectoral": (377, 112), "dorsal_1": (2, 167), "dorsal_2": (172, 167), "anal": (289, 206),
          "pelvic": (289, 168), "jaw": (394, 201), "maxilla": (462, 2), "eye": (4, 4), "mouth": (462, 40), "gills": (472, 40)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 13


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One dorsal fin in two parts, which share the last spine: thirteen strong spines, then the high soft lobe.
    bases = np.linspace(1.36, 3.28, SPINES)
    lengths = [0.27, 0.50, 0.70, 0.77, 0.77, 0.74, 0.69, 0.63, 0.56, 0.49, 0.42, 0.37, 0.40]
    angles = np.radians([6, 11, 18, 24, 29, 33, 36, 39, 41, 43, 44, 45, 43])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(3.72, 1.99), (3.90, 2.09), (4.09, 2.12), (4.29, 2.05), (4.48, 1.90), (4.62, 1.70), (4.67, 1.51), (4.62, 1.35), (4.49, 1.25)], 13)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(3.38, 4.26, 13), soft))]
    # three spines, six soft rays
    bases = np.concatenate([[3.36, 3.43, 3.50], np.linspace(3.59, 4.18, 6)])
    tips = np.concatenate([[(3.60, 0.15), (3.80, 0.09), (3.93, 0.08)], along_contour([(4.12, 0.02), (4.32, 0.06), (4.47, 0.17), (4.52, 0.33), (4.49, 0.47), (4.40, 0.58)], 6)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: a broad fan, its edge nearly straight with rounded corners.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.010, 0.20), (LENGTH - 0.040, 0.40), (LENGTH - 0.095, 0.57), (LENGTH - 0.175, 0.68), (LENGTH - 0.28, 0.73), (LENGTH - 0.41, 0.71)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((4.71, AXIS + 0.235 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a big broad fan on a high base, its lower rays thick.
    tips = along_contour([(0.78, 0.52), (0.98, 0.52), (1.14, 0.40), (1.22, 0.20), (1.23, -0.02), (1.16, -0.24), (1.02, -0.42), (0.82, -0.54), (0.60, -0.57), (0.42, -0.50)], 16)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.17, -0.17, 16), tips)]
    tips = along_contour([(0.70, 0.17), (0.87, 0.13), (0.90, 0.02), (0.84, -0.12), (0.70, -0.20), (0.52, -0.20)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.07, -0.07, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 6, 8, 10, 12], embed=0.12),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 8, 11, 13], embed=0.12),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 8], embed=0.11),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.14),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15], embed=0.09),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.415, 0.620, z(1.800)])
PECTORAL_ALONG = unit([0.62, -0.02, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.26, 1, 0.12]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.190, 0.245, z(2.020)])
PELVIC_ALONG = unit([0.34, -0.12, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.80, 0.60, 0]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its lower edge, side of the chin, middle of the chin.
JAW = [
    [(0.120, 0.000, 0.620), (0.045, 0.000, 0.680), (0.000, 0.000, 0.590), (0.040, 0.000, 0.510), (0.090, 0.000, 0.465)],
    [(0.220, 0.000, 0.570), (0.160, 0.200, 0.635), (0.105, 0.232, 0.530), (0.160, 0.165, 0.425), (0.200, 0.000, 0.385)],
    [(0.440, 0.000, 0.470), (0.420, 0.312, 0.535), (0.400, 0.345, 0.430), (0.430, 0.250, 0.325), (0.450, 0.000, 0.298)],
    [(0.960, 0.000, 0.380), (0.850, 0.350, 0.420), (0.845, 0.392, 0.362), (0.930, 0.296, 0.288), (0.930, 0.000, 0.250)],
]
JAW_PIVOT = np.array([0.0, 0.420, z(0.860)])

# The maxilla, the broad plate over the corner of the mouth: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.310, 0.775), (0.340, 0.725), 0.010), ((0.520, 0.720), (0.500, 0.585), 0.036), ((0.880, 0.575), (0.820, 0.385), 0.036)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 6), range(0, 6), sides=(1,)):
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
    body = model.bone("body", "root", (0, 0.95, z(2.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.36), z(1.36)))
    model.bone("dorsal_fin_2", "rear", (0, top(3.28), z(3.28)))
    model.bone("anal_fin", "rear", (0, bot(3.36), z(3.36)))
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
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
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
        reach = 0.04 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)  # without the floor, which is plain
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for p in JAW_CENTRES[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        return np.array([wall(loft, d, y) + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][0][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.06, 0, 0), p[1], p[2])
    pieces = [([upper[i], upper[i + 1], lower[i + 1], lower[i]], (1, 0, 0)) for i in range(2)]
    pieces += [([upper[i], upper[i + 1], sunk(upper[i + 1]), sunk(upper[i])], (0.2, 1, 0)) for i in range(2)]
    pieces += [([lower[i], lower[i + 1], sunk(lower[i + 1]), sunk(lower[i])], (0.2, -1, 0)) for i in range(2)]
    pieces += [([upper[2], lower[2], sunk(lower[2]), sunk(upper[2])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward in pieces:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)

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
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.068) for a in angles]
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
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.04)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.014)
    return model, parts


JAW_CENTRES = [(0.0, (ring[1][2] + ring[4][2]) / 2) for ring in JAW]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

GROUND = ([0.00, 0.10, 0.30, 0.52, 0.72, 0.88, 1.00],
          [(206, 176, 158), (220, 192, 176), (234, 212, 202), (239, 218, 209), (244, 221, 209), (249, 229, 217), (251, 233, 222)])
COPPER, OLIVE, DEEP = (180, 104, 46), (172, 126, 46), (92, 50, 30)
YELLOW = (200, 150, 46)
SHADE = (112, 70, 60)
PALE = (248, 238, 230)
DUSK = (122, 84, 72)
SCALE = (4.0, 3.0)  # texels: about 55 rows of scales along the flank


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def blocks(mask, size):
    """A function that gives all texels of a small block the value at its middle, which keeps marks crisp."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    by, bx = np.clip(ys // size * size + size // 2, 0, HEIGHT - 1), np.clip(xs // size * size + size // 2, 0, WIDTH - 1)
    return lambda values: np.where(mask[by, bx], values[by, bx], values)


def line(d, y, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# The patches of the trunk, as strokes of a broad brush: a path of (d, share of the depth below the back),
# half its width at both ends, strength at both ends. Full strength gives a closed patch, about half of it
# loose fragments among specks.
PATCHES = [
    ([(1.26, 0.00), (1.40, 0.07), (1.62, 0.18)], (0.13, 0.17), (0.9, 1.0)),                                # the nape in front of the dorsal fin
    ([(1.36, 0.02), (1.62, 0.22), (1.86, 0.42), (2.08, 0.60), (2.30, 0.76)], (0.23, 0.12), (1.0, 0.86)),   # from the nape down the front flank
    ([(2.10, 0.00), (2.18, 0.20), (2.24, 0.40)], (0.24, 0.20), (1.0, 0.95)),                               # from the middle of the spines down to it
    ([(2.40, 0.20), (2.80, 0.12), (3.20, 0.13), (3.70, 0.12)], (0.17, 0.11), (1.0, 0.76)),                 # along the back, above the pale band
    ([(3.70, 0.12), (4.10, 0.16), (4.55, 0.18)], (0.11, 0.09), (0.66, 0.26)),
    ([(2.34, 0.50), (2.70, 0.59), (3.10, 0.63), (3.60, 0.67)], (0.14, 0.12), (0.92, 0.56)),                # below the pale band
    ([(3.60, 0.67), (4.10, 0.72), (4.60, 0.70)], (0.12, 0.10), (0.42, 0.20)),
]
# Pale gaps that cut into them.
GAPS = [
    ([(1.72, 0.00), (1.84, 0.14), (1.95, 0.27)], (0.10, 0.045), 1.0),
    ([(2.52, 0.00), (2.76, 0.035)], (0.09, 0.06), 0.8),
    ([(3.22, 0.00), (3.44, 0.10)], (0.10, 0.05), 0.8),
]
BAND = ([(2.42, 0.33), (2.90, 0.37), (3.50, 0.41), (4.10, 0.45), (4.70, 0.48)], (0.075, 0.125))  # along the lateral line


def stroke(d, v, path, half):
    """How deep places lie inside a stroke, 1 on its path and 0 at its edge, negative outside, and the share of the way along it."""
    depth = np.interp(d, OUTLINE.at, OUTLINE.columns["top"] - OUTLINE.columns["bot"])
    # shares of the depth count as lengths of a mean depth, so that a stroke is as wide as it is high
    away, share = paintkit.polyline_distance(d, v * 1.45, [(a, b * 1.45) for a, b in path])
    return 1 - away * np.sqrt(1.45 / np.maximum(depth, 0.7)) / np.interp(share, [0, 1], half), share


def cloud(d, w, size, seed):
    """Soft noise around 0 whose shapes are about `size` texels wide. Its layers are turned against each
    other, since the grid of a single one shows as horizontal and vertical edges."""
    total = np.zeros(d.shape)
    for i, (angle, share) in enumerate(((0.5, 0.40), (1.35, 0.35), (2.3, 0.25))):
        fine = DENSITY / size * (1 + 0.45 * i)
        a, b = np.cos(angle) * fine, np.sin(angle) * fine
        total += share * (noise(d * a + w * b + 40, w * a - d * b + 40, seed + i) - 0.5)
    return 2 * total


def soften(values, mask):
    """Mixes every texel a little with its neighbours on the same island: an edge gets one texel of transition."""
    total, weight = np.zeros(values.shape), np.zeros(values.shape)
    for dy, dx, share in ((0, 0, 4), (0, 1, 2), (0, -1, 2), (1, 0, 2), (-1, 0, 2), (1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1)):
        total += share * np.roll(np.where(mask, values, 0), (dy, dx), (0, 1))
        weight += share * np.roll(mask, (dy, dx), (0, 1))
    return np.where(mask, total / np.maximum(weight, 1), 0)


def specks(mask, chance, spacing, small, large, seed):
    """Round specks with radii between `small` and `large` texels, strewn irregularly. `chance` tells for
    every texel how likely a speck has its centre there."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    best = np.zeros(mask.shape)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            ix, iy = np.floor(xs / spacing).astype(int) + ox, np.floor(ys / spacing).astype(int) + oy
            px = (ix + paintkit.cell_random(ix, iy, seed)) * spacing
            py = (iy + paintkit.cell_random(ix, iy, seed + 1)) * spacing
            # squared, so that small ones are the most common
            radius = small + (large - small) * paintkit.cell_random(ix, iy, seed + 2) ** 2
            cx, cy = np.clip(px.astype(int), 0, WIDTH - 1), np.clip(py.astype(int), 0, HEIGHT - 1)
            there = mask[cy, cx] & (paintkit.cell_random(ix, iy, seed + 3) < chance[cy, cx])
            best = np.maximum(best, there * step(radius + 0.5, radius - 0.5, np.hypot(xs - px, ys - py)))
    return best


def patches(d, v, w, clear):
    """How far inside a copper patch a place on the trunk lies: above 0 inside, below it outside.
    `clear` holds the copper back where the pale band runs."""
    d, v = d + 0.16 * (noise(d * 3.2, v * 5, 41) - 0.5), v + 0.10 * (noise(d * 3.0, v * 4.5, 42) - 0.5)
    best = np.zeros(d.shape)
    for path, half, strength in PATCHES:
        inside, share = stroke(d, v, path, half)
        best = np.maximum(best, step(-0.62, 0.50, inside) * np.interp(share, [0, 1], strength))
    for path, half, strength in GAPS:
        inside, _ = stroke(d, v, path, half)
        best = best * (1 - strength * step(-0.2, 0.25, inside))
    # towards the crown the nape patch frays out
    best = best * step(1.04, 1.30, d + 0.10 * cloud(d, w, 9, 71))
    return best * clear - 0.5 + 0.42 * cloud(d, w, 14, 60) + 0.42 * cloud(d, w, 6.5, 64) + 0.22 * cloud(d, w, 3.6, 68)


def band(d, v):
    inside, _ = stroke(d, v + 0.025 * (noise(d * 4, v * 3, 43) - 0.5), *BAND)
    return step(-0.12, 0.12, inside) * step(2.25, 2.5, d)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    v = np.where(ring <= GILL_RING, fall_of_head(d, y), np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1))

    colour = ramp(v + 0.05 * (noise(d * 2, v * 5, 1) - 0.5), *GROUND)
    colour = mix(colour, (222, 178, 166), 0.34 * step(0.45, 0.75, noise(d * 2.4, v * 5, 2)) * step(0.9, 0.6, v))
    pale_band = band(d, v)
    colour = mix(colour, PALE, 0.80 * pale_band)

    # Copper patches with ragged, soft edges. Around them they dissolve into round specks, which
    # thin out towards belly and tail; a few pale ones eat into the edge from outside.
    clear = 1 - band(d, v)
    inside = np.where(mask, patches(d, v, arc, 0.06 + 0.94 * clear), -1)
    near = step(-0.52, -0.06, patches(d, v, arc, 1.0)) * step(0.035, 0.075, arc)
    strewn = step(1.9, 2.5, d) * step(0.44, 0.56, v) * step(0.95, 0.70, v) + 0.6 * step(3.3, 3.9, d) * step(0.95, 0.75, v)
    chance = clear * step(0.98, 0.86, v) * np.where(ring <= GILL_RING, 0.5 * near ** 2 * (d > 1.08), 0.80 * near ** 1.6 + 0.13 * strewn)
    copper = soften(step(-0.03, 0.03, inside), mask)
    copper *= 1 - 0.80 * specks(mask, 0.42 * step(0.28, 0.02, inside), 4.6, 0.6, 1.4, 70)
    copper = np.maximum(copper, 0.95 * specks(mask, 0.75 * chance, 3.9, 0.6, 1.2, 80))
    copper = np.maximum(copper, specks(mask, 0.75 * chance, 5.6, 1.0, 1.7, 90))
    solid = step(0.02, 0.32, inside)
    tint = mix(np.broadcast_to(np.array(COPPER, float), colour.shape), OLIVE, 0.75 * step(0.40, 0.62, noise(d * 1.9, v * 3.4, 7)))
    tint = mix(tint, DEEP, 0.24 * step(0.30, 0.0, v) * solid + 0.40 * (1 - solid))
    # darker clouds inside the patches
    tint = mix(tint, DEEP, 0.52 * step(-0.10, 0.40, 0.6 * cloud(d, arc, 12, 74) + 0.6 * cloud(d, arc, 4.5, 77)))
    colour = mix(colour, tint, copper * (0.86 + 0.10 * solid))

    # The scales are no more than a faint shading, on the patches as on the ground.
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    cx, cy = along - np.floor(along), ys / SCALE[1] - row
    rim = step(0.40, 0.76, np.hypot(cx - 0.28, (cy - 0.5) * 0.95))
    colour *= (1 + step(0.97, 0.84, v) * (0.015 - (0.030 + 0.030 * copper) * rim))[..., None]
    # lateral line: a faint thread in the middle of the pale band
    line_at = np.interp(d, [1.6, 2.0, 2.42, 2.9, 3.5, 4.1, 4.7], [0.20, 0.25, 0.315, 0.36, 0.40, 0.45, 0.48])
    colour = mix(colour, (176, 126, 112), (0.16 + 0.10 * (cx < 0.6)) * step(0.016, 0.006, np.abs(v - line_at) * (top(d) - bot(d))) * (d > 1.7))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.8, 2.0, 3.0, 4.0, 4.6, 5.3, 6.0, 7.0], [0.88, 0.95, 1.00, 1.03, 1.03, 1.00, 0.98, 1.00, 1.0])[..., None]
    # A dark line where fins stand on the body.
    colour *= (1 - 0.20 * (arc < 0.018) * (d > 1.36) * (d < 4.28))[..., None]
    colour *= (1 - 0.12 * ((girth - arc) < 0.018) * (d > 3.35) * (d < 4.20))[..., None]
    # the tail runs out into the fin
    colour = mix(colour, (182, 142, 126), 0.8 * step(4.64, 4.90, d + 0.12 * (noise(d * 9, v * 12, 8) - 0.5)))
    # Shadow under the gill cover, and the fleshy base of the pectoral fin.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (232, 190, 168), 0.7 * step(1.0, 0.6, np.hypot((d - 1.82) / 0.17, (y - 0.62) / 0.24)))
    colour = mix(colour, SHADE, 0.55 * step(0.36, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.0, k))

    head = paint_head(mask, x, y, d, k, ring, arc, v, xs, ys, mix(np.zeros(colour.shape), tint, 1.0), copper)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def fall_of_head(d, y):
    """How far down the side of the head a place lies: 0 on the profile, 1 at the throat."""
    high = np.interp(d, [0.20, 0.41, 0.80, 1.02, 1.25, 1.52, 1.70], [0.90, 1.08, 1.41, 1.57, 1.705, 1.81, 1.84])
    low = np.interp(d, [0.0, 0.4, 0.9, 1.7], [0.62, 0.42, 0.27, 0.20])
    return np.clip((high - y) / (high - low), 0, 1)


def paint_head(mask, x, y, d, k, ring, arc, fall, xs, ys, tint, copper):
    """Pale pinkish, dusky on crown and snout, with the copper-yellow marks that run back from the eye."""
    block = blocks(mask, 2)
    bd, by = block(d), block(y)
    head = ramp(fall + 0.06 * (noise(d * 5, y * 6, 11) - 0.5), [0.0, 0.10, 0.26, 0.45, 0.70, 0.86, 1.0],
                [(176, 134, 116), (194, 152, 134), (224, 192, 178), (234, 210, 200), (238, 215, 205), (246, 226, 215), (251, 233, 222)])
    head *= (1 + 0.08 * (noise(bd * 12, by * 12, 12) - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    # crown and snout are dusky, the nape carries the first copper patch
    snout = step(0.62, 0.30, d) * step(0.70, 0.40, fall)
    head = mix(head, (156, 108, 92), 0.72 * snout)
    crown = step(0.24, 0.08, fall + 0.16 * (noise(d * 6, y * 5, 14) - 0.5)) * step(1.12, 0.95, d)
    head = mix(head, mix(np.broadcast_to(np.array((148, 100, 74), float), head.shape), DEEP, 0.35 * step(0.45, 0.65, noise(d * 9, arc * 9, 20))), 0.72 * crown * step(0.22, 0.42, noise(d * 4 + 3, arc * 4, 23)))
    head = mix(head, tint, 0.92 * copper)
    # Two bars run from the eye back and down over the cheek; a third mark lies on top of the gill cover.
    wobble = 0.060 * cloud(d, y, 9, 18) + 0.030 * cloud(d, y, 4, 24)
    bars = np.zeros(d.shape)
    for path, half, strength in (([(0.70, 0.98), (0.98, 0.87), (1.24, 0.74)], (0.060, 0.080), 0.95), ([(0.62, 0.775), (0.86, 0.690), (1.10, 0.600)], (0.028, 0.036), 0.85),
                                 ([(1.36, 1.36), (1.43, 1.18), (1.52, 1.06)], (0.105, 0.075), 1.0), ([(1.28, 0.52), (1.40, 0.46)], (0.035, 0.030), 0.5)):
        away, share = paintkit.polyline_distance(d, y, path)
        bars = np.maximum(bars, strength * step(0.020, -0.020, away + wobble - np.interp(share, [0, 1], half)))
    bars = soften(bars, mask)
    head = mix(head, mix(np.broadcast_to(np.array(YELLOW, float), head.shape), (140, 86, 40), 0.70 * step(-0.15, 0.40, cloud(d, y, 10, 19))), 0.88 * bars)

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - PREOPERCLE
    side = step(2.0, 2.6, k)
    head *= (1 + 0.07 * (ring < PREOPERCLE) * side * step(0.42, 0.05, np.hypot(d - 0.98, y - 0.78)))[..., None]
    head = mix(head, (250, 232, 218), 0.45 * step(2.8, 3.3, k) * step(-0.17, -0.07, behind_edge) * (behind_edge < 0.0) * step(6.7, 6.0, k))
    head = mix(head, SHADE, 0.42 * step(2.6, 3.4, k) * (behind_edge >= 0) * step(1.35, 0.55, behind_edge) * step(6.7, 5.9, k))
    plate = (ring > PREOPERCLE + 1) * side
    head *= (1 + 0.05 * plate * step(0.30, 0.05, np.hypot(d - 1.50, y - 0.85)))[..., None]
    # the two flat spines at the edge of the gill cover, and the pale skin along the edge
    for path in ([(1.55, 1.075), (1.68, 1.095)], [(1.56, 0.945), (1.67, 0.930)]):
        head = mix(head, (252, 236, 222), 0.50 * plate * line(d, y, path, 0.009, 0.010))
        head *= (1 - 0.22 * plate * line(d, y, [(a, b - 0.024) for a, b in path], 0.007, 0.014))[..., None]
    head = mix(head, (250, 226, 212), 0.50 * step(GILL_RING - 0.16, GILL_RING - 0.08, ring) * step(2.7, 3.2, k) * step(6.8, 6.0, k))
    head *= (1 - 0.11 * step(5.0, 5.6, k) * (ring > PREOPERCLE + 1) * step(0.11, 0.04, np.abs(ring - (GILL_RING - 0.5))))[..., None]
    # low spines of the skull: over the eye and on the nape
    for path in ([(0.46, 1.17), (0.62, 1.255), (0.76, 1.30)], [(0.92, 1.42), (1.06, 1.50)]):
        head = mix(head, (222, 186, 160), 0.34 * line(d, y, path, 0.006, 0.010) * (k > 0.8))
        head *= (1 - 0.22 * line(d, y, [(a + 0.01, b - 0.022) for a, b in path], 0.007, 0.012) * (k > 0.8))[..., None]

    # The eye sits in a dark socket. Two nostrils before it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (92, 58, 50), 0.62 * step(1.36, 1.14, socket) * (k > 1.2))
    for at, size in (((0.335, 0.945), 0.019), ((0.275, 0.900), 0.014)):
        away = np.hypot(d - at[0], y - at[1])
        head = mix(head, (212, 170, 150), 0.6 * (away < size + 0.016) * (k > 1.0))
        head = mix(head, (48, 26, 26), 0.92 * (away < size) * (k > 1.0))

    # The upper jaw: a dark crease, then the thick rolled lip.
    jaw = ring < MOUTH
    lip = jaw * (k > 4) * (k <= LIP + 0.01)
    head = mix(head, ramp(k, [4.0, 4.35, 4.9, 5.4, 6.0], [(150, 104, 90), (212, 172, 154), (238, 206, 188), (224, 184, 166), (150, 92, 84)]), 0.90 * lip * step(4.0, 3.4, ring))
    head = mix(head, (92, 56, 50), 0.55 * jaw * step(0.26, 0.08, np.abs(k - 4.0)) * step(3.3, 2.4, ring))
    # shadow round the maxilla
    return mix(head, SHADE, 0.42 * line(d, y, [(0.32, 0.80), (0.53, 0.745), (0.90, 0.595), (0.835, 0.365)], 0.012, 0.030) * (ring > 0.8))


def paint_jaw(attrs):
    """Pale lip with a warm sheen, a dark crease under it, whitish chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.6, 1.92, 2.08, 2.5, 3.2, 4.0],
                  [(150, 92, 80), (216, 172, 142), (240, 206, 172), (214, 168, 146), (170, 124, 110), (222, 192, 180), (243, 222, 210), (251, 233, 222)])
    colour *= (1 + 0.07 * (noise(d * 12, k * 3 + x * 6, 21) - 0.5))[..., None]
    return mix(colour, (178, 130, 114), 0.30 * step(0.35, 0.05, d) * step(3.2, 2.2, k))


def paint_maxilla(attrs):
    """The plate: pale with a dusky streak along its upper edge."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.0, 0.16, 0.34, 0.52, 0.80, 1.0], [(158, 112, 88), (186, 140, 100), (212, 172, 146), (238, 212, 200), (232, 200, 188), (178, 126, 114)])
    colour *= (1 + 0.07 * (noise(d * 12, y * 12, 22) - 0.5))[..., None]
    return mix(colour, (246, 226, 214), 0.45 * step(0.70, 0.85, d) * step(0.2, 0.5, v))


def paint_eye(attrs):
    """Very dark iris, a thin pale golden ring round the black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(74, 60, 66), (54, 42, 48), (92, 54, 42)])
    colour = np.where((np.abs(radius - 0.585) < 0.055)[..., None], (244, 214, 160), colour)
    colour = np.where((radius <= 0.53)[..., None], (12, 14, 24), colour)
    colour = mix(colour, (30, 40, 70), 0.6 * (radius < 0.52) * step(0.0, -0.40, b))
    colour = np.where((radius > 0.90)[..., None], (150, 104, 84), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.085)[..., None], (244, 246, 246), colour)
    return colour, radius <= 1.0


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


def paint_spines(m, p, q, fin):
    """Thirteen strong pale spines standing free; the membrane is deeply cut, pale with copper patches, dark at the very front."""
    number = m.position * (SPINES - 1) + 1  # of the spine, from 1
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(214, 176, 156), (224, 194, 180), (214, 184, 172), (196, 160, 148)])
    patch = step(0.46, 0.56, noise(number * 0.9 + 0.3, m.along * 2.2, 61) * np.interp(number, [1, 4, 5.2, 6, 13], [1.0, 0.7, 0.75, 1.25, 1.1]))
    colour = mix(colour, (172, 112, 62), 0.70 * patch)
    colour = mix(colour, (108, 70, 56), 0.82 * step(3.3, 2.7, number))
    # the hind half of each membrane lies in the shade of the next spine
    colour *= (1 - 0.14 * step(0.45, 0.95, m.across) - 0.24 * step(0.14, 0.0, m.along))[..., None]
    thick = np.interp(m.along, [0.0, 0.7, 1.0], [0.024, 0.017, 0.009])
    spines = (m.ray < thick) & (m.along <= 1.0)
    spine = ramp(m.along, [0.0, 0.5, 1.0], [(236, 208, 188), (246, 226, 212), (250, 238, 228)])
    spine = mix(spine, (150, 106, 86), 0.55 * step(3.3, 2.7, number))
    colour = np.where(spines[..., None], spine, colour)
    # behind each spine a flag of membrane rises nearly to its tip and falls away towards the next one
    limit = np.interp(m.across, [0.0, 0.14, 0.45, 1.0], [0.97, 0.84, 0.66, 0.60])
    limit = np.where(number > 12, np.interp(m.across, [0, 0.4, 1], [0.95, 0.80, 0.92]), limit)
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, fin, seed, base, middle, edge, ray=(238, 212, 198), strength=0.62, spines=0, notch=0.022, front=False):
    """A soft-rayed fin: pale rays over a dusky membrane, copper at the base, a narrow pale edge."""
    colour = ramp(m.along, [0.0, 0.22, 0.60, 1.0], [base, mix(np.array(base, float), middle, 0.6), middle, edge])
    colour *= (1 + 0.16 * (noise(m.position * 22, m.along * 4, seed) - 0.5) - 0.18 * step(0.10, 0.0, m.along))[..., None]
    if front:  # the first soft rays take over the colours of the spiny part
        colour = mix(colour, (212, 178, 160), 0.6 * step(0.20, 0.04, m.position))
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0062) & (m.along > 0.55) & m.inside
    colour = mix(colour, ray, strength * (m.ray < 0.0085) + 0.7 * strength * (twig & (m.ray >= 0.0085)))
    if spines:
        stout = (m.ray < 0.017) & (m.along <= 1) & ((m.position > 1 - (spines - 0.5) / (m.count - 1)) if spines < 0 else (m.position * (m.count - 1) > m.count - 1 - spines + 0.5))
        colour = np.where(stout[..., None], (248, 230, 216), colour)
    colour = mix(colour, (246, 234, 228), 0.75 * (edge_of(p, q, fin) < 0.017))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_anal(m, p, q, fin):
    """Rays run from the last soft one (0) to the first spine (8); the membrane between the three spines is cut."""
    colour, alpha = paint_soft(m, p, q, fin, 84, (240, 212, 200), (212, 166, 148), (164, 120, 110), spines=3)
    number = m.position * (m.count - 1)
    cut = 1 - 0.26 * np.sin(np.pi * m.across) * (number > 5)
    return colour, alpha & (m.along <= cut)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, p, q, fin, 81, (204, 150, 118), (190, 144, 128), (156, 114, 104), front=True),
    "anal": paint_anal,
    "caudal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 87, (214, 172, 156), (184, 138, 124), (146, 106, 98)),
    "pectoral": lambda m, p, q, fin: paint_soft(m, p, q, fin, 71, (238, 198, 178), (208, 154, 134), (170, 124, 112), strength=0.72, notch=0.05),
    "pelvic": lambda m, p, q, fin: paint_soft(m, p, q, fin, 90, (244, 220, 208), (218, 170, 152), (174, 128, 116), spines=0, notch=0.05),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 78, 72)), ("gills", (112, 56, 50))):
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

    # Hanging beside its rock: the big pectorals scull slowly in turn, the hind fins ripple, it breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.2, 50), ("tail", 2.2, 100), ("caudal_fin", 3.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * animkit.sine(phase, 2, l + 80), s * (-6 + 16 * animkit.sine(phase, 2, l)), s * 10 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.hold("dorsal_fin_1", "scale", (1, 0.80, 1))
    idle.hold("dorsal_fin_1", "rotation", (-1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Moving on: unhurried beats, the thick front stays stiff, the wave grows behind the anal fin's origin.
    swim = animkit.Clip(0.7, 14)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.5, 55), ("tail", 9.5, 110), ("caudal_fin", 12.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (16 + 4 * animkit.sine(phase, 1, 90 * s)), s * 5))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.70, 1))
    swim.hold("dorsal_fin_1", "rotation", (-2.5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (14, sign * 34, 0))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 16, 0))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.34, 1))
    dart.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.86, 1))
    dart.hold("dorsal_fin_2", "rotation", (-2.5, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while, the spines raised.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.48 + 0.26 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -19), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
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
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.06)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
