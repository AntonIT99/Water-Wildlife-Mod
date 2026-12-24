"""Black rockfish (Sebastes melanops): model, texture and animations.

    python tools/species/black_rockfish.py            writes the three asset files
    python tools/species/black_rockfish.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are the mean of two living fish photographed
from the side, one with its head and one with its tail turned a little towards the camera, checked on a
freshly caught one: head 27 % of the total length, greatest depth 28 %, tail stalk 10 %, dorsal fin from 27 to
74 %, anal fin from 58 to 72 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "black_rockfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 64        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 104
LENGTH = 6.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.30, 1.775, 0.305, 0.495),
    (1.75, 1.930, 0.232, 0.508),
    (2.10, 1.985, 0.202, 0.502),
    (2.50, 1.995, 0.200, 0.482),
    (3.05, 1.925, 0.215, 0.432),
    (3.65, 1.755, 0.285, 0.350),
    (4.20, 1.535, 0.440, 0.250),
    (4.75, 1.330, 0.590, 0.165),
    (5.05, 1.285, 0.622, 0.128),
    (5.30, 1.285, 0.620, 0.096),
    (5.80, 1.285, 0.620, 0.096),
])
JOINTS = (3.65, 4.75, 5.30)         # body | rear | tail | caudal fin
AXIS = 0.952                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.034), (0.76, 0.135), (0.96, 0.305), (1.00, 0.51), (0.87, 0.720), (0.52, 0.930)]
TAIL_SHAPE = [(0.44, 0.045), (0.78, 0.155), (0.96, 0.320), (1.00, 0.51), (0.88, 0.715), (0.54, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the point after it is the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides. On rings 0 to 3 the upper jaw has a crease (4), a rolled lip (5) and the lip's lower edge
# (6). Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.200, 0.000, 1.140), (0.150, 0.000, 1.110), (0.115, 0.000, 1.075), (0.095, 0.000, 1.040), (0.095, 0.000, 1.010),
     (0.035, 0.000, 0.975), (0.050, 0.000, 0.905), (0.170, 0.000, 0.930)],
    [(0.300, 0.000, 1.208), (0.295, 0.090, 1.195), (0.275, 0.150, 1.150), (0.250, 0.185, 1.055), (0.240, 0.200, 0.975),
     (0.170, 0.235, 0.900), (0.195, 0.215, 0.815), (0.290, 0.000, 0.860)],
    [(0.430, 0.000, 1.300), (0.430, 0.105, 1.288), (0.420, 0.200, 1.235), (0.405, 0.285, 0.940), (0.420, 0.314, 0.835),
     (0.400, 0.348, 0.755), (0.415, 0.325, 0.655), (0.430, 0.000, 0.740)],
    [(0.820, 0.000, 1.540), (0.820, 0.150, 1.522), (0.820, 0.300, 1.400), (0.800, 0.405, 0.890), (0.790, 0.428, 0.710),
     (0.780, 0.428, 0.585), (0.750, 0.396, 0.490), (0.780, 0.000, 0.580)],
    # behind the corner of the mouth: the last points are the throat
    [(1.050, 0.000, 1.660), (1.050, 0.172, 1.636), (1.030, 0.352, 1.500), (0.990, 0.458, 1.000), (1.020, 0.482, 0.720),
     (0.970, 0.458, 0.530), (0.900, 0.322, 0.410), (0.850, 0.000, 0.385)],
    # edge of the preopercle, then the crease behind it
    [(1.320, 0.000, 1.785), (1.320, 0.188, 1.760), (1.280, 0.390, 1.610), (1.230, 0.484, 1.100), (1.340, 0.516, 0.780),
     (1.350, 0.492, 0.540), (1.250, 0.350, 0.362), (1.120, 0.000, 0.332)],
    [(1.360, 0.000, 1.803), (1.360, 0.190, 1.778), (1.320, 0.395, 1.625), (1.265, 0.482, 1.105), (1.375, 0.496, 0.782),
     (1.385, 0.472, 0.542), (1.280, 0.342, 0.355), (1.145, 0.000, 0.325)],
    # edge of the gill cover with its flat point
    [(1.580, 0.000, 1.878), (1.580, 0.202, 1.850), (1.590, 0.415, 1.670), (1.750, 0.500, 1.200), (1.710, 0.518, 0.850),
     (1.580, 0.494, 0.560), (1.420, 0.352, 0.312), (1.260, 0.000, 0.300)],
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
    end[:, 2] += (0.10, 0.17, 0.24, 0.29, 0.30, 0.26, 0.19, 0.10)
    return [
        *head,
        shoulder,
        section([2.02, 2.02, 2.05, 2.15, 2.18, 2.08, 1.94, 1.86], BODY_SHAPE),
        section([2.56, 2.56, 2.56, 2.61, 2.63, 2.58, 2.52, 2.50], BODY_SHAPE),
        section(3.11, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.20, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 7, 12, 14, 15
MOUTH = 4       # the first ring behind the mouth
EYE = dict(d=0.595, y=1.105, radius=0.178)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (377, 1), "pectoral": (377, 118), "dorsal_1": (2, 167), "dorsal_2": (172, 167), "anal": (289, 206),
          "pelvic": (289, 168), "jaw": (394, 194), "maxilla": (468, 2), "eye": (4, 4), "mouth": (468, 40), "gills": (478, 40)}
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
    # One dorsal fin in two parts, which share the last spine: thirteen spines, lower than in rockfish of the
    # bottom and falling to a deep notch, then the high rounded soft part.
    bases = np.linspace(1.76, JOINTS[0], SPINES)
    lengths = [0.22, 0.42, 0.57, 0.65, 0.67, 0.65, 0.61, 0.56, 0.50, 0.43, 0.36, 0.30, 0.36]
    angles = np.radians([14, 18, 23, 28, 32, 35, 38, 41, 43, 45, 47, 48, 46])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(4.03, 2.09), (4.24, 2.18), (4.46, 2.20), (4.68, 2.13), (4.88, 1.98), (5.03, 1.78), (5.10, 1.58), (5.07, 1.43), (4.97, 1.35)], 14)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(3.76, 4.74, 14), soft))]
    # three spines, eight soft rays, the hind edge steep
    bases = np.concatenate([[3.72, 3.79, 3.86], np.linspace(3.95, 4.66, 8)])
    tips = np.concatenate([[(3.93, 0.15), (4.13, 0.08), (4.29, 0.05)], along_contour([(4.52, -0.04), (4.72, -0.05), (4.88, 0.02), (4.97, 0.15), (4.99, 0.31), (4.95, 0.45), (4.88, 0.53)], 8)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: a broad fan whose edge is slightly hollow, with pointed, hardly rounded corners.
    half = along_contour([(LENGTH - 0.085, 0.0), (LENGTH - 0.070, 0.25), (LENGTH - 0.035, 0.50), (LENGTH, 0.72), (LENGTH - 0.025, 0.82), (LENGTH - 0.12, 0.86), (LENGTH - 0.27, 0.81)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    tips[8] = (tips[8][0], AXIS + 0.03)  # a level ray would show as a ruled line
    caudal = [((5.36, AXIS + 0.268 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a big broad fan, its lower rays thick.
    tips = along_contour([(0.84, 0.50), (1.04, 0.49), (1.20, 0.38), (1.28, 0.19), (1.29, -0.02), (1.22, -0.23), (1.08, -0.41), (0.88, -0.53), (0.66, -0.56), (0.47, -0.50)], 16)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.18, -0.18, 16), tips)]
    tips = along_contour([(0.84, 0.20), (1.04, 0.15), (1.07, 0.02), (1.00, -0.14), (0.83, -0.23), (0.62, -0.23)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.08, -0.08, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 6, 8, 10, 12], embed=0.13),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 8, 11, 14], embed=0.13),
        "anal": Fin(anal[::-1], [0, 2, 4, 7, 10], embed=0.12),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.15),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15], embed=0.10),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.09),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.465, 0.640, z(1.890)])
PECTORAL_ALONG = unit([0.60, -0.04, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.26, 1, 0.12]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.205, 0.250, z(2.050)])
PELVIC_ALONG = unit([0.30, -0.13, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.80, 0.60, 0]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its lower edge, side of the chin, middle of the chin.
JAW = [
    [(0.120, 0.000, 0.870), (0.035, 0.000, 0.935), (0.000, 0.000, 0.860), (0.035, 0.000, 0.800), (0.090, 0.000, 0.760)],
    [(0.220, 0.000, 0.800), (0.150, 0.200, 0.862), (0.100, 0.236, 0.770), (0.165, 0.170, 0.690), (0.215, 0.000, 0.655)],
    [(0.440, 0.000, 0.660), (0.410, 0.318, 0.715), (0.395, 0.352, 0.620), (0.440, 0.262, 0.545), (0.460, 0.000, 0.522)],
    [(0.960, 0.000, 0.500), (0.850, 0.368, 0.514), (0.860, 0.408, 0.462), (0.960, 0.328, 0.398), (0.955, 0.000, 0.368)],
]
JAW_PIVOT = np.array([0.0, 0.520, z(0.880)])

# The maxilla, the broad plate over the corner of the mouth, which ends below the hind edge of the eye:
# upper edge, lower edge, how far it stands out.
MAXILLA = [((0.300, 0.955), (0.320, 0.900), 0.010), ((0.510, 0.860), (0.480, 0.725), 0.036), ((0.830, 0.665), (0.745, 0.510), 0.036)]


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
    model.bone("root", None, (0, 1.05, 0))
    body = model.bone("body", "root", (0, 1.05, z(2.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.76), z(1.76)))
    model.bone("dorsal_fin_2", "rear", (0, top(3.65), z(3.65)))
    model.bone("anal_fin", "rear", (0, bot(3.72), z(3.72)))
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
        if i == MOUTH - 1 and k >= LIP:  # behind the lower jaw it shows from below and has the colour of the throat
            throat = loft.flat[MOUTH][LIP] + corner + (3, 3)
            mesh.add(points, [throat + at for at in ((0, 0), (1, 0), (1, 1), (0, 1))], outward=(0, -1, -0.3), island="skin", mirrored=True)
        elif i < MOUTH and k >= LIP:    # palate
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

# Down the trunk, from the back to the belly: slate, grey, dirty white.
GROUND = ([0.00, 0.10, 0.24, 0.36, 0.55, 0.74, 0.87, 1.00],
          [(58, 62, 68), (72, 76, 82), (100, 104, 109), (138, 142, 144), (138, 141, 143), (152, 154, 153), (194, 193, 187), (214, 212, 204)])
BLACK, SLATE, SHADE = (36, 38, 44), (60, 64, 71), (30, 31, 36)
PALE = (178, 181, 178)
SCALE = (4.0, 3.4)  # texels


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


# The lateral line: d, share of the depth below the back.
LATERAL = ([1.60, 2.10, 2.60, 3.10, 3.65, 4.20, 4.75, 5.40], [0.285, 0.335, 0.375, 0.405, 0.435, 0.465, 0.495, 0.505])
# Pale patches in the black of the back, close under the dorsal fin: d, share of the depth, half length, half height.
WINDOWS = [(2.34, 0.130, 0.110, 0.050), (2.56, 0.100, 0.150, 0.075), (2.98, 0.130, 0.100, 0.080), (3.32, 0.110, 0.170, 0.075), (3.40, 0.230, 0.075, 0.110),
           (3.86, 0.120, 0.190, 0.070), (4.32, 0.150, 0.100, 0.100), (4.62, 0.110, 0.130, 0.060)]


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


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    v = np.where(ring <= GILL_RING, fall_of_head(d, y), np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1))

    colour = ramp(v + 0.05 * (noise(d * 2, v * 5, 1) - 0.5), *GROUND)
    line_at = np.interp(d, *LATERAL)
    below = v - line_at  # the lateral line

    # Black covers the back in ragged blocks as far down as shortly above the lateral line. Behind the nape and
    # on the tail stalk it thins out.
    cover = step(0.02, -0.17, below + 0.12 * cloud(d, arc, 15, 60)) * step(1.55, 2.35, d + 0.25 * cloud(d, arc, 12, 61)) * np.interp(d, [4.5, 5.2], [1.0, 0.45])
    for at, share, long, high in WINDOWS:
        inside = 1 - np.hypot((d - at) / long, (v - share) / high) + 1.05 * cloud(d, arc, 9, 62) + 0.75 * cloud(d, arc, 4.5, 65)
        cover = cover * (1 - 0.92 * step(-0.12, 0.25, inside))
    ragged = soften(np.where(mask, step(0.40, 0.56, cover + 0.34 * cloud(d, arc, 6, 63) + 0.16 * cloud(d, arc, 3.4, 66)), 0), mask)
    black = mix(np.broadcast_to(np.array(BLACK, float), colour.shape), SLATE, 0.55 * step(-0.1, 0.45, cloud(d, arc, 7, 67)))
    colour = mix(colour, PALE, 0.45 * step(0.05, -0.10, below) * step(1.9, 2.4, d) * (1 - ragged) * step(0.02, 0.06, v))
    colour = mix(colour, (74, 78, 84), 0.75 * step(2.35, 1.85, d) * step(0.34, 0.18, v))
    # the paler stripe along the lateral line
    stripe = step(0.105, 0.035, np.abs(below - 0.015 + 0.05 * cloud(d, arc, 12, 68))) * step(1.65, 2.1, d) * step(5.4, 4.9, d)
    colour = mix(colour, PALE, 0.55 * stripe)
    colour = mix(colour, black, 0.90 * ragged)

    # Scales, each with a dark hind part. Below the stripe many are nearly black, in loose clusters: that is
    # the peppered flank of the fish. Towards the belly they stop.
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    cell = np.floor(along)
    cx, cy = along - cell, ys / SCALE[1] - row
    dice = paintkit.cell_random(cell, row, 70)
    crowd = np.interp(v, [0.02, 0.25, 0.42, 0.55, 0.70, 0.80, 0.92], [0.50, 0.46, 0.22, 0.58, 0.66, 0.36, 0.0])
    crowd = crowd * (1 - 0.6 * stripe) * np.interp(d, [1.5, 1.9, 4.6, 5.3], [0.6, 1.0, 1.0, 0.7]) + (0.55 * cloud(d, arc, 13, 71) + 0.45 * cloud(d, arc, 6, 73)) * step(0.94, 0.76, v)
    dark = np.where(mask, step(0.16, -0.16, 0.8 * dice + 0.1 - crowd) * (0.45 + 0.55 * step(0.10, 0.40, cx)), 0)
    colour = mix(colour, (50, 52, 58), 0.72 * soften(dark, mask) * (1 - ragged))
    rim = step(0.40, 0.76, np.hypot(cx - 0.28, (cy - 0.5) * 0.95))
    colour *= (1 + step(0.97, 0.84, v) * (0.05 - (0.15 - 0.03 * ragged) * rim))[..., None]
    # the line itself, a pale thread
    colour = mix(colour, (204, 206, 200), (0.32 + 0.16 * (cx < 0.6)) * step(0.018, 0.008, np.abs(below) * (top(d) - bot(d))) * (d > 1.75))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.8, 2.0, 3.0, 4.0, 4.6, 5.3, 6.0, 7.0], [0.88, 0.95, 1.00, 1.03, 1.03, 1.00, 0.98, 1.00, 1.0])[..., None]
    # A dark line where fins stand on the body.
    colour *= (1 - 0.30 * (arc < 0.020) * (d > 1.76) * (d < 4.76))[..., None]
    colour *= (1 - 0.18 * ((girth - arc) < 0.020) * (d > 3.70) * (d < 4.68))[..., None]
    # the tail runs out into the fin
    colour = mix(colour, (74, 77, 84), 0.85 * step(5.12, 5.50, d + 0.22 * (noise(d * 9, v * 12, 8) - 0.5)))
    # Around the fleshy base of the pectoral fin the skin is dark, more so above it; shadow under the gill cover.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, BLACK, 0.62 * step(1.05, 0.45, np.hypot((d - 1.86) / 0.27, (y - 0.79) / 0.23) + 0.35 * cloud(d, y, 6, 72)))
    colour = mix(colour, SHADE, 0.70 * step(0.36, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.0, k))

    head = paint_head(mask, x, y, d, k, ring, arc, v, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def fall_of_head(d, y):
    """How far down the side of the head a place lies: 0 on the profile, 1 at the throat."""
    high = np.interp(d, [0.10, 0.20, 0.43, 0.82, 1.05, 1.32, 1.58, 1.75], [1.04, 1.14, 1.30, 1.54, 1.66, 1.785, 1.878, 1.93])
    low = np.interp(d, [0.0, 0.45, 0.93, 1.30, 1.75], [0.86, 0.53, 0.38, 0.30, 0.235])
    return np.clip((high - y) / (high - low), 0, 1)


def paint_head(mask, x, y, d, k, ring, arc, fall, xs, ys):
    """Slate, nearly black on crown and snout, the cheek paler with a dull sheen, the throat dirty white."""
    block = blocks(mask, 2)
    bd, by = block(d), block(y)
    head = ramp(fall + 0.07 * (noise(d * 5, y * 6, 11) - 0.5), [0.0, 0.12, 0.28, 0.46, 0.68, 0.84, 1.0],
                [(54, 58, 64), (66, 70, 77), (92, 95, 101), (118, 119, 123), (130, 130, 132), (150, 148, 146), (186, 183, 177)])
    head *= (1 + 0.13 * (noise(bd * 10, by * 10, 12) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    head = mix(head, (62, 65, 72), 0.55 * step(0.60, 0.25, d) * step(0.62, 0.35, fall))
    # the nape is peppered like the shoulder behind it
    head = mix(head, (44, 46, 52), 0.48 * specks(mask, 0.55 * step(1.05, 1.5, d) * step(0.62, 0.30, fall), 4.4, 0.6, 1.5, 16))
    # a faint warm sheen on the cheek
    head = mix(head, (150, 142, 122), 0.30 * step(0.30, 0.08, np.hypot(d - 1.08, y - 0.86) + 0.10 * cloud(d, y, 7, 15)))
    # Two dusky bars run from the eye back and down over the cheek, hardly darker than the rest.
    wobble = 0.050 * cloud(d, y, 9, 18) + 0.025 * cloud(d, y, 4, 24)
    bars = np.zeros(d.shape)
    for path, half in (([(0.76, 1.13), (1.02, 1.10), (1.34, 1.02)], (0.050, 0.070)), ([(0.74, 0.96), (0.98, 0.82), (1.22, 0.68)], (0.036, 0.050))):
        away, share = paintkit.polyline_distance(d, y, path)
        bars = np.maximum(bars, step(0.030, -0.030, away + wobble - np.interp(share, [0, 1], half)))
    head = mix(head, (62, 64, 70), 0.42 * soften(bars, mask))

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - PREOPERCLE
    side = step(2.0, 2.6, k)
    head *= (1 + 0.10 * (ring < PREOPERCLE) * side * step(0.42, 0.05, np.hypot(d - 1.02, y - 0.84)))[..., None]
    head = mix(head, (172, 172, 172), 0.38 * step(2.8, 3.3, k) * step(-0.17, -0.07, behind_edge) * (behind_edge < 0.0) * step(6.7, 6.0, k))
    head = mix(head, SHADE, 0.45 * step(2.6, 3.4, k) * (behind_edge >= 0) * step(1.35, 0.55, behind_edge) * step(6.7, 5.9, k))
    plate = (ring > PREOPERCLE + 1) * side
    head *= (1 + 0.07 * plate * step(0.30, 0.05, np.hypot(d - 1.56, y - 0.92)))[..., None]
    # The gill cover ends in black skin, broadest at its upper corner.
    skin = step(GILL_RING - np.interp(k, [2.2, 3.0, 4.0, 6.0], [0.05, 0.30, 0.12, 0.08]) - 0.12, GILL_RING - np.interp(k, [2.2, 3.0, 4.0, 6.0], [0.05, 0.30, 0.12, 0.08]) + 0.04, ring)
    head = mix(head, BLACK, 0.80 * skin * step(2.2, 2.7, k) * step(6.8, 6.0, k))
    # its flat spine
    head = mix(head, (166, 168, 170), 0.50 * plate * line(d, y, [(1.52, 1.10), (1.65, 1.125)], 0.009, 0.012))

    # The eye sits in a dark socket. Two nostrils before it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (40, 41, 47), 0.62 * step(1.38, 1.14, socket) * (k > 1.2))
    for at, size in (((0.345, 1.130), 0.020), ((0.275, 1.075), 0.015)):
        away = np.hypot(d - at[0], y - at[1])
        head = mix(head, (112, 114, 119), 0.55 * (away < size + 0.017) * (k > 1.0))
        head = mix(head, (20, 21, 25), 0.92 * (away < size) * (k > 1.0))

    # The upper jaw: a dark crease, then the thick rolled lip.
    jaw = ring < MOUTH
    lip = jaw * (k > 4) * (k <= LIP + 0.01)
    head = mix(head, ramp(k, [4.0, 4.35, 4.9, 5.4, 6.0], [(52, 54, 60), (88, 90, 95), (112, 114, 118), (98, 99, 104), (54, 55, 60)]), 0.90 * lip * step(4.0, 3.4, ring))
    head = mix(head, SHADE, 0.60 * jaw * step(0.26, 0.08, np.abs(k - 4.0)) * step(3.3, 2.4, ring))
    # shadow round the maxilla
    return mix(head, SHADE, 0.50 * line(d, y, [(0.31, 0.985), (0.52, 0.890), (0.855, 0.685), (0.760, 0.455)], 0.012, 0.030) * (ring > 0.8))


def paint_jaw(attrs):
    """Grey lip, a dark crease under it, the chin dusky in front and pale towards the throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.6, 1.92, 2.08, 2.5, 3.2, 4.0],
                  [(54, 55, 60), (90, 92, 96), (110, 112, 116), (92, 94, 98), (64, 65, 71), (100, 101, 105), (146, 145, 144), (168, 166, 162)])
    colour *= (1 + 0.10 * (noise(d * 12, k * 3 + x * 6, 21) - 0.5))[..., None]
    return mix(colour, (72, 74, 80), 0.60 * step(0.55, 0.05, d) * step(1.9, 2.2, k))


def paint_maxilla(attrs):
    """The plate: grey, dusky along its upper edge."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.0, 0.16, 0.34, 0.52, 0.80, 1.0], [(70, 72, 78), (92, 94, 99), (120, 121, 125), (130, 131, 134), (122, 123, 126), (72, 73, 78)])
    colour *= (1 + 0.09 * (noise(d * 12, y * 12, 22) - 0.5))[..., None]
    return mix(colour, (142, 143, 146), 0.40 * step(0.64, 0.78, d) * step(0.2, 0.5, v))


def paint_eye(attrs):
    """Dark brown iris with a golden ring round the black pupil, a pale rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(104, 86, 52), (72, 58, 42), (58, 48, 40)])
    colour = np.where((np.abs(radius - 0.585) < 0.060)[..., None], (220, 184, 104), colour)
    colour = np.where((radius <= 0.525)[..., None], (10, 11, 16), colour)
    colour = mix(colour, (30, 38, 58), 0.6 * (radius < 0.52) * step(0.0, -0.40, b))
    colour = np.where((radius > 0.89)[..., None], (142, 138, 124), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.085)[..., None], (240, 243, 244), colour)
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
    """Thirteen slender grey spines; the membrane between them slate with black spots, deeply cut behind each tip."""
    number = m.position * (SPINES - 1) + 1  # of the spine, from 1
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(58, 61, 68), (82, 85, 92), (92, 95, 101), (60, 63, 69)])
    colour *= (1 + 0.14 * (noise(number * 2.4, m.along * 4, 61) - 0.5))[..., None]
    # the small black spots, one or two above each other in every membrane
    for height, size, seed in ((0.34, 0.036, 62), (0.60, 0.032, 63)):
        shift = 0.24 * (paintkit.cell_random(m.cell, 0 * m.cell, seed) - 0.5)
        away = np.hypot((m.across - 0.60) * m.gap, (m.along - height - shift) * 0.24)
        colour = mix(colour, (26, 27, 32), 0.75 * step(size + 0.014, size - 0.012, away) * (number > 1.9) * (paintkit.cell_random(m.cell, 0 * m.cell, seed + 5) > 0.22))
    # the hind half of each membrane lies in the shade of the next spine
    colour *= (1 - 0.12 * step(0.45, 0.95, m.across) - 0.24 * step(0.14, 0.0, m.along))[..., None]
    thick = np.interp(m.along, [0.0, 0.7, 1.0], [0.021, 0.016, 0.010])
    spines = (m.ray < thick) & (m.along <= 1.0)
    spine = ramp(m.along, [0.0, 0.5, 1.0], [(108, 111, 117), (134, 137, 142), (150, 152, 155)])
    colour = np.where(spines[..., None], spine, colour)
    # behind each spine a flag of membrane rises nearly to its tip and falls away towards the next one
    limit = np.interp(m.across, [0.0, 0.14, 0.45, 1.0], [0.97, 0.88, 0.74, 0.68])
    limit = np.where(number > 12, np.interp(m.across, [0, 0.4, 1], [0.95, 0.80, 0.92]), limit)
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, fin, seed, base, middle, edge, ray=(122, 125, 131), strength=0.58, spines=0, notch=0.022):
    """A soft-rayed fin: grey rays over a black membrane."""
    colour = ramp(m.along, [0.0, 0.22, 0.60, 1.0], [base, mix(np.array(base, float), middle, 0.6), middle, edge])
    colour *= (1 + 0.20 * (noise(m.position * 22, m.along * 4, seed) - 0.5) - 0.18 * step(0.10, 0.0, m.along))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0070) & (m.along > 0.55) & m.inside
    strength = strength * np.interp(m.along, [0.0, 0.35, 1.0], [0.35, 0.80, 1.0])
    colour = mix(colour, ray, strength * (m.ray < 0.0098) + 0.6 * strength * (twig & (m.ray >= 0.0098)))
    if spines:
        stout = (m.ray < 0.018) & (m.along <= 1) & (m.position * (m.count - 1) > m.count - 1 - spines + 0.5)
        colour = np.where(stout[..., None], (132, 134, 138), colour)
    colour = mix(colour, (112, 115, 121), 0.45 * (edge_of(p, q, fin) < 0.018))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_anal(m, p, q, fin):
    """Rays run from the last soft one (0) to the first spine (10); the membrane between the three spines is cut."""
    colour, alpha = paint_soft(m, p, q, fin, 84, (118, 119, 122), (66, 68, 75), (46, 48, 54), spines=3)
    number = m.position * (m.count - 1)
    cut = 1 - 0.26 * np.sin(np.pi * m.across) * (number > 7)
    return colour, alpha & (m.along <= cut)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, p, q, fin, 81, (72, 75, 82), (54, 57, 64), (42, 44, 51)),
    "anal": paint_anal,
    "caudal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 87, (74, 77, 84), (54, 57, 64), (40, 42, 49)),
    "pectoral": lambda m, p, q, fin: paint_soft(m, p, q, fin, 71, (78, 80, 86), (58, 61, 68), (44, 46, 53), strength=0.66, notch=0.05),
    "pelvic": lambda m, p, q, fin: paint_soft(m, p, q, fin, 90, (164, 162, 158), (112, 113, 116), (56, 58, 64), ray=(176, 176, 174), notch=0.05),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (158, 128, 128)), ("gills", (44, 31, 34))):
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
    flop.track("root", "position", lambda phase: (0, -0.54 + 0.28 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.07)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
