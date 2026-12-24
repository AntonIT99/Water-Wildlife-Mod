"""Canary rockfish (Sebastes pinniger): model, texture and animations.

    python tools/species/canary_rockfish.py            writes the three asset files
    python tools/species/canary_rockfish.py --layout   writes a texture that shows the layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the tip of the
lower jaw to the tips of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are the mean of a fish photographed alive under water
and a freshly caught one, both flat from the side, colours and fins checked on three larger adults: head 28 % of the
total length, greatest depth 29 %, tail stalk 9 %, dorsal fin from 28 to 76 %, anal fin from 59 to 74 %.
Only young fish have the black blotch in the spiny dorsal fin; it is gone at this size.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "canary_rockfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 57        # texels per unit: a texel is about 1.1 mm of fish
EYE_DENSITY = 92
LENGTH = 7.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.50, 2.020, 0.320, 0.545),
    (2.00, 2.190, 0.232, 0.562),
    (2.40, 2.262, 0.202, 0.560),
    (2.85, 2.280, 0.200, 0.540),
    (3.45, 2.225, 0.235, 0.482),
    (4.20, 2.020, 0.345, 0.385),
    (4.80, 1.735, 0.510, 0.275),
    (5.40, 1.425, 0.672, 0.180),
    (5.70, 1.350, 0.705, 0.138),
    (6.00, 1.345, 0.700, 0.104),
    (6.55, 1.345, 0.700, 0.104),
])
JOINTS = (4.20, 5.40, 6.00)         # body | rear | tail | caudal fin
AXIS = 1.022                        # height of the middle of the tail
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
    [(0.213, 0.000, 1.279), (0.157, 0.000, 1.241), (0.117, 0.000, 1.197), (0.095, 0.000, 1.153),
     (0.095, 0.000, 1.119), (0.027, 0.000, 1.080), (0.044, 0.000, 1.000), (0.179, 0.000, 1.029)],
    [(0.337, 0.000, 1.370), (0.332, 0.099, 1.347), (0.309, 0.165, 1.287), (0.281, 0.204, 1.170),
     (0.270, 0.220, 1.080), (0.191, 0.259, 0.994), (0.219, 0.237, 0.898), (0.326, 0.000, 0.949)],
    [(0.484, 0.000, 1.494), (0.484, 0.116, 1.465), (0.472, 0.220, 1.390), (0.456, 0.314, 1.040),
     (0.472, 0.345, 0.921), (0.450, 0.383, 0.830), (0.467, 0.358, 0.716), (0.484, 0.000, 0.813)],
    [(0.922, 0.000, 1.751), (0.922, 0.165, 1.720), (0.922, 0.330, 1.572), (0.900, 0.446, 0.983),
     (0.889, 0.471, 0.779), (0.878, 0.471, 0.637), (0.844, 0.436, 0.529), (0.878, 0.000, 0.631)],
    # behind the corner of the mouth: the last points are the throat
    [(1.181, 0.000, 1.869), (1.181, 0.189, 1.838), (1.159, 0.387, 1.679), (1.114, 0.504, 1.108),
     (1.147, 0.530, 0.790), (1.091, 0.504, 0.575), (1.012, 0.354, 0.438), (0.956, 0.000, 0.410)],
    # edge of the preopercle, then the crease behind it
    [(1.485, 0.000, 2.011), (1.485, 0.207, 1.979), (1.440, 0.429, 1.804), (1.384, 0.532, 1.222),
     (1.508, 0.568, 0.858), (1.519, 0.541, 0.586), (1.406, 0.385, 0.384), (1.260, 0.000, 0.350)],
    [(1.530, 0.000, 2.031), (1.530, 0.209, 1.999), (1.485, 0.435, 1.821), (1.423, 0.530, 1.227),
     (1.547, 0.546, 0.861), (1.558, 0.519, 0.588), (1.440, 0.376, 0.376), (1.288, 0.000, 0.342)],
    # edge of the gill cover with its flat point, high up
    [(1.778, 0.000, 2.135), (1.778, 0.222, 2.093), (1.890, 0.457, 1.878), (2.045, 0.550, 1.440),
     (1.924, 0.570, 0.938), (1.778, 0.543, 0.609), (1.597, 0.387, 0.327), (1.417, 0.000, 0.314)],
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
    end[:, 2] += (0.08, 0.13, 0.19, 0.23, 0.24, 0.21, 0.15, 0.08)
    return [
        *head,
        shoulder,
        section([2.28, 2.28, 2.34, 2.46, 2.46, 2.34, 2.19, 2.10], BODY_SHAPE),
        section([2.90, 2.90, 2.92, 2.96, 2.97, 2.92, 2.86, 2.84], BODY_SHAPE),
        section(3.54, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.80, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 7, 12, 14, 15
MOUTH = 4       # the first ring behind the mouth
EYE = dict(d=0.700, y=1.265, radius=0.198)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (377, 1), "pectoral": (377, 133), "dorsal_1": (2, 158), "dorsal_2": (162, 158), "anal": (280, 186),
          "pelvic": (280, 156), "jaw": (440, 54), "maxilla": (468, 2), "eye": (4, 4), "mouth": (484, 116), "gills": (496, 116)}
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
    # One dorsal fin in two parts, which share the last spine: thirteen long spines, falling to a shallow
    # notch, then the soft part, highest in front.
    bases = np.linspace(2.00, JOINTS[0], SPINES)
    lengths = [0.27, 0.50, 0.67, 0.76, 0.78, 0.76, 0.71, 0.65, 0.58, 0.51, 0.45, 0.39, 0.46]
    angles = np.radians([12, 17, 22, 26, 30, 33, 36, 38, 40, 42, 43, 44, 42])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(4.66, 2.44), (4.86, 2.57), (5.03, 2.60), (5.20, 2.53), (5.40, 2.31), (5.56, 2.05), (5.66, 1.78), (5.68, 1.58), (5.59, 1.47)], 14)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(4.32, 5.42, 14), soft))]
    # Three spines, the second stout; the soft rays run out into a sharp point, behind which the edge
    # rises straight up.
    bases = np.concatenate([[4.24, 4.32, 4.40], np.linspace(4.50, 5.30, 8)])
    tips = [(4.46, 0.13), (4.78, -0.04), (4.93, -0.06), (5.10, -0.17), (5.31, -0.28), (5.52, -0.38), (5.54, -0.18), (5.53, 0.03), (5.50, 0.23), (5.46, 0.41), (5.40, 0.55)]
    anal = [((b, float(bot(b))), t) for b, t in zip(bases, tips)]

    # Tail fin: slightly forked, the corners pointed.
    half = along_contour([(6.93, 0.0), (6.95, 0.25), (7.01, 0.50), (7.10, 0.76), (LENGTH, 0.99), (7.15, 1.03), (7.02, 0.97), (6.80, 0.83)], 9)
    half[6] = (LENGTH, 1.00)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    tips[8] = (tips[8][0], AXIS + 0.03)  # a level ray would show as a ruled line
    caudal = [((6.06, AXIS + 0.290 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a big broad fan, its lower rays thick.
    tips = along_contour([(0.98, 0.50), (1.24, 0.48), (1.43, 0.35), (1.50, 0.15), (1.46, -0.07), (1.34, -0.28), (1.15, -0.45), (0.92, -0.56), (0.68, -0.58), (0.50, -0.51)], 16)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.20, -0.20, 16), tips)]
    tips = [(1.08, 0.17), (1.27, 0.09), (1.24, -0.06), (1.10, -0.20), (0.90, -0.28), (0.66, -0.28)]
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.09, -0.09, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 6, 8, 10, 12], embed=0.18),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 8, 11, 14], embed=0.13),
        "anal": Fin(anal[::-1], [0, 3, 5, 8, 10], embed=0.12),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.15),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15], embed=0.10),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.09),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.515, 0.700, z(2.130)])
PECTORAL_ALONG = unit([0.60, -0.04, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.26, 1, 0.12]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.230, 0.250, z(2.420)])
PELVIC_ALONG = unit([0.32, -0.42, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.50, 0.85, 0]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its lower edge, side of the chin, middle of the chin.
JAW = [
    [(0.135, 0.000, 0.960), (0.039, 0.000, 1.034), (0.000, 0.000, 0.949), (0.039, 0.000, 0.881),
     (0.101, 0.000, 0.836)],
    [(0.247, 0.000, 0.881), (0.169, 0.220, 0.951), (0.113, 0.260, 0.847), (0.186, 0.187, 0.756),
     (0.242, 0.000, 0.716)],
    [(0.495, 0.000, 0.722), (0.461, 0.350, 0.785), (0.444, 0.387, 0.677), (0.495, 0.288, 0.592),
     (0.518, 0.000, 0.565)],
    [(1.080, 0.000, 0.540), (0.956, 0.405, 0.556), (0.968, 0.449, 0.497), (1.080, 0.361, 0.425),
     (1.074, 0.000, 0.391)],
]
JAW_PIVOT = np.array([0.0, 0.563, z(0.990)])

# The maxilla, the broad plate over the corner of the mouth, which ends below the hind edge of the eye:
# upper edge, lower edge, how far it stands out.
MAXILLA = [((0.337, 1.057), (0.360, 0.994), 0.010), ((0.574, 0.949), (0.540, 0.796), 0.036), ((0.934, 0.728), (0.830, 0.556), 0.036)]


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
    model.bone("root", None, (0, 1.15, 0))
    body = model.bone("body", "root", (0, 1.15, z(2.5)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.00), z(2.00)))
    model.bone("dorsal_fin_2", "rear", (0, top(4.20), z(4.20)))
    model.bone("anal_fin", "rear", (0, bot(4.24), z(4.24)))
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
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.04)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0155)
    return model, parts


JAW_CENTRES = [(0.0, (ring[1][2] + ring[4][2]) / 2) for ring in JAW]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The skin between the orange, from the back to the belly: grey, pale grey, white with a touch of pink.
GROUND = ([0.00, 0.12, 0.30, 0.50, 0.70, 0.84, 1.00],
          [(158, 134, 122), (182, 162, 150), (204, 190, 180), (216, 202, 192), (228, 212, 200), (240, 226, 216), (246, 236, 228)])
ORANGE = ([0.00, 0.14, 0.40, 0.65, 0.85, 1.00],
          [(204, 86, 28), (224, 102, 28), (242, 126, 34), (248, 140, 46), (248, 160, 80), (244, 180, 124)])
STRIPE, SHADE = (240, 112, 26), (112, 44, 28)
BAND = (228, 218, 214)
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
LATERAL = ([1.80, 2.00, 2.50, 3.00, 3.50, 4.00, 4.50, 5.00, 5.50, 6.10], [0.215, 0.235, 0.285, 0.345, 0.390, 0.435, 0.470, 0.488, 0.495, 0.505])
# Places on the back where the orange is thin: d, share of the depth, half length, half height.
WINDOWS = [(2.42, 0.120, 0.230, 0.110), (3.20, 0.060, 0.120, 0.060), (4.12, 0.130, 0.220, 0.120), (4.95, 0.110, 0.140, 0.100), (5.75, 0.200, 0.120, 0.200)]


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


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    v = np.where(ring <= GILL_RING, fall_of_head(d, y), np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1))

    colour = ramp(v + 0.05 * (noise(d * 2, v * 5, 1) - 0.5), *GROUND)
    orange = ramp(v + 0.06 * (noise(d * 2, v * 5, 2) - 0.5), *ORANGE)
    below = (v - np.interp(d, *LATERAL)) * (top(d) - bot(d))  # the lateral line, in units

    # Orange covers most of back and flank in ragged patches, drawn out along the body. It thins out in a few
    # places on the back and dissolves into small flecks towards the white belly.
    cover = np.interp(v, [0.0, 0.15, 0.40, 0.58, 0.70, 0.80, 0.90], [0.70, 0.64, 0.58, 0.55, 0.45, 0.24, 0.0])
    for at, share, long, high in WINDOWS:
        cover = cover - 0.30 * step(1.25, 0.35, np.hypot((d - at) / long, (v - share) / high) + 0.45 * cloud(d, arc, 9, 62))
    large, small = cloud(d * 0.62, arc, 11, 63), cloud(d * 0.80, arc, 4.2, 66)
    patches = soften(np.where(mask, step(0.40, 0.58, cover + 0.44 * large + 0.52 * small), 0), mask)
    colour = mix(colour, orange, 0.30 * step(0.95, 0.70, v))  # even between the patches the skin is flushed
    colour = mix(colour, orange, 0.94 * patches)
    # dusky mottling on the back, over the orange
    dusk = soften(np.where(mask, step(0.10, 0.42, cloud(d * 0.8, arc, 7, 67) + 0.5 * cloud(d, arc, 3.6, 68)), 0), mask)
    colour = mix(colour, (134, 84, 62), 0.46 * dusk * step(0.44, 0.10, v))
    # the clear pale band along the lateral line, with ragged edges
    half = np.interp(d, [1.9, 2.6, 3.4, 5.0, 6.0], [0.045, 0.070, 0.090, 0.075, 0.055])
    band = step(0.022, -0.022, np.abs(below) - half + 0.055 * cloud(d, arc, 6, 69)) * step(1.95, 2.5, d) * step(6.25, 5.9, d)
    colour = mix(colour, BAND, 0.88 * soften(np.where(mask, band, 0), mask))

    # Scales, each a little darker along its hind edge.
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    cx, cy = along - np.floor(along), ys / SCALE[1] - row
    rim = step(0.40, 0.76, np.hypot(cx - 0.28, (cy - 0.5) * 0.95))
    colour *= (1 + step(0.97, 0.80, v) * (0.035 - (0.10 - 0.05 * band) * rim))[..., None]
    # the line itself, a fine thread
    colour = mix(colour, (196, 176, 170), (0.30 + 0.30 * (cx < 0.5)) * step(0.018, 0.008, np.abs(below)) * (d > 2.0) * (d < 6.1))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.8, 2.0, 3.0, 4.0, 4.6, 5.3, 6.0, 7.0], [0.88, 0.95, 1.00, 1.03, 1.03, 1.00, 0.98, 1.00, 1.0])[..., None]
    # A dark line where fins stand on the body.
    colour *= (1 - 0.26 * (arc < 0.020) * (d > 2.00) * (d < 5.44))[..., None]
    colour *= (1 - 0.14 * ((girth - arc) < 0.020) * (d > 4.22) * (d < 5.34))[..., None]
    # the tail runs out into the fin
    colour = mix(colour, (238, 124, 34), 0.90 * step(5.85, 6.22, d + 0.22 * (noise(d * 9, v * 12, 8) - 0.5) - 0.10 * band))
    # An orange patch over the base of the pectoral fin; shadow under the gill cover.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, STRIPE, 0.85 * step(1.05, 0.75, np.hypot((d - 2.24) / 0.20, (y - 0.98) / 0.17) + 0.35 * cloud(d, y, 6, 72)))
    colour = mix(colour, SHADE, 0.62 * step(0.32, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.0, k))

    head = paint_head(mask, x, y, d, k, ring, arc, v, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def fall_of_head(d, y):
    """How far down the side of the head a place lies: 0 on the profile, 1 at the throat."""
    high = np.interp(d, [0.10, 0.225, 0.484, 0.92, 1.18, 1.485, 1.78, 2.00], [1.15, 1.28, 1.49, 1.75, 1.87, 2.01, 2.135, 2.19])
    low = np.interp(d, [0.0, 0.51, 1.05, 1.46, 2.00], [0.95, 0.575, 0.405, 0.315, 0.232])
    return np.clip((high - y) / (high - low), 0, 1)


# The three bright stripes that run back from the eye, and patches on crown and nape: path, half width at both ends.
STRIPES = [([(0.90, 1.36), (1.22, 1.32), (1.58, 1.34), (1.98, 1.45)], (0.050, 0.100)),
           ([(0.86, 1.15), (1.10, 1.02), (1.36, 0.84), (1.62, 0.66)], (0.058, 0.082)),
           ([(0.70, 1.05), (0.90, 0.93), (1.12, 0.72)], (0.034, 0.050))]
CROWN = [([(0.80, 1.55), (1.06, 1.68)], (0.055, 0.050)), ([(1.22, 1.76), (1.46, 1.66)], (0.070, 0.050)), ([(1.55, 1.90), (1.92, 1.72)], (0.085, 0.080))]


def paint_head(mask, x, y, d, k, ring, arc, fall, xs, ys):
    """Orange-red crown and snout, the cheek pale grey flushed with orange, crossed by the stripes, the throat white."""
    block = blocks(mask, 2)
    bd, by = block(d), block(y)
    head = ramp(fall + 0.07 * (noise(d * 5, y * 6, 11) - 0.5), [0.0, 0.12, 0.28, 0.46, 0.68, 0.84, 1.0],
                [(206, 92, 46), (212, 106, 62), (222, 142, 104), (226, 166, 134), (232, 184, 158), (240, 208, 190), (246, 230, 220)])
    head *= (1 + 0.09 * (noise(bd * 10, by * 10, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    head = mix(head, (222, 116, 76), 0.55 * step(0.62, 0.25, d) * step(0.75, 0.45, fall))
    # the crown is mottled like the back behind it
    pale = soften(np.where(mask, step(0.05, 0.40, cloud(d, arc, 8, 19) + 0.6 * cloud(d, arc, 4.2, 20)), 0), mask)
    head = mix(head, (196, 160, 140), 0.55 * pale * step(0.85, 1.30, d) * step(0.34, 0.16, fall))
    # grey shows through in soft clouds
    head = mix(head, (212, 190, 178), 0.55 * step(0.0, 0.35, cloud(d, y, 9, 17)) * step(0.10, 0.25, fall) * step(0.7, 1.0, d))
    wobble = 0.040 * cloud(d, y, 8, 18) + 0.022 * cloud(d, y, 4, 24)
    for paths, tone, strength in ((CROWN, (206, 80, 26), 0.75), (STRIPES, STRIPE, 0.94)):
        marks = np.zeros(d.shape)
        for path, half in paths:
            away, share = paintkit.polyline_distance(d, y, path)
            marks = np.maximum(marks, step(0.014, -0.014, away + wobble - np.interp(share, [0, 1], half)))
        head = mix(head, tone, strength * soften(np.where(mask, marks, 0), mask) * (k > 0.6))

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - PREOPERCLE
    side = step(2.0, 2.6, k)
    head *= (1 + 0.06 * (ring < PREOPERCLE) * side * step(0.46, 0.05, np.hypot(d - 1.15, y - 0.95)))[..., None]
    head = mix(head, (250, 214, 190), 0.40 * step(2.8, 3.3, k) * step(-0.17, -0.07, behind_edge) * (behind_edge < 0.0) * step(6.7, 6.0, k))
    head = mix(head, SHADE, 0.42 * step(2.6, 3.4, k) * (behind_edge >= 0) * step(1.35, 0.55, behind_edge) * step(6.7, 5.9, k))
    plate = (ring > PREOPERCLE + 1) * side
    head *= (1 + 0.05 * plate * step(0.34, 0.05, np.hypot(d - 1.76, y - 1.02)))[..., None]
    # The gill cover ends in a seam of pink skin, broadest at its upper corner.
    seam = np.interp(k, [2.2, 3.0, 4.0, 6.0], [0.05, 0.22, 0.12, 0.10])
    skin = step(GILL_RING - seam - 0.12, GILL_RING - seam + 0.04, ring)
    head = mix(head, (226, 128, 100), 0.60 * skin * step(2.2, 2.7, k) * step(6.8, 6.0, k))
    # its flat spine
    head = mix(head, (250, 208, 172), 0.60 * plate * line(d, y, [(1.76, 1.40), (1.93, 1.440)], 0.010, 0.013))

    # Two nostrils before the eye, which sits in a darker socket.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (170, 72, 38), 0.60 * step(1.36, 1.14, socket) * (k > 1.2))
    for at, size in (((0.405, 1.285), 0.022), ((0.320, 1.215), 0.017)):
        away = np.hypot(d - at[0], y - at[1])
        head = mix(head, (240, 160, 124), 0.55 * (away < size + 0.019) * (k > 1.0))
        head = mix(head, (92, 36, 26), 0.92 * (away < size) * (k > 1.0))

    # The upper jaw: a dark crease, then the thick rolled lip.
    jaw = ring < MOUTH
    lip = jaw * (k > 4) * (k <= LIP + 0.01)
    head = mix(head, ramp(k, [4.0, 4.35, 4.9, 5.4, 6.0], [(168, 78, 54), (220, 130, 100), (238, 162, 132), (226, 138, 108), (160, 74, 56)]), 0.90 * lip * step(4.0, 3.4, ring))
    head = mix(head, SHADE, 0.50 * jaw * step(0.26, 0.08, np.abs(k - 4.0)) * step(3.3, 2.4, ring))
    # shadow round the maxilla
    outline = [(a[0] - 0.01, a[1] + 0.035) if i == 0 else (a[0] + 0.015, a[1] + 0.02) for i, (a, _, _) in enumerate(MAXILLA)] + [(MAXILLA[2][1][0] + 0.017, MAXILLA[2][1][1] - 0.022)]
    return mix(head, SHADE, 0.42 * line(d, y, outline, 0.014, 0.034) * (ring > 0.8))


def paint_jaw(attrs):
    """Orange-pink lip, a dark crease under it, the chin smooth, flushed in front and white towards the throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.6, 1.92, 2.08, 2.5, 3.2, 4.0],
                  [(164, 76, 56), (220, 132, 102), (238, 160, 130), (222, 134, 104), (182, 96, 72), (232, 172, 146), (242, 208, 190), (246, 222, 210)])
    colour *= (1 + 0.07 * (noise(d * 12, k * 3 + x * 6, 21) - 0.5))[..., None]
    return mix(colour, (226, 124, 84), 0.60 * step(0.62, 0.05, d) * step(1.9, 2.2, k))


def paint_maxilla(attrs):
    """The plate: salmon, darker along its edges."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.0, 0.16, 0.34, 0.52, 0.80, 1.0], [(186, 92, 62), (220, 124, 88), (238, 154, 118), (240, 166, 132), (232, 148, 114), (184, 92, 64)])
    colour *= (1 + 0.07 * (noise(d * 12, y * 12, 22) - 0.5))[..., None]
    return mix(colour, (246, 188, 158), 0.45 * step(0.70, 0.88, d) * step(0.2, 0.5, v))


def paint_eye(attrs):
    """Bronze iris, orange above, with a pale gold ring round the large black pupil, a rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(160, 146, 128), (150, 116, 80), (190, 86, 36)])
    colour = np.where((np.abs(radius - 0.605) < 0.060)[..., None], (246, 218, 150), colour)
    colour = np.where((radius <= 0.545)[..., None], (12, 12, 16), colour)
    colour = mix(colour, (30, 38, 58), 0.6 * (radius < 0.54) * step(0.0, -0.40, b))
    colour = np.where((radius > 0.89)[..., None], (104, 58, 40), colour)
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
    """Thirteen pale spines; the membrane between them orange, deeply cut behind each tip."""
    number = m.position * (SPINES - 1) + 1  # of the spine, from 1
    colour = ramp(m.along, [0.0, 0.30, 0.70, 1.0], [(222, 112, 44), (238, 134, 48), (236, 122, 40), (214, 96, 40)])
    colour *= (1 + 0.12 * (noise(number * 2.4, m.along * 4, 61) - 0.5))[..., None]
    # a paler flush in the lower part of each membrane, before the next spine
    colour = mix(colour, (246, 184, 128), 0.45 * step(0.45, 0.10, np.hypot((m.across - 0.55) * 0.8, m.along - 0.36)))
    # the hind half of each membrane lies in the shade of the next spine
    colour *= (1 - 0.10 * step(0.45, 0.95, m.across) - 0.20 * step(0.14, 0.0, m.along))[..., None]
    thick = np.interp(m.along, [0.0, 0.7, 1.0], [0.023, 0.018, 0.011])
    spines = (m.ray < thick) & (m.along <= 1.0)
    spine = ramp(m.along, [0.0, 0.5, 1.0], [(238, 160, 112), (248, 196, 160), (250, 214, 188)])
    colour = np.where(spines[..., None], spine, colour)
    # behind each spine a flag of membrane rises nearly to its tip and falls away towards the next one
    limit = np.interp(m.across, [0.0, 0.14, 0.45, 1.0], [0.97, 0.88, 0.74, 0.68])
    limit = np.where(number > 12, np.interp(m.across, [0, 0.4, 1], [0.95, 0.80, 0.92]), limit)
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, fin, seed, base, middle, edge, ray=(250, 178, 84), strength=0.60, spines=0, notch=0.022, rim=(226, 120, 52)):
    """A soft-rayed fin: yellow-orange rays over an orange membrane."""
    colour = ramp(m.along, [0.0, 0.22, 0.60, 1.0], [base, mix(np.array(base, float), middle, 0.6), middle, edge])
    colour *= (1 + 0.14 * (noise(m.position * 22, m.along * 4, seed) - 0.5) - 0.14 * step(0.10, 0.0, m.along))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0078) & (m.along > 0.55) & m.inside
    strength = strength * np.interp(m.along, [0.0, 0.35, 1.0], [0.45, 0.85, 1.0])
    colour = mix(colour, ray, strength * (m.ray < 0.0108) + 0.6 * strength * (twig & (m.ray >= 0.0108)))
    if spines:
        stout = (m.ray < 0.020) & (m.along <= 1) & (m.position * (m.count - 1) > m.count - 1 - spines + 0.5)
        colour = np.where(stout[..., None], (250, 222, 204), colour)
    colour = mix(colour, rim, 0.50 * (edge_of(p, q, fin) < 0.020))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_anal(m, p, q, fin):
    """Rays run from the last soft one (0) to the first spine (10); the membrane between the three spines is cut."""
    colour, alpha = paint_soft(m, p, q, fin, 84, (244, 176, 128), (238, 128, 40), (232, 112, 34), spines=3)
    number = m.position * (m.count - 1)
    colour = mix(colour, (248, 214, 192), 0.55 * step(7.0, 8.2, number) * (m.ray >= 0.020))  # pale along the front edge
    cut = 1 - 0.26 * np.sin(np.pi * m.across) * (number > 7)
    return colour, alpha & (m.along <= cut)


def paint_pelvic(m, p, q, fin):
    """Orange with a white front edge."""
    colour, alpha = paint_soft(m, p, q, fin, 90, (246, 190, 148), (240, 134, 48), (234, 114, 34), notch=0.04)
    return mix(colour, (250, 226, 210), 0.80 * step(0.16, 0.05, m.position)), alpha


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, p, q, fin, 81, (234, 126, 46), (246, 148, 44), (246, 156, 46)),
    "anal": paint_anal,
    "caudal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 87, (240, 128, 38), (246, 136, 36), (242, 130, 36), rim=(196, 112, 56)),
    "pectoral": lambda m, p, q, fin: paint_soft(m, p, q, fin, 71, (240, 148, 92), (240, 138, 66), (238, 126, 46), ray=(252, 196, 142), strength=0.68, notch=0.06),
    "pelvic": paint_pelvic,
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (214, 164, 152)), ("gills", (92, 38, 32))):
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
    flop.track("root", "position", lambda phase: (0, -0.59 + 0.31 * max(0.0, -curl(phase)), 0))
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
