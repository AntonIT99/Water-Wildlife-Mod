"""Tambaqui (Colossoma macropomum): model, texture and animations.

    python tools/species/tambaqui.py            writes the three asset files
    python tools/species/tambaqui.py --layout   writes a texture that shows the layout instead

An adult of 70 cm total length at real size: 16 units to the block, so 11.2 units from the lips to the
tips of the tail fin. Lengths below are `d`, units behind the lips; heights are `y` above the entity's
origin, with the belly at 0.2. Where the fins stand is measured on a photograph of an adult seen from the
side: head 26 % of the total length, dorsal fin from 44 to 60 %, anal fin from 60 to 73 %. That fish lies
flat on the ground, so its depth is taken from living ones: 40 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "tambaqui"
WIDTH, HEIGHT = 1024, 512
DENSITY = 72        # texels per unit: a texel is about 0.9 mm of fish
EYE_DENSITY = 100
LENGTH = 11.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.80, 4.120, 0.900, 0.855),
    (2.50, 4.450, 0.620, 0.885),
    (3.00, 4.590, 0.440, 0.900),
    (3.50, 4.680, 0.310, 0.900),
    (4.00, 4.725, 0.230, 0.890),
    (4.40, 4.740, 0.200, 0.870),
    (4.95, 4.720, 0.215, 0.825),
    (5.45, 4.600, 0.260, 0.770),
    (6.20, 4.215, 0.390, 0.665),
    (6.95, 3.800, 0.735, 0.530),
    (7.65, 3.460, 1.310, 0.400),
    (8.35, 3.175, 1.960, 0.285),
    (8.90, 3.095, 2.060, 0.225),
    (9.45, 3.170, 1.990, 0.155),
    (10.20, 3.170, 1.990, 0.155),
])
JOINTS = (5.45, 8.35, 9.45)         # body | rear | tail | caudal fin
AXIS = 2.58                         # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.38, 0.026), (0.70, 0.105), (0.92, 0.240), (1.00, 0.44), (0.96, 0.65), (0.77, 0.835), (0.43, 0.960)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.140), (0.92, 0.290), (1.00, 0.48), (0.95, 0.67), (0.76, 0.835), (0.43, 0.955)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides. On rings 0 to 3 the upper jaw has a crease (4), a rolled lip (5) and the lip's lower edge
# (6); the palate behind it is vaulted. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.330, 0.000, 3.050), (0.235, 0.000, 2.960), (0.155, 0.000, 2.855), (0.095, 0.000, 2.740), (0.070, 0.000, 2.630),
     (0.000, 0.000, 2.525), (0.045, 0.000, 2.410), (0.160, 0.000, 2.425), (0.260, 0.000, 2.440)],
    [(0.430, 0.000, 3.125), (0.400, 0.190, 3.080), (0.330, 0.325, 2.960), (0.265, 0.390, 2.780), (0.240, 0.405, 2.625),
     (0.165, 0.405, 2.510), (0.205, 0.370, 2.380), (0.280, 0.190, 2.410), (0.360, 0.000, 2.420)],
    [(0.620, 0.000, 3.265), (0.610, 0.220, 3.215), (0.560, 0.415, 3.045), (0.500, 0.525, 2.720), (0.480, 0.550, 2.550),
     (0.410, 0.570, 2.445), (0.430, 0.535, 2.325), (0.460, 0.265, 2.355), (0.500, 0.000, 2.350)],
    [(0.780, 0.000, 3.385), (0.780, 0.240, 3.330), (0.760, 0.485, 3.080), (0.735, 0.640, 2.530), (0.710, 0.650, 2.450),
     (0.640, 0.665, 2.360), (0.640, 0.635, 2.255), (0.690, 0.315, 2.290), (0.720, 0.000, 2.300)],
    # behind the corner of the mouth: the last points are the throat
    [(1.270, 0.000, 3.755), (1.270, 0.280, 3.695), (1.260, 0.580, 3.290), (1.260, 0.740, 2.420), (1.240, 0.790, 2.080),
     (1.140, 0.760, 1.820), (1.010, 0.615, 1.590), (0.950, 0.350, 1.510), (0.910, 0.000, 1.490)],
    # edge of the preopercle, then the crease behind it
    [(1.750, 0.000, 4.080), (1.750, 0.320, 4.010), (1.740, 0.665, 3.540), (1.720, 0.835, 2.680), (1.820, 0.900, 2.120),
     (1.740, 0.880, 1.650), (1.500, 0.705, 1.330), (1.300, 0.390, 1.235), (1.220, 0.000, 1.240)],
    [(1.820, 0.000, 4.120), (1.820, 0.325, 4.050), (1.810, 0.675, 3.570), (1.785, 0.835, 2.690), (1.890, 0.860, 2.125),
     (1.810, 0.835, 1.645), (1.560, 0.675, 1.310), (1.350, 0.385, 1.205), (1.270, 0.000, 1.210)],
    # the gill cover: its bulge, then its edge
    [(2.220, 0.000, 4.330), (2.220, 0.340, 4.255), (2.220, 0.715, 3.740), (2.270, 0.900, 2.860), (2.420, 0.950, 2.200),
     (2.340, 0.925, 1.620), (2.000, 0.740, 1.150), (1.680, 0.410, 0.980), (1.550, 0.000, 1.040)],
    [(2.480, 0.000, 4.440), (2.480, 0.350, 4.365), (2.510, 0.745, 3.860), (2.790, 0.915, 2.980), (2.960, 0.940, 2.250),
     (2.820, 0.925, 1.590), (2.360, 0.760, 1.060), (1.960, 0.420, 0.840), (1.800, 0.000, 0.900)],
]
STEP = (0.0, 0.0, 0.0, 0.070, 0.095, 0.095, 0.075, 0.035, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.008 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.02
    end[:, 2] += (0.16, 0.24, 0.34, 0.42, 0.45, 0.42, 0.34, 0.24, 0.16)
    return [
        *head,
        shoulder,
        section([3.20, 3.20, 3.22, 3.42, 3.62, 3.48, 3.12, 2.80, 2.70], BODY_SHAPE),
        section([4.40, 4.40, 4.40, 4.44, 4.52, 4.48, 4.36, 4.20, 4.15], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(6.20, BODY_SHAPE),
        section(6.95, BODY_SHAPE),
        section(7.65, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(8.90, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 5, 8, 12, 16, 18
EYE = dict(d=1.000, y=2.700, radius=0.215)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (742, 2), "anal": (572, 326), "dorsal": (740, 352), "pectoral": (150, 440), "pelvic": (300, 440), "jaw": (2, 350),
          "adipose": (900, 2), "eye": (4, 4), "mouth": (1012, 370), "gills": (1012, 380)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL, ANAL = (4.98, 6.74), (6.72, 8.16)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Short-based and laid back; its front rays are the longest.
    tips = along_contour([(6.00, 5.30), (6.34, 5.47), (6.62, 5.46), (6.86, 5.28), (7.04, 5.02), (7.14, 4.62), (7.14, 4.24), (7.05, 3.98)], 16)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(*DORSAL, 16), tips)]
    # A long front lobe, then an edge that slants up to the tail stalk.
    tips = along_contour([(7.30, -0.18), (7.58, -0.48), (7.84, -0.56), (8.06, -0.42), (8.24, -0.02), (8.42, 0.50), (8.60, 1.00), (8.74, 1.36), (8.74, 1.60)], 23)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(*ANAL, 23), tips)]

    # Tail fin: large, forked to about a third, both lobes broad and rounded.
    half = along_contour([(10.48, 0.0), (10.60, 0.38), (10.82, 0.84), (11.00, 1.24), (11.13, 1.55), (LENGTH, 1.82), (11.14, 1.98), (10.98, 2.05), (10.78, 2.01), (10.55, 1.88), (10.30, 1.70), (10.04, 1.42)], 12)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((9.52, AXIS + 0.57 * s), t) for s, t in zip(np.linspace(-1, 1, 23), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.56, 0.24), (1.70, 0.16), (1.72, 0.02), (1.58, -0.13), (1.34, -0.25), (1.02, -0.33), (0.72, -0.34)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.17, -0.17, 13), tips)]
    tips = along_contour([(1.04, 0.28), (1.18, 0.22), (1.22, 0.06), (1.12, -0.12), (0.92, -0.26), (0.66, -0.30)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.12, -0.12, 7), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 8, 11, 13, 15], embed=0.18),
        "anal": Fin(anal[::-1], [0, 3, 7, 12, 16, 19, 22], embed=0.18),
        "caudal": Fin(caudal, [0, 3, 6, 11, 16, 19, 22], embed=0.20),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.12),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], embed=0.12),
    }


# The adipose fin on the plane of symmetry: front foot, top, rear corner, rear foot; it is a wedge, thick at the foot.
ADIPOSE = [(7.74, 3.36), (8.08, 3.66), (8.40, 3.62), (8.42, 3.40), (8.24, 3.16)]
ADIPOSE_FOOT, ADIPOSE_HALF = (8.00, 3.24), 0.085


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.750, 1.250, z(2.74)])
PECTORAL_ALONG = unit([0.42, -0.20, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.360, 0.330, z(4.12)])
PELVIC_ALONG = unit([0.24, -0.36, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, 0.70, 0]), PELVIC_ALONG))

# The lower jaw: a deep, broad trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of
# the floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.300, 0.000, 2.320), (0.110, 0.000, 2.420), (0.015, 0.000, 2.300), (0.035, 0.000, 2.170), (0.075, 0.000, 2.040), (0.190, 0.000, 1.880)],
    [(0.340, 0.000, 2.260), (0.225, 0.345, 2.390), (0.160, 0.400, 2.265), (0.185, 0.380, 2.125), (0.245, 0.330, 1.940), (0.350, 0.000, 1.780)],
    [(0.500, 0.000, 2.140), (0.440, 0.520, 2.335), (0.400, 0.565, 2.210), (0.415, 0.545, 2.060), (0.480, 0.465, 1.775), (0.560, 0.000, 1.640)],
    [(0.750, 0.000, 2.040), (0.690, 0.590, 2.260), (0.660, 0.630, 2.145), (0.680, 0.630, 1.980), (0.750, 0.590, 1.650), (0.800, 0.000, 1.480)],
    [(1.150, 0.000, 1.900), (1.060, 0.620, 2.040), (1.045, 0.640, 1.940), (1.045, 0.640, 1.810), (1.060, 0.655, 1.530), (1.080, 0.000, 1.380)],
]
JAW_PIVOT = np.array([0.0, 1.96, z(1.00)])
JAW_CENTRES = [(ring[1][2] + ring[5][2]) / 2 for ring in JAW]


def dented(uvs):
    """Whether a face is concave on the texture."""
    way = np.roll(uvs, -1, axis=0) - np.asarray(uvs)
    turn = way[:, 0] * np.roll(way[:, 1], -1) - way[:, 1] * np.roll(way[:, 0], -1)
    return turn.min() < -0.5 and turn.max() > 0.5


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        # The rows run on level. A face dented on the texture would show other texels on the left than on the right, as the two sides cut it along different diagonals.
        loft.flat[0][k] = loft.flat[1][k] - (np.hypot(dx, dz) * loft.density, 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 2.4, 0))
    body = model.bone("body", "root", (0, 2.4, z(3.8)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "rear", (0, top(JOINTS[0]), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, bot(ANAL[0]), z(ANAL[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.4 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.08 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.92, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 3), (3, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.065) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The adipose fin: two sides that meet in a thin edge, spread at the foot. It stands on the rear part.
    low = np.array([min(p[0] for p in ADIPOSE), max(p[1] for p in ADIPOSE)])
    fatty_corner = np.array(LAYOUT["adipose"]) + 1

    def fatty(at, half=0.0):
        return np.array([half, at[1], z(at[0])]), fatty_corner + (np.array([at[0], -at[1]]) - low * (1, -1)) * DENSITY, (at[0], at[1])
    front, peak, tip, notch, heel = (fatty(p) for p in ADIPOSE)
    foot = fatty(ADIPOSE_FOOT, ADIPOSE_HALF)
    for side in (1, -1):
        for corners in ((front, peak, foot), (foot, peak, tip, notch), (foot, notch, heel)):
            rear.add([p * (side, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(side, 0.1, 0), island="adipose",
                     attrs=[a for _, _, a in corners], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "adipose"), without=("jaw",), tolerance=0.0186)
    # Seen from afar the closed mouth keeps its massive lower jaw, as a wedge of eight faces.
    for a, b in ((0, 2), (2, 4)):
        for k, m in ((1, 3), (3, 5)):
            corners = [(a, k), (b, k), (b, m), (a, m)]
            for side in (1, -1):
                model.far["jaw"].add([chin.rings[i][j] * (side, 1, 1) for i, j in corners], [chin.flat[i][j] + chin_corner for i, j in corners],
                                     inside=(0, 2.0, z(0.8)), island="jaw", mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flank is painted lighter than it is to appear.

GOLD = ([0.00, 0.07, 0.17, 0.30, 0.44, 0.60, 1.00],
        [(90, 88, 46), (108, 103, 53), (142, 130, 68), (178, 156, 86), (203, 178, 102), (219, 196, 126), (246, 226, 188)])
DUSK = ([0.00, 0.30, 0.50, 0.70, 0.90, 1.00],
        [(76, 68, 48), (98, 84, 64), (104, 88, 80), (100, 86, 84), (92, 81, 84), (88, 78, 82)])
PALE = (255, 234, 214)
LIP_PALE, LIP_DEEP = (250, 224, 206), (206, 160, 142)
SCALE = (8.0, 4.0)  # texels from scale to scale and from row to row: about 75 scales along the flank


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def blocks(mask, size):
    """A function that gives all texels of a small block the value at its middle, which keeps marks crisp."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    by, bx = np.clip(ys // size * size + size // 2, 0, HEIGHT - 1), np.clip(xs // size * size + size // 2, 0, WIDTH - 1)
    return lambda values: np.where(mask[by, bx], values[by, bx], values)


def scales(xs, ys):
    """Rows of overlapping round scales. For every texel: a random number of the scale it shows, how far it lies
    in that scale's darker rear rim, and how many texels it lies behind and above the middle of the scale."""
    u, v = (xs + 0.5) / SCALE[0], (ys + 0.5) / SCALE[1]
    chance, rim, ahead, above = np.zeros(xs.shape), np.zeros(xs.shape), np.zeros(xs.shape), np.zeros(xs.shape)
    first = np.full(xs.shape, np.inf)
    for r in (-2, -1, 0, 1, 2):
        row = np.floor(v) + r
        shift = 0.5 * (row % 2)
        for c in (-1, 0, 1):
            column = np.floor(u - shift) + c
            dx, dy = (u - column - shift) * SCALE[0], (v - row - 0.5) * SCALE[1]
            away = np.hypot(dx, dy)
            seen = (away < 0.62 * SCALE[0]) & (column + shift < first)  # the scale in front covers the one behind
            first = np.where(seen, column + shift, first)
            chance = np.where(seen, paintkit.cell_random(column, row, 5), chance)
            rim = np.where(seen, step(0.62 * SCALE[0] - 1.5, 0.62 * SCALE[0] - 0.7, away), rim)
            ahead, above = np.where(seen, dx, ahead), np.where(seen, -dy, above)
    return chance, rim, ahead, above


def dusk(d, y):
    """How far a place lies inside the dark lower half, in units; negative above its border. The border is
    ragged: upright tongues and loose blotches reach up from it. In front it stops short of the pale throat."""
    border = np.interp(d, [2.8, 3.6, 4.8, 6.2, 7.4, 8.4, 9.4], [2.02, 2.10, 2.12, 2.26, 2.42, 2.58, 2.86])
    ragged = 0.90 * (noise(d * 2.4 + 0.5 * y, y * 1.3, 41) - 0.46) + 0.80 * (noise(d * 5.6, y * 2.6, 42) - 0.5) + 0.40 * (noise(d * 12, y * 6.5, 43) - 0.5)
    below = border + ragged - y
    front = np.interp(y, [0.2, 0.9, 1.6, 2.3], [4.05, 3.55, 3.12, 2.95])
    behind = 0.9 * (d - front) + 0.8 * (noise(d * 2.2, y * 2.4, 44) - 0.5) + 0.3 * (noise(d * 8, y * 8, 45) - 0.5)
    return np.minimum(below, behind)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    block = blocks(mask, 2)
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    # Small scales in rows along the fish.
    chance, rim, ahead, above = scales(xs, ys)

    wave = 0.06 * (noise(d * 1.4, t * 4, 1) - 0.5) + 0.03 * (noise(d * 5, t * 9, 2) - 0.5)
    colour = ramp(np.clip(t + wave, 0, 1), *GOLD)
    cloud = noise(d * 1.2 + 0.5 * t, t * 4.0, 3)
    colour = mix(colour, (138, 118, 46), 0.34 * step(0.50, 0.80, cloud) * step(0.62, 0.40, t))
    colour = mix(colour, (226, 200, 116), 0.26 * step(0.46, 0.20, cloud) * step(0.14, 0.30, t))
    # the pale throat reaches back below the pectoral fin
    throat = step(0.60, 0.74, t + 0.10 * (noise(d * 2, t * 6, 4) - 0.5)) * step(4.4, 3.2, d)
    colour = mix(colour, PALE, 0.85 * throat)

    # The dark half. Whole scales belong to it or not, and some are half dark, which frays its border.
    dark = dusk(d - ahead / DENSITY, y + above / DENSITY) + 0.26 * (chance - 0.5)
    edge = np.round(3 * step(-0.10, 0.12, dark)) / 3
    deep = ramp(np.clip(t + wave, 0, 1), *DUSK)
    deep *= (1 + 0.20 * (noise(d * 1.8, t * 5, 6) - 0.5))[..., None]
    colour = mix(colour, mix(deep, (140, 116, 82), 0.40 * step(0.70, 0.05, dark)), 0.94 * edge)
    # single scales carry a dark rim already above the border
    colour = mix(colour, (112, 92, 62), 0.40 * rim * step(-0.90, -0.10, dark) * (1 - edge) * (chance > 0.4) * (throat < 0.5))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0, 8.0],
                        [0.86, 0.93, 0.98, 1.02, 0.97, 1.06, 1.05, 1.08, 1.03, 1.09, 1.03, 1.08, 1.0, 0.98])[..., None]
    fade = step(0.985, 0.90, t) * step(FIRST_CAUDAL + 0.6, FIRST_CAUDAL - 0.4, ring)
    fade = fade * np.where(k < 2.4, step(2.45, 2.85, d), 1)
    colour *= (1 + fade * (0.030 - 0.115 * rim + 0.05 * (chance - 0.5)))[..., None]
    # a small light on each scale, as on the polished flank of a living one
    colour = mix(colour, (255, 232, 150), 0.08 * fade * (1 - 0.65 * edge) * (np.abs(ahead - 1.0) < 1.1) * (np.abs(above) < 1.1) * step(0.10, 0.22, t))
    # lateral line: it dips behind the gill cover, then runs straight along the middle of the tail
    line_at = np.interp(d, [2.8, 3.6, 4.6, 6.0, 7.5, 9.6], [2.98, 2.80, 2.66, 2.58, 2.56, 2.58])
    colour *= (1 - 0.15 * (np.abs(y - line_at) < 0.017) * (rim < 0.5) * (d > 2.9) * (d < 9.6))[..., None]

    # A dark line where fins stand on the body.
    colour *= (1 - 0.30 * step(0.09, 0.03, arc) * (d > DORSAL[0]) * (d < DORSAL[1] + 0.04))[..., None]
    colour *= (1 - 0.25 * step(0.10, 0.03, girth - arc) * (d > ANAL[0]) * (d < ANAL[1]))[..., None]
    # the tail darkens into the fin
    into = step(9.05, 9.70, d + 0.34 * (noise(block(d) * 5, block(y) * 6, 8) - 0.5))
    colour = mix(colour, CAUDAL_BASE, 0.92 * into)
    # Shadow under the gill cover, pink skin where the pectoral fin grows.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (240, 190, 168), 0.70 * step(1.0, 0.45, np.hypot((d - 2.80) / 0.34, (y - 1.27) / 0.30)))
    colour *= (1 - 0.50 * step(0.20, 0.02, behind) * step(1.6, 2.6, k) * step(7.8, 7.0, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys, block)
    # on the nape the skin of the head runs over into that of the trunk
    head = mix(head, colour, step(1.95, 2.45, d) * step(2.7, 1.7, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_BASE = (72, 66, 58)


def line(d, y, points, half, soft=0.016):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# Where the olive of the upper head ends and the pale cheek begins.
CHEEK_EDGE = ([0.0, 0.35, 0.70, 0.95, 1.25, 1.55, 1.85, 2.30, 2.70, 3.00], [2.66, 2.62, 2.52, 2.40, 2.24, 2.12, 1.80, 1.52, 1.40, 1.30])


def paint_head(mask, x, y, d, k, ring, t, xs, ys, block):
    """Olive green forehead, golden olive about the eye, a pale pinkish cheek and throat, and a large tan
    gill cover with fine rays and a dark soft edge."""
    bd, by, bx = block(d), block(y), block(x)
    high = np.interp(d, [0.3, 0.78, 1.27, 1.75, 2.22, 2.48, 3.0], [3.00, 3.39, 3.76, 4.08, 4.33, 4.44, 4.59])
    fall = high - y  # depth below the profile
    head = ramp(fall, [0.0, 0.12, 0.40, 0.90, 1.60, 2.40], [(100, 96, 42), (118, 112, 50), (152, 140, 62), (188, 166, 80), (206, 178, 102), (214, 182, 118)])
    head *= (1 + 0.12 * (noise(bd * 5, by * 5 + bx * 4, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    # greenish clouds on crown and nape
    head = mix(head, (98, 106, 60), 0.30 * step(0.48, 0.74, noise(d * 1.8, y * 1.8 + x, 14)) * step(1.3, 0.5, fall))

    # The gill cover: tan, with fine lines that run out from its upper front corner like the rays of a shell.
    plate = (ring > PREOPERCLE + 1) * step(1.9, 2.5, k)
    head = mix(head, (206, 176, 112), 0.35 * plate * step(3.55, 3.10, y))
    spread = np.arctan2(3.12 - y, d - 1.72)
    rays = (np.abs((spread * 13) % 1 - 0.5) < 0.17) * step(0.25, 0.45, np.hypot(d - 1.72, y - 3.12))
    head *= (1 - 0.10 * plate * rays)[..., None]

    # Cheek and throat.
    edge = np.interp(d, *CHEEK_EDGE) + 0.24 * (noise(bd * 2.4, by * 2.4, 15) - 0.5)
    pale = step(0.10, -0.14, y - edge)
    rosy = mix(np.full(mask.shape + (3,), PALE, float), (255, 218, 204), 0.70 * step(0.42, 0.70, noise(d * 1.7, y * 1.7, 16)))
    head = mix(head, rosy, pale * (0.92 - 0.30 * plate * step(1.2, 1.7, y)))
    head = mix(head, (250, 236, 226), 0.5 * step(0.88, 0.97, t))

    # Relief: the full cheek falls to the preopercle, which has a pale rim and a crease behind it.
    behind_edge = ring - PREOPERCLE
    side = step(1.9, 2.5, k)
    cheek = (ring < PREOPERCLE) * side
    head *= (1 + 0.08 * cheek * step(0.75, 0.10, np.hypot(d - 1.36, (y - 2.02) * 0.8)))[..., None]
    head = mix(head, (250, 226, 200), 0.40 * step(2.7, 3.3, k) * step(-0.13, -0.05, behind_edge) * (behind_edge < -0.03) * step(7.6, 6.8, k))
    head *= (1 - 0.16 * step(2.5, 3.2, k) * (behind_edge >= 0) * (behind_edge < 1.12) * step(7.9, 7.2, k))[..., None]
    head *= (1 + 0.07 * plate * step(0.62, 0.10, np.hypot(d - 2.30, (y - 2.30) * 0.7)))[..., None]
    # a groove behind and below the eye, from the temple to the corner of the mouth
    head *= (1 - 0.09 * line(d, y, [(1.50, 3.10), (1.46, 2.60), (1.28, 2.26), (1.02, 2.12), (0.84, 2.12)], 0.014, 0.03) * (ring < PREOPERCLE))[..., None]

    # The soft edge of the gill cover: a wide dusky flap, darkest above, with a thin pale hem.
    flap = step(GILL_RING - 0.52, GILL_RING - 0.36, ring + 0.10 * (noise(by * 4, bd * 3, 17) - 0.5)) * step(2.0, 2.7, k) * step(7.4, 6.2, k)
    head = mix(head, ramp(y, [1.0, 1.7, 2.4, 3.2], [(196, 156, 130), (146, 114, 92), (108, 90, 72), (100, 92, 58)]), 0.55 * flap)
    head = mix(head, (214, 186, 140), 0.55 * step(GILL_RING - 0.085, GILL_RING - 0.05, ring) * step(2.4, 3.0, k) * step(7.6, 6.8, k))
    # folds of the gill membrane at the throat
    head *= (1 - 0.14 * step(5.8, 6.4, k) * (ring > PREOPERCLE + 1) * step(0.10, 0.04, np.abs(ring - (GILL_RING - 0.72))))[..., None]

    # The eye sits in an olive ring, darker above. Two nostrils with a fleshy flap between them, close before it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (120, 104, 50), 0.62 * step(1.95, 1.35, socket) * (k > 1.5))
    head = mix(head, (66, 58, 34), 0.62 * step(1.36, 1.14, socket) * (k > 1.5))
    for at, wide, tall in (((0.690, 3.000), 0.048, 0.040), ((0.590, 2.945), 0.030, 0.028)):
        away = np.hypot((d - at[0]) / wide, (y - at[1]) / tall)
        head = mix(head, (184, 168, 100), 0.65 * (away < 1.75) * (k > 1.2) * (k < 3))
        head = mix(head, (32, 26, 18), 0.95 * (away < 1) * (k > 1.2) * (k < 3))

    # The upper jaw: a crease, then the thick rolled lip. The fold of the cheek closes over its hind end.
    jaw = ring < MOUTH_RING
    lip = jaw * (k > 4) * (k <= LIP + 0.01)
    head = mix(head, ramp(k, [4.0, 4.25, 4.7, 5.3, 6.0], [LIP_DEEP, (236, 200, 180), LIP_PALE, (246, 212, 194), (190, 134, 118)]), 0.95 * lip * step(3.75, 3.1, ring))
    head = mix(head, (132, 96, 66), 0.60 * jaw * step(0.32, 0.10, np.abs(k - 4.0)) * step(3.6, 2.9, ring))
    head = mix(head, (248, 222, 202), 0.60 * line(d, y, [(0.77, 2.46), (0.81, 2.32), (0.80, 2.16)], 0.045, 0.03) * (k > 2.5))
    head *= (1 - 0.13 * line(d, y, [(0.86, 2.42), (0.905, 2.30), (0.90, 2.14)], 0.006, 0.045) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs):
    """Thick pale lip, a crease under it, a pale rosy chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.35, 1.9, 2.45, 2.85, 3.05, 3.5, 4.2, 5.0],
                  [(184, 128, 114), (240, 208, 190), LIP_PALE, (244, 212, 194), (218, 180, 162), (236, 206, 190), (252, 228, 210), (252, 230, 212), (250, 230, 212)])
    colour *= (1 + 0.07 * (noise(d * 5, k * 2.0 + x * 3, 6) - 0.5))[..., None]
    # lip and fold run out towards the corner of the mouth
    colour = mix(colour, (252, 228, 210), step(0.45, 0.75, d) * step(1.7, 2.3, k) * step(3.6, 3.0, k))
    colour *= (1 - 0.30 * step(0.62, 0.78, d) * step(2.8, 2.0, k))[..., None]
    return mix(colour, (246, 206, 190), 0.30 * step(0.45, 0.75, noise(d * 3, k * 1.3, 7)))


def paint_eye(attrs):
    """Golden iris round a big dark pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(236, 196, 96), (214, 168, 70), (150, 116, 52)])
    colour = np.where((radius < 0.60)[..., None], (246, 214, 124), colour)
    colour = np.where((radius < 0.50)[..., None], (14, 14, 20), colour)
    colour = mix(colour, (38, 44, 62), 0.6 * (radius < 0.49) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.90)[..., None], (62, 50, 30), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (240, 242, 238), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0095):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig)[..., None])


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


def frayed(m, depth):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_dorsal(m, p, q, fin):
    """Olive gold like the back at its foot, dusky towards the edge, with golden rays."""
    colour = ramp(m.along, [0.0, 0.30, 0.65, 1.0], [(150, 136, 56), (142, 126, 54), (108, 96, 54), (76, 70, 54)])
    colour *= (1 + 0.12 * (noise(m.position * 22, m.along * 5, 61) - 0.5) - 0.28 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ramp(m.along, [0.0, 0.6, 1.0], [(196, 172, 80), (170, 144, 74), (120, 106, 72)]), 0.62)
    colour = mix(colour, (180, 158, 78), 0.7 * (m.position < 0.03))
    return colour, frayed(m, 0.030)


def paint_dark(m, p, q, fin, seed, base, rim=0.0, reach=0.3, depth=0.020):
    """A black fin with slightly lighter rays; `base` is the colour of the skin that runs out over its foot."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(80, 71, 68), (72, 66, 71), (62, 57, 65), (54, 50, 59)])
    colour *= (1 + 0.14 * (noise(m.position * 26, m.along * 5, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (112, 103, 107), 0.45)
    scaly = step(reach, 0.0, m.along + 0.5 * reach * (noise(p * 9, q * 9, seed + 1) - 0.5))
    colour = mix(colour, base, 0.85 * scaly)
    if rim:
        colour = mix(colour, (120, 110, 104), 0.45 * (edge_of(p, q, fin) < rim))
    return colour, frayed(m, depth)


def paint_pectoral(m, p, q, fin):
    """Rosy at the root, black from the middle outwards."""
    colour = ramp(m.along + 0.12 * (noise(m.position * 9, m.along * 6, 70) - 0.5), [0.0, 0.18, 0.44, 0.62, 1.0], [(244, 200, 180), (228, 186, 168), (116, 98, 98), (56, 51, 58), (44, 41, 48)])
    colour = rays_of(m, colour, ramp(m.along, [0.0, 0.4, 0.7, 1.0], [(214, 168, 152), (150, 128, 124), (104, 96, 102), (92, 86, 92)]), 0.50, branch=0.5)
    colour = mix(colour, (84, 76, 78), 0.6 * (m.position < 0.05) * step(0.2, 0.4, m.along))
    return colour, frayed(m, 0.030)


def paint_adipose(attrs):
    """Olive flesh; along the rear edge stand short dark rays."""
    d, y = attrs[..., 0], attrs[..., 1]
    behind = (d - 7.74) * 0.80 + (y - 3.16) * 0.60  # distance along the lean of the fin
    colour = ramp(behind, [0.0, 0.30, 0.52, 0.72], [(150, 136, 62), (136, 122, 60), (92, 84, 58), (62, 58, 50)])
    across = (y - 3.16) * 0.80 - (d - 7.74) * 0.60
    colour = mix(colour, (52, 48, 46), 0.55 * (behind > 0.42) * ((across * 15) % 1 < 0.36))
    return colour, (behind < 0.735) & ~((behind > 0.70) & ((across * 15) % 1 > 0.62))


FIN_PAINTERS = {
    "dorsal": paint_dorsal,
    "anal": lambda m, p, q, fin: paint_dark(m, p, q, fin, 84, (82, 70, 62), reach=0.34),
    "caudal": lambda m, p, q, fin: paint_dark(m, p, q, fin, 87, CAUDAL_BASE, rim=0.034, reach=0.36),
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_dark(m, p, q, fin, 90, (150, 118, 108), reach=0.30),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 84, 78)), ("gills", (70, 48, 40))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("eye", paint_eye), ("adipose", paint_adipose)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, shown = painter(attrs)
        colour[mask], alpha[mask] = part[mask], shown[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the small pectorals scull in turn, the tail sways slowly, it breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.0, 50), ("tail", 2.2, 100), ("caudal_fin", 3.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 3, l + 80), s * (-8 + 16 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.06 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 1.3 stately beats a second. The heavy front half stays stiff, the wave grows in the last third.
    swim = animkit.Clip(0.77, 16)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 3.6, 50), ("tail", 9.0, 105), ("caudal_fin", 13.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 5 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, 0, s * (2 + 2 * animkit.sine(phase, 1, 60))))
    clips["swim"] = swim

    # Fleeing: four and a half hard beats a second, the dorsal fin laid back, the paired fins pressed to the body.
    dart = animkit.Clip(0.222, 12)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 7.5, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (2, sign * 21, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 12, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.82, 1))
    dart.hold("dorsal_fin_2", "rotation", (-7, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.8, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -1.45 + 0.40 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -11), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 8 * max(0.0, curl(phase))), 0))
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
    for face in model.faces():
        assert face.island not in ("skin", "jaw") or not dented(face.uvs), f"a face of {face.island} is dented on the texture: {np.round(face.uvs)}"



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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 2, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
