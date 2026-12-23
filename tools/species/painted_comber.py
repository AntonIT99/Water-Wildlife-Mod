"""Painted comber (Serranus scriba): model, texture and animations.

    python tools/species/painted_comber.py            writes the three asset files
    python tools/species/painted_comber.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of living
fish taken from the side: head 32 % of the total length, greatest depth 27 %, tail stalk 11 %, dorsal
fin from 33 to 77 %, anal fin from 60 to 73 %. The species is a simultaneous hermaphrodite, so there is
only one appearance.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "painted_comber"
WIDTH, HEIGHT = 512, 256
DENSITY = 140       # texels per unit: a texel is about 0.45 mm of fish
EYE_DENSITY = 180
LENGTH = 3.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.70, 0.985, 0.390, 0.205),
    (0.98, 1.046, 0.290, 0.228),
    (1.30, 1.068, 0.212, 0.226),
    (1.62, 1.062, 0.200, 0.208),
    (1.90, 1.020, 0.214, 0.178),
    (2.12, 0.946, 0.286, 0.142),
    (2.36, 0.850, 0.424, 0.098),
    (2.54, 0.822, 0.458, 0.068),
    (2.70, 0.824, 0.456, 0.044),
    (2.90, 0.824, 0.456, 0.044),
])
JOINTS = (1.90, 2.36, 2.70)         # body | rear | tail | caudal fin
AXIS = 0.640                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.42, 0.038), (0.77, 0.155), (0.96, 0.330), (1.00, 0.530), (0.86, 0.745), (0.52, 0.925)]
TAIL_SHAPE = [(0.44, 0.045), (0.78, 0.165), (0.96, 0.335), (1.00, 0.520), (0.86, 0.730), (0.54, 0.912)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to the
# sides. On rings 0 to 2 the points 4 and 5 are the crease above the lip and the lip's lower edge. Between
# points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.082, 0.000, 0.768), (0.062, 0.000, 0.752), (0.042, 0.000, 0.732), (0.030, 0.000, 0.714), (0.030, 0.000, 0.700),
     (0.016, 0.000, 0.664), (0.016, 0.000, 0.664), (0.070, 0.000, 0.672)],
    [(0.130, 0.000, 0.802), (0.126, 0.040, 0.795), (0.112, 0.070, 0.769), (0.094, 0.087, 0.727), (0.084, 0.092, 0.696),
     (0.070, 0.099, 0.645), (0.070, 0.099, 0.645), (0.110, 0.000, 0.654)],
    [(0.250, 0.000, 0.866), (0.250, 0.052, 0.858), (0.246, 0.092, 0.826), (0.238, 0.132, 0.690), (0.232, 0.142, 0.650),
     (0.222, 0.150, 0.594), (0.222, 0.150, 0.594), (0.240, 0.000, 0.612)],
    # behind the corner of the mouth, under the eye; the last points are the throat
    [(0.490, 0.000, 0.948), (0.490, 0.066, 0.938), (0.486, 0.122, 0.898), (0.478, 0.182, 0.706), (0.440, 0.184, 0.628),
     (0.372, 0.168, 0.548), (0.345, 0.092, 0.502), (0.335, 0.000, 0.500)],
    # the edge of the preopercle
    [(0.740, 0.000, 1.002), (0.740, 0.086, 0.988), (0.736, 0.166, 0.918), (0.735, 0.218, 0.748), (0.765, 0.226, 0.590),
     (0.725, 0.198, 0.458), (0.630, 0.118, 0.418), (0.560, 0.000, 0.432)],
    # the rear edge of the gill cover, with its blunt point
    [(0.980, 0.000, 1.050), (0.980, 0.094, 1.034), (0.985, 0.180, 0.954), (1.045, 0.230, 0.768), (1.055, 0.236, 0.620),
     (0.975, 0.212, 0.452), (0.850, 0.126, 0.346), (0.740, 0.000, 0.374)],
]
STEP = (0.0, 0.0, 0.0, 0.024, 0.028, 0.026, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.1 * np.array(STEP)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.06, 0.09, 0.14, 0.17, 0.18, 0.17, 0.12, 0.06)
    return [
        *head,
        shoulder,
        section([1.24, 1.24, 1.26, 1.32, 1.34, 1.28, 1.16, 1.08], BODY_SHAPE),
        section(1.62, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.12, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 9, 11, 12
EYE = dict(d=0.362, y=0.782, radius=0.086)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (424, 2), "pectoral": (412, 128), "dorsal_1": (2, 154), "dorsal_2": (159, 154), "anal": (282, 154),
          "pelvic": (412, 202), "jaw": (2, 194), "eye": (4, 4), "mouth": (502, 204), "gills": (502, 214)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 10


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin in two parts, which share the last spine: ten spines of nearly even height, then
    # the slightly higher soft lobe.
    bases = np.linspace(1.06, 1.89, SPINES)
    lengths = [0.150, 0.215, 0.250, 0.260, 0.255, 0.250, 0.245, 0.240, 0.235, 0.235]
    angles = np.radians(np.linspace(34, 46, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(2.105, 1.200), (2.23, 1.228), (2.36, 1.212), (2.48, 1.152), (2.57, 1.070), (2.620, 0.985), (2.620, 0.920), (2.565, 0.868)], 14)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(1.94, 2.44, 14), soft))]
    # three spines, eight soft rays
    bases = np.concatenate([[1.92, 1.95, 1.985], np.linspace(2.02, 2.34, 8)])
    tips = np.concatenate([[(1.995, 0.125), (2.080, 0.080), (2.155, 0.055)], along_contour([(2.230, 0.035), (2.335, 0.030), (2.430, 0.070), (2.500, 0.145), (2.530, 0.235), (2.515, 0.325), (2.465, 0.380)], 8)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: its edge barely concave, the corners rounded.
    half = along_contour([(LENGTH - 0.045, 0.0), (LENGTH - 0.035, 0.12), (LENGTH - 0.012, 0.25), (LENGTH, 0.340), (LENGTH - 0.014, 0.395), (LENGTH - 0.065, 0.418), (LENGTH - 0.150, 0.396)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((2.735, AXIS + 0.180 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a broad fan, the pelvic comes to a point near its front.
    tips = along_contour([(0.410, 0.215), (0.500, 0.200), (0.555, 0.140), (0.575, 0.050), (0.560, -0.050), (0.510, -0.140), (0.425, -0.205), (0.320, -0.225), (0.230, -0.195)], 14)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.070, -0.070, 14), tips)]
    tips = [(0.455, 0.075), (0.480, 0.045), (0.440, -0.010), (0.375, -0.060), (0.295, -0.095), (0.215, -0.105)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.035, -0.035, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 6, 9]),
        "dorsal_2": Fin(dorsal_2, [0, 3, 6, 9, 11, 14]),
        "anal": Fin(anal[::-1], [0, 2, 5, 8, 10]),
        "caudal": Fin(caudal, [0, 2, 8, 14, 16], embed=0.08),
        "pectoral": Fin(pectoral, [0, 3, 7, 10, 13], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.205, 0.470, z(1.045)])
PECTORAL_ALONG = unit([0.62, -0.26, 0.74])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.085, 0.262, z(1.04)])
PELVIC_ALONG = unit([0.30, -0.50, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, 0.88, 0]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.080, 0.000, 0.630), (0.014, 0.000, 0.668), (0.000, 0.000, 0.636), (0.028, 0.000, 0.598), (0.075, 0.000, 0.570)],
    [(0.110, 0.000, 0.606), (0.064, 0.090, 0.649), (0.054, 0.092, 0.606), (0.086, 0.070, 0.565), (0.120, 0.000, 0.545)],
    [(0.230, 0.000, 0.560), (0.222, 0.140, 0.598), (0.222, 0.146, 0.556), (0.228, 0.088, 0.522), (0.235, 0.000, 0.516)],
    [(0.420, 0.000, 0.530), (0.385, 0.158, 0.566), (0.384, 0.160, 0.536), (0.375, 0.088, 0.500), (0.370, 0.000, 0.496)],
]
JAW_PIVOT = np.array([0.0, 0.560, z(0.385)])
GAPE = 28  # degrees at which the corner of the mouth is still closed


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.64, 0))
    body = model.bone("body", "root", (0, 0.64, z(1.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.06), z(1.06)))
    model.bone("dorsal_fin_2", "rear", (0, top(1.90), z(1.90)))
    model.bone("anal_fin", "rear", (0, bot(1.92), z(1.92)))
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.1 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < THROAT and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 1 < k < POINTS - 2:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(0 if index == FIRST_REAR else 1, POINTS - 2)):  # the back opens only at the widest joint
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            height = float(np.mean([(ring[1][2] + ring[4][2]) / 2 for ring in JAW[i:i + 2]]))
            inside = (0, height, float(np.mean([p[2] for p in points])) + (0.08 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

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
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.030) for a in angles]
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
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.08, 0.20, 0.36, 0.52, 0.68, 0.82, 1.00],
                 [(126, 106, 92), (150, 130, 114), (198, 178, 164), (228, 210, 200), (240, 222, 214), (246, 228, 222), (248, 236, 232), (250, 244, 242)])
CROWN = (112, 70, 54)
CROWN_LIGHT = (152, 98, 70)
INK = (178, 208, 224)          # the pale blue writing
CHEEK = (238, 216, 206)
CHEEK_INK = (216, 134, 92)     # the orange lines between
YELLOW = (240, 178, 50)
ORANGE = (228, 116, 40)
SCALE = (4.0, 4.0)             # texels: about 65 scales along the flank

# The dark bars. For heights given as shares of the depth below the back: front and rear edge. Measured on a
# photograph, brought to the proportions of this model. The colour gets blacker towards the tail.
BARS = [
    ((86, 54, 42), [(-0.05, 0.76, 0.90), (0.03, 0.74, 0.87), (0.15, 0.68, 0.82), (0.30, 0.66, 0.77), (0.45, 0.66, 0.74), (0.62, 0.665, 0.715), (0.78, 0.680, 0.700), (0.84, 0.690, 0.692)]),
    ((78, 48, 38), [(-0.05, 0.95, 1.05), (0.04, 0.94, 1.04), (0.18, 0.88, 1.01), (0.31, 0.85, 0.95), (0.42, 0.84, 0.97), (0.56, 0.84, 0.985), (0.68, 0.87, 0.98), (0.80, 0.92, 1.01), (0.88, 0.95, 0.98)]),
    ((82, 52, 42), [(-0.05, 1.08, 1.16), (0.04, 1.075, 1.155), (0.18, 1.06, 1.15), (0.29, 1.07, 1.14), (0.37, 1.08, 1.16), (0.48, 1.11, 1.17), (0.56, 1.145, 1.155)]),
    ((66, 40, 33), [(-0.05, 1.22, 1.38), (0.04, 1.22, 1.39), (0.17, 1.23, 1.43), (0.30, 1.245, 1.47), (0.43, 1.26, 1.49), (0.56, 1.28, 1.49), (0.66, 1.30, 1.47), (0.77, 1.325, 1.41), (0.88, 1.360, 1.385)]),
    ((76, 48, 39), [(-0.05, 1.53, 1.655), (0.05, 1.53, 1.655), (0.15, 1.535, 1.650), (0.24, 1.56, 1.655), (0.34, 1.580, 1.648), (0.43, 1.600, 1.638)]),
    ((78, 50, 41), [(-0.05, 1.655, 1.735), (0.05, 1.655, 1.735), (0.14, 1.670, 1.740), (0.24, 1.695, 1.750), (0.35, 1.730, 1.745)]),
    ((38, 27, 28), [(-0.05, 1.85, 2.00), (0.07, 1.855, 2.01), (0.22, 1.86, 2.03), (0.40, 1.865, 2.06), (0.61, 1.88, 2.075), (0.76, 1.915, 2.065), (0.93, 1.975, 2.035)]),
    ((28, 21, 25), [(-0.05, 2.14, 2.27), (0.03, 2.13, 2.29), (0.16, 2.11, 2.335), (0.42, 2.105, 2.345), (0.68, 2.13, 2.33), (0.82, 2.15, 2.31), (0.95, 2.185, 2.25)]),
]


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def bar_depth(d, f, table, ragged):
    """How deep a place lies inside a bar, in model units; negative outside."""
    heights = [row[0] for row in table]
    front, rear = np.interp(f, heights, [row[1] for row in table]), np.interp(f, heights, [row[2] for row in table])
    inside = np.minimum(d - front, rear - d) + ragged
    return np.where(f > heights[-1], np.minimum(inside, (heights[-1] - f) * 0.8), inside)


def labyrinth(period, seed):
    """A field over the whole texture whose sign draws winding, branching stripes of even width, `period`
    texels apart, as the patterns on a fish's skin grow: every spot strengthens its surroundings at one distance."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    field = paintkit.cell_random(xs, ys, seed) - 0.5
    frequency = np.hypot(np.fft.fftfreq(HEIGHT)[:, None], np.fft.fftfreq(WIDTH)[None])
    band = np.exp(-((frequency * period - 1) / 0.42) ** 2)
    for _ in range(9):
        field = np.real(np.fft.ifft2(np.fft.fft2(field) * band))
        field = np.tanh(2.2 * field / field.std())
    return field


def net(px, py, cell, seed, half, gaps):
    """Strength 0..1 of a net of thin lines round irregular cells. The share `gaps` of its lines is missing,
    so that they wind and end freely, like writing."""
    px = px + 0.46 * cell * (noise(px / cell * 2.1, py / cell * 2.1, seed + 1) - 0.5)
    py = py + 0.46 * cell * (noise(px / cell * 2.1, py / cell * 2.1, seed + 2) - 0.5)
    ix, iy = np.floor(px / cell), np.floor(py / cell)
    best = np.full((2, *px.shape), np.inf)
    where = np.zeros((2, 2, *px.shape))
    for ox in (-2, -1, 0, 1, 2):
        for oy in (-2, -1, 0, 1, 2):
            cx, cy = ix + ox, iy + oy
            mx, my = (cx + 0.12 + 0.76 * paintkit.cell_random(cx, cy, seed + 3)) * cell, (cy + 0.12 + 0.76 * paintkit.cell_random(cx, cy, seed + 4)) * cell
            away = np.hypot(px - mx, py - my)
            first, second = away < best[0], (away >= best[0]) & (away < best[1])
            best[1] = np.where(first, best[0], np.where(second, away, best[1]))
            where[1] = np.where(first, where[0], np.where(second, (mx, my), where[1]))
            best[0] = np.where(first, away, best[0])
            where[0] = np.where(first, (mx, my), where[0])
    # distance from the line halfway between the two nearest centres
    between = np.maximum(np.hypot(*(where[1] - where[0])), 1e-9)
    distance = (best[1] ** 2 - best[0] ** 2) / (2 * between)
    pair = np.rint((where[0] + where[1]) * 997)
    kept = paintkit.cell_random(pair[0], pair[1], seed + 5) >= gaps
    return step(half * 1.5, half * 0.75, distance) * kept


def line(d, y, points, half, soft=0.008):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    # Small rough scales, in rows shifted by half a scale. The marks follow them, which frays their edges.
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    single = paintkit.cell_random(column, row, 5)
    rim = step(0.42, 0.78, np.hypot(cx - 0.30, (cy - 0.5) * 0.95))

    wave = 0.05 * (noise(d * 5, t * 4, 1) - 0.5)
    colour = ramp(np.clip(t + wave, 0, 1), *BACK_TO_BELLY)
    colour = mix(colour, (232, 196, 180), 0.35 * step(0.42, 0.75, noise(d * 4.5, t * 5, 3)) * step(0.15, 0.35, t) * step(0.95, 0.75, t))
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    form = np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0], [0.92, 0.96, 1.00, 1.01, 1.01, 1.04, 1.03, 1.05, 1.04, 1.07, 1.05, 1.04, 1.0])

    # The bright patch in the middle of the belly, between the bars: nearly white at its heart, violet blue
    # above and beside it. It is made of whole scales, so it frays into the ground.
    below = np.clip((top(d) - y) / (top(d) - bot(d)), -0.02, 1.0)
    rough = 0.5 * (single - 0.5) + 0.9 * (noise(d * 11, y * 11, 40) - 0.5)
    blue = step(-0.05, 0.09, np.minimum(d - 1.40, 1.97 - d) + 0.09 * rough) * step(0.40, 0.60, below + 0.20 * rough - 0.25 * np.abs(d - 1.70))
    heart = np.hypot((d - 1.70) / 0.15, (below - 0.70) / 0.24) + 0.35 * rough
    patch = ramp(heart, [0.0, 0.45, 0.9, 1.6], [(252, 253, 255), (220, 230, 255), (160, 184, 255), (130, 146, 255)])
    patch = mix(patch, (214, 222, 255), 0.75 * step(0.78, 0.98, below))
    colour = mix(colour, patch, blue * (0.95 - 0.15 * step(0.88, 1.0, t)))
    # it shines on between the bars beside it
    glow = step(1.0, 0.5, np.hypot((d - 1.72) / 0.62, (y - 0.46) / 0.32))
    colour = mix(colour, (184, 194, 255), 0.50 * glow * (1 - blue))

    # Behind the last bar the skin turns yellow, with orange dots that thicken towards the fin.
    stalk = step(2.30, 2.46, d + 0.05 * (single - 0.5))
    colour = mix(colour, ramp(d, [2.32, 2.46, 2.62, 2.80], [(242, 212, 172), (246, 192, 118), (244, 160, 66), (242, 162, 48)]), 0.94 * stalk)
    colour *= np.interp(k, [0, 0.6, 1.6, 4, 7], [0.86, 0.92, 1.0, 1.03, 1.0])[..., None]
    dots = np.zeros(mask.shape)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            ix, iy = np.floor(xs / 4.6) + ox, np.floor(ys / 4.6) + oy
            mx, my = ((i + 0.2 + 0.6 * paintkit.cell_random(ix, iy, seed)) * 4.6 for i, seed in ((ix, 41), (iy, 42)))
            likely = paintkit.cell_random(ix, iy, 43) < np.interp(d, [2.33, 2.42, 2.60, 2.80], [0.0, 0.55, 0.85, 0.85])
            dots = np.maximum(dots, likely * step(1.75, 1.05, np.hypot(xs - mx, ys - my)))
    colour = mix(colour, ORANGE, 0.60 * dots)

    # The bars.
    ragged = 0.022 * (single - 0.5) + 0.030 * (noise(d * 9, y * 13, 50) - 0.5)
    dark = np.zeros(mask.shape)
    for index, (tone, table) in enumerate(BARS):
        depth = bar_depth(d, below, table, ragged)
        cover = step(-0.004, 0.010, depth)
        if index < 6:   # those in front are paler at the heart and on the back
            cover *= 0.94 - 0.16 * step(0.02, 0.06, depth) * noise(d * 7, y * 7, 52)
        if index == 3:  # the broad one is split from below
            cover *= 1 - 0.55 * step(0.020, 0.006, np.abs(d - 1.385 - 0.05 * below)) * step(0.40, 0.62, below)
        # they thin out over the blue
        cover *= 1 - 0.30 * step(0.60, 0.90, below) * (index < 7)
        colour = mix(colour, np.array(tone) * (1.0 + 0.30 * (single[..., None] - 0.5)), cover)
        dark = np.maximum(dark, cover)

    colour *= form[..., None]
    pattern = 0.030 - 0.085 * rim + 0.060 * (single - 0.5)
    colour *= (1 + step(0.98, 0.85, t) * pattern * (1 - 0.45 * blue))[..., None]
    colour += (dark * step(0.45, 0.10, np.hypot(cx - 0.45, cy - 0.5)) * 9)[..., None]
    # lateral line, arched like the back
    line_at = np.interp(d, [1.0, 1.4, 1.9, 2.2, 2.4, 2.75], [0.215, 0.200, 0.215, 0.255, 0.330, 0.450])
    colour *= (1 - 0.13 * (np.abs(t - line_at) * girth < 0.0045) * (cx < 0.7) * (d > 1.05))[..., None]

    # A dark line where fins stand on the body.
    colour *= (1 - 0.22 * (arc < 0.016) * (d > 1.05) * (d < 2.45))[..., None]
    colour *= (1 - 0.05 * ((girth - arc) < 0.02) * (d > 1.92) * (d < 2.34))[..., None]
    # Shadow under the gill cover; the base of the pectoral fin is a small orange patch.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (222, 150, 92), 0.70 * step(1.0, 0.55, np.hypot((d - 1.075) / 0.060, (y - 0.455) / 0.075)))
    colour *= (1 - 0.40 * step(0.20, 0.02, behind) * step(1.6, 2.6, k) * step(6.4, 5.4, k))[..., None]

    head = paint_head(x, y, d, k, ring, t, arc, xs, ys, dark, colour)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(x, y, d, k, ring, t, arc, xs, ys, bars, trunk):
    """Brown crown written over with pale blue, pink cheek with orange lines, white throat."""
    # The lower edge of the brown: from the lip through the eye to the patch behind it, then up to the nape.
    edge = np.interp(d, [0.03, 0.12, 0.27, 0.45, 0.60, 0.64, 0.80, 1.05], [0.700, 0.712, 0.742, 0.715, 0.728, 0.835, 0.905, 0.985])
    edge = edge + 0.022 * (noise(d * 16, y * 6, 60) - 0.5)
    crown = step(-0.004, 0.014, y - edge)

    # cheek and throat
    cheek = ramp(np.clip((y - 0.40) / 0.45, 0, 1), [0.0, 0.25, 0.55, 1.0], [(246, 238, 234), (242, 226, 218), CHEEK, (222, 194, 182)])
    cheek *= (1 + 0.05 * (noise(d * 14, y * 14, 61) - 0.5))[..., None]
    worms = labyrinth(5.4, 62)
    where = step(0.30, 0.42, d) * step(0.995, 0.93, ring / GILL_RING) * step(0.405, 0.52, y + 0.05 * noise(d * 9, y * 9, 63)) * step(0.99, 0.90, d)
    # lower down the lines break up into dots
    ink = step(0.05, 0.45, worms - 0.55 * step(0.60, 0.46, y) - 0.25 * step(0.78, 0.95, d))
    cheek = mix(cheek, CHEEK_INK, 0.60 * ink * where)
    # pale blue strokes below the eye and before the preopercle
    for points in ([(0.27, 0.660), (0.30, 0.655), (0.315, 0.630)], [(0.335, 0.665), (0.345, 0.625)], [(0.385, 0.668), (0.40, 0.645), (0.398, 0.610)],
                   [(0.455, 0.700), (0.475, 0.665), (0.478, 0.620), (0.500, 0.600)]):
        cheek = mix(cheek, INK, 0.80 * line(d, y, points, 0.0035, 0.004))

    # crown
    brown = mix(np.broadcast_to(np.array(CROWN, float), cheek.shape), CROWN_LIGHT, 0.55 * noise(d * 6, y * 6 + x * 6, 64))
    brown = mix(brown, (82, 50, 42), 0.75 * step(0.075, 0.03, y - edge) * step(0.62, 0.56, d))   # the dark band through the eye
    fade = step(0.72, 1.02, d - 0.35 * np.minimum(arc, 0.2))  # behind the nape the ground of the trunk returns
    brown = mix(brown, trunk, 0.80 * fade)
    writing = np.maximum(net(xs / DENSITY, ys / DENSITY, 0.068, 70, 0.0050, 0.16), 0)
    writing *= step(0.06, 0.12, d) * step(1.06, 0.90, d) * step(0.022, 0.040, y - edge)
    # not on the plain patch behind the eye
    writing *= 1 - step(0.48, 0.52, d) * step(0.63, 0.61, d) * step(0.10, 0.08, y - edge)
    brown = mix(brown, INK, 0.80 * writing * (1 - 0.55 * fade))

    # the scaly upper gill cover has the ground of the trunk
    cheek = mix(cheek, trunk, 0.85 * step(0.74, 0.92, d + 0.25 * (y - 0.65)))
    head = mix(cheek, brown, crown)
    # a pale blue line sets the brown off from the cheek
    head = mix(head, INK, 0.75 * step(0.012, 0.006, np.abs(y - edge)) * step(0.46, 0.50, d) * step(0.70, 0.66, d))
    # the first bars lie on the head too
    head = mix(head, trunk, bars * step(0.62, 0.68, d) * (1 - 0.75 * writing * crown))

    # Relief: a pale rim and a crease at the preopercle, the edge of the gill cover, folds at the throat.
    behind = ring - PREOPERCLE
    side = step(1.9, 2.6, k)
    head *= (1 - 0.20 * side * (behind >= 0) * (behind < 0.10) * step(6.8, 6.0, k))[..., None]
    head = mix(head, (250, 236, 226), 0.35 * (1 - bars) * side * (behind < 0) * (behind > -0.07) * step(6.8, 6.0, k))
    head *= (1 + 0.05 * side * step(0.24, 0.05, np.hypot(d - 0.60, y - 0.58)))[..., None]
    head = mix(head, (250, 232, 220), 0.40 * step(GILL_RING - 0.10, GILL_RING - 0.05, ring) * step(2.2, 3.0, k) * step(6.8, 6.0, k) * (1 - 0.8 * bars))
    head *= (1 - 0.14 * line(d, y, [(0.80, 0.800), (0.90, 0.790), (0.985, 0.745)], 0.006, 0.010) * (ring > PREOPERCLE + 0.1))[..., None]
    form = np.interp(k, [0.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 7.0], [0.97, 1.00, 1.01, 1.00, 1.03, 1.02, 1.04, 1.03, 1.06, 1.03, 1.0])
    head *= form[..., None]

    # The eye sits in a dark socket. Two nostrils before it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (70, 40, 36), 0.45 * step(1.36, 1.12, socket) * (k > 1.5))
    for at, size in (((0.205, 0.782), 0.0085), ((0.165, 0.762), 0.0065)):
        away = np.hypot(d - at[0], y - at[1])
        head = mix(head, (210, 170, 150), 0.45 * (away < size + 0.007) * (k > 1.2))
        head = mix(head, (30, 18, 18), 0.92 * (away < size) * (k > 1.2))

    # Upper lip: a crease, then the thick pink roll, dark where it meets the lower one.
    lip = (ring < THROAT) * (k > 4.0) * step(THROAT - 0.05, THROAT - 0.4, ring)
    head = mix(head, ramp(k, [4.0, 4.25, 4.6, 4.85, 5.0], [(190, 138, 120), (228, 190, 176), (238, 204, 190), (214, 160, 144), (120, 66, 58)]), 0.92 * lip)
    head = mix(head, (120, 72, 60), 0.60 * (ring < THROAT) * step(0.22, 0.08, np.abs(k - 3.98)) * step(2.9, 2.2, ring))
    # the maxilla ends in a pale blunt plate behind the corner of the mouth
    head = mix(head, (240, 214, 202), 0.75 * line(d, y, [(0.27, 0.605), (0.375, 0.572)], 0.022, 0.006) * (k > 3.6) * (ring > 2))
    head *= (1 - 0.34 * line(d, y, [(0.25, 0.640), (0.34, 0.612), (0.402, 0.585), (0.402, 0.556), (0.385, 0.540)], 0.004, 0.006) * (k > 3.4))[..., None]
    return head


def paint_jaw(attrs):
    """Pink lip, dark where the mouth closes; pale chin with rows of red dots."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.15, 1.5, 1.95, 2.1, 2.6, 4.0], [(132, 76, 66), (218, 168, 154), (238, 204, 192), (222, 176, 160), (230, 200, 188), (244, 226, 218), (248, 240, 236)])
    cell = 0.046
    row = np.floor(x / cell + 0.0)
    at = d / cell + 0.5 * (row % 2)
    dots = np.hypot(at - np.floor(at) - 0.5, x / cell - row - 0.5)
    return mix(colour, (206, 104, 80), 0.62 * step(0.36, 0.24, dots) * step(2.1, 2.3, k) * step(3.8, 3.5, k) * step(0.03, 0.08, d))


def paint_eye(attrs):
    """Orange-red ring round a large blue-black pupil with a thin golden edge."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(232, 128, 92), (218, 96, 62), (150, 66, 48)])
    colour = mix(colour, (240, 170, 130), 0.5 * (radius > 0.82) * (b < 0.2))
    pupil = np.hypot(np.where(a < 0, a * 0.90, a), b)  # drawn out a little towards the snout
    colour = np.where((pupil < 0.62)[..., None], (238, 190, 98), colour)
    colour = np.where((pupil < 0.53)[..., None], (14, 14, 30), colour)
    colour = mix(colour, (38, 48, 96), 0.65 * (pupil < 0.50) * step(0.05, -0.45, b))
    colour = np.where((radius > 0.93)[..., None], (74, 40, 36), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.095)[..., None], (236, 242, 248), colour)
    return colour, radius <= 1.02


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0048):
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


def edge_of(p, q, fin):
    """Distance from the free edge of a fin, in model units."""
    return paintkit.polyline_distance(p, q, fin.rays[:, 1])[0]


def rounded(m, depth=0.02):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def dotted(m, colour, tone, rows, strength, first=0.10, last=0.95):
    """One dot in each membrane, in rows across the fin, every second row shifted."""
    at = m.along * rows
    row = np.floor(at)
    middle = np.where(m.cell % 2 == 0, 0.35, 0.65)
    size = (np.abs(at - row - middle) < 0.20) & (np.abs(m.across - 0.5) < 0.27)
    return mix(colour, tone, strength * size * (m.ray > 0.0050) * (m.along > first) * (m.along < last) * m.inside)


def paint_spines(m, p, q, fin):
    """Ten spines; the pale membrane is cut in behind each and tipped with orange-red."""
    # the bars of the back run a little way up the fin
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.82, 1.0], [(150, 112, 94), (190, 158, 142), (212, 184, 168), (222, 134, 92), (214, 80, 48)])
    root = np.interp(p - 0.75 * (q - top(p)), OUTLINE.at, OUTLINE.at)
    bars = np.zeros(p.shape)
    for tone, table in BARS[2:]:
        bars = np.maximum(bars, step(-0.01, 0.01, np.minimum(root - table[0][1], table[0][2] - root)))
    colour = mix(colour, (96, 62, 52), 0.62 * bars * step(0.60, 0.30, m.along))
    colour *= (1 + 0.12 * (noise(m.position * 26, m.along * 4, 81) - 0.5))[..., None]
    colour = mix(colour, (196, 206, 214), 0.45 * step(0.30, 0.12, np.abs(m.along - 0.52 + 0.3 * m.across)) * (1 - bars))
    thick = np.interp(m.along, [0.0, 1.0], [0.0085, 0.0045])
    spines = (m.ray < thick) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 0.85, 1.0], [(176, 132, 110), (214, 170, 146), (228, 132, 86), (222, 88, 52)]), colour)
    colour *= (1 - 0.18 * step(0.12, 0.0, m.along))[..., None]
    # behind each spine a flag of membrane rises almost to its tip and falls away to the next one
    limit = np.interp(m.across, [0.0, 0.18, 0.6, 1.0], [0.98, 0.93, 0.74, 0.78])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft_dorsal(m, p, q, fin):
    """Yellowish, with rows of orange dots and a reddish edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(196, 160, 106), (218, 186, 108), (226, 194, 104), (224, 184, 96)])
    # the first ray takes over the colours of the spiny part
    colour = mix(colour, ramp(m.along, [0.0, 0.25, 0.60, 0.82, 1.0], [(150, 112, 94), (190, 158, 142), (212, 184, 168), (222, 134, 92), (214, 80, 48)]), 0.9 * step(0.16, 0.03, m.position))
    colour = dotted(m, colour, (208, 100, 48), 8, 0.62)
    colour = rays_of(m, colour, (242, 216, 146), 0.45, branch=1.2)
    colour = mix(colour, (212, 84, 50), 0.80 * (edge_of(p, q, fin) < 0.013))
    colour *= (1 - 0.18 * step(0.10, 0.0, m.along))[..., None]
    return colour, rounded(m, 0.014)


def paint_anal(m, p, q, fin):
    """As the soft dorsal, with a pale blue edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(236, 208, 170), (232, 192, 112), (230, 184, 84), (224, 180, 96)])
    colour = dotted(m, colour, (216, 104, 46), 7, 0.62)
    colour = rays_of(m, colour, (248, 226, 168), 0.45, branch=1.2)
    colour = mix(colour, (168, 202, 230), 0.85 * (edge_of(p, q, fin) < 0.013))
    colour *= (1 - 0.14 * step(0.10, 0.0, m.along))[..., None]
    return colour, rounded(m, 0.014)


def paint_caudal(m, p, q, fin):
    """Golden yellow, orange at the base, where the dots of the tail stalk run out."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(244, 162, 48), (248, 182, 52), (250, 196, 62), (242, 190, 72)])
    colour *= (1 + 0.10 * (noise(m.position * 24, m.along * 4, 91) - 0.5))[..., None]
    colour = dotted(m, colour, ORANGE, 9, 0.62 * step(0.75, 0.25, m.along), first=0.0)
    colour = rays_of(m, colour, (186, 124, 40), 0.42, branch=0.45)
    colour *= (1 - 0.10 * (edge_of(p, q, fin) < 0.012))[..., None]
    return colour, rounded(m, 0.022)


def paint_pectoral(m, p, q, fin):
    """A clear fan: strong yellow rays, the membrane between them open towards the edge."""
    colour = ramp(m.along, [0.0, 0.16, 0.45, 1.0], [(230, 154, 92), (242, 200, 118), (248, 224, 156), (246, 230, 178)])
    colour = rays_of(m, colour, ramp(m.along, [0.0, 0.5, 1.0], [(214, 142, 66), (218, 164, 68), (220, 176, 92)]), 0.75, branch=0.42, thickness=0.0052)
    colour *= (1 - 0.14 * step(0.10, 0.0, m.along))[..., None]
    return colour, rounded(m, 0.09)


def paint_pelvic(m, p, q, fin):
    """Whitish, yellow between the hind rays, pale blue along the front and the tip."""
    colour = ramp(m.position, [0.0, 0.25, 0.6, 1.0], [(244, 247, 252), (246, 242, 230), (244, 230, 188), (240, 222, 170)])
    colour = dotted(m, colour, (226, 164, 104), 5, 0.35)
    colour = rays_of(m, colour, (250, 246, 236), 0.50)
    colour = mix(colour, (150, 196, 234), 0.90 * ((edge_of(p, q, fin) < 0.013) | ((m.position < 0.07) & (m.along > 0.15))))
    return colour, rounded(m, 0.02)


FIN_PAINTERS = {"dorsal_1": paint_spines, "dorsal_2": paint_soft_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (198, 132, 122)), ("gills", (120, 62, 54))):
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

    # Hovering just above the ground, the head a little up: the broad pectorals fan in turn, it breathes.
    idle = animkit.Clip(2.8, 36)
    idle.rotate("body", lambda phase: (-4 + 0.6 * animkit.sine(phase, 1, 90), 0.4 * animkit.sine(phase, 1, 0), 0))
    animkit.yaw_wave(idle, [("rear", 1.2, 50), ("tail", 2.2, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * animkit.sine(phase, 3, l + 80), s * (-8 + 17 * animkit.sine(phase, 3, l)), s * 10 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 3 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # A short glide: two beats a second of tail stalk and tail, the front stiff, the spines half laid back.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 55), ("tail", 9.5, 110), ("caudal_fin", 12.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (22 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.72, 1))
    swim.hold("dorsal_fin_1", "rotation", (-2, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (12, sign * 34, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 18, 0))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.40, 1))
    dart.hold("dorsal_fin_1", "rotation", (-3, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    dart.hold("dorsal_fin_2", "rotation", (-2, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.45) + 0.12 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.42 + 0.16 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 12 * max(0.0, curl(phase))), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
