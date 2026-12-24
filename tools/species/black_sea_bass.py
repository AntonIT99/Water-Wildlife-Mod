"""Black sea bass (Centropristis striata): model, textures and animations.

    python tools/species/black_sea_bass.py            writes the geometry, the animations and three textures
    python tools/species/black_sea_bass.py --layout   writes a texture that shows the layout instead

An adult of 32 cm total length at real size: 16 units to the block, so 5.12 units from the tip of the
lower jaw to the drawn-out tip of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the tips of the anal and pelvic fins near 0. Proportions are measured on
photographs of fish lying on their side, one of them with a ruler: head 31 % of the total length, greatest depth
28 %, tail stalk 11 %, dorsal fin from 30 to 71 %, anal fin from 54 to 66 %, pectoral fin 19 %.

Black sea bass begin as females and later turn into males. Three textures show the smoky brown female, the large
blue-black male and the pale young fish with its stripe. The dominant male also carries a fatty hump on the nape,
so he has a body of his own (`body_male`), whose forehead rises steeply
from the snout and rounds over the nape. His colours follow a breeding male photographed close up.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "black_sea_bass"
TEXTURES = {"usual": NAME, "male": f"{NAME}_male", "young": f"{NAME}_young"}
WIDTH, HEIGHT = 512, 256
DENSITY = 90        # texels per unit: a texel is about 0.7 mm of fish
EYE_DENSITY = 120
LENGTH = 5.12


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.10, 1.660, 0.440, 0.320),
    (1.54, 1.780, 0.360, 0.352),
    (1.95, 1.802, 0.340, 0.356),
    (2.40, 1.758, 0.350, 0.334),
    (2.80, 1.668, 0.400, 0.288),
    (3.25, 1.524, 0.550, 0.216),
    (3.70, 1.374, 0.720, 0.138),
    (3.90, 1.345, 0.762, 0.106),
    (4.08, 1.345, 0.765, 0.074),
    (4.40, 1.345, 0.765, 0.074),
])
JOINTS = (2.80, 3.70, 4.08)         # body | rear | tail | caudal fin
AXIS = 1.055                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.034), (0.76, 0.145), (0.96, 0.330), (1.00, 0.540), (0.87, 0.760), (0.54, 0.930)]
TAIL_SHAPE = [(0.44, 0.045), (0.78, 0.165), (0.96, 0.335), (1.00, 0.520), (0.86, 0.730), (0.54, 0.912)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to the
# sides. On rings 0 to 2 the points 4 and 5 are the crease above the lip and the lip's lower edge. Between
# points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.130, 0.000, 1.110), (0.098, 0.000, 1.088), (0.068, 0.000, 1.058), (0.050, 0.000, 1.030), (0.050, 0.000, 1.005),
     (0.026, 0.000, 0.945), (0.026, 0.000, 0.945), (0.110, 0.000, 0.960)],
    [(0.210, 0.000, 1.172), (0.200, 0.065, 1.160), (0.180, 0.112, 1.120), (0.150, 0.140, 1.050), (0.135, 0.148, 1.000),
     (0.112, 0.160, 0.915), (0.112, 0.160, 0.915), (0.176, 0.000, 0.930)],
    [(0.410, 0.000, 1.322), (0.410, 0.082, 1.310), (0.400, 0.142, 1.265), (0.385, 0.215, 1.035), (0.375, 0.228, 0.960),
     (0.360, 0.242, 0.822), (0.360, 0.242, 0.822), (0.390, 0.000, 0.850)],
    # behind the corner of the mouth, under the eye; the last points are the throat
    [(0.800, 0.000, 1.532), (0.800, 0.105, 1.516), (0.795, 0.192, 1.446), (0.785, 0.288, 1.100), (0.735, 0.294, 0.945),
     (0.625, 0.270, 0.738), (0.570, 0.150, 0.640), (0.550, 0.000, 0.628)],
    # the cheek
    [(1.000, 0.000, 1.622), (1.000, 0.122, 1.602), (0.996, 0.228, 1.513), (0.990, 0.318, 1.182), (0.985, 0.328, 0.962),
     (0.890, 0.294, 0.706), (0.785, 0.170, 0.578), (0.725, 0.000, 0.564)],
    # the edge of the preopercle
    [(1.200, 0.000, 1.688), (1.200, 0.135, 1.666), (1.195, 0.256, 1.560), (1.190, 0.338, 1.260), (1.235, 0.352, 0.980),
     (1.160, 0.310, 0.690), (1.000, 0.185, 0.530), (0.900, 0.000, 0.515)],
    # the rear edge of the gill cover, with its flat spine
    [(1.550, 0.000, 1.782), (1.550, 0.146, 1.755), (1.565, 0.284, 1.622), (1.680, 0.358, 1.320), (1.690, 0.366, 1.040),
     (1.560, 0.328, 0.690), (1.350, 0.195, 0.455), (1.180, 0.000, 0.432)],
]
STEP = (0.0, 0.0, 0.0, 0.036, 0.042, 0.038, 0.0, 0.0)  # how far the gill cover stands out from the shoulder

# The male's hump: how much wider and higher the three points nearest the middle of the back lie, by ring.
HUMP = {
    1: [(0.0, 0.030), (0.006, 0.026), (0.0, 0.0)],
    2: [(0.0, 0.140), (0.030, 0.118), (0.0, 0.0)],
    3: [(0.0, 0.205), (0.044, 0.172), (0.004, 0.026)],
    4: [(0.0, 0.216), (0.052, 0.188), (0.014, 0.056)],
    5: [(0.0, 0.214), (0.056, 0.192), (0.028, 0.090)],
    6: [(0.0, 0.166), (0.046, 0.150), (0.024, 0.074)],
    7: [(0.0, 0.166), (0.046, 0.150), (0.024, 0.074)],
    8: [(0.0, 0.050), (0.016, 0.044), (0.0, 0.016)],
}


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


def rings(male=False):
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.1 * np.array(STEP)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.09, 0.14, 0.21, 0.26, 0.27, 0.26, 0.18, 0.09)
    every = [
        *head,
        shoulder,
        section([1.96, 1.96, 1.98, 2.08, 2.12, 2.03, 1.84, 1.72], BODY_SHAPE),
        section(2.42, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.25, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]
    for i, shifts in HUMP.items() if male else ():
        every[i][:3, :2] += shifts
    return every


THROAT, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 10, 12, 13
EYE = dict(d=0.615, y=1.238, radius=0.124)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
SKIN_ROOM = 15      # texels above the skin, a whole number of rows of scales, for the male's hump
LAYOUT = {"skin": (2, 2 + SKIN_ROOM), "caudal": (408, 2), "pelvic": (412, 122), "pectoral": (372, 178), "dorsal_1": (2, 182), "dorsal_2": (146, 182), "anal": (274, 178),
          "jaw": (344, 123), "eye": (474, 218), "mouth": (474, 178), "gills": (484, 178)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES, SOFT = 10, 11


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin in two parts, which share the last spine: ten spines, the third the longest, each drawn
    # out into a fleshy tag, then the rounded soft lobe, which stands a little above the last spines.
    bases = np.linspace(1.56, 2.78, SPINES)
    lengths = [0.30, 0.47, 0.57, 0.56, 0.53, 0.50, 0.47, 0.45, 0.43, 0.42]
    angles = np.radians(np.linspace(20, 40, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(3.17, 2.060), (3.36, 2.105), (3.58, 2.080), (3.80, 1.970), (3.97, 1.800), (4.040, 1.620), (4.010, 1.480), (3.90, 1.390)], SOFT)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(2.86, 3.64, SOFT), soft))]
    # three spines, seven soft rays
    bases = np.concatenate([[2.81, 2.86, 2.92], np.linspace(2.98, 3.44, 7)])
    tips = np.concatenate([[(2.930, 0.270), (3.040, 0.180), (3.140, 0.120)], along_contour([(3.250, 0.050), (3.420, 0.020), (3.590, 0.065), (3.710, 0.175), (3.760, 0.320), (3.740, 0.450), (3.670, 0.540)], 7)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin with three lobes: the middle one round, the corners drawn out, the upper one into a short thread.
    def half(corner):
        return [(5.055, 0.080), (5.045, 0.165), (5.015, 0.250), (4.968, 0.335), (4.940, 0.415), (4.940, 0.495), (corner, 0.585), (4.680, 0.500)]
    tips = [(r, AXIS - h) for r, h in half(4.990)[::-1]] + [(5.058, AXIS)] + [(r, AXIS + h) for r, h in half(LENGTH)]
    caudal = [((4.14, AXIS + 0.275 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a very broad, round fan, the pelvic nearly as long, its front rays the longest.
    tips = along_contour([(0.700, 0.330), (0.850, 0.300), (0.950, 0.205), (0.985, 0.070), (0.955, -0.080), (0.870, -0.215), (0.735, -0.310), (0.560, -0.335), (0.410, -0.290)], 15)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.115, -0.115, 15), tips)]
    tips = [(0.700, 0.150), (0.790, 0.090), (0.780, -0.010), (0.700, -0.110), (0.560, -0.180), (0.410, -0.200)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.060, -0.060, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 6, 9]),
        "dorsal_2": Fin(dorsal_2, [0, 3, 5, 7, 9, 11]),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 9]),
        "caudal": Fin(caudal, [0, 1, 5, 8, 11, 15, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 7, 11, 14], embed=0.08),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pelvics sit a little
# ahead of the pectorals and hang down spread, the front edge lowest.
PECTORAL_ORIGIN = np.array([0.312, 0.840, z(1.70)])
PECTORAL_ALONG = unit([0.60, -0.24, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.130, 0.420, z(1.53)])
PELVIC_ALONG = unit([0.32, -0.40, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, -0.80, -0.40]), PELVIC_ALONG))

# The lower jaw: a trough, a little longer than the upper one. Ring 0 is again the profile on the plane of symmetry.
# Points: middle of the floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.120, 0.000, 0.890), (0.014, 0.000, 0.950), (0.000, 0.000, 0.898), (0.036, 0.000, 0.836), (0.100, 0.000, 0.785)],
    [(0.180, 0.000, 0.850), (0.098, 0.148, 0.922), (0.086, 0.152, 0.852), (0.134, 0.112, 0.775), (0.180, 0.000, 0.732)],
    [(0.380, 0.000, 0.790), (0.355, 0.226, 0.830), (0.355, 0.236, 0.756), (0.365, 0.142, 0.676), (0.375, 0.000, 0.656)],
    [(0.690, 0.000, 0.720), (0.635, 0.250, 0.762), (0.630, 0.257, 0.708), (0.610, 0.142, 0.632), (0.600, 0.000, 0.622)],
]
JAW_PIVOT = np.array([0.0, 0.750, z(0.63)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(1.95)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.56), z(1.56)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.80), z(2.80)))
    model.bone("anal_fin", "rear", (0, bot(2.82), z(2.82)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    # The male's skin is unrolled for itself, or the hump would stretch it; behind the hump both lie on the same texels.
    his = Loft(rings(male=True), DENSITY, anchor=WIDEST)
    widen_front(his)

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def add_skin(shape, mesh_of, segments):
        for i, k, side, points, flat, attrs in shape.quads(segments):
            mesh = mesh_of(i)
            if i < THROAT and k >= LIP:     # palate and back of the mouth
                mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
            elif i == GILL_RING:            # the edge of the gill cover
                if 1 < k < POINTS - 2:
                    mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
            else:
                # A point inside the body at this place. In the snout it lies further back, so that its front looks forward.
                height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in shape.rings[i:i + 2]]))
                inside = 0.0, height, float(np.mean([p[2] for p in points])) + (0.16 if i == 0 else 0.0)
                skin(mesh, points, flat, attrs, side, inside)

    model.male["body"] = Mesh()
    add_skin(loft, lambda i: body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal, range(len(loft.rings) - 1))
    add_skin(his, lambda i: model.male["body"], range(FIRST_REAR))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.42 * ring[:, 0].max()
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
            inside = (0, height, float(np.mean([p[2] for p in points])) + (0.13 if i == 0 else 0))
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.015) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.042) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            for mesh in (body, model.male["body"]):
                mesh.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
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
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))
    # The male's body is drawn from afar too, with its open mouth, and there the jaw vanishes: he needs one that stays.
    model.male["jaw"] = jaw
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. `look` is
# "usual" for females and smaller fish, "male" or "young".

# Each scale has a pale centre in a dark edge. Colours of the edge and of the centre from the back to the belly.
GIRTH_STOPS = [0.00, 0.12, 0.30, 0.52, 0.72, 0.88, 1.00]
EDGE = {"usual": [(50, 43, 40), (56, 48, 44), (66, 57, 52), (78, 69, 63), (98, 89, 82), (132, 122, 114), (154, 144, 136)],
        "male": [(17, 21, 32), (17, 21, 32), (18, 22, 32), (22, 26, 36), (30, 34, 44), (50, 54, 65), (70, 74, 84)],
        "young": [(144, 118, 96), (156, 131, 108), (178, 154, 132), (198, 178, 158), (214, 198, 182), (226, 214, 202), (232, 222, 212)]}
CENTRE = {"usual": [(84, 74, 65), (108, 97, 83), (168, 156, 132), (194, 184, 160), (196, 187, 168), (184, 175, 163), (172, 162, 153)],
          "male": [(74, 94, 122), (92, 114, 142), (122, 144, 170), (142, 160, 180), (132, 146, 162), (106, 115, 128), (94, 101, 112)],
          "young": [(166, 140, 116), (182, 158, 134), (204, 184, 162), (220, 204, 186), (230, 218, 204), (236, 226, 216), (238, 230, 220)]}
SCALE = (6, 5)      # texels: about 40 scales along the flank, in rows that run along the fish, every second one shifted
DOT = np.array([[0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
                [0.00, 0.60, 0.92, 0.92, 0.50, 0.00],
                [0.20, 1.00, 1.00, 1.00, 0.85, 0.05],
                [0.00, 0.60, 0.92, 0.92, 0.50, 0.00],
                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00]])
# Dusky bars across the flank: middle at the back, half width.
BARS = [(1.62, 0.10), (2.02, 0.12), (2.42, 0.13), (2.84, 0.13), (3.24, 0.12), (3.60, 0.10), (3.94, 0.09)]
# The large scales of a male's nape and gill cover: columns and rows of texels, and the pale centre of one.
BIG = (8, 7)
BIG_DOT = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.3, 0.8, 0.9, 0.9, 0.7, 0.2, 0.0],
                    [0.0, 0.8, 1.0, 1.0, 1.0, 1.0, 0.6, 0.0],
                    [0.1, 0.9, 1.0, 1.0, 1.0, 1.0, 0.8, 0.0],
                    [0.0, 0.8, 1.0, 1.0, 1.0, 1.0, 0.6, 0.0],
                    [0.0, 0.3, 0.8, 0.9, 0.9, 0.7, 0.2, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
STEEL, NIGHT, FROST = (120, 150, 196), (26, 33, 50), (196, 214, 236)    # his forehead, the ground of the nape, its scales
HEAD_STOPS = [0.0, 0.25, 0.55, 0.8, 1.0]              # from the throat to the crown
HEAD_TONES = {"usual": [(174, 164, 156), (150, 139, 130), (112, 100, 91), (90, 78, 70), (68, 58, 52)],
              "male": [(150, 158, 172), (146, 156, 174), (126, 142, 170), (112, 136, 178), (120, 148, 192)],
              "young": [(232, 222, 212), (224, 208, 194), (204, 178, 156), (172, 140, 114), (146, 116, 92)]}


def girths(male):
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings(male)])


def line(d, y, points, half, soft=0.008):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def scales(xs, ys):
    """How much each texel shows of the pale centre of its scale, 0..1, and a random number for each scale."""
    down = ys + np.rint(np.interp(xs, [130, 185, 260, 370], [2, 0, 4, 15])).astype(int)  # the rows sink towards the tail with the back
    row = down // SCALE[1]
    along = xs + 3 * (row % 2)
    single = paintkit.cell_random(along // SCALE[0], row, 5)
    # no two scales are alike: some show more of their centre than others
    return np.clip(DOT[down % SCALE[1], along % SCALE[0]] * (0.80 + 0.50 * single), 0, 1), single


def big_scales(xs, ys, d):
    """The male's large scales: how much each texel shows of the pale centre, a random number for each, and the
    length `d` of its middle, by which whole scales are taken or left."""
    row = ys // BIG[1]
    along = xs + 4 * (row % 2)
    single = paintkit.cell_random(along // BIG[0], row, 6)
    return BIG_DOT[ys % BIG[1], along % BIG[0]] * (0.78 + 0.22 * single), single, d + (3.5 - along % BIG[0]) / DENSITY


def stripe(d, y):
    """Strength of the young fish's black stripe, from the eye to the base of the tail fin."""
    middle = np.interp(d, [0.60, 1.10, 1.70, 2.50, 3.30, 4.40], [1.235, 1.245, 1.235, 1.190, 1.105, 1.045])
    half = np.interp(d, [0.60, 1.10, 1.80, 3.20, 4.35], [0.045, 0.070, 0.098, 0.088, 0.066])
    return step(half + 0.016, half - 0.016, np.abs(y - middle)) * step(0.62, 0.70, d)


def paint_skin(mask, attrs, look):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths(look == "male"))
    arc = t * girth  # distance from the middle of the back along the skin
    pale, single = scales(xs, ys - SKIN_ROOM)

    shade = np.clip(t + 0.04 * (noise(d * 3, t * 4, 1) - 0.5), 0, 1)
    edge, centre = ramp(shade, GIRTH_STOPS, EDGE[look]), ramp(shade, GIRTH_STOPS, CENTRE[look])
    # The bars darken the centres more than the edges, so that the rows of dots run through them.
    bars = np.zeros(mask.shape)
    for index, (at, half) in enumerate(BARS):
        away = np.abs(d - at - 0.10 * (t - 0.3) + 0.07 * (noise(t * 7 + index * 9, d, 20) - 0.5))
        bars = np.maximum(bars, step(half + 0.05, half - 0.05, away))
    bars *= step(0.90, 0.66, t) * (0.75 + 0.5 * (noise(d * 3, t * 5, 21) - 0.5))
    depth = {"usual": (0.14, 0.42), "male": (0.08, 0.32), "young": (0.05, 0.08)}[look]
    edge, centre = edge * (1 - depth[0] * bars)[..., None], centre * (1 - depth[1] * bars)[..., None]
    if look == "usual":     # smoke: some places are paler than others
        centre = centre * (1 + 0.30 * (noise(d * 2.4, t * 3.2, 22) - 0.5))[..., None]
    centre = centre * (0.90 + 0.18 * single)[..., None]
    strength = np.interp(t, [0.0, 0.10, 0.24, 0.80, 0.95, 1.0], [0.55, 0.75, 1.0, 1.0, 0.55, 0.3]) * step(4.30, 4.02, d)
    colour = mix(edge, centre, pale * strength)

    if look == "male":
        # duller and greyer towards the tail
        colour = mix(colour, colour.mean(axis=-1, keepdims=True) * 0.86, 0.75 * step(2.3, 4.1, d))
        near = step(2.45, 1.75, d) * step(0.60, 0.35, t)     # behind the nape the small scales are still bright
        colour = mix(colour, (134, 156, 184), 0.70 * near * pale)
        large, _, at = big_scales(xs, ys, d)
        nape = (at < 1.76) & (t < 0.40)
        ground = ramp(d, [0.80, 1.10, 1.45], [STEEL, (70, 90, 128), NIGHT])
        frost = ramp(d, [1.25, 1.55, 1.80], [FROST, (170, 190, 214), (134, 156, 184)])     # they dim towards the back
        colour = np.where(nape[..., None], mix(ground, frost, large * step(0.60, 0.30, t)), colour)
    if look == "young":
        dark = stripe(d, y)
        colour = mix(colour, mix(np.broadcast_to(np.array((42, 32, 32), float), colour.shape), (74, 58, 52), pale), 0.94 * dark)

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    form = np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0], [0.94, 0.97, 1.00, 1.03, 1.02, 1.05, 1.04, 1.06, 1.05, 1.08, 1.05, 1.04, 1.0])
    colour *= form[..., None]
    # lateral line, arched like the back
    line_at = np.interp(d, [1.6, 2.1, 2.8, 3.4, 3.7, 4.2], [0.215, 0.200, 0.215, 0.265, 0.330, 0.450])
    colour *= (1 - (0.05 if look == "young" else 0.16) * (np.abs(t - line_at) * girth < 0.008) * (d > 1.68))[..., None]
    # Darker where fins stand on the body, under the gill cover and round the base of the pectoral fin.
    colour *= (1 - 0.20 * (arc < 0.026) * (d > 1.62) * (d < 3.62))[..., None]
    colour *= (1 - 0.10 * ((girth - arc) < 0.03) * (d > 2.82) * (d < 3.44))[..., None]
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.42 * step(0.22, 0.02, behind) * step(1.6, 2.6, k) * step(6.4, 5.4, k))[..., None]
    colour *= (1 - 0.22 * step(1.0, 0.6, np.hypot((d - 1.76) / 0.09, (y - 0.82) / 0.13)))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t, arc, pale, colour, look, xs, ys), colour)


def paint_head(x, y, d, k, ring, t, arc, pale, trunk, look, xs, ys):
    """Smooth and of one tone, paler at the throat, with small pale scales on the gill cover and the hind cheek."""
    low, high = np.interp(d, [0.0, 0.6, 1.2, 1.7], [0.86, 0.66, 0.50, 0.43]), np.interp(d, [0.0, 0.41, 0.80, 1.20, 1.55], [1.05, 1.31, 1.51, 1.66, 1.75])
    height = np.clip((y - low) / (high - low), 0, 1)
    head = ramp(height + 0.10 * (noise(d * 5, y * 5, 60) - 0.5), HEAD_STOPS, HEAD_TONES[look])
    head *= (1 + 0.07 * (noise(d * 16, y * 16, 61) - 0.5))[..., None]
    side = step(1.9, 2.6, k)

    # Scales: strong on the gill cover, faint on the cheek, none on snout and jaws. The nape has those of the trunk.
    cover = step(PREOPERCLE + 0.12, PREOPERCLE + 0.30, ring) * step(GILL_RING - 0.04, GILL_RING - 0.16, ring) * side * step(0.16, 0.30, height)
    cheek = step(0.80, 1.00, d) * (ring < PREOPERCLE - 0.12) * side * step(0.22, 0.34, height)
    if look == "male":
        cover, cheek = 0 * cover, 0 * cheek     # his are larger, see below
    dot = (176, 164, 140) if look == "usual" else (232, 218, 200)
    head *= (1 - 0.14 * (cover + 0.4 * cheek) * (1 - pale))[..., None]
    head = mix(head, dot, pale * (0.62 * cover + 0.20 * cheek))
    nape = step(1.02, 1.36, d + 0.30 * np.clip(0.35 - arc, 0, 0.35)) * step(2.7, 1.9, k)
    head = mix(head, trunk, nape)

    if look == "male":      # large pale scales close together, and a dark smudge from the eye to the nostrils
        large, _, at = big_scales(xs, ys, d)
        behind_eye = step(0.80, 0.98, at) * (height > 0.42) * side * (ring < PREOPERCLE)
        plate = (ring > PREOPERCLE + 0.10) * step(GILL_RING, GILL_RING - 0.12, ring) * side * step(0.24, 0.36, height)
        head = mix(head, (72, 92, 130), 0.62 * np.maximum(0.75 * behind_eye, plate) * (1 - large) * (1 - nape))
        head = mix(head, FROST, large * np.maximum(0.55 * behind_eye, 0.72 * plate) * (1 - nape))
        head = mix(head, (30, 38, 58), 0.80 * line(d, y, [(0.50, 1.195), (0.30, 1.140)], 0.020, 0.022) * (k > 1.2))
    if look == "young":     # the stripe begins at the eye, and a trace of it lies on the snout
        head = mix(head, (62, 44, 40), 0.90 * stripe(d, y))
        head = mix(head, (112, 74, 58), 0.55 * line(d, y, [(0.10, 1.055), (0.48, 1.20)], 0.026, 0.02))

    # Relief: a pale rim and a crease at the preopercle, the edge of the gill cover with its flat spine, folds at the throat.
    behind = ring - PREOPERCLE
    pale_rim = {"usual": (158, 146, 134), "male": (164, 176, 196), "young": (240, 230, 218)}[look]
    head *= (1 - 0.30 * side * (behind >= 0) * (behind < 0.09) * step(6.8, 6.0, k))[..., None]
    head = mix(head, pale_rim, 0.40 * side * (behind < 0) * (behind > -0.06) * step(6.8, 6.0, k))
    head = mix(head, pale_rim, 0.40 * step(GILL_RING - 0.13, GILL_RING - 0.06, ring) * step(2.6, 3.2, k) * step(6.8, 6.0, k))
    if look != "young":
        head *= (1 - 0.30 * line(d, y, [(1.58, 1.225), (1.68, 1.215)], 0.012, 0.022))[..., None]
    head *= (1 - 0.16 * line(d, y, [(0.72, 0.700), (1.00, 0.610), (1.30, 0.570)], 0.010, 0.012))[..., None]
    form = np.interp(k, [0.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 7.0], [0.97, 1.00, 1.03, 1.02, 1.05, 1.03, 1.05, 1.04, 1.07, 1.03, 1.0])
    head *= form[..., None]

    # The eye sits in a dark socket, with a thin blue crescent below it. Two nostrils before it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, {"usual": (44, 36, 34), "male": (62, 76, 106), "young": (150, 116, 96)}[look], 0.55 * step(1.30, 1.12, socket) * (k > 1.5))
    if look == "usual":
        head = mix(head, (124, 170, 186), 0.65 * (np.abs(socket - 1.22) < 0.07) * (y < EYE["y"] - 0.02))
    for at, size in (((0.330, 1.175), 0.014), ((0.262, 1.130), 0.011)):
        head = mix(head, (26, 20, 22), 0.85 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.2))

    # Upper lip: a crease, then the thick roll, dark where it meets the lower one. The maxilla ends in a broad blunt plate.
    tones = {"usual": [(88, 76, 70), (138, 126, 118), (158, 146, 138), (128, 116, 108), (58, 48, 46)],
             "male": [(72, 86, 116), (108, 124, 154), (126, 142, 170), (98, 112, 140), (36, 42, 58)],
             "young": [(168, 138, 118), (204, 180, 162), (218, 198, 182), (194, 168, 150), (112, 82, 70)]}[look]
    lip = (ring < THROAT) * (k > 4.0) * step(THROAT - 0.05, THROAT - 0.4, ring)
    head = mix(head, ramp(k, [4.0, 4.25, 4.6, 4.85, 5.0], tones), 0.92 * lip)
    head *= (1 - 0.30 * (ring < THROAT) * step(0.22, 0.08, np.abs(k - 3.98)) * step(2.9, 2.2, ring))[..., None]
    head = mix(head, tones[2], 0.80 * line(d, y, [(0.42, 0.895), (0.640, 0.835)], 0.046, 0.012) * (k > 3.6) * (ring > 2))
    head *= (1 - 0.40 * line(d, y, [(0.38, 0.958), (0.56, 0.910), (0.695, 0.880), (0.705, 0.815), (0.665, 0.770)], 0.007, 0.010) * (k > 3.4))[..., None]
    return head


def paint_jaw(attrs, look):
    """Pale lip, dark where the mouth closes, and a pale chin."""
    y, d, k = attrs[..., 1], attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    tones = {"usual": [(58, 48, 46), (134, 122, 114), (166, 155, 147), (128, 117, 110), (152, 141, 133), (174, 164, 156), (180, 170, 162)],
             "male": [(36, 42, 58), (124, 138, 160), (160, 172, 188), (118, 130, 150), (142, 152, 168), (154, 162, 176), (156, 162, 174)],
             "young": [(112, 82, 70), (206, 184, 168), (224, 208, 194), (198, 176, 160), (220, 206, 194), (230, 220, 210), (234, 226, 216)]}[look]
    colour = ramp(k, [1.0, 1.15, 1.5, 1.95, 2.1, 2.6, 4.0], tones)
    return colour * (1 + 0.06 * (noise(d * 12, y * 12, 65) - 0.5))[..., None]


def paint_eye(attrs, look):
    """Red to orange ring round a large blue-black pupil with a thin golden edge; paler and more golden in the male."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    tones = {"usual": [(206, 104, 56), (188, 76, 42), (126, 50, 34)], "male": [(196, 150, 92), (172, 112, 70), (96, 66, 62)], "young": [(240, 138, 82), (230, 98, 52), (178, 70, 44)]}[look]
    colour = ramp(b, [-0.9, 0.0, 0.9], tones)
    pupil = np.hypot(np.where(a < 0, a * 0.90, a), b)  # drawn out a little towards the snout
    colour = np.where((pupil < 0.60)[..., None], (222, 176, 98), colour)
    colour = np.where((pupil < 0.50)[..., None], (14, 14, 26), colour)
    colour = mix(colour, (38, 50, 92), 0.65 * (pupil < 0.47) * step(0.05, -0.45, b))
    colour = np.where((radius > 0.93)[..., None], {"usual": (52, 38, 36), "male": (34, 42, 60), "young": (150, 104, 84)}[look], colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.095)[..., None], (232, 238, 244), colour)
    return colour, radius <= 1.02


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0075):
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


# Colours of the fins: membrane at the base, membrane at the edge, rays, dashes, hem.
FIN_TONES = {"usual": ((74, 61, 55), (52, 43, 42), (98, 84, 74), (194, 186, 170), (206, 208, 208)),
             "male": ((32, 36, 47), (19, 21, 29), (58, 64, 78), (196, 208, 216), (232, 240, 246)),
             "young": ((206, 184, 162), (220, 204, 186), (182, 154, 128), (236, 226, 214), (232, 224, 214))}


def paint_dorsal(m, p, q, fin, look, spiny):
    """Dark, with rows of white dashes that climb towards the tail. The spines end in white fleshy tags."""
    base, outer, ray, dash, hem = FIN_TONES[look]
    colour = ramp(m.along, [0.0, 1.0], [base, outer])
    colour *= (1 + 0.10 * (noise(p * 9, q * 9, 81) - 0.5))[..., None]
    count = 4.2 if spiny else 6.0
    at = m.along * count - 0.55 * m.across + (0.0 if spiny else 0.4)
    at = np.abs(at - np.floor(at) - 0.5)
    marks = (at < (0.19 if spiny else 0.20)) & (m.across > 0.12) & (m.across < (0.90 if spiny else 0.80)) & (m.along > 0.06) & (m.along < (0.80 if spiny else 0.93))
    colour = mix(colour, dash, (0.80 if look != "young" else 0.45) * marks)
    if look == "young":     # the blotch on the last spines
        blotch = np.hypot((p - 0.45 * (q - top(p)) - 2.52) / 0.17, (q - top(p) - 0.17) / 0.14)
        colour = mix(colour, (44, 34, 36), 0.94 * step(1.12, 0.88, blotch))
    if not spiny:
        colour = rays_of(m, colour, ray, 0.55, branch=1.2)
        colour = mix(colour, hem, (0.55 if look == "male" else 0.22) * (edge_of(p, q, fin) < 0.016))
        colour *= (1 - 0.18 * step(0.10, 0.0, m.along))[..., None]
        return colour, rounded(m, 0.03)
    spines = (m.ray < np.interp(m.along, [0.0, 0.7, 1.0], [0.014, 0.010, 0.011])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.60, 0.78, 0.84, 1.0], [ray, ray, ray, hem, hem]), colour)
    colour *= (1 - 0.18 * step(0.12, 0.0, m.along))[..., None]
    # behind each spine the membrane reaches nearly up to its tag and falls away to the next one
    limit = np.interp(m.across, [0.0, 0.15, 0.55, 1.0], [0.90, 0.86, 0.70, 0.74])
    # the last spine leans on the soft part, where the membrane does not sink
    limit = np.where(m.cell == SPINES - 2, np.maximum(limit, 0.80), limit)
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_anal(m, p, q, fin, look):
    """Dark, with a few faint dashes near the base and a pale edge."""
    base, outer, ray, dash, hem = FIN_TONES[look]
    colour = ramp(m.along, [0.0, 0.35, 1.0], [mix(np.array(base, float), dash, 0.18), base, outer])
    at = m.along * 5
    colour = mix(colour, dash, 0.30 * (np.abs(at - np.floor(at) - 0.5) < 0.2) * (np.abs(m.across - 0.5) < 0.28) * (m.along < 0.7))
    colour = rays_of(m, colour, ray, 0.65, branch=0.55)
    colour = mix(colour, hem, (0.85 if look == "male" else 0.50) * (edge_of(p, q, fin) < 0.017))
    return colour, rounded(m, 0.02)


def paint_caudal(m, p, q, fin, look):
    """Dark, with rows of pale dashes between the rays near the base, and white outer edges."""
    base, outer, ray, dash, hem = FIN_TONES[look]
    colour = ramp(m.along, [0.0, 0.5, 1.0], [base, mix(np.array(base, float), outer, 0.6), outer])
    at = m.along * 7 + 0.5 * (m.cell % 2)
    colour = mix(colour, dash, np.interp(m.along, [0.05, 0.5, 0.95], [0.62, 0.42, 0.10]) * (np.abs(at - np.floor(at) - 0.5) < 0.2) * (np.abs(m.across - 0.5) < 0.30))
    colour = rays_of(m, colour, ray, 0.60, branch=0.45)
    if look == "young":     # the stripe runs out on the fin
        colour = mix(colour, (52, 40, 38), 0.90 * step(0.075, 0.045, np.abs(q - AXIS + 0.008)) * step(0.42, 0.22, m.along))
    margin = np.minimum(np.minimum(m.position, 1 - m.position) * 16, 9)
    colour = mix(colour, hem, 0.85 * (margin < np.interp(m.along, [0.0, 0.4, 1.0], [0.0, 0.45, 1.25])))
    colour = mix(colour, hem, (0.65 if look == "male" else 0.40) * (edge_of(p, q, fin) < 0.017))
    return colour, rounded(m, 0.03)


def paint_pectoral(m, p, q, fin, look):
    """A plain, thinner fin: olive brown membrane, paler rays, faint rows of darker spots."""
    membrane, ray, spot = {"usual": ([(92, 78, 62), (118, 103, 80), (126, 112, 88)], (164, 148, 116), (88, 74, 58)),
                           "male": ([(44, 48, 58), (60, 65, 76), (72, 77, 88)], (118, 126, 140), (34, 38, 48)),
                           "young": ([(214, 190, 166), (226, 210, 192), (232, 220, 206)], (200, 176, 150), (206, 184, 162))}[look]
    colour = ramp(m.along, [0.0, 0.4, 1.0], membrane)
    at = m.along * 6
    colour = mix(colour, spot, 0.25 * (np.abs(at - np.floor(at) - 0.5) < 0.22) * (np.abs(m.across - 0.5) < 0.34))
    colour = rays_of(m, colour, ray, 0.50, branch=0.22, thickness=0.008)
    colour *= (1 - 0.18 * step(0.12, 0.0, m.along))[..., None]
    return colour, rounded(m, 0.03)


def paint_pelvic(m, p, q, fin, look):
    """Nearly black between paler rays, with a white front edge and tip; whitish in the young."""
    base, outer, ray, dash, hem = FIN_TONES[look]
    if look == "young":
        base, outer, ray = (228, 218, 206), (238, 232, 224), (206, 188, 170)
    colour = ramp(m.along, [0.0, 0.3, 1.0], [mix(np.array(base, float), dash, 0.2), base, outer])
    colour = rays_of(m, colour, mix(np.array(ray, float), dash, 0.25), 0.75, branch=0.40, thickness=0.009)
    colour = mix(colour, hem, 0.80 * ((edge_of(p, q, fin) < 0.017) & (m.position < 0.7) | ((m.position < 0.07) & (m.along > 0.15))))
    return colour, rounded(m, 0.05)


FIN_PAINTERS = {"dorsal_1": lambda *a: paint_dorsal(*a, spiny=True), "dorsal_2": lambda *a: paint_dorsal(*a, spiny=False),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"usual": (("mouth", (176, 146, 138)), ("gills", (44, 34, 34))), "male": (("mouth", (150, 142, 164)), ("gills", (16, 19, 28))),
         "young": (("mouth", (214, 172, 158)), ("gills", (150, 118, 104)))}


def his_faces(model):
    return [face for name, bone in model.bones.items() for face in model.male.get(name, bone.mesh).faces]


def paint(model, parts, look):
    faces = his_faces(model) if look == "male" else model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs, form: paint_jaw(attrs, form))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs, look)[mask]
        alpha |= mask
    for name, plain in PLAIN[look]:
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs, look)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin, look)
        inside = True if name == "dorsal_1" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering just above the ground: the broad pectorals fan in turn, it breathes.
    idle = animkit.Clip(2.8, 36)
    idle.rotate("body", lambda phase: (-2 + 0.6 * animkit.sine(phase, 1, 90), 0.4 * animkit.sine(phase, 1, 0), 0))
    animkit.yaw_wave(idle, [("rear", 1.2, 50), ("tail", 2.2, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (8 * animkit.sine(phase, 3, l + 80), s * (-4 + 20 * animkit.sine(phase, 3, l)), s * 11 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 3 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising slowly: two beats a second of tail stalk and tail, the front stiff, and the pectorals scull along.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 5.0, 55), ("tail", 8.5, 110), ("caudal_fin", 11.0, 170)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 1, l + 80), s * (10 + 13 * animkit.sine(phase, 1, l)), s * (3 + 6 * animkit.sine(phase, 1, l + 80))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.78, 1))
    swim.hold("dorsal_fin_1", "rotation", (-1.5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (10, sign * 32, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 18, 0))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.42, 1))
    dart.hold("dorsal_fin_1", "rotation", (-3.5, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.65, 1))
    dart.hold("dorsal_fin_2", "rotation", (-6.5, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.45) + 0.12 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.36 - AXIS + 0.24 * max(0.0, -curl(phase)), 0))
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


def check_layout(faces):
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; the male {len(his_faces(fish))}, of these {sum(len(mesh.faces) for mesh in fish.male.values())} his own")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish.faces())
        check_layout(his_faces(fish))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, form)))
