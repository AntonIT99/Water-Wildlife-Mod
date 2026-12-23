"""European perch (Perca fluviatilis): model, texture and animations.

    python tools/species/european_perch.py            writes the three asset files
    python tools/species/european_perch.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the snout to the
tip of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Proportions are measured from photographs and FishBase.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "european_perch"
WIDTH, HEIGHT = 512, 256
DENSITY = 112       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 168
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.620, 0.512, 0.060),
    (0.10, 0.672, 0.458, 0.102),
    (0.24, 0.750, 0.402, 0.150),
    (0.37, 0.812, 0.350, 0.190),
    (0.64, 0.955, 0.264, 0.252),
    (0.86, 1.100, 0.222, 0.296),
    (1.06, 1.215, 0.204, 0.324),
    (1.28, 1.285, 0.200, 0.320),
    (1.55, 1.300, 0.200, 0.306),
    (1.95, 1.250, 0.226, 0.272),
    (2.28, 1.150, 0.290, 0.226),
    (2.68, 1.020, 0.392, 0.170),
    (3.04, 0.915, 0.500, 0.120),
    (3.28, 0.870, 0.568, 0.085),
    (3.48, 0.880, 0.560, 0.060),
])
MOUTH_CORNER = 0.37
JOINTS = (2.28, 3.04, 3.48)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# widest point lies a little above half height.
BODY_SHAPE = [(0.40, 0.035), (0.74, 0.14), (0.96, 0.30), (1.00, 0.48), (0.88, 0.69), (0.50, 0.925)]
MID_SHAPE = [(0.44, 0.045), (0.78, 0.16), (0.97, 0.32), (1.00, 0.49), (0.90, 0.69), (0.54, 0.915)]
TAIL_SHAPE = [(0.48, 0.05), (0.82, 0.17), (0.98, 0.33), (1.00, 0.50), (0.94, 0.68), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.008, 0.020, 0.030, 0.030, 0.030, 0.018, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet."""
    return 0.572 - d * (0.572 - 0.442) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    ring = []
    for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)]):
        ring.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(ring)


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.80 * w, b + 0.36 * (m - b), z(d)), (0.44 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, shoulder, side):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*roof, z(d)), (*shoulder, z(d)), (w, side, z(d)), (w, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])


def rings():
    r3 = section(MOUTH_CORNER, [(0.45, 0.015), (0.80, 0.06), (0.975, 0.14), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    r3[4:] = chin_points(MOUTH_CORNER)
    gill = section([0.98, 1.00, 1.03, 1.07, 1.085, 1.03, 0.84, 0.68], [(0.40, 0.035), (0.74, 0.13), (0.96, 0.29), (1.0, 0.47), (0.90, 0.67), (0.56, 0.90)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.004)], axis=1)
    # the flesh of the tail stalk ends in a blunt point on the middle of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = 0.72 + (fork[:, 1] - 0.72) * 0.8
    fork[:, 2] += (0.09, 0.14, 0.21, 0.27, 0.27, 0.21, 0.14, 0.09)
    return [
        snout(0.00, (0.027, 0.616), (0.050, 0.606), 0.592),
        snout(0.10, (0.046, 0.667), (0.083, 0.652), 0.626),
        snout(0.24, (0.068, 0.744), (0.122, 0.724), 0.690),
        r3,
        section([0.64, 0.64, 0.64, 0.64, 0.63, 0.60, 0.54, 0.47], [(0.42, 0.02), (0.76, 0.07), (0.96, 0.15), (1.0, 0.52), (0.88, 0.74), (0.52, 0.94)]),
        section([0.84, 0.85, 0.86, 0.87, 0.85, 0.80, 0.66, 0.56], [(0.42, 0.03), (0.76, 0.10), (0.96, 0.24), (1.0, 0.48), (0.90, 0.70), (0.54, 0.92)]),
        gill,
        shoulder,
        section([1.28, 1.28, 1.29, 1.30, 1.30, 1.28, 1.22, 1.12], BODY_SHAPE),
        section(1.62, BODY_SHAPE),
        section(1.95, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.68, MID_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.28, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 11, 13, 15
EYE = dict(d=0.415, y=0.668, radius=0.10)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (425, 2), "pectoral": (418, 125), "dorsal_1": (2, 158), "dorsal_2": (156, 158), "anal": (257, 158),
          "pelvic": (338, 158), "eye": (4, 4), "jaw": (340, 205), "mouth": (392, 207), "gills": (402, 207)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    spines = [0.27, 0.38, 0.44, 0.47, 0.47, 0.46, 0.44, 0.415, 0.38, 0.34, 0.29, 0.235, 0.17, 0.10]
    dorsal_1 = lean(np.linspace(1.10, 2.28, 14), spines, np.linspace(12, 62, 14))
    soft = [0.15, 0.27, 0.35, 0.36, 0.355, 0.34, 0.32, 0.30, 0.28, 0.26, 0.24, 0.22, 0.195, 0.17, 0.15]
    dorsal_2 = lean(np.concatenate([[2.44, 2.47], np.linspace(2.52, 3.08, 13)]), soft, np.linspace(26, 58, 15))
    below = [0.18, 0.31, 0.40, 0.41, 0.39, 0.36, 0.33, 0.295, 0.26, 0.225, 0.19]
    anal = lean(np.concatenate([[2.63, 2.66], np.linspace(2.71, 3.07, 9)]), below, np.linspace(30, 60, 11), down=True)

    # Tail fin: a fan from the end of the tail stalk, shallowly forked, the lobes rounded.
    spread = np.linspace(-1, 1, 19)
    reach = np.interp(np.abs(spread), [0, 0.2, 0.45, 0.7, 0.85, 0.95, 1.0], [0.545, 0.56, 0.63, 0.72, 0.765, 0.755, 0.70])
    angle = np.radians(40 * spread)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((3.52, 0.72 + 0.15 * t), (hub + r * np.cos(a), 0.72 + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.5, 0.2, 0.7, 1], [0.33, 0.47, 0.56, 0.56, 0.47])
        angle = np.radians(-6 + 31 * t)
        base = np.array([0.02 * t, 0.075 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.37, 0.17), (0.47, 0.125), (0.50, 0.05), (0.48, -0.03), (0.42, -0.10), (0.34, -0.15)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.05, -0.05, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 3, 6, 10, 13]),
        "dorsal_2": Fin(dorsal_2, [0, 2, 8, 14]),
        "anal": Fin(anal, [0, 2, 6, 10]),
        "caudal": Fin(caudal, [0, 4, 9, 14, 18], embed=0.10),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], embed=0.06),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.262, 0.50, z(1.165)])
PECTORAL_ALONG = unit([0.56, -0.12, 0.82])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.095, 0.226, z(1.30)])
PELVIC_ALONG = unit([0.32, -0.36, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.70, 0))
    body = model.bone("body", "root", (0, 0.70, z(1.5)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.425, z(0.40)))
    model.bone("gill_left", "body", (-half_width(0.86), 0.62, z(0.85)))
    model.bone("gill_right", "body", (half_width(0.86), 0.62, z(0.85)))
    model.bone("dorsal_fin_1", "body", (0, top(1.10), z(1.10)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.44), z(2.44)))
    model.bone("anal_fin", "rear", (0, bot(2.63), z(2.63)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn its faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 3 and k >= 4:            # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 0.75, z(0.2)), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if k in (0, 6):
                mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        elif i == GILL_RING - 1 and 1 <= k <= 5:
            skin(model.mesh("gill_left" if side < 0 else "gill_right"), points, flat, attrs, side, axis(i, points))
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # The gill covers get a deep edge, so that the slit stays closed when they lift.
    edge = loft.rings[GILL_RING]
    for k in (1, 2, 3, 4, 5):
        for side in (1, -1):
            outer = [edge[k] * (side, 1, 1), edge[k + 1] * (side, 1, 1)]
            inner = [p * (0.76, 1, 1) + (0, 0, 0.004) for p in outer]
            model.mesh("gill_left" if side < 0 else "gill_right").add([outer[0], outer[1], inner[1], inner[0]], patch("gills", 4), outward=(0, 0, 1), island="gills")

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 5), (5, 6, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.84, 1) + centre - (0, 0, 0.11), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # back and belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.03):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below]
    chin = Loft([jaw_ring(0.008, tongue=0.002), jaw_ring(0.10), jaw_ring(0.24), jaw_ring(0.374, 1.015)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.5, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    cheek = [loft.rings[a][b] for a, b in ((3, 3), (4, 3), (4, 4), (3, 4))]
    centre, normal, _, _ = frame_of(cheek)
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
    inner = [eye_point(EYE["radius"] * 0.62, a, 0.024) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, 0.7, z(EYE["d"])), island="eye",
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
                  mouth=3, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw", "gill_left", "gill_right"))
    return model, parts




# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.25, 0.42, 0.58, 0.72, 0.86, 1.00],
                 [(50, 60, 34), (68, 80, 40), (110, 120, 50), (162, 156, 62), (202, 184, 84), (228, 210, 130), (242, 234, 194), (248, 244, 230)])
HEAD_TO_THROAT = ([0.00, 0.12, 0.28, 0.45, 0.62, 0.78, 1.00],
                  [(54, 60, 38), (76, 84, 46), (120, 126, 64), (164, 162, 90), (206, 196, 130), (234, 226, 188), (246, 242, 228)])
BAR_COLOUR = (30, 38, 28)
# Dark bars: where they cross the back, half width there, how far down the girth they reach, how
# far they lean towards the tail on the way down, how far the arms of a fork stand apart, strength.
BARS = [(1.20, 0.072, 0.58, -0.12, 0.074, 0.90), (1.58, 0.090, 0.66, -0.05, 0.0, 0.96), (1.97, 0.080, 0.70, 0.00, 0.090, 0.94),
        (2.34, 0.086, 0.68, 0.03, 0.0, 0.96), (2.68, 0.072, 0.66, 0.05, 0.066, 0.90), (2.99, 0.066, 0.63, 0.05, 0.0, 0.92),
        (3.27, 0.056, 0.60, 0.04, 0.0, 0.82), (3.53, 0.050, 0.80, 0.0, 0.0, 0.50)]
FORK_BELOW = 0.24  # share of the girth above which a forked bar has two arms
SCALE = (5.0, 4.0)  # texels: about 55 scales along the lateral line


def bars(d, t):
    """Strength 0..1 of the dark bars at a place on the flank."""
    d = d + 0.030 * (paintkit.noise(d * 8, t * 10, 3) - 0.5) * 2
    result = np.zeros(np.shape(d))
    for at, half, reach, slant, fork, strength in BARS:
        width = half * np.clip(1 - (np.clip(t, 0, None) / reach) ** 2.1, 0, 1)
        offset = np.abs(d - (at + slant * t))
        if fork:  # two arms on the upper flank, which join again in a saddle across the back
            open_ = np.clip(1 - t / FORK_BELOW, 0, 1)
            saddle = np.clip((0.11 - t) / 0.03, 0, 1)
            offset = np.abs(offset - fork * open_) * (1 - saddle) + np.maximum(offset - fork * open_, 0) * saddle
            width = width * (1 - 0.42 * np.minimum(open_ * 3, 1))
        edge = np.clip((width - offset) / 0.012 + 0.5, 0, 1) * np.clip((reach - t) / 0.05, 0, 1)
        result = np.maximum(result, edge * strength)
    return result


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    mottle = paintkit.noise(d * 5.5, t * 8, 1)

    # Trunk: back to belly, bars, scales.
    colour = paintkit.ramp(t, *BACK_TO_BELLY)
    colour = paintkit.mix(colour, (120, 150, 84), 0.16 * paintkit.step(0.35, 0.7, paintkit.noise(d * 3, t * 5, 9)) * paintkit.step(0.6, 0.3, t))
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    centre_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    centre_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    whole = mask[centre_y, centre_x]
    scale_d, scale_t = np.where(whole, d[centre_y, centre_x], d), np.where(whole, t[centre_y, centre_x], t)
    dark = 0.4 * bars(d, t) + 0.6 * bars(scale_d, scale_t)
    colour = paintkit.mix(colour, BAR_COLOUR, 0.84 * dark)
    scaled = paintkit.step(0.93, 0.74, t)  # the scales fade out on the belly
    rim = paintkit.step(0.42, 0.78, np.hypot(cx - 0.26, (cy - 0.5) * 0.95))
    chance = paintkit.cell_random(column, row, 5)
    glint = (chance > 0.9) * paintkit.step(0.2, 0.4, t) * paintkit.step(0.8, 0.6, t)
    colour *= (1 + scaled * (0.045 - 0.125 * rim + 0.07 * (chance - 0.5) + 0.09 * glint))[..., None]
    colour *= (1 + 0.08 * (mottle - 0.5))[..., None]
    # lateral line: arched like the back, one dark dash per scale
    line = np.interp(d, [1.05, 1.6, 2.3, 3.0, 3.5], [0.235, 0.26, 0.30, 0.40, 0.50])
    colour *= (1 - 0.2 * (np.abs(t - line) < 0.011) * (cx < 0.7))[..., None]
    colour *= (1 - 0.14 * paintkit.step(0.03, 0.0, t))[..., None]
    # the stalk of the tail runs out into the fin
    # Form, painted softly and the same on both sides, because the game lights each facet flat:
    # dark along the ridge of the back, a broad bright band with a sheen on the upper flank, a
    # turn into shadow low on the flank before the pale belly.
    colour = paintkit.mix(colour, (244, 236, 160), 0.16 * np.clip(1 - np.abs(t - 0.30) / 0.09, 0, 1) * (1 - dark))
    colour *= np.interp(t, [0.0, 0.07, 0.18, 0.30, 0.48, 0.66, 0.79, 0.90, 1.0], [0.82, 0.90, 1.0, 1.07, 1.0, 0.93, 0.84, 0.96, 1.0])[..., None]
    # a dark line where each fin stands on the body
    on_back = ((d > 1.08) & (d < 2.38)) | ((d > 2.42) & (d < 3.14))
    colour *= (1 - 0.30 * (t < 0.03) * on_back - 0.16 * (t > 0.982) * (d > 2.60) * (d < 3.10))[..., None]
    colour *= (1 - 0.30 * (np.hypot((d - 1.15) / 0.04, (y - 0.50) / 0.11) < 1))[..., None]
    # the stalk of the tail darkens into the base of the fin
    colour = paintkit.mix(colour, (92, 96, 62), 0.9 * paintkit.step(FIRST_CAUDAL - 0.3, FIRST_CAUDAL + 0.7, ring))
    # shadow under the edge of the gill cover, pale skin where the pectoral fin grows
    colour *= (1 - 0.46 * paintkit.step(GILL_RING + 1.30, GILL_RING + 1.0, ring) * (k > 0.6) * (k < 6.4))[..., None]
    colour = paintkit.mix(colour, (234, 204, 146), 0.6 * (np.hypot((d - 1.19) / 0.06, (y - 0.50) / 0.10) < 1))

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """The head has no scales but small ones on cheek and gill cover; its shapes are the bones under
    the skin. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = paintkit.noise(bd * 16, block(t) * 14, 2)  # by girth, not height: the crown is nearly level
    head = paintkit.ramp(t, *HEAD_TO_THROAT)
    head *= np.interp(t, [0.0, 0.08, 0.22, 0.40, 0.68, 0.82, 0.93, 1.0], [0.80, 0.92, 1.05, 1.0, 0.95, 0.87, 0.97, 1.0])[..., None]
    head = paintkit.mix(head, (92, 92, 60), 0.5 * paintkit.step(0.34, 0.05, d) * paintkit.step(0.6, 0.3, t))
    head *= (1 + 0.16 * (fleck - 0.5) + 0.06 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    head = paintkit.mix(head, (38, 44, 28), 0.36 * (fleck > 0.64) * paintkit.step(0.30, 0.14, t))
    # saddle across the nape, the first of the bars
    head = paintkit.mix(head, BAR_COLOUR, 0.5 * paintkit.step(0.075, 0.03, np.abs(d - 0.93 + 0.2 * t)) * paintkit.step(0.30, 0.12, t))

    # Cheek, then the gill cover behind the edge of the preopercle.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    cheek_line, _ = paintkit.polyline_distance(d, y, [(0.75, 0.93), (0.735, 0.66), (0.70, 0.49), (0.61, 0.405), (0.50, 0.38)])
    behind = (d > np.interp(y, [0.38, 0.405, 0.49, 0.66, 0.93], [0.50, 0.61, 0.70, 0.735, 0.75])) & (y < 0.95)
    cheek = ~behind & (d > EYE["d"] - 0.06) & (y < EYE["y"] + 0.02) & (y > 0.40) & (t < 0.8)
    head = paintkit.mix(head, (198, 182, 98), 0.34 * cheek)
    # relief: the cheek bulges below the eye and falls away towards the edge of the preopercle, the
    # gill cover towards its seam and its rear edge
    head *= (1 + cheek * (0.07 * np.clip(1 - np.hypot(d - 0.52, (y - 0.54) * 1.3) / 0.16, 0, 1) - 0.14 * paintkit.step(0.05, 0.0085, cheek_line)))[..., None]
    head *= (1 - 0.16 * behind * paintkit.step(0.06, 0.0085, cheek_line))[..., None]
    seam_y = np.interp(d, [0.76, 0.90, 1.04], [0.50, 0.485, 0.55])
    upper_plate, lower_plate = behind & (y > seam_y), behind & (y <= seam_y) & (t < 0.86)
    sheen = np.round(paintkit.step(0.40, 0.80, paintkit.noise(bd * 7, by * 9, 4)) * 3) / 3
    head = paintkit.mix(head, (120, 172, 130), 0.34 * upper_plate * sheen * paintkit.step(0.50, 0.62, y))
    head = paintkit.mix(head, (216, 192, 96), 0.30 * upper_plate * (paintkit.noise(bd * 9, by * 7, 14) > 0.55) * paintkit.step(0.82, 0.70, y))
    head = paintkit.mix(head, (236, 218, 150), 0.45 * lower_plate)
    plate_row = np.floor(ys / 3.0)
    plate_along = xs / 4.0 + 0.5 * (plate_row % 2)
    plate_rim = paintkit.step(0.40, 0.75, np.hypot(plate_along - np.floor(plate_along) - 0.28, (ys / 3.0 - plate_row - 0.5) * 0.9))
    plated = paintkit.step(0.50, 0.58, d) * paintkit.step(0.20, 0.27, t) * paintkit.step(0.80, 0.70, t) * (socket > 1.25)
    head *= (1 + plated * (0.035 - 0.10 * plate_rim))[..., None]
    head *= (1 - 0.24 * (np.abs(y - seam_y) < 0.005) * behind - 0.10 * behind * paintkit.step(0.035, 0.005, seam_y - y))[..., None]
    head = paintkit.mix(head, (56, 62, 38), 0.6 * (cheek_line < 0.0075))
    head = paintkit.mix(head, (238, 228, 168), 0.30 * (cheek_line > 0.0075) * (cheek_line < 0.02) * ~behind)
    # rays of the gill membrane under the cover
    membrane = paintkit.step(0.80, 0.84, t) * paintkit.step(0.50, 0.58, d) * paintkit.step(0.99, 0.95, t)
    head *= (1 - 0.10 * membrane * ((t * 26) % 1 < 0.3))[..., None]
    # dark blotch at the spine of the gill cover, pale membrane along its edge
    spine = rings()[GILL_RING][WIDEST]
    head = paintkit.mix(head, (34, 42, 44), 0.8 * (np.hypot((d - 1.03) / 0.05, (y - spine[1]) / 0.024) < 1))
    head = paintkit.mix(head, (226, 216, 164), 0.45 * (ring > GILL_RING - 0.07) * (k > 1) * (k < 6.2))
    # the eye sits in a dark ring
    head = paintkit.mix(head, (48, 54, 34), 0.62 * (socket < 1.24))
    head *= (1 - 0.14 * (socket >= 1.24) * paintkit.step(1.75, 1.24, socket))[..., None]

    # Upper jaw: lip, maxilla reaching below the eye, the cleft of the mouth; nostrils.
    cleft = mouth(d)
    upper = cleft + 0.030 + 0.050 * paintkit.step(0.06, 0.30, d) - 0.085 * paintkit.step(0.36, 0.455, d)
    maxilla = (d < 0.455) & (y > cleft) & (y < upper) & (t > 0.2)
    head = paintkit.mix(head, (184, 170, 114), 0.8 * maxilla)
    head = paintkit.mix(head, (84, 84, 52), 0.6 * maxilla * (y > upper - 0.0095) * (d > 0.05))
    head = paintkit.mix(head, (52, 36, 32), 0.85 * (d < 0.45) * (y > cleft - np.where(d > MOUTH_CORNER, 0.003, 0.02)) * (y < cleft + 0.0092) * (t > 0.2))
    for at in ((0.175, 0.690), (0.245, 0.722)):
        head = paintkit.mix(head, (30, 30, 24), 0.9 * (np.hypot(d - at[0], y - at[1]) < 0.0125))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = paintkit.ramp(k, [1.0, 1.3, 2.0, 3.0, 4.0], [(196, 184, 132), (212, 200, 150), (214, 204, 166), (236, 230, 206), (246, 242, 228)])
    colour = paintkit.mix(colour, (112, 106, 78), 0.6 * paintkit.step(0.10, 0.0, d) * paintkit.step(3.0, 1.6, k))
    colour *= (1 + 0.08 * (paintkit.noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return paintkit.mix(colour, (126, 108, 84), 0.6 * (k < 1.07))


def paint_eye(attrs):
    """Golden iris, dark pupil drawn out a little towards the snout, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.8, 0.0, 0.8], [(204, 122, 36), (232, 164, 48), (246, 206, 84)])
    colour = paintkit.mix(colour, (150, 92, 30), 0.55 * paintkit.step(0.70, 0.89, radius))
    pupil = np.hypot((a + 0.008) / (1.0 + 0.16 * (a < 0)), b) / EYE["radius"]
    colour = paintkit.mix(colour, (252, 226, 128), 0.8 * (pupil < 0.56))
    colour = np.where((pupil < 0.47)[..., None], (14, 14, 20), colour)
    colour = np.where((radius > 0.89)[..., None], (34, 38, 28), colour)
    colour = np.where((np.maximum(np.abs(a + 0.030), np.abs(b - 0.030)) < 0.0095)[..., None], (250, 250, 244), colour)
    return colour, radius <= 1.0


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal_1(m):
    """Grey membrane, pale spines standing out of a notched edge, the black blotch at the rear."""
    colour = paintkit.ramp(m.along, [0.0, 0.5, 1.0], [(136, 138, 102), (116, 120, 90), (78, 84, 68)])
    colour *= (1 + 0.14 * (paintkit.noise(m.position * 46, m.along * 5, 7) - 0.5))[..., None]
    blotch = paintkit.step(0.70, 0.79, m.position) * paintkit.step(1.05, 0.80, m.along)
    colour = paintkit.mix(colour, (22, 22, 26), 0.94 * blotch)
    colour = paintkit.mix(colour, (52, 56, 48), 0.5 * paintkit.step(0.17, 0.08, m.position) * paintkit.step(0.75, 0.35, m.along))
    colour *= (1 - 0.32 * paintkit.step(0.16, 0.0, m.along))[..., None]
    spine = paintkit.ramp(m.along, [0.0, 0.7, 1.0], [(206, 200, 152), (196, 188, 140), (150, 142, 104)])
    limit = 1 - 0.11 * (4 * m.across * (1 - m.across)) ** 0.8
    spines = m.ray < 0.0085
    return np.where(spines[..., None], spine, colour), (m.inside & (m.along <= limit)) | spines


def paint_dorsal_2(m):
    colour = paintkit.ramp(m.along, [0.0, 0.55, 1.0], [(156, 156, 100), (142, 144, 92), (100, 106, 74)])
    colour *= (1 + 0.10 * (paintkit.noise(m.position * 40, m.along * 6, 8) - 0.5))[..., None]
    colour *= (1 - 0.32 * paintkit.step(0.16, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (92, 96, 62), 0.0048, 0.6, first_spines=2)
    spines = (m.ray < 0.0075) & (m.position < 1.3 / 14) & ((m.across < 0.4) | (m.cell == 0))
    colour = np.where(spines[..., None], (200, 194, 146), colour)
    limit = 1 - 0.045 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0048)


def paint_red_fin(m, spines):
    """Anal and pelvic fins: orange-red, paler at the base, with whitish spines in front."""
    colour = paintkit.ramp(m.along, [0.0, 0.22, 0.55, 1.0], [(238, 204, 150), (236, 136, 58), (228, 92, 34), (236, 112, 48)])
    colour *= (1 + 0.10 * (paintkit.noise(m.position * 30, m.along * 5, 11) - 0.5) - 0.24 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (246, 166, 92), 0.0048, 0.6, first_spines=spines)
    front = (m.ray < 0.0085) & (m.position < (spines - 0.6) / (m.count - 1)) & ((m.across < 0.4) | (m.cell < spines - 1))
    colour = np.where(front[..., None], (244, 234, 212), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0048)


def paint_caudal(m):
    """Dusky olive, the lower lobe orange-red."""
    colour = paintkit.ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(92, 96, 62), (130, 126, 80), (128, 118, 72), (104, 98, 64)])
    red = np.clip((0.60 - m.position) / 0.34, 0, 1) * np.clip((m.along - 0.12) / 0.4, 0, 1) + 0.45 * np.clip((m.along - 0.72) / 0.28, 0, 1)
    colour = paintkit.mix(colour, (228, 98, 38), np.clip(red, 0, 1))
    colour *= (1 + 0.10 * (paintkit.noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = np.where(((m.ray < 0.0048) | ((np.abs(m.across - 0.5) * m.gap < 0.0048) & (m.along > 0.5)))[..., None], colour * 0.82, colour)
    limit = 1 - 0.03 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0048)


def paint_pectoral(m):
    """Pale and yellowish; reads as translucent beside the red fins."""
    colour = paintkit.ramp(m.along, [0.0, 0.14, 0.6, 1.0], [(230, 164, 104), (228, 200, 130), (232, 214, 150), (240, 228, 178)])
    colour *= (1 + 0.08 * (paintkit.noise(m.position * 30, m.along * 5, 13) - 0.5) - 0.22 * paintkit.step(0.10, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (188, 154, 88), 0.0048, 0.62, branch=0.6)
    limit = 1 - 0.09 * (1 - np.abs(2 * m.across - 1))
    # the membrane is clear: slits between the rays let the flank show through
    slit = (m.along > 0.34) & (m.along < 0.86) & (m.gap > 0.02) & (np.abs(np.abs(m.across - 0.5) - 0.25) < 0.11)
    return colour, m.inside & (m.along <= limit) & ~slit | (m.ray < 0.0048)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": lambda m: paint_red_fin(m, 2), "pelvic": lambda m: paint_red_fin(m, 1),
                "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (64, 30, 34)), ("gills", (58, 30, 30))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.0, 50), ("tail", 3.5, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 15 * animkit.sine(phase, 4, l)), s * 9 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-6 + 5 * animkit.sine(phase, 2, l + 60))))
    breath = lambda phase, lag: max(0.0, animkit.sine(phase, 2, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (5.5 * breath(phase, 0), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        idle.rotate(f"gill_{side}", lambda phase, s=sign: (0, s * 4.5 * breath(phase, 100), 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second. The wave grows and lags towards the tail; the head yaws
    # against it only a little.
    swim = animkit.Clip(0.5, 10)
    animkit.yaw_wave(swim, [("body", -2.2, 0), ("rear", 7.5, 55), ("tail", 11.0, 110), ("caudal_fin", 14.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (24 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 4))
    swim.hold("dorsal_fin_1", "scale", (1, 0.86, 1))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, spiny dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 20.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 31, sign * -6))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 14, sign * 10))
    dart.hold("dorsal_fin_1", "scale", (1, 0.22, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.8, 1))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.40 + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -21), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"gill_{side}", lambda phase, s=sign: (0, s * (2 + 5 * max(0.0, animkit.sine(phase, 2, 130))), 0))
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    names = sorted({face.island for face in faces})
    for index, name in enumerate(names):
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    if args.layout:
        check_layout(fish)
