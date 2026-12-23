"""Saddled seabream (Oblada melanura): model, texture and animations.

    python tools/species/saddled_seabream.py            writes the three asset files
    python tools/species/saddled_seabream.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. The outline is measured from a photograph of a living fish seen
exactly from the side, the fins from Cuvier and Valenciennes' plate and the counts from FishBase
(D XI,13-14; A III,12-14); the width follows the cross-section drawn on that plate.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "saddled_seabream"
WIDTH, HEIGHT = 512, 256
DENSITY = 120       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 168
LENGTH = 3.2
AXIS = 0.72         # height of the middle of the tail stalk; the fish is widest at about this height


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.706, 0.576, 0.062),
    (0.06, 0.782, 0.560, 0.088),
    (0.12, 0.838, 0.530, 0.106),
    (0.16, 0.868, 0.504, 0.116),
    (0.24, 0.914, 0.444, 0.135),
    (0.32, 0.950, 0.396, 0.150),
    (0.40, 0.980, 0.356, 0.162),
    (0.56, 1.028, 0.296, 0.184),
    (0.72, 1.076, 0.256, 0.200),
    (0.88, 1.116, 0.228, 0.210),
    (1.04, 1.136, 0.214, 0.214),
    (1.20, 1.146, 0.204, 0.213),
    (1.36, 1.148, 0.200, 0.208),
    (1.52, 1.140, 0.204, 0.199),
    (1.68, 1.124, 0.216, 0.185),
    (1.84, 1.100, 0.240, 0.166),
    (2.00, 1.060, 0.296, 0.140),
    (2.08, 1.024, 0.336, 0.124),
    (2.16, 0.976, 0.396, 0.106),
    (2.24, 0.916, 0.476, 0.088),
    (2.32, 0.852, 0.556, 0.072),
    (2.40, 0.822, 0.600, 0.060),
    (2.48, 0.816, 0.616, 0.052),
    (2.58, 0.826, 0.606, 0.030),
])
MOUTH_CORNER = 0.12
JOINTS = (1.68, 2.30, 2.58)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A compressed oval, widest a little
# above half height; seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.37, 0.030), (0.71, 0.125), (0.94, 0.275), (1.00, 0.45), (0.90, 0.67), (0.52, 0.91)]
MID_SHAPE = [(0.40, 0.035), (0.74, 0.135), (0.95, 0.285), (1.00, 0.46), (0.91, 0.67), (0.55, 0.905)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.32), (1.00, 0.49), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.006, 0.016, 0.026, 0.028, 0.024, 0.012, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth, slanting down towards its corner."""
    return 0.636 - d * (0.636 - 0.602) / MOUTH_CORNER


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
    return [(w, m, z(d)), (0.82 * w, b + 0.40 * (m - b), z(d)), (0.46 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, shoulder, side):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*roof, z(d)), (*shoulder, z(d)), (w, side, z(d)), (w, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])


GILL_SWEEP = [0.63, 0.64, 0.67, 0.72, 0.74, 0.70, 0.58, 0.47]  # the rear edge of the gill cover


def rings():
    r3 = section(MOUTH_CORNER, [(0.46, 0.03), (0.82, 0.095), (0.97, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    r3[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.38, 0.03), (0.72, 0.12), (0.95, 0.27), (1.0, 0.46), (0.90, 0.68), (0.54, 0.91)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.004)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.12
    fork[:, 2] += (0.10, 0.13, 0.16, 0.18, 0.18, 0.16, 0.13, 0.10)
    return [
        snout(0.004, (0.029, 0.708), (0.054, 0.696), 0.672),
        snout(0.06, (0.041, 0.777), (0.074, 0.757), 0.715),
        r3,
        # the eye sits on the flat between this ring and the one before
        section([0.44, 0.44, 0.44, 0.45, 0.45, 0.43, 0.39, 0.34], [(0.40, 0.022), (0.74, 0.085), (0.95, 0.20), (1.0, 0.64), (0.86, 0.81), (0.50, 0.95)]),
        section([0.58, 0.58, 0.59, 0.60, 0.60, 0.57, 0.50, 0.41], [(0.39, 0.028), (0.73, 0.105), (0.95, 0.24), (1.0, 0.50), (0.89, 0.73), (0.53, 0.93)]),
        gill,
        shoulder,
        section([0.98, 0.98, 0.99, 1.00, 1.00, 0.98, 0.93, 0.86], BODY_SHAPE),
        section(1.32, BODY_SHAPE),
        section(1.50, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.92, BODY_SHAPE),
        section(2.12, MID_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.45, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 10, 13, 15
EYE_QUAD = 2    # the segment that carries the eye
EYE = dict(d=0.306, y=0.712, radius=0.100)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (332, 2), "pelvic": (430, 2), "eye": (430, 40), "mouth": (474, 40), "gills": (484, 40), "crease": (494, 40), "jaw": (474, 52),
          "dorsal_1": (2, 152), "dorsal_2": (126, 152), "anal": (223, 152), "pectoral": (313, 152)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_SPINES, ANAL_SPINES = 11, 3
DORSAL_END, ANAL_END = 2.26, 2.24


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One dorsal fin: eleven spines, then the soft rays without a notch. The first soft ray ends the
    # front part and begins the rear part, which hinges on it at the joint of the body.
    spines = [0.105, 0.19, 0.25, 0.28, 0.285, 0.275, 0.262, 0.248, 0.235, 0.224, 0.215]
    soft = [0.212, 0.212, 0.208, 0.203, 0.196, 0.188, 0.178, 0.167, 0.155, 0.143, 0.131, 0.120, 0.110, 0.100]
    spine_bases = np.linspace(0.93, 1.615, DORSAL_SPINES)
    dorsal_1 = lean([*spine_bases, JOINTS[0]], [*spines, soft[0]], [*np.linspace(20, 47, DORSAL_SPINES), 49])
    dorsal_2 = lean(np.linspace(JOINTS[0], DORSAL_END, 14), soft, np.linspace(49, 64, 14))
    below = [0.06, 0.11, 0.15, 0.165, 0.165, 0.16, 0.154, 0.147, 0.139, 0.131, 0.123, 0.115, 0.107, 0.099, 0.091, 0.083]
    anal = lean(np.concatenate([[1.70, 1.74, 1.78], np.linspace(1.83, ANAL_END, 13)]), below, np.linspace(36, 63, 16), down=True)

    # Tail fin: a fan from the end of the tail stalk, deeply forked, the lobes pointed.
    spread = np.linspace(-1, 1, 21)
    reach = np.interp(np.abs(spread), [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0], [0.315, 0.32, 0.375, 0.475, 0.625, 0.80, 0.775])
    angle = np.radians(45 * spread)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((2.60, AXIS + 0.10 * t), (hub + r * np.cos(a), AXIS + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [0.17, 0.27, 0.43, 0.61, 0.72, 0.70])
        angle = np.radians(-9 + 13 * t)
        base = np.array([0.018 * t, 0.060 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.33, 0.115), (0.375, 0.075), (0.38, 0.025), (0.35, -0.025), (0.30, -0.07), (0.235, -0.10)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.04, -0.04, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 5, 8, 11]),
        "dorsal_2": Fin(dorsal_2, [0, 4, 9, 13]),
        "anal": Fin(anal, [0, 3, 9, 15]),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], embed=0.10),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.190, 0.585, z(0.80)])
PECTORAL_ALONG = unit([0.30, -0.05, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.08, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.062, 0.232, z(1.00)])
PELVIC_ALONG = unit([0.17, -0.24, 0.955])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.66, -0.75, 0]), PELVIC_ALONG))
# The soft dorsal and the anal fin stand on a sloping base. They fold by shrinking towards a pivot at
# the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.02, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.02, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.70, 0))
    body = model.bone("body", "root", (0, 0.70, z(1.1)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.55, z(0.15)))
    model.bone("dorsal_fin_1", "body", (0, 1.10, z(1.3)))
    model.bone("dorsal_fin_2", "rear", DORSAL_2_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low
    SKIN_CORNER[:] = corner

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 2 and k >= 4:            # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 0.78, z(0.07)), island="mouth")
        elif i == GILL_RING:            # the step under the edge of the gill cover, in its own shadow
            name = "gills" if 2 <= k <= 4 else "crease"   # black only where the fish carries its dark line
            mesh.add(points, patch(name, 4), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 5), (5, 6, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.10), (FIRST_TAIL, tail, 0.07), (FIRST_CAUDAL, caudal, 0.05)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # back and belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open. Its tip lies a little ahead of the upper jaw's.
    def jaw_ring(d, scale=1.0, tongue=0.022):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below]
    chin = Loft([jaw_ring(0.0, tongue=0.002), jaw_ring(0.04), jaw_ring(0.08), jaw_ring(MOUTH_CORNER + 0.004, 1.015)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.62, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    cheek = [loft.rings[a][b] for a, b in ((EYE_QUAD, 3), (EYE_QUAD + 1, 3), (EYE_QUAD + 1, 4), (EYE_QUAD, 4))]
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.014) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.024) for a in angles]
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
                  mouth=2, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# Silver is painted as a range of cool greys: steel blue on the back, a bright band below the
# lateral line, a turn into shadow low on the flank and a white belly. The game lights the back
# fully and the flanks at about half, so the flanks are painted lighter than they are to appear.

BACK_TO_BELLY = ([0.00, 0.06, 0.14, 0.22, 0.28, 0.36, 0.50, 0.66, 0.80, 0.92, 1.00],
                 [(36, 46, 66), (46, 60, 84), (64, 82, 108), (104, 124, 150), (200, 212, 226), (228, 235, 243), (224, 231, 241),
                  (218, 226, 237), (232, 237, 245), (246, 248, 251), (252, 253, 254)])
HEAD_TO_THROAT = ([0.00, 0.08, 0.18, 0.28, 0.42, 0.60, 0.78, 1.00],
                  [(38, 48, 68), (48, 62, 86), (70, 88, 114), (136, 154, 178), (234, 239, 246), (230, 236, 245), (240, 244, 249), (252, 253, 254)])
LINE_COLOUR = (44, 50, 66)
SADDLE = (2.30, 2.545)  # the black saddle on the tail stalk
SADDLE_LOW = 0.648     # it reaches down to this height and leaves the lower edge of the stalk silver
SCALE = (4.0, 6.0)  # texels: about 55 scales along the lateral line; rows a little deeper than the fish's, so that their lines stay apart at a distance
LATERAL_LINE = ([0.66, 0.80, 0.98, 1.20, 1.38, 1.60, 1.92, 2.12, 2.28, 2.58], [0.868, 0.892, 0.922, 0.944, 0.944, 0.928, 0.876, 0.806, 0.752, AXIS])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    mottle = paintkit.noise(d * 5.5, t * 8, 1)

    colour = paintkit.ramp(t, *BACK_TO_BELLY)
    # Scales lie in rows that run straight along the fish and draw together towards the tail stalk.
    squeeze = np.interp(d, [1.5, 2.2], [1.0, 0.80])
    rows = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / (SCALE[1] * squeeze) + 0.5
    row = np.floor(rows)
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, rows - row
    scaled = paintkit.step(0.99, 0.86, t)  # the scales fade out on the belly
    rim = paintkit.step(0.40, 0.80, np.hypot(cx - 0.25, (cy - 0.5) * 0.95))
    chance = paintkit.cell_random(column, row, 5)
    bright = paintkit.step(0.24, 0.32, t) * paintkit.step(0.78, 0.60, t)
    glint = (chance > 0.90) * bright
    back = paintkit.step(0.27, 0.20, t)
    colour *= (1 + scaled * (0.04 - (0.12 + 0.09 * back + 0.05 * paintkit.step(0.5, 0.7, t)) * rim + 0.06 * (chance - 0.5) + 0.06 * glint + 0.05 * (0.5 - cy)))[..., None]
    colour = paintkit.mix(colour, (176, 200, 228), 0.12 * paintkit.step(0.45, 0.7, paintkit.noise(d * 3, t * 5, 9)) * bright)
    colour *= (1 + 0.05 * (mottle - 0.5))[..., None]

    # The lateral line follows the curve of the back. Below it a dark line runs along the middle of
    # each row of scales, a dash per scale; above it the rows are only dotted.
    line_y = np.interp(d, *LATERAL_LINE)
    below = y < line_y - 0.012
    # a line is one dark texel with a softer one under it: thin lines alone would flicker at a distance
    core = np.where(cy < 0.5, (cy >= 0.5 - 1 / (SCALE[1] * squeeze)) * 1.0, (cy < 0.5 + 1 / (SCALE[1] * squeeze)) * 0.45) * (1 - 0.5 * (cx > 0.76))
    trunk = paintkit.step(GILL_RING + 1.02, GILL_RING + 1.25, ring) * paintkit.step(2.20, 2.02, d)
    strength = np.where(below, 0.68 * paintkit.step(0.72, 0.60, t), 0.30 * paintkit.step(0.05, 0.12, t) * (cx < 0.5))
    colour = paintkit.mix(colour, LINE_COLOUR, strength * core * trunk)
    on_line = (np.abs(y - line_y) < 0.0085) & (d < SADDLE[0]) & (ring > GILL_RING + 1)
    colour = paintkit.mix(colour, (50, 58, 76), 0.62 * on_line * (cx < 0.82))
    colour = paintkit.mix(colour, (236, 242, 248), 0.30 * (np.abs(y - line_y + 0.016) < 0.0075) * (d < SADDLE[0] - 0.1) * (ring > GILL_RING + 1))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.84, 0.92, 1.0, 1.03, 1.0, 0.98, 0.95, 0.99, 1.0])[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.30 * (t < 0.03) * (d > 0.92) * (d < DORSAL_END + 0.03) - 0.14 * (t > 0.982) * (d > 1.69) * (d < ANAL_END + 0.03))[..., None]

    # The mark of the species: a black saddle on the tail stalk that stops short of the lower edge,
    # with a white border before and behind it.
    wobble = 0.010 * (paintkit.noise(y * 22, d * 3, 21) - 0.5) * 2
    white = paintkit.step(2.13, 2.24, d) * paintkit.step(2.70, 2.60, d)
    colour = paintkit.mix(colour, (244, 247, 250), 0.74 * white * paintkit.step(0.02, 0.10, t))
    inside = paintkit.step(SADDLE[0] - 0.008, SADDLE[0] + 0.008, d + wobble) * paintkit.step(SADDLE[1] + 0.008, SADDLE[1] - 0.008, d + wobble)
    corner = np.clip(1 - (d - SADDLE[0]) / 0.06, 0, 1) ** 2 + np.clip(1 - (SADDLE[1] - d) / 0.06, 0, 1) ** 2
    low = SADDLE_LOW + 0.05 * corner + 0.006 * (paintkit.noise(d * 30, y * 4, 22) - 0.5)
    saddle = inside * paintkit.step(low - 0.006, low + 0.006, y)
    black = paintkit.mix((20, 22, 28), (34, 38, 48), paintkit.step(0.5, 0.0, t)[..., None] * (1 - 0.5 * rim[..., None]))
    colour = paintkit.mix(colour, black, 0.96 * saddle)
    # the stalk runs out into the fin: pale silver that breaks up between the bases of the rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    streak = ((y * 34) % 1 < 0.42) | (paintkit.noise(y * 40, d * 9, 23) < into)
    colour = paintkit.mix(colour, (214, 221, 232), 0.9 * into * streak)
    colour = paintkit.mix(colour, (188, 197, 212), 0.5 * into * ((y * 34) % 1 > 0.8))
    colour *= (1 - 0.34 * into * paintkit.step(0.30, 0.12, t))[..., None]  # its upper edge catches the light
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.30 + 0.62 * paintkit.cell_random(np.floor(y * 34), 0, 24)) & mask

    # shadow under the edge of the gill cover; the dark spot in the pit of the pectoral fin
    colour *= (1 - 0.34 * paintkit.step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.2))[..., None]
    pit = np.hypot((d - 0.815) / 0.035, (y - 0.585) / 0.075)
    colour = paintkit.mix(colour, (44, 50, 64), 0.72 * (pit < 1) * (ring > GILL_RING + 1))

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


PREOPERCLE = [(0.55, 0.905), (0.565, 0.70), (0.55, 0.535), (0.49, 0.445), (0.39, 0.405)]  # its edge, from the temple down and forward


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Bright silver plates: cheek, preopercle and gill cover, each with its own tone, dusky skin on
    the crown and snout. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = paintkit.noise(bd * 16, block(t) * 14, 2)
    head = paintkit.ramp(t, *HEAD_TO_THROAT)
    head *= np.interp(t, [0.0, 0.08, 0.22, 0.40, 0.68, 0.82, 0.93, 1.0], [0.84, 0.94, 1.03, 1.0, 0.98, 0.95, 0.99, 1.0])[..., None]
    # the snout is dusky above the lip
    head = paintkit.mix(head, (96, 110, 130), 0.45 * paintkit.step(0.14, 0.02, d) * paintkit.step(0.75, 0.40, t))
    head *= (1 + 0.10 * (fleck - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    edge_line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    behind = (d > edge_d) & (y < 0.93)
    cheek = ~behind & (d > EYE["d"] - 0.05) & (y < EYE["y"] - 0.02) & (y > mouth(MOUTH_CORNER) - 0.14) & (t < 0.84)
    plate = behind & (y < 0.86) & (t < 0.86)
    # small scales on cheek and gill cover
    plate_row = np.floor(ys / 4.0)
    plate_along = xs / 4.0 + 0.5 * (plate_row % 2)
    plate_rim = paintkit.step(0.40, 0.78, np.hypot(plate_along - np.floor(plate_along) - 0.27, (ys / 4.0 - plate_row - 0.5) * 0.9))
    scaly = (cheek | plate) * (socket > 1.3)
    head *= (1 + scaly * (0.03 - 0.21 * plate_rim))[..., None]
    # the sheen of the plates: bluish and rosy patches, as on a fresh fish
    sheen = np.round(paintkit.step(0.42, 0.80, paintkit.noise(bd * 7, by * 9, 4)) * 3) / 3
    head = paintkit.mix(head, (140, 182, 232), 0.66 * plate * sheen)
    head = paintkit.mix(head, (242, 214, 226), 0.42 * (cheek | plate) * (paintkit.noise(bd * 9, by * 7, 14) > 0.62))
    head = paintkit.mix(head, (240, 244, 248), 0.30 * cheek)
    # relief: the cheek bulges below the eye and falls away towards the edge of the preopercle, the
    # gill cover towards its rear edge
    head *= (1 + cheek * (0.05 * np.clip(1 - np.hypot(d - 0.40, (y - 0.54) * 1.3) / 0.14, 0, 1) - 0.13 * paintkit.step(0.06, 0.008, edge_line) - 0.05 * paintkit.step(0.50, 0.42, y)))[..., None]
    head *= (1 - 0.13 * behind * paintkit.step(0.05, 0.008, edge_line))[..., None]
    head = paintkit.mix(head, (86, 98, 118), 0.62 * (edge_line < 0.0072) * (y < 0.86))
    head = paintkit.mix(head, (246, 248, 252), 0.40 * (edge_line > 0.0072) * (edge_line < 0.019) * ~behind * (y < 0.86) * (socket > 1.3))
    # rays of the gill membrane under the cover
    membrane = paintkit.step(0.82, 0.86, t) * paintkit.step(0.36, 0.44, d) * paintkit.step(0.99, 0.95, t)
    head *= (1 - 0.08 * membrane * ((t * 26) % 1 < 0.3))[..., None]
    # the dark line along the rear edge of the gill cover, strongest at its corner
    rim_ = paintkit.step(GILL_RING - 0.19 * np.clip(1 - np.abs(k - 3.7) / 1.7, 0, 1) - 0.03, GILL_RING - 0.19 * np.clip(1 - np.abs(k - 3.7) / 1.7, 0, 1), ring) * (k > 2.0) * (k < 5.4)
    head = paintkit.mix(head, (30, 34, 46), 0.92 * rim_)
    head = paintkit.mix(head, (236, 240, 246), 0.5 * (ring > GILL_RING - 0.05) * ((k >= 5.6) & (k < 6.4)))
    head *= (1 - 0.10 * paintkit.step(GILL_RING - 0.28, GILL_RING - 0.085, ring) * (k > 1.9) * (k < 5.6) * (ring < GILL_RING - 0.085))[..., None]
    # the eye sits in a dark ring
    head = paintkit.mix(head, (84, 96, 116), 0.7 * (socket < 1.05))
    head *= (1 - 0.08 * (socket >= 1.05) * paintkit.step(1.4, 1.05, socket))[..., None]

    # Upper jaw: grey lip, the maxilla slipping under the bone before the eye, the cleft of the mouth; a nostril.
    cleft = mouth(d)
    upper = cleft + 0.022 + 0.018 * paintkit.step(0.02, 0.10, d) - 0.02 * paintkit.step(0.12, 0.165, d)
    maxilla = (d < 0.165) & (y > cleft) & (y < upper) & (t > 0.2)
    head = paintkit.mix(head, (168, 178, 194), 0.8 * maxilla)
    head = paintkit.mix(head, (70, 80, 98), 0.5 * maxilla * (y > upper - 0.0085) * (d > 0.03))
    head = paintkit.mix(head, (40, 34, 40), 0.85 * (d > 0.012) * (d < MOUTH_CORNER + 0.012) * (y > cleft - np.where(d > MOUTH_CORNER, 0.003, 0.02)) * (y < cleft + 0.0085) * (t > 0.2))
    head = paintkit.mix(head, (30, 34, 44), 0.85 * (np.hypot((d - 0.135) / 1.3, y - 0.785) < 0.0125))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = paintkit.ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(168, 178, 192), (206, 214, 224), (222, 228, 236), (240, 243, 246), (248, 250, 252)])
    colour = paintkit.mix(colour, (120, 132, 150), 0.55 * paintkit.step(0.07, 0.0, d) * paintkit.step(3.0, 1.6, k))
    colour *= (1 + 0.06 * (paintkit.noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return paintkit.mix(colour, (96, 104, 120), 0.6 * (k < 1.09) * (d > 0.012))


def paint_eye(attrs):
    """A large eye: silver iris, pale gold round the pupil and dusky above, round black pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, -0.2, 0.4, 0.9], [(236, 240, 242), (214, 222, 228), (170, 182, 194), (104, 118, 136)])
    colour = paintkit.mix(colour, (226, 208, 138), 0.62 * paintkit.step(0.78, 0.60, radius))
    colour = paintkit.mix(colour, (120, 132, 148), 0.5 * paintkit.step(0.80, 0.90, radius))
    colour = np.where((radius < 0.55)[..., None], (10, 11, 16), colour)
    colour = np.where((radius > 0.94)[..., None], (84, 96, 116), colour)
    colour = np.where((np.maximum(np.abs(a + 0.028), np.abs(b - 0.028)) < 0.0095)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal_1(m):
    """Clear grey membrane, cut in between the tips of the pale spines; dusky towards the edge."""
    colour = paintkit.ramp(m.along, [0.0, 0.5, 1.0], [(128, 144, 162), (144, 158, 174), (98, 110, 128)])
    colour *= (1 + 0.10 * (paintkit.noise(m.position * 46, m.along * 5, 7) - 0.5) - 0.26 * paintkit.step(0.16, 0.0, m.along))[..., None]
    last = m.cell >= DORSAL_SPINES - 1  # the membrane behind the last spine runs smoothly into the soft part
    limit = np.where(last, 1 - 0.035 * np.sin(np.pi * m.across), 1 - 0.15 * (4 * m.across * (1 - m.across)) ** 0.8)
    spine = paintkit.ramp(m.along, [0.0, 0.7, 1.0], [(214, 220, 228), (206, 214, 222), (168, 178, 190)])
    nearest = np.where(m.across > 0.5, m.cell + 1, m.cell)
    spines = (m.ray < 0.0080) & (nearest < DORSAL_SPINES)
    colour = np.where(spines[..., None], spine, colour)
    colour = paintkit.mix(colour, (112, 124, 142), 0.6 * (m.ray < 0.0045) * ~spines)
    return colour, (m.inside & (m.along <= limit)) | spines | ((m.ray < 0.0045) & last)


def paint_dorsal_2(m):
    colour = paintkit.ramp(m.along, [0.0, 0.5, 1.0], [(128, 144, 162), (144, 158, 174), (98, 110, 128)])
    colour *= (1 + 0.10 * (paintkit.noise(m.position * 40, m.along * 6, 8) - 0.5) - 0.26 * paintkit.step(0.16, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (112, 124, 142), 0.0045, 0.6)
    limit = 1 - 0.035 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0045)


def paint_pale_fin(m, spines, tone=1.0):
    """Anal and pelvic fins: whitish, a little grey towards the edge, with white spines in front."""
    colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(236, 240, 244), (222, 228, 236), (184, 194, 208)])
    colour *= (1 + 0.06 * (paintkit.noise(m.position * 30, m.along * 5, 11) - 0.5) - 0.16 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (160, 172, 188), 0.0045, 0.55, first_spines=spines)
    front = (m.ray < 0.0080) & (m.position < (spines - 0.6) / (m.count - 1)) & ((m.across < 0.4) | (m.cell < spines - 1))
    colour = np.where(front[..., None], (250, 251, 252), colour) * tone
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0045)


def paint_caudal(m):
    """Grey, pale at the base, with dusky leading edges and a dusky rear edge."""
    colour = paintkit.ramp(m.along, [0.0, 0.14, 0.45, 0.80, 1.0], [(236, 240, 246), (220, 226, 236), (204, 212, 224), (176, 186, 202), (112, 124, 144)])
    outer = np.abs(m.position - 0.5) * 2
    colour = paintkit.mix(colour, (112, 124, 144), 0.6 * paintkit.step(0.84, 1.0, outer))
    colour *= (1 + 0.08 * (paintkit.noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = np.where(((m.ray < 0.0045) | ((np.abs(m.across - 0.5) * m.gap < 0.0045) & (m.along > 0.5)))[..., None], colour * 0.84, colour)
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0045)


def paint_pectoral(m):
    """Long, pointed and clear: pale grey rays with slits between them that let the flank show through."""
    colour = paintkit.ramp(m.along, [0.0, 0.12, 0.6, 1.0], [(160, 172, 190), (212, 220, 230), (224, 230, 238), (232, 237, 244)])
    colour *= (1 + 0.06 * (paintkit.noise(m.position * 30, m.along * 5, 13) - 0.5) - 0.18 * paintkit.step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (178, 188, 204), 0.0045, 0.6, branch=0.6)
    limit = 1 - 0.06 * (1 - np.abs(2 * m.across - 1))
    slit = (m.along > 0.34) & (m.along < 0.93) & (m.ray > 0.0075)
    return colour, m.inside & (m.along <= limit) & ~slit | (m.ray < 0.0045)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": lambda m: paint_pale_fin(m, ANAL_SPINES), "pelvic": lambda m: paint_pale_fin(m, 1, 0.80),  # it catches more light than the anal fin, so it is painted darker to look the same
               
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
    for name, plain in (("mouth", (58, 40, 48)), ("gills", (22, 24, 34)), ("crease", (118, 130, 150))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT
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

    def fold(clip, spiny, below):
        """Lowers the dorsal and anal fins to the given shares of their height."""
        clip.hold("dorsal_fin_1", "scale", (1, spiny, 1))
        # the soft part shrinks towards a lower pivot: this share brings the ray the two parts share to one height
        tip = float(top(JOINTS[0])) + 0.212 * np.cos(np.radians(49))
        soft = (1.10 + (tip - 1.10) * spiny - DORSAL_2_PIVOT[1]) / (tip - DORSAL_2_PIVOT[1])
        clip.hold("dorsal_fin_2", "scale", (1, round(soft, 3), 1))
        clip.hold("anal_fin", "scale", (1, below, 1))

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.5, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 50), ("tail", 3.0, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 13 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-6 + 5 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second. A seabream holds its front stiff and drives with the rear
    # third; the wave grows steeply and lags towards the tail. Fins half lowered, pectorals trailing.
    swim = animkit.Clip(0.5, 10)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 60), ("tail", 10.0, 115), ("caudal_fin", 15.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (9 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 4))
    fold(swim, 0.62, 0.85)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, the dorsal fin laid down into its groove, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 60), ("tail", 15.0, 115), ("caudal_fin", 20.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 17, sign * -5))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 10))
    fold(dart, 0.16, 0.45)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.49 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.7, 0.85)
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
        check_layout(fish)
