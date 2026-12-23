"""Salema (Sarpa salpa): model, texture and animations.

    python tools/species/salema.py            writes the three asset files
    python tools/species/salema.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Outline, fins and the course of every stripe are measured from a
photograph of a living fish seen exactly from the side; the rays are the usual count of the species
(D XI,15; A III,14).
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "salema"
WIDTH, HEIGHT = 512, 256
DENSITY = 98        # texels per unit: a texel is about six tenths of a millimetre of fish
EYE_DENSITY = 140
LENGTH = 4.8
AXIS = 0.95         # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk without the fins: height of back and belly, half width. An even, elongated
# oval, 31 % of the length deep, back and belly almost equally curved; deepest at a third of the length.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.930, 0.800, 0.078),
    (0.03, 0.958, 0.782, 0.100),
    (0.07, 1.004, 0.742, 0.122),
    (0.12, 1.056, 0.700, 0.146),
    (0.17, 1.100, 0.668, 0.164),
    (0.25, 1.164, 0.624, 0.186),
    (0.35, 1.234, 0.566, 0.210),
    (0.50, 1.330, 0.486, 0.242),
    (0.65, 1.420, 0.420, 0.268),
    (0.80, 1.504, 0.350, 0.298),
    (0.95, 1.572, 0.292, 0.314),
    (1.12, 1.628, 0.244, 0.324),
    (1.30, 1.668, 0.216, 0.329),
    (1.60, 1.704, 0.200, 0.334),
    (1.80, 1.710, 0.202, 0.332),
    (2.05, 1.702, 0.212, 0.324),
    (2.30, 1.670, 0.244, 0.308),
    (2.50, 1.624, 0.284, 0.288),
    (2.78, 1.538, 0.364, 0.250),
    (2.95, 1.464, 0.442, 0.222),
    (3.10, 1.380, 0.538, 0.192),
    (3.26, 1.284, 0.638, 0.160),
    (3.45, 1.194, 0.716, 0.130),
    (3.60, 1.150, 0.754, 0.110),
    (3.72, 1.134, 0.768, 0.096),
    (3.92, 1.140, 0.760, 0.072),
])
MOUTH_CORNER = 0.17
JOINTS = (2.45, 3.45, 3.92)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A compressed oval, widest a little
# above half height; seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.36, 0.030), (0.70, 0.125), (0.93, 0.275), (1.00, 0.46), (0.93, 0.70), (0.58, 0.935)]
MID_SHAPE = [(0.40, 0.035), (0.74, 0.135), (0.95, 0.285), (1.00, 0.47), (0.93, 0.69), (0.59, 0.925)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.32), (1.00, 0.50), (0.94, 0.68), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.007, 0.018, 0.029, 0.032, 0.027, 0.015, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a very small mouth, slanting down towards its corner."""
    return 0.846 - d * (0.846 - 0.792) / MOUTH_CORNER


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


GILL_SWEEP = [0.66, 0.68, 0.72, 0.79, 0.835, 0.80, 0.645, 0.53]  # the rear edge of the gill cover


def rings():
    r3 = section(MOUTH_CORNER, [(0.46, 0.03), (0.82, 0.10), (0.97, 0.22), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    r3[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.38, 0.03), (0.72, 0.12), (0.95, 0.27), (1.0, 0.46), (0.93, 0.70), (0.58, 0.93)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.18
    fork[:, 2] += (0.10, 0.13, 0.16, 0.18, 0.18, 0.16, 0.13, 0.10)
    return [
        snout(0.004, (0.036, 0.926), (0.068, 0.908), 0.880),
        snout(0.07, (0.056, 0.997), (0.100, 0.972), 0.925),
        r3,
        # the eye sits on the flat between this ring and the one before
        section([0.52, 0.52, 0.53, 0.54, 0.54, 0.51, 0.45, 0.38], [(0.40, 0.022), (0.74, 0.085), (0.95, 0.20), (1.0, 0.62), (0.87, 0.80), (0.51, 0.95)]),
        section([0.60, 0.61, 0.635, 0.68, 0.70, 0.67, 0.56, 0.46], [(0.39, 0.028), (0.73, 0.105), (0.95, 0.24), (1.0, 0.50), (0.90, 0.73), (0.54, 0.93)]),
        gill,
        shoulder,
        section([1.18, 1.18, 1.19, 1.20, 1.20, 1.18, 1.10, 1.00], BODY_SHAPE),
        section(1.60, BODY_SHAPE),
        section(2.02, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.82, BODY_SHAPE),
        section(3.14, MID_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.68, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 10, 13, 15
EYE_QUAD = 2    # the segment that carries the eye
EYE = dict(d=0.350, y=0.962, radius=0.124)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (408, 2), "eye": (410, 168), "mouth": (456, 168), "gills": (466, 168), "crease": (476, 168), "cap": (486, 168), "jaw": (480, 180),
          "dorsal_1": (2, 179), "dorsal_2": (150, 179), "anal": (277, 179), "pectoral": (383, 212), "pelvic": (2, 222)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_SPINES, ANAL_SPINES = 11, 3
DORSAL_END, ANAL_END = 3.47, 3.45


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long, low dorsal fin: eleven spines, then the soft rays without a notch. The first soft ray ends
    # the front part and begins the rear part, which hinges on it at the joint of the body.
    spines = [0.12, 0.20, 0.26, 0.290, 0.300, 0.298, 0.290, 0.280, 0.270, 0.262, 0.255]
    soft = [0.250, 0.250, 0.248, 0.245, 0.245, 0.237, 0.228, 0.218, 0.207, 0.196, 0.184, 0.171, 0.158, 0.145, 0.130]
    spine_bases = np.linspace(1.30, 2.36, DORSAL_SPINES)
    dorsal_1 = lean([*spine_bases, JOINTS[0]], [*spines, soft[0]], [*np.linspace(38, 55, DORSAL_SPINES), 56])
    dorsal_2 = lean(np.linspace(JOINTS[0], DORSAL_END, 15), soft, np.linspace(56, 70, 15))
    below = [0.07, 0.13, 0.18, 0.20, 0.205, 0.203, 0.198, 0.192, 0.185, 0.178, 0.170, 0.162, 0.153, 0.144, 0.134, 0.124, 0.112]
    anal = lean(np.concatenate([[2.62, 2.67, 2.72], np.linspace(2.78, ANAL_END, 14)]), below, np.linspace(42, 68, 17), down=True)

    # Tail fin: a fan from the end of the tail stalk, well forked, the lobes pointed, the upper one a little longer.
    spread = np.linspace(-1, 1, 21)
    reach = np.interp(np.abs(spread), [0, 0.25, 0.5, 0.75, 0.875, 1.0], [0.38, 0.438, 0.545, 0.745, 0.925, 1.18])
    reach = reach * np.where(spread < 0, 1 - 0.035 * np.abs(spread), 1)
    angle = np.radians(42 * spread)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((3.945, AXIS + 0.165 * t), (hub + r * np.cos(a), AXIS + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [0.26, 0.38, 0.54, 0.69, 0.76, 0.74])
        angle = np.radians(-8 + 13 * t)
        base = np.array([0.03 * t, 0.095 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.54, 0.105), (0.585, 0.066), (0.575, 0.022), (0.52, -0.022), (0.43, -0.060), (0.32, -0.085)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.055, -0.055, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 5, 8, 11]),
        "dorsal_2": Fin(dorsal_2, [0, 4, 9, 14]),
        "anal": Fin(anal, [0, 3, 9, 16]),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], embed=0.10),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.292, 0.735, z(0.975)])
PECTORAL_ALONG = unit([0.27, 0.05, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.08, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.100, 0.244, z(1.30)])
PELVIC_ALONG = unit([0.13, -0.17, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.66, -0.75, 0]), PELVIC_ALONG))
DORSAL_1_PIVOT = 1.63
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.02, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.02, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.95, 0))
    body = model.bone("body", "root", (0, 0.95, z(1.6)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.76, z(0.21)))
    model.bone("dorsal_fin_1", "body", (0, DORSAL_1_PIVOT, z(1.9)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 1.0, z(0.09)), island="mouth")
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
    for index, mesh, depth in ((FIRST_REAR, rear, 0.115), (FIRST_TAIL, tail, 0.07), (FIRST_CAUDAL, caudal, 0.04)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.93, 0.97, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end = loft.rings[FIRST_CAUDAL] - (0, 0, 0.004)
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("cap", 4), outward=(0, 0, 1), island="cap")

    # Lower jaw: a wedge of its own, so that the mouth can open. The upper lip overhangs its tip a little.
    def jaw_ring(d, scale=1.0, tongue=0.03):
        lip, *below = chin_points(d, scale)
        drop = 0.005 if scale > 1 else 0.0  # its hind end lies a hair outside the head, so that no seam shows
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *((px, py - drop, pz) for px, py, pz in below)]
    chin = Loft([jaw_ring(0.022, tongue=0.002), jaw_ring(0.06), jaw_ring(0.115), jaw_ring(MOUTH_CORNER + 0.006, 1.015)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([chin.rings[a][1:, 1].mean() for a in (i, i + 1)])), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.030) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, 0.95, z(EYE["d"])), island="eye",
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
# Silver is painted as a range of light, slightly blue tones, never as neutral grey: a blue-green sheen on
# the back, bright bluish silver on the flank, a white belly. The game lights the back fully and the
# flanks at about half, so the flanks are painted lighter than they are to appear.

BACK_TO_BELLY = ([0.00, 0.05, 0.13, 0.24, 0.36, 0.50, 0.64, 0.78, 0.90, 1.00],
                 [(84, 108, 118), (98, 124, 138), (126, 154, 172), (162, 197, 227), (186, 218, 250), (196, 226, 255),
                  (204, 231, 255), (216, 237, 255), (236, 247, 255), (255, 255, 252)])
HEAD_TO_THROAT = ([0.00, 0.08, 0.18, 0.30, 0.45, 0.62, 0.80, 1.00],
                  [(98, 108, 108), (116, 128, 130), (146, 164, 172), (186, 208, 226), (208, 228, 246), (216, 235, 252), (230, 243, 254), (254, 255, 252)])
GOLD, PALE_GOLD = (255, 188, 44), (248, 208, 136)
SCALE = (4.0, 5.0)  # texels: about 80 scales along the lateral line

# The mark of the species: golden lines along the body. Each is (points (d, y) from the gill cover to the
# tail stalk, half width in units, strength, paleness). They follow the curve of the back above and run
# nearly straight below, and grow more delicate towards the belly.
STRIPES = [
    ([(0.98, 1.470), (1.13, 1.520), (1.45, 1.592), (1.76, 1.618), (2.23, 1.602), (2.55, 1.556), (2.76, 1.500)], 0.013, 0.60, 0.35),
    ([(0.85, 1.318), (1.13, 1.402), (1.37, 1.466), (1.69, 1.500), (2.07, 1.503), (2.39, 1.468), (2.70, 1.406), (3.01, 1.312), (3.26, 1.200), (3.45, 1.122), (3.70, 1.056), (3.96, 1.045)], 0.017, 0.88, 0.12),
    ([(1.12, 1.226), (1.30, 1.248), (1.53, 1.264), (1.92, 1.284), (2.39, 1.268), (2.70, 1.242), (2.90, 1.212)], 0.018, 0.95, 0.04),
    ([(0.80, 1.086), (0.93, 1.086), (1.29, 1.108), (1.84, 1.137), (2.23, 1.145), (2.70, 1.124), (3.01, 1.090), (3.25, 1.056), (3.40, 1.026)], 0.022, 1.00, 0.0),
    ([(0.82, 0.950), (1.13, 0.953), (1.60, 0.960), (1.92, 0.966), (2.47, 0.976), (3.01, 0.954), (3.26, 0.950), (3.58, 0.922), (3.88, 0.880), (3.98, 0.876)], 0.022, 1.00, 0.0),
    ([(0.96, 0.806), (1.45, 0.802), (2.00, 0.796), (2.39, 0.812), (2.94, 0.806), (3.20, 0.812)], 0.018, 0.88, 0.10),
    ([(0.90, 0.646), (1.13, 0.650), (1.45, 0.642), (2.00, 0.627), (2.47, 0.662), (2.88, 0.676)], 0.015, 0.74, 0.35),
    ([(0.86, 0.530), (1.45, 0.496), (2.00, 0.494), (2.47, 0.532), (2.78, 0.546)], 0.013, 0.56, 0.6),
    ([(1.12, 0.400), (1.60, 0.378), (2.23, 0.396), (2.52, 0.420)], 0.011, 0.34, 0.8),
]
LATERAL_LINE = [(0.80, 1.180), (0.84, 1.190), (1.03, 1.254), (1.21, 1.336), (1.45, 1.380), (1.92, 1.397), (2.34, 1.380), (2.70, 1.312), (2.95, 1.230), (3.26, 1.106), (3.58, 0.997), (3.80, 0.966), (3.98, 0.960)]


def smooth_line(points, d):
    """Height of a line at every d: a cubic through its points, so that no corner shows, and its two ends."""
    px, py = np.asarray(points, float).T
    slope = np.gradient(py, px)
    i = np.clip(np.searchsorted(px, d) - 1, 0, len(px) - 2)
    h = px[i + 1] - px[i]
    s = np.clip((d - px[i]) / h, 0, 1)
    return ((1 + 2 * s) * (1 - s) ** 2 * py[i] + s * (1 - s) ** 2 * h * slope[i] + s * s * (3 - 2 * s) * py[i + 1] + s * s * (s - 1) * h * slope[i + 1]), px[0], px[-1]


def distance_to(line, mask, d, y):
    """Distance of every texel from a line, measured round the body in units, and the fading at its ends.
    A column of the unrolled skin is one length `d`, so the line crosses it in one row; counting rows from
    there keeps the line equally wide where the body turns away from the viewer."""
    away = np.full(mask.shape, 9.0)
    rows = np.arange(HEIGHT)
    for column in np.where(mask.any(axis=0))[0]:
        on = rows[mask[:, column]]
        height, _, _ = smooth_line(line, np.array([d[on, column].mean()]))
        ys = y[on, column]
        if ys.min() <= height[0] <= ys.max():
            away[:, column] = (rows - np.interp(-height[0], -ys, on)) / DENSITY
    ends = paintkit.step(line[0][0] - 0.02, line[0][0] + 0.10, d) * paintkit.step(line[-1][0] + 0.02, line[-1][0] - 0.16, d)
    return away, ends


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = paintkit.ramp(t, *BACK_TO_BELLY)
    # Small scales in rows along the fish. Each is lighter at its rear edge; the contrast stays low, because
    # the lines are the pattern and the silver between them has to look clean.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, rows - row
    chance = paintkit.cell_random(column, row, 5)
    scaled = paintkit.step(0.99, 0.84, t) * paintkit.step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.6, ring)
    rim = paintkit.step(0.42, 0.80, np.hypot(cx - 0.25, (cy - 0.5) * 0.95))
    shine = (cx > 0.45) * (np.abs(cy - 0.5) < 0.32)
    colour *= (1 + scaled * (0.02 - 0.085 * rim + 0.05 * (chance - 0.5)))[..., None]
    colour = paintkit.mix(colour, (250, 252, 255), 0.30 * scaled * shine * paintkit.step(0.10, 0.30, t) * (0.5 + 0.5 * chance))
    # a sheen of blue on the upper flank and of lilac towards the tail, in large soft patches
    colour = paintkit.mix(colour, (158, 200, 246), 0.30 * paintkit.step(0.12, 0.26, t) * paintkit.step(0.66, 0.46, t) * paintkit.step(0.30, 0.75, paintkit.noise(d * 2.2, t * 4, 9)))
    colour = paintkit.mix(colour, (214, 204, 244), 0.30 * paintkit.step(1.9, 3.2, d) * paintkit.step(0.10, 0.25, t))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.88, 0.94, 1.0, 1.02, 1.01, 0.99, 0.96, 0.99, 1.0])[..., None]

    trunk = paintkit.step(GILL_RING + 1.0, GILL_RING + 1.12, ring) * paintkit.step(FIRST_CAUDAL + 0.55, FIRST_CAUDAL + 0.1, ring)
    for line, half, strength, pale in STRIPES:
        away, ends = distance_to(line, mask, d, y)
        tone = paintkit.mix(np.array(GOLD, float), PALE_GOLD, np.array([pale]))
        tone = tone * np.interp(t, [0.14, 0.30], [0.90, 1.0])[..., None] * (1 + 0.10 * (chance - 0.5) - 0.07 * rim)[..., None]
        soft = paintkit.step(half + 0.006, half - 0.004, np.abs(away))
        colour = paintkit.mix(colour, tone, strength * soft * ends * trunk)
        colour = paintkit.mix(colour, (112, 132, 156), 0.16 * strength * ends * trunk * (away > half) * (away < half + 0.016))
    # The lateral line is thinner and darker: a row of pores in brown with gold around it.
    away, ends = distance_to(LATERAL_LINE, mask, d, y)
    colour = paintkit.mix(colour, (236, 160, 30), 0.92 * paintkit.step(0.023, 0.013, np.abs(away)) * ends * trunk)
    colour = paintkit.mix(colour, (128, 78, 22), 0.80 * (np.abs(away) < 0.0085) * ends * trunk)

    # a dusky line where each fin stands on the body
    colour *= (1 - 0.16 * paintkit.step(0.022, 0.006, t) * (d > 1.26) * (d < DORSAL_END + 0.03) - 0.12 * (t > 0.984) * (d > 2.62) * (d < ANAL_END + 0.03))[..., None]

    # the stalk runs out into the fin: it breaks up between the bases of the rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    streak = ((y * 24) % 1 < 0.42) | (paintkit.noise(y * 30, d * 7, 23) < into)
    colour = paintkit.mix(colour, CAUDAL_BASE, 0.9 * into * streak)
    colour *= (1 - 0.30 * into * paintkit.step(0.30, 0.12, t))[..., None]  # its upper edge catches the light
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.30 + 0.62 * paintkit.cell_random(np.floor(y * 24), 0, 24)) & mask

    # shadow under the edge of the gill cover
    colour *= (1 - 0.30 * paintkit.step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.2))[..., None]
    # orange skin at the root of the pectoral fin, and the clear black spot at its upper corner
    root = np.hypot((d - 0.990) / 0.075, (y - 0.720) / 0.125)
    colour = paintkit.mix(colour, (236, 176, 96), 0.62 * paintkit.step(1.0, 0.6, root) * (ring > GILL_RING + 1))
    colour = paintkit.mix(colour, (20, 24, 40), 0.96 * spot(d, y) * (ring > GILL_RING + 1))

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_BASE = (208, 222, 242)
SPOT = dict(d=0.942, y=0.806, long=0.072, wide=0.042, tilt=62)


def spot(d, y):
    a = np.radians(SPOT["tilt"])  # it leans back at its lower end
    dd, dy = d - SPOT["d"], y - SPOT["y"]
    u, v = -dd * np.cos(a) + dy * np.sin(a), dd * np.sin(a) + dy * np.cos(a)
    return np.hypot(u / SPOT["long"], v / SPOT["wide"]) < 1


PREOPERCLE = [(0.52, 1.18), (0.565, 1.03), (0.56, 0.86), (0.53, 0.72), (0.46, 0.62), (0.37, 0.585)]  # its edge, from the temple down and forward
HEAD_GOLD = [([(0.585, 1.080), (0.68, 1.082), (0.78, 1.084)], 0.021, 0.62), ([(0.560, 0.955), (0.68, 0.948), (0.80, 0.950)], 0.023, 0.78),
             ([(0.52, 1.165), (0.60, 1.205), (0.68, 1.215), (0.77, 1.185)], 0.017, 0.66), ([(0.62, 0.835), (0.74, 0.822), (0.86, 0.808)], 0.018, 0.40)]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Bluish silver plates: cheek, preopercle and gill cover, each with its own tone; olive brown skin on
    the crown and snout. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = paintkit.noise(bd * 12, block(t) * 14, 2)
    head = paintkit.ramp(t, *HEAD_TO_THROAT)
    head *= np.interp(t, [0.0, 0.08, 0.22, 0.40, 0.68, 0.82, 0.93, 1.0], [0.90, 0.96, 1.03, 1.0, 0.98, 0.96, 0.99, 1.0])[..., None]
    # warm brown on crown and snout, with flecks of blue silver
    crown = paintkit.step(0.30, 0.10, t) * paintkit.step(0.80, 0.45, d)
    head = paintkit.mix(head, (172, 142, 104), 0.55 * crown * paintkit.step(0.15, 0.75, fleck + 0.25))
    bridge = paintkit.step(0.26, 0.05, d) * paintkit.step(0.56, 0.38, t)
    head = paintkit.mix(head, (178, 146, 110), 0.45 * bridge)
    head = paintkit.mix(head, (206, 224, 240), 0.18 * paintkit.step(0.5, 0.25, d) * (t > 0.10) * (t < 0.34) * (paintkit.noise(bd * 20, by * 20, 31) > 0.66))
    head *= (1 + 0.08 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    edge_line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    low, high = PREOPERCLE[-1][1], PREOPERCLE[0][1]
    behind = (d > edge_d) & (y < high + 0.03)
    cheek = ~behind & (d > EYE["d"] - 0.08) & (y < EYE["y"] - 0.02) & (y > low - 0.02) & (t < 0.84)
    plate = behind & (y < 1.20) & (t < 0.88)
    # small scales on cheek and gill cover
    plate_row = np.floor(ys / 4.0)
    plate_along = xs / 4.0 + 0.5 * (plate_row % 2)
    plate_rim = paintkit.step(0.40, 0.78, np.hypot(plate_along - np.floor(plate_along) - 0.27, (ys / 4.0 - plate_row - 0.5) * 0.9))
    scaly = (cheek | plate) * (socket > 1.3)
    head *= (1 + scaly * (0.02 - 0.11 * plate_rim))[..., None]
    # the sheen of the plates
    sheen = np.round(paintkit.step(0.35, 0.80, paintkit.noise(bd * 5, by * 6, 4)) * 3) / 3
    head = paintkit.mix(head, (150, 196, 240), 0.50 * (plate | cheek) * sheen)
    head = paintkit.mix(head, (242, 246, 250), 0.22 * cheek)
    # the golden lines of the body reach over the gill cover, short and broken
    for line, half, strength in HEAD_GOLD:
        away, along = paintkit.polyline_distance(d, y, line)
        end = np.clip(np.minimum(along, 1.2 - along) * 6, 0, 1)
        head = paintkit.mix(head, (230, 168, 50), strength * end * paintkit.step(half + 0.006, half - 0.005, away) * (0.75 + 0.25 * (fleck > 0.4)))
    # relief: the cheek bulges below the eye and falls away towards the edge of the preopercle, the
    # gill cover towards its rear edge
    head *= (1 + cheek * (0.05 * np.clip(1 - np.hypot(d - 0.44, (y - 0.76) * 1.3) / 0.17, 0, 1) - 0.12 * paintkit.step(0.075, 0.01, edge_line)))[..., None]
    head *= (1 - 0.10 * behind * paintkit.step(0.065, 0.01, edge_line))[..., None]
    head = paintkit.mix(head, (112, 134, 158), 0.62 * (edge_line < 0.0085) * (y < high - 0.05))
    head = paintkit.mix(head, (248, 250, 253), 0.45 * (edge_line > 0.0085) * (edge_line < 0.022) * ~behind * (y < high - 0.05) * (socket > 1.25))
    # rays of the gill membrane under the cover
    membrane = paintkit.step(0.84, 0.88, t) * paintkit.step(0.36, 0.44, d) * paintkit.step(0.99, 0.95, t)
    head *= (1 - 0.07 * membrane * ((t * 24) % 1 < 0.3))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = paintkit.mix(head, (246, 249, 252), 0.5 * paintkit.step(GILL_RING - 0.34, GILL_RING - 0.22, ring) * (k > 2.2) * (k < 6.6))
    head = paintkit.mix(head, (88, 80, 96), 0.60 * (ring > GILL_RING - 0.13) * paintkit.step(2.2, 2.8, k) * paintkit.step(6.7, 5.4, k))
    # the eye sits in a shallow dusky ring
    head = paintkit.mix(head, (120, 126, 124), 0.70 * (socket < 1.05))
    head *= (1 - 0.10 * (socket >= 1.05) * paintkit.step(1.45, 1.05, socket))[..., None]

    # Upper jaw: thick pale lip, the cleft of the mouth, the groove between lip and snout; a nostril.
    cleft = mouth(d)
    upper = cleft + 0.052 - 0.025 * paintkit.step(0.10, 0.19, d)
    lip = (d < 0.165) & (y > cleft) & (y < upper)
    head = paintkit.mix(head, (255, 240, 228), 0.92 * lip)
    head = paintkit.mix(head, (176, 150, 134), 0.55 * (d < 0.165) * (d > 0.012) * (y >= upper) * (y < upper + 0.013))
    head = paintkit.mix(head, (120, 82, 76), 0.80 * (d > 0.012) * (d < MOUTH_CORNER - 0.005) * (y > cleft - np.where(d > MOUTH_CORNER, 0.006, 0.02)) * (y < cleft + 0.0105) * (t > 0.2))
    head = paintkit.mix(head, (92, 74, 62), 0.85 * (np.hypot((d - 0.175) / 1.3, y - 1.022) < 0.0145))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = paintkit.ramp(k, [1.0, 1.7, 2.0, 3.0, 4.0], [(255, 240, 228), (252, 238, 226), (222, 236, 248), (236, 242, 246), (250, 251, 251)])
    colour = paintkit.mix(colour, (186, 176, 170), 0.55 * (np.abs(k - 1.85) < 0.12) * (d < 0.13))  # the groove below the lip
    colour *= (1 + 0.05 * (paintkit.noise(d * 12, k * 5, 6) - 0.5))[..., None]
    colour *= (1 - 0.28 * (d < 0.03) * (k > 1.5))[..., None]  # the front of the chin faces the light
    return paintkit.mix(colour, (150, 112, 104), 0.45 * (k < 1.12) * (d > 0.03) * (d < 0.15))


def paint_eye(attrs):
    """The eye: a bright golden yellow ring, a thin pale ring round the pupil, a round black pupil set a
    little forward, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    ahead = np.hypot(a + 0.008, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.9], [(255, 226, 84), (255, 224, 44), (255, 212, 24), (238, 186, 16)])
    colour = paintkit.mix(colour, (255, 250, 220), 0.95 * paintkit.step(0.62, 0.57, ahead))
    colour = np.where((ahead < 0.46)[..., None], (9, 11, 20), colour)
    colour = np.where((radius > 0.95)[..., None], (150, 124, 40), colour)
    colour = np.where((np.maximum(np.abs(a + 0.030), np.abs(b - 0.024)) < 0.0110)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines | twig))


DORSAL_TONES = ([0.0, 0.45, 0.78, 1.0], [(172, 192, 206), (198, 210, 216), (232, 212, 150), (246, 196, 78)])


def paint_dorsal_1(m):
    """Greyish membrane with a golden margin, cut in a little between the tips of the pale spines."""
    colour = paintkit.ramp(m.along, *DORSAL_TONES)
    colour *= (1 + 0.08 * (paintkit.noise(m.position * 46, m.along * 5, 7) - 0.5) - 0.24 * paintkit.step(0.16, 0.0, m.along))[..., None]
    last = m.cell >= DORSAL_SPINES - 1  # the membrane behind the last spine runs smoothly into the soft part
    limit = np.where(last, 1 - 0.035 * np.sin(np.pi * m.across), 1 - 0.13 * (4 * m.across * (1 - m.across)) ** 0.8)
    spine = paintkit.ramp(m.along, [0.0, 0.7, 1.0], [(228, 234, 238), (236, 232, 216), (246, 208, 118)])
    nearest = np.where(m.across > 0.5, m.cell + 1, m.cell)
    spines = (m.ray < 0.0095) & (nearest < DORSAL_SPINES)
    colour = np.where(spines[..., None], spine, colour)
    colour = paintkit.mix(colour, (150, 158, 154), 0.45 * (m.ray < 0.0055) * ~spines)
    return colour, (m.inside & (m.along <= limit)) | spines | ((m.ray < 0.0055) & last)


def paint_dorsal_2(m):
    colour = paintkit.ramp(m.along, *DORSAL_TONES)
    colour *= (1 + 0.08 * (paintkit.noise(m.position * 40, m.along * 6, 8) - 0.5) - 0.24 * paintkit.step(0.16, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (150, 158, 154), 0.0055, 0.45, branch=2)
    limit = 1 - 0.035 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0055)


def paint_anal(m):
    """Whitish, with three white spines in front and the bright yellow edge."""
    colour = paintkit.ramp(m.along, [0.0, 0.40, 0.62, 0.70, 1.0], [(240, 246, 252), (236, 242, 248), (244, 230, 180), (255, 200, 44), (252, 188, 28)])
    colour *= (1 + 0.06 * (paintkit.noise(m.position * 30, m.along * 5, 11) - 0.5) - 0.16 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (176, 172, 158), 0.0055, 0.4, branch=2)
    front = (m.ray < 0.0095) & (m.position < (ANAL_SPINES - 0.6) / (m.count - 1)) & ((m.across < 0.4) | (m.cell < ANAL_SPINES - 1))
    colour = np.where((front & (m.along < 0.7))[..., None], (248, 249, 250), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0055)


def paint_pelvic(m):
    """White, with a yellow front edge. It catches more light than the anal fin, so it is painted darker to look the same."""
    colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(170, 178, 186), (166, 175, 184), (158, 167, 178)])
    colour *= (1 - 0.14 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (148, 156, 166), 0.0055, 0.5, branch=0.6)
    colour = paintkit.mix(colour, (200, 146, 44), 0.85 * (m.position < 0.07))
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0055)


def paint_caudal(m):
    """Bluish grey with fine rays; golden along the leading edges and the rear edge, and a golden bar
    over the bases of the rays."""
    colour = paintkit.ramp(m.along, [0.0, 0.20, 0.60, 1.0], [CAUDAL_BASE, (200, 220, 240), (190, 212, 234), (206, 216, 220)])
    outer = np.abs(m.position - 0.5) * 2
    colour *= (1 + 0.08 * (paintkit.noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    fine = (m.ray < 0.0055) | ((np.abs(m.across - 0.5) * m.gap < 0.0055) & (m.along > 0.45))
    colour = np.where(fine[..., None], colour * 0.92, colour)
    from_edge = (1 - m.along) * np.interp(outer, [0, 0.5, 1], [0.35, 0.62, 1.05])  # roughly in units
    colour = paintkit.mix(colour, (250, 204, 70), 0.85 * paintkit.step(0.050, 0.025, from_edge))
    colour = paintkit.mix(colour, (255, 184, 36), 0.90 * paintkit.step(0.86, 0.92, outer) * paintkit.step(0.05, 0.25, m.along))
    colour = paintkit.mix(colour, (150, 140, 120), 0.45 * (outer > 0.975))
    bar = (np.abs(m.along - np.interp(outer, [0, 0.8], [0.36, 0.20])) < np.interp(outer, [0, 0.8], [0.050, 0.030])) & (outer < 0.72)
    colour = paintkit.mix(colour, (255, 184, 36), 0.80 * bar)
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0055)


def paint_pectoral(m):
    """Pale and clear, orange at the root, with slits between the rays that let the flank show through."""
    colour = paintkit.ramp(m.along, [0.0, 0.10, 0.24, 0.6, 1.0], [(250, 186, 100), (250, 204, 140), (240, 232, 216), (232, 240, 248), (238, 244, 248)])
    colour *= (1 + 0.05 * (paintkit.noise(m.position * 30, m.along * 5, 13) - 0.5) - 0.12 * paintkit.step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (176, 180, 182), 0.0055, 0.6, branch=0.6)
    colour = paintkit.mix(colour, (150, 140, 116), 0.5 * (m.position < 0.05))
    limit = 1 - 0.06 * (1 - np.abs(2 * m.across - 1))
    slit = (m.along > 0.42) & (m.along < 0.92) & (m.ray > 0.0075) & (m.cell % 2 == 1)  # every other gap: finer ones shimmer at a distance
    return colour, m.inside & (m.along <= limit) & ~slit | (m.ray < 0.0055)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (92, 56, 58)), ("gills", (118, 118, 136)), ("cap", (150, 162, 184)), ("crease", (140, 156, 176))):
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

    def fold(clip, back, below):
        """Lowers the dorsal and anal fins into the body by the given distances. Sinking both halves of the
        dorsal fin equally keeps them one fin, and its edge follows the curve of the back as a laid fin's does."""
        clip.hold("dorsal_fin_1", "position", (0, -back, 0))
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.5, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 50), ("tail", 3.0, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 13 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-6 + 5 * animkit.sine(phase, 2, l + 60))))
    fold(idle, 0.07, 0.015)
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second. A salema grazes along calmly: it holds its front stiff and drives with the
    # tail stalk; the wave grows steeply and lags towards the tail. Dorsal fin nearly folded, pectorals trailing.
    swim = animkit.Clip(0.5, 10)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.5, 60), ("tail", 11.0, 115), ("caudal_fin", 16.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (9 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 4))
    fold(swim, 0.105, 0.035)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, the dorsal fin laid down into its groove, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 60), ("tail", 15.0, 115), ("caudal_fin", 20.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 17, sign * -5))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 10))
    fold(dart, 0.165, 0.085)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.62 + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.09, 0.03)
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
