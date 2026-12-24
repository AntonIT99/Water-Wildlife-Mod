"""Indian Ocean oriental sweetlips (Plectorhinchus vittatus): model, textures and animations.

    python tools/species/oriental_sweetlips.py            writes the asset files, with a second texture for the young
    python tools/species/oriental_sweetlips.py --layout   writes a texture that shows the layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the lips to the tips
of the tail. Lengths below are `d`, units behind the lips; heights are `y` above the entity's origin, with
the belly at 0.2. Outline, fins and the course of every stripe are measured on two photographs of living
adults seen from the side, one with its fins folded and one with all of them spread, and averaged: greatest
depth 29 % of the length, tail stalk 9 %, eye 6 %. The rays are the usual count of the species
(D XIII,18; A III,8).
One model carries two textures: the striped adult and the dark young with its large cream blotches.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "oriental_sweetlips"
WIDTH, HEIGHT = 512, 256
DENSITY = 64        # texels per unit: a texel is about one millimetre of fish
EYE_DENSITY = 96
LENGTH = 7.2
AXIS = 1.10         # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk without fins and lips: height of back and belly, half width. The snout is blunt, the
# forehead high and round; highest where the dorsal fin begins, then a long slope down to a long tail stalk.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.980, 0.660, 0.130),
    (0.05, 1.090, 0.615, 0.180),
    (0.12, 1.225, 0.535, 0.222),
    (0.20, 1.375, 0.470, 0.256),
    (0.34, 1.585, 0.408, 0.306),
    (0.50, 1.750, 0.362, 0.350),
    (0.75, 1.940, 0.320, 0.402),
    (1.00, 2.070, 0.288, 0.440),
    (1.25, 2.185, 0.256, 0.470),
    (1.50, 2.262, 0.230, 0.496),
    (1.75, 2.302, 0.210, 0.514),
    (2.05, 2.315, 0.200, 0.526),
    (2.55, 2.292, 0.228, 0.530),
    (3.15, 2.228, 0.340, 0.496),
    (3.50, 2.180, 0.400, 0.462),
    (3.80, 2.115, 0.442, 0.420),
    (4.05, 2.030, 0.500, 0.380),
    (4.30, 1.915, 0.580, 0.336),
    (4.55, 1.780, 0.665, 0.292),
    (4.80, 1.640, 0.730, 0.250),
    (5.05, 1.515, 0.760, 0.214),
    (5.35, 1.430, 0.778, 0.180),
    (5.75, 1.415, 0.780, 0.142),
    (6.10, 1.445, 0.752, 0.100),
])
MOUTH_CORNER = 0.42
JOINTS = (3.80, 5.35, 6.10)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. A compressed oval with a narrow back and a rounder belly.
BODY_SHAPE = [(0.34, 0.030), (0.68, 0.125), (0.92, 0.285), (1.00, 0.49), (0.92, 0.72), (0.58, 0.930)]
MID_SHAPE = [(0.38, 0.035), (0.72, 0.135), (0.94, 0.290), (1.00, 0.49), (0.92, 0.70), (0.58, 0.925)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.32), (1.00, 0.50), (0.94, 0.68), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.008, 0.020, 0.036, 0.044, 0.038, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small, low mouth, slanting down towards its corner."""
    return 0.775 - d * (0.775 - 0.605) / MOUTH_CORNER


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
    return [(w, m, z(d)), (0.88 * w, b + 0.42 * (m - b), z(d)), (0.52 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, shoulder, side, sweep=0.0):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate. `sweep` carries
    its sides backwards, which rounds the front of the snout."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*roof, z(d) + 0.2 * sweep), (*shoulder, z(d) + 0.6 * sweep), (w, side, z(d) + sweep), (w, m, z(d) + sweep),
                     (0.6 * w, m - 0.002, z(d) + 0.4 * sweep), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])


GILL_SWEEP = [1.10, 1.13, 1.21, 1.38, 1.54, 1.49, 1.24, 1.05]  # the rear edge of the gill cover


def rings():
    corner = section([0.33, 0.33, 0.335, 0.345, MOUTH_CORNER, MOUTH_CORNER, MOUTH_CORNER, MOUTH_CORNER],
                     [(0.42, 0.025), (0.78, 0.09), (0.95, 0.180), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.36, 0.03), (0.70, 0.12), (0.94, 0.28), (1.0, 0.50), (0.93, 0.72), (0.58, 0.93)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.008)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.13
    fork[:, 2] += (0.12, 0.16, 0.20, 0.23, 0.23, 0.20, 0.16, 0.12)
    return [
        snout(0.045, (0.078, 1.072), (0.140, 1.000), 0.880, sweep=0.055),
        snout(0.19, (0.108, 1.340), (0.200, 1.250), 1.060, sweep=0.02),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([0.80, 0.80, 0.81, 0.82, 0.82, 0.80, 0.72, 0.62], [(0.38, 0.025), (0.72, 0.110), (0.93, 0.285), (1.0, 0.62), (0.90, 0.80), (0.54, 0.95)]),
        section([0.97, 0.98, 1.00, 1.07, 1.10, 1.06, 0.92, 0.78], [(0.37, 0.028), (0.71, 0.115), (0.94, 0.28), (1.0, 0.54), (0.92, 0.75), (0.56, 0.94)]),
        gill,
        shoulder,
        section([1.95, 1.95, 1.96, 1.98, 1.98, 1.95, 1.86, 1.75], BODY_SHAPE),
        section(2.55, BODY_SHAPE),
        section(3.15, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.30, MID_SHAPE),
        section(4.80, MID_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 10, 13, 14
EYE_QUAD = 2    # the segment that carries the eye
EYE = dict(d=0.560, y=1.185, radius=0.205)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (414, 2), "eye": (416, 132), "mouth": (464, 140), "lip": (464, 150), "jaw": (464, 153),
          "dorsal_1": (2, 184), "dorsal_2": (161, 184), "anal": (270, 184), "pectoral": (345, 184), "pelvic": (428, 206)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_SPINES, ANAL_SPINES = 13, 3
DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 1.72, 5.04, 4.16, 4.80


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin with a shallow notch: thirteen spines, then the soft rays. The first soft ray ends the front
    # part and begins the rear part, which hinges on it at the joint of the body.
    spines = [0.28, 0.45, 0.56, 0.595, 0.59, 0.565, 0.53, 0.49, 0.45, 0.41, 0.37, 0.335, 0.305]
    soft = [0.315, 0.375, 0.430, 0.475, 0.510, 0.535, 0.552, 0.561, 0.564, 0.560, 0.550, 0.535, 0.514, 0.488, 0.456, 0.415, 0.365, 0.300]
    dorsal_1 = lean([*np.linspace(DORSAL_START, 3.68, DORSAL_SPINES), JOINTS[0]], [*spines, soft[0]], [*np.linspace(24, 44, DORSAL_SPINES), 45])
    foot, (d, y) = dorsal_1[-1]
    dorsal_1[-1] = foot, (d + 0.090, y - 0.035)  # overlaps the rear half, so that no slit opens between them when it is laid down
    dorsal_2 = lean(np.linspace(JOINTS[0], DORSAL_END, 18), soft, np.linspace(45, 86, 18))
    below = [0.25, 0.46, 0.64, 0.70, 0.71, 0.69, 0.65, 0.60, 0.54, 0.47, 0.39]
    anal = lean(np.linspace(ANAL_START, ANAL_END, 11), below, np.linspace(40, 66, 11), down=True)

    # Tail fin: a fan from the end of the long stalk, its rear edge cut nearly straight, the corners pointed.
    spread = np.linspace(-1, 1, 19)
    reach = np.interp(np.abs(spread), [0, 0.25, 0.5, 0.75, 0.9, 1.0], [0.865, 0.890, 0.975, 1.125, 1.262, 1.345])
    reach = reach * np.where(spread < 0, 1 - 0.03 * np.abs(spread), 1)
    angle = np.radians(45 * spread)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((6.10, AXIS + 0.345 * t), (hub + r * np.cos(a), AXIS + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [0.44, 0.66, 0.88, 1.02, 1.07, 1.03])
        angle = np.radians(-9 + 15 * t)
        base = np.array([0.04 * t, 0.135 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.90, 0.150), (0.98, 0.100), (0.96, 0.030), (0.86, -0.040), (0.72, -0.095), (0.52, -0.135)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.080, -0.080, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 7, 13]),
        "dorsal_2": Fin(dorsal_2, [0, 5, 9, 13, 17]),
        "anal": Fin(anal, [0, 3, 6, 10]),
        "caudal": Fin(caudal, [0, 3, 7, 11, 15, 18], embed=0.10),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], embed=0.06),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.470, 0.840, z(1.76)])
PECTORAL_ALONG = unit([0.34, -0.10, 0.93])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.170, 0.262, z(2.08)])
PELVIC_ALONG = unit([0.16, -0.17, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.66, -0.75, 0]), PELVIC_ALONG))
DORSAL_PIVOT = (0, float(top(JOINTS[0])) - 0.02, z(JOINTS[0]))  # of both halves: they turn on their common ray
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.02, z(ANAL_END))


def lip_path(upper):
    """Swollen lips: for stations from the middle of the mouth to its corner, the edge on the skin, two
    points on the roll and the edge at the cleft."""
    stations = []
    for d, sweep, thick, out in ((0.045, 0.0, 0.150, 0.045), (0.045, 0.055, 0.145, 0.052), (0.19, 0.02, 0.120, 0.052), (0.40, 0.0, 0.055, 0.014)):
        stations.append((d, sweep, thick, out))
    path = []
    for i, (d, sweep, thick, out) in enumerate(stations):
        x = 0.0 if i == 0 else half_width(d) * (1.0 if i > 1 else 0.84)
        at = np.array([x, mouth(d), z(d) + sweep])
        away = unit([(0, 0, -1), (0.62, 0, -0.78), (0.94, 0, -0.34), (1, 0, 0)][i])
        rise = 1 if upper else -1
        path.append((at - 0.012 * away + (0, rise * thick, 0), at + out * away + (0, rise * 0.62 * thick, 0), at + 0.92 * out * away + (0, rise * 0.20 * thick, 0), at + 0.25 * out * away + (0, rise * 0.002, 0)))
    return path


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.2, 0))
    body = model.bone("body", "root", (0, 1.2, z(2.4)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.56, z(0.50)))
    model.bone("dorsal_fin_1", "body", DORSAL_PIVOT)
    model.bone("dorsal_fin_2", "rear", DORSAL_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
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
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 2 and k >= 4:            # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.0, z(0.2)), island="mouth")
        elif i == GILL_RING:            # the step behind the gill cover repeats the shaded skin behind it, so that no stripe breaks there
            edge = [loft.flat[i + 1][j] + (u, 0) for j, u in ((k, 0.6), (k, 1.4), (k + 1, 1.4), (k + 1, 0.6))]
            mesh.add(points, [uv + corner for uv in edge], outward=(0, 0, 1), island="skin", mirrored=True)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, 4)] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.17), (FIRST_TAIL, tail, 0.09), (FIRST_CAUDAL, caudal, 0.05)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.93, 0.97, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.04, sweep=0.0):
        lip, *below = chin_points(d, scale)
        drop = 0.006 if scale > 1 else 0.0  # its hind end lies a hair outside the head, so that no seam shows
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d) + sweep), *((px, py - drop, pz + sweep * share) for (px, py, pz), share in zip(below, (1, 0.5, 0)))]
    chin = Loft([jaw_ring(0.055, tongue=0.002, sweep=0.05), jaw_ring(0.20, sweep=0.01), jaw_ring(MOUTH_CORNER + 0.008, 1.015)], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([chin.rings[a][1:, 1].mean() for a in (i, i + 1)])), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ((0, 1, 2), (0, 2, 3, 4)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1), island="jaw", mirrored=True)

    # The thick lips. Both show the same strip of texture: along the lip, and from the skin over the crest to the cleft.
    x0, y0 = LAYOUT["lip"]
    for upper, mesh in ((True, body), (False, jaw)):
        path = lip_path(upper)
        for i in range(len(path) - 1):
            for k in range(3):
                corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
                points = np.array([path[a][b] for a, b in corners])
                attrs = [(a / (len(path) - 1), b / 3) for a, b in corners]
                uvs = [(x0 + 1 + 40 * s, y0 + 1 + 11 * t) for s, t in attrs]
                for side in (1, -1):
                    mesh.add(list(points * (side, 1, 1)), uvs, inside=(0, mouth(0.1) + (0.05 if upper else -0.05), z(0.35)), island="lip", attrs=attrs, mirrored=side < 0 or not upper)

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.030) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.045) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for face in model.mesh("dorsal_fin_1").faces:  # a hair beside the rear half, which it overlaps
        face.points = [(px + 0.006, py, pz) for px, py, pz in face.points]
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=2, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "lip"), without=("jaw",))
    # The pale lips are the mark of the family and show from afar too.
    model.far["jaw"].faces += [face for face in jaw.faces if face.island == "lip"]
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the white of the flanks is painted as pure as it
# gets, and what gives form is a cool grey below the back and at the belly's edge.

WHITE = ([0.00, 0.10, 0.22, 0.38, 0.55, 0.72, 0.88, 1.00],
         [(214, 222, 228), (222, 230, 238), (234, 242, 250), (244, 250, 255), (248, 252, 255), (246, 250, 252), (242, 246, 246), (252, 252, 248)])
DARK, FADED = np.array((48, 40, 44), float), np.array((140, 134, 116), float)
YELLOW, DEEP_YELLOW, PALE_YELLOW = (250, 226, 30), (232, 196, 14), (246, 236, 128)
BLACK = (30, 26, 28)
SCALE = (3.0, 4.0)  # texels: small scales, about 100 along the side

# The stripes: points (d, y, half width in units) and how dark they are. Those of the upper flank end one after the other
# at the falling base of the dorsal fin, three run on over the tail stalk. On the head they bend down to the snout, and
# those of the forehead meet their fellows from the other side.
STRIPES = [
    ([(1.08, 2.100, 0.034), (1.30, 2.125, 0.060), (1.60, 2.155, 0.080), (2.05, 2.170, 0.085), (2.55, 2.155, 0.085), (3.15, 2.100, 0.080), (3.70, 2.025, 0.070), (4.15, 1.930, 0.040)], 1.0),
    ([(0.62, 1.834, 0.040), (0.75, 1.838, 0.055), (0.95, 1.850, 0.075), (1.40, 1.885, 0.085), (2.00, 1.925, 0.088), (2.55, 1.930, 0.088), (3.15, 1.900, 0.085), (3.80, 1.835, 0.080), (4.30, 1.755, 0.065), (4.62, 1.700, 0.030)], 1.0),
    ([(0.39, 1.628, 0.040), (0.52, 1.645, 0.052), (0.75, 1.605, 0.070), (1.05, 1.585, 0.080), (1.50, 1.595, 0.082), (2.00, 1.630, 0.085), (2.55, 1.645, 0.085), (3.15, 1.635, 0.082), (3.80, 1.595, 0.080), (4.40, 1.530, 0.070), (4.85, 1.480, 0.050), (5.20, 1.430, 0.020)], 1.0),
    ([(0.215, 1.392, 0.036), (0.32, 1.452, 0.046), (0.55, 1.430, 0.050), (0.76, 1.345, 0.062), (1.00, 1.300, 0.075), (1.40, 1.290, 0.080), (2.00, 1.325, 0.080), (2.55, 1.350, 0.080), (3.15, 1.355, 0.078), (3.80, 1.335, 0.075), (4.40, 1.300, 0.070), (4.90, 1.275, 0.064), (5.50, 1.262, 0.062), (6.00, 1.262, 0.058), (6.24, 1.265, 0.045)], 1.0),
    ([(0.74, 1.075, 0.050), (1.00, 1.015, 0.066), (1.40, 0.990, 0.068), (1.75, 1.010, 0.064), (2.30, 1.050, 0.062), (3.00, 1.075, 0.062), (3.80, 1.080, 0.062), (4.50, 1.075, 0.060), (5.10, 1.065, 0.056), (5.60, 1.065, 0.054), (6.05, 1.070, 0.052), (6.26, 1.075, 0.040)], 0.96),
    ([(0.13, 0.965, 0.030), (0.28, 0.910, 0.042), (0.50, 0.875, 0.045), (0.80, 0.825, 0.048), (1.10, 0.765, 0.050), (1.45, 0.740, 0.048), (1.90, 0.760, 0.044), (2.55, 0.790, 0.044), (3.20, 0.825, 0.044), (3.80, 0.855, 0.044), (4.50, 0.885, 0.042), (5.10, 0.898, 0.040), (5.60, 0.898, 0.042), (6.00, 0.890, 0.042), (6.20, 0.885, 0.034)], 0.84),
    ([(0.52, 0.655, 0.020), (0.75, 0.620, 0.032), (1.05, 0.555, 0.034), (1.40, 0.520, 0.032), (2.00, 0.530, 0.032), (2.55, 0.560, 0.032), (3.15, 0.610, 0.030), (3.80, 0.680, 0.028), (4.30, 0.740, 0.024), (4.60, 0.775, 0.018)], 0.52),
    ([(1.55, 0.360, 0.018), (2.10, 0.350, 0.022), (2.70, 0.385, 0.022), (3.30, 0.460, 0.020), (3.90, 0.545, 0.016)], 0.30),
    # short bars in front of the eye
    ([(0.12, 1.216, 0.032), (0.20, 1.250, 0.036), (0.33, 1.225, 0.036)], 1.0),
    ([(0.08, 1.060, 0.026), (0.16, 1.085, 0.032), (0.28, 1.050, 0.036), (0.38, 1.000, 0.030)], 1.0),
]
# Up to where the head is washed yellow, by height.
YELLOW_HEIGHTS, YELLOW_REACH = [0.45, 0.62, 0.80, 0.95, 1.10, 1.30, 1.50, 1.72, 1.95, 2.10, 2.22], [0.38, 0.43, 0.40, 0.42, 0.50, 0.74, 0.74, 0.86, 1.10, 1.36, 1.80]


def smooth_line(points, d):
    """The line's height and half width at every d: a cubic through its points, so that no corner shows."""
    table = np.asarray(points, float)
    px = table[:, 0]
    i = np.clip(np.searchsorted(px, d) - 1, 0, len(px) - 2)
    h = px[i + 1] - px[i]
    s = np.clip((d - px[i]) / h, 0, 1)
    out = []
    for py in table[:, 1:].T:
        slope = np.gradient(py, px)
        out.append((1 + 2 * s) * (1 - s) ** 2 * py[i] + s * (1 - s) ** 2 * h * slope[i] + s * s * (3 - 2 * s) * py[i + 1] + s * s * (s - 1) * h * slope[i + 1])
    return out


def stripe(line, mask, columns, y):
    """How far inside a stripe every texel lies, in units, negative outside. It is measured on the unrolled skin, so a
    stripe keeps its width where the body turns away from the viewer, and runs through every seam of the mesh."""
    ds = np.arange(line[0][0], line[-1][0] + 0.01, 0.03)
    heights, halves = smooth_line(line, ds)
    ys, xs = np.where(mask)
    inside = np.full(mask.shape, -9.0)
    best = np.full(len(ys), -9.0)
    for d, height, half in zip(ds, heights, halves):
        column = int(np.clip(np.searchsorted(columns, d), 0, WIDTH - 1))
        rows = np.where(mask[:, column])[0]
        if len(rows) == 0:
            continue
        descending = np.maximum.accumulate(-y[rows, column])
        if -height < descending[0] - 0.004:  # over the forehead: the stripe goes on, on the other side
            continue
        row = np.interp(-height, descending, rows)
        best = np.maximum(best, half - np.hypot((xs - column) / DENSITY, (ys - row) / DENSITY))
    inside[ys, xs] = best
    return inside


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    columns = (np.arange(WIDTH) + 0.5 - LAYOUT["skin"][0]) / DENSITY + rings()[0][0, 2] + LENGTH / 2
    head = ring <= GILL_RING

    colour = paintkit.ramp(t, *WHITE)
    # Small scales in rows along the fish, each a little darker at its rear edge.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    chance = paintkit.cell_random(column, row, 5)
    rim = paintkit.step(0.40, 0.80, np.hypot(along - column - 0.25, (rows - row - 0.5) * 0.95))
    scaled = paintkit.step(0.99, 0.86, t) * paintkit.step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.6, ring) * np.where(d < 0.75, 0.3, 1.0)
    grain = 1 + scaled * (0.015 - 0.05 * rim + 0.035 * (chance - 0.5))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.06, 0.18, 0.34, 0.50, 0.68, 0.82, 0.92, 1.0], [0.92, 0.96, 1.0, 1.02, 1.02, 0.99, 0.94, 0.96, 1.0])

    # the yellow of snout and forehead, and of the narrow strip on either side of the dorsal fin
    reach = np.interp(y, YELLOW_HEIGHTS, YELLOW_REACH)
    washed = paintkit.step(reach + 0.13, reach - 0.10, d)
    edge = np.interp(d, [0.9, 1.7, 4.0, 5.0, 5.5, 6.0], [0.10, 0.044, 0.036, 0.080, 0.080, 0.05])
    washed = np.maximum(washed, 0.92 * paintkit.step(edge + 0.018, edge - 0.012, t))
    into = paintkit.step(FIRST_CAUDAL + 0.10, FIRST_CAUDAL + 0.80, ring)
    washed = np.maximum(washed, into)
    yellow = paintkit.ramp(y, [0.5, 0.9, 1.4, 2.2], [(240, 228, 96), (246, 226, 44), YELLOW, DEEP_YELLOW])
    colour = paintkit.mix(colour, yellow, washed)
    colour = colour * (grain * form)[..., None]

    # a warm breath of yellow behind the pectoral fin
    colour = paintkit.mix(colour, (238, 232, 160), 0.45 * paintkit.step(1.0, 0.2, np.hypot((d - 2.05) / 0.50, (y - 0.80) / 0.24)) * ~head)

    for line, strength in STRIPES:
        inside = stripe(line, mask, columns, y)
        tone = paintkit.mix(FADED, DARK, np.array([paintkit.step(0.35, 0.9, strength)])) * (1 + 0.16 * (chance - 0.5) - 0.10 * rim)[..., None]
        core = 0.94 * paintkit.step(-0.013, 0.013, inside)
        colour = paintkit.mix(colour, tone, (0.45 + 0.55 * strength) * core)

    # a dusky line where the fins stand on the body
    colour *= (1 - 0.35 * paintkit.step(0.014, 0.004, t) * (d > DORSAL_START - 0.02) * (d < DORSAL_END + 0.03))[..., None]

    # shadow and a white membrane behind the gill cover
    behind = (ring > GILL_RING + 0.5) & (ring < GILL_RING + 2)
    colour *= (1 - 0.32 * paintkit.step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * behind * (k > 0.8) * (k < 6.2))[..., None]
    # the root of the pectoral fin: white above, then the black blotch, warm brown at its lower edge
    pale = np.hypot((d - 1.700) / 0.150, (y - 1.000) / 0.075)
    colour = paintkit.mix(colour, (250, 252, 252), 0.95 * paintkit.step(1.15, 0.85, pale) * behind)
    blotch = np.hypot((d - 1.735) / 0.125, (y - 0.895 + 0.25 * (d - 1.735)) / 0.080)
    colour = paintkit.mix(colour, (92, 40, 30), 0.9 * paintkit.step(1.25, 1.05, blotch) * (y < 0.93) * behind)
    colour = paintkit.mix(colour, BLACK, 0.96 * paintkit.step(1.08, 0.92, blotch) * behind)

    return np.where(head[..., None], paint_head(colour, y, d, k, ring, t), colour)


PREOPERCLE = [(1.00, 1.44), (1.055, 1.20), (1.065, 0.95), (1.03, 0.72), (0.93, 0.56), (0.78, 0.48)]  # its edge, from the temple down and forward


def paint_head(head, y, d, k, ring, t):
    """Relief over the stripes: cheek, edge of the preopercle, gill cover, the socket of the eye."""
    edge_line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    behind = d > edge_d
    held = (y < 1.42) & (y > 0.48)
    cheek = np.clip(1 - np.hypot(d - 0.78, (y - 0.80) * 1.2) / 0.30, 0, 1)
    head = head * (1 + 0.04 * cheek - 0.10 * ~behind * held * paintkit.step(0.09, 0.01, edge_line))[..., None]
    head *= (1 - 0.34 * (edge_line < 0.0085) * held)[..., None]
    # rays of the gill membrane under the cover
    membrane = paintkit.step(0.87, 0.91, t) * paintkit.step(0.55, 0.70, d) * paintkit.step(0.99, 0.95, t)
    head *= (1 - 0.06 * membrane * ((t * 28) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim above, the black line of the membrane below
    head = paintkit.mix(head, (246, 250, 252), 0.22 * paintkit.step(GILL_RING - 0.20, GILL_RING - 0.12, ring) * (k > 2.2) * (k < 4.4))
    head = paintkit.mix(head, BLACK, 0.85 * (ring > GILL_RING - 0.075) * paintkit.step(3.9, 4.3, k) * paintkit.step(6.6, 6.0, k))
    head *= (1 - 0.38 * (ring > GILL_RING - 0.06) * (k > 2.2) * (k < 4.0))[..., None]
    # the eye sits in a dark ring
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = paintkit.mix(head, (78, 66, 34), 0.75 * paintkit.step(1.15, 1.05, socket))
    # corner of the mouth and the groove above the upper lip
    head = paintkit.mix(head, (112, 78, 42), 0.75 * (np.hypot((d - 0.445) * 1.1, y - 0.600) < 0.030))
    lip = mouth(d) + np.interp(d, [0.0, 0.10, 0.20, 0.42], [0.135, 0.130, 0.112, 0.060])
    head *= (1 - 0.26 * (d < 0.42) * (np.abs(y - lip - 0.006) < 0.016))[..., None]
    for at in ((0.265, 1.150), (0.330, 1.135)):  # the two nostrils
        hole = np.hypot(d - at[0], y - at[1])
        head = paintkit.mix(head, (250, 240, 150), 0.6 * (hole < 0.036))
        head = paintkit.mix(head, (70, 52, 20), 0.9 * (hole < 0.019))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], [(244, 230, 96), (240, 230, 116), (240, 236, 170), (246, 244, 214)])
    colour = paintkit.mix(colour, (246, 248, 242), 0.7 * paintkit.step(0.22, 0.42, d) * (k > 1.6))
    colour *= (1 - 0.16 * paintkit.step(1.45, 1.75, k) * paintkit.step(2.15, 1.80, k) * (d < 0.34))[..., None]  # below the swollen lip
    return colour * (1 + 0.04 * (paintkit.noise(d * 12, k * 5, 6) - 0.5))[..., None]


def paint_lip(attrs):
    """Fleshy and plain: pale yellow, fullest on the crest, reddish brown in the cleft."""
    s, t = attrs[..., 0], attrs[..., 1]
    colour = paintkit.ramp(t, [0.0, 0.12, 0.40, 0.62, 0.80, 0.90, 1.0], [(212, 186, 48), (240, 218, 76), (254, 238, 124), (252, 234, 118), (232, 206, 96), (150, 104, 58), (96, 60, 42)])
    return colour * (1 - 0.10 * paintkit.step(0.75, 1.0, s))[..., None]


def paint_eye(attrs):
    """The eye: a golden yellow ring, darker outside, a thin bright ring round the large pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.9], [(236, 214, 70), (240, 216, 44), (244, 214, 24), (226, 184, 14)])
    colour = paintkit.mix(colour, (178, 146, 24), 0.75 * paintkit.step(0.76, 0.84, radius) * paintkit.step(0.97, 0.90, radius))
    colour = paintkit.mix(colour, (255, 246, 170), 0.9 * paintkit.step(0.62, 0.57, radius))
    colour = np.where((radius < 0.50)[..., None], (18, 14, 22), colour)
    colour = np.where((radius > 0.94)[..., None], (74, 60, 24), colour)
    colour = np.where((np.maximum(np.abs(a + 0.045), np.abs(b - 0.042)) < 0.0160)[..., None], (246, 250, 255), colour)
    return colour, radius <= 1.03


def spots(m, p, q, rays, places):
    """How far inside the nearest black spot each point lies, in units. A place is (position between the first and the last
    ray, share of the ray's length, radius, how many times longer it is along the ray)."""
    rays = np.asarray(rays, float)
    inside = np.full(p.shape, -9.0)
    for position, share, radius, longer in places:
        at = position * (len(rays) - 1)
        i = min(int(at), len(rays) - 2)
        base, tip = rays[i] + (at - i) * (rays[i + 1] - rays[i])
        centre, way = base + share * (tip - base), unit(tip - base)
        u, v = (p - centre[0]) * way[0] + (q - centre[1]) * way[1], -(p - centre[0]) * way[1] + (q - centre[1]) * way[0]
        inside = np.maximum(inside, radius * (1 - np.hypot(u / (radius * longer), v / radius)))
    return inside


def fine_rays(m, colour, strength=0.10):
    """The rays of a yellow fin: barely darker lines."""
    lines = (m.ray < 0.008) & (m.along > 0.05)
    return colour * (1 - strength * lines)[..., None]


def yellow_fin(m, seed):
    colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(236, 208, 30), (250, 226, 34), (252, 232, 48)])
    return colour * (1 + 0.05 * (paintkit.noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.14 * paintkit.step(0.10, 0.0, m.along))[..., None]


def paint_dorsal_1(m, p, q, rays):
    """Yellow spines with black slanting wedges on the membrane between them, a yellow foot and a black edge, cut in
    between the tips of the spines."""
    colour = yellow_fin(m, 7)
    last = m.cell >= DORSAL_SPINES - 1
    middle = np.abs(m.across - 0.55)
    wedge = np.interp(m.along, [0.18, 0.30, 0.70, 0.88, 0.93], [0.02, 0.20, 0.30, 0.42, 1.0])
    colour = paintkit.mix(colour, BLACK, 0.96 * paintkit.step(0.05, -0.05, middle - wedge) * (m.along > 0.17))
    limit = np.where(last, 1 - 0.03 * np.sin(np.pi * m.across), 1 - 0.13 * (4 * m.across * (1 - m.across)) ** 0.8)
    nearest = np.where(m.across > 0.5, m.cell + 1, m.cell)
    spine = (m.ray < 0.012) & (nearest < DORSAL_SPINES)
    colour = np.where((spine & (m.along > 0.93))[..., None], BLACK, colour)
    return colour, (m.inside & (m.along <= limit)) | spine


DORSAL_SPOTS = [*((s, 0.22, 0.052, 1.0) for s in (0.05, 0.17, 0.29, 0.41, 0.53, 0.65, 0.78, 0.91)),
                *((s, 0.51, r, 1.0) for s, r in ((0.10, 0.045), (0.22, 0.056), (0.34, 0.060), (0.46, 0.062), (0.58, 0.062), (0.70, 0.060), (0.83, 0.055))),
                *((s, 0.79, r, 1.0) for s, r in ((0.04, 0.036), (0.17, 0.044), (0.28, 0.050), (0.385, 0.052), (0.49, 0.054), (0.59, 0.054), (0.69, 0.052), (0.79, 0.050), (0.90, 0.042)))]


def paint_dorsal_2(m, p, q, rays):
    colour = fine_rays(m, yellow_fin(m, 8))
    colour = paintkit.mix(colour, BLACK, 0.96 * paintkit.step(-0.008, 0.008, spots(m, p, q, rays, DORSAL_SPOTS)))
    colour = paintkit.mix(colour, BLACK, 0.97 * paintkit.step(0.905, 0.93, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


ANAL_SPOTS = [(0.30, 0.20, 0.045, 1.2), (0.55, 0.22, 0.048, 1.1), (0.82, 0.30, 0.046, 1.2), (0.20, 0.42, 0.046, 1.6), (0.43, 0.46, 0.055, 1.3), (0.67, 0.52, 0.054, 1.3), (0.89, 0.62, 0.044, 1.3),
              (0.30, 0.71, 0.050, 1.5), (0.52, 0.75, 0.055, 1.2), (0.74, 0.80, 0.046, 1.1)]


def paint_anal(m, p, q, rays):
    colour = fine_rays(m, yellow_fin(m, 11))
    colour = paintkit.mix(colour, BLACK, 0.96 * paintkit.step(-0.008, 0.008, spots(m, p, q, rays, ANAL_SPOTS)))
    colour = paintkit.mix(colour, BLACK, 0.96 * np.maximum(paintkit.step(0.89, 0.92, m.along), m.position < 0.045))
    limit = 1 - 0.03 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


# As in life no two spots are quite alike, and in the middle some run together into bars along the rays.
CAUDAL_SPOTS = [(0.11, 0.30, 0.046, 1.3), (0.26, 0.27, 0.050, 1.1), (0.40, 0.31, 0.047, 1.3), (0.535, 0.25, 0.044, 1.2), (0.66, 0.30, 0.054, 1.1), (0.80, 0.27, 0.056, 1.1), (0.925, 0.33, 0.044, 1.4),
                (0.060, 0.55, 0.046, 1.7), (0.185, 0.51, 0.062, 1.4), (0.32, 0.56, 0.058, 1.5), (0.465, 0.62, 0.050, 3.0), (0.595, 0.50, 0.056, 1.2), (0.72, 0.54, 0.068, 1.1), (0.865, 0.55, 0.070, 1.2),
                (0.115, 0.775, 0.070, 1.4), (0.250, 0.755, 0.064, 1.5), (0.365, 0.800, 0.056, 1.4), (0.570, 0.775, 0.058, 1.8), (0.680, 0.800, 0.062, 1.1), (0.785, 0.775, 0.066, 1.0), (0.905, 0.780, 0.078, 1.15)]


def paint_caudal(m, p, q, rays):
    """Yellow with rows of large black spots, longish between the middle rays, a broad black rear edge and thin black
    leading edges."""
    colour = fine_rays(m, yellow_fin(m, 12), 0.08)
    colour = paintkit.mix(colour, BLACK, 0.96 * paintkit.step(-0.008, 0.008, spots(m, p, q, rays, CAUDAL_SPOTS)))
    outer = np.abs(m.position - 0.5) * 2
    colour = paintkit.mix(colour, BLACK, 0.97 * paintkit.step(0.0, 0.02, m.along - np.interp(outer, [0, 0.6, 1], [0.935, 0.925, 0.885])))
    colour = paintkit.mix(colour, BLACK, 0.95 * (np.minimum(m.position, 1 - m.position) * m.gap * (m.count - 1) < 0.024) * (m.along > 0.12))
    return colour, m.inside & (m.along <= 0.995)


def paint_pectoral(m, p, q, rays):
    """Plain yellow, clear at the rear edge in fine slits between the rays."""
    colour = yellow_fin(m, 13)
    colour = fine_rays(m, colour, 0.14)
    colour = paintkit.mix(colour, (252, 240, 130), 0.45 * paintkit.step(0.6, 1.0, m.along))
    colour = paintkit.mix(colour, BLACK, 0.95 * paintkit.step(0.055, 0.035, m.along + 0.09 * m.position))  # it runs into the blotch on the body
    limit = 1 - 0.02 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit)


def paint_pelvic(m, p, q, rays):
    """Yellow, with black streaks between the front rays and a reddish brown root."""
    colour = fine_rays(m, yellow_fin(m, 14), 0.14)
    streaks = spots(m, p, q, rays, [(0.17, 0.46, 0.017, 17.0), (0.39, 0.44, 0.015, 15.0)])
    colour = paintkit.mix(colour, BLACK, 0.88 * paintkit.step(-0.008, 0.008, streaks))
    colour = paintkit.mix(colour, (110, 48, 30), 0.85 * paintkit.step(0.08, 0.03, m.along) * (m.position < 0.7))
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


# The young: chocolate brown with a few large cream blotches in a glowing orange rim. The blotches are closed outlines on
# the side view, (d, y), so they run on over joints and from the body onto the fins. Places and shapes follow
# photographs of living young from the side; they are a little larger than in life, or they would be lost on a
# fish that is mostly seen a few pixels long.
CREAM, GOLD, ORANGE, RUST = (255, 250, 232), (255, 196, 52), (255, 134, 14), (142, 52, 18)
BLOTCHES = [
    # across the snout, in front of the eye and down to the corner of the mouth
    [(0.20, 1.75), (0.45, 1.70), (0.49, 1.52), (0.36, 1.34), (0.325, 1.17), (0.35, 0.98), (0.47, 0.84), (0.52, 0.66), (0.36, 0.40), (-0.20, 0.40), (-0.20, 1.10)],
    # over the nape, slanting back towards the shoulder
    [(0.70, 2.35), (0.79, 1.94), (1.00, 1.72), (1.22, 1.53), (1.45, 1.42), (1.64, 1.50), (1.70, 1.72), (1.58, 1.98), (1.38, 2.45), (1.05, 2.60)],
    # from the gill cover down to the breast
    [(0.74, 0.44), (0.86, 0.70), (1.02, 0.90), (1.24, 1.01), (1.44, 0.98), (1.49, 0.82), (1.40, 0.58), (1.26, 0.34), (1.16, 0.05), (0.80, 0.05)],
    # the long one low on the flank
    [(1.80, 0.76), (1.86, 1.06), (2.12, 1.17), (2.55, 1.12), (3.02, 1.04), (3.40, 0.88), (3.46, 0.64), (3.10, 0.47), (2.50, 0.38), (2.02, 0.42)],
    # the middle of the back, up into the dorsal fin
    [(3.38, 2.50), (3.16, 2.30), (2.98, 2.02), (2.80, 1.68), (2.86, 1.42), (3.14, 1.34), (3.46, 1.42), (3.70, 1.64), (3.72, 1.90), (3.66, 2.20), (3.60, 2.46)],
    # before the anal fin
    [(3.72, 0.60), (3.86, 0.77), (4.12, 0.84), (4.34, 0.78), (4.34, 0.62), (4.18, 0.44), (3.80, 0.40)],
    # behind the dorsal fin, whose last rays are cream too, and down the tail stalk
    [(5.12, 2.02), (4.98, 1.76), (4.76, 1.56), (4.60, 1.28), (4.70, 1.02), (4.96, 0.90), (5.24, 0.94), (5.42, 1.16), (5.46, 1.50), (5.72, 1.70), (5.60, 2.02)],
    # upper half of the tail fin: from its root towards the corner, wider at the rear edge
    [(5.92, 1.28), (6.08, 1.40), (6.34, 1.44), (6.64, 1.60), (7.00, 1.83), (7.40, 1.96), (7.40, 1.32), (7.06, 1.40), (6.74, 1.32), (6.42, 1.14), (6.10, 1.12)],
    # lower half: one at the root, one towards the corner
    [(6.02, 0.84), (6.12, 0.96), (6.32, 0.96), (6.44, 0.84), (6.36, 0.70), (6.14, 0.68)],
    [(6.62, 0.66), (6.78, 0.78), (7.02, 0.78), (7.40, 0.62), (7.40, 0.28), (7.04, 0.36), (6.74, 0.48)],
]


def rounded(points):
    """A closed curve through the points, without corners."""
    points = np.asarray(points, float)
    before, after, beyond = (np.roll(points, -i, axis=0) for i in (-1, 1, 2))
    s = np.linspace(0, 1, 6, endpoint=False)[:, None, None]
    curve = 0.5 * (2 * points + s * (after - before) + s ** 2 * (2 * before - 5 * points + 4 * after - beyond) + s ** 3 * (3 * points - before - 3 * after + beyond))
    return curve.transpose(1, 0, 2).reshape(-1, 2)


def in_blotch(d, y):
    """How far inside the nearest blotch every place of the side view lies, in units, negative outside."""
    best = np.full(np.shape(d), -9.0)
    for points in BLOTCHES:
        curve = rounded(points)
        within = np.zeros(np.shape(d), bool)
        for (ax, ay), (bx, by) in zip(curve, np.roll(curve, -1, axis=0)):
            if ay != by:
                within ^= ((ay > y) != (by > y)) & (d < ax + (y - ay) * (bx - ax) / (by - ay))
        distance = paintkit.polyline_distance(d, y, [*curve, curve[0]])[0]
        best = np.maximum(best, np.where(within, distance, -distance))
    return best


def young_coat(d, y, blotch):
    """Colour of a young one at a place of the side view, `blotch` deep inside a blotch. Body and fins on the midline share it."""
    soft = paintkit.noise(d * 2.2, y * 2.2, 21) - 0.5
    dark = paintkit.ramp(y + 0.2 * soft, [0.20, 0.55, 1.10, 1.80, 2.40], [(96, 44, 26), (70, 35, 25), (52, 30, 26), (54, 30, 24), (64, 33, 22)])
    dark = paintkit.mix(dark, (98, 42, 24), 0.55 * paintkit.step(1.5, 0.5, d))      # the head is a warmer brown
    inside = blotch + 0.018 * (paintkit.noise(d * 16, y * 16, 22) - 0.5)
    colour = paintkit.mix(dark, RUST, 0.75 * paintkit.step(-0.11, -0.050, inside))
    colour = paintkit.mix(colour, ORANGE, paintkit.step(-0.055, -0.025, inside))
    colour = paintkit.mix(colour, GOLD, paintkit.step(-0.005, 0.030, inside))
    return paintkit.mix(colour, CREAM, paintkit.step(0.035, 0.065, inside))


def paint_young_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[mask][:, None, i] for i in range(6))
    d = d + LENGTH / 2
    colour = young_coat(d, y, in_blotch(d, y))
    head = ring <= GILL_RING
    # the tip of the nose is brown again, above the pale lips
    nose = np.hypot((d - 0.02) / 0.17, (y - 1.075) / 0.15)
    colour = paintkit.mix(colour, ORANGE, 0.9 * paintkit.step(1.30, 1.05, nose))
    colour = paintkit.mix(colour, (122, 52, 28), 0.9 * paintkit.step(1.05, 0.75, nose))
    ys, xs = np.where(mask)
    rows = (ys[:, None] + 0.5) / SCALE[1]
    along = xs[:, None] / SCALE[0] + 0.5 * (np.floor(rows) % 2)
    rim = paintkit.step(0.40, 0.80, np.hypot(along - np.floor(along) - 0.25, (rows - np.floor(rows) - 0.5) * 0.95))
    form = np.interp(t, [0.0, 0.06, 0.18, 0.34, 0.50, 0.68, 0.82, 0.92, 1.0], [0.92, 0.97, 1.03, 1.06, 1.03, 0.98, 0.92, 0.92, 0.95])
    colour = colour * (form * (1.01 - 0.05 * rim * (d > 0.75)))[..., None]
    # relief of the head: the preopercle, the edge of the gill cover and the shadow behind it, the socket of the eye
    edge_line = paintkit.polyline_distance(d, y, PREOPERCLE)[0]
    colour *= (1 - 0.14 * (edge_line < 0.0085) * head * (y < 1.30) * (y > 0.48))[..., None]
    colour *= (1 - 0.30 * (ring > GILL_RING - 0.06) * head * (k > 2.2) * (k < 6.0))[..., None]
    colour *= (1 - 0.28 * paintkit.step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (ring > GILL_RING + 0.5) * (k > 0.8) * (k < 6.2))[..., None]
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = paintkit.mix(colour, (70, 32, 24), 0.85 * paintkit.step(1.22, 1.06, socket))
    lip = mouth(d) + np.interp(d, [0.0, 0.10, 0.20, 0.42], [0.135, 0.130, 0.112, 0.060])
    colour = paintkit.mix(colour, (214, 104, 44), 0.55 * (d < 0.42) * (np.abs(y - lip - 0.006) < 0.018))
    colour = paintkit.mix(colour, (84, 38, 26), 0.9 * (np.hypot(d - 0.275, y - 1.150) < 0.020))     # the nostril
    whole = np.zeros((*mask.shape, 3))
    whole[mask] = colour[:, 0]
    return whole


def paint_young_jaw(attrs):
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], [(255, 226, 170), (252, 206, 128), (238, 150, 66), (196, 96, 44)])
    return paintkit.mix(colour, (150, 64, 30), 0.7 * paintkit.step(0.30, 0.42, d))      # it meets the brown throat


def paint_young_lip(attrs):
    """Flushed with salmon, the crest almost cream."""
    return paintkit.ramp(attrs[..., 1], [0.0, 0.15, 0.45, 0.70, 0.88, 1.0], [(240, 146, 70), (252, 190, 126), (255, 220, 176), (252, 184, 134), (196, 96, 66), (104, 46, 36)])


def paint_young_eye(attrs):
    """Dark, with a reddish brown iris and a fine copper ring round the pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(radius, [0.50, 0.62, 0.84, 1.0], [(190, 92, 44), (124, 54, 34), (92, 42, 30), (52, 27, 24)])
    colour = np.where((radius < 0.52)[..., None], (17, 17, 32), colour)
    colour = np.where((np.maximum(np.abs(a + 0.045), np.abs(b - 0.042)) < 0.0160)[..., None], (246, 250, 255), colour)
    return colour, radius <= 1.03


def young_fin(painter, streaks, edge):
    """Painter of a fin of the midline: the coat of the body runs on over it, between rays that are lit up in orange and towards an orange
    edge. The shape is the adult's."""
    def painted(m, p, q, rays):
        alpha = painter(m, p, q, rays)[1]
        blotch = np.full(p.shape, -9.0)
        blotch[m.inside] = in_blotch(p[m.inside], q[m.inside])
        colour, dark = young_coat(p, q, blotch), paintkit.step(-0.02, -0.10, blotch)
        colour = paintkit.mix(colour, (176, 72, 26), streaks * dark * (m.ray < 0.011) * paintkit.step(0.15, 0.6, m.along))
        return paintkit.mix(colour, (240, 116, 26), edge * dark * paintkit.step(0.72, 0.92, m.along)), alpha
    return painted


def paint_young_caudal(m, p, q, rays):
    """Dark in the middle, where only the rear edge is narrowly pale."""
    colour, alpha = young_fin(paint_caudal, 0.30, 0.0)(m, p, q, rays)
    middle = np.minimum(paintkit.step(0.28, 0.33, m.position), paintkit.step(0.68, 0.63, m.position))
    return paintkit.mix(colour, (250, 214, 160), 0.85 * paintkit.step(0.945, 0.965, m.along) * middle), alpha


def paint_young_pectoral(m, p, q, rays):
    """Dark and cut shorter than the adult's, or it would hide the blotch on the flank."""
    colour = paintkit.ramp(m.along, [0.0, 0.15, 0.5, 1.0], [(150, 66, 28), (74, 37, 28), (50, 31, 30), (58, 37, 34)])
    return paintkit.mix(colour, (92, 52, 40), 0.5 * (m.ray < 0.009)), m.inside & (m.along <= 0.74 - 0.04 * np.sin(np.pi * m.across))


def paint_young_pelvic(m, p, q, rays):
    colour = paintkit.ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(120, 50, 26), (62, 33, 26), (92, 42, 24), (226, 110, 32)])
    return paintkit.mix(colour, (222, 108, 32), 0.8 * paintkit.step(0.12, 0.05, m.position)), paint_pelvic(m, p, q, rays)[1]


YOUNG_FIN_PAINTERS = {"dorsal_1": young_fin(paint_dorsal_1, 0.75, 0.85), "dorsal_2": young_fin(paint_dorsal_2, 0.45, 0.80), "anal": young_fin(paint_anal, 0.45, 0.90),
                      "pelvic": paint_young_pelvic, "caudal": paint_young_caudal, "pectoral": paint_young_pectoral}


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", None), ("jaw", paint_young_jaw if young else paint_jaw), ("lip", paint_young_lip if young else paint_lip)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = (painter(attrs) if painter else (paint_young_skin if young else paint_skin)(mask, attrs))[mask]
        alpha |= mask
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (120, 66, 58), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = (paint_young_eye if young else paint_eye)(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in (YOUNG_FIN_PAINTERS if young else FIN_PAINTERS).items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name].rays)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    def fold(clip, angle, back, below):
        """Lays the dorsal fin down. Its front half turns into the back on the ray it shares with the rear half, and both
        sink equally, so they stay one fin; the anal fin is drawn in."""
        clip.hold("dorsal_fin_1", "rotation", (angle, 0, 0))
        clip.hold("dorsal_fin_1", "position", (0, -back, 0))
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hanging almost still: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 2.4, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 13 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-6 + 4 * animkit.sine(phase, 1, l + 60))))
    fold(idle, 9.0, 0.06, 0.03)
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: one and a half calm tail beats a second. The front stays stiff; the wave grows and lags towards the tail.
    swim = animkit.Clip(0.6667, 12)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.5, 60), ("tail", 9.5, 115), ("caudal_fin", 14.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 4))
    fold(swim, 10.0, 0.10, 0.08)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, the dorsal fin laid into its groove, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 60), ("tail", 14.5, 115), ("caudal_fin", 19.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -5))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 10, sign * 10))
    fold(dart, 11.0, 0.20, 0.20)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.67 + 0.42 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -19), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 8.0, 0.08, 0.05)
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
    if args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, LAYOUT[part], fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.08)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
