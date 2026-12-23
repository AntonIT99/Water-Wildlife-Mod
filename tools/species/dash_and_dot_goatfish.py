"""Dash-and-dot goatfish (Parupeneus barberinus): model, texture and animations.

    python tools/species/dash_and_dot_goatfish.py            writes the three asset files
    python tools/species/dash_and_dot_goatfish.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2; the finished model is lifted by LIFT, so that the lower lobe of
the tail ends at 0. Proportions are measured from photographs of living fish.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "dash_and_dot_goatfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 94        # texels per unit: a texel is about 0.7 mm of fish
EYE_DENSITY = 170
LENGTH = 4.8
LIFT = 0.10


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. The back is an arch from the lips to the
# tail, highest above the pectoral fins; the belly is almost straight, as befits a fish that feeds on the ground.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.606, 0.482, 0.064),
    (0.05, 0.655, 0.430, 0.108),
    (0.16, 0.724, 0.380, 0.142),
    (0.31, 0.856, 0.338, 0.178),
    (0.50, 1.008, 0.300, 0.222),
    (0.66, 1.100, 0.276, 0.254),
    (0.84, 1.166, 0.254, 0.282),
    (1.08, 1.218, 0.232, 0.308),
    (1.30, 1.243, 0.216, 0.322),
    (1.50, 1.248, 0.205, 0.326),
    (1.76, 1.228, 0.200, 0.320),
    (2.08, 1.156, 0.206, 0.294),
    (2.44, 1.046, 0.236, 0.248),
    (2.84, 0.920, 0.290, 0.186),
    (3.22, 0.794, 0.338, 0.130),
    (3.50, 0.733, 0.352, 0.096),
    (3.70, 0.732, 0.346, 0.070),
])
MOUTH_CORNER = 0.31
JAW_TIP = 0.035                   # the thick upper lip overhangs the lower jaw by this much
JOINTS = (2.44, 3.22, 3.70)       # body | rear | tail | caudal fin: in the gap of the dorsal fins, and before and behind the dot
STALK = 0.540                     # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way; the back is a narrow arch, the belly broad.
BODY_SHAPE = [(0.40, 0.035), (0.74, 0.135), (0.95, 0.30), (1.00, 0.53), (0.89, 0.755), (0.54, 0.945)]
MID_SHAPE = [(0.43, 0.045), (0.77, 0.155), (0.96, 0.32), (1.00, 0.52), (0.90, 0.735), (0.55, 0.925)]
TAIL_SHAPE = [(0.48, 0.05), (0.81, 0.17), (0.97, 0.33), (1.00, 0.51), (0.94, 0.70), (0.62, 0.89)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.006, 0.024, 0.032, 0.030, 0.011, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, low at the end of the snout, sinking backwards."""
    return np.interp(d, [0.0, 0.05, 0.16, MOUTH_CORNER], [0.534, 0.514, 0.476, 0.434])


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
    return [(w, m, z(d)), (0.84 * w, b + 0.40 * (m - b), z(d)), (0.48 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, shoulder, side):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are its underside."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*roof, z(d)), (*shoulder, z(d)), (w, side, z(d)), (0.95 * w, m, z(d)),
                     (0.6 * w, m - 0.003, z(d)), (0.3 * w, m - 0.004, z(d)), (0, m - 0.004, z(d))])


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.030), (0.76, 0.130), (0.97, 0.36), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section([1.08, 1.10, 1.14, 1.185, 1.19, 1.13, 0.96, 0.82], [(0.40, 0.032), (0.74, 0.125), (0.95, 0.28), (1.0, 0.52), (0.91, 0.745), (0.56, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.005)], axis=1)
    # the flesh of the tail stalk ends in a blunt point on the middle of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = STALK + (fork[:, 1] - STALK) * 0.86
    fork[:, 2] += (0.10, 0.14, 0.22, 0.29, 0.29, 0.22, 0.14, 0.10)
    return [
        snout(0.00, (0.030, 0.602), (0.053, 0.590), 0.566),
        snout(0.05, (0.050, 0.648), (0.088, 0.630), 0.584),
        snout(0.16, (0.060, 0.719), (0.108, 0.692), 0.610),
        corner,
        section(0.50, [(0.42, 0.022), (0.76, 0.080), (0.95, 0.185), (1.0, 0.46), (0.90, 0.74), (0.55, 0.94)]),
        section([0.82, 0.82, 0.82, 0.82, 0.82, 0.79, 0.70, 0.62], [(0.41, 0.026), (0.75, 0.100), (0.95, 0.225), (1.0, 0.50), (0.91, 0.74), (0.56, 0.94)]),
        gill,
        shoulder,
        section([1.46, 1.46, 1.47, 1.48, 1.48, 1.46, 1.38, 1.28], BODY_SHAPE),
        section(1.76, BODY_SHAPE),
        section(2.08, BODY_SHAPE),
        section(JOINTS[0], MID_SHAPE),
        section(2.84, MID_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.50, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 11, 13, 15
EYE = dict(d=0.655, y=0.872, radius=0.098)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (384, 2), "dorsal_1": (2, 160), "dorsal_2": (92, 160), "anal": (92, 210), "pectoral": (190, 160),
          "pelvic": (262, 160), "jaw": (350, 160), "barbel": (350, 215), "eye": (390, 160), "mouth": (440, 160), "gills": (450, 160)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

# A barbel of the right side as points (d, x, y) from root to tip, and its width there. With 0.78 units it is two
# thirds as long as the head. It hangs from the chin and trails back in a soft curve.
BARBEL = [(0.185, 0.050, 0.392), (0.345, 0.085, 0.248), (0.560, 0.122, 0.118), (0.835, 0.152, 0.022)]
BARBEL_WIDTH = (0.062, 0.054, 0.042, 0.016)


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # eight spines, the first one tiny, the second and third the longest
    dorsal_1 = lean(np.linspace(1.62, 2.26, 8), [0.13, 0.65, 0.63, 0.53, 0.42, 0.31, 0.21, 0.13], [34, 41, 46, 51, 56, 61, 66, 70])
    dorsal_2 = lean(np.linspace(2.58, 3.12, 10), [0.27, 0.315, 0.30, 0.275, 0.25, 0.23, 0.215, 0.205, 0.205, 0.215], np.linspace(42, 74, 10))
    anal = lean(np.linspace(2.60, 3.04, 8), [0.27, 0.315, 0.29, 0.26, 0.235, 0.215, 0.20, 0.195], np.linspace(42, 70, 8), down=True)

    # Tail fin: a fan from the end of the tail stalk, deeply forked into two pointed lobes.
    spread = np.linspace(-1, 1, 23)
    reach = np.interp(np.abs(spread), [0, 0.15, 0.4, 0.65, 0.85, 0.95, 1.0], [0.42, 0.455, 0.64, 0.90, 1.12, 1.21, 1.235])
    angle = np.radians(30 * np.sign(spread) * np.abs(spread) ** 0.9)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((3.74, STALK + 0.165 * t), (hub + r * np.cos(a), STALK + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.5, 0.2, 0.7, 1], [0.27, 0.40, 0.54, 0.62, 0.60])
        angle = np.radians(-4 + 27 * t)
        base = np.array([0.02 * t, 0.068 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.52, 0.215), (0.655, 0.165), (0.665, 0.065), (0.59, -0.035), (0.48, -0.115), (0.35, -0.165)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.055, -0.055, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 4, 7], embed=0.06),
        "dorsal_2": Fin(dorsal_2, [0, 1, 4, 9], embed=0.06),
        "anal": Fin(anal, [0, 1, 4, 7], embed=0.06),
        "caudal": Fin(caudal, [0, 3, 7, 11, 15, 19, 22], embed=0.10),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], embed=0.06),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.285, 0.500, z(1.235)])
PECTORAL_ALONG = unit([0.42, -0.30, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.15, 1, 0.1]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.120, 0.232, z(1.30)])
PELVIC_ALONG = unit([0.34, -0.17, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.89, 0]), PELVIC_ALONG))
MIDLINE_FINS = {"dorsal_1": ("dorsal_fin_1", "body", top, 1.62), "dorsal_2": ("dorsal_fin_2", "rear", top, 2.58), "anal": ("anal_fin", "rear", bot, 2.60)}


def add_barbel(mesh, side, stations=(0, 1, 2, 3), crossed=True, wide=1.0, mirrored=False):
    """The two crossed strips of one barbel, or only one of them."""
    points = np.array([(x, y, z(d)) for d, x, y in BARBEL])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    course, flip = np.gradient(points, axis=0), np.array([side, 1, 1])
    x, y = LAYOUT["barbel"][0], LAYOUT["barbel"][1] + 4
    for strip in range(2 if crossed else 1):
        rows = []
        for i in stations:
            ahead = unit(course[i])
            level = unit(np.cross(ahead, (0, 1, 0.2)))
            upright = np.cross(level, ahead)
            # both strips aslant catch the same light, so that no stripes show along the barbel
            across = unit(level + upright * (1, -1)[strip])
            rows.append([((points[i] + w * wide * across) * flip, (x + arc[i] * DENSITY, y + 3 * np.sign(w)), (arc[i] / arc[-1], np.sign(w)))
                         for w in (-BARBEL_WIDTH[i] / 2, BARBEL_WIDTH[i] / 2)])
        for (a, b), (c, e) in zip(rows, rows[1:]):
            quad = [a, c, e, b]
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0.3 * side, 1, -0.2), island="barbel", attrs=[k for _, _, k in quad],
                     mirrored=mirrored or side < 0 or strip > 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.70, 0))
    body = model.bone("body", "root", (0, 0.70, z(1.7)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.405, z(0.33)))
    d, x, y = BARBEL[0]
    model.bone("barbel_left", "jaw", (-x, y, z(d)))
    model.bone("barbel_right", "jaw", (x, y, z(d)))
    for bone, parent, edge, d in MIDLINE_FINS.values():
        model.bone(bone, parent, (0, edge(d), z(d)))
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
        if i in (1, 2) and k >= 4:      # palate and back of the mouth; in front of them the overhanging lip is skin
            mesh.add(points, patch("mouth", 4), inside=(0, 0.75, z(0.2)), island="mouth")
        elif i == GILL_RING and k > 1:  # the edge of the gill cover, which ends below the nape
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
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
    # It is short and hardly narrower than the body, or its faces would catch another light and show as a stripe.
    for index, mesh, narrow in ((FIRST_REAR, rear, 0.90), (FIRST_TAIL, tail, 0.84), (FIRST_CAUDAL, caudal, 0.72)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (narrow, 0.5 + narrow / 2, 1) + centre - (0, 0, 0.08), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open; a little shorter than the upper lip.
    def jaw_ring(d, scale=1.0, tongue=0.03):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below]
    chin = Loft([jaw_ring(JAW_TIP, 0.90, tongue=0.002), jaw_ring(0.16, 1.0),
                 jaw_ring(MOUTH_CORNER + 0.012, 1.015) - np.array([(0, 0, 0)] * 2 + [(0, 0.004, 0)] * 3)], DENSITY, anchor=1)  # a hair larger than the head there
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.45, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)
    add_barbel(model.mesh("barbel_right"), 1)
    add_barbel(model.mesh("barbel_left"), -1)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    cheek = [loft.rings[a][b] for a, b in ((4, 3), (5, 3), (5, 4), (4, 4))]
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
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.028) for a in angles]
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
    for name, bone in [(name, entry[0]) for name, entry in MIDLINE_FINS.items()] + [("caudal", "caudal_fin")]:
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=3, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.009)
    # From afar one strip is enough for a barbel, a little wider.
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        add_barbel(far, side, stations=(0, 1, 3), crossed=False, wide=1.4, mirrored=True)

    # Lift the whole fish; the two skins share some faces, and each may be moved only once.
    for face in {id(face): face for mesh in [bone.mesh for bone in model.bones.values()] + list(model.far.values()) for face in mesh.faces}.values():
        face.points = [(x, y + LIFT, z_) for x, y, z_ in face.points]
    for bone in model.bones.values():
        bone.pivot = (bone.pivot[0], bone.pivot[1] + LIFT, bone.pivot[2])
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The dash: the height of its middle and half its thickness, from the upper lip through the eye to below the second
# dorsal fin. The dot sits alone on the end of the tail stalk.
DASH = ([0.05, 0.16, 0.36, 0.655, 0.80, 1.06, 1.48, 1.88, 2.28, 2.54, 2.80, 3.00], [0.585, 0.628, 0.735, 0.872, 0.908, 0.932, 0.930, 0.893, 0.826, 0.774, 0.722, 0.684])
DASH_HALF = ([0.05, 0.16, 0.36, 0.60, 0.74, 0.88, 1.10, 1.50, 2.20, 2.62, 2.84, 3.02], [0.030, 0.050, 0.060, 0.056, 0.040, 0.037, 0.044, 0.055, 0.056, 0.048, 0.034, 0.004])
DASH_END = 3.00
DASH_COLOUR = ([0.05, 0.35, 0.70, 1.05, 1.60], [(140, 74, 66), (112, 54, 48), (78, 40, 38), (50, 31, 31), (34, 25, 28)])
DOT = dict(d=3.540, y=0.542, radius=0.104)
BACK_COLOUR = ([0.0, 0.35, 0.75, 1.0], [(214, 200, 214), (202, 187, 206), (184, 169, 190), (170, 156, 178)])
BELOW_COLOUR = ([0.0, 0.10, 0.30, 0.55, 0.80, 1.0], [(255, 253, 250), (252, 250, 246), (249, 243, 234), (250, 242, 233), (254, 248, 243), (255, 251, 248)])
SCALE = (0.090, 0.086)  # units: a goatfish has large scales, about 28 from the gill cover to the tail


def dash(d):
    return np.interp(d, *DASH)


def scales(d, y, t, ys):
    """Row, column and place within the scale of every texel. The rows run along the dash, as they do on the fish."""
    down = ys / DENSITY + dash(np.clip(d, 1.0, 3.0)) - (np.clip(d, 3.0, 4.0) - 3.0) * 0.12
    row = np.floor(down / SCALE[1])
    along = d / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    return row, column, along - column, down / SCALE[1] - row


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    line = dash(d)
    above, below = np.clip((y - line) / (top(d) - line), 0, 1), np.clip((line - y) / (line - bot(d)), 0, 1)
    row, column, cx, cy = scales(d, y, t, ys)
    chance = paintkit.cell_random(column, row, 5)

    pale = ramp(below, *BELOW_COLOUR)
    lilac = ramp(above, *BACK_COLOUR)
    # behind the dash the back fades into the cream of the tail stalk
    lilac = mix(lilac, (232, 220, 220), 0.7 * step(2.7, 3.3, d))
    # behind the end of the dash no edge parts the two
    colour = mix(pale, lilac, np.where(d < 2.9, y > line, step(-0.10, 0.12, y - line)))
    # Yellow above the dash, strongest from the shoulder to the second dorsal fin; it frays out scale by scale.
    height = (y - line) / 0.245 + 0.30 * (chance - 0.5)
    yellow = step(1.05, 0.60, height) * (y > line) * step(1.10, 1.50, d) * step(3.10, 2.60, d)
    colour = mix(colour, (250, 212, 66), 0.88 * yellow)

    # Each scale: a light field and a fine yellowish edge behind, round like the scale.
    reach = np.hypot(cx - 0.28, (cy - 0.5) * 1.08)
    edge = step(0.52, 0.66, reach)
    flank = step(0.97, 0.74, t) * step(0.0, 0.03, d - 1.15)
    faint = np.where(y > line, 0.55, 1.0) * (0.80 + 0.4 * (chance - 0.5))
    gold = np.where((y > line)[..., None], (190, 160, 128), (222, 186, 104))
    colour = mix(colour, gold, 0.62 * edge * flank * faint)
    colour = mix(colour, (255, 255, 255), 0.18 * step(0.42, 0.15, reach) * flank * np.where(y > line, 0.45, 1.0))
    colour *= (1 + 0.035 * (chance - 0.5) * flank)[..., None]
    # A breath of lilac on the lower flank, in patches larger than a scale.
    tint = noise(d * 3.0, y * 5, 9)
    colour = mix(colour, (232, 224, 246), 0.38 * (y < line) * step(0.50, 0.80, tint) * step(0.95, 0.6, below))
    # Form, the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.28, 0.45, 0.64, 0.78, 0.90, 1.0], [0.88, 0.94, 1.01, 1.02, 1.01, 0.985, 0.95, 0.975, 0.99])[..., None]
    # a darker line where each fin stands on the body
    on_back = ((d > 1.62) & (d < 2.28)) | ((d > 2.58) & (d < 3.13))
    on_belly = (d > 2.60) & (d < 3.05)
    colour *= (1 - 0.16 * (t < 0.013) * on_back - 0.10 * (t > 0.975) * on_belly)[..., None]

    # The two marks of the species. The dash has the edge of the scales it lies on, the dot is clean and round.
    saw = 0.020 * (np.abs(cx - 0.5) * 2 - 0.5) * step(1.1, 1.4, d)
    off = np.abs(y - line + saw * np.sign(line - y))
    half = np.interp(d, *DASH_HALF)
    here = (d > 1.0) & (d < DASH_END)
    colour = mix(colour, (255, 254, 252), 0.55 * here * (y < line) * step(half + 0.075, half + 0.02, off))
    dark = ramp(d, *DASH_COLOUR) * (1 + 0.16 * (chance - 0.5) * flank)[..., None]
    colour = mix(colour, dark, 0.96 * here * step(half + 0.006, half - 0.006, off))
    spot = np.hypot(d - DOT["d"], y - DOT["y"])
    colour = mix(colour, (30, 23, 26), 0.97 * step(DOT["radius"] + 0.006, DOT["radius"] - 0.006, spot))

    # shadow at the root of the pectoral fin and under the edge of the gill cover
    colour *= (1 - 0.12 * step(1.15, 0.6, np.hypot((d - 1.27) / 0.06, (y - 0.50) / 0.10)))[..., None]
    colour *= (1 - 0.24 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * step(1.4, 2.8, k) * (k < 6.4))[..., None]
    # the stalk pales into the lilac of the tail fin
    colour = mix(colour, CAUDAL_ROOT, 0.95 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.75, ring) * (spot > DOT["radius"]))

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth skin: lilac with a rose tinge above, the reddish brown front of the dash from the lip to the eye,
    white on cheek and gill cover, rose lips."""
    line = dash(d)
    above = np.clip((y - line) / np.maximum(top(d) - line, 0.03), 0, 1)
    below = np.clip((line - y) / np.maximum(line - bot(d), 0.03), 0, 1)
    roof = mix(ramp(above, *BACK_COLOUR), (232, 192, 192), 0.62 * step(0.75, 0.12, d) + 0.14)
    cheeks = ramp(below, [0.0, 0.15, 0.45, 0.75, 1.0], [(255, 252, 250), (253, 249, 247), (250, 243, 241), (248, 236, 234), (252, 244, 241)])
    cheeks = mix(cheeks, (246, 214, 210), 0.55 * step(0.55, 0.15, d))
    head = np.where((y > line)[..., None], roof, cheeks)
    fleck = noise(d * 9, t * 12, 2)
    head *= (1 + 0.05 * (fleck - 0.5))[..., None]
    head *= np.interp(t, [0.0, 0.06, 0.20, 0.40, 0.66, 0.82, 0.93, 1.0], [0.90, 0.96, 1.02, 1.01, 0.99, 0.955, 0.985, 1.0])[..., None]

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    # the dash, with a light border below it
    half, off = np.interp(d, *DASH_HALF), np.abs(y - line)
    head = mix(head, (255, 254, 255), 0.7 * (y < line) * step(half + 0.070, half + 0.012, off) * (d > 0.22))
    band = step(half + 0.012, half - 0.010, off) * step(0.05, 0.13, d)
    head = mix(head, ramp(d, *DASH_COLOUR), 0.94 * band)

    # relief: the cheek bulges and falls away towards the edge of the preopercle, the gill cover towards its rear edge
    crease, _ = paintkit.polyline_distance(d, y, [(0.885, 0.80), (0.905, 0.64), (0.875, 0.46), (0.79, 0.355), (0.62, 0.315)])
    behind = (d > np.interp(y, [0.315, 0.355, 0.46, 0.64, 0.80], [0.62, 0.79, 0.875, 0.905, 0.885])) & (y < 0.82)
    cheek = ~behind & (d > 0.42) & (y < 0.78) & (t < 0.86)
    head *= (1 + cheek * (0.02 - 0.085 * step(0.060, 0.010, crease)))[..., None]
    head *= (1 - 0.05 * behind * step(0.07, 0.010, crease))[..., None]
    head = mix(head, (196, 164, 166), 0.45 * step(0.015, 0.003, crease))
    # a few fine yellow lines below the eye and across the gill cover
    for points in ([(0.40, 0.655), (0.55, 0.715), (0.68, 0.745), (0.83, 0.785), (1.04, 0.800)], [(0.93, 0.735), (1.03, 0.720), (1.10, 0.660)], [(0.70, 0.690), (0.80, 0.700)]):
        near, _ = paintkit.polyline_distance(d, y, points)
        head = mix(head, (236, 208, 112), 0.42 * step(0.015, 0.003, near))
    # shade along the gill cover, then its fleshy edge
    rim = GILL_RING - ring
    low = (y < line - half) * (k < 6.6)
    head *= (1 - 0.08 * step(0.34, 0.18, rim) * (rim > 0.11) * low)[..., None]
    head = mix(head, (204, 160, 156), 0.55 * (rim < 0.11) * low)
    # the eye sits in a dusky ring
    head = mix(head, (92, 56, 56), 0.45 * (socket < 1.10))

    # Thick rose lips that thin out towards the corner of the mouth, the cleft between them, the groove above, nostrils.
    cleft = mouth(d)
    fat = np.interp(d, [0.0, 0.08, 0.20, 0.27, MOUTH_CORNER + 0.02], [0.090, 0.072, 0.056, 0.034, 0.0])
    lip = (y > cleft - 0.01) * step(0.006, -0.006, y - cleft - fat) * (d < MOUTH_CORNER + 0.02)
    head = mix(head, (240, 184, 180), 0.80 * lip)
    head = mix(head, (240, 184, 180), 0.75 * (ring < 0.45))
    head = mix(head, (176, 116, 114), 0.50 * step(0.016, 0.004, np.abs(y - cleft - fat - 0.006)) * step(0.06, 0.10, d) * (d < MOUTH_CORNER + 0.03))
    head = mix(head, (120, 66, 66), 0.85 * step(0.017, 0.005, np.abs(y - cleft)) * (d < MOUTH_CORNER + 0.022) * (ring > 0.6) * (k < 4.3))
    for at in ((0.425, 0.862), (0.480, 0.900)):
        head = mix(head, (120, 84, 92), 0.80 * (np.maximum(np.abs(d - at[0]), np.abs(y - at[1])) < 0.0115))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(242, 192, 188), (246, 206, 202), (252, 230, 226), (252, 241, 238), (253, 245, 242)])
    colour = mix(colour, (240, 186, 182), 0.6 * step(0.12, JAW_TIP, d))
    colour = mix(colour, (250, 236, 233), 0.85 * step(0.20, MOUTH_CORNER, d))
    colour *= (1 + 0.04 * (noise(d * 10, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (204, 150, 148), 0.32 * step(0.30, 0.05, np.abs(k - 1.75)) * step(0.06, 0.10, d) * step(0.28, 0.20, d))   # fold under the lower lip
    return mix(colour, (150, 92, 92), 0.55 * step(1.18, 1.0, k))


def paint_eye(attrs):
    """Golden iris, dusky where the dash runs through, with an orange-red ring round the pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.3, 0.35, 0.8], [(244, 234, 214), (236, 212, 160), (212, 170, 112), (150, 104, 80)])
    pupil = np.hypot(a / 1.06, b) / EYE["radius"]
    colour = mix(colour, (204, 76, 44), 0.85 * step(0.68, 0.62, pupil))
    colour = np.where((pupil < 0.50)[..., None], (16, 14, 22), colour)
    colour = np.where((radius > 0.90)[..., None], (84, 48, 48), colour)
    colour = np.where((np.maximum(np.abs(a + 0.022), np.abs(b - 0.024)) < 0.0095)[..., None], (248, 250, 252), colour)
    return colour, radius <= 1.0


def paint_barbel(attrs):
    """White, a little rose at the root and along the lower side."""
    s, w = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0.0, 0.18, 1.0], [(248, 226, 220), (255, 250, 246), (255, 253, 250)])
    return colour * (1 - 0.07 * step(0.0, 0.8, -w))[..., None]


RAY = 0.0058  # half the thickness of a ray, in units
CAUDAL_ROOT = (226, 218, 234)


def paint_fin(m, colours, seed, ray=(176, 170, 208), strength=0.42, notch=0.0):
    """A clear fin seen against the water: whitish near the body, pale lilac-blue outside, with darker rays.
    `notch` cuts the membrane in between the tips of the spines."""
    colour = ramp(m.along, [0.0, 0.30, 0.70, 1.0], colours)
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, seed) - 0.5))[..., None]
    colour *= (1 - 0.10 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, ray, strength * (m.ray < RAY))
    limit = 1 - notch * 4 * np.clip(m.across, 0, 1) * (1 - np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) & (m.along >= -0.15)


def paint_caudal(m):
    colour, alpha = paint_fin(m, [CAUDAL_ROOT, (222, 216, 236), (208, 206, 234), (196, 198, 232)], 12, strength=0.34)
    outer = np.minimum(m.position, 1 - m.position)
    colour = mix(colour, (188, 186, 226), 0.55 * step(0.07, 0.02, outer))
    return colour, alpha


CLEAR = [(240, 230, 230), (232, 226, 238), (220, 218, 238), (210, 210, 236)]
FIN_PAINTERS = {"dorsal_1": lambda m: paint_fin(m, [(226, 212, 220), (226, 218, 232), (216, 212, 234), (208, 206, 234)], 7, strength=0.55, notch=0.09),
                "dorsal_2": lambda m: paint_fin(m, [(232, 220, 222), (228, 220, 232), (216, 212, 234), (206, 206, 234)], 8),
                "anal": lambda m: paint_fin(m, CLEAR, 10), "caudal": paint_caudal,
                "pectoral": lambda m: paint_fin(m, [(246, 226, 220), (244, 230, 230), (236, 228, 236), (230, 226, 238)], 13, ray=(206, 180, 194)),
                "pelvic": lambda m: paint_fin(m, [(250, 240, 236), (240, 234, 240), (224, 222, 240), (214, 214, 238)], 14)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 92, 92)), ("gills", (176, 126, 122))):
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

def fold(clip, height):
    """Lays the first dorsal fin down to this share of its height. The back slopes under the fin, so it is
    tilted as well, which keeps its foot on the body."""
    slope = (top(1.62) - top(2.26)) / 0.64
    clip.hold("dorsal_fin_1", "scale", (1, height, 1))
    return -float(np.degrees(np.arctan(slope) - np.arctan(height * slope)))


def animations():
    clips = {}
    lean_fins = lambda clip, amount, cycles, lag: [clip.rotate(bone, lambda phase, a=a, l=l: (0, 0, a * sine(phase, cycles, l)))
                                                   for bone, a, l in (("dorsal_fin_2", amount, lag + 50), ("anal_fin", -amount, lag + 50))]

    # Close above the sand: the pectoral fins scull in turn, the tail sways, and the barbels feel over the ground,
    # one after the other and each in its own time.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.2, 105), ("caudal_fin", 4.5, 155)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 15 * sine(phase, 3, l)), s * 9 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (-1 + 9 * sine(phase, 2, l) + 3 * sine(phase, 3, l + 70),
                                                                  s * (3 + 9 * sine(phase, 1, l + 40) + 4 * sine(phase, 3, l)), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    lean_fins(idle, 2.5, 1, 60)
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 1.5 * sine(phase, 1, 60)))
    idle.track("root", "position", lambda phase: (0, 0.035 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.8 lengths a second: two easy beats a second. The first dorsal fin is half folded, as
    # it is on a goatfish under way; the barbels trail and still probe a little.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 5.0, 50), ("tail", 8.5, 110), ("caudal_fin", 11.0, 170)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 3 * sine(phase, 2, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 3))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (5 + 6 * sine(phase, 1, l), s * 5 * sine(phase, 1, l + 60) + 1.5 * sine(phase, 2, 0), 0))
    lean_fins(swim, 3.0, 2, 90)
    tilt = fold(swim, 0.55)
    swim.rotate("dorsal_fin_1", lambda phase: (tilt, 0, 2.0 * sine(phase, 2, 90)))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider; dorsal fin laid down, paired fins pressed on, barbels folded under the chin.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 10.0, 55), ("tail", 15.5, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 12, sign * 8))
        dart.hold(f"barbel_{side}", "rotation", (18, sign * 4, 0))
    dart.hold("dorsal_fin_1", "rotation", (fold(dart, 0.20), 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.34 - LIFT + 0.32 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 6 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (6 + 10 * max(0.0, curl(phase))), 0))
        # limp: both barbels hang towards the ground
        flop.rotate(f"barbel_{side}", lambda phase: (12, -8 + 5 * curl(phase), 0))
    flop.hold("dorsal_fin_1", "rotation", (fold(flop, 0.5), 0, 0))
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
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
