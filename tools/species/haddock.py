"""Haddock (Melanogrammus aeglefinus): model, texture and animations.

    python tools/species/haddock.py            writes the three asset files
    python tools/species/haddock.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to the
tip of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Proportions are measured from photographs of living and dead
fish; the places of the fins also from a drawing of the skeleton.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "haddock"
WIDTH, HEIGHT = 512, 256
DENSITY = 77        # texels per unit: a texel is about 0.8 mm of fish
EYE_DENSITY = 125
LENGTH = 6.4


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. Heavy in front, deepest under the
# first dorsal fin, then an even taper; the belly rises more than the back sinks.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.905, 0.825, 0.032),
    (0.055, 0.982, 0.770, 0.090),
    (0.16, 1.066, 0.690, 0.150),
    (0.34, 1.156, 0.575, 0.228),
    (0.52, 1.215, 0.470, 0.292),
    (0.92, 1.375, 0.325, 0.385),
    (1.24, 1.480, 0.245, 0.428),
    (1.58, 1.555, 0.208, 0.450),
    (2.00, 1.585, 0.200, 0.456),
    (2.56, 1.548, 0.212, 0.420),
    (3.20, 1.455, 0.310, 0.340),
    (3.95, 1.335, 0.510, 0.232),
    (4.65, 1.245, 0.775, 0.142),
    (5.05, 1.215, 0.895, 0.100),
    (5.35, 1.215, 0.935, 0.076),
    (5.58, 1.235, 0.925, 0.056),
])
MOUTH_CORNER = 0.52
JAW_TIP = 0.175                   # the snout overhangs the lower jaw by this much
JOINTS = (2.56, 3.95, 5.35)       # body | rear | tail | caudal fin: each in the gap between two fins
STALK = 1.075                     # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Nearly round in front, pressed flat
# behind; seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.41, 0.040), (0.75, 0.150), (0.94, 0.30), (1.00, 0.56), (0.86, 0.77), (0.50, 0.94)]
MID_SHAPE = [(0.43, 0.045), (0.76, 0.160), (0.94, 0.31), (1.00, 0.56), (0.87, 0.77), (0.52, 0.93)]
TAIL_SHAPE = [(0.48, 0.05), (0.80, 0.17), (0.95, 0.32), (1.00, 0.54), (0.93, 0.73), (0.62, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.012, 0.036, 0.042, 0.040, 0.024, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, low and nearly level."""
    return np.interp(d, [0.0, 0.055, 0.16, MOUTH_CORNER], [0.830, 0.775, 0.738, 0.632])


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
    return [(w, m, z(d)), (0.82 * w, b + 0.38 * (m - b), z(d)), (0.46 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, shoulder, side):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are its underside."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*roof, z(d)), (*shoulder, z(d)), (w, side, z(d)), (0.93 * w, m, z(d)),
                     (0.62 * w, m - 0.004, z(d)), (0.31 * w, m - 0.006, z(d)), (0, m - 0.006, z(d))])


def rings():
    corner = section(MOUTH_CORNER, [(0.45, 0.020), (0.80, 0.085), (0.98, 0.21), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section([1.40, 1.43, 1.50, 1.57, 1.60, 1.52, 1.26, 1.08], [(0.42, 0.036), (0.76, 0.14), (0.96, 0.29), (1.0, 0.54), (0.89, 0.75), (0.54, 0.93)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # the flesh of the tail stalk ends in a blunt point on the middle of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = STALK + (fork[:, 1] - STALK) * 0.8
    fork[:, 2] += (0.11, 0.17, 0.24, 0.30, 0.30, 0.24, 0.17, 0.11)
    return [
        snout(0.00, (0.014, 0.903), (0.026, 0.892), 0.868),
        snout(0.055, (0.040, 0.976), (0.074, 0.953), 0.886),
        snout(0.16, (0.068, 1.056), (0.126, 1.016), 0.905),
        snout(0.34, (0.104, 1.143), (0.188, 1.090), 0.945),
        corner,
        section([0.92, 0.92, 0.92, 0.92, 0.91, 0.87, 0.76, 0.66], [(0.43, 0.025), (0.78, 0.095), (0.96, 0.215), (1.0, 0.51), (0.88, 0.73), (0.52, 0.94)]),
        section([1.18, 1.19, 1.20, 1.22, 1.21, 1.13, 0.97, 0.84], [(0.42, 0.030), (0.76, 0.12), (0.96, 0.26), (1.0, 0.52), (0.90, 0.74), (0.54, 0.93)]),
        gill,
        shoulder,
        section([1.96, 1.96, 1.98, 2.00, 2.00, 1.97, 1.86, 1.66], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.20, MID_SHAPE),
        section(JOINTS[1], MID_SHAPE),
        section(4.65, TAIL_SHAPE),
        section(5.05, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 7, 10, 12, 15
EYE = dict(d=0.685, y=0.955, radius=0.185)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (417, 160), "dorsal_1": (2, 146), "dorsal_2": (80, 146), "dorsal_3": (80, 209), "anal_1": (190, 146),
          "anal_2": (190, 209), "pectoral": (300, 146), "pelvic": (300, 209), "eye": (446, 4), "jaw": (446, 64), "mouth": (446, 120), "gills": (458, 120)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def triangular(first, last, apex, front, count, below=False, round_=0.0, hollow=0.0, free=0.07, bulge=0.05):
    """Rays of a cod's triangular fin from `first` to `last`. The first ones end along the front edge,
    which bulges a little, the others along the rear edge from the `apex` (length, height above the back)
    down to the free tip of the last ray; `hollow` curves that edge inwards. `front` is the share of the
    rays in the front edge."""
    edge, sign = (bot, -1) if below else (top, 1)
    s = np.linspace(0, 1, count)
    bases = first + (last - first) * s
    high = np.array([apex[0], edge(apex[0]) + sign * apex[1]])
    start, end = np.array([first, edge(first)]), np.array([last + free * 1.6, edge(last + free * 1.6) + sign * free])
    rays = []
    for base, share in zip(bases, s):
        if share < front:
            t = 0.55 + 0.45 * share / front
            way = high - start
            tip = start + t * way + bulge * 4 * t * (1 - t) * np.array([-abs(way[1]), sign * way[0]])
        else:
            t = (share - front) / (1 - front)
            tip = high + t * (end - high) + np.array([-hollow, 0]) * np.sin(np.pi * t)
            tip[1] += sign * round_ * np.sin(np.pi * t)
        rays.append(((base, edge(base)), tuple(tip)))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal_1 = triangular(1.72, 2.45, (2.44, 0.98), 0.21, 15, hollow=0.10, free=0.05)
    dorsal_2 = triangular(2.68, 3.80, (3.36, 0.53), 0.22, 19, round_=0.035)
    dorsal_3 = triangular(4.06, 4.90, (4.56, 0.36), 0.24, 16, round_=0.025)
    anal_1 = triangular(2.74, 3.80, (3.38, 0.47), 0.26, 19, below=True, round_=0.045, bulge=0.09)
    anal_2 = triangular(4.06, 4.92, (4.56, 0.34), 0.26, 16, below=True, round_=0.03, bulge=0.07)

    # Tail fin: a fan from the end of the tail stalk, its rear edge slightly hollow, the corners pointed.
    spread = np.linspace(-1, 1, 21)
    angle = np.radians(35 * spread)
    reach = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.85, 0.95, 1.0], [0.765, 0.80, 0.885, 0.985, 1.01, 0.96])
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((5.40, STALK + 0.135 * t), (hub + r * np.cos(a), STALK + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.5, 0.1, 0.6, 1], [0.34, 0.52, 0.76, 0.90, 0.84])
        angle = np.radians(-2 + 15 * t)
        base = np.array([0.02 * t, 0.095 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    # slim, the second ray drawn out
    pelvic_tips = [(0.50, 0.125), (0.70, 0.085), (0.545, 0.02), (0.47, -0.05), (0.37, -0.11), (0.26, -0.14)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.06, -0.06, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 3, 8, 14], embed=0.06),
        "dorsal_2": Fin(dorsal_2, [0, 4, 11, 18], embed=0.07),
        "dorsal_3": Fin(dorsal_3, [0, 4, 15], embed=0.07),
        "anal_1": Fin(anal_1, [0, 5, 11, 18], embed=0.07),
        "anal_2": Fin(anal_2, [0, 4, 15], embed=0.07),
        "caudal": Fin(caudal, [0, 5, 10, 15, 20], embed=0.12),
        "pectoral": Fin(pectoral, [0, 4, 9, 14], embed=0.07),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.07),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.385, 0.655, z(1.68)])
PECTORAL_ALONG = unit([0.44, -0.16, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.12, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.150, 0.240, z(1.40)])  # on the throat, in front of the pectorals
PELVIC_ALONG = unit([0.27, -0.52, 0.76])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.90, 0]), PELVIC_ALONG))
MIDLINE_FINS = {"dorsal_1": ("dorsal_fin_1", "body", top, 1.72), "dorsal_2": ("dorsal_fin_2", "rear", top, 2.68), "dorsal_3": ("dorsal_fin_3", "tail", top, 4.06),
                "anal_1": ("anal_fin", "rear", bot, 2.74), "anal_2": ("anal_fin_2", "tail", bot, 4.06)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.90, 0))
    body = model.bone("body", "root", (0, 0.90, z(2.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.520, z(0.55)))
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
        if i in (2, 3) and k >= 4:      # palate and back of the mouth; in front of them the overhanging snout is skin
            mesh.add(points, patch("mouth", 4), inside=(0, 1.0, z(0.3)), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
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
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.84, 1) + centre - (0, 0, 0.16), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open; shorter than the snout.
    def jaw_ring(d, scale=1.0, tongue=0.04):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.003, z(d)), *below]
    chin = Loft([jaw_ring(JAW_TIP, 0.72, tongue=0.003), jaw_ring(0.34, 0.96), jaw_ring(MOUTH_CORNER + 0.015, 1.015) - np.array([(0, 0, 0)] * 2 + [(0, 0.005, 0)] * 3)], DENSITY, anchor=1)  # a hair larger than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.68, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)
    # The barbel, one small face under the tip of the jaw; it borrows the colour of the chin.
    root = np.array([0, bot(0.24) + 0.012, z(0.24)])
    shade = chin.flat[0][3] + chin_corner + (4, 0)
    jaw.add([root - (0, 0, 0.022), root + (0, 0, 0.022), root + (0, -0.105, 0.050)], [shade, shade + (1, 0), shade + (0, 1)], outward=(1, 0, 0), island="jaw", mirrored=True)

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.044) for a in angles]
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
                  mouth=4, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.009)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Height of the lateral line as a share of the depth, from the back; an arch that sinks to the middle of the stalk.
LINE = ([1.50, 1.75, 2.10, 2.56, 3.10, 3.65, 4.10, 4.70, 5.60], [0.265, 0.262, 0.270, 0.300, 0.355, 0.425, 0.475, 0.510, 0.500])
LINE_COLOUR = (20, 17, 24)
BLOTCH = dict(d=2.03, y=1.045, across=0.165, high=0.225)
# From the lateral line up to the ridge of the back, and down to the middle of the belly.
ABOVE = ([0.0, 0.25, 0.60, 1.0], [(146, 130, 144), (122, 108, 122), (94, 83, 97), (70, 62, 75)])
BELOW = ([0.0, 0.12, 0.32, 0.52, 0.68, 0.80, 1.0], [(222, 204, 214), (244, 226, 230), (236, 220, 236), (212, 198, 226), (226, 216, 232), (248, 243, 249), (251, 247, 252)])
HEAD_TO_THROAT = ([0.00, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 1.00],
                  [(74, 66, 76), (98, 87, 98), (134, 120, 131), (188, 172, 182), (222, 208, 216), (238, 228, 232), (248, 242, 247), (251, 247, 252)])
SCALE = (4.0, 3.0)  # texels: small, as a haddock's scales are, but still a pattern


def line_height(d):
    return top(d) - np.interp(d, *LINE) * (top(d) - bot(d))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    line = line_height(d)
    above, below = (y - line) / (top(d) - line), (line - y) / (line - bot(d))

    colour = np.where((y > line)[..., None], paintkit.ramp(above, *ABOVE), paintkit.ramp(below, *BELOW))
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    rim = paintkit.step(0.40, 0.78, np.hypot(cx - 0.26, (cy - 0.5) * 0.95))
    chance = paintkit.cell_random(column, row, 5)
    scaled = np.where(y > line, 0.75, paintkit.step(0.86, 0.66, below))
    # the silver breaks into rose and cool blue, in patches larger than a scale
    tint = paintkit.noise(d * 3.2, y * 5, 9)
    silver = (y < line) * paintkit.step(0.80, 0.60, below)
    colour = paintkit.mix(colour, (250, 208, 210), 0.34 * silver * paintkit.step(0.52, 0.80, tint) * paintkit.step(0.62, 0.30, below))
    colour = paintkit.mix(colour, (200, 210, 242), 0.32 * silver * paintkit.step(0.48, 0.20, tint))
    glint = (chance > 0.88) * silver
    colour *= (1 + scaled * (0.035 - 0.085 * rim + 0.05 * (chance - 0.5) + 0.05 * glint))[..., None]
    colour *= (1 + 0.09 * (paintkit.noise(d * 5, t * 8, 1) - 0.5) * (y > line))[..., None]
    # Form, the same on both sides, because the game lights each facet flat: a sheen on the shoulder
    # of the back, the turn into shadow low on the flank before the white belly.
    colour *= np.interp(t, [0.0, 0.06, 0.18, 0.28, 0.45, 0.66, 0.78, 0.88, 1.0], [0.86, 0.92, 1.03, 1.04, 1.03, 0.98, 0.93, 0.98, 1.0])[..., None]
    # a dark line where each fin stands on the body
    on_back, on_belly = np.zeros(d.shape, bool), np.zeros(d.shape, bool)
    for name, first, last in (("back", 1.72, 2.46), ("back", 2.68, 3.80), ("back", 4.06, 4.90), ("belly", 2.74, 3.80), ("belly", 4.06, 4.92)):
        if name == "back":
            on_back |= (d > first) & (d < last)
        else:
            on_belly |= (d > first) & (d < last)
    colour *= (1 - 0.22 * (t < 0.022) * on_back - 0.12 * (t > 0.975) * on_belly)[..., None]

    # The two marks of the species. The blotch lies under the line and has a soft, slightly ragged edge.
    spot = np.hypot((d - BLOTCH["d"]) / BLOTCH["across"], (y - BLOTCH["y"]) / BLOTCH["high"])
    spot = spot + 0.16 * (paintkit.noise(d * 11, y * 11, 21) - 0.5)
    colour = paintkit.mix(colour, (30, 26, 34), 0.94 * paintkit.step(1.13, 0.80, spot))
    off = np.abs(y - line)
    here = paintkit.step(1.56, 1.66, d)
    colour = paintkit.mix(colour, (86, 74, 88), 0.50 * here * paintkit.step(0.062, 0.026, off))
    colour = paintkit.mix(colour, LINE_COLOUR, 0.95 * here * (off < 0.026))

    # shadow at the root of the pectoral fin and under the edge of the gill cover
    colour *= (1 - 0.26 * (np.hypot((d - 1.70) / 0.06, (y - 0.655) / 0.13) < 1))[..., None]
    colour *= (1 - 0.36 * paintkit.step(GILL_RING + 1.26, GILL_RING + 1.0, ring) * paintkit.step(1.2, 2.6, k) * (k < 6.4))[..., None]
    # the stalk of the tail darkens into the base of the fin
    colour = paintkit.mix(colour, (88, 82, 104), 0.9 * paintkit.step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.75, ring))

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth skin over cheek and gill cover: purplish grey above, silvery with a rose tinge on the
    cheek, white below. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = paintkit.noise(bd * 9, block(t) * 12, 2)
    # by height rather than girth in front, where the rings end at the mouth
    front = np.interp((top(d) - y) / (top(d) - mouth(d)), [0, 0.45, 0.8, 1.0, 1.7], [0.02, 0.24, 0.40, 0.56, 0.95])
    share = front + (t - front) * paintkit.step(3.6, 5.0, ring)
    head = paintkit.ramp(share, *HEAD_TO_THROAT)
    underside = (ring < 2.0) & (k > 4.0)
    head = np.where(underside[..., None], (214, 200, 206), head)
    # dusky tip of the snout and band from there to the eye
    head = paintkit.mix(head, (112, 98, 110), 0.42 * paintkit.step(0.62, 0.05, d) * (y > mouth(d) + 0.055) * ~underside)
    head *= (1 + 0.09 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    head *= np.interp(t, [0.0, 0.08, 0.22, 0.40, 0.68, 0.82, 0.93, 1.0], [0.88, 0.95, 1.03, 1.02, 0.99, 0.94, 0.99, 1.0])[..., None]

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    cheek_line, _ = paintkit.polyline_distance(d, y, [(1.12, 1.10), (1.15, 0.88), (1.11, 0.64), (0.99, 0.48), (0.80, 0.42)])
    behind = (d > np.interp(y, [0.42, 0.48, 0.64, 0.88, 1.10], [0.80, 0.99, 1.11, 1.15, 1.12])) & (y < 1.12)
    cheek = ~behind & (d > 0.55) & (y < EYE["y"]) & (y > 0.44) & (t < 0.82)
    # rose and blue sheen of the silver on cheek and gill cover
    sheen = paintkit.noise(bd * 5, by * 7, 4)
    silver = paintkit.step(0.32, 0.44, t) * paintkit.step(0.84, 0.72, t) * paintkit.step(0.62, 0.80, d) * (socket > 1.25)
    head = paintkit.mix(head, (248, 212, 212), 0.40 * silver * paintkit.step(0.52, 0.78, sheen))
    head = paintkit.mix(head, (196, 206, 236), 0.42 * silver * paintkit.step(0.48, 0.22, sheen))
    # relief: the cheek bulges below the eye and falls away towards the edge of the preopercle, the
    # gill cover towards its rear edge
    head *= (1 + cheek * (0.05 * np.clip(1 - np.hypot(d - 0.86, (y - 0.72) * 1.2) / 0.24, 0, 1) - 0.10 * paintkit.step(0.075, 0.012, cheek_line)))[..., None]
    head *= (1 - 0.10 * behind * paintkit.step(0.085, 0.012, cheek_line))[..., None]
    head = paintkit.mix(head, (112, 98, 114), 0.30 * (cheek_line < 0.0105))
    # membrane under the gill cover: a few soft folds
    membrane = paintkit.step(0.82, 0.86, t) * paintkit.step(0.72, 0.84, d) * paintkit.step(0.99, 0.95, t)
    head *= (1 - 0.08 * membrane * ((t * 24) % 1 < 0.35))[..., None]
    # dusky shade along the gill cover, then its pale fleshy edge
    edge = GILL_RING - ring
    head *= (1 - 0.16 * paintkit.step(0.34, 0.20, edge) * (edge > 0.13) * (k > 2.2) * (k < 6.6))[..., None]
    head = paintkit.mix(head, (232, 220, 222), 0.45 * (edge < 0.13) * (k > 2.4) * (k < 6.6))
    # the eye sits in a dark ring
    head = paintkit.mix(head, (82, 74, 92), 0.55 * (socket < 1.17))
    head *= (1 - 0.13 * (socket >= 1.17) * paintkit.step(1.60, 1.17, socket))[..., None]

    # Pale upper lip, the cleft of the mouth, nostrils.
    cleft = mouth(d)
    lip = (d < 0.56) & (d > 0.08) & (y > cleft) & (y < cleft + 0.062) & (k < 4.05)
    head = paintkit.mix(head, (214, 200, 206), 0.62 * lip)
    head = paintkit.mix(head, (112, 96, 108), 0.50 * (d < 0.56) * (d > 0.12) * (np.abs(y - cleft - 0.068) < 0.008))
    head = paintkit.mix(head, (62, 44, 50), 0.85 * (d < 0.60) * (d > 0.15) * (y > cleft - np.where(d > MOUTH_CORNER, 0.008, 0.03)) * (y < cleft + 0.012) * (k < 4.3))
    for at in ((0.355, 1.015), (0.430, 1.035)):
        head = paintkit.mix(head, (40, 34, 44), 0.85 * (np.maximum(np.abs(d - at[0]), np.abs(y - at[1])) < 0.0145))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = paintkit.ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(222, 210, 214), (238, 228, 230), (240, 232, 233), (248, 242, 247), (250, 246, 251)])
    colour = paintkit.mix(colour, (176, 160, 170), 0.5 * paintkit.step(0.26, JAW_TIP, d) * paintkit.step(3.0, 1.6, k))
    colour *= (1 + 0.05 * (paintkit.noise(d * 10, k * 5, 6) - 0.5))[..., None]
    return paintkit.mix(colour, (128, 104, 112), 0.6 * (k < 1.10))


def paint_eye(attrs):
    """Silver iris, dusky above, with a thin golden ring round the large dark pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, -0.2, 0.35, 0.8], [(226, 226, 236), (216, 214, 226), (170, 164, 180), (104, 98, 118)])
    colour = paintkit.mix(colour, (128, 120, 138), 0.45 * paintkit.step(0.72, 0.90, radius))
    pupil = np.hypot(a / (1.0 + 0.10 * (a < 0)), b) / EYE["radius"]
    colour = paintkit.mix(colour, (240, 208, 140), 0.85 * (pupil < 0.605))
    colour = np.where((pupil < 0.525)[..., None], (14, 15, 26), colour)
    colour = np.where((radius > 0.90)[..., None], (54, 49, 62), colour)
    colour = np.where((np.maximum(np.abs(a + 0.045), np.abs(b - 0.045)) < 0.0165)[..., None], (248, 250, 252), colour)
    return colour, radius <= 1.0


RAY = 0.0068  # half the thickness of a ray, in units


def fin_shape(m):
    return m.inside & (m.along <= 1) & (m.along >= -0.15)


def paint_dark_fin(m, seed, tip=0.0, edge=0.0):
    """Dorsal, tail and pectoral fins: smoky grey with a violet-blue tint, darker rays, darkest at the base."""
    colour = paintkit.ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(104, 98, 118), (126, 122, 148), (112, 110, 140), (94, 92, 120)])
    colour *= (1 + 0.10 * (paintkit.noise(m.position * 34, m.along * 5, seed) - 0.5))[..., None]
    colour *= (1 - 0.24 * paintkit.step(0.14, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, (78, 74, 98), 0.45 * (m.ray < RAY))
    colour = paintkit.mix(colour, (196, 200, 216), edge * (m.along > 0.94))
    return paintkit.mix(colour, (190, 196, 214), tip * paintkit.step(0.82, 1.0, m.along) * paintkit.step(0.34, 0.20, m.position)), fin_shape(m)


def paint_pale_fin(m, seed):
    """Anal and pelvic fins: pale blue-grey, white along the edge."""
    colour = paintkit.ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(226, 220, 230), (190, 192, 214), (164, 170, 200), (176, 182, 208)])
    colour *= (1 + 0.07 * (paintkit.noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.12 * paintkit.step(0.10, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, (140, 144, 176), 0.45 * (m.ray < RAY))
    white = (m.along > 0.90) | (m.position < 0.03)
    return paintkit.mix(colour, (246, 248, 252), 0.85 * white), fin_shape(m)


FIN_PAINTERS = {"dorsal_1": lambda m: paint_dark_fin(m, 7, tip=0.7), "dorsal_2": lambda m: paint_dark_fin(m, 8, edge=0.35), "dorsal_3": lambda m: paint_dark_fin(m, 9, edge=0.35),
                "anal_1": lambda m: paint_pale_fin(m, 10), "anal_2": lambda m: paint_pale_fin(m, 11), "caudal": lambda m: paint_dark_fin(m, 12, edge=0.25),
                "pectoral": lambda m: paint_dark_fin(m, 13), "pelvic": lambda m: paint_pale_fin(m, 14)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (96, 58, 64)), ("gills", (92, 66, 74))):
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
    lean = lambda clip, amount, cycles, lag: [clip.rotate(bone, lambda phase, a=a, l=l: (0, 0, a * animkit.sine(phase, cycles, l)))
                                              for bone, a, l in (("dorsal_fin_1", amount * 0.6, lag), ("dorsal_fin_2", amount, lag + 50), ("dorsal_fin_3", amount, lag + 110),
                                                                 ("anal_fin", -amount, lag + 50), ("anal_fin_2", -amount, lag + 110))]

    # Hovering near the bottom: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.2, 105), ("caudal_fin", 4.5, 155)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    lean(idle, 2.5, 1, 60)
    idle.track("root", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: 1.6 calm beats a second. The wave runs through the rear two thirds; the median fins give
    # way to the water a little after the body under them.
    swim = animkit.Clip(0.625, 12)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.5, 50), ("tail", 10.0, 110), ("caudal_fin", 12.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 2.5 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 3))
    lean(swim, 3.5, 1, 90)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, first dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 10.5, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 14, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 12, sign * 8))
    dart.hold("dorsal_fin_1", "scale", (1, 0.28, 1))
    for bone in ("dorsal_fin_2", "dorsal_fin_3", "anal_fin", "anal_fin_2"):
        dart.hold(bone, "scale", (1, 0.82, 1))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.45 + 0.42 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 10 * max(0.0, curl(phase))), 0))
    flop.hold("dorsal_fin_1", "scale", (1, 0.5, 1))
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
