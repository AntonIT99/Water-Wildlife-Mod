"""Emerald rockcod (Trematomus bernacchii): model, texture and animations.

    python tools/species/emerald_rockcod.py            writes the three asset files
    python tools/species/emerald_rockcod.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions lie between an exact plate of the species
and a photograph of a living fish, which agree but for the length of the head: head 30 % of the total
length, greatest depth 24 %, greatest width 21 %, tail stalk 6 %. First dorsal fin from 30 to 37 %, second from 38 to 82 %, anal
fin from 46 to 85 %. Males and females look alike.
"""
import argparse
import copy

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "emerald_rockcod"
WIDTH, HEIGHT = 512, 256
DENSITY = 106       # texels per unit: a texel is about 0.6 mm of fish
EYE_DENSITY = 120
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.90, 1.115, 0.212, 0.385),
    (1.20, 1.145, 0.203, 0.395),
    (1.50, 1.138, 0.200, 0.378),
    (1.80, 1.082, 0.226, 0.328),
    (2.10, 1.000, 0.282, 0.268),
    (2.45, 0.900, 0.356, 0.204),
    (2.85, 0.800, 0.428, 0.142),
    (3.20, 0.742, 0.482, 0.098),
    (3.45, 0.732, 0.500, 0.074),
    (3.62, 0.738, 0.494, 0.056),
    (4.00, 0.738, 0.494, 0.056),
])
JOINTS = (1.95, 2.80, 3.62)         # body | rear | tail | caudal fin
AXIS = 0.616                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.030), (0.76, 0.140), (0.96, 0.325), (1.00, 0.540), (0.86, 0.760), (0.50, 0.940)]
TAIL_SHAPE = [(0.44, 0.045), (0.78, 0.165), (0.96, 0.335), (1.00, 0.520), (0.86, 0.730), (0.54, 0.912)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the point after it is the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides. On rings 0 to 2 the upper jaw has a crease (4), a thick rolled lip (5) and the lip's lower
# edge (6). Between points 2 and 3 lies the flat that carries the eye, which looks a little upwards.
HEAD = [
    [(0.180, 0.000, 0.832), (0.145, 0.000, 0.806), (0.115, 0.000, 0.776), (0.095, 0.000, 0.748), (0.098, 0.000, 0.726),
     (0.028, 0.000, 0.694), (0.042, 0.000, 0.630), (0.120, 0.000, 0.655)],
    [(0.235, 0.000, 0.885), (0.225, 0.072, 0.877), (0.205, 0.120, 0.848), (0.185, 0.146, 0.786), (0.182, 0.160, 0.712),
     (0.120, 0.194, 0.672), (0.138, 0.182, 0.598), (0.200, 0.000, 0.630)],
    [(0.330, 0.000, 0.962), (0.330, 0.098, 0.958), (0.322, 0.164, 0.930), (0.306, 0.226, 0.730), (0.304, 0.250, 0.652),
     (0.272, 0.286, 0.606), (0.284, 0.268, 0.528), (0.300, 0.000, 0.575)],
    # behind the corner of the mouth and the eye: the last points are the throat
    [(0.680, 0.000, 1.060), (0.680, 0.124, 1.050), (0.675, 0.224, 0.998), (0.655, 0.350, 0.706), (0.580, 0.376, 0.590),
     (0.480, 0.360, 0.470), (0.426, 0.256, 0.372), (0.410, 0.000, 0.346)],
    # edge of the preopercle, then the crease behind it
    [(0.870, 0.000, 1.106), (0.870, 0.136, 1.090), (0.862, 0.268, 1.004), (0.862, 0.402, 0.760), (0.895, 0.428, 0.580),
     (0.830, 0.396, 0.400), (0.720, 0.268, 0.268), (0.620, 0.000, 0.254)],
    [(0.905, 0.000, 1.112), (0.905, 0.138, 1.096), (0.897, 0.272, 1.008), (0.897, 0.396, 0.764), (0.932, 0.408, 0.580),
     (0.864, 0.376, 0.398), (0.748, 0.258, 0.264), (0.645, 0.000, 0.250)],
    # rear edge of the broad, rounded gill cover
    [(1.160, 0.000, 1.142), (1.160, 0.146, 1.120), (1.170, 0.294, 1.012), (1.224, 0.408, 0.808), (1.232, 0.424, 0.600),
     (1.130, 0.390, 0.390), (0.990, 0.258, 0.246), (0.890, 0.000, 0.212)],
]
STEP = (0.0, 0.0, 0.006, 0.034, 0.042, 0.038, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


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
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.03, 0.05, 0.09, 0.115, 0.12, 0.11, 0.07, 0.03)
    return [
        *head,
        shoulder,
        section([1.52, 1.52, 1.52, 1.56, 1.58, 1.52, 1.42, 1.36], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.38, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.24, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH = 3       # the first ring behind the mouth
PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 9, 11, 13
EYE = dict(d=0.485, y=0.862, radius=0.150)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (428, 2), "pectoral": (418, 76), "dorsal_1": (440, 156), "dorsal_2": (2, 172), "anal": (224, 208),
          "pelvic": (290, 158), "jaw": (430, 189.5), "eye": (232, 160), "mouth": (502, 158), "gills": (502, 168)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES, SOFT_RAYS, ANAL_RAYS = 5, 36, 33
SOFT_BASES = np.linspace(1.53, 3.28, SOFT_RAYS)
ANAL_BASES = np.linspace(1.85, 3.40, ANAL_RAYS)


def nearest(bases, d):
    return int(np.abs(bases - d).argmin())


# The long fins are cut where the body bends. For every part: its bone, the bone that carries it and its first ray.
DORSAL_PARTS = [("dorsal_fin_2_front", "body", 0), ("dorsal_fin_2", "rear", nearest(SOFT_BASES, JOINTS[0])), ("dorsal_fin_2_end", "tail", nearest(SOFT_BASES, JOINTS[1]))]
ANAL_PARTS = [("anal_fin", "rear", 0), ("anal_fin_end", "tail", nearest(ANAL_BASES, JOINTS[1]))]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.linspace(1.215, 1.455, SPINES)
    lengths, angles = [0.205, 0.240, 0.235, 0.200, 0.140], np.radians([18, 28, 38, 48, 58])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # Two long fins of nearly even height; only the first rays are shorter.
    count = np.arange(SOFT_RAYS)
    lengths = np.interp(count, [0, 1, 3, 6, 14, 26, 33, 35], [0.215, 0.255, 0.285, 0.298, 0.290, 0.262, 0.225, 0.180])
    angles = np.radians(np.interp(count, [0, 6, 24, 35], [34, 44, 52, 62]))
    dorsal_2 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(SOFT_BASES, lengths, angles)]
    count = np.arange(ANAL_RAYS)
    lengths = np.interp(count, [0, 1, 3, 8, 22, 30, 32], [0.090, 0.130, 0.168, 0.190, 0.186, 0.165, 0.135])
    angles = np.radians(np.interp(count, [0, 6, 24, 32], [40, 46, 52, 66]))
    anal = [((b, float(bot(b))), (b + l * np.sin(a), float(bot(b)) - l * np.cos(a))) for b, l, a in zip(ANAL_BASES, lengths, angles)]

    # Tail fin: a rounded fan.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.004, 0.090), (LENGTH - 0.020, 0.175), (LENGTH - 0.055, 0.245), (LENGTH - 0.108, 0.285), (LENGTH - 0.172, 0.276)], 8)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.645, AXIS + 0.112 * s), t) for s, t in zip(np.linspace(-1, 1, 15), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a large round fan on a high fleshy base; the pelvic is thick and long, its outer rays the longest.
    tips = along_contour([(0.400, 0.300), (0.545, 0.322), (0.665, 0.255), (0.735, 0.130), (0.750, -0.010), (0.715, -0.150), (0.625, -0.270), (0.495, -0.330), (0.340, -0.310)], 18)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.125, -0.125, 18), tips)]
    tips = [(0.420, 0.150), (0.560, 0.135), (0.640, 0.050), (0.625, -0.070), (0.520, -0.175), (0.370, -0.215)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.062, -0.062, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 4]),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, DORSAL_PARTS[1][2], 17, DORSAL_PARTS[2][2], 31, 35], embed=0.07),
        "anal": Fin(anal[::-1], sorted(ANAL_RAYS - 1 - i for i in (0, 2, 6, 13, ANAL_PARTS[1][2], 29, 32)), embed=0.06),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], embed=0.08),
        "pectoral": Fin(pectoral, [0, 3, 6, 10, 14, 17], embed=0.07),
        "pelvic": Fin(pelvic, [0, 1, 2, 4, 5], embed=0.07),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.378, 0.560, z(1.265)])
PECTORAL_ALONG = unit([0.60, -0.10, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0.16]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.185, 0.262, z(1.02)])
PELVIC_ALONG = unit([0.44, -0.30, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.50, -0.42, -0.62]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the thick lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.080, 0.000, 0.590), (0.022, 0.000, 0.640), (0.000, 0.000, 0.590), (0.030, 0.000, 0.528), (0.080, 0.000, 0.484)],
    [(0.170, 0.000, 0.555), (0.108, 0.176, 0.612), (0.084, 0.190, 0.546), (0.128, 0.142, 0.462), (0.165, 0.000, 0.426)],
    [(0.300, 0.000, 0.500), (0.284, 0.262, 0.548), (0.268, 0.282, 0.476), (0.290, 0.226, 0.392), (0.310, 0.000, 0.360)],
    [(0.500, 0.000, 0.420), (0.470, 0.345, 0.476), (0.464, 0.352, 0.440), (0.462, 0.272, 0.352), (0.450, 0.000, 0.328)],
]
JAW_PIVOT = np.array([0.0, 0.450, z(0.450)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.60, 0))
    body = model.bone("body", "root", (0, 0.60, z(1.3)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.215), z(1.215)))
    for name, parent, first in DORSAL_PARTS:
        model.bone(name, parent, (0, float(top(SOFT_BASES[first])), z(SOFT_BASES[first])))
    for name, parent, first in ANAL_PARTS:
        model.bone(name, parent, (0, float(bot(ANAL_BASES[first])), z(ANAL_BASES[first])))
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 0 < k < POINTS - 1:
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
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(0 if index == FIRST_REAR else 1, POINTS - 2)):  # the back opens only at the widest joint
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)  # without the floor, which is plain
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            height = float(np.mean([(ring[1][2] + ring[4][2]) / 2 for ring in JAW[i:i + 2]]))
            inside = (0, height, float(np.mean([p[2] for p in points])) + (0.10 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: bulging eight-sided domes on the flat under the edge of the skull, looking where that face looks.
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
    dome = [[eye_point(EYE["radius"] * r, a, h) for a in angles] for r, h in ((EYE_RIM, -0.012), (0.88, 0.044), (0.56, 0.072))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in zip(dome, dome[1:]) for j in range(8)]
        faces += [[dome[-1][j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, bones, last in (("dorsal_2", DORSAL_PARTS, None), ("anal", ANAL_PARTS, ANAL_RAYS - 1)):
        fin = parts[name]
        for column, quad in zip(fin.columns, fin.quads()):
            first = column if last is None else last - fin.columns[fin.columns.index(column) + 1]  # the first ray of this strip, counted from the front
            bone = [b for b, _, start in bones if start <= first][-1]
            model.mesh(bone).add([(0.0, q, z(p)) for p, q in quad], [fin.pixel(pq, DENSITY, LAYOUT[name]) for pq in quad], outward=(-1, 0, 0),
                                 island=name, attrs=[tuple(pq) for pq in quad])
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    # From afar the roll of the upper lip runs straight on into the lower lip: without its lower jaw the fish would have none.
    simple = copy.copy(loft)
    simple.rings, simple.flat = [ring.copy() for ring in loft.rings], [flat.copy() for flat in loft.flat]
    for i in range(MOUTH):
        simple.rings[i][LIP] = chin.rings[i][2]
        simple.flat[i][LIP] = 0.5 * (loft.flat[i][LIP - 1] + loft.flat[i][LIP])
    model.add_far(simple, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.014)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

PALE, WHITE = (234, 221, 211), (250, 244, 236)
GROUND = (186, 154, 146)        # brownish pink
DARK, DEEP = (112, 72, 76), (78, 50, 60)
CHEEK, CREAM = (184, 142, 132), (238, 226, 206)
SHADE = (92, 60, 62)
SCALE = (5.0, 4.0)              # texels: large, clearly visible scales

# The dark blotches of the flank: middle (d, share of the depth below the back), half length, half height and strength.
# Three rows, set like the fields of a chessboard.
BLOTCHES = [
    (1.34, 0.06, 0.14, 0.18, 0.85), (1.52, 0.16, 0.14, 0.13, 0.75), (1.93, 0.07, 0.11, 0.13, 0.85), (2.08, 0.17, 0.09, 0.12, 0.75), (2.46, 0.10, 0.12, 0.17, 1.00),
    (2.96, 0.12, 0.11, 0.17, 0.90), (3.10, 0.26, 0.09, 0.14, 0.85), (3.36, 0.16, 0.05, 0.12, 0.55),
    (1.46, 0.44, 0.07, 0.12, 0.50), (1.76, 0.38, 0.12, 0.14, 1.00), (1.86, 0.52, 0.09, 0.12, 0.95), (2.17, 0.46, 0.08, 0.14, 0.95), (2.53, 0.38, 0.13, 0.16, 1.00),
    (2.59, 0.56, 0.10, 0.12, 1.00), (2.96, 0.54, 0.10, 0.16, 1.00), (3.25, 0.60, 0.07, 0.15, 0.85),
    (1.58, 0.68, 0.07, 0.09, 0.50), (2.12, 0.74, 0.11, 0.14, 0.95), (2.28, 0.82, 0.07, 0.09, 0.70), (2.73, 0.79, 0.10, 0.13, 0.95), (3.08, 0.84, 0.06, 0.09, 0.75),
]


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def line(d, y, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


class Scales:
    """Overlapping scales in rows shifted by half a scale. `per_scale` gives a whole scale the value at its middle."""

    def __init__(self, mask):
        self.mask = mask
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
        self.row = np.floor(ys / SCALE[1])
        along = xs / SCALE[0] + 0.5 * (self.row % 2)
        self.column = np.floor(along)
        self.cx, self.cy = along - self.column, ys / SCALE[1] - self.row
        self.single = paintkit.cell_random(self.column, self.row, 5)
        self.rim = step(0.40, 0.74, np.hypot(self.cx - 0.28, (self.cy - 0.42) * 0.95))
        self.by = np.clip((self.row + 0.5) * SCALE[1], 0, HEIGHT - 1).astype(int)
        self.bx = np.clip((self.column + 0.5 - 0.5 * (self.row % 2)) * SCALE[0], 0, WIDTH - 1).astype(int)

    def per_scale(self, values):
        return np.where(self.mask[self.by, self.bx], values[self.by, self.bx], values)


def blotches(d, v):
    """How strongly a place on the flank is darkened."""
    d, v = d + 0.15 * (noise(d * 8, v * 7, 41) - 0.5), v + 0.24 * (noise(d * 8, v * 7, 42) - 0.5)
    best = np.zeros(d.shape)
    for at, height, long, high, strength in BLOTCHES:
        away = (np.abs((d - at) / long) ** 2.6 + np.abs((v - height) / high) ** 2.6) ** (1 / 2.6)
        best = np.maximum(best, strength * step(1.45, 0.70, away))
    return best


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    v = np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)
    scales = Scales(mask)
    sd, sv, single = scales.per_scale(d), scales.per_scale(v), scales.single

    # Ground: brownish pink on the back, whitish on the lower flank and belly.
    colour = ramp(np.clip(sv + 0.10 * (noise(sd * 5, sv * 5, 1) - 0.5), 0, 1), [0.0, 0.12, 0.35, 0.60, 0.80, 1.0],
                  [(160, 122, 116), (174, 136, 128), GROUND, (212, 186, 176), (238, 224, 214), WHITE])
    # Whitish patches of whole scales between the blotches, larger the lower they lie.
    dark = blotches(sd, sv) * step(1.0, 0.90, v)
    light = 0.55 * noise(sd * 7.5, sv * 5.5, 3) + 0.45 * noise(sd * 14, sv * 10, 4) + 0.42 * (single - 0.5) + 0.30 * np.interp(sv, [0, 0.35, 0.6, 1], [-0.35, 0.12, 0.75, 1.0]) - 0.8 * dark
    colour = mix(colour, ramp(sv, [0.2, 0.8], [PALE, WHITE]), 0.92 * step(0.42, 0.60, light) * step(1.24, 1.40, d))
    # The blotches: each scale in them is a little different, their edges fray by whole scales.
    loose = 0.36 * step(0.40, 0.70, noise(sd * 9, sv * 8, 9)) * np.interp(sv, [0.0, 0.3, 0.7, 0.9], [1.0, 0.8, 0.5, 0.0])  # faint mottling between them
    cover = step(0.26, 0.62, np.maximum(dark, loose) + 0.42 * (single - 0.5)) * np.clip(0.30 + 0.70 * dark, 0, 1)
    tone = mix(np.broadcast_to(np.array(DARK, float), colour.shape), DEEP, 0.55 * step(0.35, 0.8, noise(sd * 8, sv * 6, 7)) + 0.25 * step(0.3, 0.0, v))
    colour = mix(colour, tone, 0.88 * cover)
    # a very dark bar right behind the gill cover
    bar = step(0.105, 0.045, np.abs(sd - 1.295 + 0.05 * sv)) * step(0.10, 0.22, sv) * step(0.72, 0.55, sv)
    colour = mix(colour, DEEP, 0.80 * bar * step(0.10, 0.35, single + 0.5 * bar))
    # a reddish blotch on the root of the tail, a pale ring before it
    colour = mix(colour, WHITE, 0.55 * step(0.10, 0.05, np.abs(sd - 3.455)) * step(0.05, 0.25, sv))
    colour = mix(colour, (148, 92, 90), 0.72 * step(0.085, 0.045, np.abs(sd - 3.60)) * step(0.0, 0.10, v) * step(1.0, 0.88, v) * (0.6 + 0.4 * single))
    colour = mix(colour, (142, 112, 106), 0.85 * step(3.655, 3.70, d))

    # The pale band over the nape.
    band = nape(sd, scales.per_scale(y), single)
    colour = mix(colour, mix(np.broadcast_to(np.array(WHITE, float), colour.shape), (208, 190, 178), single), 0.88 * band)

    # Every scale has a darker rim and a light middle; on the belly they fade.
    strength = step(1.0, 0.86, v)
    colour *= (1 + strength * (0.035 - (0.085 + 0.045 * cover) * scales.rim + 0.07 * (single - 0.5)))[..., None]
    colour += (cover * step(0.40, 0.10, np.hypot(scales.cx - 0.40, scales.cy - 0.45)) * 13)[..., None]
    # lateral line: a pale thread high on the flank, which ends before the tail stalk
    line_at = np.interp(d, [1.2, 1.6, 2.1, 2.6, 3.0], [0.215, 0.225, 0.255, 0.300, 0.350])
    colour = mix(colour, (238, 222, 212), 0.42 * step(0.011, 0.004, np.abs(v - line_at) * (top(d) - bot(d))) * (scales.cx < 0.75) * (d > 1.30) * (d < 2.98))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.8, 2.0, 3.0, 4.0, 4.6, 5.3, 6.0, 7.0], [0.90, 0.95, 1.00, 1.03, 1.04, 1.03, 1.02, 1.02, 1.0])[..., None]
    # A dark line where fins stand on the body.
    colour *= (1 - 0.20 * (arc < 0.014) * (d > 1.21) * (d < 3.28))[..., None]
    colour *= (1 - 0.08 * ((girth - arc) < 0.014) * (d > 1.85) * (d < 3.40))[..., None]
    # The fleshy, scaly base of the pectoral fin, and the shadow under the gill cover.
    behind = ring - (GILL_RING + 1)
    root = np.hypot((d - 1.285) / 0.085, (y - 0.560) / 0.165)
    colour = mix(colour, (214, 184, 170), 0.80 * step(1.0, 0.75, root))
    colour = mix(colour, SHADE, 0.40 * step(0.28, 0.05, np.abs(root - 1.12)) * (d > 1.24))
    colour = mix(colour, SHADE, 0.55 * step(0.24, 0.03, behind) * step(1.4, 2.6, k) * step(6.9, 6.0, k))

    head = paint_head(x, y, d, k, ring, arc, scales, band)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def nape(d, y, single):
    """The whitish saddle between head and first dorsal fin, which narrows down the shoulder."""
    front = np.interp(y, [0.72, 0.86, 1.00, 1.14], [1.15, 1.07, 1.01, 0.98])
    rear = np.interp(y, [0.72, 0.86, 1.00, 1.14], [1.17, 1.20, 1.225, 1.215])
    inside = np.minimum(d - front, rear - d) + 0.09 * (single - 0.5) + 0.11 * (noise(d * 9, y * 9, 30) - 0.5)
    return step(-0.012, 0.030, inside) * step(0.72, 0.80, y + 0.08 * (single - 0.5)) * np.where(single < 0.13, 0.35, 1.0)


def paint_head(x, y, d, k, ring, arc, scales, band):
    """Pinkish brown with fine dark freckles and pale specks; darker on the crown, cream on lips, chin and throat."""
    single = scales.single
    high = np.interp(d, [0.10, 0.33, 0.68, 0.90, 1.20], [0.80, 0.96, 1.06, 1.11, 1.145])
    low = np.interp(d, [0.0, 0.45, 0.70, 1.00], [0.56, 0.35, 0.25, 0.205])
    fall = np.clip((high - y) / (high - low), 0, 1)
    head = ramp(np.clip(fall + 0.05 * (noise(d * 7, y * 7, 11) - 0.5), 0, 1), [0.0, 0.10, 0.28, 0.50, 0.70, 0.84, 1.0],
                [(142, 104, 98), (152, 112, 104), (174, 132, 122), CHEEK, (196, 156, 144), (226, 202, 184), CREAM])
    # crown and nape in front of the pale band are dark, the snout is paler and smooth
    crown = step(0.30, 0.10, fall + 0.10 * (noise(d * 8, arc * 8, 14) - 0.5)) * step(0.36, 0.56, d) * step(1.10, 0.98, d)
    head = mix(head, (108, 70, 74), 0.66 * crown)
    head = mix(head, (92, 58, 66), 0.40 * crown * step(0.52, 0.66, noise(scales.per_scale(d) * 14, scales.per_scale(arc) * 14, 18)))
    streak = line(d, y, [(0.66, 0.97), (0.80, 0.93), (0.95, 0.90)], 0.050, 0.035)
    head = mix(head, (120, 72, 78), 0.55 * streak * step(0.3, 0.5, noise(d * 13, y * 13, 15)))
    head = mix(head, (188, 148, 134), 0.55 * step(0.36, 0.22, d))
    # clouds, and small scales on cheek and gill cover
    head *= (1 + 0.15 * (noise(d * 9, y * 9, 12) - 0.5))[..., None]
    scaly = step(0.52, 0.66, d) * step(0.95, 0.80, fall)
    head *= (1 + scaly * (0.03 - 0.085 * scales.rim + 0.10 * (single - 0.5)))[..., None]
    # the upper gill cover is speckled with whitish scales, darker ones between
    cover = step(PREOPERCLE + 0.9, PREOPERCLE + 1.1, ring)
    sd, sy = scales.per_scale(d), scales.per_scale(y)
    mottled = noise(sd * 9, sy * 9, 16) + 0.5 * (single - 0.5)
    head = mix(head, PALE, 0.72 * cover * step(0.50, 0.66, mottled) * step(0.32, 0.42, sy))
    head = mix(head, (122, 82, 86), 0.62 * cover * step(0.42, 0.26, mottled) * step(0.36, 0.46, sy))
    head = mix(head, mix(np.broadcast_to(np.array(WHITE, float), head.shape), (208, 190, 178), single) * (1 - 0.12 * scales.rim[..., None]), 0.88 * band)
    # freckles and pale specks on the cheek, a cloudy cream patch low on it
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    fine = paintkit.cell_random(xs // 2, ys // 2, 17)
    cheek = step(0.30, 0.42, d) * step(PREOPERCLE + 0.02, PREOPERCLE - 0.08, ring) * step(0.08, 0.2, fall) * step(0.84, 0.72, fall)
    head = mix(head, (116, 70, 74), 0.55 * cheek * (fine > 0.86))
    head = mix(head, (232, 206, 192), 0.55 * cheek * (fine < 0.11))
    head = mix(head, (132, 80, 84), 0.45 * step(0.075, 0.035, np.hypot(d - 0.66, (y - 0.615) * 1.2) + 0.03 * (single - 0.5)))
    head = mix(head, CREAM, 0.65 * step(0.075, 0.040, np.hypot((d - 0.665) * 1.1, y - 0.445) + 0.05 * (single - 0.5)))

    # Relief: the preopercle has a pale rim and a dark crease behind it; the gill cover ends in a pale skin.
    behind = ring - PREOPERCLE
    side = step(1.9, 2.6, k) * step(6.7, 6.0, k)
    head *= (1 + 0.06 * side * (behind < 0) * step(0.30, 0.05, np.hypot(d - 0.72, y - 0.58)))[..., None]
    head = mix(head, (232, 210, 196), 0.42 * side * (behind < 0) * step(-0.18, -0.06, behind))
    head = mix(head, SHADE, 0.46 * side * (behind >= 0) * step(1.25, 0.45, behind))
    head = mix(head, (236, 216, 204), 0.50 * step(GILL_RING - 0.13, GILL_RING - 0.06, ring) * step(2.4, 3.0, k) * step(6.8, 6.0, k))
    # folds of the gill membrane under the throat
    head *= (1 - 0.12 * step(5.2, 5.8, k) * (behind > 1) * step(0.10, 0.03, np.abs(ring - GILL_RING + 0.42)))[..., None]
    # the canal with its pores that runs from the eye over the gill cover
    for at in ((0.70, 0.905), (0.81, 0.890), (0.93, 0.878), (1.05, 0.868), (0.62, 0.660), (0.52, 0.640), (0.42, 0.655)):
        away = np.hypot(d - at[0], y - at[1])
        head = mix(head, (66, 38, 46), 0.70 * (away < 0.0095) * (k > 1.5))
        head = mix(head, (222, 192, 180), 0.35 * (away >= 0.0095) * (away < 0.021) * (k > 1.5))

    # The eye sits in a folded socket. Nostril and pores before it.
    socket = np.hypot(d - EYE["d"], (y - EYE["y"]) * 1.06) / EYE["radius"]
    head = mix(head, (108, 74, 72), 0.50 * step(1.42, 1.18, socket) * (k > 1.5))
    for at, size in (((0.270, 0.838), 0.0130), ((0.180, 0.770), 0.0095)):
        away = np.hypot(d - at[0], y - at[1])
        head = mix(head, (214, 180, 166), 0.55 * (away < size + 0.012) * (x > 0.06))
        head = mix(head, (56, 34, 38), 0.90 * (away < size) * (x > 0.06))

    # The upper jaw: a dark crease, then the thick pale lip, which runs on as the maxilla to behind the corner of the mouth.
    jaw = ring < MOUTH
    lip = jaw * (k > 4) * (k <= LIP + 0.01)
    head = mix(head, ramp(k, [4.0, 4.35, 4.9, 5.4, 5.8, 6.0], [(148, 108, 98), (200, 164, 146), (226, 196, 174), (218, 186, 164), (176, 134, 120), (112, 72, 68)]), 0.92 * lip * step(MOUTH, MOUTH - 0.35, ring))
    head = mix(head, SHADE, 0.55 * jaw * step(0.28, 0.08, np.abs(k - 4.0)) * step(2.95, 2.2, ring))
    plate = line(d, y, [(0.29, 0.585), (0.38, 0.540), (0.455, 0.480)], 0.044, 0.008) * (ring >= MOUTH - 0.75) * (k > 3.6)
    head = mix(head, (222, 192, 172), 0.85 * plate)
    head = mix(head, SHADE, 0.50 * line(d, y, [(0.30, 0.648), (0.40, 0.600), (0.505, 0.515), (0.505, 0.455), (0.46, 0.420)], 0.006, 0.012) * (ring > MOUTH - 0.9) * (k > 3.4))
    return head


def paint_jaw(attrs):
    """Thick cream lip, dark where the mouth closes, a fold under it, cream chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.15, 1.5, 1.92, 2.15, 2.5, 3.2, 4.0], [(116, 74, 68), (206, 172, 152), (232, 208, 184), (226, 200, 176), (188, 156, 140), (222, 202, 180), (234, 220, 200), CREAM])
    colour *= (1 + 0.08 * (noise(d * 12, k * 3 + x * 6, 21) - 0.5))[..., None]
    return mix(colour, (178, 146, 134), 0.35 * step(0.16, 0.02, d) * step(3.4, 2.2, k))


def paint_eye(attrs):
    """Copper iris with a silver-gold edge round the dark pupil, inside a ring of clear skin."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    angle = np.arctan2(b, a)
    colour = ramp(b, [-0.8, -0.2, 0.3, 0.8], [(222, 178, 140), (212, 158, 122), (190, 134, 106), (150, 106, 94)])
    colour *= (1 + 0.08 * np.sin(angle * 9))[..., None]
    pupil = np.hypot(np.where(a < 0, a * 0.86, a), b)  # drawn out a little towards the snout
    colour = np.where((pupil < 0.585)[..., None], (242, 218, 182), colour)
    colour = np.where((pupil < 0.46)[..., None], (14, 14, 26), colour)
    colour = mix(colour, (34, 42, 78), 0.6 * (pupil < 0.45) * step(0.05, -0.40, b))
    skin = ramp(b, [-0.9, 0.0, 0.9], [(204, 168, 152), (178, 138, 128), (138, 102, 100)])
    colour = np.where((radius > 0.86)[..., None], skin, colour)
    colour = np.where((np.abs(radius - 0.85) < 0.035)[..., None], (118, 80, 76), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.20)) < 0.075)[..., None], (238, 242, 246), colour)
    return colour, radius <= 1.05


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
    """Five thin spines; the upper part of the membrane is black, the lower one pale and clear."""
    colour = ramp(m.along, [0.0, 0.30, 0.46, 0.60, 1.0], [(158, 126, 118), (176, 148, 140), (120, 94, 94), (40, 30, 38), (28, 22, 30)])
    thick = np.interp(m.along, [0.0, 1.0], [0.0105, 0.0060])
    spines = (m.ray < thick) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.45, 0.7, 1.0], [(206, 180, 168), (186, 160, 152), (92, 74, 78), (70, 56, 62)]), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.98, 0.92, 0.84, 0.90])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_long(m, p, q, fin, seed, base, middle, edge, ray, tip, notch):
    """The long fins: dusky, clear membrane with a darker ray every five texels and pale tips. Faint paler
    bars cross them slantwise."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [base, mix(np.array(base, float), middle, 0.7), middle, edge])
    number = m.position * (m.count - 1)
    bars = np.sin(2 * np.pi * (number / 7.0 + 0.55 * m.along))
    colour = mix(colour, (214, 196, 184), 0.24 * step(0.35, 0.8, bars) * step(0.1, 0.3, m.along))
    colour *= (1 + 0.12 * (noise(number * 0.8, m.along * 4, seed) - 0.5) - 0.16 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, ray, 0.62 * (m.ray < 0.0088))
    colour = mix(colour, tip, 0.75 * (m.along > 0.90) * (m.ray < 0.013))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_fan(m, p, q, fin, seed, stops, ray, strength, notch, branch=0.5, thickness=0.0085):
    """A rounded fin: dusky, with darker rays that split in two."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], stops)
    colour *= (1 + 0.12 * (noise(m.position * 20, m.along * 4, seed) - 0.5) - 0.14 * step(0.10, 0.0, m.along))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0055) & (m.along > branch)
    colour = mix(colour, ray, np.maximum(strength * (m.ray < thickness), 0.6 * strength * twig))
    colour = mix(colour, (216, 200, 190), 0.55 * (edge_of(p, q, fin) < 0.012))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_pectoral(m, p, q, fin):
    """Wavy rows of paler marks run across the rays."""
    colour, alpha = paint_fan(m, p, q, fin, 71, [(214, 186, 172), (202, 176, 164), (190, 166, 158), (168, 148, 144)], (130, 98, 96), 0.62, 0.045)
    rows = np.sin(2 * np.pi * (m.along * 4.5 + 0.10 * np.sin(m.position * 14)))
    return mix(colour, (222, 200, 186), 0.34 * step(0.45, 0.85, rows) * (m.along > 0.25) * (m.ray > 0.0085)), alpha


def paint_pelvic(m, p, q, fin):
    """Thick and whitish at the base and along the outer rays, dusky between the hind ones."""
    colour, alpha = paint_fan(m, p, q, fin, 90, [(206, 188, 172), (182, 160, 146), (150, 128, 120), (124, 104, 102)], (100, 74, 72), 0.50, 0.05, thickness=0.010)
    return mix(colour, (204, 186, 170), 0.50 * step(0.30, 0.12, m.position) * step(1.0, 0.8, m.along)), alpha


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_long(m, p, q, fin, 81, (178, 148, 140), (182, 162, 156), (164, 146, 144), (118, 90, 90), (228, 216, 208), 0.10),
    "anal": lambda m, p, q, fin: paint_long(m, p, q, fin, 84, (226, 208, 196), (200, 182, 174), (178, 160, 156), (134, 106, 104), (232, 220, 212), 0.12),
    "caudal": lambda m, p, q, fin: paint_fan(m, p, q, fin, 87, [(166, 130, 122), (178, 154, 148), (166, 146, 144), (142, 122, 124)], (108, 80, 82), 0.68, 0.03, thickness=0.0095),
    "pectoral": paint_pectoral,
    "pelvic": paint_pelvic,
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 88, 80)), ("gills", (98, 56, 58))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 3)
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

def fold(clip, parts, bases, outline, share):
    """Lowers a long fin to a share of its height. Its foot follows the slope of the body, so each part is also
    turned a little, which keeps the foot on the body and the parts together."""
    ends = [*(first for _, _, first in parts[1:]), len(bases) - 1]
    for (name, _, first), last in zip(parts, ends):
        slope = float((outline(bases[last]) - outline(bases[first])) / (bases[last] - bases[first]))
        clip.hold(name, "scale", (1, share, 1))
        clip.hold(name, "rotation", (np.degrees(np.arctan(slope) - np.arctan(slope * share)), 0, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Sitting on the bottom, the head raised on the pelvic fins, the tail on the ground. Only the breath
    # moves the jaw, the broad pectorals fan slightly and the tail drifts a trace to one side.
    idle = animkit.Clip(3.0, 36)
    idle.rotate("body", lambda phase: (-9.0 + 0.35 * sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.060, 0))
    for bone, still, sway, lag in (("rear", 2.0, 0.3, 0), ("tail", 3.0, 0.6, 50), ("caudal_fin", 3.0, 1.2, 100)):
        idle.rotate(bone, lambda phase, s=still, a=sway, l=lag: (2.0, s + a * sine(phase, 1, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l + 80), s * (2 + 7 * sine(phase, 2, l)), s * (-4 + 4 * sine(phase, 2, l + 80))))
        idle.hold(f"pelvic_{side}", "rotation", (-6, sign * -8, 0))
    idle.rotate("jaw", lambda phase: (3.2 * max(0.0, sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.hold("dorsal_fin_1", "scale", (1, 0.85, 1))
    fold(idle, ANAL_PARTS, ANAL_BASES, bot, 0.60)
    clips["idle"] = idle

    # Cruising: both pectorals row together, a quick stroke back and a feathered way forward, one and a half
    # times a second; the tail only follows with a gentle wave.
    swim = animkit.Clip(1.333, 32)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 3.2, 55), ("tail", 5.5, 110), ("caudal_fin", 8.0, 170)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (10 * sine(phase, 2, 90), s * (-10 + 24 * sine(phase, 2)), s * (4 + 14 * sine(phase, 2, 90))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12, s * (16 + 2 * sine(phase, 2, 60)), 0))
    swim.track("root", "position", lambda phase: (0, 0.10 + 0.02 * sine(phase, 2, 200), 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.70, 1))
    fold(swim, DORSAL_PARTS, SOFT_BASES, top, 0.88)
    clips["swim"] = swim

    # Fleeing: five beats a second, the fins on the back laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.2, 12)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 12.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (6, sign * 29, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.70, 0.72, 1))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 24, 0))
    dart.hold("root", "position", (0, 0.10, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.38, 1))
    fold(dart, DORSAL_PARTS, SOFT_BASES, top, 0.55)
    fold(dart, ANAL_PARTS, ANAL_BASES, bot, 0.70)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.18 + 0.18 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -15), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 11 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -30, 0))
    flop.hold("pectoral_left", "scale", (0.30, 1, 1))
    flop.hold("pelvic_left", "rotation", (0, -24, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 20 - 16 * max(0.0, curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
