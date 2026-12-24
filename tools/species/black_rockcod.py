"""Black rockcod (Notothenia coriiceps): model, texture and animations.

    python tools/species/black_rockcod.py            writes the three asset files
    python tools/species/black_rockcod.py --layout   writes a texture that shows the layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the upper lip to
the edge of the tail fin. Lengths below are `d`, units behind that lip; heights are `y` above the
entity's origin, with the belly at 0.2. Proportions follow Richardson's plate of the type, checked
against photographs of living and landed adults: head 26 % of the total length, greatest depth and
greatest width 23 % each, tail stalk 8 %. First dorsal fin from 27 to 35 %, second from 37 to 81 %, anal fin from 47
to 81 %. Four to six spines, 35 to 38 soft rays in the second dorsal and 26 to 30 in the anal fin. The sexes look alike.
"""
import argparse
import copy

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "black_rockcod"
WIDTH, HEIGHT = 512, 256
DENSITY = 64        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 80
LENGTH = 7.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.35, 1.700, 0.215, 0.780),
    (1.72, 1.780, 0.205, 0.790),
    (2.10, 1.820, 0.200, 0.785),
    (2.45, 1.822, 0.210, 0.750),
    (2.85, 1.765, 0.265, 0.670),
    (3.25, 1.670, 0.335, 0.570),
    (4.05, 1.495, 0.440, 0.410),
    (4.85, 1.365, 0.525, 0.275),
    (5.60, 1.270, 0.625, 0.180),
    (6.00, 1.240, 0.672, 0.140),
    (6.30, 1.250, 0.662, 0.105),
    (7.20, 1.250, 0.662, 0.105),
])
JOINTS = (3.25, 4.85, 6.30)         # body | rear | tail | caudal fin
AXIS = 0.956                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. Round behind the head, taller than wide further back.
BODY_SHAPE = [(0.37, 0.028), (0.71, 0.130), (0.94, 0.315), (1.00, 0.540), (0.87, 0.775), (0.50, 0.945)]
TAIL_SHAPE = [(0.40, 0.035), (0.75, 0.155), (0.95, 0.330), (1.00, 0.520), (0.86, 0.740), (0.50, 0.920)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the point after it is the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the blunt snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides. On rings 0 to 2 the upper jaw has a crease (4), a thick rolled lip (5) and the lip's lower
# edge (6). Between points 2 and 3 lies the slope that carries the eye.
HEAD = [
    [(0.255, 0.000, 1.215), (0.165, 0.000, 1.140), (0.100, 0.000, 1.050), (0.062, 0.000, 0.950), (0.066, 0.000, 0.893),
     (0.000, 0.000, 0.850), (0.022, 0.000, 0.755), (0.150, 0.000, 0.780)],
    [(0.320, 0.000, 1.265), (0.300, 0.170, 1.245), (0.250, 0.300, 1.155), (0.185, 0.372, 0.980), (0.178, 0.385, 0.888),
     (0.130, 0.420, 0.825), (0.150, 0.395, 0.722), (0.280, 0.000, 0.745)],
    [(0.490, 0.000, 1.368), (0.480, 0.215, 1.348), (0.440, 0.390, 1.250), (0.415, 0.560, 0.925), (0.410, 0.590, 0.785),
     (0.385, 0.630, 0.715), (0.400, 0.600, 0.610), (0.450, 0.000, 0.655)],
    # behind the corner of the mouth and the eye: the last points are the throat
    [(0.880, 0.000, 1.555), (0.880, 0.250, 1.530), (0.865, 0.480, 1.410), (0.850, 0.685, 0.990), (0.780, 0.720, 0.780),
     (0.690, 0.685, 0.560), (0.630, 0.480, 0.390), (0.610, 0.000, 0.335)],
    # edge of the preopercle, then the crease behind it
    [(1.240, 0.000, 1.688), (1.240, 0.275, 1.658), (1.225, 0.545, 1.515), (1.225, 0.765, 1.120), (1.280, 0.815, 0.820),
     (1.180, 0.750, 0.480), (1.020, 0.490, 0.285), (0.890, 0.000, 0.250)],
    [(1.300, 0.000, 1.702), (1.300, 0.278, 1.672), (1.285, 0.548, 1.528), (1.285, 0.755, 1.130), (1.345, 0.785, 0.820),
     (1.240, 0.720, 0.475), (1.065, 0.475, 0.280), (0.930, 0.000, 0.245)],
    # rear edge of the broad gill cover, drawn out to a blunt flap high on the side
    [(1.710, 0.000, 1.788), (1.710, 0.290, 1.752), (1.745, 0.570, 1.590), (1.900, 0.775, 1.235), (1.865, 0.800, 0.900),
     (1.680, 0.735, 0.500), (1.450, 0.470, 0.275), (1.290, 0.000, 0.220)],
]
STEP = (0.0, 0.0, 0.010, 0.050, 0.060, 0.055, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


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
    end[:, 2] += (0.05, 0.08, 0.13, 0.17, 0.18, 0.17, 0.13, 0.05)
    return [
        *head,
        shoulder,
        section([2.30, 2.30, 2.32, 2.36, 2.36, 2.24, 2.08, 2.00], BODY_SHAPE),
        section([2.78, 2.78, 2.78, 2.80, 2.80, 2.76, 2.70, 2.66], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.05, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(5.60, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH = 3       # the first ring behind the mouth
PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 10, 12, 14
EYE = dict(d=0.625, y=1.165, radius=0.165)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (442, 2), "pectoral": (411, 95), "dorsal_1": (354, 128), "dorsal_2": (2, 176), "anal": (232, 212),
          "pelvic": (250, 172), "jaw": (440, 182), "eye": (330, 168), "mouth": (366, 172), "gills": (376, 172)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES, SOFT_RAYS, ANAL_RAYS = 5, 37, 28
SOFT_BASES = np.linspace(2.68, 5.82, SOFT_RAYS)
ANAL_BASES = np.linspace(3.40, 5.82, ANAL_RAYS)


def nearest(bases, d):
    return int(np.abs(bases - d).argmin())


# The long fins are cut where the body bends, at a ray whose middle stands over the joint: so neither its foot nor its tip leaves the next part far. For every part: its bone, the bone that carries it and its first ray.
DORSAL_PARTS = [("dorsal_fin_2_front", "body", 0), ("dorsal_fin_2", "rear", nearest(SOFT_BASES, JOINTS[0] - 0.17)), ("dorsal_fin_2_end", "tail", nearest(SOFT_BASES, JOINTS[1] - 0.17))]
ANAL_PARTS = [("anal_fin", "rear", 0), ("anal_fin_end", "tail", nearest(ANAL_BASES, JOINTS[1] - 0.14))]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.linspace(1.96, 2.44, SPINES)
    lengths, angles = [0.300, 0.375, 0.380, 0.330, 0.240], np.radians([20, 27, 35, 44, 54])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # The second dorsal rises quickly to its highest rays and then sinks slowly; the anal fin is a little lower.
    count = np.arange(SOFT_RAYS)
    lengths = np.interp(count, [0, 1, 3, 6, 14, 26, 33, 36], [0.340, 0.440, 0.530, 0.560, 0.530, 0.450, 0.380, 0.300])
    angles = np.radians(np.interp(count, [0, 6, 24, 36], [28, 38, 48, 58]))
    dorsal_2 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(SOFT_BASES, lengths, angles)]
    count = np.arange(ANAL_RAYS)
    lengths = np.interp(count, [0, 1, 3, 7, 17, 24, 27], [0.200, 0.280, 0.370, 0.420, 0.390, 0.330, 0.260])
    angles = np.radians(np.interp(count, [0, 6, 20, 27], [36, 42, 48, 60]))
    anal = [((b, float(bot(b))), (b + l * np.sin(a), float(bot(b)) - l * np.cos(a))) for b, l, a in zip(ANAL_BASES, lengths, angles)]

    # Tail fin: straight to slightly rounded, with blunt corners.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.010, 0.200), (LENGTH - 0.040, 0.380), (LENGTH - 0.105, 0.520), (LENGTH - 0.200, 0.575), (LENGTH - 0.330, 0.545)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((6.34, AXIS + 0.265 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a huge round fan on a high fleshy base; the pelvic is thick, its middle rays the longest.
    tips = along_contour([(0.700, 0.560), (0.930, 0.610), (1.150, 0.540), (1.310, 0.360), (1.385, 0.120), (1.370, -0.130), (1.260, -0.370), (1.060, -0.550), (0.800, -0.620), (0.560, -0.560)], 19)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.235, -0.235, 19), tips)]
    tips = [(0.680, 0.200), (0.900, 0.190), (1.010, 0.080), (0.980, -0.090), (0.820, -0.240), (0.590, -0.300)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.105, -0.105, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 3, 4]),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, DORSAL_PARTS[1][2], 17, DORSAL_PARTS[2][2], 32, 36], embed=0.10),
        "anal": Fin(anal[::-1], sorted(ANAL_RAYS - 1 - i for i in (0, 2, 6, 11, ANAL_PARTS[1][2], 24, 27)), embed=0.09),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15, 18], embed=0.10),
        "pelvic": Fin(pelvic, [0, 1, 2, 3, 4, 5], embed=0.10),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.750, 0.920, z(2.12)])
PECTORAL_ALONG = unit([0.50, -0.12, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.12]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.430, 0.300, z(1.62)])
PELVIC_ALONG = unit([0.52, -0.30, 0.76])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.22, -0.62]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the thick lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.160, 0.000, 0.690), (0.055, 0.000, 0.768), (0.012, 0.000, 0.690), (0.055, 0.000, 0.595), (0.140, 0.000, 0.530)],
    [(0.270, 0.000, 0.650), (0.170, 0.392, 0.736), (0.142, 0.415, 0.640), (0.200, 0.325, 0.535), (0.260, 0.000, 0.460)],
    [(0.470, 0.000, 0.570), (0.420, 0.592, 0.625), (0.400, 0.622, 0.540), (0.440, 0.500, 0.425), (0.470, 0.000, 0.382)],
    [(0.740, 0.000, 0.450), (0.690, 0.672, 0.572), (0.685, 0.678, 0.510), (0.705, 0.515, 0.364), (0.695, 0.000, 0.298)],
]
JAW_PIVOT = np.array([0.0, 0.560, z(0.660)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal.
    It also takes over the heights of ring 1, or the slanting snout would fold over itself on the texture."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k] = loft.flat[1][k] - (np.hypot(dx, dz) * loft.density, 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.95, 0))
    body = model.bone("body", "root", (0, 0.95, z(2.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, float(top(1.96)), z(1.96)))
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
    dome = [[eye_point(EYE["radius"] * r, a, h) for a in angles] for r, h in ((EYE_RIM, -0.015), (0.88, 0.048), (0.56, 0.080))]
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
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.019)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

INK, SLATE = (45, 42, 43), (76, 71, 66)         # the dark marbling and its lighter clouds
STONE, SAND = (140, 134, 118), (176, 166, 138)  # what shows between it on back and flank
GOLD, BELLY = (196, 164, 86), (204, 188, 138)
SHADE = (26, 24, 27)
SCALE = (5.0, 4.0)              # texels


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def line(d, y, points, half, soft=0.018):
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


def marbling(d, arc):
    """0..1: how strongly a place is covered by the dark clouds, which run together in crooked bands."""
    u = d + 0.40 * (noise(d * 1.7, arc * 2.2, 41) - 0.5)
    w = arc + 0.40 * (noise(d * 1.7, arc * 2.2, 42) - 0.5)
    return 0.52 * noise(u * 3.3, w * 3.6, 43) + 0.48 * noise(u * 7.0, w * 7.5, 44)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    v = np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)
    scales = Scales(mask)
    sd, sv, sa, single = scales.per_scale(d), scales.per_scale(v), scales.per_scale(arc), scales.single

    # Between the clouds: grey on the back, sandy on the flank, yellowish below.
    colour = ramp(np.clip(sv + 0.12 * (noise(sd * 3, sa * 3, 1) - 0.5), 0, 1), [0.0, 0.15, 0.45, 0.70, 0.88, 1.0],
                  [(108, 102, 91), (126, 119, 104), (150, 142, 122), (168, 157, 126), (190, 174, 124), BELLY])
    colour *= (1 + 0.24 * (single - 0.5))[..., None]
    # The clouds close over the back and break up towards the belly; whole scales fray their edges.
    limit = np.interp(sv, [0.0, 0.18, 0.45, 0.68, 0.86, 1.0], [0.31, 0.39, 0.48, 0.56, 0.68, 0.86])
    field = marbling(sd, sa)
    cover = step(limit - 0.075, limit + 0.085, field + 0.20 * (single - 0.5))
    tone = mix(np.broadcast_to(np.array(SLATE, float), colour.shape), INK, 0.35 + 0.65 * step(0.02, 0.20, field - limit))
    colour = mix(colour, tone, 0.90 * cover)
    # Golden specks: single scales, thickest behind the head and along the upper flank.
    where = np.interp(sd, [1.9, 2.4, 3.2, 5.0, 6.2], [0.42, 0.30, 0.16, 0.16, 0.20]) * step(0.02, 0.18, sv) * step(0.98, 0.75, sv) * step(0.42, 0.66, noise(sd * 2.6, sa * 3.4, 24))
    lot = paintkit.cell_random(scales.column, scales.row, 23)
    speck = np.hypot(scales.cx - 0.42, (scales.cy - 0.45) * 0.9) < 0.30 + 0.25 * single
    colour = mix(colour, GOLD, (0.38 + 0.30 * single) * (lot < where) * speck)

    # Every scale has a darker rim and a light middle; on the belly they fade.
    strength = step(1.0, 0.86, v)
    colour *= (1 + strength * (0.03 - 0.12 * scales.rim))[..., None]
    colour += (cover * step(0.40, 0.10, np.hypot(scales.cx - 0.40, scales.cy - 0.45)) * 12)[..., None]
    # Two lateral lines: the upper one runs along the back to the end of the dorsal fin, the short lower one along the tail stalk.
    upper = np.interp(d, [1.9, 2.4, 3.2, 4.4, 5.6], [0.250, 0.205, 0.175, 0.185, 0.230])
    dashes = scales.cx < 0.72
    depth = top(d) - bot(d)
    colour = mix(colour, (164, 156, 132), 0.52 * step(0.017, 0.008, np.abs(v - upper) * depth) * dashes * (d > 1.95) * (d < 5.55))
    colour = mix(colour, (164, 156, 132), 0.42 * step(0.017, 0.008, np.abs(v - 0.50) * depth) * dashes * (d > 5.05) * (d < 6.25))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.8, 2.0, 3.0, 4.0, 4.6, 5.3, 6.0, 7.0], [0.92, 0.96, 1.00, 1.04, 1.06, 1.05, 1.03, 1.02, 1.0])[..., None]
    # A dark line where fins stand on the body.
    colour *= (1 - 0.22 * (arc < 0.025) * (d > 1.93) * (d < 5.85))[..., None]
    colour *= (1 - 0.16 * ((girth - arc) < 0.025) * (d > 3.35) * (d < 5.85))[..., None]
    # The fleshy, scaly base of the pectoral fin with its golden patch, and the shadow under the gill cover.
    behind = ring - (GILL_RING + 1)
    root = np.hypot((d - 2.13) / 0.15, (y - 0.92) / 0.31)
    colour = mix(colour, mix(np.broadcast_to(np.array((92, 84, 70), float), colour.shape), GOLD, 0.75 * step(0.86, 1.08, y + 0.2 * (single - 0.5))), 0.72 * step(1.0, 0.75, root))
    colour = mix(colour, SHADE, 0.45 * step(0.28, 0.05, np.abs(root - 1.12)) * (d > 2.05))
    colour = mix(colour, SHADE, 0.60 * step(0.30, 0.03, behind) * step(1.4, 2.6, k) * step(6.9, 6.0, k))
    # the flesh of the tail runs out on the fin
    colour = mix(colour, (70, 65, 56), 0.75 * step(6.12, 6.44, d + 0.10 * (single - 0.5)))

    head = paint_head(x, y, d, k, ring, arc, scales)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(x, y, d, k, ring, arc, scales):
    """Dark and naked: a pale net between dark clouds on cheek and gill cover, a plain dark crown, a yellowish throat."""
    high = np.interp(d, [0.0, 0.30, 0.50, 0.88, 1.25, 1.75], [0.95, 1.22, 1.37, 1.56, 1.69, 1.79])
    low = np.interp(d, [0.0, 0.45, 0.65, 0.90, 1.45], [0.74, 0.60, 0.33, 0.25, 0.21])
    fall = np.clip((high - y) / (high - low), 0, 1)
    head = ramp(np.clip(fall + 0.06 * (noise(d * 4, y * 4, 11) - 0.5), 0, 1), [0.0, 0.16, 0.36, 0.60, 0.78, 0.90, 1.0],
                [(94, 88, 81), (106, 100, 89), (128, 121, 104), (142, 133, 108), (160, 148, 112), (188, 172, 122), BELLY])
    # The clouds are smaller than on the body. What stays open between them forms the net.
    ox, oy = d + 0.16 * (noise(d * 4, arc * 4, 31) - 0.5), arc + 0.16 * (noise(d * 4, arc * 4, 32) - 0.5)
    field = 0.66 * noise(ox * 6.4, oy * 6.4, 33) + 0.34 * noise(ox * 13, oy * 13, 34)
    limit = np.interp(fall, [0.0, 0.15, 0.35, 0.65, 0.82, 0.95], [0.22, 0.30, 0.42, 0.48, 0.60, 0.92])
    cover = step(limit - 0.05, limit + 0.08, field)
    tone = mix(np.broadcast_to(np.array(SLATE, float), head.shape), INK, 0.30 + 0.60 * step(0.02, 0.22, field - limit))
    head = mix(head, tone, 0.84 * cover)
    # a dark streak from the eye down and back over the cheek, a golden glint below it
    streak = line(d, y, [(0.80, 1.09), (1.02, 1.00), (1.24, 0.95)], 0.070, 0.070)
    head = mix(head, INK, 0.50 * streak)
    for (gd, gy), (rx, ry), power in (((0.86, 0.760), (0.17, 0.09), 0.50), ((1.62, 1.060), (0.17, 0.13), 0.52)):
        glint = np.hypot((d - gd) / rx, (y - gy) / ry) + 0.55 * (noise(d * 9, y * 9, 35) - 0.5)
        head = mix(head, GOLD, power * step(1.05, 0.55, glint) * (k > 1.5))
    # the nape already has scales
    scaly = step(1.05, 1.45, d) * step(2.6, 1.8, k)
    head *= (1 + scaly * (0.02 - 0.12 * scales.rim + 0.12 * (scales.single - 0.5)))[..., None]
    head = mix(head, GOLD, 0.45 * scaly * (scales.single > 0.94) * (scales.rim < 0.6))
    head *= (1 + 0.10 * (noise(d * 6, y * 6 + x * 3, 12) - 0.5))[..., None]

    # Relief: the preopercle has a pale rim and a dark crease behind it; the gill cover ends in a pale yellowish skin.
    behind = ring - PREOPERCLE
    side = step(1.9, 2.6, k) * step(6.7, 6.0, k)
    head *= (1 + 0.07 * side * (behind < 0) * step(0.55, 0.10, np.hypot(d - 1.02, y - 0.80)))[..., None]
    head = mix(head, (176, 164, 126), 0.42 * side * (behind < 0) * step(-0.17, -0.05, behind))
    head = mix(head, SHADE, 0.58 * side * (behind >= 0) * step(1.35, 0.50, behind))
    head = mix(head, (200, 180, 108), 0.58 * step(GILL_RING - 0.13, GILL_RING - 0.06, ring) * step(2.4, 3.0, k) * step(6.8, 6.0, k))
    # folds of the gill membrane under the throat
    for fold_at in (0.35, 0.62):
        head *= (1 - 0.12 * step(4.9, 5.5, k) * (behind > 1) * step(0.08, 0.02, np.abs(ring - GILL_RING + fold_at)))[..., None]
    # pores of the canal that runs from the eye over the gill cover and along the cheek
    for at in ((0.93, 1.270), (1.05, 1.300), (1.17, 1.330), (0.52, 0.900), (0.68, 0.860), (0.86, 0.850)):
        away = np.hypot(d - at[0], y - at[1])
        head = mix(head, SHADE, 0.70 * (away < 0.013) * (k > 1.5))

    # The eye sits in a folded socket. Nostril before it, pale rimmed.
    socket = np.hypot(d - EYE["d"], (y - EYE["y"]) * 1.06) / EYE["radius"]
    head = mix(head, SHADE, 0.55 * step(1.50, 1.18, socket) * (k > 1.5))
    away = np.hypot(d - 0.330, y - 1.065)
    head = mix(head, (168, 152, 112), 0.50 * step(0.050, 0.030, away) * (x > 0.12))
    head = mix(head, SHADE, 0.90 * (away < 0.018) * (x > 0.12))

    # The upper jaw: a dark crease, then the thick grey lip, which runs on as the maxilla to behind the corner of the mouth.
    jaw = ring < MOUTH
    lip = jaw * (k > 4) * (k <= LIP + 0.01)
    head = mix(head, ramp(k, [4.0, 4.35, 4.9, 5.4, 5.8, 6.0], [(48, 45, 44), (84, 80, 74), (116, 110, 98), (104, 98, 86), (72, 66, 58), (34, 30, 30)]), 0.94 * lip * step(MOUTH, MOUTH - 0.35, ring))
    head = mix(head, SHADE, 0.55 * jaw * step(0.28, 0.08, np.abs(k - 4.0)) * step(2.95, 2.2, ring))
    plate = line(d, y, [(0.43, 0.710), (0.56, 0.650), (0.68, 0.575)], 0.060, 0.012) * (ring >= MOUTH - 0.75) * (k > 3.6)
    head = mix(head, (112, 105, 90), 0.85 * plate)
    head = mix(head, SHADE, 0.55 * line(d, y, [(0.44, 0.795), (0.60, 0.735), (0.755, 0.630), (0.760, 0.555), (0.70, 0.510)], 0.009, 0.020) * (ring > MOUTH - 0.9) * (k > 3.4))
    return head


def paint_jaw(attrs):
    """Thick grey lip, dark where the mouth closes, a fold under it, yellowish chin with grey clouds."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.15, 1.5, 1.92, 2.15, 2.5, 3.2, 4.0], [(30, 27, 28), (92, 87, 77), (124, 117, 101), (108, 101, 86), (78, 72, 60), (148, 135, 96), (194, 174, 112), BELLY])
    clouds = step(0.52, 0.70, noise(d * 6, k * 2 + x * 4, 22)) * step(2.0, 2.4, k) * step(3.9, 3.0, k)
    colour = mix(colour, SLATE, 0.50 * clouds)
    colour *= (1 + 0.10 * (noise(d * 7, k * 3 + x * 4, 21) - 0.5))[..., None]
    return colour


def paint_eye(attrs):
    """A dark blue pupil inside a thin golden ring; the iris itself is dusky bronze, with an amber rim of skin."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, -0.2, 0.3, 0.8], [(150, 122, 72), (122, 98, 66), (92, 76, 60), (70, 60, 54)])
    pupil = np.hypot(np.where(a < 0, a * 0.88, a), b)  # drawn out a little towards the snout
    colour = np.where((pupil < 0.60)[..., None], (206, 172, 96), colour)
    colour = np.where((pupil < 0.48)[..., None], (14, 15, 26), colour)
    colour = mix(colour, (34, 46, 84), 0.6 * (pupil < 0.47) * step(0.05, -0.40, b))
    skin = ramp(b, [-0.9, 0.0, 0.9], [(142, 126, 88), (108, 98, 78), (74, 69, 63)])
    colour = np.where((radius > 0.88)[..., None], skin, colour)
    colour = mix(colour, (52, 46, 42), 0.75 * step(0.10, 0.03, np.abs(radius - 0.84)))
    colour = np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.22)) < 0.085)[..., None], (232, 238, 244), colour)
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
    """Five short spines in a nearly black membrane, which is cut in between their tips."""
    colour = ramp(m.along, [0.0, 0.35, 0.70, 1.0], [(72, 67, 60), (52, 49, 48), (36, 34, 37), (30, 28, 32)])
    thick = np.interp(m.along, [0.0, 1.0], [0.018, 0.011])
    spines = (m.ray < thick) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.5, 1.0], [(128, 119, 96), (100, 94, 80), (78, 73, 66)]), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.98, 0.90, 0.80, 0.88])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_long(m, p, q, fin, seed, base, middle, edge, ray, tip, notch):
    """The long fins: dusky membrane between pale rays, crossed slantwise by dark bands, with a golden hem."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [base, mix(np.array(base, float), middle, 0.7), middle, edge])
    number = m.position * (m.count - 1)
    wave = np.sin(2 * np.pi * (number / 6.0 + 0.50 * m.along + 0.25 * (noise(number * 0.4, m.along * 2, seed + 1) - 0.5)))
    bands = step(-0.10, 0.65, wave) * step(0.0, 0.12, m.along)
    colour = mix(colour, ray, 0.78 * (m.ray < 0.0125))
    colour = mix(colour, INK, 0.60 * bands)
    colour *= (1 + 0.12 * (noise(number * 0.8, m.along * 4, seed) - 0.5) - 0.18 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, tip, 0.72 * step(0.86, 0.94, m.along))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_fan(m, p, q, fin, seed, stops, ray, strength, notch, branch=0.55, thickness=0.0135):
    """A rounded fin: dark membrane, pale rays that split in two."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], stops)
    twig = (np.abs(m.across - 0.5) * m.gap > 0.5 * m.gap - 0.026) & (m.along > branch)
    colour = mix(colour, ray, np.maximum(strength * (m.ray < np.minimum(thickness, 0.34 * m.gap)), 0.55 * strength * twig))
    colour *= (1 + 0.12 * (noise(m.position * 12, m.along * 4, seed) - 0.5) - 0.18 * step(0.10, 0.0, m.along))[..., None]
    colour = mix(colour, GOLD, 0.40 * (edge_of(p, q, fin) < 0.020))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def rows(colour, m, count, wobble, tint, strength, start=0.30):
    """Rows of marks on the rays, across the fin. Every ray sets them a little differently."""
    number = np.rint(m.position * (m.count - 1))
    wave = np.sin(2 * np.pi * (m.along * count + 0.12 * np.sin(m.position * wobble) + 0.22 * paintkit.cell_random(number, 0, 6)))
    return mix(colour, tint, strength * step(0.25, 0.75, wave) * step(start, start + 0.15, m.along) * (m.along < 0.95) * (m.ray < 0.020))


def paint_pectoral(m, p, q, fin):
    colour, alpha = paint_fan(m, p, q, fin, 71, [(92, 82, 62), (70, 65, 56), (58, 55, 52), (60, 56, 51)], (146, 134, 98), 0.70, 0.05)
    return rows(colour, m, 4.5, 14, (206, 186, 112), 0.58), alpha


def paint_pelvic(m, p, q, fin):
    """Thick, the outer rays pale: the fish stands on them."""
    colour, alpha = paint_fan(m, p, q, fin, 90, [(128, 115, 84), (92, 85, 68), (70, 66, 58), (60, 56, 51)], (152, 139, 102), 0.62, 0.06, thickness=0.018)
    return mix(colour, (170, 153, 108), 0.35 * step(0.30, 0.10, m.position) * step(1.0, 0.8, m.along)), alpha


def paint_caudal(m, p, q, fin):
    colour, alpha = paint_fan(m, p, q, fin, 87, [(84, 77, 64), (74, 69, 60), (66, 62, 56), (62, 58, 52)], (150, 138, 102), 0.72, 0.03)
    return rows(colour, m, 4.0, 9, INK, 0.50, start=0.15), alpha


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_long(m, p, q, fin, 81, (84, 78, 67), (96, 91, 80), (92, 86, 72), (150, 140, 108), (190, 168, 98), 0.12),
    "anal": lambda m, p, q, fin: paint_long(m, p, q, fin, 84, (112, 100, 72), (92, 86, 72), (84, 78, 66), (150, 138, 102), (196, 172, 98), 0.14),
    "caudal": paint_caudal,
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
    for name, plain in (("mouth", (146, 96, 82)), ("gills", (70, 42, 42))):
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

    # Lying on the bottom, propped on the pelvic fins, the tail resting. Only the breath moves the jaw,
    # the broad pectorals stir and the tail drifts a trace to one side.
    idle = animkit.Clip(3.0, 36)
    idle.rotate("body", lambda phase: (-5.0 + 0.3 * sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.0, 0))
    for bone, still, sway, lag in (("rear", 2.5, 0.3, 0), ("tail", 3.5, 0.6, 50), ("caudal_fin", 3.5, 1.2, 100)):
        idle.rotate(bone, lambda phase, s=still, a=sway, l=lag: (1.2, s + a * sine(phase, 1, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (2 * sine(phase, 1, l + 80), s * (-2 + 5 * sine(phase, 1, l)), s * (-4 + 3 * sine(phase, 1, l + 80))))
        idle.hold(f"pelvic_{side}", "rotation", (4, sign * -8, 0))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.hold("dorsal_fin_1", "scale", (1, 0.85, 1))
    fold(idle, DORSAL_PARTS, SOFT_BASES, top, 0.80)
    fold(idle, ANAL_PARTS, ANAL_BASES, bot, 0.70)
    clips["idle"] = idle

    # Cruising: both pectorals row together, a quick stroke back and a feathered way forward, while the tail
    # follows with a gentle wave, somewhat more than once a second.
    swim = animkit.Clip(1.6, 32)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.0, 55), ("tail", 6.5, 110), ("caudal_fin", 9.0, 170)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (9 * sine(phase, 2, 90), s * (-4 + 21 * sine(phase, 2)), s * (4 + 12 * sine(phase, 2, 90))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (-10, s * (14 + 2 * sine(phase, 2, 60)), 0))
    swim.track("root", "position", lambda phase: (0, 0.10 + 0.03 * sine(phase, 2, 200), 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.70, 1))
    fold(swim, DORSAL_PARTS, SOFT_BASES, top, 0.88)
    clips["swim"] = swim

    # Fleeing: five and a half beats a second, the fins on the back laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.18, 12)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 12.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 30, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.75, 0.66, 1))
        dart.hold(f"pelvic_{side}", "rotation", (-14, sign * 24, 0))
    dart.hold("root", "position", (0, 0.10, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.38, 1))
    fold(dart, DORSAL_PARTS, SOFT_BASES, top, 0.55)
    fold(dart, ANAL_PARTS, ANAL_BASES, bot, 0.70)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.5, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.14 + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -15), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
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
