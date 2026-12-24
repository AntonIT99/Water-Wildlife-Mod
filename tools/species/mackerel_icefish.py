"""Mackerel icefish (Champsocephalus gunnari): model, texture and animations.

    python tools/species/mackerel_icefish.py            writes the three asset files
    python tools/species/mackerel_icefish.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the tip of the snout to
the edge of the tail fin. Lengths below are `d`, units behind that tip. Proportions are measured on a plate of a
whole fish from the side and checked on four photographs: head 26 % of the total length, middle of the eye at 13 %,
greatest depth 14.5 %, tail stalk 4 %, first dorsal fin from 25 to 37 %, second from 39 to 81 %, anal fin from 44
to 81 %, tail fin 10 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "mackerel_icefish"
WIDTH, HEIGHT = 512, 256
DENSITY = 84        # texels per unit: a texel is about 0.75 mm of fish
EYE_DENSITY = 100
LENGTH = 5.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.30, 1.062, 0.292, 0.312),
    (1.70, 1.078, 0.272, 0.328),
    (2.05, 1.072, 0.272, 0.322),
    (2.35, 1.060, 0.296, 0.304),
    (3.00, 1.022, 0.374, 0.250),
    (3.70, 0.964, 0.452, 0.186),
    (4.35, 0.904, 0.545, 0.122),
    (4.95, 0.862, 0.644, 0.072),
    (5.40, 0.866, 0.640, 0.050),
])
JOINTS = (2.35, 3.70, 4.95)         # body | rear | tail | caudal fin
AXIS = 0.753                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.030), (0.77, 0.150), (0.97, 0.360), (1.00, 0.600), (0.82, 0.840), (0.44, 0.972)]
TAIL_SHAPE = [(0.42, 0.035), (0.78, 0.160), (0.98, 0.370), (0.98, 0.620), (0.78, 0.850), (0.42, 0.970)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the profile of
# the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.110, 0.000, 0.724), (0.070, 0.000, 0.721), (0.035, 0.000, 0.713), (0.010, 0.000, 0.700), (0.000, 0.000, 0.685),
     (0.012, 0.000, 0.660), (0.060, 0.000, 0.668), (0.100, 0.000, 0.673)],
    # the flat, spoon-shaped snout
    [(0.180, 0.000, 0.738), (0.165, 0.050, 0.738), (0.140, 0.086, 0.724), (0.118, 0.106, 0.702), (0.108, 0.114, 0.676),
     (0.112, 0.106, 0.640), (0.140, 0.050, 0.655), (0.170, 0.000, 0.662)],
    [(0.400, 0.000, 0.800), (0.400, 0.070, 0.810), (0.395, 0.120, 0.784), (0.390, 0.152, 0.708), (0.385, 0.172, 0.642),
     (0.385, 0.166, 0.566), (0.395, 0.080, 0.590), (0.400, 0.000, 0.600)],
    [(0.560, 0.000, 0.905), (0.560, 0.078, 0.925), (0.555, 0.156, 0.905), (0.550, 0.206, 0.690), (0.545, 0.228, 0.595),
     (0.545, 0.220, 0.505), (0.555, 0.110, 0.535), (0.560, 0.000, 0.545)],
    # behind the corner of the mouth and the eye: the last points are the throat
    [(0.930, 0.000, 0.995), (0.930, 0.095, 1.006), (0.925, 0.198, 0.966), (0.915, 0.262, 0.710), (0.900, 0.282, 0.565),
     (0.840, 0.246, 0.410), (0.760, 0.130, 0.340), (0.700, 0.000, 0.330)],
    # edge of the preopercle
    [(1.150, 0.000, 1.038), (1.150, 0.110, 1.038), (1.160, 0.226, 0.980), (1.185, 0.300, 0.770), (1.190, 0.320, 0.575),
     (1.140, 0.276, 0.396), (1.020, 0.148, 0.316), (0.930, 0.000, 0.304)],
    # edge of the gill cover, drawn out into a blunt lobe
    [(1.370, 0.000, 1.066), (1.370, 0.116, 1.058), (1.410, 0.240, 0.990), (1.500, 0.314, 0.785), (1.510, 0.334, 0.585),
     (1.410, 0.290, 0.392), (1.230, 0.156, 0.304), (1.130, 0.000, 0.292)],
]
STEP = (0.0, 0.0, 0.014, 0.036, 0.046, 0.038, 0.016, 0.0)  # how far the gill cover stands out from the shoulder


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


def placed(ring):
    return np.array([(x, y, z(d)) for d, x, y in ring])


def rings():
    head = [placed(ring) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), 0.006 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.05, 0.09, 0.13, 0.16, 0.16, 0.13, 0.09, 0.05)
    return [
        *head,
        shoulder,
        section([1.86, 1.86, 1.88, 1.93, 1.94, 1.88, 1.80, 1.76], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.00, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.35, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 5, 6, 9, 11, 13
EYE = dict(d=0.722, y=0.812, radius=0.146)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (2, 116), "anal": (2, 174), "dorsal_1": (204, 204), "pectoral": (232, 116), "caudal": (332, 116),
          "pelvic": (290, 208), "jaw": (412, 116), "eye": (470, 2), "mouth": (470, 44), "gills": (470, 58)}
PATCH = 6  # side of the plain patch for the gill slit
MOUTH_DEPTH = 24  # texels from the lips to the throat


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 8
SOFT_RAYS = 33
ANAL_RAYS = 26
PECTORAL_RAYS = 19
PELVIC_RAYS = 6


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # A tall sail that leans back and ends in a point high above its last spines.
    bases = np.linspace(1.40, 2.06, SPINES)
    tips = [(1.53, 0.26), (1.65, 0.36), (1.77, 0.42), (1.89, 0.450), (2.01, 0.468), (2.13, 0.476), (2.25, 0.470), (2.17, 0.20)]
    dorsal_1 = [((b, float(top(b))), (d, float(top(b)) + h)) for b, (d, h) in zip(bases, tips)]

    def low_fin(first, last, count, heights, lean, edge, sign):
        bases, share = np.linspace(first, last, count), np.linspace(0, 1, count)
        lengths, angles = np.interp(share, *heights), np.radians(np.interp(share, [0, 1], lean))
        return [((b, float(edge(b))), (b + l * np.sin(a), float(edge(b)) + sign * l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    dorsal_2 = low_fin(2.17, 4.52, SOFT_RAYS, ([0.0, 0.07, 0.20, 0.38, 0.65, 0.87, 1.0], [0.25, 0.42, 0.51, 0.51, 0.43, 0.32, 0.18]), [30, 42], top, 1)
    anal = low_fin(2.46, 4.54, ANAL_RAYS, ([0.0, 0.08, 0.35, 0.7, 1.0], [0.24, 0.30, 0.32, 0.27, 0.16]), [28, 46], bot, -1)

    # Tail fin: a broad fan whose hind edge is cut nearly straight, hollowed a little.
    half = along_contour([(LENGTH - 0.070, 0.0), (LENGTH - 0.055, 0.15), (LENGTH - 0.020, 0.30), (LENGTH, 0.410), (LENGTH - 0.060, 0.425), (LENGTH - 0.180, 0.350)], 7)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((5.00, AXIS + 0.090 * s), t) for s, t in zip(np.linspace(-1, 1, 13), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [14, -36]))
    reach = np.interp(share, [0.0, 0.08, 0.22, 0.42, 0.62, 0.82, 1.0], [0.80, 0.91, 0.95, 0.92, 0.82, 0.66, 0.46])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.165, -0.165, PECTORAL_RAYS), turn, reach)]
    # A broad, dark paddle.
    tips = [(0.60, 0.190), (0.72, 0.140), (0.77, 0.040), (0.74, -0.080), (0.65, -0.190), (0.50, -0.270)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.070, -0.070, PELVIC_RAYS), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 6, 7], embed=0.07, pad=0.018),
        "dorsal_2": Fin(dorsal_2, [0, 3, 9, 15, 21, 28, 32], embed=0.07, pad=0.018),
        "anal": Fin(anal[::-1], [0, 5, 10, 17, 23, 25], embed=0.07, pad=0.014),
        "caudal": Fin(caudal, [0, 1, 2, 4, 6, 8, 10, 11, 12], embed=0.08, pad=0.018),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15, 18], embed=0.07, pad=0.018),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.07, pad=0.018),
    }


# The rays from which on a fin on the midline stands on the tail, whose bend it has to follow.
ON_TAIL = {"dorsal_2": 21, "anal": 10}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)

# The right paired fins: origin, direction of the base, of the middle ray and of the upper rays.
GROUND = 0.010
PECTORAL_ALONG = unit([0.46, -0.10, 0.88])
PELVIC_ALONG = unit([0.46, -0.24, 0.85])
PAIRED = {
    "pectoral": (np.array([0.300, 0.655, z(1.700)]), unit([-0.02, 1.0, -0.14]), PECTORAL_ALONG, unit(np.cross(np.cross(PECTORAL_ALONG, [-0.35, 0.92, 0.10]), PECTORAL_ALONG))),
    "pelvic": (np.array([0.165, 0.335, z(1.500)]), unit([0.45, 0.40, -0.80]), PELVIC_ALONG, unit(np.cross(np.cross(PELVIC_ALONG, [0.46, 0.76, -0.46]), PELVIC_ALONG))),
}

# The lower jaw: a flat trough that opens in one piece. Ring 0 is again the profile on the plane of symmetry.
# Points: middle of the floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.100, 0.000, 0.622), (0.032, 0.000, 0.654), (0.014, 0.000, 0.632), (0.036, 0.000, 0.604), (0.080, 0.000, 0.590)],
    [(0.170, 0.000, 0.602), (0.124, 0.092, 0.645), (0.114, 0.108, 0.614), (0.136, 0.084, 0.578), (0.180, 0.000, 0.558)],
    [(0.400, 0.000, 0.510), (0.390, 0.158, 0.576), (0.385, 0.180, 0.532), (0.390, 0.138, 0.474), (0.400, 0.000, 0.450)],
    [(0.730, 0.000, 0.385), (0.800, 0.250, 0.442), (0.830, 0.262, 0.410), (0.835, 0.210, 0.338), (0.750, 0.000, 0.308)],
]
JAW_PIVOT = np.array([0.0, 0.440, z(0.660)])
GAPE = 24  # degrees the jaw drops at most


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Where that diagonal leaves the
    quad on the texture, foreign texels show, so such a quad starts at its next corner instead."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for face in faces:
        if len(face.uvs) == 4:
            a, b, c, d = face.uvs
            if turn(a, b, c) * turn(a, c, d) < 0 < turn(b, c, d) * turn(b, d, a):
                face.points = face.points[1:] + face.points[:1]
                face.uvs = face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


def add_paired(mesh, name, fin, left):
    """Stands a paired fin on the fish like a fan; where it meets the ground its rays bend outwards along it."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])
    origin, foot, forth, across = PAIRED[name]

    def place(ray, pq):
        base = fin.rays[ray, 0]
        root = origin + base[1] * foot
        way = np.asarray(pq) - base
        reach = np.linalg.norm(way)
        inward = np.dot(way, fin.rays[ray, 1] - base) < 0
        angle = np.arctan2(*(fin.rays[ray, 1] - base)[::-1])
        direction = np.cos(angle) * forth + np.sin(angle) * across
        lowest = (GROUND - root[1]) / np.linalg.norm(fin.outer[ray] - base)
        if direction[1] < lowest:
            direction = unit(direction * (1, 0, 1)) * np.sqrt(1 - lowest ** 2) + np.array([0, lowest, 0])
        return root + direction * reach * (-1 if inward else 1)

    for a, b in zip(fin.columns, fin.columns[1:]):
        corners = [(a, fin.inner[a]), (b, fin.inner[b]), (b, fin.outer[b]), (a, fin.outer[a])]
        mesh.add([place(ray, pq) * flip for ray, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT[name]) for _, pq in corners],
                 outward=np.array([0.6, 0.8, -0.2]) * flip, island=name, attrs=[tuple(pq) for _, pq in corners], mirrored=left)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.68, 0))
    body = model.bone("body", "root", (0, 0.67, z(1.75)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.40), z(1.40)))
    model.bone("dorsal_fin_2", "rear", (0, top(JOINTS[0]), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, bot(2.46), z(2.46)))
    for name in ("pectoral", "pelvic"):
        model.bone(f"{name}_left", "body", PAIRED[name][0] * (-1, 1, 1))
        model.bone(f"{name}_right", "body", PAIRED[name][0])

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    # Unrolled, the tip of the snout folds over itself; pull its corners apart.
    for k, shift in enumerate(SNOUT_APART):
        loft.flat[0][k] += shift
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def gills():
        x, y = LAYOUT["gills"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]


    def inside_mouth(points):
        """The lining of the mouth: pale grey, in shade only deep in the throat."""
        x, y = LAYOUT["mouth"]
        return [(x + 1 + np.clip((p[2] + LENGTH / 2 - 0.02) / 0.75, 0, 1) * (MOUTH_DEPTH - 2), y + 1 + min(abs(p[0]) / 0.26, 1) * 8) for p in points]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.12 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, inside_mouth(points), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if k > 0:
                mesh.add(points, gills(), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1) if index == FIRST_REAR else range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([placed(ring) for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    for k, shift in enumerate(CHIN_APART):
        chin.flat[0][k] += shift
    chin_corner = np.array(LAYOUT["jaw"]) - np.min([flat[1:].min(axis=0) for flat in chin.flat], axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, inside_mouth(points), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][1] + ring[4][1]) / 2 for ring in chin.rings[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.10 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 3)
    lip = np.array([0.196, 0.500, z(0.500)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.176, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        points = [p * (side, 1, 1) for p in (np.array([0.215, 0.430, z(0.655)]), lip, folded)]
        jaw.add(points, inside_mouth(points), outward=(side, 0, 0), island="mouth")

    # Eyes: large, eight-sided and bulging, right under the edge of the skull, looking sideways and a little up.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 3), (3, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    rise = np.cross(back, normal)
    rise = rise if rise[1] > 0 else -rise
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * rise
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.024) for a in angles]
    bulge = [eye_point(EYE["radius"] * 0.96, a, 0.032) for a in angles]
    front = [eye_point(EYE["radius"] * 0.60, a, 0.058) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[a[j], a[(j + 1) % 8], b[(j + 1) % 8], b[j]] for a, b in ((outer, bulge), (bulge, front)) for j in range(8)]
        faces += [[front[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins. The long low ones run on over the joint of the tail, so their hind part belongs to the tail.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        fin, columns = parts[name], parts[name].columns
        if name in ON_TAIL:
            ray = ON_TAIL[name]
            before, after = [c for c in columns if c <= ray], [c for c in columns if c >= ray]
            for part, mesh in ((before, tail if name == "anal" else model.mesh(bone)), (after, model.mesh(bone) if name == "anal" else tail)):
                fin.columns = part
                fin.add_to(mesh, corner=LAYOUT[name], island=name, **midline)
            fin.columns = columns
        else:
            fin.add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name in ("pectoral", "pelvic"):
        for side in ("right", "left"):
            add_paired(model.mesh(f"{name}_{side}"), name, parts[name], side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.02, a, 0.045)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal", "dorsal_2", "anal"), without=("jaw",), tolerance=0.0095)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


# How far the points of the foremost rings are pulled apart on the texture, in texels.
SNOUT_APART = [(-2.0, -7.0), (-1.0, -4.0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
CHIN_APART = [(0, 0), (0, 0), (0, 0), (0, 4.0), (-2.0, 9.0)]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The blood of an icefish carries no haemoglobin, so nothing on it is red: a fresh one is pearly silver and slate grey.

# The pale, slightly translucent ground and the dark bars, from the back to the belly.
GIRTH_STOPS = [0.00, 0.12, 0.24, 0.34, 0.48, 0.62, 0.76, 0.88, 1.00]
PALE = [(74, 83, 91), (84, 93, 101), (118, 128, 135), (190, 199, 204), (226, 232, 235), (232, 237, 239), (236, 240, 240), (243, 245, 243), (247, 248, 245)]
BAND = [(48, 53, 61), (52, 58, 66), (66, 72, 81), (102, 108, 117), (134, 139, 147), (160, 164, 171), (196, 200, 203), (228, 231, 230), (244, 245, 242)]
DARK = (38, 41, 48)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def line(d, y, points, half, soft=0.018):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# The dark, irregular upright bars: middle on the back, half length on the back, how far round the girth they reach,
# and how far their lower end lies behind the upper one.
BANDS = [(1.72, 0.150, 0.58, 0.04), (2.20, 0.105, 0.76, -0.06), (2.66, 0.165, 0.68, 0.05), (3.14, 0.090, 0.80, -0.05),
         (3.58, 0.140, 0.70, 0.03), (4.06, 0.085, 0.82, -0.03), (4.46, 0.115, 0.80, 0.0)]


def banded(d, t):
    """Strength 0..1 of the bars: broad on the back, narrower and ragged down the flank."""
    wobble = 0.18 * (noise(d * 3.4, t * 7, 21) - 0.5) + 0.07 * (noise(d * 9.0, t * 15, 22) - 0.5)
    result = np.zeros(d.shape)
    for middle, half, low, slant in BANDS:
        fall = np.clip(t / low, 0, 1.4)
        width = half * np.interp(fall, [0.0, 0.35, 0.60, 0.85, 1.05], [1.0, 0.74, 0.70, 0.52, 0.0])
        result = np.maximum(result, step(0.030, -0.040, np.abs(d - middle - slant * fall + wobble) - width) * step(1.05, 0.70, fall + wobble))
    return result


def upper_line(d):
    """Share of the girth at which the upper lateral line runs: close under the back."""
    return np.interp(d, [1.5, 2.2, 3.2, 4.2, 4.9], [0.170, 0.160, 0.165, 0.200, 0.280])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    colour = ramp(t + 0.04 * (noise(d * 3.2, t * 6, 2) - 0.5), GIRTH_STOPS, PALE)
    # The muscles shimmer through the naked skin: zigzag bands, with a sheen of rose and blue that comes and goes.
    fold = np.interp(t, [0.0, 0.18, 0.40, 0.62, 0.90], [0.11, 0.0, 0.10, 0.0, 0.12])
    phase = ((d + fold) / 0.119) % 1
    flank = step(0.26, 0.36, t) * step(0.86, 0.72, t) * step(1.5, 1.7, d)
    sheen = noise(d * 1.7, t * 4.0, 31)
    colour = mix(colour, (232, 210, 214), 0.50 * flank * step(0.52, 0.72, sheen))
    colour = mix(colour, (184, 206, 226), 0.50 * flank * step(0.48, 0.28, sheen))
    colour = mix(colour, (250, 252, 252), 0.42 * flank * (np.abs(phase - 0.5) < 0.24))
    colour *= (1 - 0.055 * (phase < 0.17) * (d > 1.7) * (d < 4.95) * (t < 0.88))[..., None]

    strength = banded(d, t)
    band = ramp(t, GIRTH_STOPS, BAND) * (0.92 + 0.18 * noise(d * 8, arc * 8, 5))[..., None]
    colour = mix(colour, band, (0.92 - 0.12 * step(0.3, 0.7, t)) * strength * (0.72 + 0.42 * noise(d * 2.6, t * 5, 23)).clip(0, 1))

    # The nape goes on in the dark colour of the head.
    colour = mix(colour, (66, 73, 81), 0.85 * step(1.72, 1.46, d + 0.12 * (noise(d * 6, arc * 6, 24) - 0.5)) * step(0.40, 0.22, t))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 5.96, 6.04, 7.0],
                        [0.95, 0.98, 0.98, 1.00, 0.99, 1.04, 1.02, 1.03, 0.95, 0.97, 0.93, 0.98, 1.00])[..., None]

    # The lateral lines, rows of pale pores: one below the back, one along the middle of the hind body and a short one low down.
    pores = 0.55 + 0.45 * ((d * DENSITY / 4) % 1 < 0.5)
    upper = step(0.013, 0.006, np.abs(arc - upper_line(d) * girth)) * (d > 1.55) * (d < 4.75)
    colour = mix(colour, (176, 185, 190), (0.62 - 0.20 * strength) * upper * pores)
    for share, first, last, amount in ((0.46, 2.55, 4.95, 0.42), (0.74, 2.70, 3.75, 0.20)):
        colour = mix(colour, (112, 118, 126), amount * step(0.012, 0.006, np.abs(arc - share * girth)) * (d > first) * (d < last) * pores)

    # A dark line where the fins stand on the body, and the end of the flesh takes over the colour of the fin.
    colour *= (1 - 0.22 * (arc < 0.030) * (d > 1.38) * (d < 4.55))[..., None]
    colour = mix(colour, (84, 90, 99), 0.80 * step(4.90, 5.04, d + 0.07 * (noise(d * 10, t * 9, 8) - 0.5)))
    # The bright silvery patch at the root of the pectoral, and the shadow under the gill cover.
    patch = step(1.0, 0.75, np.hypot((d - 1.62) / 0.20, (y - 0.56) / 0.21) + 0.25 * (noise(d * 9, y * 9, 9) - 0.5))
    colour = mix(colour, (242, 245, 246), 0.85 * patch)
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * step(0.22, 0.02, behind) * step(1.9, 2.6, k) * step(6.8, 5.8, k))[..., None]

    head = paint_head(x, y, d, k, ring, t, arc)
    return mix(colour, head, 1.0 * (ring <= GILL_RING))


def paint_head(x, y, d, k, ring, t, arc):
    """Slate above, darkest on the snout, a glassy silver grey on the cheek, white on the throat."""
    crown = np.interp(d, [0.0, 0.18, 0.40, 0.56, 0.93, 1.15, 1.40], [0.71, 0.738, 0.81, 0.92, 1.00, 1.04, 1.065])
    floor = np.interp(d, [0.0, 0.40, 0.56, 0.80, 1.10, 1.50], [0.655, 0.56, 0.50, 0.385, 0.345, 0.345])
    fall = np.clip((crown - y) / (crown - floor), 0, 1.2)
    cloud = noise(d * 4.8, arc * 4.8, 11) - 0.5
    head = ramp(fall + 0.14 * cloud, [0.0, 0.16, 0.34, 0.52, 0.70, 0.86, 1.02],
                [(64, 71, 79), (72, 79, 87), (112, 120, 127), (170, 179, 184), (202, 209, 212), (226, 230, 230), (243, 245, 242)])
    marble = 0.65 * noise(d * 7.0, arc * 9.0, 12) + 0.35 * noise(d * 16, arc * 20, 15)
    head = mix(head, (46, 51, 59), 0.45 * step(0.50, 0.66, marble) * step(0.45, 0.20, fall))
    # The snout is dark down to the lip, lighter in the hollow before the eye.
    side = step(1.6, 2.3, k)
    snout = step(0.62, 0.38, d) * step(1.05, 0.75, fall)
    head = mix(head, (68, 74, 83), 0.62 * snout)
    head = mix(head, (150, 158, 164), 0.42 * line(d, y, [(0.20, 0.690), (0.40, 0.690), (0.54, 0.700)], 0.012, 0.03) * side)
    # The bony ridges from the eyes to the tip of the snout, light along their edge, and the hollow between them.
    ridge = np.abs(x - np.interp(d, [0.08, 0.40, 0.56, 0.93, 1.35], [0.040, 0.068, 0.076, 0.098, 0.115]))
    above = step(2.05, 1.7, k) * step(0.05, 0.16, d) * step(1.35, 1.10, d)
    head = mix(head, (124, 132, 140), 0.45 * step(0.022, 0.008, ridge) * above)
    head = mix(head, (48, 53, 61), 0.35 * step(0.050, 0.018, x) * above)

    # The gleam of the cheek below and behind the eye, blue with a touch of violet, and a second one on the gill cover.
    gleam = step(1.0, 0.45, np.hypot((d - 0.905) / 0.135, (y - 0.655 - 0.35 * (d - 0.905)) / 0.075) + 0.35 * (noise(d * 12, y * 12, 41) - 0.5))
    head = mix(head, ramp(d, [0.80, 0.90, 1.00], [(204, 206, 232), (150, 192, 228), (188, 220, 226)]), 0.72 * gleam * side)
    second = step(1.0, 0.45, np.hypot((d - 1.31) / 0.085, (y - 0.72) / 0.10) + 0.35 * (noise(d * 12, y * 12, 42) - 0.5))
    head = mix(head, (188, 208, 220), 0.55 * second * side)

    # Relief. A light edge and a shadow under each fold of bone.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (54, 60, 68), 0.45 * step(1.42, 1.15, socket) * side)
    head = mix(head, (206, 212, 214), 0.45 * line(d, y, [(0.60, 0.655), (0.72, 0.618), (0.86, 0.650)], 0.008, 0.020) * side)
    edge = ring - PREOPERCLE
    low = step(2.4, 3.0, k)
    head = mix(head, (222, 227, 228), 0.45 * low * step(-0.22, -0.08, edge) * (edge < 0))
    head *= (1 - 0.26 * low * (edge >= 0) * step(0.26, 0.04, edge))[..., None]
    # The gill cover: faint ribs that fan out from its upper corner, a bright soft hem, then the slit.
    cover = step(0.10, 0.22, edge) * step(0.98, 0.80, edge)
    angle = np.arctan2(y - 0.90, d - 1.12)
    head = mix(head, (104, 112, 120), 0.20 * cover * step(0.25, 0.60, np.sin(angle * 9.0 + 0.6)) * step(0.98, 0.72, fall) * step(1.9, 2.4, k))
    head = mix(head, (226, 230, 230), 0.65 * step(0.80, 0.88, edge) * step(2.5, 3.1, k))
    # nostril
    head = mix(head, DARK, 0.85 * step(0.026, 0.014, np.hypot(d - 0.470, y - 0.790)) * (k > 1.0))

    # Upper lip: a dark crease above a pale roll that ends in the maxilla below the eye, dark at its lower edge.
    jaw = step(0.72, 0.62, d) * (k <= LIP + 0.01)
    lip = ramp(k, [3.9, 4.1, 4.35, 4.75, 5.0], [(62, 68, 77), (98, 105, 113), (166, 173, 177), (154, 161, 166), (74, 80, 88)])
    head = mix(head, lip, 0.90 * jaw * step(3.85, 4.0, k))
    return head * np.interp(k, [0.0, 0.9, 1.1, 2.0], [0.97, 1.03, 1.02, 0.98])[..., None]


def paint_jaw(attrs):
    """Glassy white like the throat, the lip rimmed with slate."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.60, 2.0, 2.35, 3.0, 4.0],
                  [(66, 72, 80), (86, 93, 101), (116, 123, 131), (156, 163, 168), (194, 201, 203), (228, 231, 230), (243, 245, 242)])
    colour = mix(colour, (96, 103, 112), 0.55 * step(0.26, 0.06, d) * step(3.6, 2.4, k))
    # the two folds of the throat
    return colour * (1 - 0.06 * step(0.10, 0.04, np.abs(k - 3.4)) * step(0.25, 0.4, d))[..., None]


def paint_eye(attrs):
    """A silvery cream iris round a large black pupil, with a bronze shade along its outer edge; the skin of the socket round it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(226, 222, 208), (216, 208, 190), (182, 172, 154)])
    colour = mix(colour, (112, 94, 78), 0.75 * step(0.78, 0.94, radius))
    colour = np.where((radius < 0.62)[..., None], (190, 162, 112), colour)
    colour = np.where((radius < 0.54)[..., None], (15, 17, 24), colour)
    colour = mix(colour, (42, 54, 74), 0.7 * (radius < 0.50) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.97)[..., None], ramp(b, [-1.2, 0.2, 1.2], [(136, 144, 150), (76, 82, 90), (54, 59, 67)]), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (246, 248, 248), colour), np.ones(a.shape, bool)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_spines(m, p, q, fin):
    """The tall first fin: a black membrane between slender paler spines."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(72, 77, 86), (50, 54, 62), (38, 41, 49), (32, 34, 41)])
    colour = mix(colour, (78, 84, 94), 0.40 * step(0.55, 0.72, noise(p * 9 - q * 4, q * 7, 61)))
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.011, 0.007])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(122, 129, 138), (106, 112, 121), (130, 136, 144)]), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.55, 0.85, 1.0], [0.98, 0.94, 0.90, 0.91, 0.94])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_low(m, p, q, membrane, ray, dark):
    """A long low fin: a glassy membrane, painted pale, with a fine dark ray every few texels."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], membrane)
    colour = mix(colour, (58, 63, 72), 0.45 * dark)
    rays = (m.ray < 0.0085) & m.inside
    colour = np.where(rays[..., None], mix(np.broadcast_to(np.array(ray, float), colour.shape), DARK, 0.30 * dark), colour)
    colour *= (1 - 0.16 * step(0.16, 0.0, m.along))[..., None]
    return colour, m.inside & (m.along <= 1 - 0.10 * np.sin(np.pi * m.across) ** 0.8)


def paint_dorsal_2(m, p, q, fin):
    dark = np.zeros(p.shape)
    for middle, half, _, _ in BANDS:
        dark = np.maximum(dark, step(1.25, 0.75, np.abs(p - 0.28 * m.along - middle) / half) * (1 - 0.65 * np.clip(m.along, 0, 1)))
    colour, alpha = paint_low(m, p, q, [(142, 150, 157), (130, 138, 146), (96, 103, 112)], (86, 93, 102), dark)
    return mix(colour, (58, 63, 72), 0.55 * step(0.84, 0.94, m.along)), alpha


def paint_anal(m, p, q, fin):
    """Dusky, with the pale tips of its rays along the edge."""
    colour, alpha = paint_low(m, p, q, [(190, 197, 200), (140, 148, 156), (112, 119, 129)], (92, 99, 109), np.zeros(p.shape))
    return mix(colour, (232, 235, 235), 0.80 * step(0.80, 0.90, m.along)), alpha


def fan_colour(m, stops, membrane, ray, half):
    """A fan of dark rays with paler skin between them; every ray forks towards the edge."""
    colour = ramp(m.along, stops, membrane)
    rays = (m.ray < half) & m.inside
    fork = (np.abs(m.across - 0.5) * m.gap < 0.012) & (m.along > 0.62) & m.inside
    colour = np.where((rays | fork)[..., None], ramp(m.along, stops, ray), colour)
    return colour


def paint_caudal(m, p, q, fin):
    colour = fan_colour(m, [0.0, 0.35, 0.8, 1.0], [(122, 129, 137), (118, 126, 135), (92, 99, 108), (62, 67, 76)],
                        [(106, 113, 121), (98, 105, 114), (72, 78, 87), (50, 55, 63)], 0.0095)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


def paint_pectoral(m, p, q, fin):
    """Big glassy fans: grey skin between darker rays, light at the fleshy base."""
    stops = [0.0, 0.10, 0.32, 0.75, 1.0]
    colour = ramp(m.along, stops, [(228, 232, 232), (172, 180, 185), (150, 158, 165), (134, 142, 150), (122, 130, 138)])
    rays = (m.ray < 0.0090) & m.inside
    colour = np.where(rays[..., None], ramp(m.along, stops, [(222, 227, 228), (160, 168, 174), (118, 126, 134), (96, 103, 112), (88, 95, 104)]), colour)
    colour = mix(colour, (92, 99, 108), 0.35 * step(0.30, 0.0, m.position))
    colour = mix(colour, (190, 197, 201), 0.55 * step(0.955, 0.98, m.along))
    notch = np.interp(m.position, [0.0, 0.5, 1.0], [0.02, 0.04, 0.08])
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across) ** 0.8)


def paint_pelvic(m, p, q, fin):
    """A broad paddle: dark skin between its few thick rays, a pale bluish hem."""
    stops = [0.0, 0.2, 0.6, 0.84, 0.93, 1.0]
    colour = ramp(m.along, stops, [(220, 225, 226), (120, 128, 138), (72, 78, 90), (80, 87, 99), (154, 167, 179), (192, 204, 212)])
    rays = (m.ray < 0.013) & m.inside
    colour = np.where(rays[..., None], ramp(m.along, stops, [(232, 236, 236), (172, 181, 188), (124, 134, 145), (130, 141, 153), (178, 190, 200), (204, 214, 221)]), colour)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": paint_dorsal_2,
    "anal": paint_anal,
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
    # The mouth is pale grey inside, with shade only in the throat. Its hindmost edge
    # touches the skin of the throat and shares its colour, so that no dark line shows behind the closed jaw.
    px, py = LAYOUT["mouth"]
    depth, across = np.meshgrid(np.linspace(0, 1, MOUTH_DEPTH), np.linspace(0, 1, 10))
    lining = ramp(depth, [0.0, 0.3, 0.55, 0.75, 0.88, 1.0], [(222, 224, 222), (212, 214, 213), (184, 188, 190), (140, 145, 150), (214, 218, 218), (232, 235, 234)])
    lining *= (1 - 0.12 * step(0.35, 0.0, across))[..., None]
    colour[py:py + 10, px:px + MOUTH_DEPTH], alpha[py:py + 10, px:px + MOUTH_DEPTH] = lining, True
    px, py = LAYOUT["gills"]
    # the gills are cream, not red
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (178, 176, 166), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    part, solid = paint_eye(attrs)
    colour[mask], alpha[mask] = part[mask], solid[mask]
    colour, alpha = bleed_box(colour, alpha, "eye")
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        inside = True if name == "dorsal_1" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


def bleed_box(colour, alpha, name):
    """Widens the painted part in the square of the eye by a texel, so that no edge of it shows through."""
    x, y = LAYOUT[name]
    box = slice(max(y - 1, 0), y + EYE_SIZE + 1), slice(x - 1, x + EYE_SIZE + 1)
    colour[box], alpha[box] = paintkit.bleed(colour[box], alpha[box], 1)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine
    sides = (("right", 1), ("left", -1))

    # Hovering in the open water: the big fans scull in turn, the hind body sways a little, a slow breath moves the jaw.
    idle = animkit.Clip(2.6, 30)
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, sine(phase)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 40), 0))
    animkit.yaw_wave(idle, (("body", -0.8, 0), ("rear", 1.8, 60), ("tail", 2.8, 120), ("caudal_fin", 3.8, 180)))
    for side, sign in sides:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (8 * sine(phase, 2, 110 + 90 * s), s * (4 + 11 * sine(phase, 2, 20 + 90 * s)), s * 6 * sine(phase, 2, 110 + 90 * s)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (2 * sine(phase, 1, 50), 0, s * 3 * sine(phase, 1, 90)))
    clips["idle"] = idle

    # Two beats a second, a wave that grows towards the tail; the fans are held half folded.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, (("body", -2.2, 0), ("rear", 5.5, 55), ("tail", 8.5, 110), ("caudal_fin", 11.0, 165)), cycles=2)
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (13 + 4 * sine(phase, 1, 60)), s * 3 * sine(phase, 1, 60)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (7, s * (10 + 2 * sine(phase, 1, 60)), 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.80, 1))
    clips["swim"] = swim

    # A burst, about six beats a second: the sail folded, the fans pressed to the body.
    dart = animkit.Clip(0.3333, 24)
    animkit.yaw_wave(dart, (("body", -4.5, 0), ("rear", 11.0, 55), ("tail", 15.0, 105), ("caudal_fin", 18.0, 160)), cycles=2)
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, 0))
        dart.hold(f"pectoral_{side}", "scale", (1, 0.60, 1))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "scale", (1, 0.55, 1))
    dart.hold("dorsal_fin_1", "scale", (1, 0.30, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: bursts in which head and tail lift and slap back, then a pause with a
    # twitch, gasping all the while.
    flop = animkit.Clip(1.4, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.34 + 0.22 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -16), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -24, 0))
    flop.hold("pectoral_left", "scale", (0.20, 1, 1))
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.hold("pectoral_right", "scale", (0.80, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 14 - 14 * max(0.0, curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
