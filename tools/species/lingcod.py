"""Lingcod (Ophiodon elongatus): model, texture and animations.

    python tools/species/lingcod.py            writes the three asset files
    python tools/species/lingcod.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size: 16 units to the block, so 12.8 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the ground the fish lies on. Proportions are measured on a photograph of a whole fish from the
side, two drawings of the 19th century and photographs of living fish: head 27 % of the total length,
greatest depth 17 %, tail stalk 6 %, spiny dorsal fin from 20 to 56 %, soft one to 77 %, anal fin from
58 to 77 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "lingcod"
WIDTH, HEIGHT = 512, 256
DENSITY = 41        # texels per unit: a texel is about 1.5 mm of fish
EYE_DENSITY = 58
LENGTH = 12.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.40, 2.215, 0.200, 0.900),
    (3.00, 2.320, 0.180, 0.955),
    (3.60, 2.380, 0.170, 0.975),
    (4.40, 2.410, 0.165, 0.960),
    (5.40, 2.375, 0.175, 0.900),
    (6.20, 2.285, 0.225, 0.815),
    (7.00, 2.170, 0.320, 0.705),
    (7.80, 2.055, 0.435, 0.590),
    (8.60, 1.935, 0.565, 0.475),
    (9.30, 1.815, 0.700, 0.380),
    (9.90, 1.710, 0.810, 0.300),
    (10.45, 1.645, 0.895, 0.235),
    (10.95, 1.655, 0.905, 0.180),
    (11.60, 1.700, 0.870, 0.130),
])
JOINTS = (7.20, 9.80, 10.95)        # body | rear | tail | caudal fin
AXIS = 1.280                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.36, 0.030), (0.68, 0.118), (0.90, 0.262), (1.00, 0.47), (0.96, 0.68), (0.77, 0.86), (0.42, 0.972)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.140), (0.91, 0.290), (1.00, 0.49), (0.95, 0.68), (0.76, 0.835), (0.43, 0.955)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry. On rings 0 to 3 the upper jaw has a crease (4), a
# rolled lip (5) and the lip's lower edge (6); the palate behind it is vaulted. Between points 2 and 3
# lies the flat that carries the eye.
HEAD = [
    [(0.460, 0.000, 1.425), (0.370, 0.000, 1.365), (0.300, 0.000, 1.300), (0.235, 0.000, 1.235), (0.215, 0.000, 1.175),
     (0.130, 0.000, 1.100), (0.160, 0.000, 0.985), (0.280, 0.000, 1.010), (0.360, 0.000, 1.030)],
    [(0.560, 0.000, 1.500), (0.550, 0.160, 1.475), (0.510, 0.285, 1.400), (0.460, 0.365, 1.280), (0.445, 0.405, 1.155),
     (0.325, 0.460, 1.060), (0.360, 0.435, 0.930), (0.430, 0.220, 0.980), (0.480, 0.000, 1.000)],
    [(0.860, 0.000, 1.715), (0.860, 0.210, 1.685), (0.850, 0.385, 1.590), (0.830, 0.530, 1.360), (0.810, 0.625, 1.030),
     (0.740, 0.690, 0.890), (0.760, 0.655, 0.740), (0.800, 0.330, 0.850), (0.840, 0.000, 0.900)],
    [(1.150, 0.000, 1.875), (1.150, 0.235, 1.840), (1.140, 0.450, 1.740), (1.130, 0.640, 1.320), (1.130, 0.755, 0.900),
     (1.100, 0.800, 0.740), (1.110, 0.755, 0.590), (1.110, 0.380, 0.720), (1.110, 0.000, 0.780)],
    # behind the corner of the mouth, just behind the eye: the last points are the throat
    [(1.760, 0.000, 2.060), (1.760, 0.290, 2.025), (1.750, 0.580, 1.900), (1.740, 0.810, 1.400), (1.750, 0.905, 0.930),
     (1.720, 0.890, 0.620), (1.660, 0.790, 0.390), (1.620, 0.440, 0.255), (1.580, 0.000, 0.225)],
    # edge of the preopercle, then the crease behind it
    [(2.200, 0.000, 2.165), (2.200, 0.330, 2.125), (2.180, 0.670, 1.970), (2.180, 0.890, 1.530), (2.360, 0.985, 1.080),
     (2.360, 0.960, 0.660), (2.180, 0.790, 0.345), (2.020, 0.450, 0.205), (1.940, 0.000, 0.190)],
    [(2.270, 0.000, 2.180), (2.270, 0.335, 2.140), (2.250, 0.680, 1.985), (2.250, 0.880, 1.535), (2.430, 0.925, 1.080),
     (2.430, 0.900, 0.660), (2.240, 0.750, 0.345), (2.070, 0.440, 0.200), (1.980, 0.000, 0.185)],
    # the gill cover: its bulge, then its edge with the blunt flap
    [(2.660, 0.000, 2.262), (2.660, 0.345, 2.222), (2.650, 0.700, 2.050), (2.720, 0.925, 1.650), (2.920, 1.020, 1.210),
     (2.860, 0.995, 0.730), (2.600, 0.825, 0.365), (2.300, 0.460, 0.195), (2.150, 0.000, 0.175)],
    [(2.960, 0.000, 2.315), (2.960, 0.350, 2.272), (2.960, 0.710, 2.085), (3.140, 0.945, 1.700), (3.520, 1.020, 1.300),
     (3.300, 1.020, 0.760), (2.900, 0.840, 0.370), (2.480, 0.465, 0.190), (2.280, 0.000, 0.170)],
]
STEP = (0.0, 0.0, 0.010, 0.075, 0.105, 0.105, 0.080, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.008 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.22, 0.34, 0.48, 0.58, 0.61, 0.58, 0.48, 0.34, 0.22)
    return [
        *head,
        shoulder,
        section([3.60, 3.60, 3.62, 3.76, 4.02, 3.86, 3.56, 3.30, 3.20], BODY_SHAPE),
        section([4.60, 4.60, 4.60, 4.66, 4.76, 4.70, 4.56, 4.46, 4.42], BODY_SHAPE),
        section(5.90, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(8.00, BODY_SHAPE),
        section(8.90, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(10.42, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 5, 8, 13, 16, 18
EYE = dict(d=1.420, y=1.585, radius=0.205)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (1, 140), "caudal": (424, 168), "dorsal_1": (97, 148), "dorsal_2": (97, 195), "anal": (280, 216),
          "pelvic": (330, 170), "jaw": (426, 90), "eye": (482, 2), "maxilla": (320, 130), "mouth": (440, 2), "gills": (440, 10),
          "cirrus": (460, 2), "teeth": (424, 33)}
PATCH = 6  # side of the plain patch for the gill slit
MOUTH_DEPTH = 16  # texels from the lips to the throat


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 25
SOFT_RAYS = 21
ANAL_RAYS = 23
PECTORAL_RAYS = 17


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One dorsal fin in two parts, which share the last spine: 25 slender spines, then the higher soft lobe.
    bases = np.linspace(2.60, JOINTS[0], SPINES)
    share = np.linspace(0, 1, SPINES)
    lengths = np.interp(share, [0.0, 0.05, 0.14, 0.28, 0.45, 0.70, 0.88, 1.0], [0.48, 0.70, 0.88, 0.95, 0.92, 0.76, 0.54, 0.32])
    angles = np.radians(np.interp(share, [0, 0.3, 1], [22, 36, 50]))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(7.60, 2.60), (7.90, 2.82), (8.32, 2.95), (8.80, 2.92), (9.28, 2.74), (9.74, 2.45), (10.08, 2.16), (10.22, 1.97), (10.17, 1.82)], SOFT_RAYS)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(7.32, 9.80, SOFT_RAYS), soft))]
    # Long and low, laid back so that it stays clear of the ground.
    tips = along_contour([(7.78, 0.150), (8.16, 0.065), (8.75, 0.070), (9.30, 0.150), (9.74, 0.290), (10.10, 0.490), (10.28, 0.660), (10.22, 0.770)], ANAL_RAYS)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(7.44, 9.86, ANAL_RAYS), tips)]

    # Tail fin: its edge nearly straight, a trace indented, with narrowly rounded corners.
    half = along_contour([(LENGTH - 0.060, 0.0), (LENGTH - 0.045, 0.30), (LENGTH - 0.010, 0.62), (LENGTH, 0.80), (LENGTH - 0.035, 0.94), (LENGTH - 0.140, 1.01), (LENGTH - 0.330, 0.985)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((11.00, AXIS + 0.35 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is spread out flat here; `add_paired` tells how it stands on the fish.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [42, -62]))
    reach = np.interp(share, [0.0, 0.10, 0.25, 0.42, 0.60, 0.80, 1.0], [1.46, 1.74, 1.94, 1.98, 1.80, 1.40, 0.92])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.34, -0.34, PECTORAL_RAYS), turn, reach)]
    tips = along_contour([(1.10, 0.34), (1.32, 0.33), (1.43, 0.17), (1.40, -0.05), (1.24, -0.26), (0.98, -0.38), (0.74, -0.38)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.10, -0.10, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 5, 11, 18, 24], embed=0.15, pad=0.03),
        "dorsal_2": Fin(dorsal_2, [0, 1, 4, 9, 15, 19, 21], embed=0.15, pad=0.03),
        "anal": Fin(anal[::-1], [0, 2, 5, 11, 18, 22], embed=0.15, pad=0.012),
        "caudal": Fin(caudal, [0, 1, 4, 8, 12, 15, 16], embed=0.18, pad=0.03),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 11, 14, 16], embed=0.12, pad=0.03),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.12, pad=0.03),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right paired fins: origin, direction of the base, of the middle ray and of the upper rays. Rays that
# would reach below the ground are laid flat on it.
GROUND = 0.025
PECTORAL_ALONG = unit([0.54, -0.12, 0.83])
PELVIC_ALONG = unit([0.42, -0.10, 0.90])
PAIRED = {
    "pectoral": (np.array([0.890, 0.800, z(3.420)]), unit([-0.02, 1.0, -0.10]), PECTORAL_ALONG, unit(np.cross(np.cross(PECTORAL_ALONG, [-0.62, 0.78, 0.10]), PECTORAL_ALONG))),
    "pelvic": (np.array([0.400, 0.230, z(3.620)]), unit([0.95, 0.20, -0.10]), PELVIC_ALONG, unit(np.cross(np.cross(PELVIC_ALONG, [0.95, 0.20, 0]), PELVIC_ALONG))),
}

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.320, 0.000, 0.900), (0.170, 0.000, 1.030), (0.000, 0.000, 0.935), (0.035, 0.000, 0.810), (0.095, 0.000, 0.715), (0.200, 0.000, 0.640)],
    [(0.400, 0.000, 0.830), (0.330, 0.300, 0.990), (0.170, 0.400, 0.860), (0.215, 0.365, 0.710), (0.300, 0.265, 0.595), (0.380, 0.000, 0.540)],
    [(0.780, 0.000, 0.600), (0.760, 0.520, 0.800), (0.680, 0.625, 0.670), (0.710, 0.575, 0.520), (0.770, 0.390, 0.415), (0.800, 0.000, 0.375)],
    [(1.200, 0.000, 0.440), (1.160, 0.650, 0.660), (1.110, 0.735, 0.510), (1.140, 0.680, 0.375), (1.190, 0.440, 0.290), (1.210, 0.000, 0.262)],
    [(1.820, 0.000, 0.350), (1.680, 0.730, 0.430), (1.640, 0.765, 0.370), (1.660, 0.700, 0.305), (1.740, 0.430, 0.232), (1.780, 0.000, 0.205)],
]
JAW_PIVOT = np.array([0.0, 0.500, z(1.700)])
GAPE = 40  # degrees of a wide strike

# The maxilla, the plate over the corner of the mouth: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.520, 1.110), (0.500, 1.000), 0.010), ((1.000, 0.920), (0.960, 0.700), 0.045), ((1.440, 0.760), (1.360, 0.490), 0.060), ((1.800, 0.560), (1.700, 0.380), 0.040)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 7), range(0, 7), sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), y, 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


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


CIRRUS = (0.17, 0.22)       # width and height of the flap over the eye
TEETH = (1.75, 0.16)        # length along the jaw and height of the row of teeth


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.25, 0))
    body = model.bone("body", "root", (0, 1.25, z(4.4)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.60), z(2.60)))
    model.bone("dorsal_fin_2", "rear", (0, top(JOINTS[0]), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, bot(7.44), z(7.44)))
    for name in ("pectoral", "pelvic"):
        model.bone(f"{name}_left", "body", PAIRED[name][0] * (-1, 1, 1))
        model.bone(f"{name}_right", "body", PAIRED[name][0])

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    # Unrolled, the tip of the snout folds over itself; pull its corners apart.
    loft.flat[0][0] += (-4.0, -13.0)
    loft.flat[0][1] += (-1.0, -6.5)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def gills():
        x, y = LAYOUT["gills"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def inside_mouth(points):
        """The lining of the mouth: pale at the lips, dark in the throat."""
        x, y = LAYOUT["mouth"]
        return [(x + 1 + np.clip((p[2] + LENGTH / 2 - 0.1) / 1.6, 0, 1) * (MOUTH_DEPTH - 2), y + 1.5 + 3 * (i in (1, 2))) for i, p in enumerate(points)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.4 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, inside_mouth(points), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if k > 1:
                mesh.add(points, gills(), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.08 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1) if index == FIRST_REAR else range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin.flat[0][4] += (0.0, 6.5)
    chin.flat[0][5] += (-3.0, 15.5)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, inside_mouth(points), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.700, 0.700, z(1.080)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.600, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        points = [p * (side, 1, 1) for p in (np.array([0.730, 0.440, z(1.640)]), lip, folded)]
        jaw.add(points, inside_mouth(points), outward=(side, 0, 0), island="mouth")

    # Teeth: a row inside each lip, hidden while the mouth is shut.
    teeth_corner = np.array(LAYOUT["teeth"], float) + 1
    rows = ((body, [(0.235, 0.000, 1.015), (0.420, 0.370, 0.960), (0.780, 0.560, 0.790), (1.110, 0.650, 0.650)], (0.0, -0.85, 0.30)),
            (jaw, [(0.180, 0.000, 1.000), (0.345, 0.285, 0.965), (0.770, 0.500, 0.780), (1.160, 0.620, 0.640)], (0.0, 0.92, 0.22)))
    for mesh, foot, stand in rows:
        foot = np.array([(x, y, z(d)) for d, x, y in foot])
        way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))])
        for i in range(len(foot) - 1):
            corners = [(foot[i], way[i], 0.0), (foot[i + 1], way[i + 1], 0.0), (foot[i + 1] + TEETH[1] * unit(stand), way[i + 1], TEETH[1]), (foot[i] + TEETH[1] * unit(stand), way[i], TEETH[1])]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p, _, _ in corners], [teeth_corner + DENSITY * np.array([a, TEETH[1] - b]) for _, a, b in corners],
                         outward=(side, 0, -1), island="teeth", attrs=[(a, b) for _, a, b in corners], mirrored=side < 0 or mesh is jaw)

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        return np.array([wall(loft, d, y) + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][1][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.10, 0, 0), p[1], p[2])
    plates = [([upper[i], upper[i + 1], lower[i + 1], lower[i]], (1, 0, 0)) for i in range(3)]
    plates += [([upper[i], upper[i + 1], sunk(upper[i + 1]), sunk(upper[i])], (0.2, 1, 0)) for i in (1, 2)]
    plates += [([upper[3], lower[3], sunk(lower[3]), sunk(upper[3])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward in plates:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking sideways and a little up.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 3), (3, 3))])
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
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.085) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The flap of skin above each eye, turned a little so that it shows from the side and from the front.
    foot = [np.array([0.450, 1.850, z(1.380)]), np.array([0.560, 1.790, z(1.510)])]
    tips = [foot[0] + (0.050, CIRRUS[1], 0.050), foot[1] + (0.080, CIRRUS[1] + 0.03, 0.080)]
    cirrus_corner = np.array(LAYOUT["cirrus"], float) + 1
    corners = [(foot[0], 0, 0), (foot[1], CIRRUS[0], 0), (tips[1], CIRRUS[0], CIRRUS[1]), (tips[0], 0, CIRRUS[1])]
    for side in (1, -1):
        body.add([p * (side, 1, 1) for p, _, _ in corners], [cirrus_corner + DENSITY * np.array([a, CIRRUS[1] - b]) for _, a, b in corners],
                 outward=(side, 0.2, -0.5), island="cirrus", attrs=[(a, b) for _, a, b in corners], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name in ("pectoral", "pelvic"):
        for side in ("right", "left"):
            add_paired(model.mesh(f"{name}_{side}"), name, parts[name], side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.10, a, 0.07)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.011)
    # The jutting lower jaw makes the profile, so it stays, as a wedge of a few faces.
    far = model.far["jaw"]
    for i, j in ((0, 2), (2, 4)):
        for k, m in ((1, 2), (2, 4), (4, 5)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        outward=(side * 0.6, -0.6, -0.5), island="jaw", mirrored=True)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The pale net between the spots, and the spots themselves, from the back to the belly.
GIRTH_STOPS = [0.00, 0.12, 0.30, 0.48, 0.62, 0.74, 0.84, 0.93, 1.00]
NET = [(152, 131, 94), (168, 146, 104), (188, 167, 122), (202, 183, 140), (212, 196, 158), (216, 204, 174), (212, 204, 180), (216, 210, 192), (218, 212, 196)]
SPOT = [(104, 80, 50), (114, 87, 53), (126, 96, 57), (134, 103, 62), (142, 112, 70), (152, 124, 84), (160, 136, 102), (180, 162, 132), (196, 184, 160)]
BLOTCH = (70, 50, 36)
BLOTCH_NET = (112, 87, 58)
CREAM = (222, 211, 178)
COPPER = (172, 126, 66)
DARK = (50, 36, 29)
FIN_DARK = (88, 70, 54)
FIN_PALE = (206, 196, 164)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def cells(a, b, size, seed, jitter=0.80):
    """A net of irregular cells: how far a place lies from the border of its cell (0 on it, in units), two random numbers
    of the cell, and its middle."""
    px, py = a / size, b / size
    ix, iy = np.floor(px), np.floor(py)
    first, second = np.full(px.shape, 9.0), np.full(px.shape, 9.0)
    luck, tone, ma, mb = (np.zeros(px.shape) for _ in range(4))
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            mx = cx + 0.5 + jitter * (paintkit.cell_random(cx, cy, seed) - 0.5) + 0.5 * (cy % 2) - 0.25
            my = cy + 0.5 + jitter * (paintkit.cell_random(cx, cy, seed + 1) - 0.5)
            away = np.hypot(px - mx, py - my)
            nearest = away < first
            second = np.where(nearest, first, np.minimum(second, away))
            luck = np.where(nearest, paintkit.cell_random(cx, cy, seed + 2), luck)
            tone = np.where(nearest, paintkit.cell_random(cx, cy, seed + 3), tone)
            ma, mb = np.where(nearest, mx, ma), np.where(nearest, my, mb)
            first = np.where(nearest, away, first)
    return (second - first) * size / 2, luck, tone, ma * size, mb * size


def line(d, y, points, half, soft=0.02):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# The large blotches: middle (d, share of the girth), half length, half height. Saddles on the back under the dorsal
# fins first, then the row on the flank, which stands under the gaps.
SADDLES = [(3.42, 0.09, 0.36, 0.17), (4.72, 0.10, 0.46, 0.20), (6.12, 0.10, 0.46, 0.21), (7.42, 0.10, 0.42, 0.22), (8.62, 0.10, 0.36, 0.22), (9.72, 0.12, 0.30, 0.24), (10.62, 0.14, 0.24, 0.24)]
FLANK = [(4.05, 0.38, 0.30, 0.09), (5.02, 0.36, 0.22, 0.12), (5.52, 0.47, 0.42, 0.09), (6.52, 0.36, 0.26, 0.13), (7.08, 0.50, 0.32, 0.09), (8.06, 0.40, 0.34, 0.14), (8.62, 0.56, 0.18, 0.07), (9.16, 0.44, 0.26, 0.13), (10.16, 0.46, 0.24, 0.14)]


def blotched(d, t):
    """Strength 0..1 of the large dark blotches, with ragged outlines."""
    ragged = 0.70 * (noise(d * 2.6, t * 9, 21) - 0.5)
    result = np.zeros(d.shape)
    for bd, bt, long, high in SADDLES + FLANK:
        result = np.maximum(result, step(1.12, 0.80, np.hypot((d - bd - 0.5 * (t - bt)) / long, (t - bt) / high) + ragged))
    return result


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    on_head = ring <= GILL_RING

    warp = 0.10 * (noise(d * 3.1, arc * 3.1, 1) - 0.5)
    border, luck, tone, md, ms = cells(d + warp, arc - warp, 0.235, 5)
    # A blotch is made of whole spots that turn dark and run together, so it is as ragged as they are.
    blotch = step(0.40, 0.60, blotched(md - warp, (ms + warp) / girth))
    net, spot = ramp(t, GIRTH_STOPS, NET), ramp(t, GIRTH_STOPS, SPOT)
    net = mix(net, COPPER, 0.42 * step(0.52, 0.72, noise(d * 2.4 + 7, arc * 2.4, 3)) * step(0.80, 0.60, t))
    # Spots fill their cells on the back and shrink to loose dots low on the flank.
    size = np.interp(t, [0.0, 0.3, 0.55, 0.72, 0.84, 0.92], [0.020, 0.028, 0.036, 0.048, 0.064, 0.120]) + 0.022 * (luck - 0.5)
    inside = step(size - 0.007, size + 0.009, border) * step(0.93, 0.80, t + 0.10 * luck)
    colour = mix(net, spot * (0.86 + 0.28 * tone)[..., None], inside)
    # In a blotch only a dull trace of the net is left, and that not everywhere.
    trace = step(0.020, 0.004, border) * step(0.35, 0.60, noise(d * 4.5, arc * 4.5, 9))
    colour = mix(colour, mix(np.broadcast_to(np.array(BLOTCH, float), colour.shape), BLOTCH_NET, trace), 0.95 * blotch)

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 5.96, 6.04, 7.0, 8.0],
                        [0.92, 0.96, 0.98, 1.01, 0.99, 1.05, 1.04, 1.08, 1.05, 1.08, 1.04, 1.06, 1.00, 0.96])[..., None]

    # The lateral line: pale, straight and high on the flank.
    line_at = np.interp(d, [2.9, 3.6, 5.0, 7.0, 9.0, 10.9], [0.235, 0.255, 0.270, 0.300, 0.370, 0.480]) * girth
    trail = step(0.026, 0.012, np.abs(arc - line_at)) * (d > 3.0) * (d < 11.1)
    colour = mix(colour, mix(np.broadcast_to(np.array(CREAM, float), colour.shape), COPPER, 0.35 * blotch), (0.88 - 0.24 * blotch) * trail)

    # A dark line where the fins stand on the body; the tail takes over the colours of its fin.
    colour *= (1 - 0.22 * (arc < 0.05) * (d > 2.55) * (d < 9.85))[..., None]
    colour = mix(colour, (92, 74, 56), 0.70 * step(11.02, 11.45, d + 0.25 * (noise(d * 5, t * 9, 8) - 0.5)))
    # Shadow under the gill cover, and the pale fleshy base of the pectoral.
    base = step(1.0, 0.6, np.hypot((d - 3.52) / 0.36, (y - 0.74) / 0.48))
    colour = mix(colour, (190, 176, 140), 0.60 * base)
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.48 * step(0.34, 0.02, behind) * step(1.8, 2.6, k) * step(7.6, 6.8, k))[..., None]

    head = paint_head(x, y, d, k, ring, t, arc)
    # the nape already wears the pattern of the back
    return mix(colour, head, on_head * (1 - step(2.20, 2.80, d) * step(2.95, 2.4, k)))


def paint_head(x, y, d, k, ring, t, arc):
    """Olive-brown above, paler on the cheek, all of it finely spotted; the lips barred, the throat pale."""
    fall = np.clip(1 - (y - 0.17) / np.interp(d, [0.1, 0.6, 1.1, 1.75, 3.0], [1.15, 1.33, 1.66, 1.87, 2.15]), 0, 1)
    ground = ramp(fall + 0.10 * (noise(d * 2.5, y * 2.5, 11) - 0.5), [0.0, 0.14, 0.34, 0.54, 0.72, 0.86, 1.0],
                  [(108, 88, 62), (124, 102, 70), (154, 131, 91), (180, 157, 114), (194, 176, 134), (208, 197, 166), (216, 210, 192)])
    shade = ramp(fall, [0.0, 0.2, 0.5, 0.8, 1.0], [(66, 48, 34), (78, 55, 37), (100, 68, 42), (126, 92, 58), (170, 146, 112)])
    # broad dull patches first, then the fine spots: dense on the gill cover, loose on cheek and snout
    patch = step(0.52, 0.68, noise(d * 2.1 + 3, arc * 2.3, 12)) * step(0.80, 0.55, fall)
    ground = mix(ground, (104, 80, 54), 0.48 * patch)
    cover = step(PREOPERCLE - 0.2, PREOPERCLE + 0.5, ring)
    border, luck, tone, _, _ = cells(d, arc, 0.152, 31)
    loose = step(0.62, 0.40, fall) * step(1.7, 1.3, d) * 0.4 + step(0.35, 0.55, fall) * (1 - cover) * 0.8
    size = 0.020 + 0.014 * loose + 0.016 * (luck - 0.5) + 0.030 * step(0.72, 0.92, fall)
    spots = step(size - 0.006, size + 0.008, border) * (tone > 0.40 * loose) * step(0.93, 0.80, fall) * step(0.30, 0.62, d)
    head = mix(ground, shade * (0.88 + 0.24 * luck)[..., None], (0.90 - 0.10 * loose) * spots)

    # Relief. A light upper edge and a shadow under each fold of bone.
    side = step(1.9, 2.4, k)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.16 * line(d, y, [(1.15, 1.24), (1.45, 1.17), (1.90, 1.22), (2.14, 1.38)], 0.02, 0.10) * side)[..., None]
    behind_edge = ring - PREOPERCLE
    low = step(2.6, 3.3, k) * step(7.7, 6.9, k)
    head = mix(head, (212, 194, 150), 0.42 * low * step(-0.20, -0.07, behind_edge) * (behind_edge < 0.0))
    head *= (1 - 0.46 * low * (behind_edge >= 0) * (behind_edge < 1.15))[..., None]
    head = mix(head, (220, 206, 166), 0.62 * step(GILL_RING - 0.17, GILL_RING - 0.08, ring) * step(2.2, 2.8, k) * step(7.7, 7.0, k))
    head *= (1 - 0.20 * step(3.0, 3.4, k) * step(6.8, 6.2, k) * step(0.16, 0.05, np.abs(ring - (GILL_RING - 0.42))))[..., None]
    # the membrane that holds the throat
    head *= (1 - 0.06 * step(6.0, 6.5, k) * (ring > PREOPERCLE + 1) * (np.sin(2 * np.pi * (ring + 0.5 * k) * 1.6) > 0.35))[..., None]

    # Two dark streaks run from the eye, one to the snout, one down over the cheek.
    streak = np.maximum(line(d, y, [(1.25, 1.50), (0.85, 1.36), (0.50, 1.22)], 0.030, 0.05), line(d, y, [(1.68, 1.50), (2.05, 1.36), (2.32, 1.20)], 0.025, 0.05))
    head = mix(head, (84, 60, 42), 0.50 * streak * side)
    head = mix(head, (62, 46, 34), 0.62 * step(1.36, 1.16, socket) * (k > 1.8))
    # nostril
    head = mix(head, DARK, 0.85 * step(0.052, 0.034, np.hypot(d - 0.80, y - 1.545)) * (k > 1.0))

    # The upper lip: a dark crease above a thick roll, barred in pale and brown.
    jaw = ring < MOUTH_RINGS
    lip = jaw * (k > 4) * (k <= LIP + 0.01) * step(MOUTH_RINGS, MOUTH_RINGS - 0.6, ring)
    head = mix(head, lip_colour(ramp(k, [4.0, 4.3, 4.8, 5.4, 6.0], [(80, 60, 44), (142, 118, 84), (176, 154, 114), (160, 136, 98), (84, 60, 48)]), d, x, step(4.2, 4.5, k) * step(5.95, 5.7, k)), 0.94 * lip)
    return mix(head, DARK, 0.55 * jaw * step(0.30, 0.08, np.abs(k - 4.0)) * step(MOUTH_RINGS, MOUTH_RINGS - 0.8, ring))


def lip_colour(colour, d, x, strength):
    """Broad dark and pale bars across the lips, at the same places on both."""
    at = d + 0.8 * x
    bar = np.sin(2 * np.pi * (at / 0.56 + 0.75 * noise(at * 1.9, 0 * d, 33)))
    colour = mix(colour, (82, 62, 45), 0.62 * strength * step(0.10, 0.50, bar))
    return mix(colour, (212, 200, 164), 0.50 * strength * step(-0.40, -0.80, bar))


def paint_jaw(attrs):
    """Barred lip with a sheen on its roll, a crease under it, pale chin with a few dull marks."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.35, 1.9, 2.4, 2.85, 3.05, 3.5, 4.2, 5.0],
                  [(96, 74, 56), (150, 128, 94), (186, 168, 130), (178, 160, 124), (120, 100, 76), (178, 164, 132), (200, 189, 160), (212, 204, 182), (214, 208, 190)])
    colour = lip_colour(colour, d + 0.10, x, step(1.2, 1.5, k) * step(3.05, 2.7, k))
    marks = step(0.56, 0.66, noise(d * 4.2, t * 9, 6)) * step(3.0, 3.3, k) * step(4.9, 4.2, k)
    return mix(colour, (150, 128, 98), 0.32 * marks)


def paint_maxilla(attrs):
    """The plate: lighter along its middle, a dark edge above, broader and paler at its end."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    v = np.clip((upper - y) / np.interp(d, [0.5, 1.0, 1.7], [0.12, 0.24, 0.30]), 0, 1)
    colour = ramp(v, [0.0, 0.14, 0.42, 0.8, 1.0], [(96, 74, 52), (160, 134, 94), (198, 177, 134), (182, 160, 118), (112, 88, 64)])
    colour = lip_colour(colour, d, 0.9 * np.interp(d, [0.5, 1.1, 1.8], [0.45, 0.75, 0.85]), 0.55 * step(0.08, 0.2, v))
    border, luck, *_ = cells(d, y, 0.150, 51)
    return mix(colour, (92, 66, 44), 0.70 * step(0.030, 0.045, border) * (luck > 0.35) * step(1.0, 1.3, d))


def paint_eye(attrs):
    """Yellow iris with a bright ring round a large pupil, darker above, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(206, 172, 74), (186, 146, 54), (128, 96, 42)])
    colour = mix(colour, (96, 70, 38), 0.55 * (noise((angle / np.pi + 1) * 5, 0 * a, 71) > 0.58) * (radius > 0.72))
    colour = np.where((radius < 0.66)[..., None], (238, 206, 104), colour)
    colour = np.where((radius < 0.54)[..., None], (14, 16, 22), colour)
    colour = mix(colour, (40, 52, 70), 0.6 * (radius < 0.5) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.97)[..., None], (70, 52, 38), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.11)[..., None], (240, 242, 238), colour), radius <= 1.12


def paint_cirrus(a, b):
    """A little leaf of skin, broader at its frayed end."""
    u, v = a / CIRRUS[0] - 0.5, b / CIRRUS[1]
    half = np.interp(v, [0.0, 0.3, 0.7, 1.0], [0.28, 0.24, 0.48, 0.34])
    return ramp(v, [0.0, 0.4, 1.0], [(96, 74, 52), (146, 122, 86), (206, 194, 160)]), (np.abs(u) < half) & (v < 1.0 - 0.25 * (u > 0.15))


def paint_teeth(a, b):
    """Small teeth in a row with a few long pointed ones between them, on a narrow gum."""
    cell = 0.098  # four texels
    share = a / cell - np.floor(a / cell)
    long = paintkit.cell_random(np.floor(a / cell), 0 * a, 92)
    limit = np.where(long > 0.55, 1.0, 0.52) * np.clip(1 - np.abs(share - 0.5) / 0.46, 0, 1)
    up = b / TEETH[1]
    return ramp(up, [0.0, 0.16, 0.3, 1.0], [(196, 160, 146), (206, 176, 160), (236, 232, 216), (250, 248, 240)]), up <= np.maximum(0.20, limit + 0.16)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def fin_blotches(p, first, last):
    """The saddles of the back run on into the foot of the dorsal fin."""
    result = np.zeros(p.shape)
    for bd, _, long, _ in SADDLES:
        result = np.maximum(result, step(1.1, 0.7, np.abs(p - bd - 0.10) / long))
    return result * (p > first) * (p < last)


def paint_spines(m, p, q, fin):
    """Slender pale spines with free tips, barred dark; the membrane between them olive-brown with pale slanting streaks."""
    number = np.round(m.position * (SPINES - 1))
    colour = ramp(m.along, [0.0, 0.35, 0.7, 1.0], [(126, 104, 74), (134, 112, 80), (118, 97, 70), (102, 83, 62)])
    streak = np.sin(2 * np.pi * (p * 1.5 - q * 1.9 + 0.5 * noise(p * 2, q * 2, 61)))
    colour = mix(colour, (182, 166, 126), 0.50 * step(0.35, 0.65, streak))
    colour = mix(colour, DARK, 0.80 * step(0.45, 0.65, fin_blotches(p - 0.55 * m.along, 2.4, 7.6) * (1.10 - 0.55 * m.along) + 0.35 * (noise(p * 4, q * 5, 63) - 0.5)))
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.020, 0.013])) & (m.along <= 1.0)
    bar = np.sin(2 * np.pi * (m.along * 2.2 + 0.13 * number))
    spine = np.where((bar > -0.35)[..., None], FIN_PALE, (112, 88, 62))
    spine = np.where((m.along > 0.80)[..., None], (226, 220, 198), spine)
    colour = np.where(spines[..., None], mix(colour, spine, 0.86), colour)
    colour *= (1 - 0.22 * step(0.14, 0.0, m.along))[..., None]
    limit = np.interp(m.across, [0.0, 0.2, 0.55, 0.85, 1.0], [0.92, 0.84, 0.72, 0.68, 0.70])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, seed, base, edge, rows, bars=0.55, blotch=None, tips=(196, 188, 162), notch=0.05):
    """A soft-rayed fin: dark membrane, and rays crossed by slightly wavy rows of pale marks."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [base, base, edge, edge])
    colour *= (1 - 0.20 * step(0.12, 0.0, m.along) + 0.10 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    ray = (m.ray < 0.021) & m.inside
    wave = np.sin(2 * np.pi * (m.along * rows + 1.1 * noise(m.position * 5, 0 * p, seed + 1)))
    pale = step(-0.15, 0.25, wave)
    colour = mix(colour, FIN_PALE, bars * pale * np.where(ray, 1.0, 0.30))
    colour = mix(colour, (128, 106, 78), 0.40 * ray * (1 - pale))
    if blotch is not None:
        colour = mix(colour, DARK, 0.72 * step(0.45, 0.65, blotch * (1.15 - 0.9 * m.along) + 0.3 * (noise(p * 4, q * 5, seed + 2) - 0.5)))
    colour = mix(colour, tips, 0.55 * step(0.90, 0.96, m.along) * (ray | (m.ray < 0.03)))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_pectoral(m, p, q, fin):
    """The big fan: thick pale rays with dark bars that line up into bands, dark membrane, scalloped edge."""
    colour = ramp(m.along, [0.0, 0.14, 0.4, 0.75, 1.0], [(176, 158, 120), (150, 130, 98), (104, 84, 64), (84, 66, 52), (76, 60, 50)])
    thick = np.interp(m.along, [0.0, 0.3, 1.0], [0.020, 0.028, 0.034])
    ray = (m.ray < thick) & m.inside
    wave = np.sin(2 * np.pi * (m.along * 3.3 + 0.45 + 0.35 * noise(m.position * 4, 0 * p, 331) + 0.10 * (np.round(m.position * (PECTORAL_RAYS - 1)) % 2)))
    pale = step(-0.70, -0.35, wave) * step(1.02, 0.80, m.along)
    colour = mix(colour, ramp(m.along, [0.0, 0.5, 1.0], [(214, 202, 166), (208, 196, 162), (176, 160, 128)]), np.where(ray, 0.88, 0.16) * pale)
    colour = mix(colour, (112, 86, 62), 0.55 * ray * (1 - pale))
    notch = np.interp(m.position, [0.0, 0.5, 1.0], [0.05, 0.09, 0.16])
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across) ** 0.8)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, p, q, 281, (126, 104, 74), FIN_DARK, 3.4, blotch=fin_blotches(p - 0.6 * m.along, 7.0, 11)),
    "anal": lambda m, p, q, fin: paint_soft(m, p, q, 284, (164, 148, 118), (98, 82, 66), 2.2, tips=(214, 208, 190)),
    "caudal": lambda m, p, q, fin: paint_soft(m, p, q, 287, (108, 88, 66), (76, 61, 50), 4.4, bars=0.55, notch=0.03),
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_soft(m, p, q, 290, (166, 150, 120), (112, 94, 74), 3.0, tips=(214, 208, 190)),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["mouth"]
    depth = np.linspace(0, 1, MOUTH_DEPTH)
    colour[py:py + PATCH, px:px + MOUTH_DEPTH] = ramp(depth, [0.0, 0.25, 0.6, 1.0], [(204, 188, 166), (168, 148, 132), (92, 80, 76), (36, 32, 34)])
    alpha[py:py + PATCH, px:px + MOUTH_DEPTH] = True
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (58, 42, 36), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("eye", paint_eye), ("cirrus", lambda attrs: paint_cirrus(attrs[..., 0], attrs[..., 1])), ("teeth", lambda attrs: paint_teeth(attrs[..., 0], attrs[..., 1]))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, solid = painter(attrs)
        colour[mask], alpha[mask] = part[mask], solid[mask]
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

def animations():
    clips = {}
    sine = animkit.sine

    # Lying on the bottom: only the breath moves the jaw a trace, and the edges of the pectorals drift.
    idle = animkit.Clip(3.0, 30)
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, sine(phase)) ** 1.5, 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 1.6 * sine(phase, 1, 70), 0))
    clips["idle"] = idle

    # A short cruise just above the ground: a slow, strong beat of the hind body, the pectorals half laid back.
    swim = animkit.Clip(0.8, 20)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 8.0, 55), ("tail", 10.0, 105), ("caudal_fin", 12.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 5 * sine(phase, 1, 40)), s * (5 + 3 * sine(phase, 1, 130))))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.80, 1))
    swim.track("root", "position", lambda phase: (0, 0.30 + 0.04 * sine(phase, 2, 40), 0))
    clips["swim"] = swim

    # A powerful burst: the spines folded, the fans pressed to the body.
    dart = animkit.Clip(0.18, 12)
    animkit.yaw_wave(dart, [("body", -5.5, 0), ("rear", 14.0, 55), ("tail", 17.0, 105), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 31, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.55, 0.62, 1))
        dart.hold(f"pelvic_{side}", "rotation", (3, sign * 24, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.42, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    dart.hold("root", "position", (0, 0.30, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.24 + 0.45 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -16), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (7 + 13 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -28, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.hold("pectoral_right", "scale", (0.60, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 22 - 20 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
