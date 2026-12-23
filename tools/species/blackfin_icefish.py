"""Blackfin icefish (Chaenocephalus aceratus): model, texture and animations.

    python tools/species/blackfin_icefish.py            writes the three asset files
    python tools/species/blackfin_icefish.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the tip of the lower jaw to
the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y` above the ground the fish
stands on with its pelvic fins. Proportions are measured on three photographs of whole fish from the side and on
Regan's plate of 1913: head 33 % of the total length, middle of the eye at 17 %, greatest depth 15.5 %, tail
stalk 4 %, first dorsal fin from 33 to 41 %, second from 44 to 83 %, anal fin from 54 to 82 %, tail fin 12.5 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "blackfin_icefish"
WIDTH, HEIGHT = 512, 256
DENSITY = 56        # texels per unit: a texel is about 1.1 mm of fish
EYE_DENSITY = 84
LENGTH = 8.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

def lift(d):
    """A resting fish props the front of its body up on the pelvic fins. The shapes below are those of a level fish."""
    return 0.15 * step(4.40, 2.10, np.asarray(d, float))


# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.30, 1.490, 0.275, 0.560),
    (2.70, 1.515, 0.250, 0.575),
    (3.10, 1.480, 0.225, 0.550),
    (3.65, 1.365, 0.200, 0.480),
    (4.20, 1.225, 0.200, 0.395),
    (4.80, 1.085, 0.225, 0.315),
    (5.40, 0.960, 0.275, 0.245),
    (6.20, 0.810, 0.350, 0.165),
    (6.98, 0.725, 0.390, 0.105),
    (7.60, 0.740, 0.380, 0.070),
])
JOINTS = (3.65, 5.40, 6.98)         # body | rear | tail | caudal fin
AXIS = 0.556                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.030), (0.77, 0.150), (0.97, 0.360), (1.00, 0.600), (0.84, 0.840), (0.46, 0.972)]
TAIL_SHAPE = [(0.42, 0.035), (0.78, 0.160), (0.98, 0.370), (0.98, 0.620), (0.78, 0.850), (0.42, 0.970)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the profile of
# the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.260, 0.000, 0.850), (0.180, 0.000, 0.842), (0.110, 0.000, 0.815), (0.065, 0.000, 0.775), (0.045, 0.000, 0.725),
     (0.065, 0.000, 0.655), (0.150, 0.000, 0.690), (0.230, 0.000, 0.705)],
    [(0.320, 0.000, 0.864), (0.290, 0.125, 0.862), (0.225, 0.215, 0.832), (0.170, 0.268, 0.780), (0.150, 0.288, 0.722),
     (0.160, 0.274, 0.648), (0.230, 0.140, 0.685), (0.290, 0.000, 0.705)],
    [(0.700, 0.000, 0.960), (0.700, 0.145, 0.966), (0.690, 0.262, 0.915), (0.680, 0.335, 0.795), (0.670, 0.382, 0.700),
     (0.670, 0.368, 0.595), (0.690, 0.180, 0.645), (0.700, 0.000, 0.665)],
    [(1.060, 0.000, 1.120), (1.060, 0.135, 1.145), (1.050, 0.282, 1.095), (1.040, 0.385, 0.850), (1.030, 0.462, 0.665),
     (1.030, 0.450, 0.530), (1.050, 0.210, 0.590), (1.060, 0.000, 0.610)],
    # behind the corner of the mouth and the eye: the last points are the throat
    [(1.660, 0.000, 1.360), (1.660, 0.190, 1.385), (1.660, 0.395, 1.325), (1.660, 0.510, 0.940), (1.650, 0.560, 0.670),
     (1.600, 0.490, 0.430), (1.500, 0.260, 0.310), (1.440, 0.000, 0.290)],
    # edge of the preopercle
    [(2.060, 0.000, 1.440), (2.060, 0.220, 1.440), (2.070, 0.445, 1.325), (2.110, 0.575, 0.990), (2.120, 0.625, 0.690),
     (2.060, 0.545, 0.420), (1.880, 0.285, 0.295), (1.760, 0.000, 0.280)],
    # edge of the gill cover, drawn out into a blunt lobe
    [(2.400, 0.000, 1.500), (2.400, 0.230, 1.480), (2.450, 0.465, 1.340), (2.660, 0.590, 1.040), (2.680, 0.640, 0.720),
     (2.480, 0.565, 0.430), (2.200, 0.300, 0.290), (2.040, 0.000, 0.272)],
]
STEP = (0.0, 0.0, 0.030, 0.075, 0.095, 0.080, 0.035, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d) + lift(d)


def bot(d):
    return OUTLINE("bot", d) + lift(d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def placed(ring):
    return np.array([(x, y + lift(d), z(d)) for d, x, y in ring])


def rings():
    head = [placed(ring) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), 0.010 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.06, 0.11, 0.17, 0.21, 0.21, 0.17, 0.11, 0.06)
    return [
        *head,
        shoulder,
        section([3.06, 3.06, 3.08, 3.18, 3.20, 3.10, 2.94, 2.88], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.20, BODY_SHAPE),
        section(4.80, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(6.20, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 5, 6, 9, 12, 14
EYE = dict(d=1.350, y=1.085, radius=0.200)
EYE_RIM = 1.22  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (2, 121), "anal": (2, 188), "dorsal_1": (362, 172), "pectoral": (202, 121), "caudal": (292, 121),
          "pelvic": (2, 216), "jaw": (362, 121), "eye": (456, 2), "maxilla": (90, 216), "mouth": (456, 50), "gills": (456, 62)}
PATCH = 6  # side of the plain patch for the gill slit
MOUTH_DEPTH = 24  # texels from the lips to the throat


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 7
SOFT_RAYS = 38
ANAL_RAYS = 27
PECTORAL_RAYS = 19
PELVIC_RAYS = 5


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # A short, high and pointed sail: seven slender spines that lean back less and less.
    bases = np.linspace(2.62, 3.30, SPINES)
    lengths = [0.72, 0.82, 0.88, 0.89, 0.86, 0.80, 0.70]
    angles = np.radians(np.linspace(31, 10, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]

    def low_fin(first, last, count, heights, lean, edge, sign):
        bases, share = np.linspace(first, last, count), np.linspace(0, 1, count)
        lengths, angles = np.interp(share, *heights), np.radians(np.interp(share, [0, 1], lean))
        return [((b, float(edge(b))), (b + l * np.sin(a), float(edge(b)) + sign * l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    dorsal_2 = low_fin(3.54, 6.62, SOFT_RAYS, ([0.0, 0.08, 0.25, 0.6, 1.0], [0.40, 0.48, 0.49, 0.42, 0.28]), [30, 50], top, 1)
    anal = low_fin(4.30, 6.56, ANAL_RAYS, ([0.0, 0.10, 0.35, 0.7, 1.0], [0.20, 0.28, 0.32, 0.32, 0.27]), [58, 52], bot, -1)

    # Tail fin: a fan with a gently rounded edge.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.012, 0.20), (LENGTH - 0.050, 0.36), (LENGTH - 0.110, 0.47), (LENGTH - 0.190, 0.525), (LENGTH - 0.330, 0.520)], 7)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((7.02, AXIS + 0.150 * s), t) for s, t in zip(np.linspace(-1, 1, 13), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [22, -40]))
    reach = np.interp(share, [0.0, 0.08, 0.22, 0.42, 0.62, 0.82, 1.0], [1.08, 1.25, 1.35, 1.36, 1.26, 1.02, 0.74])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.30, -0.29, PECTORAL_RAYS), turn, reach)]
    # A long, stiff paddle, bent back a little towards its blunt tip.
    tips = [(0.95, 0.080), (1.06, 0.030), (1.08, -0.055), (1.01, -0.150), (0.84, -0.210)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.110, -0.095, PELVIC_RAYS), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 5, 6], embed=0.10, pad=0.025),
        "dorsal_2": Fin(dorsal_2, [0, 3, 12, 20, 28, 37], embed=0.10, pad=0.025),
        "anal": Fin(anal[::-1], [0, 5, 12, 20, 26], embed=0.10, pad=0.018),
        "caudal": Fin(caudal, [0, 2, 4, 6, 8, 10, 12], embed=0.12, pad=0.025),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15, 18], embed=0.10, pad=0.025),
        "pelvic": Fin(pelvic, [0, 2, 4], embed=0.10, pad=0.025),
    }


# The rays from which on a fin on the midline stands on the tail, whose bend it has to follow.
ON_TAIL = {"dorsal_2": 20, "anal": 12}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right paired fins: origin, direction of the base, of the middle ray and of the upper rays.
GROUND = 0.010
PECTORAL_ALONG = unit([0.56, -0.10, 0.82])
PELVIC_ALONG = unit([0.76, -0.385, 0.34])
PAIRED = {
    "pectoral": (np.array([0.510, 0.840, z(2.760)]), unit([0.02, 1.0, -0.12]), PECTORAL_ALONG, unit(np.cross(np.cross(PECTORAL_ALONG, [-0.50, 0.86, 0.10]), PECTORAL_ALONG))),
    "pelvic": (np.array([0.280, 0.465, z(2.240)]), unit([0.10, 0.05, -1.0]), PELVIC_ALONG, unit(np.cross(np.cross(PELVIC_ALONG, [0.10, 0.20, -1.0]), PELVIC_ALONG))),
}

# The lower jaw: a flat trough that opens in one piece. Ring 0 is again the profile on the plane of symmetry.
# Points: middle of the floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.190, 0.000, 0.610), (0.050, 0.000, 0.668), (0.000, 0.000, 0.605), (0.050, 0.000, 0.535), (0.150, 0.000, 0.510)],
    [(0.260, 0.000, 0.595), (0.145, 0.262, 0.665), (0.110, 0.298, 0.592), (0.165, 0.235, 0.515), (0.260, 0.000, 0.492)],
    [(0.700, 0.000, 0.515), (0.670, 0.350, 0.612), (0.655, 0.392, 0.525), (0.680, 0.310, 0.430), (0.710, 0.000, 0.400)],
    [(1.080, 0.000, 0.430), (1.050, 0.428, 0.545), (1.040, 0.470, 0.445), (1.060, 0.380, 0.350), (1.080, 0.000, 0.325)],
    [(1.560, 0.000, 0.340), (1.560, 0.480, 0.500), (1.580, 0.502, 0.430), (1.590, 0.390, 0.340), (1.560, 0.000, 0.282)],
]
JAW_PIVOT = np.array([0.0, 0.430 + float(lift(0)), z(1.420)])
GAPE = 28  # degrees of a strike: the long jaw nearly reaches the ground then

# The maxilla, the plate over the corner of the mouth: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.520, 0.700), (0.510, 0.610), 0.010), ((1.000, 0.640), (0.970, 0.495), 0.026), ((1.400, 0.560), (1.360, 0.415), 0.026)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side, which has to lie above the lip."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 5), range(0, LIP), sides=(1,)):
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


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.75, 0))
    body = model.bone("body", "root", (0, 0.80, z(2.7)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.62), z(2.62)))
    model.bone("dorsal_fin_2", "rear", (0, top(JOINTS[0]), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, bot(4.30), z(4.30)))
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
        """The lining of the mouth: creamy white, in shade only deep in the throat."""
        x, y = LAYOUT["mouth"]
        return [(x + 1 + np.clip((p[2] + LENGTH / 2 - 0.05) / 1.5, 0, 1) * (MOUTH_DEPTH - 2), y + 1 + min(abs(p[0]) / 0.5, 1) * 8) for p in points]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.25 if i == 0 else 0.0)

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
        reach = 0.04 + 0.42 * ring[:, 0].max()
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
            inside = (0, float(np.mean([(ring[1][1] + ring[4][1]) / 2 for ring in chin.rings[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 3)
    up = float(lift(0))
    lip = np.array([0.420, 0.515 + up, z(1.000)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.370, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        points = [p * (side, 1, 1) for p in (np.array([0.465, 0.420 + up, z(1.400)]), lip, folded)]
        jaw.add(points, inside_mouth(points), outward=(side, 0, 0), island="mouth")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        lip_at = np.interp(z(d), [ring[LIP, 2] for ring in loft.rings[:5]], [ring[LIP, 1] for ring in loft.rings[:5]])
        return np.array([wall(loft, d, max(y + up, lip_at + 0.012)) + out, y + up, z(d)]), plate_corner + np.array([(d - MAXILLA[0][1][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.06, 0, 0), p[1], p[2])
    last = len(MAXILLA) - 1
    plates = [([upper[i], upper[i + 1], lower[i + 1], lower[i]], (1, 0, 0)) for i in range(last)]
    plates += [([upper[i], upper[i + 1], sunk(upper[i + 1]), sunk(upper[i])], (0.2, 1, 0)) for i in range(last)]
    plates += [([upper[last], lower[last], sunk(lower[last]), sunk(upper[last])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward in plates:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)

    # Eyes: large, eight-sided and bulging, right under the edge of the skull, looking sideways and a little up.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 3), (3, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"] + up, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    rise = np.cross(back, normal)
    rise = rise if rise[1] > 0 else -rise
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * rise
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.035) for a in angles]
    bulge = [eye_point(EYE["radius"] * 0.96, a, 0.060) for a in angles]
    front = [eye_point(EYE["radius"] * 0.62, a, 0.105) for a in angles]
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
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.02, a, 0.075)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal", "dorsal_2", "anal"), without=("jaw",), tolerance=0.0125)
    # The jutting lower jaw makes the profile, so it stays, as a wedge of a few faces
    # that stands out a little from the closed jaw behind it.
    far = model.far["jaw"]
    stand_out = lambda point, side: (point * (1.06, 1, 1) + (0.012, -0.022, -0.012)) * (side, 1, 1)
    for i, j in ((0, 1), (1, 3), (3, 4)):
        for k, m in ((1, 3), (3, 4)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([stand_out(chin.rings[a][b], side) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        outward=(side * 0.6, -0.6, -0.5), island="jaw", mirrored=True)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


# How far the points of the foremost rings are pulled apart on the texture, in texels.
SNOUT_APART = [(-2.0, -9.0), (-1.0, -5.0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
CHIN_APART = [(0, 0), (0, 0), (0, 0), (0, 5.0), (-3.0, 12.0)]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The blood of an icefish carries no haemoglobin, so nothing on it is red or pink.

# The pale, slightly translucent ground and the dark bands, from the back to the belly.
GIRTH_STOPS = [0.00, 0.12, 0.28, 0.44, 0.58, 0.70, 0.80, 0.90, 1.00]
PALE = [(150, 148, 130), (164, 163, 146), (184, 185, 171), (199, 202, 192), (208, 212, 205), (217, 221, 216), (228, 231, 226), (238, 239, 234), (242, 242, 236)]
BAND = [(66, 58, 42), (72, 64, 46), (80, 72, 53), (90, 82, 62), (102, 95, 75), (124, 118, 99), (158, 154, 138), (206, 204, 192), (236, 235, 228)]
CREAM = (240, 236, 220)
DARK = (44, 38, 32)
INK = (30, 29, 33)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def line(d, y, points, half, soft=0.018):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# The dark cross-bands: middle on the back, half length on the back, how far round the girth they reach, and how
# far their lower end lies behind the upper one.
BANDS = [(2.66, 0.48, 0.66, 0.08), (3.80, 0.30, 0.70, -0.10), (4.82, 0.27, 0.72, -0.10), (5.72, 0.23, 0.76, -0.08), (6.58, 0.22, 0.84, -0.04)]


def banded(d, t):
    """Strength 0..1 of the bands: broad saddles that narrow down the flank and end in ragged blotches."""
    wobble = 0.16 * (noise(d * 2.3, t * 5, 21) - 0.5) + 0.07 * (noise(d * 6.5, t * 15, 22) - 0.5)
    result = np.zeros(d.shape)
    for middle, half, low, slant in BANDS:
        fall = np.clip(t / low, 0, 1.4)
        width = half * np.interp(fall, [0.0, 0.35, 0.60, 0.85, 1.05], [1.0, 0.84, 0.76, 0.56, 0.0])
        result = np.maximum(result, step(0.035, -0.055, np.abs(d - middle - slant * fall + wobble) - width) * step(1.05, 0.80, fall + wobble))
    return result


def upper_line(d):
    """Share of the girth at which the upper lateral line runs: close under the back."""
    return np.interp(d, [2.5, 3.2, 4.5, 6.0, 6.9], [0.200, 0.190, 0.185, 0.215, 0.300])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    y = y - lift(d)
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    colour = ramp(t + 0.05 * (noise(d * 2.2, t * 6, 2) - 0.5), GIRTH_STOPS, PALE)
    # A dusting of brown between the bands on the back, and soft clouds on the flank.
    dust = step(0.50, 0.74, noise(d * 3.6, arc * 4.2, 3)) * step(0.50, 0.20, t)
    colour = mix(colour, (116, 108, 84), 0.40 * dust)
    colour = mix(colour, (176, 180, 170), 0.35 * step(0.52, 0.72, noise(d * 2.0 + 5, arc * 3.0, 4)) * step(0.30, 0.45, t) * step(0.86, 0.70, t))
    # The muscles shimmer through the naked skin: faint zigzag lines.
    fold = np.interp(t, [0.0, 0.18, 0.40, 0.62, 0.90], [0.16, 0.0, 0.14, 0.0, 0.18])
    muscle = np.abs(((d + fold) / 0.165) % 1 - 0.5)
    colour *= (1 - 0.045 * (muscle > 0.38) * (d > 3.2) * (d < 6.9) * (t < 0.88))[..., None]

    strength = banded(d, t)
    band = ramp(t, GIRTH_STOPS, BAND) * (0.88 + 0.26 * noise(d * 5.5, arc * 5.5, 5))[..., None]
    colour = mix(colour, band, (0.92 - 0.10 * step(0.4, 0.7, t)) * strength)

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 5.96, 6.04, 7.0],
                        [0.93, 0.97, 0.98, 1.00, 0.99, 1.04, 1.02, 1.03, 0.94, 0.97, 0.93, 0.98, 1.00])[..., None]

    # Two fine lateral lines, rows of pale pores: one below the back, one along the middle of the hind body.
    pores = 0.55 + 0.45 * ((d * DENSITY / 4) % 1 < 0.5)
    upper = step(0.020, 0.009, np.abs(arc - upper_line(d) * girth)) * (d > 2.75) * (d < 6.75)
    lower = step(0.018, 0.008, np.abs(arc - 0.47 * girth)) * (d > 4.9) * (d < 7.0)
    colour *= (1 - 0.16 * step(0.034, 0.020, np.abs(arc - upper_line(d) * girth - 0.030)) * (d > 2.75) * (d < 6.75))[..., None]
    colour = mix(colour, (226, 224, 206), (0.85 - 0.30 * strength) * upper * pores)
    colour = mix(colour, (228, 228, 214), 0.55 * lower * pores)

    # A dark line where the fins stand on the body, and the end of the flesh takes over the colour of the fin.
    colour *= (1 - 0.25 * (arc < 0.045) * (d > 2.55) * (d < 6.65))[..., None]
    colour = mix(colour, (142, 136, 114), 0.75 * step(6.96, 7.12, d + 0.10 * (noise(d * 7, t * 9, 8) - 0.5)))
    # The white fleshy base of the pectoral, and the shadow under the gill cover.
    colour = mix(colour, (232, 232, 224), 0.75 * step(1.0, 0.6, np.hypot((d - 2.74) / 0.26, (y - 0.66) / 0.40)))
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * step(0.30, 0.02, behind) * step(1.9, 2.6, k) * step(6.8, 5.8, k))[..., None]

    head = paint_head(x, y, d, k, ring, t, arc)
    return mix(colour, head, 1.0 * (ring <= GILL_RING))


def paint_head(x, y, d, k, ring, t, arc):
    """Dark brown above, grey-brown and streaked on the cheek, the lower edge and the throat white."""
    crown = np.interp(d, [0.05, 0.34, 0.70, 1.06, 1.66, 2.06, 2.40], [0.82, 0.87, 0.97, 1.14, 1.38, 1.45, 1.50])
    floor = np.interp(d, [0.05, 0.70, 1.06, 1.60, 2.10, 2.70], [0.64, 0.58, 0.52, 0.42, 0.40, 0.40])
    fall = np.clip((crown - y) / (crown - floor), 0, 1.2)
    cloud = noise(d * 3.4, arc * 3.4, 11) - 0.5
    head = ramp(fall + 0.20 * cloud, [0.0, 0.16, 0.36, 0.56, 0.74, 0.90, 1.04],
                [(98, 90, 72), (102, 94, 76), (122, 115, 97), (150, 146, 130), (176, 174, 161), (214, 214, 206), (242, 242, 236)])
    # Marbled above in two tones of brown, with pale streaks that run lengthwise over the snout.
    marble = 0.65 * noise(d * 5.0, arc * 6.5, 12) + 0.35 * noise(d * 12, arc * 15, 15)
    head = mix(head, (62, 54, 41), 0.72 * step(0.50, 0.62, marble) * step(0.62, 0.28, fall))
    head = mix(head, (142, 136, 116), 0.42 * step(0.42, 0.30, marble) * step(0.62, 0.28, fall))
    streaks = step(0.56, 0.72, noise(d * 2.3 + 0.8 * y, (y + 0.10 * d) * 13, 13)) * step(1.35, 1.05, d) * step(0.18, 0.34, fall)
    head = mix(head, (204, 201, 185), 0.55 * streaks)
    # The bony ridges from the eyes to the tip of the snout, light along their edge, and the hollow between them.
    ridge = np.abs(x - np.interp(d, [0.15, 0.70, 1.06, 1.60, 2.30], [0.10, 0.145, 0.150, 0.200, 0.235]))
    above = step(2.05, 1.7, k) * step(0.10, 0.30, d) * step(2.4, 2.0, d)
    head = mix(head, (158, 151, 130), 0.55 * step(0.034, 0.012, ridge) * above)
    head = mix(head, (66, 58, 45), 0.42 * step(0.085, 0.030, x) * above)
    side = step(1.6, 2.3, k)
    # The broad dark patch on the cheek behind and below the eye, and a dark bar before it down to the mouth.
    cheek = step(1.10, 0.72, np.hypot((d - 1.74 - 0.20 * (0.85 - y)) / 0.24, (y - 0.83) / 0.23) + 0.55 * cloud)
    head = mix(head, (74, 65, 51), 0.68 * cheek * side)
    head = mix(head, (84, 74, 57), 0.45 * line(d, y, [(1.18, 0.98), (0.98, 0.80), (0.86, 0.72)], 0.030, 0.05) * side)

    # Relief. A light edge and a shadow under each fold of bone.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (62, 54, 42), 0.50 * step(1.50, 1.22, socket) * side)
    head = mix(head, (188, 184, 166), 0.45 * line(d, y, [(1.12, 0.90), (1.32, 0.825), (1.56, 0.87)], 0.012, 0.03) * side)
    edge = ring - PREOPERCLE
    low = step(2.4, 3.0, k)
    head = mix(head, (214, 211, 196), 0.45 * low * step(-0.22, -0.08, edge) * (edge < 0))
    head *= (1 - 0.32 * low * (edge >= 0) * step(0.26, 0.04, edge))[..., None]
    # The gill cover: dark ribs that fan out from its upper corner, a bright soft hem, then the slit.
    cover = step(0.10, 0.22, edge) * step(0.98, 0.80, edge)
    angle = np.arctan2(y - 1.06, d - 1.98)
    head = mix(head, (76, 67, 52), 0.52 * cover * step(0.25, 0.60, np.sin(angle * 11.0 + 0.6)) * step(1.6, 2.2, k) * step(0.98, 0.72, fall) * step(1.9, 2.4, k))
    head = mix(head, CREAM, 0.80 * step(0.80, 0.88, edge) * step(2.5, 3.1, k))
    # nostril
    head = mix(head, DARK, 0.85 * step(0.040, 0.024, np.hypot(d - 0.86, y - 0.955)) * (k > 1.0))
    # The nape already wears the first band, which runs up to the crown.
    nape = step(2.12, 2.42, d + 0.6 * cloud) * step(3.3, 2.3, k)
    head = mix(head, (70, 62, 45), 0.90 * nape)

    # Upper lip: a dark crease above a pale roll, dark at its lower edge.
    jaw = step(1.42, 1.15, d) * (k <= LIP + 0.01)
    lip = ramp(k, [3.9, 4.1, 4.35, 4.75, 5.0], [(70, 61, 48), (122, 114, 95), (184, 180, 162), (170, 165, 146), (78, 68, 54)])
    lip = mix(lip, (98, 88, 70), 0.55 * step(0.55, 0.70, noise(d * 6 + 2 * x, 0 * d, 14)))
    head = mix(head, lip, 0.90 * jaw * step(3.85, 4.0, k))
    return head * np.interp(k, [0.0, 0.9, 1.1, 2.0], [0.96, 1.03, 1.02, 0.97])[..., None]


def paint_jaw(attrs):
    """White like the throat, the lip rimmed with grey-brown."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.60, 2.0, 2.35, 3.0, 4.0],
                  [(88, 78, 62), (150, 143, 124), (206, 204, 190), (224, 223, 212), (206, 205, 194), (234, 234, 226), (242, 242, 236)])
    colour = mix(colour, (122, 113, 93), 0.50 * step(0.55, 0.72, noise(d * 5.0 + 2 * x, 0 * d, 6)) * step(2.6, 1.9, k))
    # the two folds of the throat
    return colour * (1 - 0.07 * step(0.10, 0.04, np.abs(k - 3.4)) * step(0.5, 0.8, d))[..., None]


def paint_maxilla(attrs):
    """The plate: pale along its middle, a dark edge above and below."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.0, 0.16, 0.40, 0.72, 1.0], [(78, 69, 54), (142, 135, 116), (206, 203, 188), (184, 179, 162), (98, 89, 72)])
    colour = mix(colour, (102, 92, 73), 0.55 * step(0.55, 0.70, noise(d * 6 + 0.9, 0 * d, 14)))
    return mix(colour, (222, 220, 206), 0.5 * step(1.24, 1.34, d) * step(0.1, 0.3, v))


def paint_eye(attrs):
    """A grey silver eye with a thin golden ring round a large blue-black pupil; the skin of the socket round it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(190, 192, 184), (158, 160, 152), (108, 104, 92)])
    colour = mix(colour, (104, 101, 90), 0.45 * (noise((angle / np.pi + 1) * 5, 0 * a, 71) > 0.60) * (radius > 0.70))
    colour = np.where((radius < 0.66)[..., None], (204, 182, 116), colour)
    colour = np.where((radius < 0.58)[..., None], (16, 20, 32), colour)
    colour = mix(colour, (46, 62, 92), 0.7 * (radius < 0.54) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.96)[..., None], ramp(b, [-1.2, 0.2, 1.2], [(150, 145, 128), (92, 82, 65), (66, 57, 44)]), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (244, 246, 244), colour), np.ones(a.shape, bool)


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
    """The fin that gives the fish its name: black membrane, scalloped between slender spines with free tips."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(52, 49, 48), (36, 35, 39), (28, 27, 32), (24, 24, 28)])
    colour = mix(colour, (62, 60, 62), 0.45 * step(0.55, 0.72, noise(p * 6 - q * 3, q * 5, 61)))
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.017, 0.010])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(108, 103, 92), (92, 88, 82), (150, 146, 132)]), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.55, 0.85, 1.0], [0.97, 0.90, 0.82, 0.83, 0.88])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_low(m, p, q, seed, membrane, ray, dark):
    """A long low fin: a glassy membrane, painted pale, with a fine dark ray every few texels."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], membrane)
    colour = mix(colour, (90, 82, 64), 0.55 * dark)
    rays = (m.ray < 0.0125) & m.inside
    colour = np.where(rays[..., None], mix(np.broadcast_to(np.array(ray, float), colour.shape), DARK, 0.35 * dark), colour)
    colour *= (1 - 0.20 * step(0.16, 0.0, m.along))[..., None]
    colour = mix(colour, (232, 231, 218), 0.55 * step(0.86, 0.94, m.along))
    return colour, m.inside & (m.along <= 1 - 0.10 * np.sin(np.pi * m.across) ** 0.8)


def paint_dorsal_2(m, p, q, fin):
    dark = np.zeros(p.shape)
    for middle, half, _, _ in BANDS:
        dark = np.maximum(dark, step(1.15, 0.75, np.abs(p - 0.40 * m.along - middle) / half) * (1 - 0.65 * np.clip(m.along, 0, 1)))
    return paint_low(m, p, q, 281, [(166, 162, 142), (184, 183, 166), (170, 168, 152)], (122, 116, 97), dark)


def fan_colour(m, stops, membrane, ray, half):
    """A fan of dark rays with paler skin between them; every ray forks towards the edge."""
    colour = ramp(m.along, stops, membrane)
    rays = (m.ray < half) & m.inside
    fork = (np.abs(m.across - 0.5) * m.gap < 0.012) & (m.along > 0.62) & m.inside
    colour = np.where((rays | fork)[..., None], ramp(m.along, stops, ray), colour)
    return colour


def paint_caudal(m, p, q, fin):
    colour = fan_colour(m, [0.0, 0.35, 0.8, 1.0], [(178, 174, 153), (186, 183, 165), (164, 160, 142), (138, 133, 116)],
                        [(148, 142, 121), (142, 136, 117), (124, 118, 101), (108, 102, 87)], 0.014)
    colour = mix(colour, (76, 68, 52), 0.55 * step(0.62, 0.20, m.along + 0.35 * noise(p * 5, q * 5, 287)) * step(0.55, 0.30, np.abs(m.position - 0.5)))
    colour = mix(colour, (206, 203, 186), 0.50 * step(0.93, 0.97, m.along))
    return colour, m.inside & (m.along <= 1 - 0.035 * np.sin(np.pi * m.across))


def paint_pectoral(m, p, q, fin):
    """The big dusky fans: dark membrane, paler rays, light at the fleshy base."""
    stops = [0.0, 0.10, 0.32, 0.75, 1.0]
    colour = ramp(m.along, stops, [(218, 217, 207), (166, 162, 147), (116, 111, 99), (98, 93, 84), (102, 97, 87)])
    rays = (m.ray < 0.013) & m.inside
    colour = np.where(rays[..., None], ramp(m.along, stops, [(226, 225, 215), (186, 182, 167), (150, 145, 131), (134, 129, 116), (138, 133, 120)]), colour)
    colour = mix(colour, (132, 127, 113), 0.35 * step(0.55, 0.75, noise(p * 3.2, q * 3.2, 331)) * ~rays)
    colour = mix(colour, (198, 195, 180), 0.60 * step(0.955, 0.98, m.along))
    notch = np.interp(m.position, [0.0, 0.5, 1.0], [0.03, 0.05, 0.10])
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across) ** 0.8)


def paint_pelvic(m, p, q, fin):
    """A stiff pale paddle with dusky skin between its few thick rays and a creamy tip."""
    stops = [0.0, 0.2, 0.6, 0.80, 0.88, 1.0]
    colour = ramp(m.along, stops, [(216, 215, 205), (164, 159, 144), (146, 140, 125), (166, 160, 142), (228, 221, 194), (240, 234, 208)])
    rays = (m.ray < 0.019) & m.inside
    colour = np.where(rays[..., None], ramp(m.along, stops, [(232, 231, 222), (208, 205, 192), (192, 188, 172), (206, 201, 182), (238, 232, 208), (244, 239, 216)]), colour)
    return colour, m.inside & (m.along <= 1.0)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": paint_dorsal_2,
    "anal": lambda m, p, q, fin: paint_low(m, p, q, 284, [(214, 214, 204), (204, 203, 190), (188, 186, 172)], (162, 158, 142), np.zeros(p.shape)),
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": paint_pelvic,
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    # The mouth is creamy white inside, with a rim of fine teeth and shade only in the throat.
    px, py = LAYOUT["mouth"]
    depth, across = np.meshgrid(np.linspace(0, 1, MOUTH_DEPTH), np.linspace(0, 1, 10))
    lining = ramp(depth, [0.0, 0.3, 0.7, 1.0], [(238, 233, 214), (230, 224, 205), (206, 200, 182), (150, 145, 130)])
    lining *= (1 - 0.12 * step(0.35, 0.0, across))[..., None]
    colour[py:py + 10, px:px + MOUTH_DEPTH], alpha[py:py + 10, px:px + MOUTH_DEPTH] = lining, True
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (176, 170, 152), True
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

    # Standing on the bottom on its pelvic fins: a slow breath moves jaw and body, the fans drift, the tail barely stirs.
    idle = animkit.Clip(3.0, 30)
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, sine(phase)) ** 1.5, 0, 0))
    idle.rotate("body", lambda phase: (0.5 * sine(phase, 1, 50), 0, 0))
    idle.rotate("rear", lambda phase: (-0.5 * sine(phase, 1, 50), 0.8 * sine(phase, 1, 90), 0))
    idle.rotate("tail", lambda phase: (0, 1.4 * sine(phase, 1, 140), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.8 * sine(phase, 1, 190), 0))
    for side, sign in sides:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 5.0 * sine(phase, 1, 70), s * 3.0 * sine(phase, 1, 160)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (-0.5 * sine(phase, 1, 50), 0, 0))
    clips["idle"] = idle

    # A slow cruise: the big fans row, the hind body follows with one lazy beat a second, the props are laid back.
    swim = animkit.Clip(1.0, 24)
    for bone, amplitude, lag, pitch in (("body", -2.0, 0, 3.0), ("rear", 5.5, 55, -3.0), ("tail", 8.0, 105, 0.0), ("caudal_fin", 10.0, 160, 0.0)):
        swim.rotate(bone, lambda phase, a=amplitude, l=lag, p=pitch: (p, a * sine(phase, 1, l), 0))
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (12 * sine(phase, 1, 110), s * (4 + 24 * sine(phase, 1, 20)), s * (4 + 9 * sine(phase, 1, 110))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (21.5, s * (52.2 + 2 * sine(phase, 1, 60)), s * 47.0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.72, 1))
    swim.track("root", "position", lambda phase: (0, 0.35 + 0.03 * sine(phase, 1, 40), 0))
    clips["swim"] = swim

    # A burst: the black sail folded, the fans pressed to the body.
    dart = animkit.Clip(0.25, 12)
    for bone, amplitude, lag, pitch in (("body", -5.0, 0, 3.0), ("rear", 12.0, 55, -3.0), ("tail", 16.0, 105, 0.0), ("caudal_fin", 18.0, 160, 0.0)):
        dart.rotate(bone, lambda phase, a=amplitude, l=lag, p=pitch: (p, a * sine(phase, 1, l), 0))
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 29, 0))
        dart.hold(f"pectoral_{side}", "position", (-sign * 0.075, 0, 0))
        dart.hold(f"pectoral_{side}", "scale", (1, 0.62, 1))
        dart.hold(f"pelvic_{side}", "rotation", (26.9, sign * 56.7, sign * 55.4))
    dart.hold("dorsal_fin_1", "scale", (1, 0.32, 1))
    dart.hold("root", "position", (0, 0.35, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: bursts in which head and tail lift and slap back, then a pause with a
    # twitch, gasping all the while.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.12 + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -15), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 11 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -30, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))
    flop.hold("pelvic_left", "scale", (0.25, 1, 1))
    flop.hold("pectoral_right", "scale", (0.70, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 20 - 18 * max(0.0, curl(phase)), 0))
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
