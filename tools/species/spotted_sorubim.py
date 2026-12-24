"""Spotted sorubim, pintado or surubi (Pseudoplatystoma corruscans): model, texture and animations.

    python tools/species/spotted_sorubim.py            writes the three asset files
    python tools/species/spotted_sorubim.py --layout   writes a texture that shows the layout instead

A fish of 90 cm total length at real size: 16 units to the block, so 14.4 units from the upper lip to the
tips of the tail fin; the whiskers do not count. Lengths below are `d`, units behind the lip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of fish lying on
their side and seen from above: eye at 17 % of the total length, edge of the gill cover at 34 %, dorsal fin
from 42 to 49 %, pelvic fins at 52 %, adipose and anal fin from 73 to 82 %, tail stalk 6 % deep; body 15.5 %
deep and as wide, the snout 9 % wide close behind its tip.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "spotted_sorubim"
WIDTH, HEIGHT = 512, 256
DENSITY = 36        # texels per unit: a texel is about 1.7 mm of fish
EYE_DENSITY = 64
LENGTH = 14.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (4.40, 2.265, 0.230, 1.120),
    (5.10, 2.360, 0.215, 1.115),
    (6.05, 2.430, 0.200, 1.080),
    (7.10, 2.400, 0.200, 0.985),
    (8.30, 2.285, 0.265, 0.840),
    (9.40, 2.130, 0.420, 0.670),
    (10.50, 1.965, 0.640, 0.500),
    (11.10, 1.880, 0.780, 0.405),
    (11.75, 1.810, 0.915, 0.310),
    (12.55, 1.810, 0.960, 0.170),
    (13.20, 1.810, 0.960, 0.170),
])
JOINTS = (8.30, 11.75, 12.55)       # body | rear | tail | caudal fin
AXIS = 1.385                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The front is a broad barrel with a flat
# belly, the tail an upright oval.
FRONT_SHAPE = np.array([(0.42, 0.035), (0.76, 0.158), (0.935, 0.355), (1.00, 0.600), (0.935, 0.800), (0.735, 0.935), (0.38, 0.993)])
TAIL_SHAPE = np.array([(0.42, 0.050), (0.75, 0.175), (0.95, 0.370), (1.00, 0.570), (0.90, 0.765), (0.67, 0.915), (0.35, 0.982)])
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry: from there the snout sweeps round to the sides, broad and
# nearly square like a shovel. On rings 0 to 4 the upper jaw has a crease (4), a rolled lip (5) and the lip's
# lower edge (6), then the palate. The skull is flat between the points 1; the slope between 2 and 3 carries the eye.
HEAD = [
    [(0.480, 0.000, 1.395), (0.330, 0.000, 1.350), (0.190, 0.000, 1.275), (0.090, 0.000, 1.170), (0.030, 0.000, 1.045),
     (0.000, 0.000, 0.935), (0.060, 0.000, 0.820), (0.350, 0.000, 0.860), (0.550, 0.000, 0.880)],
    [(0.520, 0.000, 1.405), (0.440, 0.235, 1.380), (0.290, 0.360, 1.290), (0.165, 0.440, 1.165), (0.085, 0.470, 1.030),
     (0.050, 0.478, 0.920), (0.100, 0.450, 0.810), (0.380, 0.230, 0.860), (0.570, 0.000, 0.880)],
    [(0.740, 0.000, 1.460), (0.670, 0.320, 1.430), (0.520, 0.510, 1.325), (0.360, 0.640, 1.165), (0.265, 0.688, 1.005),
     (0.220, 0.698, 0.890), (0.255, 0.660, 0.785), (0.480, 0.330, 0.850), (0.640, 0.000, 0.880)],
    [(1.100, 0.000, 1.555), (1.050, 0.390, 1.520), (0.940, 0.630, 1.390), (0.800, 0.760, 1.185), (0.700, 0.800, 0.985),
     (0.640, 0.805, 0.860), (0.655, 0.760, 0.755), (0.730, 0.370, 0.820), (0.800, 0.000, 0.850)],
    [(1.780, 0.000, 1.725), (1.750, 0.500, 1.690), (1.690, 0.760, 1.530), (1.600, 0.870, 1.220), (1.470, 0.905, 0.960),
     (1.360, 0.890, 0.800), (1.330, 0.830, 0.700), (1.330, 0.400, 0.760), (1.330, 0.000, 0.790)],
    # behind the corner of the mouth: the last points are the throat
    [(2.950, 0.000, 1.990), (2.920, 0.570, 1.945), (2.860, 0.885, 1.755), (2.780, 0.995, 1.370), (2.600, 1.030, 1.000),
     (2.250, 0.975, 0.690), (1.880, 0.840, 0.500), (1.640, 0.450, 0.400), (1.520, 0.000, 0.385)],
    # the cheek, then the bulge of the gill cover, then its edge, which runs forward below
    [(3.750, 0.000, 2.140), (3.720, 0.580, 2.095), (3.660, 0.930, 1.895), (3.580, 1.075, 1.440), (3.420, 1.110, 0.990),
     (3.120, 1.070, 0.620), (2.760, 0.905, 0.390), (2.480, 0.490, 0.300), (2.340, 0.000, 0.290)],
    [(4.420, 0.000, 2.265), (4.390, 0.560, 2.215), (4.340, 0.935, 2.000), (4.400, 1.105, 1.500), (4.380, 1.155, 1.000),
     (4.100, 1.115, 0.590), (3.700, 0.955, 0.345), (3.360, 0.525, 0.250), (3.180, 0.000, 0.240)],
    [(4.720, 0.000, 2.308), (4.700, 0.545, 2.255), (4.650, 0.930, 2.030), (4.850, 1.095, 1.530), (4.960, 1.135, 1.000),
     (4.720, 1.100, 0.570), (4.300, 0.945, 0.325), (3.900, 0.530, 0.236), (3.700, 0.000, 0.228)],
]
STEP = (0.0, 0.0, 0.010, 0.065, 0.085, 0.080, 0.060, 0.025, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    points = []
    for i, d in enumerate(ds):
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 6.5) / 4.5, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.012 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.12, 0.18, 0.28, 0.38, 0.42, 0.38, 0.28, 0.18, 0.12)
    return [
        *head,
        shoulder,
        section([5.40, 5.40, 5.42, 5.50, 5.54, 5.46, 5.30, 5.12, 5.06]),
        section([6.05, 6.05, 6.05, 6.08, 6.10, 6.08, 6.02, 5.96, 5.94]),
        section(7.10),
        section(JOINTS[0]),
        section(9.40),
        section(10.50),
        section(11.10),
        section(JOINTS[1]),
        section(12.15),
        section(JOINTS[2]),
        end,
    ]


MOUTH, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 8, 13, 17, 19
EYE = dict(d=2.360, y=1.475, radius=0.140)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 1), "caudal": (1, 158), "dorsal": (84, 158), "pectoral": (166, 158), "pelvic": (238, 158), "anal": (302, 158), "adipose": (300, 204),
          "jaw": (372, 158), "eye": (470, 158), "long": (372, 238), "short": (372, 247), "mouth": (470, 184), "gills": (480, 184), "fold": (490, 184)}
FOLD = 20  # length of the strip from the throat's edge into the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # The dorsal fin: a spine that leans back and six soft rays, each shorter than the one before; the edge behind is a little hollow.
    tips = [(6.98, 3.92), (7.20, 3.80), (7.35, 3.58), (7.46, 3.34), (7.56, 3.10), (7.66, 2.88), (7.74, 2.68)]
    dorsal = [((b, float(top(b))), t) for b, t in zip(np.linspace(6.05, 7.12, 7), tips)]
    # The adipose fin: a thick rounded leaf, free behind.
    tips = along_contour([(10.86, 2.10), (11.10, 2.24), (11.40, 2.33), (11.68, 2.34), (11.88, 2.25), (11.94, 2.11), (11.84, 1.98)], 9)
    adipose = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(10.52, 11.55, 9), tips)]
    tips = along_contour([(11.28, 0.28), (11.52, 0.17), (11.80, 0.13), (12.05, 0.20), (12.18, 0.34), (12.16, 0.58), (12.04, 0.78)], 9)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(10.52, 11.68, 9), tips)]

    # Tail fin: deeply forked, both lobes broad with a blunt point.
    half = [(13.46, 0.0), (13.58, 0.18), (13.80, 0.38), (14.06, 0.60), (14.24, 0.84), (14.36, 1.06), (LENGTH, 1.24), (14.12, 1.33), (13.70, 1.20)]
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((12.60, AXIS + 0.41 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.72, 0.30), (1.78, 0.16), (1.70, -0.10), (1.50, -0.38), (1.22, -0.62), (0.92, -0.76), (0.64, -0.70)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.24, -0.24, 11), tips)]
    tips = along_contour([(1.16, 0.32), (1.34, 0.22), (1.40, 0.02), (1.32, -0.22), (1.12, -0.42), (0.86, -0.50), (0.60, -0.42)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.15, -0.15, 7), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 1, 2, 4, 6], embed=0.14),
        "adipose": Fin(adipose, [0, 2, 4, 6, 8], embed=0.08),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 8], embed=0.14),
        "caudal": Fin(caudal, [0, 1, 2, 4, 6, 8, 10, 12, 14, 15, 16], embed=0.16),
        "pectoral": Fin(pectoral, [0, 2, 4, 6, 8, 10], embed=0.12),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], embed=0.14),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.940, 0.500, z(5.02)])
PECTORAL_ALONG = unit([0.70, -0.08, 0.70])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 0.50, -0.66]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.450, 0.385, z(7.50)])
PELVIC_ALONG = unit([0.52, -0.10, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.42, -0.55]), PELVIC_ALONG))

# The lower jaw: a shallow trough, a little shorter than the upper one. Ring 0 is again the profile on the
# plane of symmetry. Points: middle of the floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.550, 0.000, 0.700), (0.260, 0.000, 0.830), (0.150, 0.000, 0.740), (0.190, 0.000, 0.635), (0.320, 0.000, 0.545), (0.580, 0.000, 0.465)],
    [(0.600, 0.000, 0.690), (0.310, 0.420, 0.820), (0.210, 0.445, 0.730), (0.250, 0.420, 0.620), (0.390, 0.310, 0.525), (0.640, 0.000, 0.450)],
    [(0.740, 0.000, 0.660), (0.460, 0.600, 0.795), (0.390, 0.642, 0.700), (0.430, 0.612, 0.585), (0.570, 0.440, 0.475), (0.780, 0.000, 0.420)],
    [(1.000, 0.000, 0.620), (0.800, 0.705, 0.765), (0.770, 0.758, 0.660), (0.810, 0.722, 0.535), (0.920, 0.500, 0.425), (1.060, 0.000, 0.392)],
    [(1.400, 0.000, 0.580), (1.290, 0.770, 0.705), (1.270, 0.826, 0.600), (1.300, 0.790, 0.475), (1.360, 0.520, 0.390), (1.440, 0.000, 0.368)],
    [(2.150, 0.000, 0.560), (2.060, 0.730, 0.620), (2.060, 0.750, 0.580), (2.060, 0.710, 0.530), (2.020, 0.480, 0.450), (1.920, 0.000, 0.405)],
]
JAW_CENTRES = [(ring[1][2] + ring[5][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.660, z(1.66)])
GAPE = 32  # degrees of a wide strike

# The whiskers of the right side: points d, x, y along each and how thick it is there. The first pair sits
# above the corner of the upper lip and reaches back to the pectoral fins when it is laid along the body.
LONG = [(0.62, 0.74, 0.960, 0.088), (0.22, 1.30, 0.990, 0.078), (-0.06, 2.00, 0.880, 0.070), (-0.08, 2.75, 0.660, 0.062),
        (0.22, 3.45, 0.400, 0.054), (0.80, 4.00, 0.180, 0.044), (1.50, 4.32, 0.060, 0.026)]
CHIN = [[(1.16, 0.60, 0.470, 0.066), (0.98, 1.05, 0.320, 0.058), (0.94, 1.65, 0.150, 0.050), (1.16, 2.25, 0.060, 0.042), (1.62, 2.75, 0.050, 0.024)],
        [(0.84, 0.30, 0.460, 0.060), (0.52, 0.50, 0.310, 0.052), (0.28, 0.85, 0.140, 0.044), (0.18, 1.35, 0.050, 0.024)]]
LONG_AT = np.array([LONG[0][1], LONG[0][2], z(LONG[0][0])])
CHIN_AT = np.array([0.45, 0.47, z(1.00)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.08 * loft.density)


BARBEL_SIZE = (92, 6)


def tube(mesh, line, island, side, picks=None):
    """A whisker: a three-sided tube that thins out to a point. Its texture runs from the root (left) to the tip."""
    line = np.array(line, float)
    share = np.linspace(0, 1, len(line))
    if picks is not None:
        line, share = line[picks], share[picks]
    centres = np.stack([line[:, 1] * side, line[:, 2], z(line[:, 0])], axis=1)
    around = []
    for i, centre in enumerate(centres):
        way = unit(centres[min(i + 1, len(centres) - 1)] - centres[max(i - 1, 0)])
        right = unit(np.cross(way, (0, 1, 0)))
        up = np.cross(right, way)
        radius = line[i, 3] * 0.62  # a triangle looks thinner than the circle around it
        around.append([centre + radius * (np.cos(a) * up + np.sin(a) * right) for a in np.radians([0, 120, 240])])
    x, y = LAYOUT[island]
    for i in range(len(centres) - 1):
        middle = (centres[i] + centres[i + 1]) / 2
        u, v = x + 1 + share[i] * BARBEL_SIZE[0], x + 1 + share[i + 1] * BARBEL_SIZE[0]
        for k in range(3):
            m = (k + 1) % 3
            row = y + 1 + 2 * k
            mesh.add([around[i][k], around[i + 1][k], around[i + 1][m], around[i][m]], [(u, row + 0.2), (v, row + 0.2), (v, row + 1.8), (u, row + 1.8)],
                     inside=middle, island=island, mirrored=True)


FAR_TOLERANCE = 0.0075


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.30, 0))
    body = model.bone("body", "root", (0, 1.30, z(5.4)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(6.05), z(6.05)))
    model.bone("dorsal_fin_2", "rear", (0, top(10.52), z(10.52)))
    model.bone("anal_fin", "rear", (0, bot(10.52), z(10.52)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "body", PELVIC_ORIGIN), ("barbel", "body", LONG_AT), ("chin_barbels", "jaw", CHIN_AT)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.5 if i == 0 else 0.2 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            uvs, name = patch("mouth"), "mouth"
            if i == MOUTH - 1:          # its edge at the throat is skin: it shows as a line behind the closed jaw
                (left, high), name = LAYOUT["fold"], "fold"
                uvs = [(left + 1.5, high + FOLD - 1.5), (left + 1.5, high + 0.5), (left + PATCH - 1.5, high + 0.5), (left + PATCH - 1.5, high + FOLD - 1.5)]
            mesh.add(points, uvs, outward=(0, -1, -0.3), island=name)
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.08 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.4 if i == 0 else 0.15 if i < 3 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.745, 0.735, z(1.05)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.70, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.79, 0.62, z(1.62)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Eyes: a low eight-sided dome on the slope under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((4, 2), (5, 2), (5, 3), (4, 3))])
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
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.062) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Whiskers.
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.mesh(f"barbel_{name}"), LONG, "long", side)
        for line in CHIN:
            tube(model.mesh(f"chin_barbels_{name}"), line, "short", side)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The adipose fin is a fleshy wedge: two sheets, apart at the base and joined along the edge.
    fatty, thick_fin = parts["adipose"], model.mesh("dorsal_fin_2")
    for side in (1, -1):
        for quad in fatty.quads():
            points = [(side * thick, q, z(p)) for (p, q), thick in zip(quad, (0.10, 0.10, 0.0, 0.0))]
            thick_fin.add(points, [fatty.pixel(pq, DENSITY, LAYOUT["adipose"]) for pq in quad], outward=(side, 0, 0), island="adipose", attrs=[tuple(pq) for pq in quad], mirrored=side < 0)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",),
                  without=("jaw", "chin_barbels_left", "chin_barbels_right"), tolerance=FAR_TOLERANCE)
    # The chin is deeper than `add_far` makes one from the throat: a simple one from the jaw itself.
    simple = model.far["jaw"] = Mesh()
    for i, j in ((0, 2), (2, 5)):
        for k, m in ((1, 4), (4, 5)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                simple.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                           inside=(0, 0.62, z(1.3)), island="jaw", mirrored=True)
    for side, name in ((1, "right"), (-1, "left")):
        mesh = model.far[f"barbel_{name}"] = Mesh()
        tube(mesh, LONG, "long", side, picks=[0, 3, 6])
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the middle of the back (0) to the middle of the belly (1): slate with a touch of olive, paling to white.
GROUND = ([0.00, 0.10, 0.22, 0.34, 0.44, 0.54, 0.64, 0.80, 1.00],
          [(60, 63, 63), (67, 71, 70), (80, 86, 85), (112, 120, 119), (170, 177, 174), (226, 229, 224), (250, 250, 244), (253, 252, 245), (246, 244, 235)])
SPOT = (30, 30, 36)
LINE = (232, 236, 226)
# The pale upright lines of the flank: d of each, measured on a photograph. A dark blotch lies between every two.
LINES = (5.45, 6.24, 7.07, 7.69, 8.25, 8.87, 9.42, 9.92, 10.40, 10.88, 11.40, 11.95)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def chance(i, j, seed):
    return float(cell_random(i, j, seed))


def spots():
    """Every spot of the trunk: d, share of the girth, half its length, half its height, strength.
    They lie in rows, small and close together on the back, large and well apart where the flank turns white."""
    found = []
    for i, (a, b) in enumerate(zip(LINES, LINES[1:])):  # one blotch between every two lines
        size = np.interp(a, [5.4, 7.5, 12.0], [0.118, 0.122, 0.080])
        found.append(((a + b) / 2, 0.430 + 0.05 * (chance(i, 0, 5) - 0.5), size * 1.05, size * (0.95 + 0.55 * chance(i, 1, 5)), 0.94))
    rows = [(0.050, 0.40, 0.054, 4.7, 12.5, 0.80), (0.125, 0.37, 0.062, 4.6, 12.5, 0.84), (0.205, 0.39, 0.070, 4.6, 12.5, 0.88), (0.295, 0.42, 0.082, 5.3, 12.6, 0.92),
            (0.555, 0.60, 0.112, 5.6, 12.6, 0.96), (0.655, 0.74, 0.098, 6.3, 11.0, 0.94), (0.735, 0.95, 0.070, 6.9, 10.0, 0.88)]
    for j, (share, gap, size, first, last, strength) in enumerate(rows):
        d, i = first + 0.4 * gap * (j % 2), 0
        while d < last:
            narrow = np.interp(d, [8.0, 12.0], [1.0, 0.68])
            if chance(i, j, 9) > 0.13:
                big = size * narrow * (0.68 + 0.66 * chance(i, j, 11))
                found.append((d + 0.40 * gap * (chance(i, j, 12) - 0.5), share + 0.045 * (chance(i, j, 13) - 0.5), big * (1.0 + 0.35 * chance(i, j, 14)), big, strength))
            d, i = d + gap * narrow, i + 1
    # behind the gill cover the first spots run together
    found += [(5.22, 0.415, 0.15, 0.11, 0.80), (5.52, 0.450, 0.17, 0.12, 0.86)]
    return found


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    colour = ramp(np.clip(t + 0.045 * (noise(d * 1.6, t * 6, 1) - 0.5), 0, 1), *GROUND)
    colour = mix(colour, (120, 118, 100), 0.09 * step(0.45, 0.8, noise(d * 0.9, arc * 1.3, 3)) * step(0.50, 0.35, t))  # an olive breath on the back
    colour *= (1 + 0.07 * (noise(d * 6, arc * 6, 4) - 0.5))[..., None]
    # The belly keeps its white up to the tail; the stalk is grey all round but for its lower edge.
    colour = mix(colour, (150, 152, 152), 0.35 * step(11.2, 12.4, d) * step(0.45, 0.6, t) * step(0.95, 0.75, t))

    # The pale lines, a little bent and broken.
    for i, at in enumerate(LINES):
        high, low = 0.155 + 0.05 * chance(i, 0, 21), 0.500 + 0.06 * chance(i, 1, 21)
        bent = at + 0.050 * np.sin(t * 13 + i * 2.1) + 0.10 * (t - 0.33)
        strength = step(0.050, 0.028, np.abs(d - bent)) * step(high, high + 0.05, t) * step(low, low - 0.05, t)
        colour = mix(colour, LINE, (0.92 - 0.20 * chance(i, 2, 21)) * strength * step(5.2, 5.9, at + 0.1))
    # The lateral line, a fine seam.
    colour *= (1 - 0.09 * (np.abs(t - 0.475) < 0.007) * (d > 5.4) * (d < 12.4))[..., None]

    # a cloudy dark smudge behind the gill cover
    cloud = np.hypot((d - 5.75) / 0.95, (t - 0.42) / 0.075) + 0.7 * (noise(d * 4, t * 22, 8) - 0.5)
    colour = mix(colour, (62, 62, 64), 0.55 * step(1.0, 0.5, cloud))
    dark = np.zeros(d.shape)
    for at, share, long, high, strength in spots():
        away = np.hypot((d - at) / long, (arc - share * girth) / high)
        dark = np.maximum(dark, strength * step(1.22, 0.86, away))
    colour = mix(colour, SPOT, dark * (ring > GILL_RING - 0.6 * (k < 2)))

    # In the shadow of the gill cover, and where fins stand on the body.
    past = d - np.interp(y, [0.23, 0.33, 0.57, 1.0, 1.53, 2.02], [3.75, 4.30, 4.72, 4.96, 4.85, 4.65])
    colour *= (1 - 0.26 * (ring >= GILL_RING + 1) * step(0.20, 0.0, past) * step(2.1, 1.8, y) * step(0.20, 0.45, y))[..., None]
    colour *= (1 - 0.20 * (arc < 0.05) * (((d > 6.0) & (d < 7.2)) | ((d > 10.5) & (d < 11.6))))[..., None]
    colour = mix(colour, (120, 112, 108), 0.55 * step(1.0, 0.6, np.hypot((d - 5.08) / 0.30, (y - 0.50) / 0.20)))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.94, 0.97, 1.00, 1.02, 1.01, 1.04, 1.03, 1.05, 1.03, 1.05, 1.04, 1.02, 1.0])[..., None]
    # The colour of the skull runs over into that of the back without a seam; on the side the gill cover parts them.
    nape = step(2.4, 1.6, k)
    colour = mix(colour, colour * (1.06, 1.03, 0.94), nape * step(7.5, 5.0, d))
    head = mix(paint_head(x, y, d, k, ring, t, arc), colour, nape * step(6.4, 8.0, ring))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(x, y, d, k, ring, t, arc):
    """Slate and olive above, silvery on cheek and gill cover, white below; naked skin with the bones showing through."""
    crown = np.interp(d, [0.0, 0.48, 1.1, 1.78, 2.95, 4.72], [1.30, 1.40, 1.56, 1.73, 1.99, 2.31])
    # the edge between the dark side and the white throat, by height
    edge = np.interp(d, [0.0, 1.3, 2.2, 3.1, 4.0, 5.0], [0.74, 0.86, 0.98, 0.98, 0.84, 0.66]) + 0.09 * (noise(d * 2.2, y * 2, 31) - 0.5)
    depth = np.clip((crown - y) / np.maximum(crown - edge, 0.1), 0, 1.6)
    head = ramp(depth, [0.0, 0.18, 0.42, 0.66, 0.86, 1.04, 1.22],
                [(66, 68, 64), (74, 77, 72), (90, 95, 90), (120, 126, 120), (164, 169, 162), (232, 232, 224), (252, 250, 243)])
    head = mix(head, (126, 122, 98), 0.15 * step(0.40, 0.75, noise(d * 1.2, y * 2.0, 33)) * step(1.0, 0.7, depth))
    head *= (1 + 0.07 * (noise(d * 6, arc * 6, 34) - 0.5))[..., None]

    # The snout is a shade browner; a long seam runs down the middle of the skull.
    head = mix(head, (110, 96, 84), 0.32 * step(1.3, 0.2, d) * step(1.0, 0.7, depth))
    head *= (1 - 0.22 * step(0.055, 0.025, arc) * step(0.9, 1.4, d) * step(4.1, 3.2, d))[..., None]
    head *= (1 + 0.07 * step(0.16, 0.06, np.abs(arc - 0.24)) * step(0.7, 1.2, d) * step(4.2, 3.4, d))[..., None]
    # Fine spots on the nape, which thin out and fade towards the eyes.
    reach = step(2.7, 4.6, d + 0.5 * (noise(d * 2, arc * 2, 41) - 0.5))
    head = mix(head, SPOT, 0.72 * reach * fin_spots(d, arc, 0.27, 0.030 + 0.030 * reach, 42) * step(1.25, 1.0, arc))

    # Relief: cheek muscle and gill cover bulge, two slanting folds of the cheek bones, rays on the gill cover.
    side = (k > 1.9)
    head *= (1 + 0.11 * side * step(0.60, 0.08, np.hypot((d - 3.10) * 0.8, y - 1.20)))[..., None]
    head *= (1 + 0.13 * side * step(0.60, 0.08, np.hypot((d - 4.30) * 0.9, y - 1.18)))[..., None]
    for path, power, soft in (([(3.00, 1.62), (3.24, 1.32), (3.36, 1.00), (3.30, 0.74)], 0.15, 0.09), ([(3.72, 1.86), (3.84, 1.50), (3.82, 1.10), (3.62, 0.72)], 0.26, 0.08)):
        head *= (1 - power * side * line(d, y, path, 0.018, soft))[..., None]
        head *= (1 + 0.12 * side * line(d - 0.09, y, path, 0.018, 0.04))[..., None]
    fan = np.degrees(np.arctan2(y - 1.62, d - 3.82))
    ribs = (d > 3.92) & (d < 4.74) & (fan < 10) & (fan > -75)
    head *= (1 - 0.09 * ribs * (np.sin(np.radians(fan) * 26) > 0.35) * side)[..., None]
    # The gill cover ends in a pale hem of skin with a dark line before it.
    last = ring - (GILL_RING - 1)
    head *= (1 - 0.24 * side * step(0.16, 0.05, np.abs(last - 0.70)) * (y < 2.0))[..., None]
    head = mix(head, (204, 204, 194), 0.70 * side * step(0.80, 0.88, last) * step(2.05, 1.9, y))
    # folds of the gill membrane on the throat
    for shift in (0.62, 0.34):
        fold = np.interp(y, [0.22, 0.33, 0.57, 0.9], [3.70, 4.25, 4.66, 4.9]) - shift
        head *= (1 - 0.09 * step(0.045, 0.015, np.abs(d - fold)) * step(0.75, 0.6, y))[..., None]

    # The upper lip: a fleshy roll, mauve like the inside of the mouth, under a dark crease.
    jaw = (ring < MOUTH) & (k <= LIP + 0.01)
    roll = ramp(k, [4.2, 4.5, 5.0, 5.5, 6.0], [(150, 130, 122), (182, 158, 148), (214, 188, 176), (212, 178, 168), (170, 122, 114)])
    head = mix(head, roll, jaw * (k > 4.42) * step(4.45, 4.15, ring))
    head = mix(head, (56, 52, 50), 0.55 * jaw * step(0.34, 0.10, np.abs(k - 4.36)) * step(4.5, 4.0, ring))
    # the corner of the mouth: the crease runs on a little way into the cheek
    head = mix(head, (74, 64, 62), 0.60 * line(d, y, [(1.30, 0.90), (1.62, 0.80), (1.86, 0.70)], 0.016, 0.03) * (ring > 3.8))

    # Nostrils: the front one on the edge of the snout, the hind one halfway to the eye.
    head = mix(head, (172, 164, 150), 0.80 * (k > 1) * step(0.085, 0.055, np.hypot(d - 0.42, y - 1.255)) * (ring > 1))
    head = mix(head, (28, 26, 28), 0.90 * (k > 1) * (np.hypot(d - 0.42, y - 1.255) < 0.036) * (ring > 1))
    head = mix(head, (28, 26, 28), 0.85 * (k > 1.5) * (np.hypot((d - 1.12) * 0.7, y - 1.405) < 0.040))
    # The eye lies in a ring of darker skin with a pale brow above.
    socket = np.hypot(d - EYE["d"], (y - EYE["y"]) * 1.2) / EYE["radius"]
    head = mix(head, (64, 64, 62), 0.60 * (x > 0.5) * step(1.75, 1.30, socket))
    head *= (1 + 0.18 * (x > 0.5) * step(0.35, 0.1, np.abs(socket - 1.95)) * (y > EYE["y"]))[..., None]
    return head


def paint_jaw(attrs):
    """White like the throat; the lip a pale pinkish roll with a soft crease under it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.3, 1.9, 2.5, 2.95, 3.3, 4.0, 5.0],
                  [(186, 134, 124), (214, 176, 162), (232, 210, 196), (236, 222, 208), (214, 202, 188), (236, 231, 220), (245, 242, 232), (240, 236, 224)])
    colour *= (1 + 0.05 * (noise(d * 4, k * 2 + x * 3, 6) - 0.5))[..., None]
    for whisker in CHIN:  # a soft shadow where the whiskers grow
        root = whisker[0]
        colour *= (1 - 0.18 * step(0.12, 0.04, np.hypot(d - root[0], x - root[1])) * (k > 3))[..., None]
    return colour


def paint_eye(attrs):
    """A dark pupil in a silvery iris that is dusky above, a dark rim, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius < 0.92)[..., None], ramp(b, [-0.8, 0.8], [(142, 146, 140), (96, 100, 98)]), np.array((52, 52, 50), float))
    colour = np.where((radius < 0.72)[..., None], (186, 186, 170), colour)
    colour = np.where((radius < 0.58)[..., None], (14, 14, 20), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.14)[..., None], (240, 244, 244), colour)
    return colour, np.ones(radius.shape, bool)


def paint_barbel(island):
    """A strip from root to tip: the long whiskers are dusky at the root and bleach out, those of the chin are white."""
    wide, high = BARBEL_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    side = np.array([1.0, 1.0, 1.0, 0.94, 0.94, 0.90, 0.90, 0.90])[:, None, None]
    if island == "long":
        colour = ramp(s, [0.0, 0.12, 0.35, 0.65, 1.0], [(112, 104, 96), (146, 138, 126), (190, 182, 164), (222, 216, 198), (238, 234, 218)])
    else:
        colour = ramp(s, [0.0, 0.15, 1.0], [(222, 214, 200), (238, 233, 218), (246, 242, 228)])
    return colour * side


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


def rounded(m, depth=0.02):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def fin_spots(p, q, cell, size, seed, share=0.85):
    """Round spots on a fin, one in most cells of a staggered net: strength 0..1."""
    best = np.zeros(p.shape)
    iy = np.floor(q / cell)
    for oy in (-1, 0, 1):
        cy = iy + oy
        shift = 0.5 * (cy % 2)
        ix = np.floor(p / cell - shift)
        for ox in (-1, 0, 1):
            cx = ix + ox
            a, b, big, here = (cell_random(cx, cy, seed + i) for i in range(4))
            away = np.hypot(p - (cx + shift + 0.3 + 0.4 * a) * cell, q - (cy + 0.3 + 0.4 * b) * cell)
            best = np.maximum(best, (here < share) * step(1.25, 0.75, away / (size * (0.8 + 0.5 * big))))
    return best


def paint_fin(m, p, q, fin, seed, colours, spotted, ray=(214, 206, 192), cell=0.20, size=0.050, tone=1.0):
    """A dusky fin with paler rays and rows of dark spots; `colours` run from the base to the edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], colours)
    colour = mix(colour, ray, 0.34 * (m.ray < 0.018) * step(0.02, 0.2, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 9, m.along * 4, seed) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, SPOT, spotted * fin_spots(p, q, cell, size, seed) * step(0.03, 0.12, m.along))
    return colour * tone, rounded(m, 0.03)


def paint_dorsal(m, p, q, fin):
    colour, alpha = paint_fin(m, p, q, fin, 71, [(116, 116, 108), (148, 144, 130), (158, 150, 134), (170, 158, 142)], 0.86, cell=0.215, size=0.054)
    spine = ramp(m.along, [0.0, 0.5, 1.0], [(120, 118, 110), (164, 156, 142), (190, 172, 156)])
    colour = mix(colour, spine, step(0.12, 0.07, m.position))
    return mix(colour, SPOT, 0.7 * step(0.12, 0.07, m.position) * (np.sin(m.along * 32) > 0.55)), alpha


def paint_adipose(m, p, q, fin):
    colour, _ = paint_fin(m, p, q, fin, 81, [(106, 108, 102), (124, 124, 114), (140, 136, 122), (152, 142, 128)], 0.86, ray=(140, 138, 126), cell=0.20, size=0.052)
    return colour, m.inside & (m.along <= 1)


def paint_pectoral(m, p, q, fin):
    """Dusky, with the stout pale spine along its leading edge; it lies flat and catches the light from above."""
    colour, alpha = paint_fin(m, p, q, fin, 74, [(142, 140, 134), (126, 126, 126), (104, 105, 110), (96, 97, 104)], 0.40, cell=0.25, tone=0.92)
    return mix(colour, ramp(m.along, [0.0, 0.2, 0.8, 1.0], [(172, 166, 156), (208, 200, 186), (196, 186, 172), (160, 150, 142)]), step(0.115, 0.085, m.position)), alpha


def paint_caudal(m, p, q, fin):
    """Grey-brown with many small spots; the outer edges of both lobes are reddish, the lower lobe is darker."""
    lower = step(0.55, 0.30, m.position)
    colour, _ = paint_fin(m, p, q, fin, 87, [(136, 138, 132), (142, 138, 128), (140, 128, 118), (146, 126, 114)], 0.0)
    colour = mix(colour, (104, 104, 112), 0.55 * lower * step(0.1, 0.5, m.along))
    colour = mix(colour, (192, 138, 118), 0.70 * step(0.075, 0.03, np.minimum(m.position, 1 - m.position)))
    colour = mix(colour, SPOT, 0.84 * fin_spots(p, q, 0.185, 0.047, 87) * step(0.02, 0.10, m.along))
    return colour, rounded(m, 0.02)


FIN_PAINTERS = {
    "dorsal": paint_dorsal,
    "anal": lambda m, p, q, fin: paint_fin(m, p, q, fin, 84, [(186, 184, 176), (142, 142, 142), (112, 112, 118), (102, 102, 110)], 0.72, cell=0.22),
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_fin(m, p, q, fin, 90, [(196, 192, 182), (146, 145, 144), (116, 116, 122), (108, 108, 114)], 0.60, cell=0.22, tone=0.92),
    "adipose": paint_adipose,
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (178, 104, 98)), ("gills", (70, 42, 42))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 3, 7, FOLD - 1], [(222, 206, 190), (200, 160, 146), (150, 82, 78), (96, 44, 44)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 4)
    for name in ("long", "short"):
        px, py = LAYOUT[name]
        strip = paint_barbel(name)
        box = slice(py, py + strip.shape[0]), slice(px, px + strip.shape[1])
        colour[box], alpha[box] = strip, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # By day it lies on the bottom: it breathes, spreads its fins and feels around with its whiskers.
    idle = animkit.Clip(4.0, 40)
    animkit.yaw_wave(idle, [("body", 0.3, 0), ("rear", 0.9, 50), ("tail", 1.8, 100), ("caudal_fin", 2.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 140)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l + 80), s * (3 + 4 * animkit.sine(phase, 1, l)), s * (1 + 2 * animkit.sine(phase, 1, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (1.5 + 1.5 * animkit.sine(phase, 1, l + 30))))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 2, l), s * (8 * animkit.sine(phase, 1, l) + 3 * animkit.sine(phase, 3, l)), s * (3 + 3 * animkit.sine(phase, 1, l + 70))))
        idle.rotate(f"chin_barbels_{side}", lambda phase, s=sign, l=lag: (0, s * 6 * animkit.sine(phase, 2, l + 90), s * (2 + 2 * animkit.sine(phase, 1, l + 40))))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 + 0.02 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising above the bottom at 0.6 lengths a second: one easy beat a second. The broad head hardly
    # swings, the long whiskers feel the way ahead.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -2.2, 0), ("rear", 7.0, 55), ("tail", 10.0, 115), ("caudal_fin", 13.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (6 + 2 * animkit.sine(phase, 1, 90 * s)), s * (4 + 2 * animkit.sine(phase, 1, 40))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4, 0, s * (5 + 3 * animkit.sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 16 + 4 * animkit.sine(phase, 1, 120), s * (5 + 3 * animkit.sine(phase, 1, 60 * s))))
        swim.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (0, s * 14 + 3 * animkit.sine(phase, 1, 150), s * 4))
    swim.hold("dorsal_fin_1", "rotation", (-3, 0, 0))
    swim.rotate("anal_fin", lambda phase: (0, 0, 3.0 * animkit.sine(phase, 1, 120)))
    clips["swim"] = swim

    # Fleeing: four hard beats a second, dorsal fin laid down, paired fins and whiskers swept back.
    dart = animkit.Clip(0.25, 12)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 12.0, 55), ("tail", 16.0, 110), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 38, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 22, sign * 4))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 76 + 3 * animkit.sine(phase, 1, 120), s * 4))
        dart.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (0, s * 58 + 3 * animkit.sine(phase, 1, 90), s * 4))
    dart.hold("dorsal_fin_2", "rotation", (-4, 0, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    dart.hold("dorsal_fin_1", "rotation", (-12, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: head and tail lift and slap down three times, then it lies and gasps.
    flop = animkit.Clip(2.4, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.18 + 0.35 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -13), ("tail", -15), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (40 - 8 * max(0.0, curl(phase))), 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 84 + 4 * curl(phase), 0))
        flop.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (0, s * 66 + 3 * curl(phase), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
