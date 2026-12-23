"""Redtail catfish (Phractocephalus hemioliopterus): model, texture and animations.

    python tools/species/redtail_catfish.py            writes the three asset files
    python tools/species/redtail_catfish.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size: 16 units to the block, so 12.8 units from the upper lip to
the lobes of the tail fin; the whiskers do not count. Lengths below are `d`, units behind the lip; heights
are `y` above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of living
fish taken from the side and from the front: head with gill cover 31 % of the total length and as wide as
the body is deep (22 %), dorsal fin from 36 to 46 %, adipose fin from 63 to 74 %, tail stalk 9 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "redtail_catfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 35        # texels per unit: a texel is about 1.8 mm of fish
EYE_DENSITY = 64
LENGTH = 12.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.50, 2.690, 0.200, 1.370),
    (4.10, 2.850, 0.200, 1.330),
    (4.60, 2.940, 0.200, 1.260),
    (5.40, 2.870, 0.200, 1.120),
    (6.30, 2.690, 0.230, 0.945),
    (7.20, 2.480, 0.320, 0.770),
    (8.00, 2.300, 0.440, 0.610),
    (8.85, 2.140, 0.580, 0.460),
    (9.70, 2.030, 0.720, 0.330),
    (10.30, 1.985, 0.800, 0.245),
    (10.85, 2.010, 0.800, 0.165),
    (11.50, 2.010, 0.800, 0.165),
])
JOINTS = (7.20, 9.70, 10.85)        # body | rear | tail | caudal fin
AXIS = 1.405                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. The front is domed above and
# flat below, the tail an upright oval.
FRONT_SHAPE = np.array([(0.33, 0.030), (0.67, 0.145), (0.915, 0.360), (1.00, 0.640), (0.965, 0.800), (0.80, 0.930), (0.44, 0.992)])
TAIL_SHAPE = np.array([(0.38, 0.045), (0.70, 0.165), (0.89, 0.340), (1.00, 0.625), (0.93, 0.780), (0.71, 0.905), (0.39, 0.975)])
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides in a wide, blunt arc. On rings 0 to 4 the upper jaw has a crease (4), a rolled lip (5) and the
# lip's lower edge (6); the palate behind it is vaulted. Between points 2 and 3 lies the slope that carries the eye.
HEAD = [
    [(0.560, 0.000, 1.625), (0.400, 0.000, 1.560), (0.250, 0.000, 1.480), (0.130, 0.000, 1.380), (0.055, 0.000, 1.265),
     (0.000, 0.000, 1.180), (0.060, 0.000, 1.085), (0.400, 0.000, 1.140), (0.600, 0.000, 1.160)],
    [(0.640, 0.000, 1.660), (0.560, 0.230, 1.635), (0.390, 0.385, 1.545), (0.240, 0.470, 1.415), (0.145, 0.500, 1.265),
     (0.080, 0.505, 1.170), (0.130, 0.480, 1.075), (0.420, 0.250, 1.140), (0.620, 0.000, 1.160)],
    [(0.880, 0.000, 1.765), (0.820, 0.290, 1.740), (0.680, 0.530, 1.640), (0.500, 0.705, 1.455), (0.390, 0.768, 1.260),
     (0.330, 0.778, 1.150), (0.370, 0.740, 1.045), (0.520, 0.360, 1.130), (0.680, 0.000, 1.160)],
    [(1.180, 0.000, 1.885), (1.130, 0.325, 1.855), (1.020, 0.630, 1.735), (0.880, 0.850, 1.500), (0.750, 0.928, 1.245),
     (0.700, 0.938, 1.115), (0.720, 0.890, 1.000), (0.760, 0.430, 1.080), (0.820, 0.000, 1.110)],
    [(1.840, 0.000, 2.130), (1.820, 0.360, 2.095), (1.750, 0.745, 1.940), (1.660, 1.030, 1.610), (1.420, 1.110, 1.200),
     (1.180, 1.065, 1.030), (1.100, 0.990, 0.915), (1.100, 0.480, 0.980), (1.100, 0.000, 1.010)],
    # behind the corner of the mouth: the last points are the throat
    [(2.400, 0.000, 2.325), (2.380, 0.385, 2.285), (2.300, 0.870, 2.105), (2.180, 1.155, 1.700), (2.000, 1.255, 1.120),
     (1.780, 1.215, 0.810), (1.520, 1.010, 0.545), (1.320, 0.540, 0.420), (1.240, 0.000, 0.400)],
    # the cheek, then the bulge of the gill cover, then its edge, which runs forward below
    [(2.950, 0.000, 2.505), (2.930, 0.395, 2.455), (2.850, 0.925, 2.250), (2.750, 1.230, 1.780), (2.660, 1.345, 1.080),
     (2.500, 1.300, 0.700), (2.280, 1.105, 0.405), (2.100, 0.600, 0.265), (2.000, 0.000, 0.250)],
    [(3.450, 0.000, 2.670), (3.430, 0.410, 2.612), (3.350, 0.955, 2.375), (3.340, 1.285, 1.830), (3.320, 1.410, 1.060),
     (3.160, 1.370, 0.660), (2.920, 1.175, 0.355), (2.680, 0.650, 0.225), (2.560, 0.000, 0.210)],
    [(3.800, 0.000, 2.775), (3.790, 0.420, 2.712), (3.760, 0.960, 2.450), (3.900, 1.285, 1.855), (3.960, 1.410, 1.060),
     (3.760, 1.375, 0.650), (3.420, 1.190, 0.340), (3.140, 0.660, 0.205), (3.000, 0.000, 0.200)],
]
STEP = (0.0, 0.0, 0.010, 0.080, 0.110, 0.100, 0.070, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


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
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 4.6) / 3.8, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.012 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.97
    end[:, 2] += (0.16, 0.24, 0.38, 0.52, 0.58, 0.52, 0.38, 0.24, 0.16)
    return [
        *head,
        shoulder,
        section([4.55, 4.55, 4.55, 4.60, 4.65, 4.55, 4.40, 4.25, 4.20]),
        section([5.45, 5.45, 5.45, 5.45, 5.45, 5.45, 5.40, 5.35, 5.35]),
        section(6.30),
        section(JOINTS[0]),
        section(8.00),
        section(8.85),
        section(JOINTS[1]),
        section(10.30),
        section(JOINTS[2]),
        end,
    ]


MOUTH, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 8, 13, 16, 18
EYE = dict(d=1.360, y=1.715, radius=0.175)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 1), "caudal": (420, 1), "jaw": (434, 95), "eye": (434, 186), "long": (434, 216), "short": (434, 226), "mouth": (466, 188), "gills": (476, 188), "fold": (486, 188),
          "dorsal": (1, 180), "pectoral": (99, 178), "pelvic": (190, 178), "anal": (257, 178), "adipose": (327, 178)}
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
    # The dorsal fin: a stout spine and the soft rays behind it, a tall sail that leans back.
    tips = along_contour([(5.80, 4.02), (6.10, 4.22), (6.44, 4.26), (6.78, 4.12), (7.04, 3.84), (7.18, 3.50), (7.16, 3.16), (7.00, 2.82)], 9)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(4.62, 5.85, 9), tips)]
    # The adipose fin: long at its base, with a rounded lobe that hangs over behind.
    tips = along_contour([(8.36, 2.52), (8.72, 2.68), (9.08, 2.78), (9.40, 2.79), (9.64, 2.70), (9.76, 2.53), (9.72, 2.36), (9.56, 2.20)], 9)
    adipose = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(8.05, 9.40, 9), tips)]
    tips = along_contour([(8.74, 0.06), (9.02, -0.15), (9.32, -0.24), (9.60, -0.17), (9.78, 0.04), (9.82, 0.30), (9.72, 0.54)], 9)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(8.12, 9.15, 9), tips)]

    # Tail fin: broad, slightly forked, its lobes rounded.
    half = along_contour([(LENGTH - 0.34, 0.0), (LENGTH - 0.30, 0.28), (LENGTH - 0.16, 0.68), (LENGTH - 0.04, 0.98), (LENGTH, 1.22), (LENGTH - 0.05, 1.42), (LENGTH - 0.20, 1.54), (LENGTH - 0.44, 1.54), (LENGTH - 0.66, 1.42)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((10.95, AXIS + 0.57 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(2.12, 0.42), (2.26, 0.30), (2.28, 0.06), (2.16, -0.26), (1.90, -0.58), (1.54, -0.80), (1.14, -0.86), (0.80, -0.74)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.30, -0.30, 11), tips)]
    tips = along_contour([(1.20, 0.42), (1.42, 0.34), (1.54, 0.12), (1.50, -0.16), (1.32, -0.42), (1.02, -0.54), (0.74, -0.46)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.18, -0.18, 7), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 6, 8], embed=0.16),
        "adipose": Fin(adipose, [0, 2, 4, 6, 8], embed=0.10),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 8], embed=0.16),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.20),
        "pectoral": Fin(pectoral, [0, 2, 4, 6, 8, 10], embed=0.14),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], embed=0.12),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([1.150, 0.640, z(4.32)])
PECTORAL_ALONG = unit([0.76, -0.10, 0.64])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 0.80, -0.55]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.500, 0.330, z(6.20)])
PELVIC_ALONG = unit([0.52, -0.12, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 0.66, -0.45]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.500, 0.000, 0.980), (0.230, 0.000, 1.095), (0.110, 0.000, 0.980), (0.170, 0.000, 0.830), (0.310, 0.000, 0.680), (0.560, 0.000, 0.560)],
    [(0.560, 0.000, 0.960), (0.310, 0.460, 1.085), (0.190, 0.495, 0.965), (0.240, 0.465, 0.810), (0.400, 0.340, 0.650), (0.620, 0.000, 0.535)],
    [(0.720, 0.000, 0.900), (0.520, 0.700, 1.055), (0.420, 0.750, 0.935), (0.470, 0.705, 0.765), (0.620, 0.500, 0.580), (0.780, 0.000, 0.480)],
    [(1.000, 0.000, 0.820), (0.820, 0.850, 1.005), (0.780, 0.910, 0.880), (0.820, 0.860, 0.690), (0.940, 0.590, 0.490), (1.040, 0.000, 0.420)],
    [(1.300, 0.000, 0.740), (1.200, 0.900, 0.910), (1.160, 0.980, 0.770), (1.200, 0.945, 0.590), (1.260, 0.620, 0.420), (1.300, 0.000, 0.372)],
    [(1.900, 0.000, 0.700), (1.720, 0.900, 0.780), (1.700, 0.980, 0.680), (1.700, 0.930, 0.545), (1.680, 0.600, 0.420), (1.660, 0.000, 0.365)],
]
JAW_CENTRES = [(ring[1][2] + ring[5][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.86, z(1.62)])
GAPE = 32  # degrees of a wide strike

# The whiskers of the right side: points d, x, y along each and how thick it is there.
LONG = [(1.02, 0.86, 1.300, 0.120), (0.60, 1.36, 1.260, 0.108), (0.16, 1.98, 1.110, 0.098), (-0.18, 2.62, 0.870, 0.088),
        (-0.32, 3.24, 0.560, 0.076), (-0.22, 3.76, 0.200, 0.062), (0.10, 4.12, -0.170, 0.036)]
CHIN = [[(0.98, 0.72, 0.640, 0.088), (0.66, 0.98, 0.460, 0.078), (0.36, 1.30, 0.260, 0.066), (0.16, 1.66, 0.010, 0.052), (0.10, 1.98, -0.290, 0.032)],
        [(0.62, 0.34, 0.660, 0.080), (0.26, 0.42, 0.500, 0.070), (-0.06, 0.53, 0.290, 0.060), (-0.26, 0.65, 0.030, 0.048), (-0.32, 0.76, -0.260, 0.030)]]
LONG_AT = np.array([LONG[0][1], LONG[0][2], z(LONG[0][0])])
CHIN_AT = np.array([0.53, 0.60, z(0.80)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.08 * loft.density)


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


BARBEL_SIZE = (72, 6)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.45, 0))
    body = model.bone("body", "root", (0, 1.45, z(4.6)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(4.62), z(4.62)))
    model.bone("anal_fin", "rear", (0, bot(8.12), z(8.12)))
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
    lip = np.array([0.860, 0.980, z(1.06)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.80, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.96, 0.78, z(1.58)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Eyes: a low eight-sided dome on the slope under the edge of the skull, looking where that face looks.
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.030) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.075) for a in angles]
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
    fatty = parts["adipose"]
    for side in (1, -1):
        for quad in fatty.quads():
            points = [(side * thick, q, z(p)) for (p, q), thick in zip(quad, (0.15, 0.15, 0.0, 0.0))]
            rear.add(points, [fatty.pixel(pq, DENSITY, LAYOUT["adipose"]) for pq in quad], outward=(side, 0, 0), island="adipose", attrs=[tuple(pq) for pq in quad], mirrored=side < 0)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "adipose"),
                  without=("jaw", "chin_barbels_left", "chin_barbels_right"), tolerance=FAR_TOLERANCE)
    # The chin hangs deep below the lip, deeper than `add_far` makes one from the throat: a simple one from the jaw itself.
    simple = model.far["jaw"] = Mesh()
    for i, j in ((0, 2), (2, 4)):
        for k, m in ((1, 4), (4, 5)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                simple.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                           inside=(0, 0.8, z(1.3)), island="jaw", mirrored=True)
    for side, name in ((1, "right"), (-1, "left")):
        mesh = model.far[f"barbel_{name}"] = Mesh()
        tube(mesh, LONG, "long", side, picks=[0, 3, 6])
    return model, parts


FAR_TOLERANCE = 0.0119


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

DARK_BACK = ([0.00, 0.10, 0.26, 0.42, 0.60, 0.80, 1.00],
             [(66, 58, 58), (78, 69, 68), (92, 82, 80), (100, 90, 88), (88, 80, 82), (66, 61, 68), (58, 54, 62)])
BLACK = (48, 45, 54)
SPECKLE = (34, 30, 34)
WHITE = (252, 250, 240)
CREAM = (255, 250, 222)
SHADE = (212, 200, 170)     # white in a fold
ORANGE = (255, 124, 58)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def speckles(at, s, cell, size, chance):
    """Small round spots, one in most cells of a net and moved about in it: strength 0..1."""
    best = np.zeros(at.shape)
    ix, iy = np.floor(at / cell), np.floor(s / cell)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            a, b, big, here = (cell_random(cx, cy, 60 + i) for i in range(4))
            mx, my = (cx + 0.15 + 0.7 * a) * cell, (cy + 0.15 + 0.7 * b) * cell
            radius = size * (0.75 + 0.6 * big)
            best = np.maximum(best, (here < chance) * step(1.25, 0.75, np.hypot(at - mx, s - my) / radius))
    return best


def ragged(d, y, seed):
    """An offset -1..1 that frays an edge: broad waves with small teeth on them."""
    return 1.1 * (noise(d * 1.7, y * 1.2, seed) - 0.5) + 0.9 * (noise(d * 5.5, y * 3.5, seed + 1) - 0.5)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    # Dark above, with soft clouds.
    dark = ramp(np.clip(t + 0.05 * (noise(d * 1.3, t * 5, 1) - 0.5), 0, 1), *DARK_BACK)
    dark = mix(dark, (118, 102, 92), 0.30 * step(0.50, 0.80, noise(d * 0.9, arc * 1.3, 3)) * step(0.05, 0.2, t))
    dark *= (1 + 0.10 * (noise(d * 6, arc * 6, 4) - 0.5))[..., None]
    # The tail is a little darker, so that the band stands out.
    dark = mix(dark, (62, 55, 60), 0.45 * step(7.5, 10.5, d))
    # Fine black spots on head and nape; they thin out behind the start of the dorsal fin.
    reach = step(6.6, 4.4, d + 0.8 * t)
    spots = speckles(d, arc, 0.112, 0.036, 0.35 + 0.60 * reach) * reach * step(0.25, 0.6, d)
    dark = mix(dark, SPECKLE, 0.52 * spots)

    # Below the band the flank is black: lighter where it bulges, so that it does not become a hole.
    share = np.clip((y - bot(d)) / (top(d) - bot(d)), 0, 1)
    black = ramp(share, [0.0, 0.10, 0.25, 0.42, 0.6], [(44, 42, 50), (54, 51, 60), (68, 64, 74), (60, 56, 66), (48, 44, 52)])
    black *= (1 + 0.16 * (noise(d * 2.6, arc * 3.2, 7) - 0.5))[..., None]

    # The pale band: from above the pectoral fin to the tail, where it takes the whole lower half.
    upper = np.interp(d, [4.9, 5.4, 6.3, 7.2, 8.5, 9.7, 10.9, 11.6], [1.46, 1.62, 1.68, 1.64, 1.55, 1.50, 1.56, 1.80])
    lower = np.interp(d, [4.9, 5.5, 6.5, 7.5, 8.3, 8.9, 9.25], [1.44, 1.18, 1.02, 0.90, 0.76, 0.60, 0.20])
    band = (y < upper + 0.055 * ragged(d, y, 10)) & (y > lower + 0.17 * ragged(d, y, 13)) & (d > 4.9 + 0.2 * ragged(y * 2, d, 16))
    cream = ramp(np.clip((y - lower) / (upper - lower), 0, 1), [0.0, 0.25, 0.7, 1.0], [(246, 238, 204), CREAM, (255, 253, 232), (250, 244, 210)])
    cream = mix(cream, (226, 212, 168), 0.7 * step(0.22, 0.0, share))
    cream *= (1 + 0.05 * (noise(d * 3, y * 6, 18) - 0.5))[..., None]
    colour = np.where((y < np.where(d < 5.4, 1.52, (upper + lower) / 2))[..., None], black, dark)
    # the dark flank turns into the black below without a line in front of the band
    colour = mix(dark, black, step(1.75, 1.35, y)) * (d < 5.4)[..., None] + colour * (d >= 5.4)[..., None]
    colour = np.where(band[..., None], cream, colour)
    # a few dark flecks lost in the lower half of the band
    stray = speckles(d + 40, y * 1.6, 0.30, 0.050, 0.45) * band * step(0.55, 0.25, (y - lower) / np.maximum(upper - lower, 0.1)) * (d < 8.8)
    colour = mix(colour, BLACK, 0.80 * (stray > 0.5))
    # lateral line, a fine seam in the band's upper part
    colour *= (1 - 0.10 * (np.abs(y - (upper - 0.13)) < 0.016) * (d > 5.6) * (d < 10.8))[..., None]

    # Throat: white runs back under the gill covers and ends in a torn edge; its wedge climbs behind the gill cover.
    behind = ring - (GILL_RING + 1)
    past = d - np.interp(y, [0.20, 0.36, 0.73, 1.25, 1.88, 2.47], [3.10, 3.42, 3.76, 3.96, 3.90, 3.76])
    wedge = np.interp(y, [0.2, 0.36, 0.7, 1.2, 1.7, 1.95], [0.95, 0.62, 0.40, 0.27, 0.16, 0.0]) * (1 + 0.55 * ragged(d * 1.4, y * 2.2 + x, 21))
    throat = (behind >= 0) & (past < wedge) & (y < 1.95)
    pale = mix(np.broadcast_to(np.array(WHITE, float), colour.shape), SHADE, 0.35 * step(0.5, 0.2, y) + 0.75 * step(0.10, 0.0, past) * step(0.3, 0.5, y))
    colour = np.where(throat[..., None], pale, colour)
    colour *= (1 - 0.22 * (~throat & (behind >= 0)) * step(wedge + 0.22, wedge, past) * step(2.4, 1.8, y))[..., None]

    # Where fins stand on the body.
    colour *= (1 - 0.24 * (arc < 0.06) * (((d > 4.6) & (d < 5.95)) | ((d > 8.0) & (d < 9.5))))[..., None]
    colour = np.where((np.hypot((d - 4.42) / 0.36, (y - 0.66) / 0.24) < 1)[..., None], (50, 46, 54), colour)

    # The dark back runs on along the upper edge of the tail, the band spreads and turns orange at its end.
    fan = d + 0.16 * (noise(y * 9, d * 2, 24) - 0.5) - 0.10 * np.abs(y - AXIS)
    colour = mix(colour, (242, 176, 104), 0.75 * step(11.10, 11.26, fan) * band)
    colour = mix(colour, ORANGE, step(11.22, 11.36, fan))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.90, 0.95, 1.00, 1.02, 1.00, 1.04, 1.03, 1.05, 1.03, 1.05, 1.04, 1.02, 1.0])[..., None]

    head = paint_head(x, y, d, k, ring, t, arc, dark)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def border(d):
    """Height of the edge between the dark skull and the white cheek."""
    return np.interp(d, [0.4, 1.05, 1.35, 1.75, 2.2, 2.7, 3.2, 4.0], [1.10, 1.14, 1.12, 1.08, 1.05, 0.98, 0.91, 0.84])


def paint_head(x, y, d, k, ring, t, arc, dark):
    """Slate brown with black speckles above, pure white below, sharply parted."""
    head = dark.copy()
    # by height rather than by girth, so that the snout is not painted by its own short girth
    crown = np.interp(d, [0.0, 0.56, 1.18, 1.84, 2.95, 3.8], [1.50, 1.62, 1.88, 2.13, 2.50, 2.77])
    head *= np.interp(crown - y, [0.0, 0.25, 0.7, 1.2], [0.94, 1.02, 1.06, 0.98])[..., None]
    # Relief: the brow over the eye, the cheek muscle and the bulge of the gill cover.
    head *= (1 + 0.12 * step(0.75, 0.10, np.hypot(d - 2.35, (y - 1.62) * 1.1)))[..., None]
    head *= (1 + 0.15 * step(0.62, 0.10, np.hypot(d - 3.35, (y - 1.50) * 0.9)))[..., None]
    head *= (1 - 0.16 * line(d, y, [(2.80, 2.18), (2.86, 1.80), (2.80, 1.40), (2.66, 1.08)], 0.02, 0.10) * (k > 1.8))[..., None]
    head *= (1 - 0.34 * line(d, y, [(3.00, 2.12), (3.40, 2.20), (3.80, 2.16)], 0.015, 0.06) * (k > 1.5))[..., None]
    # the seam in the middle of the skull
    head *= (1 - 0.16 * (arc < 0.035) * step(1.4, 1.9, d))[..., None]

    # The white cheek and throat.
    edge = border(d) + 0.10 * ragged(d * 1.3, y, 31) * step(1.1, 1.6, d)
    below = np.clip(edge - y, 0, 2)
    white = mix(np.broadcast_to(np.array(WHITE, float), head.shape), (238, 230, 204), 0.6 * step(0.55, 0.95, below))
    white *= (1 - 0.07 * line(d, y, [(1.30, 0.86), (1.75, 0.80), (2.30, 0.72), (2.90, 0.62)], 0.015, 0.05))[..., None]
    # folds of the gill membrane
    for shift in (0.42, 0.20):
        fold = np.interp(y, [0.20, 0.36, 0.73, 1.25], [3.05, 3.40, 3.72, 3.92]) - shift
        white *= (1 - 0.10 * step(0.045, 0.015, np.abs(d - fold)) * step(1.0, 0.8, y))[..., None]
    pale = (y < edge) & (ring > 3.2)
    # the edge of the gill cover carries white skin
    rim = (ring > GILL_RING - 0.13) & (y < 1.92)
    head = np.where((pale | rim)[..., None], white, head)

    # The upper lip: a pale fleshy roll with a dark groove above it, which holds the whisker when it is laid back.
    jaw = (ring < MOUTH) & (k <= LIP + 0.01)
    lip = jaw & (k > 4.45 - 0.30 * step(3.0, 4.0, ring)) & (ring < 4.35)
    roll = ramp(k, [4.0, 4.35, 5.0, 5.5, 6.0], [(186, 166, 142), (206, 188, 162), (240, 228, 202), (222, 190, 168), (150, 98, 88)])
    head = np.where(lip[..., None], roll, head)
    head = mix(head, (40, 34, 38), 0.55 * jaw * step(0.42, 0.15, np.abs(k - 4.40)) * (k < 4.46) * step(4.4, 3.8, ring))
    groove = line(d, y, [(0.95, 1.20), (1.22, 1.17), (1.60, 1.11)], 0.022, 0.03) * (k > 3)
    head = mix(head, (44, 38, 42), 0.75 * groove)
    # fold at the corner of the mouth
    head = mix(head, (120, 96, 88), 0.65 * line(d, y, [(1.16, 1.02), (1.27, 0.90), (1.22, 0.74)], 0.012, 0.03) * (k > 4))

    # Nostrils: a pale little tube on the lip, a dark slit behind it.
    away = np.hypot((d - 0.40) * 0.8, y - 1.465)
    head = mix(head, (236, 230, 214), 0.95 * (away < 0.050) * (k > 1) * (ring > 1) * (ring < 2.6))
    head = mix(head, (22, 18, 22), 0.9 * (np.hypot(d - 0.84, (y - 1.62) * 1.5) < 0.045) * (k > 1.5))
    # The eye lies in pale skin, brightest before and above it, with a dark rim.
    socket = np.hypot(d - EYE["d"], (y - EYE["y"]) * 1.25) / EYE["radius"]
    skin = (x > 0.55) * (socket < 1.62) * step(1.75, 1.35, socket)
    head = mix(head, (206, 194, 170), 0.80 * skin * step(0.18, -0.10, (d - EYE["d"]) - 0.4 * (y - EYE["y"])))
    return head


def paint_jaw(attrs):
    """White like the throat, with a pale pinkish lip and a soft crease under it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.3, 1.9, 2.5, 2.95, 3.3, 4.0, 5.0],
                  [(190, 134, 118), (222, 190, 166), (240, 226, 202), (240, 230, 206), (228, 218, 194), (244, 238, 218), (250, 245, 228), (244, 237, 216)])
    colour *= (1 + 0.05 * (noise(d * 4, k * 2 + x * 3, 6) - 0.5))[..., None]
    # a soft shadow where the whiskers grow
    for line_ in CHIN:
        root = line_[0]
        colour *= (1 - 0.18 * step(0.14, 0.05, np.hypot(d - root[0], (x - root[1]) * 1.0)) * (k > 3))[..., None]
    return colour


def paint_eye(attrs):
    """A big dark pupil in a narrow slate iris, a pale rim, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius < 0.86)[..., None], ramp(b, [-0.8, 0.8], [(120, 122, 138), (84, 82, 100)]), np.array((196, 184, 160), float))
    colour = np.where((radius < 0.64)[..., None], (16, 16, 26), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.26)) < 0.13)[..., None], (240, 244, 244), colour)
    return colour, np.ones(radius.shape, bool)


def paint_barbel(island):
    """A strip from root to tip. The long whisker is dark at the root and bleaches out, those of the chin are white."""
    wide, high = BARBEL_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    side = np.array([1.0, 1.0, 1.0, 0.94, 0.94, 0.90, 0.90, 0.90])[:, None, None]
    if island == "long":
        colour = ramp(s, [0.0, 0.14, 0.34, 0.55, 1.0], [(66, 56, 56), (88, 76, 72), (176, 162, 146), (232, 224, 204), (252, 248, 234)])
    else:
        colour = ramp(s, [0.0, 0.15, 1.0], [(228, 220, 200), (248, 244, 230), (255, 252, 242)])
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


def paint_dorsal(m, p, q, fin):
    """Black at the base; between the black rays orange flames that run together into a bright margin."""
    flame = 0.55 - 0.16 * np.sin(np.pi * m.across) + 0.12 * (noise(m.position * 14, 0 * p, 41) - 0.5)
    glow = step(flame, flame + 0.14, m.along)
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(52, 46, 52), (62, 54, 58), (54, 44, 46), (60, 44, 42)])
    fire = ramp(m.along, [0.4, 0.65, 0.88, 1.0], [(176, 74, 36), (240, 106, 44), (255, 140, 70), (255, 184, 126)])
    colour = mix(colour, fire, glow)
    colour = mix(colour, (58, 42, 42), 0.62 * (m.ray < 0.020) * step(0.98, 0.72, m.along))
    # the leading spine, pale on its upper half
    colour = mix(colour, ramp(m.along, [0.0, 0.35, 0.6, 1.0], [(66, 56, 58), (92, 76, 70), (226, 170, 124), (250, 212, 168)]), step(0.10, 0.045, m.position))
    colour *= (1 - 0.24 * step(0.10, 0.0, m.along))[..., None]
    return colour, rounded(m, 0.025)


def paint_black(m, p, q, fin, seed, rim=None, tone=1.0):
    """Black fins: rays in a lighter slate, so that the shape reads, with a soft gleam across the middle."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(52, 48, 56), (66, 62, 72), (56, 52, 62), (46, 42, 52)])
    colour = mix(colour, (92, 87, 98), 0.55 * (m.ray < 0.020) * step(0.02, 0.2, m.along))
    colour *= (1 + 0.14 * (noise(m.position * 9, m.along * 4, seed) - 0.5) - 0.18 * step(0.12, 0.0, m.along))[..., None]
    colour *= tone  # the paired fins lie flat and catch the light from above
    if rim is not None:
        colour = mix(colour, rim, 0.80 * (edge_of(p, q, fin) < 0.035) * step(0.05, 0.2, m.position))
    return colour, rounded(m, 0.03)


def paint_pectoral(m, p, q, fin):
    """Black, with the stout pale spine along its leading edge."""
    colour, alpha = paint_black(m, p, q, fin, 71, tone=0.80)
    spine = step(0.105, 0.085, m.position)
    colour = mix(colour, ramp(m.along, [0.0, 0.12, 0.6, 0.9, 1.0], [(120, 104, 100), (244, 224, 196), (250, 232, 208), (240, 186, 150), (226, 150, 112)]), spine)
    return colour, alpha


def paint_adipose(m, p, q, fin):
    """Fleshy and dark like the back at its base, black beyond, with an orange-brown rim behind."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(76, 68, 70), (70, 62, 66), (52, 47, 54), (46, 41, 48)])
    colour *= (1 + 0.14 * (noise(p * 5, q * 6, 81) - 0.5))[..., None]
    colour = mix(colour, (204, 96, 48), 0.85 * (edge_of(p, q, fin) < 0.05) * step(0.12, 0.30, m.position))
    return colour, m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    """The red tail: glowing orange-red, deeper towards the edge, with darker red lines between the rays."""
    colour = ramp(m.along, [0.0, 0.18, 0.45, 0.80, 1.0], [(255, 146, 74), (255, 118, 54), (255, 98, 46), (248, 80, 44), (255, 122, 78)])
    colour *= (1 + 0.10 * (noise(m.position * 20, m.along * 4, 87) - 0.5))[..., None]
    middle = np.abs(m.across - 0.5) * m.gap
    colour = mix(colour, (200, 52, 34), 0.50 * (middle < 0.018) * step(0.10, 0.30, m.along))
    colour = mix(colour, (255, 166, 104), 0.45 * (m.ray < 0.018) * step(0.05, 0.25, m.along))
    # the dark of the back reaches into the upper edge of its base
    colour = mix(colour, (70, 48, 50), 0.85 * step(0.42, 0.22, m.along) * step(0.90, 0.97, m.position))
    return colour, rounded(m, 0.02)


FIN_PAINTERS = {
    "dorsal": paint_dorsal,
    "anal": lambda m, p, q, fin: paint_black(m, p, q, fin, 84, rim=(120, 78, 62)),
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_black(m, p, q, fin, 90, tone=0.80),
    "adipose": paint_adipose,
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 66, 62)), ("gills", (60, 34, 36))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 3, 7, FOLD - 1], [(222, 200, 172), (196, 150, 128), (128, 52, 50), (84, 30, 32)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 5)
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

    # Resting on the bottom or just above it: it breathes, the pectorals shift a little, the whiskers feel around.
    idle = animkit.Clip(4.0, 40)
    animkit.yaw_wave(idle, [("body", 0.3, 0), ("rear", 1.0, 50), ("tail", 1.6, 100), ("caudal_fin", 2.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 140)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l + 80), s * (4 + 4 * animkit.sine(phase, 1, l)), s * (2 + 3 * animkit.sine(phase, 1, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (1.5 + 1.5 * animkit.sine(phase, 1, l + 30))))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), s * (9 * animkit.sine(phase, 1, l) + 3 * animkit.sine(phase, 3, l)), s * (5 + 4 * animkit.sine(phase, 1, l + 70))))
        idle.rotate(f"chin_barbels_{side}", lambda phase, s=sign, l=lag: (2 + 3 * animkit.sine(phase, 1, l + 40), s * 6 * animkit.sine(phase, 2, l + 90), 0))
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 + 0.02 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: one heavy beat a second. The wave starts in mid-body and grows; the pectorals stay out like wings.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 8.0, 55), ("tail", 10.5, 115), ("caudal_fin", 12.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (6 + 2 * animkit.sine(phase, 1, 90 * s)), s * (6 + 2 * animkit.sine(phase, 1, 40))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4, 0, s * (6 + 3 * animkit.sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 34 + 4 * animkit.sine(phase, 1, 120), s * (8 + 3 * animkit.sine(phase, 1, 60 * s))))
        swim.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (8 + 3 * animkit.sine(phase, 1, 90), 2.5 * animkit.sine(phase, 1, 150), 0))
    swim.hold("dorsal_fin_1", "rotation", (-3, 0, 0))
    swim.rotate("anal_fin", lambda phase: (0, 0, 3.0 * animkit.sine(phase, 1, 120)))
    clips["swim"] = swim

    # Fleeing: four hard beats a second, dorsal fin laid down, paired fins and whiskers swept back.
    dart = animkit.Clip(0.25, 12)
    animkit.yaw_wave(dart, [("body", -4.2, 0), ("rear", 13.0, 55), ("tail", 17.0, 110), ("caudal_fin", 18.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 50, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (6, sign * 22, sign * 4))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 92 + 3 * animkit.sine(phase, 1, 120), s * 6))
        dart.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (84 + 3 * animkit.sine(phase, 1, 90), 0, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.62, 1))
    dart.hold("dorsal_fin_1", "rotation", (-10, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: slow and heavy. Head and tail lift and slap down twice, then it lies and gasps.
    flop = animkit.Clip(2.4, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.04 + 0.35 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -13), ("tail", -16), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (48 - 8 * max(0.0, curl(phase))), 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 106 + 4 * curl(phase), 0))
        flop.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (30, s * 50 + 3 * curl(phase), 0))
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
