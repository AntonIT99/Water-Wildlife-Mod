"""Semutundu, also bayad docmac (Bagrus docmak): model, texture and animations.

    python tools/species/semutundu.py            writes the three asset files
    python tools/species/semutundu.py --layout   writes a texture that shows the layout instead

A fish of 60 cm total length at real size: 16 units to the block, so 9.6 units from the upper lip to the end of
the thread on the upper lobe of the tail fin; the whiskers do not count. Lengths below are `d`, units behind the
lip; heights are `y` above the entity's origin, with the belly at 0.2. Proportions are measured on the plate in
Boulenger's "Fishes of the Nile", which also shows the head from above, and on photographs from the side: head
23 % of the total length, eye at 10 %, dorsal fin from 30 to 46 %, pelvic fins at 41 %, adipose fin from 48 to
72 %, anal fin from 57 to 68 %, tail stalk 7 % deep; body 17 % deep below the dorsal fin and nearly as wide.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "semutundu"
WIDTH, HEIGHT = 512, 256
DENSITY = 44        # texels per unit: a texel is about 1.4 mm of fish
EYE_DENSITY = 90
LENGTH = 9.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. The back climbs from the
# flat snout to the dorsal fin and sinks evenly from there to the tail.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.10, 1.500, 0.225, 0.800),
    (2.90, 1.850, 0.200, 0.775),
    (3.60, 1.815, 0.200, 0.730),
    (4.40, 1.700, 0.200, 0.650),
    (4.80, 1.640, 0.200, 0.600),
    (5.50, 1.520, 0.220, 0.490),
    (6.30, 1.350, 0.315, 0.365),
    (7.05, 1.170, 0.415, 0.255),
    (7.40, 1.130, 0.420, 0.200),
    (7.70, 1.150, 0.390, 0.140),
    (8.50, 1.150, 0.390, 0.140),
])
JOINTS = (4.80, 7.05, 7.70)         # body | rear | tail | caudal fin
AXIS = 0.77                         # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The front is a barrel with a narrower
# back and a flat belly, the tail an upright oval.
FRONT_SHAPE = np.array([(0.30, 0.035), (0.66, 0.175), (0.905, 0.385), (1.00, 0.620), (0.940, 0.815), (0.730, 0.945), (0.38, 0.994)])
TAIL_SHAPE = np.array([(0.40, 0.050), (0.74, 0.180), (0.95, 0.370), (1.00, 0.560), (0.90, 0.760), (0.67, 0.915), (0.35, 0.982)])
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry: from there the snout sweeps round to the sides, very broad and
# flat, half as wide as long already a finger behind the lip. On rings 0 to 4 the upper jaw has a crease (4), a
# rolled lip (5) and the lip's lower edge (6), then the palate. The skull is flat between the points 1; the
# slope between 2 and 3 carries the eye.
HEAD = [
    [(0.260, 0.000, 0.800), (0.170, 0.000, 0.775), (0.100, 0.000, 0.735), (0.045, 0.000, 0.685), (0.015, 0.000, 0.630),
     (0.000, 0.000, 0.580), (0.030, 0.000, 0.520), (0.180, 0.000, 0.545), (0.300, 0.000, 0.555)],
    [(0.290, 0.000, 0.808), (0.250, 0.180, 0.800), (0.180, 0.285, 0.755), (0.125, 0.360, 0.695), (0.090, 0.390, 0.630),
     (0.070, 0.400, 0.575), (0.100, 0.375, 0.515), (0.230, 0.200, 0.540), (0.330, 0.000, 0.555)],
    [(0.420, 0.000, 0.850), (0.390, 0.250, 0.842), (0.320, 0.430, 0.790), (0.260, 0.540, 0.705), (0.215, 0.585, 0.625),
     (0.190, 0.595, 0.565), (0.210, 0.560, 0.505), (0.290, 0.290, 0.535), (0.360, 0.000, 0.550)],
    [(0.620, 0.000, 0.918), (0.590, 0.300, 0.908), (0.530, 0.530, 0.845), (0.460, 0.665, 0.730), (0.410, 0.715, 0.615),
     (0.375, 0.720, 0.545), (0.385, 0.680, 0.485), (0.420, 0.340, 0.520), (0.460, 0.000, 0.535)],
    [(0.950, 0.000, 1.035), (0.930, 0.330, 1.022), (0.880, 0.590, 0.945), (0.810, 0.740, 0.780), (0.740, 0.780, 0.600),
     (0.690, 0.775, 0.510), (0.670, 0.725, 0.450), (0.680, 0.340, 0.490), (0.680, 0.000, 0.505)],
    # behind the corner of the mouth: the last points are the throat
    [(1.450, 0.000, 1.235), (1.430, 0.350, 1.215), (1.390, 0.630, 1.110), (1.340, 0.790, 0.895), (1.250, 0.825, 0.650),
     (1.080, 0.790, 0.455), (0.930, 0.700, 0.350), (0.850, 0.380, 0.305), (0.800, 0.000, 0.296)],
    # the bulge of the gill cover, then its edge, which runs forward below
    [(1.920, 0.000, 1.425), (1.900, 0.340, 1.395), (1.870, 0.645, 1.260), (1.890, 0.820, 1.000), (1.890, 0.865, 0.690),
     (1.760, 0.835, 0.440), (1.590, 0.720, 0.290), (1.460, 0.400, 0.240), (1.400, 0.000, 0.232)],
    [(2.120, 0.000, 1.508), (2.100, 0.320, 1.470), (2.070, 0.625, 1.320), (2.140, 0.810, 1.035), (2.210, 0.850, 0.690),
     (2.110, 0.825, 0.420), (1.930, 0.710, 0.270), (1.760, 0.400, 0.226), (1.670, 0.000, 0.220)],
]
STEP = (0.0, 0.0, 0.008, 0.036, 0.048, 0.044, 0.034, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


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
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 3.8) / 2.8, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.008 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.07, 0.14, 0.23, 0.29, 0.31, 0.29, 0.23, 0.14, 0.07)
    return [
        *head,
        shoulder,
        section([2.90, 2.90, 2.88, 2.84, 2.82, 2.78, 2.70, 2.60, 2.56]),
        section(3.80),
        section(JOINTS[0]),
        section(5.55),
        section(6.30),
        section(JOINTS[1]),
        section(JOINTS[2]),
        end,
    ]


MOUTH, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 7, 11, 14, 15
EYE = dict(d=1.010, y=0.915, radius=0.088)
EYE_RIM = 1.22  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (5, 5), "caudal": (410, 2), "dorsal": (2, 130), "adipose": (95, 130), "anal": (215, 130), "pectoral": (290, 130), "pelvic": (370, 130),
          "jaw": (425, 130), "eye": (95, 200), "long": (140, 210), "short": (140, 222), "nasal": (140, 234), "mouth": (250, 210), "gills": (260, 210), "thread": (270, 210), "fold": (280, 210)}
FOLD = 16  # length of the strip from the throat's edge into the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # The dorsal fin: short-based and high, a weak spine and nine soft rays whose tips stand free, the foremost drawn out.
    tips = [(3.62, 2.74), (3.96, 3.08), (3.99, 2.83), (4.05, 2.67), (4.15, 2.50), (4.23, 2.36), (4.33, 2.22), (4.41, 2.08), (4.49, 1.97), (4.56, 1.84)]
    dorsal = [((b, float(top(b)) - 0.01), t) for b, t in zip(np.linspace(2.92, 4.42, 10), tips)]
    # The adipose fin: long, low and thick, rising slowly to a round corner that hangs free behind.
    tips = along_contour([(4.98, 1.70), (5.40, 1.85), (5.85, 1.94), (6.30, 1.95), (6.66, 1.86), (6.90, 1.68), (6.97, 1.46), (6.90, 1.27)], 11)
    adipose = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(4.66, 6.74, 11), tips)]
    tips = along_contour([(5.70, 0.07), (5.92, -0.06), (6.20, -0.12), (6.50, -0.08), (6.68, 0.06), (6.70, 0.22), (6.64, 0.36)], 11)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(5.46, 6.50, 11), tips)]

    # Tail fin: deeply forked; the front edge of each lobe bends back to a pointed tip, the upper one ends in the thread.
    upper = [(8.40, 0.17), (8.54, 0.38), (8.71, 0.59), (8.90, 0.78), (9.10, 0.94), (8.78, 0.87), (8.40, 0.71), (8.04, 0.53)]
    lower = [(8.40, 0.17), (8.55, 0.36), (8.72, 0.54), (8.88, 0.69), (9.02, 0.80), (8.70, 0.74), (8.34, 0.61), (8.02, 0.48)]
    tips = [(r, AXIS - h) for r, h in lower[::-1]] + [(8.32, AXIS)] + [(r, AXIS + h) for r, h in upper]
    caudal = [((7.74, AXIS + 0.33 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.24, 0.10), (1.26, 0.00), (1.16, -0.16), (0.98, -0.29), (0.76, -0.38), (0.55, -0.42), (0.38, -0.40)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.17, -0.17, 11), tips)]
    tips = along_contour([(0.86, 0.17), (0.92, 0.09), (0.88, -0.06), (0.77, -0.20), (0.62, -0.29), (0.46, -0.31), (0.33, -0.25)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.105, -0.105, 7), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 1, 3, 6, 9], embed=0.10),
        "adipose": Fin(adipose, [0, 3, 6, 8, 10], embed=0.06),
        "anal": Fin(anal[::-1], [0, 2, 5, 8, 10], embed=0.09),
        "caudal": Fin(caudal, [0, 1, 3, 5, 8, 11, 13, 15, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 2, 4, 7, 10], embed=0.10),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], embed=0.10),
    }


# The thread on the upper lobe of the tail fin: d, height above the axis, half its width.
THREAD = [(8.90, 0.862, 0.040), (9.24, 0.950, 0.024), (9.60, 0.930, 0.012)]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.700, 0.390, z(2.36)])
PECTORAL_ALONG = unit([0.62, -0.10, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 0.42, -0.66]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.330, 0.270, z(4.00)])
PELVIC_ALONG = unit([0.48, -0.24, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.44, -0.50]), PELVIC_ALONG))

# The lower jaw: a shallow, broad trough, a little shorter than the upper one. Ring 0 is again the profile on the
# plane of symmetry. Points: middle of the floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.340, 0.000, 0.430), (0.170, 0.000, 0.508), (0.105, 0.000, 0.460), (0.130, 0.000, 0.405), (0.200, 0.000, 0.365), (0.360, 0.000, 0.325)],
    [(0.380, 0.000, 0.425), (0.240, 0.345, 0.500), (0.185, 0.372, 0.450), (0.205, 0.350, 0.392), (0.260, 0.290, 0.350), (0.390, 0.000, 0.318)],
    [(0.480, 0.000, 0.410), (0.360, 0.555, 0.482), (0.325, 0.600, 0.430), (0.345, 0.570, 0.368), (0.400, 0.420, 0.325), (0.500, 0.000, 0.302)],
    [(0.740, 0.000, 0.385), (0.660, 0.660, 0.440), (0.650, 0.712, 0.385), (0.660, 0.680, 0.328), (0.690, 0.460, 0.296), (0.740, 0.000, 0.284)],
    [(1.100, 0.000, 0.375), (1.050, 0.610, 0.396), (1.050, 0.630, 0.380), (1.050, 0.600, 0.360), (1.040, 0.420, 0.326), (0.980, 0.000, 0.306)],
]
JAW_CENTRES = [(ring[1][2] + ring[5][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.420, z(0.86)])
GAPE = 30  # degrees of a wide strike

# The whiskers of the right side: points d, x, y along each and how thick it is there. The first pair grows above
# the corner of the upper lip and trails along the flank to the pelvic fins.
LONG = [(0.440, 0.660, 0.640, 0.036), (0.800, 0.860, 0.665, 0.044), (1.600, 1.020, 0.650, 0.037), (2.500, 1.080, 0.610, 0.030),
        (3.500, 1.030, 0.530, 0.023), (4.550, 0.880, 0.400, 0.009)]
LONG_JOINT = 3  # the point at which the hind half bends
STRAP = 1.15    # how much higher than wide the long whiskers are
CHIN = [[(0.620, 0.520, 0.325, 0.034), (0.740, 0.720, 0.205, 0.027), (1.120, 0.880, 0.105, 0.020), (1.800, 0.960, 0.050, 0.008)],
        [(0.460, 0.270, 0.325, 0.032), (0.530, 0.400, 0.190, 0.025), (0.800, 0.500, 0.080, 0.018), (1.250, 0.550, 0.035, 0.008)]]
NASAL = [(0.400, 0.270, 0.815, 0.027), (0.480, 0.380, 1.000, 0.020), (0.880, 0.520, 1.200, 0.008)]
LONG_AT = np.array([LONG[0][1], LONG[0][2], z(LONG[0][0])])
LONG_BEND = np.array([LONG[LONG_JOINT][1], LONG[LONG_JOINT][2], z(LONG[LONG_JOINT][0])])
CHIN_AT = np.array([0.40, 0.325, z(0.54)])
NASAL_AT = np.array([NASAL[0][1], NASAL[0][2], z(NASAL[0][0])])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.08 * loft.density)


BARBEL_SIZE = (92, 6)


def tube(mesh, line, island, side, picks=None, high=1.0):
    """A whisker: a three-sided tube that thins out to a point, `high` times as high as wide. Its texture runs from the root (left) to the tip."""
    line = np.array(line, float)
    share = np.linspace(0, 1, len(line))
    centres = np.stack([line[:, 1] * side, line[:, 2], z(line[:, 0])], axis=1)
    around = []
    for i, centre in enumerate(centres):
        way = unit(centres[min(i + 1, len(centres) - 1)] - centres[max(i - 1, 0)])
        right = unit(np.cross(way, (0, 1, 0)))
        up = np.cross(right, way)
        radius = line[i, 3] * 0.62  # a triangle looks thinner than the circle around it
        around.append([centre + radius * (high * np.cos(a) * up + np.sin(a) * right) for a in np.radians([0, 120, 240])])
    if picks is not None:  # after the directions are known, so that two parts of one whisker meet
        picks = list(picks)
        centres, share, around = centres[picks], share[picks], [around[i] for i in picks]
    x, y = LAYOUT[island]
    for i in range(len(centres) - 1):
        middle = (centres[i] + centres[i + 1]) / 2
        u, v = x + 1 + share[i] * BARBEL_SIZE[0], x + 1 + share[i + 1] * BARBEL_SIZE[0]
        for k in range(3):
            m = (k + 1) % 3
            row = y + 1 + 2 * k
            mesh.add([around[i][k], around[i + 1][k], around[i + 1][m], around[i][m]], [(u, row + 0.2), (v, row + 0.2), (v, row + 1.8), (u, row + 1.8)],
                     inside=middle, island=island, mirrored=True)


FAR_TOLERANCE = 0.014


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.95, 0))
    body = model.bone("body", "root", (0, 0.95, z(3.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, float(top(2.92)), z(2.92)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(4.66)), z(4.66)))
    model.bone("anal_fin", "rear", (0, float(bot(5.46)), z(5.46)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "body", PELVIC_ORIGIN), ("barbel", "body", LONG_AT), ("chin_barbels", "jaw", CHIN_AT),
                                 ("nasal_barbel", "body", NASAL_AT)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"barbel_tip_{side}", f"barbel_{side}", LONG_BEND * (sign, 1, 1))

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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.32 if i == 0 else 0.13 if i < 3 else 0.0)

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
        reach = 0.05 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.88, 0.93, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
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
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.24 if i == 0 else 0.10 if i < 3 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.665, 0.440, z(0.60)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.640, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.690, 0.390, z(0.84)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Eyes: a low six-sided dome on the slope under the edge of the skull, looking where that face looks.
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

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.018) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.040) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Whiskers.
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.mesh(f"barbel_{name}"), LONG, "long", side, picks=range(LONG_JOINT + 1), high=STRAP)
        tube(model.mesh(f"barbel_tip_{name}"), LONG, "long", side, picks=range(LONG_JOINT, len(LONG)), high=STRAP)
        for line in CHIN:
            tube(model.mesh(f"chin_barbels_{name}"), line, "short", side)
        tube(model.mesh(f"nasal_barbel_{name}"), NASAL, "nasal", side)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The adipose fin is a fleshy wedge: two sheets, apart at the base and joined along the edge.
    fatty, thick_fin = parts["adipose"], model.mesh("dorsal_fin_2")
    for side in (1, -1):
        for quad in fatty.quads():
            points = [(side * thick * float(step(4.68, 5.90, p)), q, z(p)) for (p, q), thick in zip(quad, (0.075, 0.075, 0.0, 0.0))]
            thick_fin.add(points, [fatty.pixel(pq, DENSITY, LAYOUT["adipose"]) for pq in quad], outward=(side, 0, 0), island="adipose", attrs=[tuple(pq) for pq in quad], mirrored=side < 0)
    x, y = LAYOUT["thread"]
    for (a, high, wide), (b, low, thin) in zip(THREAD, THREAD[1:]):
        model.mesh("caudal_fin").add([(0, AXIS + h, z(d)) for d, h in ((a, high - wide), (b, low - thin), (b, low + thin), (a, high + wide))],
                                     [(x + 1.5, y + 4.5), (x + 4.5, y + 4.5), (x + 4.5, y + 1.5), (x + 1.5, y + 1.5)], outward=(-1, 0, 0), island="thread")
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "thread"),
                  without=("jaw", "chin_barbels_left", "chin_barbels_right", "nasal_barbel_left", "nasal_barbel_right"), tolerance=FAR_TOLERANCE)
    # The chin is deeper than `add_far` makes one from the throat: a simple one from the jaw itself.
    simple = model.far["jaw"] = Mesh()
    for i, j in ((0, 2), (2, 4)):
        for k, m in ((1, 4), (4, 5)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                simple.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                           inside=(0, 0.41, z(0.8)), island="jaw", mirrored=True)
    for side, name in ((1, "right"), (-1, "left")):
        for bone, picks in ((f"barbel_{name}", [0, LONG_JOINT]), (f"barbel_tip_{name}", [LONG_JOINT, len(LONG) - 1])):
            mesh = model.far[bone] = Mesh()
            tube(mesh, LONG, "long", side, picks=picks, high=STRAP)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the middle of the back (0) to the edge of the dark (1): slate with a breath of olive, paler down the flank, then the cream of the belly.
GROUND = ([0.00, 0.14, 0.32, 0.54, 0.74, 0.90, 1.00, 1.12, 1.30, 1.75],
          [(60, 64, 65), (67, 70, 69), (88, 89, 84), (122, 119, 108), (160, 155, 139), (194, 187, 169), (222, 215, 197), (242, 236, 219), (248, 243, 228), (248, 243, 229)])
CREAM = (244, 239, 224)
FIN_BASE = (140, 126, 116)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def border(d):
    """Share of the girth at which the dark of the flank ends: low on the shoulder, and hardly any pale belly is left on the tail stalk."""
    edge = np.interp(d, [1.8, 2.6, 3.6, 4.8, 6.0, 7.0, 7.7], [0.640, 0.625, 0.605, 0.610, 0.650, 0.730, 0.800])
    return edge + 0.050 * (noise(d * 1.9, 0.5, 61) - 0.5) + 0.028 * (noise(d * 6.5, 3.5, 62) - 0.5)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    depth = t / border(d) + 0.07 * (noise(d * 4.5, arc * 5.5, 1) - 0.5)
    colour = ramp(np.clip(depth, 0, 1.75), *GROUND)
    dark = step(1.0, 0.75, depth)
    colour = mix(colour, (104, 96, 70), 0.24 * step(0.35, 0.80, noise(d * 1.1, arc * 1.8, 3)) * dark)  # olive brown clouds
    # Many old fish are finely clouded on the hind part of the flank. No spots: it stays a soft marbling.
    a, b = 0.88 * d + 0.47 * arc, 0.88 * arc - 0.47 * d
    cloud = 0.6 * noise(a * 7.5, b * 7.0, 11) + 0.4 * noise(a * 15, b * 14, 12) - 0.5
    colour *= (1 + 0.24 * cloud * dark * step(2.6, 4.6, d) + 0.05 * (noise(d * 9, arc * 9, 4) - 0.5))[..., None]
    # The blocks of muscle show through as faint slanting folds that point forward at the lateral line.
    seam = np.interp(d, [2.2, 3.2, 4.8, 7.7], [0.400, 0.425, 0.440, 0.450])
    chevron = d + 1.05 * np.abs(t - seam) * girth * 0.55
    colour *= (1 - 0.065 * step(0.20, 0.90, np.sin(chevron * 2 * np.pi / 0.215)) * step(2.7, 3.5, d) * step(7.6, 7.2, d) * step(0.12, 0.22, t) * step(0.66, 0.56, t))[..., None]
    # The lateral line: a pale seam with a darker one under it.
    on = step(2.5, 3.1, d) * step(7.8, 7.5, d)
    colour = mix(colour, (176, 170, 152), 0.42 * step(0.024, 0.010, np.abs(t - seam) * girth) * on)
    colour *= (1 - 0.12 * step(0.026, 0.010, np.abs((t - seam) * girth - 0.032)) * on)[..., None]
    # The skin of the belly is thin and a little rosy before the pelvic fins and round the anal fin.
    colour = mix(colour, (232, 202, 184), 0.32 * step(1.10, 1.45, depth) * step(0.35, 0.8, noise(d * 1.7, arc * 2, 9)))
    colour = mix(colour, FIN_BASE, step(7.55, 7.92, d + 0.10 * (noise(y * 14, d * 3, 31) - 0.5)))  # runs over into the tail fin

    # In the shadow of the gill cover, and where fins stand on the body.
    past = d - np.interp(y, [0.222, 0.270, 0.420, 0.690, 1.035, 1.320], [1.68, 1.93, 2.11, 2.21, 2.14, 2.07])
    colour *= (1 - 0.32 * (ring >= GILL_RING + 1) * step(0.15, 0.0, past) * step(1.42, 1.15, y) * step(0.21, 0.30, y))[..., None]
    colour *= (1 - 0.16 * (arc < 0.045) * (((d > 2.88) & (d < 4.46)) | ((d > 4.66) & (d < 6.76))))[..., None]
    colour = mix(colour, (150, 128, 112), 0.45 * step(1.0, 0.6, np.hypot((d - 2.40) / 0.23, (y - 0.39) / 0.13)))

    # The flesh at the root of the tail fin turns to the light; this keeps its front edge from showing.
    colour *= np.interp(ring, [FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.05], [1.0, 0.85])[..., None]

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.95, 0.97, 1.00, 1.03, 1.01, 1.05, 1.03, 1.06, 1.03, 1.05, 1.04, 1.02, 1.0])[..., None]
    # The colour of the skull runs over into that of the back without a seam; on the side the gill cover parts them.
    head = mix(paint_head(x, y, d, k, ring, t, arc), colour, step(2.6, 1.8, k) * step(5.6, 7.0, ring))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(x, y, d, k, ring, t, arc):
    """Dark down to the level of the mouth, cream below; naked skin with the bones showing through."""
    crown = np.interp(d, [0.0, 0.26, 0.62, 0.95, 1.45, 2.21], [0.74, 0.81, 0.92, 1.04, 1.24, 1.54])
    # the edge between the dark side and the pale throat, by height
    edge = np.interp(d, [0.0, 0.4, 0.8, 1.2, 1.7, 2.2], [0.57, 0.55, 0.53, 0.49, 0.46, 0.44]) + 0.05 * (noise(d * 4, y * 3, 31) - 0.5)
    depth = np.clip((crown - y) / np.maximum(crown - edge, 0.04), 0, 1.6)
    head = ramp(depth, [0.0, 0.16, 0.40, 0.66, 0.86, 1.00, 1.14, 1.4],
                [(60, 63, 62), (64, 67, 64), (80, 81, 76), (112, 109, 99), (152, 146, 130), (204, 196, 177), (240, 233, 215), CREAM])
    head = mix(head, (104, 94, 66), 0.28 * step(0.40, 0.80, noise(d * 2, y * 3.2, 33)) * step(1.0, 0.7, depth))
    head *= (1 + 0.07 * (noise(d * 9, arc * 9, 34) - 0.5))[..., None]

    # The cheek leans outward at the top and lies in its own shade: this eases the step at its upper edge.
    head *= np.interp(k, [2.97, 3.03, 3.97, 4.03, 4.97], [1.0, 1.24, 1.16, 1.12, 1.0])[..., None]

    # A long groove runs down the middle of the skull between two low ridges, which end in the spike of bone at the nape.
    head *= (1 - 0.20 * step(0.036, 0.016, arc) * step(0.6, 0.9, d) * step(1.95, 1.60, d))[..., None]
    head *= (1 + 0.12 * step(0.11, 0.05, np.abs(arc - 0.13)) * step(0.5, 0.8, d) * step(2.1, 1.7, d))[..., None]
    # The jaw muscles bulge at both sides behind the eyes, paler than the bone between.
    head *= (1 + 0.10 * step(1.0, 0.4, np.hypot((d - 1.45) / 0.50, (arc - 0.52) / 0.17)))[..., None]

    # Relief: cheek and gill cover bulge, a fold behind the cheek.
    side = k > 1.9
    head *= (1 + 0.11 * side * step(1.0, 0.1, np.hypot((d - 1.35) * 2.2, (y - 0.74) * 3.0)))[..., None]
    head *= (1 + 0.12 * side * step(1.0, 0.1, np.hypot((d - 1.95) * 2.6, (y - 0.80) * 2.6)))[..., None]
    path = [(1.62, 1.14), (1.70, 0.94), (1.67, 0.70), (1.52, 0.46)]
    head *= (1 - 0.11 * side * line(d, y, path, 0.010, 0.07))[..., None]
    head *= (1 + 0.05 * side * line(d - 0.06, y, path, 0.012, 0.03))[..., None]
    # The gill cover ends in a pale hem of skin with a dark line before it.
    last = ring - (GILL_RING - 1)
    head *= (1 - 0.22 * side * step(0.20, 0.06, np.abs(last - 0.62)) * (y < 1.32))[..., None]
    head = mix(head, (186, 172, 150), 0.62 * side * step(0.74, 0.86, last) * step(1.32, 1.14, y))
    # folds of the gill membrane on the throat
    for shift in (0.36, 0.19):
        fold = np.interp(y, [0.222, 0.270, 0.420, 0.60], [1.68, 1.91, 2.07, 2.17]) - shift
        head *= (1 - 0.09 * step(0.034, 0.012, np.abs(d - fold)) * step(0.46, 0.36, y))[..., None]

    # The upper lip: a fleshy pinkish roll under a dark crease.
    jaw = (ring < MOUTH) & (k <= LIP + 0.01)
    roll = ramp(k, [4.2, 4.5, 5.0, 5.5, 6.0], [(132, 116, 102), (176, 156, 136), (212, 188, 164), (208, 172, 150), (166, 116, 102)])
    head = mix(head, roll, jaw * (k > 4.42) * step(4.45, 4.15, ring))
    head = mix(head, (54, 52, 48), 0.45 * jaw * step(0.34, 0.10, np.abs(k - 4.34)) * step(4.5, 4.0, ring))
    # the corner of the mouth: the crease runs on a little way into the cheek
    head = mix(head, (112, 92, 80), 0.50 * line(d, y, [(0.62, 0.49), (0.80, 0.445), (0.96, 0.400)], 0.010, 0.02) * (ring > 3.8))
    # a soft shadow where the long whisker grows
    head *= (1 - 0.22 * (x > 0.45) * step(0.12, 0.05, np.hypot(d - LONG[0][0], y - LONG[0][2])))[..., None]

    # Nostrils: the front one on the edge of the snout, the hind one at the root of the nasal whisker.
    head = mix(head, (26, 26, 26), 0.75 * (k > 1) * (k < 3.5) * step(0.045, 0.025, np.hypot(d - 0.190, x - 0.270)) * (ring < 2.5))
    head *= (1 - 0.30 * step(0.065, 0.025, np.hypot(d - NASAL[0][0], x - NASAL[0][1])) * (k < 2.4))[..., None]
    # The eye lies in a ring of darker skin with a pale brow above.
    socket = np.hypot(d - EYE["d"], (y - EYE["y"]) * 1.25) / EYE["radius"]
    head = mix(head, (50, 52, 50), 0.45 * (x > 0.4) * step(1.85, 1.35, socket))
    head *= (1 + 0.16 * (x > 0.4) * step(0.40, 0.1, np.abs(socket - 2.1)) * (y > EYE["y"]))[..., None]
    return head


def paint_jaw(attrs):
    """Cream like the throat; the lip a pale pinkish roll with a soft crease under it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.3, 1.9, 2.5, 2.95, 3.3, 4.0, 5.0],
                  [(164, 118, 104), (184, 146, 128), (202, 176, 154), (212, 194, 172), (196, 183, 163), (228, 220, 202), (240, 234, 217), CREAM])
    colour *= (1 + 0.05 * (noise(d * 6.5, k * 2 + x * 5, 6) - 0.5))[..., None]
    for whisker in CHIN:  # a soft shadow where the whiskers grow
        root = whisker[0]
        colour *= (1 - 0.18 * step(0.08, 0.03, np.hypot(d - root[0], x - root[1])) * (k > 3))[..., None]
    return colour


def paint_eye(attrs):
    """A dark pupil in a dull pale iris, a dark rim, one soft highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius < 0.80)[..., None], ramp(b, [-0.8, 0.8], [(160, 156, 136), (122, 120, 106)]), np.array((70, 71, 66), float))
    colour = np.where((radius < 0.50)[..., None], (15, 15, 20), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.15)[..., None], (190, 194, 190), colour)
    return colour, np.ones(radius.shape, bool)


def paint_barbel(island):
    """A strip from root to tip: the long whiskers are grey at the root and bleach out, those of the chin are cream, the nasal ones dark."""
    wide, high = BARBEL_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    side = np.array([1.0, 1.0, 1.0, 0.94, 0.94, 0.90, 0.90, 0.90])[:, None, None]
    colours = {"long": [(92, 88, 78), (128, 121, 107), (168, 159, 141), (196, 187, 168), (212, 204, 186)],
               "nasal": [(84, 82, 74), (100, 96, 86), (126, 120, 106), (146, 139, 124), (160, 152, 136)],
               "short": [(222, 210, 190), (230, 220, 200), (234, 226, 207), (234, 226, 207), (234, 226, 207)]}[island]
    return ramp(s, [0.0, 0.10, 0.30, 0.60, 1.0], colours) * side


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_fin(m, seed, colours, ray=(204, 176, 158), tone=1.0, rays=0.36, notch=0.03):
    """A fin with paler rays; `colours` run from the base to the edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], colours)
    colour = mix(colour, ray, rays * step(0.022, 0.010, m.ray) * step(0.02, 0.2, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 9, m.along * 4, seed) - 0.5) - 0.10 * step(0.12, 0.0, m.along))[..., None]
    return colour * tone, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_dorsal(m, p, q, fin):
    """The membrane ends before the tips of the rays, which gives the fin its ragged edge."""
    colour, alpha = paint_fin(m, 71, [(112, 105, 97), (156, 134, 122), (156, 124, 113), (112, 86, 79)], notch=0.09)
    return colour, alpha


def paint_adipose(m, p, q, fin):
    """Flesh, clouded like the back, with a thin reddish hem."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(86, 86, 81), (106, 101, 93), (134, 118, 107), (156, 118, 106)])
    colour *= (1 + 0.16 * (noise(p * 7, q * 7, 81) - 0.5))[..., None]
    return colour, m.inside & (m.along <= 1)


def paint_pectoral(m, p, q, fin):
    """Dusky above, with the stout pale spine along its leading edge and the saw teeth on the hind side of the spine."""
    colour, alpha = paint_fin(m, 74, [(122, 110, 100), (116, 98, 90), (112, 88, 82), (92, 70, 66)], tone=0.96, rays=0.28)
    spine = step(0.130, 0.095, m.position) * step(0.98, 0.90, m.along)
    colour = mix(colour, ramp(m.along, [0.0, 0.2, 0.8, 1.0], [(142, 132, 118), (184, 168, 148), (180, 152, 134), (140, 112, 102)]), spine)
    teeth = (m.position > 0.10) * (m.position < 0.17) * (np.sin(m.along * 2 * np.pi * 11) > 0) * step(0.2, 0.3, m.along) * step(0.95, 0.85, m.along)
    return mix(colour, (190, 170, 150), 0.55 * teeth), alpha


def paint_caudal(m, p, q, fin):
    """Reddish grey, dusky at the root and along the hind edge."""
    colour, alpha = paint_fin(m, 87, [FIN_BASE, (168, 138, 126), (168, 126, 115), (118, 86, 80)])
    return mix(colour, (138, 109, 99), 0.60 * step(0.09, 0.03, np.minimum(m.position, 1 - m.position))), alpha


FIN_PAINTERS = {
    "dorsal": paint_dorsal,
    "anal": lambda m, p, q, fin: paint_fin(m, 84, [(224, 208, 190), (208, 174, 156), (180, 136, 123), (132, 96, 88)]),
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_fin(m, 90, [(184, 166, 148), (156, 128, 115), (130, 100, 91), (100, 75, 70)], tone=0.96, rays=0.28),
    "adipose": paint_adipose,
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (178, 104, 98)), ("gills", (72, 54, 47)), ("thread", (134, 101, 92))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 3, 7, FOLD - 1], [(226, 214, 192), (200, 160, 146), (150, 82, 78), (96, 44, 44)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 4)
    for name in ("long", "short", "nasal"):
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
    sides = (("right", 1), ("left", -1))

    # Holding its place just above the bottom: breathing, sculling with the pectorals, whiskers adrift.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.6, 50), ("tail", 2.6, 100), ("caudal_fin", 3.8, 150)])
    for side, sign in sides:
        lag = 0 if sign > 0 else 140
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l + 80), s * 5 * animkit.sine(phase, 2, l), s * (2 + 6 * animkit.sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (1.5 + 2 * animkit.sine(phase, 1, l + 30))))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (1.5 * animkit.sine(phase, 1, l), s * (-6 + 4 * animkit.sine(phase, 1, l)), 0))
        idle.rotate(f"barbel_tip_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l + 80), s * (-4 + 8 * animkit.sine(phase, 1, l + 80)), 0))
        idle.rotate(f"chin_barbels_{side}", lambda phase, s=sign, l=lag: (0, s * 6 * animkit.sine(phase, 1, l + 90), s * (2 + 2 * animkit.sine(phase, 1, l + 40))))
        idle.rotate(f"nasal_barbel_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 1, l + 50), s * 7 * animkit.sine(phase, 1, l + 20), 0))
    idle.rotate("jaw", lambda phase: (2.2 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising near the bottom at 0.6 lengths a second, a good beat a second. The heavy front hardly swings, the
    # wave runs down the slim hind part, the long whiskers trail along the flanks.
    swim = animkit.Clip(0.8, 20)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 6.5, 55), ("tail", 9.0, 115), ("caudal_fin", 12.0, 165)])
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (8 + 1.5 * animkit.sine(phase, 1, 90 * s)), s * (3 + 1.5 * animkit.sine(phase, 1, 40))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (3, 0, s * (4 + 2 * animkit.sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, -s * 3 + 2 * animkit.sine(phase, 1, 60), 0))
        swim.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, -s * 2 + 5 * animkit.sine(phase, 1, 130), 0))
        swim.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (0, s * 8 + 3 * animkit.sine(phase, 1, 150), s * 4))
        swim.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-10, s * 3 + 4 * animkit.sine(phase, 1, 120), 0))
    swim.hold("dorsal_fin_1", "rotation", (-2, 0, 0))
    swim.rotate("anal_fin", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, dorsal fin laid down, paired fins pressed to the body.
    dart = animkit.Clip(0.1667, 14)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 11.0, 55), ("tail", 14.0, 110), ("caudal_fin", 17.0, 165)])
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 28, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (3, sign * 20, sign * 3))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 2 + 2 * animkit.sine(phase, 1, 60), 0))
        dart.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, -s * 2 + 5 * animkit.sine(phase, 1, 130), 0))
        dart.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (0, s * 18 + 3 * animkit.sine(phase, 1, 90), s * 4))
        dart.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-22, s * 6 + 3 * animkit.sine(phase, 1, 120), 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    dart.hold("dorsal_fin_1", "rotation", (-8, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: head and tail lift and slap down three times, then it lies and gasps.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.10 + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -13), ("tail", -16), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in sides:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (28 - 6 * max(0.0, curl(phase))), 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 2 + 2 * curl(phase), 0))
        flop.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, -5 * curl(phase), 0))
        flop.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (0, s * 20 + 3 * curl(phase), 0))
        flop.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-18, s * 4 + 4 * curl(phase), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    for side in ("left", "right"):  # the chin whiskers keep hanging instead of piercing the throat
        gape.hold(f"chin_barbels_{side}", "rotation", (-20, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
