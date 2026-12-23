"""Wels catfish (Silurus glanis): model, texture and animations.

    python tools/species/wels_catfish.py            writes the three asset files
    python tools/species/wels_catfish.py --layout   writes a texture that shows the layout instead

An adult of 150 cm total length at real size: 16 units to the block, so 24 units from the tip of the lower
jaw to the edge of the tail fin; the barbels do not count. Lengths below are `d`, units behind that tip;
heights are `y` above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of
living fish taken from the side: gill cover up to 20 % of the total length, eye at 6 %, greatest depth 15.7 %,
dorsal fin at 29 %, pelvic fins at 36 %, anal fin from 42 % to the tail fin. The head is as wide as the body is
deep. Behind the belly the fish is pressed flat from side to side.

The anal fin is more than half as long as the fish and has to bend with it: every bone of the body carries its
own piece, cut exactly at the joints. The pieces are flat and lie in the plane the joints turn in, so their
edges stay together however far the body bends.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "wels_catfish"
WIDTH, HEIGHT = 512, 512
DENSITY = 36        # texels per unit: a texel is about 1.7 mm of fish
EYE_DENSITY = 60
LENGTH = 24.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (4.30, 3.580, 0.240, 1.940),
    (5.60, 3.830, 0.200, 1.900),
    (6.60, 3.940, 0.200, 1.820),
    (7.40, 3.965, 0.205, 1.720),
    (8.60, 3.940, 0.250, 1.500),
    (9.90, 3.850, 0.350, 1.230),
    (11.2, 3.720, 0.470, 1.000),
    (13.0, 3.500, 0.630, 0.770),
    (14.8, 3.250, 0.770, 0.600),
    (16.5, 3.010, 0.880, 0.470),
    (18.2, 2.790, 0.970, 0.360),
    (20.0, 2.580, 1.070, 0.260),
    (21.6, 2.440, 1.170, 0.170),
    (22.6, 2.440, 1.170, 0.170),
])
JOINTS = (7.40, 11.2, 14.8, 18.2, 21.6)     # body | middle | rear | tail | stalk | caudal fin
AXIS = 1.805                                # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Round in front with a broad belly;
# the tail is a blade, thickest above the middle, that narrows down to the anal fin.
FRONT_SHAPE = np.array([(0.42, 0.028), (0.76, 0.120), (0.94, 0.290), (1.00, 0.510), (0.94, 0.715), (0.75, 0.890), (0.41, 0.980)])
TAIL_SHAPE = np.array([(0.36, 0.030), (0.68, 0.120), (0.90, 0.270), (1.00, 0.460), (0.90, 0.670), (0.64, 0.850), (0.32, 0.960)])
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. It is broad and flat. Ring 0 is no
# cross-section but the profile of the snout on the plane of symmetry: from there the snout sweeps round to the
# corners of the mouth in a wide arc. Point 3 is the rounded edge of the flat crown; the tiny eye lies below it.
HEAD = [
    [(1.000, 0.000, 2.660), (0.660, 0.000, 2.540), (0.430, 0.000, 2.400), (0.300, 0.000, 2.240), (0.250, 0.000, 2.080),
     (0.245, 0.000, 1.930), (0.310, 0.000, 1.800), (0.700, 0.000, 1.840), (1.000, 0.000, 1.840)],
    [(1.050, 0.000, 2.675), (0.800, 0.462, 2.595), (0.590, 0.616, 2.440), (0.430, 0.671, 2.255), (0.355, 0.676, 2.070),
     (0.335, 0.671, 1.915), (0.390, 0.638, 1.785), (0.750, 0.330, 1.830), (1.000, 0.000, 1.830)],
    [(1.250, 0.000, 2.740), (1.100, 0.594, 2.685), (0.870, 0.935, 2.520), (0.680, 1.095, 2.285), (0.590, 1.133, 2.045),
     (0.565, 1.133, 1.870), (0.600, 1.084, 1.735), (0.850, 0.550, 1.800), (1.100, 0.000, 1.800)],
    [(1.550, 0.000, 2.830), (1.450, 0.687, 2.770), (1.250, 1.166, 2.570), (1.060, 1.406, 2.270), (0.960, 1.472, 1.940),
     (0.920, 1.461, 1.755), (0.930, 1.401, 1.615), (1.050, 0.654, 1.720), (1.200, 0.000, 1.720)],
    # the corner of the mouth
    [(1.960, 0.000, 2.945), (1.900, 0.749, 2.875), (1.760, 1.305, 2.645), (1.620, 1.594, 2.260), (1.480, 1.696, 1.830),
     (1.390, 1.675, 1.590), (1.320, 1.594, 1.430), (1.350, 0.749, 1.520), (1.400, 0.000, 1.520)],
    # behind it: the last points are the throat
    [(2.500, 0.000, 3.075), (2.450, 0.762, 2.995), (2.350, 1.360, 2.725), (2.250, 1.689, 2.270), (2.150, 1.808, 1.720),
     (2.000, 1.720, 1.200), (1.850, 1.391, 0.860), (1.650, 0.772, 0.730), (1.600, 0.000, 0.710)],
    # the cheek, then the bulge of the gill cover, then its edge, which runs forward below
    [(3.300, 0.000, 3.260), (3.250, 0.800, 3.165), (3.150, 1.420, 2.860), (3.100, 1.785, 2.340), (3.050, 1.905, 1.700),
     (2.900, 1.810, 1.110), (2.650, 1.465, 0.660), (2.400, 0.800, 0.465), (2.300, 0.000, 0.435)],
    [(3.950, 0.000, 3.445), (3.900, 0.840, 3.345), (3.850, 1.500, 3.020), (3.950, 1.865, 2.440), (4.000, 1.990, 1.740),
     (3.850, 1.890, 1.070), (3.500, 1.550, 0.530), (3.100, 0.840, 0.320), (2.950, 0.000, 0.295)],
    [(4.450, 0.000, 3.605), (4.420, 0.850, 3.500), (4.400, 1.520, 3.160), (4.650, 1.870, 2.540), (4.850, 1.990, 1.770),
     (4.700, 1.900, 1.060), (4.250, 1.560, 0.490), (3.700, 0.840, 0.255), (3.500, 0.000, 0.235)],
]
STEP = (0.0, 0.0, 0.012, 0.060, 0.120, 0.115, 0.080, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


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
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 7.4) / 6.0, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), 0.012 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the fin
    end = section(JOINTS[4]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.97
    end[:, 2] += (0.20, 0.30, 0.46, 0.60, 0.66, 0.60, 0.46, 0.30, 0.20)
    return [
        *head,
        shoulder,
        section([5.70, 5.70, 5.70, 5.80, 5.85, 5.75, 5.55, 5.35, 5.30]),
        section(JOINTS[0]),
        section(8.60),
        section(9.90),
        section(JOINTS[1]),
        section(JOINTS[1]),     # twice: from here on the skin lies elsewhere on the texture
        section(13.0),
        section(JOINTS[2]),
        section(16.5),
        section(JOINTS[3]),
        section(20.0),
        section(JOINTS[4]),
        end,
    ]


MOUTH, GILL_RING, FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_STALK, FIRST_CAUDAL = 5, 8, 11, 15, 17, 19, 21
EYE = dict(d=1.480, y=2.060, radius=0.150)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "hind": (2, 212), "anal": (2, 342), "caudal": (420, 2), "jaw": (424, 96), "pelvic": (426, 190), "pectoral": (2, 416),
          "dorsal": (124, 416), "eye": (170, 416), "long": (204, 416), "short": (204, 428), "mouth": (300, 416), "gills": (312, 416), "fold": (324, 416)}
FOLD = 20  # length of the strip from the throat's edge into the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Lower edge of the anal fin: low, even, rounded at both ends, the last rays almost touching the tail fin.
ANAL_EDGE = [(10.42, 0.080), (10.72, -0.230), (11.20, -0.450), (12.00, -0.550), (13.20, -0.560), (14.80, -0.490), (16.50, -0.360), (18.20, -0.190),
             (19.60, 0.010), (20.70, 0.230), (21.45, 0.440), (21.92, 0.660), (22.02, 0.880), (21.90, 1.070)]
ANAL_CUTS = (10.02, 11.2, 13.0, 14.8, 16.5, 18.2, 20.0, 21.2, 22.08)


class LongFin:
    """The anal fin: like `Fin`, but its faces are cut along upright lines, some of them through the joints."""

    def __init__(self, rays, cuts, pad=0.03, embed=0.14):
        self.rays = np.asarray(rays, float)
        self.inner = self.rays[:, 0] + (0, embed)
        cuts, tips = np.asarray(cuts, float), self.rays[:, 1]
        upper = bot(cuts) + embed
        lower = np.interp(cuts, tips[:, 0], tips[:, 1]) - pad
        for _ in range(8):  # down until every tip lies inside
            for i in range(len(cuts) - 1):
                within_ = (tips[:, 0] >= cuts[i]) & (tips[:, 0] <= cuts[i + 1])
                if within_.any():
                    over = (np.interp(tips[within_, 0], cuts[i:i + 2], lower[i:i + 2]) - tips[within_, 1] + pad).max()
                    if over > 0:
                        lower[i:i + 2] -= over
        self.cuts, self.upper, self.lower = cuts, upper, lower
        self.low, self.high = np.array([cuts[0], lower.min()]), np.array([cuts[-1], upper.max()])

    size, pixel = Fin.size, Fin.pixel

    def add_to(self, mesh_at, corner):
        for i in range(len(self.cuts) - 1):
            a, b = self.cuts[i], self.cuts[i + 1]
            quad = np.array([(a, self.upper[i]), (b, self.upper[i + 1]), (b, self.lower[i + 1]), (a, self.lower[i])])
            mesh_at((a + b) / 2).add([(0, q, z(p)) for p, q in quad], [self.pixel(pq, DENSITY, corner) for pq in quad], outward=(-1, 0, 0),
                                     island="anal", attrs=[tuple(pq) for pq in quad])


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # The dorsal fin: four or five soft rays, a narrow upright flag.
    tips = along_contour([(7.04, 4.80), (7.18, 4.96), (7.34, 4.97), (7.46, 4.84), (7.50, 4.62), (7.44, 4.38)], 6)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(6.72, 7.14, 6), tips)]
    bases = np.linspace(10.10, 21.50, 56)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(ANAL_EDGE, 56))]

    # Tail fin: small, cut almost straight with round corners, reaching a little further down than up.
    half = [(LENGTH - 0.03, 0.0), (LENGTH, 0.35), (LENGTH - 0.06, 0.66), (LENGTH - 0.22, 0.90), (LENGTH - 0.50, 1.02), (LENGTH - 0.86, 1.02), (LENGTH - 1.24, 0.92)]
    half = along_contour(half, 9)
    tips = [(r, AXIS - 1.16 * h) for r, h in half[:0:-1]] + [(r, AXIS + 0.86 * h) for r, h in half]
    caudal = [((21.75, AXIS + 0.60 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(2.42, 0.62), (2.66, 0.48), (2.76, 0.18), (2.70, -0.20), (2.46, -0.62), (2.06, -0.96), (1.58, -1.10), (1.12, -1.02), (0.80, -0.80)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.34, -0.34, 13), tips)]
    tips = along_contour([(1.02, 0.46), (1.32, 0.44), (1.54, 0.24), (1.62, -0.04), (1.52, -0.34), (1.26, -0.56), (0.94, -0.60), (0.64, -0.46)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.20, -0.20, 9), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5], embed=0.16),
        "anal": LongFin(anal, ANAL_CUTS),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.12),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.20),
        "pelvic": Fin(pelvic, [0, 3, 6, 8], embed=0.14),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([1.700, 1.080, z(5.10)])
PECTORAL_ALONG = unit([0.72, -0.16, 0.68])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 0.70, -0.55]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.560, 0.360, z(8.60)])
PELVIC_ALONG = unit([0.44, -0.40, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.45, -0.70]), PELVIC_ALONG))

# The lower jaw: a wide trough that juts out over the upper one. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the jaw, edge of the chin,
# middle of the chin.
JAW = [
    [(0.550, 0.000, 1.500), (0.300, 0.000, 1.800), (0.000, 0.000, 1.700), (0.050, 0.000, 1.430), (0.240, 0.000, 1.200), (0.520, 0.000, 1.060)],
    [(0.620, 0.000, 1.480), (0.380, 0.630, 1.785), (0.110, 0.680, 1.680), (0.150, 0.640, 1.410), (0.340, 0.490, 1.165), (0.600, 0.000, 1.010)],
    [(0.800, 0.000, 1.400), (0.590, 1.075, 1.735), (0.390, 1.155, 1.615), (0.430, 1.110, 1.330), (0.600, 0.840, 1.060), (0.820, 0.000, 0.920)],
    [(1.100, 0.000, 1.300), (0.920, 1.390, 1.615), (0.790, 1.480, 1.480), (0.820, 1.420, 1.190), (0.940, 1.040, 0.940), (1.100, 0.000, 0.830)],
    [(1.400, 0.000, 1.200), (1.300, 1.580, 1.435), (1.220, 1.655, 1.300), (1.240, 1.595, 1.030), (1.320, 1.150, 0.830), (1.400, 0.000, 0.755)],
    [(2.000, 0.000, 1.100), (1.840, 1.500, 1.230), (1.800, 1.600, 1.100), (1.780, 1.540, 0.930), (1.740, 1.080, 0.780), (1.740, 0.000, 0.725)],
]
JAW_CENTRES = [(ring[1][2] + ring[5][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 1.36, z(1.76)])
GAPE = 32  # degrees of a wide strike

# The barbels of the right side: points d, x, y along each and how thick it is there. In life the long ones are
# held out in front, feeling the way.
LONG = [(0.78, 1.24, 2.000, 0.130), (0.22, 1.72, 2.080, 0.116), (-0.70, 2.36, 2.020, 0.102), (-1.80, 3.02, 1.760, 0.090),
        (-2.90, 3.56, 1.320, 0.078), (-3.86, 3.94, 0.760, 0.062), (-4.50, 4.14, 0.220, 0.034)]
CHIN = [[(0.98, 1.10, 0.960, 0.074), (0.80, 1.24, 0.460, 0.062), (0.84, 1.34, -0.140, 0.030)],
        [(0.52, 0.46, 1.060, 0.070), (0.28, 0.54, 0.600, 0.058), (0.26, 0.60, 0.060, 0.028)]]
LONG_AT = np.array([LONG[0][1], LONG[0][2], z(LONG[0][0])])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.08 * loft.density)


BARBEL_SIZE = (80, 6)


def tube(mesh, line, island, side, picks=None, wide=1.0):
    """A barbel: a three-sided tube that thins out to a point. Its texture runs from the root (left) to the tip."""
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
        radius = line[i, 3] * 0.62 * wide  # a triangle looks thinner than the circle around it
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


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 2.00, 0))
    body = model.bone("body", "root", (0, 2.00, z(5.2)))
    trunk = model.bone("middle", "body", middle(JOINTS[0]))
    rear = model.bone("rear", "middle", middle(JOINTS[1]))
    tail = model.bone("tail", "rear", middle(JOINTS[2]))
    stalk = model.bone("stalk", "tail", middle(JOINTS[3]))
    caudal = model.bone("caudal_fin", "stalk", middle(JOINTS[4]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(6.72), z(6.72)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "middle", PELVIC_ORIGIN), ("barbel", "body", LONG_AT)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)
    chin_barbels = model.bone("chin_barbels", "jaw", (0, 1.00, z(0.76)))

    # The skin lies on the texture in two rows, cut at a joint. From here on its flat coordinates are texels of the picture.
    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    for name, part in (("skin", slice(0, FIRST_REAR)), ("hind", slice(FIRST_REAR, None))):
        low = np.floor(np.concatenate(loft.flat[part]).min(axis=0))
        for flat in loft.flat[part]:
            flat += np.array(LAYOUT[name]) - low

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.6 if i == 0 else 0.3 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_MIDDLE else trunk if i < FIRST_REAR - 1 else rear if i < FIRST_TAIL else tail if i < FIRST_STALK else stalk if i < FIRST_CAUDAL else caudal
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

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends, so
    # it reaches further forward the wider the body is. It shows the skin behind the joint mirrored, at its true size.
    for index, mesh in ((FIRST_MIDDLE, trunk), (FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_STALK, stalk), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.08 + 0.40 * ring[:, 0].max()
        inner = (ring - centre) * (0.86, 0.95, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            corners = [(inner, 0, k), (ring, 1, k), (ring, 1, k + 1), (inner, 0, k + 1)]
            for side in (1, -1):
                mesh.add([line[j] * (side, 1, 1) for line, _, j in corners], [loft.flat[index][j] + (0 if at else reach * DENSITY, 0) for _, at, j in corners],
                         inside=centre, island="skin", mirrored=True)

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0))
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.5 if i == 0 else 0.2 if i < 3 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([1.500, 1.440, z(1.20)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([1.42, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([1.52, 1.24, z(1.76)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Eyes: a low six-sided dome under the edge of the crown, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 3), (4, 3), (4, 4), (3, 4))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.030) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.070) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Barbels.
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.mesh(f"barbel_{name}"), LONG, "long", side)
        for line in CHIN:
            tube(chin_barbels, line, "short", side)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    parts["anal"].add_to(lambda d: trunk if d < JOINTS[1] else rear if d < JOINTS[2] else tail if d < JOINTS[3] else stalk, LAYOUT["anal"])
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, np.zeros(2), {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, FIRST_REAR - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_STALK),
                                      "stalk": (FIRST_STALK, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "anal"),
                  without=("jaw", "chin_barbels"), tolerance=FAR_TOLERANCE)
    # The chin juts out in front of the lip, further than `add_far` makes one from the throat: a simple one from the jaw itself.
    simple = model.far["jaw"] = Mesh()
    for i, j in ((0, 2), (2, 4)):
        for k, m, shown in ((1, 3, 1.9), (3, 5, 5)):   # the upper face shows the brown of the lip alone: the pale chin would shine out in front
            corners = [(i, k), (j, k), (j, m), (i, m)]
            places = [chin.flat[a][b] if b == k or shown == m else chin.flat[a][1] + (shown - 1) * (chin.flat[a][2] - chin.flat[a][1]) for a, b in corners]
            for side in (1, -1):
                simple.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [uv + chin_corner for uv in places],
                           inside=(0, 1.3, z(1.6)), island="jaw", mirrored=True)
    for side, name in ((1, "right"), (-1, "left")):
        mesh = model.far[f"barbel_{name}"] = Mesh()
        tube(mesh, LONG, "long", side, picks=[0, 3, 6], wide=1.15)
    return model, parts


FAR_TOLERANCE = 0.0100


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

PALE = (236, 229, 192)      # the flakes of the marbling
CREAM = (238, 234, 218)     # the belly


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def half_girth(d):
    stations = [4.3, 5.6, 6.6, 7.4, 8.6, 9.9, 11.2, 13.0, 14.8, 16.5, 18.2, 20.0, 21.6]
    lengths = [np.sum(np.hypot(*np.diff(section(at)[:, :2], axis=0).T)) for at in stations]
    return np.interp(d, stations, lengths)


def clouds(d, s, seed, size):
    """Noise 0..1 whose blotches are about `size` units wide, with smaller ones that fray their edges."""
    a = noise(d / size + 0.35 * noise(d * 2.1, s * 2.1, seed + 7), s / size, seed)
    b = noise(d / size * 2.3 + 9, s / size * 2.3, seed + 1)
    c = noise(d / size * 5.1 + 4, s / size * 5.1, seed + 2)
    return 0.56 * a + 0.30 * b + 0.14 * c


def flakes(d, s, crowd, cell, seed):
    """Angular pale flakes with torn edges, as the marbling of the skin is made of: in each cell of a net at most one,
    pushed about and turned, there with the chance `crowd`. Returns how strong the flake at each place is, 0..1."""
    best = np.zeros(d.shape)
    # neighbouring rows are shifted, so that no lines show
    row = np.floor(s / cell)
    torn = 0.42 * (noise(d / cell * 2.3, s / cell * 2.3, seed + 6) - 0.5) + 0.30 * (noise(d / cell * 4.9, s / cell * 4.9, seed + 7) - 0.5)
    for oy in (-1, 0, 1):
        iy = row + oy
        slide = 0.5 * (iy % 2)
        column = np.floor(d / cell - slide)
        for ox in (-1, 0, 1):
            ix = column + ox
            a, b, size, turn, here, tone = (cell_random(ix, iy, seed + i) for i in range(6))
            p, q = d / cell - (ix + slide + 0.12 + 0.76 * a), s / cell - (iy + 0.12 + 0.76 * b)
            c, w = np.cos(np.pi * turn), np.sin(np.pi * turn)
            u, v = np.abs(p * c + q * w), np.abs(q * c - p * w) * 1.35
            off = 0.55 * np.maximum(u, v) + 0.45 * np.hypot(u, v) + torn
            radius = 0.26 + 0.46 * size
            best = np.maximum(best, step(radius + 0.04, radius - 0.05, off) * (here < crowd) * (0.40 + 0.60 * tone))
    return best


def hide(d, s, t):
    """Colour of the naked skin at `d`, `s` units round from the middle of the back, which is the share `t` of the
    way to the belly. On the anal fin `s` and `t` run on beyond the belly, so that the marbling goes on there."""
    hind = step(8.6, 13.0, d)       # the belly ends, the blade of the tail begins
    front = ramp(t, [0.0, 0.12, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0],
                 [(74, 73, 58), (80, 79, 63), (100, 99, 82), (120, 118, 100), (142, 139, 122), (180, 176, 158), (218, 213, 196), CREAM])
    blade = ramp(t, [0.0, 0.12, 0.30, 0.55, 0.80, 1.0, 1.2],
                 [(70, 70, 57), (77, 77, 62), (96, 97, 82), (112, 113, 100), (112, 114, 106), (104, 108, 104), (84, 88, 88)])
    colour = mix(front, blade, hind)
    broad = clouds(d, s, 3, 2.4)
    colour = colour * (1 + 0.34 * (broad - 0.5))[..., None]
    # Marbling: pale flakes that crowd together into clouds on the flank, few and dim towards the back, wide apart on the tail.
    crowd = np.interp(t, [0.10, 0.20, 0.32, 0.50, 0.78, 0.95, 1.10, 1.30], [0.00, 0.22, 0.52, 0.66, 0.66, 0.54, 0.44, 0.05])
    crowd = crowd * np.interp(d, [4.4, 5.8, 7.5, 14.5, 18.5, 21.5], [0.40, 0.75, 1.0, 1.0, 0.80, 0.50]) + 1.5 * (clouds(d, s, 5, 1.9) - 0.5) * step(0.10, 0.25, t)
    crowd = np.clip(crowd, 0, 0.9)
    pale = np.maximum(flakes(d, s, crowd, 0.44, 100), 0.85 * flakes(d + 0.2, s + 0.1, 0.60 * crowd, 0.27, 120))
    # soft, dimmer clouds that tie them together
    haze = 0.26 * step(0.50, 0.60, clouds(d + 53, s, 27, 0.75) + 0.30 * (crowd - 0.5))
    pale = np.maximum(pale, haze * step(0.2, 0.4, t))
    bright = np.interp(t, [0.0, 0.2, 0.45, 0.8, 1.1, 1.3], [0.30, 0.54, 0.94, 0.94, 0.66, 0.30])
    tint = mix(np.broadcast_to(np.array(PALE, float), colour.shape), (238, 233, 212), 0.8 * step(0.5, 0.9, t))
    tint = mix(tint, (150, 144, 104), 0.7 * step(0.40, 0.12, t))
    colour = mix(colour, tint, pale * bright)
    # dark clouds between them, on the belly only grey ones
    shade = clouds(d + 31, s, 23, 0.80)
    dark = step(0.54, 0.62, shade) * step(0.10, 0.30, t) * step(4.8, 6.4, d) * step(0.4, 0.1, pale)
    colour = mix(colour, mix(np.broadcast_to(np.array((58, 59, 50), float), colour.shape), (150, 147, 135), (1 - hind) * step(0.72, 0.90, t)), 0.50 * dark)
    return colour * (1 + 0.05 * (noise(d * 9, s * 9, 31) - 0.5))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    s = t * np.interp(ring, np.arange(len(rings())), girths())
    colour = hide(d, s, t)

    # The lateral line, a fine pale seam along the upper half of the flank.
    line = np.interp(d, [4.9, 6.5, 9.0, 13.0, 17.0, 21.6], [2.72, 2.74, 2.62, 2.30, 2.02, 1.86])
    colour = mix(colour, (150, 146, 118), 0.35 * (np.abs(y - line) < 0.020) * (d > 4.9))
    # Form, painted softly and the same on both sides: the back darker, the round of the flank lighter.
    colour *= np.interp(k, [0.0, 0.7, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 8.0], [0.88, 0.95, 1.00, 1.08, 1.13, 1.12, 1.10, 1.05, 1.0])[..., None]
    # The underside of the blade looks down and gets little light, the fin below it more: evened out here.
    colour *= (1 + 0.24 * step(9.0, 11.5, d) * step(5.0, 6.5, k))[..., None]
    # Where fins stand on the body.
    colour *= (1 - 0.25 * (s < 0.09) * (d > 6.6) * (d < 7.25))[..., None]
    colour *= (1 - 0.40 * step(1.0, 0.5, np.hypot((d - 5.12) / 0.40, (y - 1.10) / 0.50)))[..., None]
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.36 * step(0.30, 0.04, behind) * (behind >= 0) * step(1.6, 2.6, k))[..., None]
    # the flesh at the root of the tail fin
    colour = mix(colour, (76, 78, 74), 0.75 * step(21.2, 22.0, d))
    # Head and nape are one: the plain brown of the crown runs out into the marbled shoulder.
    plain = crown_colour(d, s, top(d) - y)
    colour = mix(colour, plain, step(6.6, 4.6, d + 0.9 * (clouds(d, s, 44, 0.9) - 0.5)) * step(0.62, 0.36, t) * (ring > GILL_RING))
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, s, t), colour)


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def crown_colour(d, s, down):
    """Plain dark olive brown, without the marbling; `down` is the depth below the middle of the crown."""
    head = ramp(down, [0.0, 0.25, 0.7, 1.2, 1.8, 2.6], [(76, 74, 58), (82, 80, 63), (106, 102, 81), (134, 128, 104), (150, 143, 119), (156, 149, 127)])
    head *= (1 + 0.26 * (clouds(d, s, 41, 1.3) - 0.5) + 0.06 * (noise(d * 8, s * 8, 42) - 0.5))[..., None]
    # dim freckles that lead over to the marbled flank
    freckle = step(0.58, 0.66, clouds(d, s, 43, 0.42)) * step(2.6, 4.4, d)
    head = mix(head, (158, 151, 118), 0.42 * freckle * step(0.2, 0.7, down))
    return mix(head, (66, 63, 52), 0.30 * step(0.60, 0.68, clouds(d + 17, s, 45, 0.55)))


def paint_head(x, y, d, k, ring, s, t):
    """The crown and cheeks plain, the lower face pale and cloudy."""
    crown = np.interp(d, [0.25, 0.43, 1.0, 1.96, 3.3, 4.45], [2.10, 2.40, 2.66, 2.945, 3.26, 3.60])
    head = crown_colour(d, s, crown - y)

    # Relief: the cheek muscle, the bulge of the gill cover, the groove between them.
    head *= (1 + 0.20 * step(0.95, 0.15, np.hypot(d - 2.75, (y - 1.75) * 1.1)))[..., None]
    head *= (1 + 0.17 * step(0.75, 0.10, np.hypot(d - 4.10, (y - 1.80) * 0.8)))[..., None]
    head *= (1 - 0.13 * line(d, y, [(3.30, 2.70), (3.46, 2.20), (3.40, 1.60), (3.12, 1.00)], 0.02, 0.34) * (k > 1.8))[..., None]
    head *= (1 - 0.13 * (s < 0.05) * step(1.6, 2.4, d) * step(4.2, 3.6, d))[..., None]  # the furrow in the middle of the crown

    # The lower face.
    border = np.interp(d, [0.9, 1.5, 2.2, 3.2, 4.2, 5.0], [1.55, 1.50, 1.42, 1.26, 1.02, 0.85]) + 0.50 * (clouds(d, s, 47, 0.8) - 0.5)
    below = step(-0.16, 0.50, border - y)
    pale = ramp(y, [0.2, 0.7, 1.2], [CREAM, (232, 224, 204), (212, 200, 176)])
    pale = mix(pale, (142, 134, 118), 0.60 * step(0.56, 0.63, clouds(d, s, 49, 0.5)) * step(0.3, 0.7, y))
    head = mix(head, pale, below * (ring > 3.6))
    # The gill cover ends in a pale ochre hem, broad on the throat, with folds of the membrane before it.
    rim = GILL_RING - ring
    head = mix(head, (190, 170, 122), 0.72 * step(0.24, 0.12, rim) * step(2.35, 1.7, y))
    head *= (1 - 0.30 * step(0.09, 0.03, np.abs(rim - 0.32)) * step(2.3, 1.8, y))[..., None]
    head *= (1 - 0.12 * step(0.10, 0.04, np.abs(rim - 0.66)) * step(1.1, 0.8, y))[..., None]

    # The upper lip: a thin ochre roll over the dark slit of the mouth.
    jaw = (ring < MOUTH) & (k <= LIP + 0.01) & (ring < 4.12)
    roll = ramp(k, [4.85, 5.05, 5.4, 5.8, 6.0], [(96, 88, 66), (156, 138, 92), (186, 166, 114), (150, 118, 82), (92, 58, 46)])
    head = np.where((jaw & (k > 4.85))[..., None], roll, head)
    head = mix(head, (54, 50, 41), 0.45 * jaw * step(0.30, 0.08, np.abs(k - 4.72)) * (k < 4.86))
    # the fold at the corner of the mouth
    head = mix(head, (70, 54, 44), 0.75 * line(d, y, [(1.33, 1.46), (1.56, 1.42), (1.68, 1.28)], 0.030, 0.05) * (k > 4))

    # The dark root of the long barbel, two pairs of nostrils, the eye in a pale ring of skin.
    head = mix(head, (56, 50, 41), 0.60 * step(0.30, 0.14, np.hypot(d - 0.84, (y - 2.0) * 1.1)) * (x > 0.9))
    for at_d, at_x, size in ((0.56, 0.60, 0.050), (1.28, 0.80, 0.055)):
        head = mix(head, (28, 25, 22), 0.85 * step(size * 1.3, size * 0.9, np.hypot(d - at_d, x - at_x)) * (y > 2.2))
        head = mix(head, (134, 124, 98), 0.40 * step(0.03, 0.01, np.abs(np.hypot(d - at_d, x - at_x) - size * 1.7)) * (y > 2.2))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (60, 56, 45), 0.55 * step(2.3, 1.3, socket) * (x > 1))
    return head


def paint_jaw(attrs):
    """Pale and cloudy like the throat, with a yellowish lip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.75, 2.10, 3.0, 4.0, 5.0], [(70, 46, 36), (112, 90, 58), (112, 101, 78), (200, 189, 163), (208, 198, 174), (226, 217, 197), CREAM])
    mottle = clouds(d + 5, k * 0.45 + x * 0.6, 61, 0.55)
    colour = mix(colour, (112, 104, 86), 0.60 * step(0.52, 0.60, mottle) * step(1.4, 2.0, k) * step(5.0, 3.8, k))
    colour *= (1 + 0.14 * (clouds(d, x, 63, 1.0) - 0.5))[..., None]
    for row in CHIN:  # where the short barbels grow
        colour = mix(colour, (140, 128, 106), 0.55 * step(0.17, 0.07, np.hypot(d - row[0][0], x - row[0][1])) * (k > 3))
    return colour


def paint_eye(attrs):
    """Tiny, a dark pupil in a pale silvery ring with a dark hem."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius < 0.92)[..., None], ramp(b, [-0.8, 0.8], [(178, 181, 168), (136, 141, 134)]), np.array((58, 53, 42), float))
    colour = np.where((radius < 0.50)[..., None], (20, 21, 26), colour)
    return colour, np.ones(radius.shape, bool)


def paint_barbel(island):
    """A strip from root to tip. The long barbel is brownish at its root and bleaches out, those of the chin are white."""
    wide, high = BARBEL_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    side = np.array([1.0, 1.0, 1.0, 0.95, 0.95, 0.92, 0.92, 0.92])[:, None, None]
    if island == "long":
        colour = ramp(s, [0.0, 0.10, 0.30, 0.60, 1.0], [(92, 82, 62), (132, 118, 92), (182, 168, 140), (214, 204, 182), (240, 234, 220)])
    else:
        colour = ramp(s, [0.0, 0.15, 1.0], [(206, 198, 178), (234, 229, 214), (250, 248, 240)])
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


def rounded(m, depth=0.02):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_dark(m, seed, tone=1.0, thick=0.022):
    """Slate fins: rays in a lighter brown, so that the shape reads, a dark hem along the edge."""
    colour = ramp(m.along, [0.0, 0.30, 0.75, 1.0], [(122, 119, 103), (112, 111, 100), (94, 94, 88), (70, 71, 68)])
    colour *= (1 + 0.20 * (noise(m.position * 8, m.along * 3, seed) - 0.5))[..., None]
    colour = mix(colour, (130, 126, 110), 0.40 * (m.ray < thick) * step(1.0, 0.7, m.along))
    return colour * tone, rounded(m, 0.015)


def paint_dorsal(m, p, q, fin):
    return paint_dark(m, 71)


def paint_caudal(m, p, q, fin):
    colour, alpha = paint_dark(m, 73)
    # the marbled skin runs out over its root
    s = half_girth(21.6) * 0.5 + (AXIS - q) * 1.1
    root = mix(hide(p, s, np.full(p.shape, 0.5)), (76, 78, 74), 0.70)
    return mix(root, colour, step(22.0, 22.7, p + 0.25 * (noise(q * 6, p * 2, 74) - 0.5))), alpha


def paint_anal(m, p, q, fin):
    """The marbling of the flank runs out over the base of the fin, drawn out along the rays; the edge is dark."""
    girth = half_girth(p)
    below = bot(p) - q
    lean = p - 0.35 * np.clip(below, 0, 2)      # the pattern leans back with the rays
    skin = hide(lean, girth + 0.6 * below, 1 + 0.30 * np.clip(m.along, 0, 1))
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(112, 115, 107), (100, 103, 98), (82, 85, 84), (62, 64, 65)])
    colour *= (1 + 0.16 * (noise(m.position * 40, m.along * 3, 81) - 0.5))[..., None]
    colour = mix(skin, colour, step(0.25, 0.85, m.along + 0.20 * (noise(p * 3, q * 3, 82) - 0.5)))
    # fine pale streaks between the rays, from the base half way down
    streak = step(0.52, 0.68, noise(m.position * 75, m.along * 1.6, 83)) * step(0.45, 0.60, clouds(p, q, 84, 1.1) + 0.12)
    colour = mix(colour, (188, 188, 172), 0.50 * streak * step(0.75, 0.30, m.along))
    colour = mix(colour, (124, 122, 108), 0.32 * (m.ray < 0.020) * step(0.10, 0.35, m.along) * step(1.0, 0.75, m.along))
    return colour, rounded(m, 0.015)


def paint_pectoral(m, p, q, fin):
    """Strong and dark, with a stout pale spine in front."""
    colour, alpha = paint_dark(m, 91, 0.92, 0.026)
    spine = step(0.075, 0.055, m.position)
    return mix(colour, ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(132, 124, 100), (172, 162, 134), (150, 140, 116), (104, 98, 84)]), spine), alpha


def paint_pelvic(m, p, q, fin):
    return paint_dark(m, 95, 0.95)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (176, 96, 84)), ("gills", (62, 40, 36))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 3, 7, FOLD - 1], [(166, 153, 130), (150, 122, 100), (134, 66, 58), (92, 38, 36)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 3)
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
    sine = animkit.sine

    # Lying on the bottom or just above it: it breathes, the long barbels feel about slowly, each in its own
    # time, and a slow ripple runs through the tail and the anal fin with it.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("middle", 0.9, 40), ("rear", 1.8, 95), ("tail", 2.8, 155), ("stalk", 3.6, 215), ("caudal_fin", 4.6, 275)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 140)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (2 * sine(phase, 2, l + 80), s * (3 + 5 * sine(phase, 2, l)), s * (2 + 5 * sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (2 + 3 * sine(phase, 1, l + 30))))
    idle.rotate("barbel_right", lambda phase: (4 * sine(phase, 1, 40) + 2 * sine(phase, 2, 200), 8 + 11 * sine(phase, 1, 0) + 3 * sine(phase, 3, 70), 3 * sine(phase, 1, 110)))
    idle.rotate("barbel_left", lambda phase: (5 * sine(phase, 1, 230) + 2 * sine(phase, 3, 20), -12 + 9 * sine(phase, 1, 130) + 4 * sine(phase, 2, 310), 3 * sine(phase, 1, 300)))
    idle.rotate("chin_barbels", lambda phase: (6 * sine(phase, 2, 100), 0, 3 * sine(phase, 1, 20)))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 0.7 beats a second. Like an eel, the hind two thirds carry one long wave that grows to the tail.
    swim = animkit.Clip(1.44, 24)
    animkit.yaw_wave(swim, [("body", -3.2, 0), ("middle", 6.5, 40), ("rear", 10.0, 90), ("tail", 12.5, 145), ("stalk", 13.5, 200), ("caudal_fin", 13.0, 255)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 3 * sine(phase, 1, l)), s * (4 + 3 * sine(phase, 1, l + 60))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, s * 8, s * (3 + 3 * sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (2 * sine(phase, 1, l + 30), s * 24 + 5 * sine(phase, 1, 150), s * 3))
    swim.rotate("chin_barbels", lambda phase: (24 + 4 * sine(phase, 1, 60), 0, 3 * sine(phase, 1, 160)))
    clips["swim"] = swim

    # Fleeing: heavy strokes, 2.5 a second; the dorsal fin is laid down, paired fins and barbels are swept back.
    dart = animkit.Clip(0.40, 16)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("middle", 10.0, 35), ("rear", 14.5, 85), ("tail", 17.5, 140), ("stalk", 18.5, 195), ("caudal_fin", 17.0, 250)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 40, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 24, 0))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 124 + 4 * sine(phase, 1, 120), 0))
    dart.hold("chin_barbels", "rotation", (62, 0, 0))
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: slow and heavy. Head and tail lift and slap down twice, then it lies and gasps.
    flop = animkit.Clip(2.6, 39)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.0 + 0.45 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 5), ("middle", -8), ("rear", -12), ("tail", -14), ("stalk", -14), ("caudal_fin", -12)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (42 - 8 * max(0.0, curl(phase))), 0))
    # the barbels are limp: the lower one lies stretched out on the ground, the upper one falls across the snout
    flop.rotate("barbel_left", lambda phase: (0, 27 + 3 * curl(phase), 0))
    flop.rotate("barbel_right", lambda phase: (0, -52 + 5 * curl(phase), 0))
    flop.hold("chin_barbels", "rotation", (40, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(4, 2, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
