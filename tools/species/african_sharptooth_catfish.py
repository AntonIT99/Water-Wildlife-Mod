"""African sharptooth catfish (Clarias gariepinus): model, texture and animations.

    python tools/species/african_sharptooth_catfish.py            writes the three asset files
    python tools/species/african_sharptooth_catfish.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size: 16 units to the block, so 12.8 units from the snout to the
tip of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's
origin, with the belly at 0.2. The outline and the fins are measured on a photograph of a living fish on
the bottom, the widths and the whiskers on photographs from above.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "african_sharptooth_catfish"
WIDTH, HEIGHT = 512, 512
DENSITY = 60        # texels per unit: a texel is about a millimetre of fish
EYE_DENSITY = 110
LENGTH = 12.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Broadest at the
# gill covers, much narrower right behind them, and at the end a blade that is still remarkably high.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.00, 1.840, 0.210, 0.985),
    (3.60, 1.935, 0.200, 0.895),
    (4.20, 1.980, 0.200, 0.790),
    (4.60, 1.990, 0.200, 0.740),
    (5.50, 1.980, 0.205, 0.665),
    (6.45, 1.935, 0.240, 0.585),
    (7.25, 1.870, 0.300, 0.515),
    (8.05, 1.795, 0.365, 0.440),
    (8.80, 1.720, 0.425, 0.365),
    (9.60, 1.640, 0.495, 0.290),
    (10.35, 1.565, 0.565, 0.205),
    (11.10, 1.500, 0.640, 0.115),
])
# The body bends at five places, as an eel-like swimmer must: body | rear | rear_2 | rear_3 | tail | caudal fin
JOINTS = (4.60, 6.45, 8.05, 9.60, 11.10)
CHAIN = ("body", "rear", "rear_2", "rear_3", "tail", "caudal_fin")
AXIS = 1.070                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The front is a broad vault with a
# flattened belly, the tail an upright oval.
FRONT_SHAPE = np.array([(0.36, 0.030), (0.70, 0.140), (0.915, 0.310), (1.00, 0.530), (0.950, 0.755), (0.74, 0.920), (0.38, 0.985)])
TAIL_SHAPE = np.array([(0.42, 0.040), (0.76, 0.150), (0.94, 0.310), (1.00, 0.500), (0.90, 0.740), (0.64, 0.915), (0.34, 0.980)])
POINTS = 9      # of a half ring
BROW = 3        # the point of a ring that HEAD leaves out; it is found between its neighbours
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. A shovel: broad, nearly flat on top,
# its profile a straight slope. Ring 0 is no cross-section but the profile of the snout on the plane of
# symmetry: from there the blunt snout sweeps round to the sides. Points: middle of the skull, its flat
# roof (1), its edge (2), the side (3), the lip's roll (4) and lower edge (5), the palate.
HEAD = [
    [(0.440, 0.000, 1.165), (0.300, 0.000, 1.130), (0.150, 0.000, 1.070), (0.045, 0.000, 0.985), (0.000, 0.000, 0.895), (0.055, 0.000, 0.800),
     (0.300, 0.000, 0.835), (0.450, 0.000, 0.850)],
    [(0.490, 0.000, 1.178), (0.360, 0.250, 1.142), (0.215, 0.375, 1.070), (0.115, 0.435, 0.975), (0.070, 0.445, 0.885), (0.120, 0.420, 0.790),
     (0.320, 0.220, 0.830), (0.460, 0.000, 0.850)],
    [(0.680, 0.000, 1.235), (0.600, 0.285, 1.200), (0.470, 0.530, 1.115), (0.360, 0.630, 0.970), (0.315, 0.640, 0.875), (0.340, 0.600, 0.780),
     (0.420, 0.300, 0.825), (0.520, 0.000, 0.845)],
    [(1.020, 0.000, 1.330), (0.970, 0.305, 1.302), (0.880, 0.610, 1.205), (0.780, 0.765, 0.980), (0.720, 0.765, 0.860), (0.710, 0.705, 0.758),
     (0.715, 0.350, 0.790), (0.720, 0.000, 0.810)],
    # behind the corner of the mouth: the last points are the throat
    [(1.440, 0.000, 1.440), (1.410, 0.330, 1.412), (1.340, 0.710, 1.300), (1.250, 0.880, 1.010), (1.150, 0.870, 0.780), (1.040, 0.760, 0.580),
     (0.950, 0.420, 0.462), (0.900, 0.000, 0.440)],
    [(2.020, 0.000, 1.590), (2.000, 0.350, 1.560), (1.920, 0.780, 1.430), (1.850, 0.980, 1.060), (1.770, 0.975, 0.730), (1.660, 0.810, 0.465),
     (1.540, 0.440, 0.330), (1.460, 0.000, 0.310)],
    # the cheek, then the edge of the gill cover, which runs forward below
    [(2.600, 0.000, 1.735), (2.580, 0.360, 1.702), (2.520, 0.820, 1.555), (2.440, 1.030, 1.090), (2.360, 1.022, 0.680), (2.220, 0.840, 0.385),
     (2.040, 0.460, 0.255), (1.920, 0.000, 0.240)],
    [(3.100, 0.000, 1.850), (3.090, 0.355, 1.812), (3.060, 0.810, 1.640), (3.020, 1.030, 1.110), (2.880, 1.030, 0.660), (2.660, 0.850, 0.355),
     (2.420, 0.470, 0.225), (2.280, 0.000, 0.212)],
]
STEP = (0.0, 0.0, 0.0, 0.0, 0.035, 0.085, 0.070, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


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
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 5.0) / 4.0, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = []
    for ring in HEAD:
        ring = np.array([(x, y, z(d)) for d, x, y in ring])
        above, below = ring[BROW - 1], ring[BROW]
        slope = below - above
        # pushed outwards a little, so that the skull rounds off into the side
        head.append(np.insert(ring, BROW, above + 0.36 * slope + 0.12 * np.array([-slope[1] * (above[0] + below[0] > 0), slope[0], 0]), axis=0))
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.012 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[4]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.10, 0.16, 0.22, 0.29, 0.32, 0.29, 0.22, 0.16, 0.10)
    return [
        *head,
        shoulder,
        section([3.70, 3.70, 3.70, 3.71, 3.72, 3.70, 3.58, 3.42, 3.34]),
        section(JOINTS[0]),
        section(5.50),
        section(JOINTS[1]),
        # The skin is longer than the texture is wide, so it lies there in two pieces. They part at this joint,
        # where the ring counts twice: once as the end of the first piece, once as the start of the second.
        section(JOINTS[1]),
        section(7.25),
        section(JOINTS[2]),
        section(8.80),
        section(JOINTS[3]),
        section(10.35),
        section(JOINTS[4]),
        end,
    ]


MOUTH, GILL_RING, SEAM = 4, 7, 13       # SEAM: the first ring of the second piece of skin
# First and last ring of the skin of each bone.
STRETCHES = {"body": (0, 10), "rear": (10, 12), "rear_2": (13, 15), "rear_3": (15, 17), "tail": (17, 19), "caudal_fin": (19, 20)}
BENDS = (10, 14, 16, 18, 18)            # the most each joint turns in any clip, in degrees; `check_bends` compares
EYE = dict(d=1.020, y=1.120, radius=0.090)
EYE_RIM = 1.25  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "skin_rear": (3, 177), "dorsal": (2, 322), "anal": (2, 402), "caudal": (344, 180), "pectoral": (2, 458), "pelvic": (344, 270),
          "jaw": (330, 404), "eye": (424, 270), "long": (424, 6), "nasal": (424, 16), "outer": (424, 26), "inner": (424, 36), "mouth": (424, 48), "gills": (434, 48), "fold": (444, 48)}
FOLD = 14       # length of the strip from the throat's edge into the mouth
PATCH = 6       # side of the plain patches for the inside of the mouth and the gill slit
BARBEL_SIZE = (72, 6)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Outlines of the two long fins, from the first ray to the last: even bands with a rounded corner behind,
# which ends just before the tail fin and stays free of it.
DORSAL_EDGE = [(4.00, 2.230), (4.14, 2.400), (4.36, 2.500), (4.70, 2.545), (5.40, 2.540), (6.45, 2.480), (7.25, 2.405), (8.05, 2.325), (8.80, 2.255), (9.60, 2.185), (10.20, 2.125),
               (10.70, 2.050), (11.02, 1.940), (11.18, 1.800), (11.20, 1.660), (11.12, 1.560)]
ANAL_EDGE = [(6.20, 0.120), (6.40, 0.045), (6.75, 0.005), (7.25, 0.000), (8.05, 0.040), (8.80, 0.090), (9.60, 0.150), (10.20, 0.205), (10.70, 0.275), (11.00, 0.370), (11.14, 0.480),
             (11.13, 0.580)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = [((b, float(top(b)) - 0.03), tuple(t)) for b, t in zip(np.linspace(3.82, 10.98, 52), along_contour(DORSAL_EDGE, 52))]
    anal = [((b, float(bot(b)) + 0.03), tuple(t)) for b, t in zip(np.linspace(6.04, 10.98, 40), along_contour(ANAL_EDGE, 40))]

    # Tail fin: small for the fish, a rounded fan.
    half = [(11.32, 0.455), (11.62, 0.560), (11.95, 0.610), (12.24, 0.585), (12.48, 0.480), (12.66, 0.320), (12.77, 0.150), (12.80, 0.0)]
    contour = [(d, AXIS - h) for d, h in half] + [(d, AXIS + h) for d, h in half[-2::-1]]
    caudal = [((11.18, float(q)), tuple(tip)) for q, tip in zip(np.linspace(AXIS - 0.375, AXIS + 0.375, 19), along_contour(contour, 19))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # Both are short and rounded.
    tips = along_contour([(1.02, 0.270), (1.22, 0.275), (1.37, 0.200), (1.44, 0.050), (1.42, -0.130), (1.31, -0.310), (1.12, -0.440), (0.88, -0.490), (0.62, -0.440)], 12)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.160, -0.160, 12), tips)]
    tips = along_contour([(0.62, 0.190), (0.76, 0.170), (0.84, 0.080), (0.85, -0.040), (0.78, -0.160), (0.65, -0.240), (0.46, -0.240)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.095, -0.095, 7), tips)]
    return {
        "dorsal": Sheet(dorsal, DORSAL_EDGE, top, [3.74, 4.14, JOINTS[0], JOINTS[1], JOINTS[2], JOINTS[3], 10.65, 11.24], up=True),
        "anal": Sheet(anal, ANAL_EDGE, bot, [5.96, JOINTS[1], JOINTS[2], JOINTS[3], 10.65, 11.18], up=False),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], pad=0.03, embed=0.07),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 11], pad=0.03, embed=0.16),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], pad=0.03, embed=0.12),
    }


class Sheet:
    """A long fin on the midline, cut into upright strips instead of along its rays. The body bends about
    upright axes, so a fin that is cut in two exactly at such a joint keeps touching along the cut."""

    def __init__(self, rays, edge, base, columns, up, embed=0.18, pad=0.04):
        self.rays, self.columns = np.asarray(rays, float), np.asarray(columns, float)
        edge = np.asarray(edge, float)
        sign = 1 if up else -1
        fine = np.linspace(self.columns[0], self.columns[-1], 600)
        # the furthest the fin reaches at each length; behind the corner and in front of the first ray it is nothing
        order = edge[:int(np.argmax(edge[:, 0])) + 1]
        reach = np.interp(fine, [self.columns[0], *order[:, 0]], [base(self.columns[0]), *order[:, 1]]) * sign + pad
        outer = np.interp(self.columns, fine, reach)
        for _ in range(16):  # lift the straight edges until the rounded outline lies inside them
            over = reach - np.interp(fine, self.columns, outer)
            for i in range(len(self.columns) - 1):
                more = over[(fine >= self.columns[i]) & (fine <= self.columns[i + 1])].max()
                if more > 1e-6:
                    outer[i:i + 2] += 0.6 * more
        self.outer = outer * sign
        self.inner = np.array([float(base(c)) for c in self.columns]) - sign * embed
        every = np.concatenate([self.outer, self.inner])
        self.low, self.high = np.array([self.columns[0], every.min()]), np.array([self.columns[-1], every.max()])

    size, pixel = Fin.size, Fin.pixel

    def add_to(self, mesh, density, corner, island, first, last):
        """Adds the strips between the lengths `first` and `last`. They begin a little before `first`: when the
        fin ripples, its pieces lean by slightly different angles, and the lap keeps the seam closed."""
        for i in range(len(self.columns) - 1):
            if first <= self.columns[i] and self.columns[i + 1] <= last:
                start = self.columns[i] - (0.05 if i > 0 and self.columns[i] == first else 0.0)
                foot, crest = (float(np.interp(start, self.columns, side)) for side in (self.inner, self.outer))
                quad = [(start, foot), (self.columns[i + 1], self.inner[i + 1]), (self.columns[i + 1], self.outer[i + 1]), (start, crest)]
                mesh.add([(0.0, y, z(d)) for d, y in quad], [self.pixel(pq, density, corner) for pq in quad], outward=(-1, 0, 0), island=island, attrs=quad)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.860, 0.500, z(3.10)])
PECTORAL_ALONG = unit([0.72, -0.12, 0.68])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 0.80, -0.55]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.340, 0.260, z(5.42)])
PELVIC_ALONG = unit([0.52, -0.05, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.50, 0.75, -0.40]), PELVIC_ALONG))

# The lower jaw: a shallow, broad trough. Ring 0 is again the profile on the plane of symmetry. Points:
# middle of the floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.340, 0.000, 0.745), (0.130, 0.000, 0.792), (0.060, 0.000, 0.715), (0.160, 0.000, 0.610), (0.320, 0.000, 0.560)],
    [(0.380, 0.000, 0.740), (0.190, 0.390, 0.785), (0.125, 0.412, 0.708), (0.230, 0.350, 0.600), (0.380, 0.000, 0.545)],
    [(0.500, 0.000, 0.715), (0.390, 0.560, 0.775), (0.345, 0.592, 0.692), (0.430, 0.470, 0.565), (0.540, 0.000, 0.500)],
    [(0.720, 0.000, 0.680), (0.710, 0.665, 0.752), (0.700, 0.715, 0.660), (0.740, 0.540, 0.510), (0.780, 0.000, 0.452)],
    [(1.150, 0.000, 0.640), (1.140, 0.660, 0.710), (1.120, 0.690, 0.610), (1.080, 0.440, 0.500), (1.040, 0.000, 0.468)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.735, z(1.04)])
GAPE = 30  # degrees of a wide strike

# The whiskers of the right side: points d, x, y along each and how thick it is there. Four pairs: the
# longest stands at the corner of the snout, a short one at the nostril, two under the chin.
LONG = [(0.430, 0.560, 0.880, 0.075), (0.200, 0.960, 0.880, 0.060), (0.160, 1.500, 0.840, 0.050), (0.420, 2.060, 0.740, 0.042), (0.920, 2.520, 0.590, 0.034), (1.600, 2.820, 0.410, 0.018)]
NASAL = [(0.520, 0.360, 1.140, 0.044), (0.300, 0.460, 1.400, 0.034), (0.260, 0.660, 1.640, 0.027), (0.420, 0.900, 1.800, 0.015)]
OUTER = [(0.500, 0.430, 0.600, 0.052), (0.200, 0.680, 0.480, 0.042), (-0.120, 0.980, 0.320, 0.034), (-0.300, 1.340, 0.130, 0.017)]
INNER = [(0.360, 0.190, 0.600, 0.046), (0.040, 0.250, 0.460, 0.036), (-0.240, 0.340, 0.270, 0.029), (-0.400, 0.440, 0.060, 0.015)]


def smooth(line, count):
    """A curve through the given points, cut into `count` even pieces."""
    line = np.array(line, float)
    ends = np.vstack([2 * line[0] - line[1], line, 2 * line[-1] - line[-2]])
    fine = []
    for i in range(1, len(ends) - 2):
        a, b, c, e = ends[i - 1:i + 3]
        t = np.linspace(0, 1, 16, endpoint=False)[:, None]
        fine.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3))
    fine = np.vstack([*fine, line[-1:]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(fine[:, :3], axis=0), axis=1))])
    at = np.linspace(0, arc[-1], count + 1)
    return np.stack([np.interp(at, arc, fine[:, i]) for i in range(4)], axis=1)


LONG, NASAL, OUTER, INNER = smooth(LONG, 7), smooth(NASAL, 4), smooth(OUTER, 4), smooth(INNER, 4)
LONG_AT, NASAL_AT = (np.array([line[0][1], line[0][2], z(line[0][0])]) for line in (LONG, NASAL))
CHIN_AT = np.array([0.31, 0.60, z(0.44)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.08 * loft.density)


def tube(mesh, line, island, side, picks=None):
    """A whisker: a three-sided tube that thins out to a point, one of its sides turned down. Its texture runs from the root (left) to the tip."""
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


# All pieces of a long fin turn and fold about one height, so that they stay one fin.
DORSAL_AXIS, ANAL_AXIS = 1.45, 0.45
DORSAL_PIECES = ("dorsal_fin_1", "dorsal_fin_2", "dorsal_fin_3", "dorsal_fin_4", "dorsal_fin_5")  # on body, rear, rear_2, rear_3, tail
ANAL_PIECES = ("anal_fin", "anal_fin_2", "anal_fin_3", "anal_fin_4")                              # on rear, rear_2, rear_3, tail


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.05, 0))
    model.bone("body", "root", (0, 1.05, z(3.2)))
    for name, parent, joint in zip(CHAIN[1:], CHAIN, JOINTS):
        model.bone(name, parent, middle(joint))
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    for name, parent, start in zip(DORSAL_PIECES, CHAIN, (3.82, *JOINTS)):
        model.bone(name, parent, (0, DORSAL_AXIS, z(start)))
    for name, parent, start in zip(ANAL_PIECES, CHAIN[1:], (6.04, *JOINTS[1:])):
        model.bone(name, parent, (0, ANAL_AXIS, z(start)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "rear", PELVIC_ORIGIN), ("barbel", "body", LONG_AT), ("nasal_barbel", "body", NASAL_AT),
                                 ("chin_barbels", "jaw", CHIN_AT)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    every = [np.concatenate(loft.flat[:SEAM]), np.concatenate(loft.flat[SEAM:])]
    corner = np.array(LAYOUT["skin"]) - np.floor(every[0].min(axis=0))
    shift = np.array(LAYOUT["skin_rear"]) - np.floor(every[1].min(axis=0)) - corner
    for i in range(SEAM, len(loft.flat)):
        loft.flat[i] = loft.flat[i] + shift

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.4 if i == 0 else 0.15 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SEAM - 1:
            continue
        # For the painter the points are counted as in HEAD, where the brow is missing.
        attrs = [(*a[:3], float(np.interp(a[3], range(POINTS), [0, 1, 2, 2.36, 3, 4, 5, 6, 7])), *a[4:]) for a in attrs]
        mesh = next(model.mesh(name) for name, (first, last) in STRETCHES.items() if first <= i < last)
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

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # The gap grows with the distance from the middle, so every point reaches forward by its own share of that:
    # were they all to reach as far as the widest, those near the back would swing out through the flank.
    # Each is only as deep as its joint needs: a flat one catches the light like the skin around it.
    for name, bend in zip(CHAIN[1:], np.radians(BENDS)):
        index = STRETCHES[name][0]
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 * ring[:, 0].max() + 1.2 * np.sin(bend) * ring[:, 0]
        narrow = (1 - 1.2 * np.sin(bend) ** 2) / np.cos(bend) - 0.015
        sleeve = Loft([(ring - centre) * (narrow, 0.965, 1) + centre - reach[:, None] * (0, 0, 1), ring], DENSITY, anchor=WIDEST)
        # It shows exactly the skin that lies over it, or a line would appear where the joint opens.
        sleeve.flat[0] = sleeve.flat[1] - reach[:, None] * (DENSITY, 0)
        for _, _, side, points, flat, attrs in sleeve.quads():
            flat = [uv + (shift if index > SEAM else 0) for uv in flat]
            skin(model.mesh(name), points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0.12 if i < 3 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.660, 0.745, z(0.72)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.640, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.680, 0.690, z(1.10)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Eyes: tiny six-sided domes on the slope under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, BROW), (4, BROW), (4, BROW + 1), (3, BROW + 1))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.048) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Whiskers.
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.mesh(f"barbel_{name}"), LONG, "long", side)
        tube(model.mesh(f"nasal_barbel_{name}"), NASAL, "nasal", side)
        tube(model.mesh(f"chin_barbels_{name}"), OUTER, "outer", side)
        tube(model.mesh(f"chin_barbels_{name}"), INNER, "inner", side)

    # Fins.
    parts = fins()
    bounds = (0, *JOINTS[:4], LENGTH)
    for piece, first, last in zip(DORSAL_PIECES, bounds, bounds[1:]):
        parts["dorsal"].add_to(model.mesh(piece), DENSITY, LAYOUT["dorsal"], "dorsal", first, last)
    for piece, first, last in zip(ANAL_PIECES, bounds[1:], bounds[2:]):
        parts["anal"].add_to(model.mesh(piece), DENSITY, LAYOUT["anal"], "anal", first, last)
    parts["caudal"].add_to(model.mesh("caudal_fin"), (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, STRETCHES, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.035)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",),
                  without=("jaw", "nasal_barbel_left", "nasal_barbel_right", "chin_barbels_left", "chin_barbels_right"), tolerance=FAR_TOLERANCE)
    # The chin hangs deeper below the lip than `add_far` makes one from the throat: a simple one from the jaw itself.
    simple = model.far["jaw"] = Mesh()
    for i, j in ((0, 2), (2, 4)):
        for k, m in ((1, 3), (3, 4)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                simple.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                           inside=(0, 0.72, z(0.9)), island="jaw", mirrored=True)
    for side, name in ((1, "right"), (-1, "left")):
        mesh = model.far[f"barbel_{name}"] = Mesh()
        tube(mesh, LONG, "long", side, picks=[0, 3, 7])
    return model, parts


FAR_TOLERANCE = 0.0115


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) to the edge of the white belly (1): dark olive, paler down the flank.
DARK = ([0.0, 0.15, 0.40, 0.70, 1.0], [(72, 70, 59), (85, 83, 71), (108, 106, 90), (126, 124, 107), (145, 143, 125)])
PALE_PATCH = (172, 168, 143)
DARK_PATCH = (56, 54, 46)
CREAM = (250, 246, 230)
SHADE = (222, 216, 196)     # white in a fold
FIN_FOOT = (84, 79, 66)     # where the tail fin and the flesh meet
RIM = (164, 112, 86)        # the reddish edge of the long fins


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def belly_edge(d):
    """Height at which the white of the underside begins: behind the lips, along the cheek and the lower flank, down to nothing at the tail."""
    return np.interp(d, [0.0, 0.7, 1.1, 1.8, 2.6, 3.1, 3.8, 4.8, 6.0, 7.5, 9.0, 10.5, 11.4],
                     [0.80, 0.78, 0.76, 0.74, 0.72, 0.70, 0.66, 0.60, 0.53, 0.50, 0.52, 0.58, 0.60])


def tail_rays(d, y):
    """Strength 0..1 of the dark streaks that run from the rays of the tail fin forward into the flesh."""
    across = (y - AXIS) / 0.083  # every second ray
    index = np.round(across)
    start = 10.98 + 0.16 * noise(index * 3.7, index * 0 + 2.5, 33)
    return step(0.36, 0.14, np.abs(across - index)) * step(start, start + 0.16, d)


def clouds(d, s, seed):
    """Soft marbling -1..1: ragged patches, higher than long as on the flank of the living fish, with smaller ones between."""
    # The noise lives on a square net. Drawn on slanting, wavering axes, its patches lose the net's straight edges.
    a = 0.88 * d + 0.47 * s + 0.17 * noise(d * 2.9, s * 2.5, seed + 5)
    b = 0.88 * s - 0.47 * d + 0.17 * noise(d * 2.5, s * 2.9, seed + 6)
    large = noise(a * 3.4, b * 2.9, seed)
    small = noise(a * 7.4 + 9, b * 6.4, seed + 1)
    fine = noise(a * 15, b * 14 + 5, seed + 2)
    return np.clip(2.8 * (0.42 * large + 0.36 * small + 0.22 * fine - 0.5), -1, 1)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    edge = belly_edge(d)
    high = np.where(d < 3.1, np.interp(d, [0.0, 0.5, 1.02, 1.44, 2.02, 2.6, 3.1], [1.0, 1.18, 1.33, 1.44, 1.59, 1.735, 1.85]), top(d))
    down = np.clip((high - y) / (high - edge), 0, 1)
    colour = ramp(down, *DARK)

    # Marbling: pale and dark patches that fade out on the skull and the middle of the back.
    where = step(2.7, 3.7, d + 0.5 * step(0.2, 0.6, down)) * step(0.0, 0.35, down)
    cloud = clouds(d, arc, 11)
    colour = mix(colour, PALE_PATCH, 0.34 * step(0.00, 0.55, cloud) * (0.18 + 0.82 * where) * step(0.05, 0.25, down))
    colour = mix(colour, DARK_PATCH, 0.28 * step(0.00, -0.60, cloud) * (0.25 + 0.75 * where))
    colour *= (1 + 0.07 * (noise(d * 9, arc * 9, 4) - 0.5))[..., None]

    # The white underside. Its edge is ragged, with stray flecks of either colour across it.
    fray = (0.13 * (noise(d * 2.4, y * 2, 20) - 0.5) + 0.12 * (noise(d * 6.5, y * 6 + x, 21) - 0.5)) * np.interp(d, [1.0, 3.5, 5.0, 7.5], [0.4, 0.8, 0.7, 0.12])
    # Towards the tail the white is only a narrow band. A ragged edge would cut that into beads, so it grows calm and soft there, and the white dies away.
    soft = np.interp(d, [4.0, 7.5], [1.0, 1.7])
    under = step(edge + 0.075 * soft, edge - 0.060 * soft, y + fray) * np.interp(d, [7.0, 9.5, 11.2], [1.0, 0.75, 0.25])
    white = mix(np.broadcast_to(np.array(CREAM, float), colour.shape), SHADE, 0.55 * step(edge - 0.30, edge, y))
    white = mix(white, (226, 206, 188), 0.35 * step(2.6, 1.2, d))
    white *= (1 + 0.05 * (noise(d * 3.5, arc * 3.5, 23) - 0.5))[..., None]
    grey = step(0.56, 0.74, noise(d * 4.6, arc * 4.6, 25)) * step(edge - 0.42, edge - 0.05, y) * step(1.2, 2.0, d) * step(6.5, 4.5, d)
    white = mix(white, (150, 145, 126), 0.45 * grey)
    colour = mix(colour, white, under)

    # Lateral line: a fine pale seam along the middle of the flank.
    seam = np.interp(d, [3.2, 4.2, 6.0, 8.0, 11.2], [1.38, 1.24, 1.14, 1.08, 1.07])
    colour *= (1 + 0.13 * step(0.022, 0.008, np.abs(y - seam)) * step(3.3, 3.8, d) * step(11.2, 10.9, d))[..., None]

    # Behind the gill cover lies a shadow, and dark skin where the pectoral fin stands.
    behind = ring - (GILL_RING + 1)
    cover = np.interp(y, [0.21, 0.355, 0.66, 1.11, 1.64], [2.28, 2.66, 2.88, 3.02, 3.06])
    colour *= (1 - 0.36 * (behind >= 0) * step(0.16, 0.0, d - cover) * step(1.55, 1.25, y))[..., None]
    colour = mix(colour, (94, 86, 72), 0.55 * (behind >= 0) * step(1.35, 0.75, np.hypot((d - 3.18) / 0.20, (y - 0.50) / 0.12)))
    # The feet of the long fins and of the pelvic fins.
    colour *= (1 - 0.22 * step(0.10, 0.03, arc) * step(3.7, 3.9, d))[..., None]
    colour *= (1 - 0.14 * step(0.10, 0.03, girth - arc) * step(5.9, 6.1, d))[..., None]

    # At the foot of the tail fin lies a faint paler patch, a mark of this fish. The dark of the fin runs into
    # the flesh along the rays, each by its own length, so that the fin seems to grow out of the body.
    spot = np.hypot((d - 11.13) / 0.24, (y - AXIS + 0.05) / 0.30) + 0.9 * (noise(d * 6, y * 6, 30) - 0.5)
    colour = mix(colour, (166, 161, 140), 0.55 * step(1.15, 0.35, spot))
    colour = mix(colour, FIN_FOOT, 0.42 * tail_rays(d, y))
    colour = mix(colour, FIN_FOOT, 0.85 * step(11.16, 11.38, d + 0.10 * (noise(y * 8, d * 3, 31) - 0.5)))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 5.0, 6.0, 7.0], [0.95, 0.98, 1.00, 1.02, 1.02, 1.05, 1.04, 1.06, 1.04, 1.02, 1.0])[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, arc, down, under, colour), helmet(x, d, arc, colour, k, ring))


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# The middles of the bones of the skull (d, distance from the midline along the skin), from which their granules radiate.
BONES = np.array([(1.18, 0.34), (1.72, 0.62), (2.02, 0.20), (2.42, 0.78), (2.78, 0.26), (3.22, 0.06), (3.02, 0.62)])


def helmet(x, d, arc, colour, k, ring):
    """The bony roof of the skull: fine granules in rays around the middle of every bone, sutures between
    the bones, and a pointed end behind that reaches towards the dorsal fin."""
    rear = np.interp(arc, [0.0, 0.14, 0.34, 0.60, 0.95, 1.10], [3.66, 3.42, 3.16, 3.10, 2.92, 2.60])
    side = np.interp(d, [0.7, 1.1, 1.6, 2.3, 3.1], [0.42, 0.66, 0.86, 1.02, 0.98])
    inside = step(rear, rear - 0.05, d) * step(side, side - 0.05, arc) * step(0.72, 0.95, d - 0.25 * arc)
    away = np.hypot(d[..., None] - BONES[:, 0], arc[..., None] - BONES[:, 1])
    order = np.sort(away, axis=-1)
    bone = np.argmin(away, axis=-1)
    reach, angle = order[..., 0], np.arctan2(arc - BONES[bone, 1], d - BONES[bone, 0])
    # Granules: beads on rays. The rays part as they run outwards, so that the beads stay equally wide apart.
    hoop = np.floor(reach / 0.058)
    count = np.maximum(np.round(2 * np.pi * (hoop + 0.5) * 0.058 / 0.066), 1)
    turn = (angle / (2 * np.pi) + 0.5) * count + 0.5 * (hoop % 2)
    bead = np.hypot((reach / 0.058 - hoop - 0.5), (turn - np.floor(turn) - 0.5))
    strength = 0.7 + 0.6 * cell_random(np.floor(turn), hoop + 40 * bone, 70)
    colour = colour * (1 - 0.05 * inside)[..., None]
    colour = mix(colour, (168, 160, 128), 0.26 * inside * strength * step(0.50, 0.20, bead))
    colour = colour * (1 - 0.13 * inside * step(0.050, 0.015, order[..., 1] - order[..., 0]))[..., None]
    # the edge of the bone, a soft step down to the skin
    rim = step(0.0, 0.05, rear - d) * step(0.16, 0.05, rear - d) * step(1.06, 0.92, arc) + step(0.0, 0.04, side - arc) * step(0.13, 0.04, side - arc) * (d > 1.25) * (d < rear)
    colour = colour * (1 + 0.10 * np.clip(rim, 0, 1))[..., None]
    beyond = step(0.12, 0.0, d - rear) * (d >= rear) * step(1.06, 0.92, arc) + step(0.10, 0.0, arc - side) * (arc >= side) * (d > 1.25) * (d < rear)
    colour = colour * (1 - 0.18 * np.clip(beyond, 0, 1))[..., None]
    # the two smooth windows in the bone: a long one between the eyes and a small one behind it
    for at, half, wide in ((1.62, 0.30, 0.075), (2.62, 0.13, 0.060)):
        colour = mix(colour, (58, 56, 46), 0.62 * step(1.15, 0.80, np.hypot((d - at) / half, arc / wide)))
    return colour


def paint_head(x, y, d, k, ring, arc, down, under, colour):
    """Dark olive above with the granulated helmet, pale lips, white cheek and throat."""
    head = helmet(x, d, arc, colour, k, ring)
    # Relief: the jaw muscle behind the eye and the bulge of the gill cover, with a fold in front of it.
    dark = 1 - under
    head *= (1 + 0.13 * dark * step(0.55, 0.10, np.hypot((d - 1.80) * 0.8, (y - 1.02) * 1.5)))[..., None]
    head *= (1 + 0.12 * dark * step(0.48, 0.10, np.hypot((d - 2.70) * 1.1, (y - 0.98) * 1.2)))[..., None]
    head *= (1 - 0.20 * line(d, y, [(2.28, 1.36), (2.34, 1.10), (2.26, 0.86), (2.10, 0.66)], 0.015, 0.07) * (k > 2.0))[..., None]
    # Folds of the gill membrane on the white throat, and the dark streak under the cheek.
    for shift in (0.40, 0.20):
        fold = np.interp(y, [0.21, 0.355, 0.66, 1.11], [2.28, 2.66, 2.88, 3.02]) - shift
        head *= (1 - 0.10 * step(0.045, 0.015, np.abs(d - fold)) * step(0.72, 0.60, y))[..., None]
    streak = line(d, y, [(1.30, 0.62), (1.75, 0.55), (2.30, 0.50), (2.70, 0.47)], 0.010, 0.05) * (k > 3.5)
    head = mix(head, (140, 132, 112), 0.50 * streak * step(0.30, 0.60, noise(d * 5, y * 9, 27)))
    # The edge of the gill cover, a pale hem.
    head = mix(head, (186, 178, 152), 0.55 * step(GILL_RING - 0.16, GILL_RING - 0.05, ring) * step(1.5, 1.2, y))

    # Upper lip: a pale fleshy roll, pinkish at its lower edge.
    jaw = (ring < MOUTH) & (k <= 5.01)
    lip = jaw * step(4.02, 4.18, k) * step(3.75, 3.35, ring)
    roll = ramp(k, [4.0, 4.4, 4.75, 5.0], [(170, 158, 132), (208, 194, 166), (214, 188, 164), (150, 108, 94)])
    head = mix(head, roll, lip)
    head *= (1 - 0.22 * jaw * step(0.22, 0.06, np.abs(k - 3.96)) * step(3.6, 3.0, ring))[..., None]
    # The fold behind the corner of the mouth.
    head = mix(head, (120, 98, 84), 0.45 * line(d, y, [(0.74, 0.80), (0.92, 0.76), (1.10, 0.70)], 0.012, 0.03) * (k > 3.4))
    # The front nostril, a dark dot on the snout, and the root of the nasal whisker at the hind one.
    head = mix(head, (44, 41, 35), 0.60 * step(0.075, 0.030, np.hypot(d - 0.310, x - 0.215)) * (k < 2.3) * (ring < 2))
    head *= (1 - 0.30 * step(0.10, 0.04, np.hypot(d - 0.52, x - 0.36)) * (k < 2.6))[..., None]
    # The eye lies in a ring of smooth skin, darker towards the skull.
    socket = np.hypot(d - EYE["d"], (y - EYE["y"]) * 1.2) / EYE["radius"]
    skin = (k > 1.7) * step(2.1, 1.5, socket)
    head = mix(head, (128, 122, 98), 0.60 * skin)
    head *= (1 - 0.25 * (k > 1.7) * step(0.5, 0.2, np.abs(socket - 1.95)) * step(-0.02, 0.05, y - EYE["y"]))[..., None]
    return head


def paint_jaw(attrs):
    """White like the throat, with a pale pinkish lip and a soft crease under it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.7, 2.0, 2.25, 2.7, 4.0], [(150, 108, 94), (170, 146, 126), (200, 186, 163), (212, 198, 175), (202, 189, 166), (228, 218, 196), (236, 228, 208)])
    colour *= (1 + 0.05 * (noise(d * 5, k * 2 + x * 3, 6) - 0.5))[..., None]
    for root in (OUTER[0], INNER[0]):  # a soft shadow where the whiskers grow
        colour *= (1 - 0.07 * step(0.11, 0.04, np.hypot(d - root[0], x - root[1])) * (k > 2))[..., None]
    return colour


def paint_eye(attrs):
    """A dark pupil in a dull brass iris, olive skin around it, one highlight. That is a dull one:
    without mipmaps a white texel would flash up on a distant fish."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius < 0.82)[..., None], ramp(b, [-0.8, 0.8], [(142, 132, 100), (104, 95, 70)]), np.array((104, 99, 80), float))
    colour = np.where((radius < 0.62)[..., None], (17, 17, 20), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.14)[..., None], (150, 156, 150), colour)
    return colour, np.ones(radius.shape, bool)


def paint_barbel(island):
    """A strip from root to tip, dark above and pale below. Those under the chin are paler throughout. The nasal
    ones are dark all round: laid back over the head in a dash, a pale side would shine like a scratch."""
    wide, high = BARBEL_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    above = {"long": [(82, 76, 62), (74, 68, 56), (96, 86, 72)], "nasal": [(86, 80, 66), (80, 74, 60), (110, 98, 82)]}.get(island, [(196, 182, 156), (168, 154, 130), (176, 158, 136)])
    below = [(206, 194, 168), (190, 176, 150), (182, 164, 142)]
    rows = np.zeros((high + 2, 1, 1))
    if island != "nasal":
        rows[3:5] = 1.0  # the side of the tube that is turned down
    return mix(ramp(s, [0.0, 0.4, 1.0], above), ramp(s, [0.0, 0.4, 1.0], below), np.broadcast_to(rows, (high + 2, wide + 2, 1)))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    base = np.stack([fin.columns, fin.inner], axis=1) if isinstance(fin, Sheet) else fin.inner
    outline = np.concatenate([base, fin.rays[::-1, 1]])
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


def paint_long(m, p, q, fin, seed, pale):
    """Dorsal and anal fin: thick skin over close-set rays, clouded like the flank, with a narrow reddish hem.
    `pale` says how far the colour of the base goes towards the white of the belly."""
    foot = mix(np.array((102, 97, 79), float), (168, 160, 138), pale)
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.86], [foot, mix(foot, (94, 88, 72), 0.6), (86, 80, 66), (76, 69, 58)])
    colour = mix(colour, (134, 127, 104), 0.42 * step(0.030, 0.012, m.ray) * step(0.04, 0.22, m.along) * step(1.0, 0.7, m.along))
    colour *= (1 + 0.24 * (noise(p * 1.9, m.along * 1.6, seed) - 0.5) + 0.10 * (noise(p * 6, q * 6, seed + 1) - 0.5) - 0.20 * step(0.12, 0.0, m.along))[..., None]
    hem = edge_of(p, q, fin)
    colour = mix(colour, RIM, 0.80 * step(0.062, 0.030, hem) * step(0.02, 0.08, m.position))
    return colour, rounded(m, 0.05) | (within(p, q, fin) & (m.along < 0.05))


def paint_caudal(m, p, q, fin):
    """Dark from the flesh on, rays in a lighter olive and the same reddish hem."""
    colour = ramp(m.along, [0.0, 0.22, 0.60, 1.0], [FIN_FOOT, (82, 77, 64), (86, 80, 67), (74, 68, 58)])
    colour = mix(colour, (116, 109, 90), 0.45 * step(0.028, 0.012, m.ray) * step(0.20, 0.35, m.along) * step(1.0, 0.85, m.along))
    colour *= (1 + 0.16 * (noise(m.position * 9, m.along * 4, 87) - 0.5))[..., None]
    colour = mix(colour, RIM, 0.65 * step(0.055, 0.025, edge_of(p, q, fin)))
    return colour, rounded(m, 0.02)


def paint_paired(m, p, q, fin, seed, spine):
    """Pectoral and pelvic fins: dusky olive, paler towards the edge; the pectoral with its stout pale spine in front."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(104, 97, 79), (86, 80, 66), (76, 70, 59), (92, 82, 68)])
    colour = mix(colour, (132, 122, 99), 0.45 * step(0.028, 0.012, m.ray) * step(0.06, 0.2, m.along))
    colour *= (1 + 0.14 * (noise(m.position * 7, m.along * 4, seed) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, (168, 134, 104), 0.55 * step(0.045, 0.020, edge_of(p, q, fin)))
    if spine:
        bone = step(0.105, 0.080, m.position) * step(0.95, 0.80, m.along)
        colour = mix(colour, ramp(m.along, [0.0, 0.4, 0.9], [(150, 136, 110), (206, 188, 156), (196, 164, 130)]), 0.9 * bone)
    return colour, rounded(m, 0.02)


FIN_PAINTERS = {
    "dorsal": lambda m, p, q, fin: paint_long(m, p, q, fin, 41, 0.0),
    "anal": lambda m, p, q, fin: paint_long(m, p, q, fin, 46, 0.6),
    "caudal": paint_caudal,
    "pectoral": lambda m, p, q, fin: paint_paired(m, p, q, fin, 71, True),
    "pelvic": lambda m, p, q, fin: paint_paired(m, p, q, fin, 76, False),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (172, 100, 92)), ("gills", (66, 38, 36))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 2, 6, FOLD - 1], [(214, 198, 174), (186, 146, 126), (130, 58, 54), (92, 38, 38)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 5)
    for name in ("long", "nasal", "outer", "inner"):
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

def travelling_wave(clip, reach, waves, cycles=1.0):
    """Bends the chain of bones along a wave that runs from the head to the tail. `reach` gives how far the
    middle of the body swings to the side at places (d, units), `waves` how many waves the body holds.
    Every joint is put on the curve, which keeps five stiff pieces looking like one smooth body."""
    places, widths = np.array(reach, float).T

    def curve(d, phase):
        return np.interp(d, places, widths) * np.sin(2 * np.pi * (waves * d / LENGTH - cycles * phase))

    def pose(phase):
        """Sideways shift of the body's pivot, and the direction of every bone in degrees."""
        ahead, last = 0.8, JOINTS[0]
        slope = (curve(last, phase) - curve(ahead, phase)) / (last - ahead)
        shift = curve(ahead, phase) + slope * (3.2 - ahead)
        at, where, directions = curve(ahead, phase) + slope * (last - ahead), last, [np.arctan(slope)]
        for d in (*JOINTS[1:], 12.4):
            turn = np.arcsin(np.clip((curve(d, phase) - at) / (d - where), -0.9, 0.9))
            directions.append(turn)
            at, where = at + (d - where) * np.sin(turn), d
        return shift, np.degrees(directions)

    clip.track("root", "position", lambda phase: (-pose(phase)[0], 0, 0))
    clip.rotate("body", lambda phase: (0, -pose(phase)[1][0], 0))
    for i, bone in enumerate(CHAIN[1:], 1):
        clip.rotate(bone, lambda phase, i=i: (0, pose(phase)[1][i - 1] - pose(phase)[1][i], 0))


def ripple(clip, degrees, cycles, lag=18):
    """The long fins sway, each piece a little later than the one before it."""
    for i, bone in enumerate(DORSAL_PIECES):
        clip.rotate(bone, lambda phase, i=i: (0, 0, degrees * animkit.sine(phase, cycles, lag * i)))
    for i, bone in enumerate(ANAL_PIECES):
        clip.rotate(bone, lambda phase, i=i: (0, 0, 1.6 * degrees * animkit.sine(phase, cycles, lag * (i + 1) + 40)))


def animations():
    clips = {}
    sides = (("right", 1), ("left", -1))

    # Resting near the bottom: it breathes, the whiskers feel around, the long fins and the tail ripple a little.
    idle = animkit.Clip(4.0, 40)
    travelling_wave(idle, [(0, 0.02), (4.6, 0.03), (8.0, 0.10), (12.8, 0.30)], 0.8)
    del idle.bones["root"]
    idle.track("root", "position", lambda phase: (0, 0.02 + 0.02 * animkit.sine(phase, 1, 30), 0))
    ripple(idle, 2.4, 2)
    for side, sign in sides:
        lag = 0 if sign > 0 else 140
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l + 80), s * (5 + 6 * animkit.sine(phase, 2, l)), s * (3 + 5 * animkit.sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (2 + 2 * animkit.sine(phase, 1, l + 30))))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (0, s * (8 * animkit.sine(phase, 1, l) + 3 * animkit.sine(phase, 3, l)), s * (-2 + 5 * animkit.sine(phase, 1, l + 70))))
        idle.rotate(f"nasal_barbel_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 1, l + 50), s * 7 * animkit.sine(phase, 2, l + 20), 0))
        idle.rotate(f"chin_barbels_{side}", lambda phase, s=sign, l=lag: (4 * animkit.sine(phase, 1, l + 40), s * 7 * animkit.sine(phase, 2, l + 90), 0))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising at 0.4 lengths a second: 1.3 beats a second. The stiff head sways a little, behind it the whole body carries the wave.
    swim = animkit.Clip(0.77, 20)
    travelling_wave(swim, [(0, 0.17), (2.6, 0.10), (4.6, 0.20), (6.45, 0.38), (8.05, 0.55), (9.6, 0.72), (11.1, 0.86), (12.8, 1.02)], 1.0)
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (18 + 3 * animkit.sine(phase, 1, 90 * s)), s * (4 + 3 * animkit.sine(phase, 1, 40))))
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 8, sign * 3))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 30 + 5 * animkit.sine(phase, 1, 120), s * (2 + 2 * animkit.sine(phase, 1, 60 * s))))
        swim.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-34, 4 * animkit.sine(phase, 1, 120), 0))
        swim.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (12 + 3 * animkit.sine(phase, 1, 90), s * 16 + 5 * animkit.sine(phase, 1, 150), 0))
    clips["swim"] = swim

    # Fleeing: four hard beats a second, the long fins laid down, paired fins and whiskers swept back.
    dart = animkit.Clip(0.25, 14)
    travelling_wave(dart, [(0, 0.26), (2.6, 0.16), (4.6, 0.32), (6.45, 0.56), (8.05, 0.78), (9.6, 0.98), (11.1, 1.14), (12.8, 1.32)], 0.85)
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 42, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 24, sign * 2))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 78 + 4 * animkit.sine(phase, 1, 120), s * 2))
        dart.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-72, 4 * animkit.sine(phase, 1, 120), 0))
        dart.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (24, s * 105 + 4 * animkit.sine(phase, 1, 150), 0))
    for bone in DORSAL_PIECES:
        dart.hold(bone, "scale", (1, 0.72, 1))
    for bone in ANAL_PIECES:
        dart.hold(bone, "scale", (1, 0.72, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: the long body curls to one side and slaps down three times, then it lies and gasps.
    flop = animkit.Clip(2.0, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.10 + 0.40 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -9), ("rear_2", -12), ("rear_3", -13), ("tail", -12), ("caudal_fin", -10)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in sides:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (36 - 8 * max(0.0, curl(phase))), 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 84 + 4 * curl(phase), 0))
        flop.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-60, 4 * curl(phase), 0))
        flop.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (24, s * 60 + 3 * curl(phase), 0))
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


def check_bends(clips):
    """The sleeves inside the joints are cut for the angles in BENDS."""
    for name, clip in clips.items():
        for bone, bend in zip(CHAIN[1:], BENDS):
            if "rotation" in clip.bones.get(bone, {}):
                most = max(abs(value[1]) for value in clip.bones[bone]["rotation"].values())
                assert most <= bend, f"{bone} turns by {most} degrees in {name}"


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
            if island == "skin":
                print("front piece ends at", max(v for u, v in corners if u > 340).round(1))
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.15)))
    motions = animations()
    check_bends(motions)
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, motions)
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
