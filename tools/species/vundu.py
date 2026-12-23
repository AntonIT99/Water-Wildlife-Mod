"""Vundu (Heterobranchus longifilis): model, texture and animations.

    python tools/species/vundu.py            writes the three asset files
    python tools/species/vundu.py --layout   writes a texture that shows the layout instead

A half-grown fish of 100 cm total length at real size: 16 units to the block, so 16 units from the snout
to the tip of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's
origin, with the belly at 0.2. The outline and the fins are measured on photographs from the side, the
broad head on photographs of large fish from above and from below.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "vundu"
WIDTH, HEIGHT = 512, 256
DENSITY = 36        # texels per unit: a texel is about 1.7 mm of fish
EYE_DENSITY = 80
LENGTH = 16.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Broad and massive behind
# the head, then ever narrower: the tail is a high blade.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.98, 2.510, 0.255, 1.560),
    (4.90, 2.665, 0.205, 1.430),
    (5.80, 2.735, 0.200, 1.250),
    (6.90, 2.725, 0.215, 1.050),
    (8.00, 2.655, 0.280, 0.880),
    (10.10, 2.440, 0.475, 0.590),
    (12.10, 2.200, 0.705, 0.340),
    (13.90, 2.020, 0.870, 0.140),
])
# The body bends at five places, all behind the stiff front: body | rear | rear_2 | rear_3 | tail | caudal fin
JOINTS = (5.80, 8.00, 10.10, 12.10, 13.90)
CHAIN = ("body", "rear", "rear_2", "rear_3", "tail", "caudal_fin")
AXIS = 1.445                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The front is a broad vault with a
# flattened belly, the tail an upright oval.
FRONT_SHAPE = np.array([(0.38, 0.028), (0.80, 0.165), (1.00, 0.460), (0.960, 0.745), (0.76, 0.920), (0.40, 0.988)])
TAIL_SHAPE = np.array([(0.42, 0.040), (0.80, 0.180), (1.00, 0.460), (0.94, 0.720), (0.68, 0.910), (0.36, 0.980)])
POINTS = 8      # of a half ring
WIDEST = 3      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. A broad, flattened wedge, a quarter of
# the fish long. Ring 0 is no cross-section but the profile of the snout on the plane of symmetry: from there
# the blunt snout sweeps round to the sides. Points: middle of the skull, its flat roof (1), its edge (2),
# the side (3), the lip's roll (4) and lower edge (5), the palate.
HEAD = [
    [(0.480, 0.000, 1.610), (0.310, 0.000, 1.565), (0.140, 0.000, 1.480), (0.040, 0.000, 1.365), (0.000, 0.000, 1.245), (0.060, 0.000, 1.125),
     (0.340, 0.000, 1.170), (0.520, 0.000, 1.190)],
    [(0.540, 0.000, 1.625), (0.390, 0.340, 1.585), (0.235, 0.560, 1.480), (0.135, 0.650, 1.350), (0.090, 0.665, 1.232), (0.150, 0.630, 1.115),
     (0.360, 0.320, 1.165), (0.530, 0.000, 1.190)],
    [(0.780, 0.000, 1.690), (0.680, 0.440, 1.662), (0.530, 0.850, 1.555), (0.420, 0.985, 1.365), (0.370, 1.000, 1.220), (0.400, 0.940, 1.100),
     (0.500, 0.460, 1.150), (0.600, 0.000, 1.175)],
    [(1.260, 0.000, 1.815), (1.190, 0.490, 1.792), (1.080, 0.980, 1.680), (0.970, 1.225, 1.380), (0.905, 1.235, 1.195), (0.880, 1.150, 1.060),
     (0.890, 0.560, 1.100), (0.900, 0.000, 1.120)],
    # behind the corner of the mouth: the last points are the throat
    [(1.840, 0.000, 1.975), (1.800, 0.540, 1.950), (1.710, 1.120, 1.825), (1.600, 1.430, 1.410), (1.470, 1.420, 1.080), (1.320, 1.240, 0.800),
     (1.200, 0.700, 0.640), (1.140, 0.000, 0.610)],
    [(2.560, 0.000, 2.170), (2.530, 0.580, 2.142), (2.450, 1.230, 1.995), (2.360, 1.580, 1.470), (2.240, 1.565, 0.990), (2.100, 1.320, 0.640),
     (1.950, 0.740, 0.465), (1.860, 0.000, 0.440)],
    # the cheek, then the edge of the gill cover, which runs forward below
    [(3.300, 0.000, 2.360), (3.280, 0.600, 2.328), (3.220, 1.280, 2.150), (3.140, 1.660, 1.510), (3.020, 1.645, 0.920), (2.840, 1.360, 0.510),
     (2.620, 0.760, 0.345), (2.480, 0.000, 0.325)],
    [(3.980, 0.000, 2.510), (3.970, 0.600, 2.472), (3.940, 1.270, 2.260), (3.900, 1.650, 1.540), (3.720, 1.640, 0.870), (3.420, 1.360, 0.440),
     (3.100, 0.760, 0.285), (2.920, 0.000, 0.268)],
]
STEP = (0.0, 0.0, 0.0, 0.055, 0.100, 0.070, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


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
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 6.0) / 5.0, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.015 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[4]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.20, 0.36, 0.54, 0.66, 0.62, 0.45, 0.30, 0.20)
    return [
        *head,
        shoulder,
        section([4.90, 4.90, 4.90, 4.92, 4.86, 4.66, 4.44, 4.30]),
        section(JOINTS[0]),
        section(6.90),
        section(JOINTS[1]),
        section(JOINTS[2]),
        # The skin is longer than the texture is wide, so it lies there in two pieces. They part at this joint,
        # where the ring counts twice: once as the end of the first piece, once as the start of the second.
        section(JOINTS[2]),
        section(JOINTS[3]),
        section(JOINTS[4]),
        end,
    ]


MOUTH, GILL_RING, SEAM = 4, 7, 14       # SEAM: the first ring of the second piece of skin
# First and last ring of the skin of each bone.
STRETCHES = {"body": (0, 10), "rear": (10, 12), "rear_2": (12, 13), "rear_3": (14, 15), "tail": (15, 16), "caudal_fin": (16, 17)}
BENDS = (10, 14, 17, 18, 19)            # the most each joint turns in any clip, in degrees; `check_bends` compares
LAST_RING = STRETCHES["caudal_fin"][1]
LAP = 0.07        # how far the flesh at the tail fin reaches into the tail
EYE = dict(d=1.300, y=1.610, radius=0.105)
EYE_RIM = 1.28  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "skin_rear": (3, 160), "dorsal": (166, 162), "anal": (166, 216), "adipose": (368, 190), "caudal": (420, 3), "pectoral": (420, 86), "pelvic": (368, 160),
          "jaw": (436, 98), "eye": (392, 3), "long": (370, 226), "nasal": (442, 226), "outer": (370, 236), "inner": (442, 236), "mouth": (502, 22), "gills": (502, 32), "fold": (502, 3)}
FOLD = 14       # length of the strip from the throat's edge into the mouth
PATCH = 6       # side of the plain patches for the inside of the mouth and the gill slit
BARBEL_SIZE = (66, 6)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Outlines of the fins from the first ray to the last. The rayed dorsal fin rises over its first rays, sinks
# evenly and ends in a free corner that hangs over the front of the adipose fin.
DORSAL_EDGE = [(5.42, 2.86), (5.62, 3.13), (5.95, 3.37), (6.40, 3.54), (6.95, 3.60), (7.60, 3.56), (8.40, 3.42), (9.20, 3.23), (9.85, 3.05), (10.25, 2.91), (10.42, 2.79),
               (10.40, 2.67), (10.24, 2.57)]
ANAL_EDGE = [(8.62, 0.270), (8.86, 0.130), (9.30, 0.040), (10.10, 0.030), (11.10, 0.120), (12.10, 0.230), (12.90, 0.330), (13.45, 0.430), (13.76, 0.550), (13.88, 0.690), (13.86, 0.800)]
# The adipose fin is flesh: a wedge that grows out of the back, highest shortly before its rounded, free hind corner. Lengths and heights of its crest.
ADIPOSE = [(10.10, 2.445), (11.00, 2.640), (12.10, 2.800), (13.05, 2.850), (13.62, 2.740)]
ADIPOSE_END = [(13.92, 2.470), (13.90, 2.170)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = [((b, float(top(b)) - 0.04), tuple(t)) for b, t in zip(np.linspace(5.30, 10.05, 31), along_contour(DORSAL_EDGE, 31))]
    anal = [((b, float(bot(b)) + 0.04), tuple(t)) for b, t in zip(np.linspace(8.45, 13.66, 48), along_contour(ANAL_EDGE, 48))]

    # Tail fin: a rounded fan.
    half = [(14.10, 0.660), (14.50, 0.860), (14.92, 0.965), (15.28, 0.930), (15.60, 0.760), (15.83, 0.500), (15.96, 0.240), (16.00, 0.0)]
    contour = [(d, AXIS - h) for d, h in half] + [(d, AXIS + h) for d, h in half[-2::-1]]
    caudal = [((13.98, float(q)), tuple(tip)) for q, tip in zip(np.linspace(AXIS - 0.500, AXIS + 0.500, 25), along_contour(contour, 25))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # Both are broad and rounded, the pectoral with a stout spine in front.
    tips = along_contour([(1.40, 0.420), (1.68, 0.420), (1.88, 0.300), (1.96, 0.080), (1.92, -0.190), (1.76, -0.450), (1.48, -0.630), (1.14, -0.690), (0.80, -0.610)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.230, -0.230, 13), tips)]
    tips = along_contour([(0.96, 0.280), (1.14, 0.250), (1.26, 0.120), (1.27, -0.060), (1.17, -0.240), (0.98, -0.350), (0.72, -0.350)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.135, -0.135, 7), tips)]
    return {
        "dorsal": Sheet(dorsal, DORSAL_EDGE, top, [5.22, JOINTS[0], 6.55, JOINTS[1], 9.40, 10.46], up=True),
        "anal": Sheet(anal, ANAL_EDGE, bot, [8.36, 9.10, JOINTS[2], JOINTS[3], 13.20, 13.92], up=False),
        "caudal": Fin(caudal, [0, 5, 10, 14, 19, 24], pad=0.04, embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], pad=0.04, embed=0.20),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], pad=0.04, embed=0.16),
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
PECTORAL_ORIGIN = np.array([1.400, 0.720, z(4.02)])
PECTORAL_ALONG = unit([0.72, -0.14, 0.68])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 0.62, -0.62]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.520, 0.310, z(7.20)])
PELVIC_ALONG = unit([0.56, -0.06, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, 0.45, -0.50]), PELVIC_ALONG))

# The lower jaw: a shallow, broad trough. Ring 0 is again the profile on the plane of symmetry. Points:
# middle of the floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.400, 0.000, 1.050), (0.140, 0.000, 1.118), (0.065, 0.000, 1.010), (0.200, 0.000, 0.860), (0.400, 0.000, 0.790)],
    [(0.500, 0.000, 1.040), (0.330, 0.735, 1.100), (0.265, 0.775, 0.985), (0.380, 0.600, 0.820), (0.520, 0.000, 0.750)],
    [(0.900, 0.000, 0.950), (0.880, 1.060, 1.052), (0.860, 1.140, 0.930), (0.900, 0.860, 0.720), (0.960, 0.000, 0.640)],
    [(1.480, 0.000, 0.900), (1.460, 1.050, 0.990), (1.440, 1.100, 0.850), (1.380, 0.720, 0.695), (1.320, 0.000, 0.650)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 1.030, z(1.34)])
GAPE = 28  # degrees of a wide strike

def smooth(line, shares):
    """A curve through the given points, cut at the given shares of its length: closely where it bends."""
    line = np.array(line, float)
    ends = np.vstack([2 * line[0] - line[1], line, 2 * line[-1] - line[-2]])
    fine = []
    for i in range(1, len(ends) - 2):
        a, b, c, e = ends[i - 1:i + 3]
        t = np.linspace(0, 1, 16, endpoint=False)[:, None]
        fine.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3))
    fine = np.vstack([*fine, line[-1:]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(fine[:, :3], axis=0), axis=1))])
    at = np.array(shares) * arc[-1]
    return np.stack([np.interp(at, arc, fine[:, i]) for i in range(4)], axis=1)


# The whiskers of the right side: points d, x, y along each and how thick it is there. Four pairs, all long:
# that of the upper jaw reaches the pelvic fins, the one at the nostril the end of the head.
LONG = smooth([(0.480, 0.900, 1.250, 0.110), (0.420, 1.460, 1.210, 0.094), (0.760, 2.060, 1.060, 0.080), (1.520, 2.460, 0.850, 0.067), (2.700, 2.620, 0.610, 0.055),
               (4.200, 2.500, 0.390, 0.043), (5.800, 2.260, 0.230, 0.031), (7.200, 2.020, 0.130, 0.012)], (0, 0.09, 0.19, 0.30, 0.43, 0.59, 0.78, 1))
NASAL = smooth([(0.660, 0.500, 1.600, 0.062), (0.800, 0.720, 1.960, 0.051), (1.200, 0.980, 2.260, 0.042), (1.850, 1.240, 2.460, 0.032), (2.700, 1.460, 2.520, 0.012)], (0, 0.30, 0.62, 1))
OUTER = smooth([(0.820, 0.940, 0.800, 0.072), (1.050, 1.220, 0.560, 0.059), (1.500, 1.480, 0.350, 0.048), (2.200, 1.700, 0.190, 0.036), (3.100, 1.840, 0.080, 0.013)], (0, 0.20, 0.42, 0.66, 1))
INNER = smooth([(0.560, 0.520, 0.840, 0.062), (0.680, 0.690, 0.580, 0.050), (0.960, 0.860, 0.360, 0.040), (1.400, 1.000, 0.180, 0.029), (2.000, 1.120, 0.070, 0.012)], (0, 0.32, 0.64, 1))
LONG_BEND = 3   # at this point the long whisker has a joint of its own


def whisker_point(line, index=0):
    return np.array([line[index][1], line[index][2], z(line[index][0])])


CHIN_AT = np.array([0.70, 0.82, z(0.74)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.08 * loft.density)


def tube(mesh, line, island, side, picks=None, lap=None):
    """A whisker: a three-sided tube that thins out to a point, one of its sides turned down. Its texture runs from
    the root (left) to the tip. `lap` starts it a little further forward, inside the piece before it."""
    line = np.array(line, float)
    share = np.linspace(0, 1, len(line))
    if picks is not None:
        if lap is not None:
            line[picks[0], :3] += (line[lap, :3] - line[picks[0], :3]) * 0.06
            line[picks[0], 3] *= 0.97
        line, share = line[picks], share[picks]
    centres = np.stack([line[:, 1] * side, line[:, 2], z(line[:, 0])], axis=1)
    around = []
    for i, centre in enumerate(centres):
        way = unit(centres[min(i + 1, len(centres) - 1)] - centres[max(i - 1, 0)])
        right = unit(np.cross(way, (0, 1, 0)))
        up = np.cross(right, way)
        radius = line[i, 3] * 0.70  # a triangle looks thinner than the circle around it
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


def adipose_pixel(d, y):
    """The adipose fin lies on the texture as seen from the side."""
    return LAYOUT["adipose"][0] + (d - ADIPOSE[0][0]) * DENSITY, LAYOUT["adipose"][1] + (2.87 - y) * DENSITY


def add_adipose(mesh, first, last):
    """The flanks of the adipose fin between two lengths: they stand on the back and lean together at the crest."""
    def foot(d):
        return float(top(d)) - 0.055 * float(top(d) - bot(d)), min(0.44 * float(half_width(d)), 0.07 + 0.06 * (d - 10.1))

    stations = [(d, *foot(d), crest) for d, crest in ADIPOSE if first <= d <= last]
    if first > ADIPOSE[0][0]:   # a lap over the piece before it keeps the joint closed
        d, low, wide, crest = stations[0]
        stations[0] = (d - 0.07, low, wide - 0.004, crest - 0.004)
    for side in (1, -1):
        quads = [[(a[0], a[1], a[2]), (b[0], b[1], b[2]), (b[0], b[3], 0.0), (a[0], a[3], 0.0)] for a, b in zip(stations, stations[1:])]
        if last > ADIPOSE[-1][0]:
            d, low, wide, crest = stations[-1]
            quads.append([(d, low, wide), (ADIPOSE_END[1][0], ADIPOSE_END[1][1], 0.0), (ADIPOSE_END[0][0], ADIPOSE_END[0][1], 0.0), (d, crest, 0.0)])
        for quad in quads:
            mesh.add([(x * side, y, z(d)) for d, y, x in quad], [adipose_pixel(d, y) for d, y, _ in quad], outward=(side, 0.2, 0), island="adipose",
                     attrs=[(d, y) for d, y, _ in quad], mirrored=side < 0)


# All pieces of a long fin turn and fold about one height, so that they stay one fin.
DORSAL_AXIS, ANAL_AXIS = 2.10, 0.95
DORSAL_PIECES = ("dorsal_fin_1", "dorsal_fin_1_middle", "dorsal_fin_1_rear")    # the rayed fin, on body, rear, rear_2
ADIPOSE_PIECES = ("dorsal_fin_2", "dorsal_fin_2_rear")                          # the adipose fin, on rear_3, tail
ANAL_PIECES = ("anal_fin", "anal_fin_middle", "anal_fin_rear")                  # on rear_2, rear_3, tail


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.40, 0))
    model.bone("body", "root", (0, 1.40, z(4.0)))
    for name, parent, joint in zip(CHAIN[1:], CHAIN, JOINTS):
        model.bone(name, parent, middle(joint))
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    for name, parent, start in zip(DORSAL_PIECES, CHAIN, (5.30, *JOINTS)):
        model.bone(name, parent, (0, DORSAL_AXIS, z(start)))
    for name, parent, start in zip(ADIPOSE_PIECES, CHAIN[3:], JOINTS[2:]):
        model.bone(name, parent, (0, float(top(start)) - 0.10, z(start)))
    for name, parent, start in zip(ANAL_PIECES, CHAIN[2:], (8.45, *JOINTS[2:])):
        model.bone(name, parent, (0, ANAL_AXIS, z(start)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "rear", PELVIC_ORIGIN), ("barbel", "body", whisker_point(LONG)),
                                 ("nasal_barbel", "body", whisker_point(NASAL)), ("chin_barbels", "jaw", CHIN_AT)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)
    for side, name in ((1, "right"), (-1, "left")):
        model.bone(f"barbel_tip_{name}", f"barbel_{name}", whisker_point(LONG, LONG_BEND) * (side, 1, 1))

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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.5 if i == 0 else 0.2 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SEAM - 1:
            continue
        mesh = next(model.mesh(name) for name, (first, last) in STRETCHES.items() if first <= i < last)
        if i == STRETCHES["caudal_fin"][0]:     # the thin end of the flesh reaches a little into the tail, which keeps that joint closed
            for j in (0, 3):
                points[j] = np.array([0.90, 0.985, 1]) * points[j] + (0, 0.015 * AXIS, -LAP)
                flat[j] = flat[j] - (LAP * DENSITY, 0)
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
    for name, bend in zip(CHAIN[1:-1], np.radians(BENDS)):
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
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.4 if i == 0 else 0.2 if i < 2 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([1.080, 1.045, z(0.89)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([1.040, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([1.070, 0.960, z(1.42)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Eyes: tiny six-sided domes on the slope under the edge of the skull, looking where that face looks.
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

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.025) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.74, a, 0.060) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Whiskers.
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.mesh(f"barbel_{name}"), LONG, "long", side, picks=list(range(LONG_BEND + 1)))
        tube(model.mesh(f"barbel_tip_{name}"), LONG, "long", side, picks=list(range(LONG_BEND, len(LONG))), lap=LONG_BEND - 1)
        tube(model.mesh(f"nasal_barbel_{name}"), NASAL, "nasal", side)
        tube(model.mesh(f"chin_barbels_{name}"), OUTER, "outer", side)
        tube(model.mesh(f"chin_barbels_{name}"), INNER, "inner", side)

    # Fins.
    parts = fins()
    for pieces, name, bounds in ((DORSAL_PIECES, "dorsal", (0, *JOINTS[:2], LENGTH)), (ANAL_PIECES, "anal", (0, *JOINTS[2:4], LENGTH))):
        for piece, first, last in zip(pieces, bounds, bounds[1:]):
            parts[name].add_to(model.mesh(piece), DENSITY, LAYOUT[name], name, first, last)
    add_adipose(model.mesh(ADIPOSE_PIECES[0]), JOINTS[2], JOINTS[3])
    add_adipose(model.mesh(ADIPOSE_PIECES[1]), JOINTS[3], LENGTH)
    parts["caudal"].add_to(model.mesh("caudal_fin"), (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, STRETCHES, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.035)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",),
                  without=("jaw", "nasal_barbel_left", "nasal_barbel_right", "chin_barbels_left", "chin_barbels_right", "barbel_tip_left", "barbel_tip_right"), tolerance=FAR_TOLERANCE)
    # The chin hangs deeper below the lip than `add_far` makes one from the throat: a simple one from the jaw itself.
    simple = model.far["jaw"] = Mesh()
    for i, j in ((0, 2), (2, 3)):
        for k, m in ((1, 3), (3, 4)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                simple.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                           inside=(0, 1.0, z(1.1)), island="jaw", mirrored=True)
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.far.setdefault(f"barbel_{name}", Mesh()), LONG, "long", side, picks=[0, LONG_BEND])
        tube(model.far[f"barbel_tip_{name}"], LONG, "long", side, picks=[LONG_BEND, len(LONG) - 1])
    return model, parts


FAR_TOLERANCE = 0.0140


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) to the edge of the pale belly (1): grey-brown with a touch of olive, paler down the flank.
DARK = ([0.0, 0.15, 0.40, 0.70, 1.0], [(86, 74, 57), (97, 84, 65), (123, 108, 84), (150, 136, 108), (175, 162, 133)])
PALE_PATCH = (180, 169, 134)
DARK_PATCH = (58, 51, 40)
CREAM = (238, 228, 204)
SHADE = (208, 196, 170)     # the pale skin in a fold
FIN_FOOT = (130, 111, 84)   # where the tail fin and the flesh meet
FIN_DARK = (62, 50, 41)
RIM = (176, 106, 70)        # the reddish-brown edge of the fins


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def belly_edge(d):
    """Height at which the pale underside begins: at the lip, straight back along the cheek, and behind the gill cover down to the belly."""
    return np.interp(d, [0.0, 0.9, 1.5, 2.4, 3.2, 3.9, 4.6, 5.8, 7.5, 9.0, 10.5, 12.0, 14.2],
                     [1.24, 1.27, 1.27, 1.22, 1.14, 1.02, 0.84, 0.66, 0.60, 0.64, 0.76, 0.88, 1.00])


def skull(d):
    """Height of the back, the head included."""
    return np.where(d < 3.98, np.interp(d, [ring[0][0] for ring in HEAD], [ring[0][2] for ring in HEAD]), top(d))


def clouds(d, s, seed):
    """Marbling -1..1: ragged patches with many small flecks between them, as on the flank of the living fish."""
    # The noise lives on a square net. Drawn on slanting, wavering axes, its patches lose the net's straight edges.
    a = 0.88 * d + 0.47 * s + 0.15 * noise(d * 2.9, s * 2.5, seed + 5)
    b = 0.88 * s - 0.47 * d + 0.15 * noise(d * 2.5, s * 2.9, seed + 6)
    large = noise(a * 1.9, b * 1.7, seed)
    small = noise(a * 4.6 + 9, b * 4.2, seed + 1)
    fine = noise(a * 9.5, b * 9.0 + 5, seed + 2)
    return np.clip(2.7 * (0.34 * large + 0.36 * small + 0.30 * fine - 0.5), -1, 1)


def dark_skin(d, arc, down):
    """The marbled skin of back and flank; the adipose fin wears it too."""
    colour = ramp(down, *DARK)
    where = step(3.2, 5.0, d + step(0.2, 0.6, down)) * step(0.0, 0.40, down)
    cloud = clouds(d, arc, 11)
    colour = mix(colour, PALE_PATCH, 0.36 * step(0.00, 0.55, cloud) * (0.16 + 0.84 * where))
    colour = mix(colour, DARK_PATCH, 0.40 * step(0.00, -0.55, cloud) * (0.22 + 0.78 * where))
    return colour * (1 + 0.06 * (noise(d * 7, arc * 7, 4) - 0.5))[..., None]


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    edge = belly_edge(d)
    high = skull(d)
    down = np.clip((high - y) / (high - edge), 0, 1)
    # The flank stays dark far down on the head and pales more and more behind it.
    colour = dark_skin(d, arc, np.where(d < 5, down * np.interp(d, [2.5, 5.0], [0.55, 1.0]), down))

    # The pale underside. Its edge is sharp on the cheek and ragged on the flank, with stray flecks across it.
    fray = (0.24 * (noise(d * 1.7, y * 1.6, 20) - 0.5) + 0.20 * (noise(d * 4.6, y * 4.6 + x, 21) - 0.5)) * np.interp(d, [1.0, 3.5, 5.0, 11.0], [0.25, 0.6, 1.0, 0.5])
    soft = np.interp(d, [2.0, 4.0, 6.0, 10.0], [0.045, 0.07, 0.17, 0.24])
    under = step(edge + soft, edge - soft, y + fray) * np.interp(d, [8.0, 11.0, 13.9], [1.0, 0.72, 0.35])
    white = mix(np.broadcast_to(np.array(CREAM, float), colour.shape), SHADE, 0.60 * step(edge - 0.45, edge, y))
    white = mix(white, (226, 200, 178), 0.40 * step(3.6, 1.6, d))
    white *= (1 + 0.06 * (noise(d * 2.4, arc * 2.4, 23) - 0.5))[..., None]
    colour = mix(colour, white, under)

    # Lateral line: a fine pale seam along the middle of the flank.
    seam = np.interp(d, [4.0, 5.2, 7.5, 10.0, 14.0], [1.98, 1.76, 1.60, 1.52, 1.45])
    colour *= (1 + 0.13 * step(0.036, 0.014, np.abs(y - seam)) * step(4.1, 4.7, d) * step(14.0, 13.6, d) - 0.07 * step(0.036, 0.014, np.abs(y - seam + 0.05)) * step(4.1, 4.7, d))[..., None]
    # The blocks of muscle show through the skin of the tail as faint folds that lean back from the seam.
    lean = d - 0.55 * np.abs(y - seam)
    fold = np.abs((lean / 0.30) % 1 - 0.5)
    colour *= (1 - 0.10 * step(0.36, 0.48, fold) * step(7.5, 10.0, d) * step(13.9, 13.4, d) * step(0.05, 0.25, np.abs(y - seam)) * step(0.95, 0.7, np.abs(y - seam)))[..., None]

    # Behind the gill cover lies a shadow, and dark skin where the pectoral fin stands.
    behind = ring - (GILL_RING + 1)
    cover = np.interp(y, [0.268, 0.440, 0.870, 1.54, 2.26], [2.92, 3.42, 3.72, 3.90, 3.94])
    colour *= (1 - 0.34 * (behind >= 0) * step(0.22, 0.0, d - cover) * step(2.10, 1.70, y))[..., None]
    colour = mix(colour, (104, 88, 66), 0.45 * (behind >= 0) * step(1.35, 0.75, np.hypot((d - 4.12) / 0.26, (y - 0.72) / 0.18)))
    # The feet of the fins on the midline.
    colour *= (1 - 0.10 * step(0.12, 0.03, arc) * step(5.1, 5.4, d) * step(10.3, 10.0, d))[..., None]
    colour *= (1 - 0.14 * step(0.12, 0.03, girth - arc) * step(8.3, 8.6, d))[..., None]

    # The rays of the tail fin run forward into the flesh, each by its own length.
    colour = mix(colour, (134, 114, 87), 0.88 * step(13.60, 14.25, d + 0.35 * (noise(y * 6, d * 2, 31) - 0.5)))

    colour *= np.interp(ring, [STRETCHES["caudal_fin"][0] - 0.1, STRETCHES["caudal_fin"][0], LAST_RING], [1.0, 0.94, 0.90])[..., None]    # its end turns towards the light

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.9, 1.95, 2.05, 2.97, 3.03, 4.0, 5.0, 6.0, 7.0], [0.97, 0.99, 1.00, 1.02, 0.95, 1.14, 1.11, 1.06, 1.02, 1.0])[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, arc, under, colour), helmet(d, arc, colour))


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# The middles of the bones of the skull (d, distance from the midline along the skin), from which their ridges radiate.
BONES = np.array([(1.50, 0.42), (2.15, 0.86), (2.60, 0.28), (3.05, 1.12), (3.55, 0.36), (4.20, 0.05), (3.90, 0.90)])


def helmet(d, arc, colour):
    """The bony roof of the skull under thin skin: faint ridges in rays around the middle of every bone, sutures
    between the bones, and a point behind that reaches towards the dorsal fin."""
    rear = np.interp(arc, [0.0, 0.16, 0.42, 0.80, 1.25, 1.45], [4.78, 4.46, 4.12, 4.02, 3.80, 3.40])
    side = np.interp(d, [0.9, 1.4, 2.1, 3.0, 4.0], [0.60, 0.92, 1.18, 1.38, 1.36])
    inside = step(rear, rear - 0.08, d) * step(side, side - 0.10, arc) * step(0.95, 1.25, d - 0.25 * arc)
    away = np.hypot(d[..., None] - BONES[:, 0], arc[..., None] - BONES[:, 1])
    order, bone = np.sort(away, axis=-1), np.argmin(away, axis=-1)
    angle = np.arctan2(arc - BONES[bone, 1], d - BONES[bone, 0])
    ridge = noise(angle * 4.2 + 20, order[..., 0] * 1.6 + 7 * bone, 70) - 0.5
    colour = colour * (1 + 0.26 * inside * ridge * step(0.10, 0.25, order[..., 0]))[..., None]
    colour = colour * (1 - 0.10 * inside * step(0.075, 0.02, order[..., 1] - order[..., 0]))[..., None]
    # the edge of the bone, a soft step down to the skin
    rim = step(0.0, 0.05, rear - d) * step(0.20, 0.06, rear - d) * step(1.45, 1.25, arc) + step(0.0, 0.05, side - arc) * step(0.17, 0.05, side - arc) * (d > 1.6) * (d < rear)
    colour = colour * (1 + 0.09 * np.clip(rim, 0, 1))[..., None]
    beyond = step(0.17, 0.0, d - rear) * (d >= rear) * step(1.45, 1.25, arc) + step(0.14, 0.0, arc - side) * (arc >= side) * (d > 1.6) * (d < rear)
    colour = colour * (1 - 0.15 * np.clip(beyond, 0, 1))[..., None]
    # the two smooth windows in the bone: a long, narrow one between the eyes and a small one behind it
    for at, half, wide in ((2.00, 0.42, 0.085), (3.45, 0.17, 0.075)):
        colour = mix(colour, (60, 53, 42), 0.45 * step(1.15, 0.70, np.hypot((d - at) / half, arc / wide)))
    return colour


def paint_head(x, y, d, k, ring, arc, under, colour):
    """Dark above with the bony skull, pale lips, cream cheek and throat."""
    head = helmet(d, arc, colour)
    # Relief: the jaw muscle behind the eye and the bulge of the gill cover, with a fold in front of it.
    dark = 1 - under
    head *= (1 + 0.12 * dark * step(0.75, 0.12, np.hypot((d - 2.30) * 0.8, (y - 1.50) * 1.5)))[..., None]
    head *= (1 + 0.11 * dark * step(0.65, 0.12, np.hypot((d - 3.45) * 1.1, (y - 1.45) * 1.2)))[..., None]
    head *= (1 - 0.17 * line(d, y, [(2.90, 1.90), (2.98, 1.50), (2.88, 1.15), (2.68, 0.88)], 0.020, 0.10) * (k > 1.9))[..., None]
    # Folds of the gill membrane on the pale throat, and the dark, broken streak that runs back from the corner of the mouth.
    for shift in (0.52, 0.26):
        fold = np.interp(y, [0.268, 0.440, 0.870, 1.54], [2.92, 3.42, 3.72, 3.90]) - shift
        head *= (1 - 0.10 * step(0.060, 0.020, np.abs(d - fold)) * step(0.95, 0.80, y))[..., None]
    streak = line(d, y, [(1.45, 1.02), (2.00, 0.98), (2.70, 0.90), (3.40, 0.86)], 0.030, 0.10) * (k > 3.2) * step(1.35, 1.7, d)
    head = mix(head, (120, 106, 84), 0.62 * streak * step(0.28, 0.58, noise(d * 3.6, y * 6, 27)))
    # The edge of the gill cover, a pale hem.
    head = mix(head, (190, 174, 144), 0.45 * step(GILL_RING - 0.16, GILL_RING - 0.05, ring) * step(2.0, 1.6, y))

    # Upper lip: a pale fleshy roll, pinkish at its lower edge.
    jaw = (ring < MOUTH) & (k <= 5.01)
    lip = jaw * step(3.74, 3.96, k) * step(3.80, 3.35, ring)
    roll = ramp(k, [3.7, 4.2, 4.7, 5.0], [(168, 146, 114), (212, 190, 156), (214, 178, 148), (158, 108, 92)])
    head = mix(head, roll, lip)
    head *= (1 - 0.20 * jaw * step(0.26, 0.06, np.abs(k - 3.66)) * step(3.6, 3.0, ring))[..., None]
    # The fold behind the corner of the mouth.
    head = mix(head, (124, 98, 82), 0.45 * line(d, y, [(0.92, 1.10), (1.16, 1.05), (1.42, 0.98)], 0.015, 0.04) * (k > 3.4))
    # The front nostril, a dark dot on the snout, and the root of the nasal whisker at the hind one.
    head = mix(head, (48, 41, 32), 0.55 * step(0.085, 0.035, np.hypot(d - 0.400, x - 0.330)) * (k < 2.3) * (ring < 2.2))
    head *= (1 - 0.32 * step(0.13, 0.05, np.hypot(d - 0.66, x - 0.50)) * (k < 2.3))[..., None]
    # The eye lies in a ring of smooth skin, darker towards the skull.
    socket = np.hypot(d - EYE["d"], (y - EYE["y"]) * 1.2) / EYE["radius"]
    head = mix(head, (134, 122, 94), 0.50 * (k > 1.7) * step(2.2, 1.5, socket))
    head *= (1 - 0.09 * (k > 1.7) * step(0.6, 0.2, np.abs(socket - 2.1)) * step(-0.02, 0.05, y - EYE["y"]))[..., None]
    return head


def paint_jaw(attrs):
    """Cream like the throat, with a pale pinkish lip and a soft crease under it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.7, 2.0, 2.3, 2.8, 4.0], [(158, 108, 92), (184, 144, 122), (206, 180, 150), (208, 188, 160), (196, 176, 148), (222, 208, 182), (230, 218, 194)])
    colour *= (1 + 0.05 * (noise(d * 3.6, k * 2 + x * 2.2, 6) - 0.5))[..., None]
    for root in (OUTER[0], INNER[0]):  # a soft shadow where the whiskers grow
        colour *= (1 - 0.10 * step(0.16, 0.06, np.hypot(d - root[0], x - root[1])) * (k > 2))[..., None]
    return colour


def paint_eye(attrs):
    """A dark pupil in a dull brass iris, olive skin around it, one highlight. That is a dull one:
    without mipmaps a white texel would flash up on a distant fish."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius < 0.86)[..., None], ramp(b, [-0.8, 0.8], [(158, 142, 106), (120, 106, 78)]), np.array((98, 88, 68), float))
    colour = np.where((radius < 0.56)[..., None], (17, 16, 18), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.15)[..., None], (150, 154, 146), colour)
    return colour, np.ones(radius.shape, bool)


def paint_barbel(island):
    """A strip from root to tip, dark above and pale below. Those under the chin are pale throughout."""
    wide, high = BARBEL_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    above = {"long": [(84, 72, 56), (62, 52, 41), (92, 76, 60)], "nasal": [(80, 69, 54), (66, 56, 44), (100, 84, 66)]}.get(island, [(206, 184, 154), (176, 154, 126), (168, 144, 118)])
    below = [(196, 176, 146), (150, 130, 104), (130, 110, 88)]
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


def paint_adipose(attrs):
    """Marbled like the back it grows out of, a thin reddish edge, and the dark blotch at its hind end."""
    d, y = attrs[..., 0], attrs[..., 1]
    up = y - top(d)
    colour = dark_skin(d, -up, np.interp(up, [-0.1, 0.3, 0.75], [0.06, 0.20, 0.12]))
    crest = [*ADIPOSE, *ADIPOSE_END]
    hem = paintkit.polyline_distance(d, y, crest)[0]
    fray = 0.35 * (noise(d * 4, y * 4, 51) - 0.5) + 0.16 * (noise(d * 9, y * 9, 52) - 0.5)
    blotch = step(12.80, 13.40, d + 0.60 * (up - 0.35) + fray)
    colour = mix(colour, (50, 41, 33), 0.82 * blotch * step(-0.05, 0.22, up))
    colour = mix(colour, RIM, 0.62 * step(0.070, 0.030, hem) * step(10.5, 11.6, d))
    # In front it still leans like the back, further behind it stands upright: this eases the steps in the light.
    colour *= np.interp(d, [10.1, 10.99, 11.01, 12.09, 12.11, 13.9], [1.0, 0.90, 1.08, 1.05, 1.08, 1.08])[..., None]
    return colour


def paint_long(m, p, q, fin, seed, pale):
    """Dorsal and anal fin: thick skin over close-set rays, clouded like the flank, with a reddish-brown hem.
    `pale` says how far the colour of the base goes towards that of the belly."""
    foot = mix(np.array((116, 101, 77), float), (184, 163, 133), pale)
    colour = ramp(m.along, [0.0, 0.30, 0.65, 0.88], [foot, mix(foot, (118, 99, 74), 0.6), (112, 92, 69), (92, 72, 55)])
    colour = mix(colour, (160, 137, 103), 0.40 * step(0.040, 0.016, m.ray) * step(0.04, 0.22, m.along) * step(1.0, 0.7, m.along))
    fleck = noise(p * 4.2, q * 4.4, seed) - 0.5
    colour *= (1 + 0.30 * fleck + 0.16 * (noise(p * 1.4, m.along * 1.6, seed + 1) - 0.5) - 0.18 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, RIM, 0.78 * step(0.105, 0.050, edge_of(p, q, fin)) * step(0.01, 0.06, m.position))
    return colour, rounded(m, 0.02) | (within(p, q, fin) & (m.along < 0.05))


def paint_caudal(m, p, q, fin):
    """A paler band at the root, then dark, with a reddish-brown edge that is broadest behind."""
    fray = 0.10 * (noise(m.position * 14, m.along * 3, 88) - 0.5)
    colour = ramp(m.along + fray, [0.0, 0.36, 0.52, 0.82, 1.0], [FIN_FOOT, (138, 116, 88), FIN_DARK, (64, 51, 42), (78, 60, 47)])
    colour = mix(colour, (120, 99, 74), 0.32 * step(0.040, 0.012, m.ray) * step(0.25, 0.45, m.along) * step(1.0, 0.80, m.along))
    colour = mix(colour, FIN_DARK, 0.30 * step(0.036, 0.012, m.ray) * step(0.12, 0.25, m.along) * step(0.50, 0.38, m.along))
    colour *= (1 + 0.14 * (noise(m.position * 9, m.along * 4, 87) - 0.5))[..., None]
    colour = mix(colour, RIM, 0.80 * step(0.125, 0.060, edge_of(p, q, fin)))
    return colour, rounded(m, 0.012)


def paint_paired(m, p, q, fin, seed, spine):
    """Pectoral and pelvic fins: brown with paler rays and a reddish edge; the pectoral with its stout pale spine in front."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(128, 110, 84), (100, 82, 62), (80, 64, 50), (92, 70, 54)])
    colour = mix(colour, (158, 132, 98), 0.48 * step(0.042, 0.016, m.ray) * step(0.06, 0.2, m.along))
    colour *= (1 + 0.14 * (noise(m.position * 7, m.along * 4, seed) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, RIM, 0.70 * step(0.100, 0.045, edge_of(p, q, fin)))
    if spine:
        bone = step(0.095, 0.070, m.position) * step(0.95, 0.80, m.along)
        colour = mix(colour, ramp(m.along, [0.0, 0.4, 0.9], [(146, 126, 96), (194, 168, 130), (188, 144, 106)]), 0.85 * bone)
    return colour, rounded(m, 0.015)


FIN_PAINTERS = {
    "dorsal": lambda m, p, q, fin: paint_long(m, p, q, fin, 41, 0.0),
    "anal": lambda m, p, q, fin: paint_long(m, p, q, fin, 46, 0.7),
    "caudal": paint_caudal,
    "pectoral": lambda m, p, q, fin: paint_paired(m, p, q, fin, 71, True),
    "pelvic": lambda m, p, q, fin: paint_paired(m, p, q, fin, 76, False),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("adipose", lambda mask, attrs: paint_adipose(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (172, 98, 88)), ("gills", (104, 66, 56))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 2, 6, FOLD - 1], [(214, 194, 166), (186, 144, 122), (130, 58, 54), (92, 38, 38)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 4)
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
        alpha[paintkit.grow(mask, 1)] = False   # what a neighbour bled into the margin would hang in the water beside the fin
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def travelling_wave(clip, reach, waves, cycles=1.0):
    """Bends the chain of bones along a wave that runs from the head to the tail. `reach` gives how far the
    middle of the body swings to the side at places (d, units), `waves` how many waves the body holds.
    Every joint is put on the curve, which keeps the stiff pieces looking like one smooth body."""
    places, widths = np.array(reach, float).T

    def curve(d, phase):
        return np.interp(d, places, widths) * np.sin(2 * np.pi * (waves * d / LENGTH - cycles * phase))

    def pose(phase):
        """Sideways shift of the body's pivot, and the direction of every bone in degrees."""
        ahead, last = 1.0, JOINTS[0]
        slope = (curve(last, phase) - curve(ahead, phase)) / (last - ahead)
        shift = curve(ahead, phase) + slope * (4.0 - ahead)
        at, where, directions = curve(ahead, phase) + slope * (last - ahead), last, [np.arctan(slope)]
        for d in (*JOINTS[1:], 15.5):
            turn = np.arcsin(np.clip((curve(d, phase) - at) / (d - where), -0.9, 0.9))
            directions.append(turn)
            at, where = at + (d - where) * np.sin(turn), d
        return shift, np.degrees(directions)

    clip.track("root", "position", lambda phase: (-pose(phase)[0], 0, 0))
    clip.rotate("body", lambda phase: (0, -pose(phase)[1][0], 0))
    for i, bone in enumerate(CHAIN[1:], 1):
        clip.rotate(bone, lambda phase, i=i: (0, pose(phase)[1][i - 1] - pose(phase)[1][i], 0))


def ripple(clip, degrees, cycles, lag=22):
    """The long rayed fins sway, each piece a little later than the one before it."""
    for i, bone in enumerate(DORSAL_PIECES):
        clip.rotate(bone, lambda phase, i=i: (0, 0, degrees * animkit.sine(phase, cycles, lag * i)))
    for i, bone in enumerate(ANAL_PIECES):
        clip.rotate(bone, lambda phase, i=i: (0, 0, 1.4 * degrees * animkit.sine(phase, cycles, lag * (i + 2) + 40)))


def animations():
    clips = {}
    sides = (("right", 1), ("left", -1))

    # Resting near the bottom: it breathes, the whiskers feel around, the long fins and the tail ripple a little.
    idle = animkit.Clip(3.0, 36)
    travelling_wave(idle, [(0, 0.02), (5.8, 0.03), (10.0, 0.12), (16.0, 0.36)], 0.8)
    del idle.bones["root"]
    idle.track("root", "position", lambda phase: (0, 0.02 + 0.02 * animkit.sine(phase, 1, 30), 0))
    ripple(idle, 2.6, 1)
    for side, sign in sides:
        lag = 0 if sign > 0 else 140
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l + 80), s * (4 + 6 * animkit.sine(phase, 2, l)), s * (3 + 5 * animkit.sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (2 + 2 * animkit.sine(phase, 1, l + 30))))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (0, s * 6 * animkit.sine(phase, 1, l), s * (2 + 3 * animkit.sine(phase, 1, l + 70))))
        idle.rotate(f"barbel_tip_{side}", lambda phase, s=sign, l=lag: (0, s * 7 * animkit.sine(phase, 1, l + 60), s * 2 * animkit.sine(phase, 1, l + 110)))
        idle.rotate(f"nasal_barbel_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 1, l + 50), s * 7 * animkit.sine(phase, 1, l + 20), 0))
        idle.rotate(f"chin_barbels_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l + 40), s * 7 * animkit.sine(phase, 2, l + 90), s * 2))
    idle.rotate("jaw", lambda phase: (2.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising at 0.5 lengths a second, one beat a second. The heavy head hardly sways, the rear half carries the wave.
    swim = animkit.Clip(1.0, 24)
    travelling_wave(swim, [(0, 0.17), (3.2, 0.10), (5.8, 0.22), (8.0, 0.46), (10.1, 0.74), (12.1, 1.00), (13.9, 1.22), (16.0, 1.42)], 0.95)
    ripple(swim, 2.0, 1)
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (16 + 3 * animkit.sine(phase, 1, 90 * s)), s * (4 + 3 * animkit.sine(phase, 1, 40))))
        swim.hold(f"pelvic_{side}", "rotation", (3, sign * 8, sign * 3))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 7 + 4 * animkit.sine(phase, 1, 120), s * (3 + 2 * animkit.sine(phase, 1, 60 * s))))
        swim.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, s * -2 + 6 * animkit.sine(phase, 1, 190), s * 2 * animkit.sine(phase, 1, 100 * s)))
        swim.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-4, s * 3 + 4 * animkit.sine(phase, 1, 120), 0))
        swim.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (-1 + 2 * animkit.sine(phase, 1, 90), s * 7 + 5 * animkit.sine(phase, 1, 150), s * 3))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, the dorsal fin laid down, paired fins and whiskers swept back.
    dart = animkit.Clip(0.25, 14)
    travelling_wave(dart, [(0, 0.28), (3.2, 0.18), (5.8, 0.36), (8.0, 0.66), (10.1, 0.98), (12.1, 1.26), (13.9, 1.50), (16.0, 1.76)], 0.85)
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 38, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (3, sign * 24, sign * 2))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 16 + 2 * animkit.sine(phase, 1, 120), s * 2))
        dart.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, s * -10 + 4 * animkit.sine(phase, 1, 190), 0))
        dart.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-9, s * 6 + 3 * animkit.sine(phase, 1, 120), 0))
        dart.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (1, s * 14 + 4 * animkit.sine(phase, 1, 150), s * 2))
    for bone in DORSAL_PIECES:
        dart.hold(bone, "scale", (1, 0.62, 1))
    for bone in ANAL_PIECES:
        dart.hold(bone, "scale", (1, 0.80, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: the heavy body curls to one side and slaps down three times, then it lies and gasps.
    flop = animkit.Clip(2.0, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.20 + 0.45 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -10), ("rear_2", -12), ("rear_3", -13), ("tail", -12), ("caudal_fin", -10)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in sides:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (36 - 8 * max(0.0, curl(phase))), 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 14 + 4 * curl(phase), 0))
        flop.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, s * -8 + 4 * curl(phase), 0))
        flop.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-8, s * 5 + 4 * curl(phase), 0))
        flop.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (1, s * 14 + 3 * curl(phase), 0))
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
