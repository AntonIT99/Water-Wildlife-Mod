"""Goonch or giant devil catfish (Bagarius bagarius, with B. yarrelli): model, texture and animations.

    python tools/species/goonch.py            writes the three asset files
    python tools/species/goonch.py --layout   writes a texture that shows the layout instead

A fish of 100 cm total length at real size: 16 units to the block, so 16 units from the snout to the tips of the threads
of the tail fin. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. The fish lies
flat on the bottom, so its belly is at 0.04. Proportions are measured on photographs of fish from above, from the side
and from the front: eye at 9 % of the total length, gill cover up to 20 %, dorsal fin at 28 %, pelvic fins at 39 %,
adipose fin from 54 to 64 %, end of the flesh at 77 %. The head is half as wide again as the hump is high.

All fins are sheets over curved rays (`Sheet`): the threads into which their first rays are drawn out are narrow faces of
their own that taper to a point, not a row of texels in a wide face, so they stay clean lines at any distance.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step
from raster import triangle

NAME = "goonch"
WIDTH, HEIGHT = 512, 256
DENSITY = 36        # texels per unit: a texel is about 1.7 mm of fish
EYE_DENSITY = 60
LENGTH = 16.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.80, 1.800, 0.040, 1.500),
    (3.60, 2.000, 0.038, 1.470),
    (4.45, 2.180, 0.036, 1.420),
    (5.30, 2.090, 0.038, 1.290),
    (6.10, 1.920, 0.055, 1.110),
    (6.90, 1.760, 0.110, 0.940),
    (8.10, 1.560, 0.270, 0.720),
    (9.30, 1.385, 0.430, 0.520),
    (10.40, 1.250, 0.560, 0.370),
    (11.40, 1.170, 0.640, 0.285),
    (12.20, 1.150, 0.660, 0.245),
])
JOINTS = (6.90, 10.40, 12.20)       # body | rear | tail | caudal fin
AXIS = 0.905                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Flat below; under the dorsal fin the back rises to a ridge.
SHAPES = [
    (3.30, [(0.20, 0.010), (0.48, 0.080), (0.80, 0.255), (0.97, 0.51), (1.00, 0.73), (0.865, 0.935), (0.47, 1.0)]),
    (4.45, [(0.17, 0.040), (0.46, 0.155), (0.78, 0.350), (0.96, 0.58), (1.00, 0.79), (0.865, 0.945), (0.48, 1.0)]),
    (6.90, [(0.24, 0.045), (0.54, 0.160), (0.82, 0.350), (0.98, 0.57), (0.98, 0.77), (0.810, 0.930), (0.45, 1.0)]),
    (10.4, [(0.34, 0.045), (0.66, 0.155), (0.90, 0.320), (1.00, 0.52), (0.94, 0.72), (0.720, 0.900), (0.38, 0.98)]),
    (12.2, [(0.38, 0.060), (0.72, 0.200), (0.93, 0.360), (1.00, 0.52), (0.93, 0.68), (0.700, 0.860), (0.36, 0.96)]),
]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the profile of the
# snout on the plane of symmetry. The snout is a broad, blunt shovel that overhangs the mouth.
HEAD = [
    [(0.440, 0.000, 1.080), (0.290, 0.000, 1.010), (0.140, 0.000, 0.900), (0.040, 0.000, 0.760), (0.000, 0.000, 0.610),
     (0.060, 0.000, 0.480), (0.200, 0.000, 0.370), (0.350, 0.000, 0.420), (0.550, 0.000, 0.450)],
    [(0.520, 0.000, 1.115), (0.480, 0.230, 1.095), (0.350, 0.450, 0.985), (0.225, 0.600, 0.820), (0.160, 0.670, 0.640),
     (0.205, 0.680, 0.475), (0.330, 0.610, 0.360), (0.450, 0.320, 0.410), (0.600, 0.000, 0.450)],
    [(0.740, 0.000, 1.205), (0.710, 0.260, 1.195), (0.620, 0.580, 1.090), (0.520, 0.850, 0.890), (0.460, 0.980, 0.660),
     (0.490, 0.995, 0.460), (0.585, 0.920, 0.330), (0.700, 0.420, 0.390), (0.800, 0.000, 0.430)],
    [(1.040, 0.000, 1.310), (1.020, 0.300, 1.305), (0.950, 0.640, 1.215), (0.890, 0.980, 0.980), (0.850, 1.150, 0.700),
     (0.860, 1.170, 0.460), (0.930, 1.090, 0.290), (1.000, 0.500, 0.360), (1.050, 0.000, 0.400)],
    # behind the corner of the mouth, in front of the eye: the last points are the throat
    [(1.340, 0.000, 1.405), (1.330, 0.300, 1.405), (1.300, 0.650, 1.335), (1.270, 1.020, 1.090), (1.250, 1.210, 0.740),
     (1.230, 1.240, 0.460), (1.180, 1.130, 0.190), (1.120, 0.600, 0.065), (1.080, 0.000, 0.050)],
    [(1.800, 0.000, 1.530), (1.790, 0.310, 1.535), (1.770, 0.690, 1.460), (1.750, 1.110, 1.190), (1.730, 1.310, 0.790),
     (1.680, 1.340, 0.480), (1.580, 1.190, 0.165), (1.500, 0.650, 0.050), (1.450, 0.000, 0.042)],
    [(2.360, 0.000, 1.690), (2.350, 0.310, 1.690), (2.330, 0.710, 1.605), (2.330, 1.170, 1.295), (2.340, 1.400, 0.850),
     (2.280, 1.440, 0.500), (2.140, 1.260, 0.155), (2.000, 0.690, 0.044), (1.920, 0.000, 0.040)],
    # edge of the gill cover
    [(2.800, 0.000, 1.800), (2.810, 0.300, 1.790), (2.860, 0.730, 1.700), (3.060, 1.210, 1.370), (3.270, 1.450, 0.920),
     (3.160, 1.500, 0.530), (2.800, 1.300, 0.150), (2.460, 0.700, 0.042), (2.340, 0.000, 0.039)],
]
STEP = (0.0, 0.0, 0.0, 0.055, 0.095, 0.095, 0.050, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def shape(d, k):
    """Share of the half width and of the depth of point k of the trunk's cross-section at d."""
    if k in (0, POINTS - 1):
        return 0.0, float(k > 0)
    at = [s for s, _ in SHAPES]
    return tuple(np.interp(d, at, [points[k - 1][i] for _, points in SHAPES]) for i in (0, 1))


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ring = []
    for k, d in enumerate(np.broadcast_to(np.asarray(ds, float), (POINTS,))):
        fx, fy = shape(d, k)
        ring.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(ring)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.004 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.16, 0.24, 0.32, 0.38, 0.40, 0.38, 0.32, 0.24, 0.16)
    return [
        *head,
        shoulder,
        section([3.55, 3.55, 3.60, 3.75, 3.90, 3.85, 3.65, 3.35, 3.25]),
        section(4.45),
        section(5.30),
        section(6.10),
        section(JOINTS[0]),
        section(8.10),
        section(9.30),
        section(JOINTS[1]),
        section(11.4),
        section(JOINTS[2]),
        end,
    ]


MOUTH_RINGS, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 7, 13, 16, 18
EYE = dict(d=1.52, x=0.800, radius=0.105)
EYE_RIM = 1.45  # the skin round the eye bulges as far as this
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The lower jaw: a wide, shallow trough, shorter than the snout. Ring 0 is again the profile on the plane of symmetry.
# Points: middle of the floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.500, 0.000, 0.240), (0.240, 0.000, 0.372), (0.200, 0.000, 0.275), (0.230, 0.000, 0.170), (0.320, 0.000, 0.090), (0.420, 0.000, 0.055)],
    [(0.560, 0.000, 0.220), (0.365, 0.585, 0.362), (0.325, 0.622, 0.265), (0.360, 0.580, 0.160), (0.460, 0.460, 0.075), (0.520, 0.000, 0.045)],
    [(0.750, 0.000, 0.160), (0.610, 0.890, 0.334), (0.565, 0.935, 0.235), (0.580, 0.880, 0.130), (0.660, 0.610, 0.058), (0.800, 0.000, 0.040)],
    [(1.200, 0.000, 0.100), (1.080, 1.075, 0.292), (1.060, 1.130, 0.195), (1.100, 1.050, 0.105), (1.150, 0.760, 0.050), (1.200, 0.000, 0.038)],
]
JAW_PIVOT = np.array([0.0, 0.230, z(1.150)])

# The broad, flat barbel of the upper jaw, right side: d, x, y of its middle line and its width.
BARBEL = [(0.660, 0.880, 0.520, 0.500), (0.780, 1.240, 0.490, 0.360), (1.030, 1.580, 0.370, 0.270), (1.430, 1.890, 0.220, 0.200),
          (2.000, 2.080, 0.100, 0.125), (2.750, 2.120, 0.050, 0.045)]
BARBEL_AT = np.array([0.930, 0.520, z(0.720)])
# The four short barbels of the chin, right side: d, x, y and width.
CHIN = [[(0.420, 0.300, 0.085, 0.080), (0.220, 0.560, 0.055, 0.060), (0.030, 0.800, 0.045, 0.024)],
        [(0.780, 0.700, 0.075, 0.090), (0.940, 1.160, 0.055, 0.070), (1.240, 1.480, 0.040, 0.026)]]
NOSTRIL = (0.560, 0.430)  # d, x

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 158), "pectoral": (146, 158), "dorsal_1": (262, 158), "pelvic": (366, 158), "dorsal_2": (412, 158),
          "anal": (412, 188), "jaw": (456, -32), "eye": (486, 56), "mouth": (486, 82), "gills": (495, 82), "barbel": (366, 214), "nasal": (504, 82),
          "chin": (366, 232), "teeth": (412, 234)}
PATCH = 6       # side of the plain patches for the inside of the mouth and the gill slit
BARBEL_SIZE, CHIN_SIZE, NASAL_SIZE, TEETH_SIZE = (92, 14), (40, 5), (6, 14), (60, 5)


# ---------------------------------------------------------------------------------------------
# Fins.

class Sheet:
    """A fin over curved rays, described in its own plane.

    `base`, `bow` and `tip` are lines of points: where the rays begin, what they bend towards and where they end, from the
    first ray to the last. The geometry joins the rays in `columns` at some `stations` along them. `threads` are the rays
    that are drawn out: number of the ray, then points with a width, which become faces of their own.
    """
    STEPS = 8

    def __init__(self, base, bow, tip, count, columns, stations, threads=(), embed=0.10, pad=0.03):
        share = np.linspace(0, 1, count)
        base, bow, tip = (np.stack([np.interp(share, np.linspace(0, 1, len(line)), np.asarray(line, float)[:, i]) for i in (0, 1)], axis=1) for line in (base, bow, tip))
        t = np.linspace(0, 1, self.STEPS + 1)[None, :, None]
        self.rays = (1 - t) ** 2 * base[:, None] + 2 * t * (1 - t) * bow[:, None] + t ** 2 * tip[:, None]  # ray, step, (p, q)
        self.count, self.columns, self.stations = count, columns, stations
        self.net = self.rays.copy()
        self.net[:, 0] -= embed * self.unit(self.rays[:, 1] - self.rays[:, 0])
        self.net[:, -1] += pad * self.unit(self.rays[:, -1] - self.rays[:, -2])
        self.threads = []
        for ray, points in threads:
            line = np.array([(*self.rays[ray, -2], points[0][2]), *points], float)
            way = self.unit(np.gradient(line[:, :2], axis=0))
            # the thread carries on the front edge of its ray and has its width behind it
            across = np.stack([-way[:, 1], way[:, 0]], axis=1) * line[:, 2:]
            if np.dot(across[1], self.rays[2 if ray == 0 else ray - 2, -1] - self.rays[ray, -1]) < 0:
                across = -across
            self.threads.append((line[:, :2], line[:, :2] + across))
        every = np.concatenate([self.net.reshape(-1, 2), self.rays.reshape(-1, 2), *[np.concatenate(pair) for pair in self.threads]])
        self.low, self.high = every.min(axis=0) - 0.03, every.max(axis=0) + 0.03

    @staticmethod
    def unit(v):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def pixel(self, pq, corner):
        return np.array([corner[0] + (pq[0] - self.low[0]) * DENSITY, corner[1] + (self.high[1] - pq[1]) * DENSITY])

    def quads(self, columns=None, stations=None):
        columns, stations = columns or self.columns, stations or self.stations
        for a, b in zip(columns, columns[1:]):
            for s, t in zip(stations, stations[1:]):
                yield [self.net[a, s], self.net[b, s], self.net[b, t], self.net[a, t]]
        for left, right in self.threads:
            for i in range(len(left) - 1):
                yield [left[i], right[i], right[i + 1], left[i + 1]]

    def add_to(self, mesh, place, name, outward, flip=(1, 1, 1), **which):
        for quad in self.quads(**which):
            mesh.add([np.asarray(place(*pq), float) * flip for pq in quad], [self.pixel(pq, LAYOUT[name]) for pq in quad],
                     outward=np.asarray(outward, float) * flip, island=name, attrs=[tuple(pq) for pq in quad], mirrored=flip[0] < 0)

    def map(self, corner):
        """For every texel of the picture: whether the fin is there, its place between the first ray (0) and the last (1),
        its place along the rays, its distance from the next ray in units, and whether it belongs to a thread."""
        inside, thread = np.zeros((HEIGHT, WIDTH), bool), np.zeros((HEIGHT, WIDTH), bool)
        position, along, off = (np.zeros((HEIGHT, WIDTH)) for _ in range(3))
        grid = self.rays.copy()
        grid[:, 0] = self.net[:, 0]
        for i in range(self.count - 1):
            for j in range(self.STEPS):
                corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                uv = np.array([self.pixel(grid[c], corner) for c in corners])
                values = np.array([(a / (self.count - 1), b / self.STEPS, a - i) for a, b in corners])
                gap = np.linalg.norm(grid[i, j] - grid[i + 1, j]), np.linalg.norm(grid[i, j + 1] - grid[i + 1, j + 1])
                for tri in ([0, 1, 2], [0, 2, 3]):
                    hit = triangle(uv[tri], WIDTH, HEIGHT)
                    if hit is not None:
                        ys, xs, weights = hit
                        got = weights @ values[tri]
                        inside[ys, xs], position[ys, xs], along[ys, xs] = True, got[:, 0], got[:, 1]
                        off[ys, xs] = np.minimum(got[:, 2], 1 - got[:, 2]) * np.mean(gap)
        for left, right in self.threads:
            for i in range(len(left) - 1):
                uv = np.array([self.pixel(p, corner) for p in (left[i], right[i], right[i + 1], left[i + 1])])
                for tri in ([0, 1, 2], [0, 2, 3]):
                    hit = triangle(uv[tri], WIDTH, HEIGHT)
                    if hit is not None:
                        thread[hit[0], hit[1]] = True
        return inside, position, along, off, paintkit.grow(thread, 1)


def fins():
    """The fins in their own planes: (d, y) for those on the midline, (distance from the root line, d) for the paired ones."""
    t = lambda d: float(top(d)) - 0.02
    return {
        # Six soft rays behind a spine that ends in a thread, the hind edge hollow.
        "dorsal_1": Sheet([(4.48, t(4.48)), (5.00, t(5.00)), (5.50, t(5.50))], [(4.98, 2.90), (5.32, 2.52), (5.74, 2.22)],
                          [(5.90, 3.48), (5.84, 3.04), (5.86, 2.68), (5.96, 2.44), (6.12, 2.25)], 8, [0, 1, 3, 7], [0, 4, 8],
                          [(0, [(5.90, 3.48, 0.100), (6.46, 3.73, 0.068), (7.14, 3.86, 0.034)])]),
        # The adipose fin: a fleshy flap without rays, free at its hind end.
        "dorsal_2": Sheet([(8.70, t(8.70)), (9.40, t(9.40)), (10.12, t(10.12))], [(8.98, 1.66), (9.62, 1.66), (10.18, 1.42)],
                          [(9.46, 1.81), (9.94, 1.87), (10.28, 1.79), (10.40, 1.63), (10.36, 1.46)], 9, [0, 3, 5, 8], [0, 8]),
        "anal": Sheet([(9.02, 0.42), (9.55, 0.48), (10.05, 0.54)], [(9.36, 0.24), (9.85, 0.34), (10.28, 0.48)],
                      [(9.86, 0.055), (10.16, 0.10), (10.38, 0.19), (10.54, 0.31), (10.60, 0.42)], 9, [0, 2, 5, 8], [0, 8]),
        # Deeply forked, both lobes sickles that end in threads. The lower one trails along the ground.
        "caudal": Sheet([(12.30, 1.12), (12.42, AXIS), (12.30, 0.69)], [(13.25, 1.28), (13.10, 1.12), (12.95, AXIS), (13.10, 0.69), (13.25, 0.54)],
                        [(15.00, 1.87), (14.92, 1.54), (14.66, 1.27), (14.30, 1.08), (13.98, 0.97), (13.82, AXIS),
                         (13.98, 0.84), (14.30, 0.74), (14.66, 0.56), (14.92, 0.33), (15.00, 0.08)], 17, [0, 2, 5, 8, 11, 14, 16], [0, 4, 8],
                        [(0, [(15.00, 1.87, 0.110), (15.48, 1.97, 0.070), (15.9947, 2.05, 0.034)]),
                         (16, [(15.00, 0.08, 0.110), (15.42, 0.065, 0.070), (15.88, 0.045, 0.034)])]),
        # Broad wings: the first ray thick, swept back like a sickle, and drawn out into a long thread.
        "pectoral": Sheet([(0.00, 3.28), (0.00, 3.90), (0.00, 4.50)], [(1.20, 3.34), (0.74, 4.12), (0.10, 4.76)],
                          [(2.18, 4.62), (1.84, 4.80), (1.44, 4.92), (1.06, 5.04), (0.68, 5.14), (0.36, 5.10), (0.12, 4.90)], 13, [0, 1, 4, 8, 12], [0, 4, 8],
                          [(0, [(2.18, 4.62, 0.120), (2.56, 5.10, 0.074), (2.86, 5.74, 0.034)])]),
        "pelvic": Sheet([(0.00, 6.02), (0.04, 6.28), (0.06, 6.52)], [(0.52, 6.14), (0.36, 6.60), (0.10, 6.86)],
                        [(0.98, 6.86), (0.82, 7.10), (0.58, 7.24), (0.34, 7.26), (0.14, 7.14)], 7, [0, 2, 4, 6], [0, 8]),
    }


def midline(d, y):
    return 0.0, y, z(d)


def on_pectoral(p, d):
    """The right pectoral slopes from the flank down to the ground and lies flat on it from there. Its front edge is a little higher."""
    return 1.36 + p, float(np.interp(p, [-0.1, 0.0, 1.0, 2.1, 2.9], [0.44, 0.43, 0.27, 0.085, 0.045])) - 0.035 * np.clip(d - 4.0, -0.7, 0.9) * np.interp(p, [0, 2], [1, 0]), z(d)


def on_pelvic(p, d):
    return 0.80 + p, float(np.interp(p, [-0.1, 0.0, 1.0], [0.17, 0.155, 0.045])), z(d)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def ribbon(mesh, line, name, size, side, tilt, simple=False):
    """A flat barbel that tapers. Its texture runs from the root (left) to the tip. `tilt` is how far its width stands up instead of lying along the ground."""
    line = np.asarray(line, float)
    middle = np.stack([line[:, 1], line[:, 2], z(line[:, 0])], axis=1)
    way = np.gradient(middle, axis=0)
    across = np.array([unit(np.cross(w, (0, 1, 0))) for w in way]) * np.cos(tilt) + np.array([0, 1, 0]) * np.sin(tilt)
    a, b = middle - across * line[:, 3:] / 2, middle + across * line[:, 3:] / 2
    for edge in (a, b):
        edge[:, 1] = np.maximum(edge[:, 1], 0.015)
    share = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])
    share /= share[-1]
    x, y = LAYOUT[name]
    kept = [0, 2, len(line) - 1] if simple else range(len(line))
    for i, j in zip(kept, kept[1:]):
        u, v = x + 1 + share[i] * (size[0] - 2), x + 1 + share[j] * (size[0] - 2)
        mesh.add([p * (side, 1, 1) for p in (a[i], a[j], b[j], b[i])], [(u, y + 1), (v, y + 1), (v, y + size[1] - 1), (u, y + size[1] - 1)],
                 outward=(0.3 * side, 1, -0.3), island=name, mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.80, 0))
    body = model.bone("body", "root", (0, 0.80, z(4.60)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    chin_barbels = model.bone("chin_barbels", "jaw", (0, 0.08, z(0.60)))
    model.bone("dorsal_fin_1", "body", (0, float(top(4.48)), z(4.48)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(8.70)), z(8.70)))
    model.bone("anal_fin", "rear", (0, float(bot(9.02)), z(9.02)))
    for name, parent, origin in (("pectoral", "body", np.array(on_pectoral(0, 3.60))), ("pelvic", "body", np.array(on_pelvic(0, 6.20))), ("barbel", "body", BARBEL_AT)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    # Unrolled, the forehead folds over itself; pull its corners apart.
    loft.flat[0][0] += (-3.0, -7.5)
    loft.flat[0][1] += (0.0, -3.5)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.5 if i < 2 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if k > 1:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends, so it
    # reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.4 if i < 2 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Two rows of pointed teeth behind the lips, hidden as long as the mouth is shut.
    tx, ty = LAYOUT["teeth"]
    for mesh, line, foot, rise in ((jaw, [ring[1] for ring in JAW], -0.05, 0.16), (body, [ring[6] for ring in HEAD[:4]], 0.06, -0.14)):
        line = np.array([(x * 0.88, y + foot, z(d) + 0.09) for d, x, y in line])
        share = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        for i in range(len(line) - 1):
            u, v = tx + share[i] * DENSITY, tx + share[i + 1] * DENSITY
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (line[i], line[i + 1], line[i + 1] + (0, rise, 0), line[i] + (0, rise, 0))],
                         [(u, ty + TEETH_SIZE[1]), (v, ty + TEETH_SIZE[1]), (v, ty), (u, ty)], outward=(0.3 * side, 0.4, -1), island="teeth", mirrored=True)

    # Eyes: small, in a low bulge of the skin on top of the head, looking up and sideways.
    corners = [loft.rings[a][b] for a, b in ((4, 2), (5, 2), (5, 3), (4, 3))]
    centre, normal, _, _ = frame_of(corners)
    normal = normal if normal[1] > 0 else -normal
    spot = np.array([EYE["x"], 0.0, z(EYE["d"])])
    spot[1] = centre[1] - (normal[0] * (spot[0] - centre[0]) + normal[2] * (spot[2] - centre[2])) / normal[1]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.92, a, 0.062) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # Barbels: the broad ones at the corners of the mouth, a thin one behind each nostril, four under the chin.
    for side, name in ((1, "right"), (-1, "left")):
        ribbon(model.mesh(f"barbel_{name}"), BARBEL, "barbel", BARBEL_SIZE, side, np.radians(28))
        for line in CHIN:
            ribbon(chin_barbels, line, "chin", CHIN_SIZE, side, np.radians(15))
        d, x = NOSTRIL
        u, v = LAYOUT["nasal"]
        body.add([np.array(p) * (side, 1, 1) for p in ((x - 0.07, 1.060, z(d + 0.02)), (x + 0.07, 1.010, z(d - 0.02)), (x + 0.13, 1.370, z(d + 0.13)))],
                 [(u, v + NASAL_SIZE[1]), (u + NASAL_SIZE[0], v + NASAL_SIZE[1]), (u + NASAL_SIZE[0] / 2, v)], outward=(0, 0.6, -1), island="nasal", mirrored=True)

    # Fins.
    parts = fins()
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), midline, name, (-1, 0, 0))
    for side, flip in (("right", (1, 1, 1)), ("left", (-1, 1, 1))):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), on_pectoral, "pectoral", (0, 1, 0), flip)
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), on_pelvic, "pelvic", (0, 1, 0), flip)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.085)[:2] for a in np.radians([45, 135, 225, 315])],
                  without=("jaw", "chin_barbels"), tolerance=0.0110)
    # Fins and barbels keep their outline with fewer faces.
    parts["caudal"].add_to(model.far["caudal_fin"], midline, "caudal", (-1, 0, 0), columns=[0, 3, 8, 13, 16], stations=[0, 8])
    model.far["dorsal_fin_1"] = Mesh()
    parts["dorsal_1"].add_to(model.far["dorsal_fin_1"], midline, "dorsal_1", (-1, 0, 0), columns=[0, 2, 7], stations=[0, 8])
    for side, flip in (("right", (1, 1, 1)), ("left", (-1, 1, 1))):
        far = model.far[f"pectoral_{side}"] = Mesh()
        parts["pectoral"].add_to(far, on_pectoral, "pectoral", (0, 1, 0), flip, columns=[0, 4, 12], stations=[0, 4, 8])
        far = model.far[f"barbel_{side}"] = Mesh()
        ribbon(far, BARBEL, "barbel", BARBEL_SIZE, flip[0], np.radians(28), simple=True)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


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


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The back gets the full
# light in the game and the flanks the least, so the flanks are painted lighter than they are to appear.

SKIN = [(108, 97, 77), (114, 101, 79), (124, 109, 84), (143, 126, 96), (180, 158, 121), (222, 198, 154), (242, 224, 186), (238, 223, 192), (234, 220, 190)]
OLIVE, SAND, PALE = (112, 106, 72), (178, 154, 110), (210, 188, 142)
DARK, DARKER = (50, 42, 36), (34, 29, 27)
RUST, ORANGE, YELLOW = (150, 92, 56), (200, 122, 62), (222, 172, 104)
MOUTH, GILLS, LIP_PALE, TOOTH = (150, 92, 84), (78, 42, 38), (216, 194, 156), (240, 232, 208)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def blocks(mask, size):
    """A function that gives all texels of a small block the value at its middle, which keeps marks crisp."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    by, bx = np.clip(ys // size * size + size // 2, 0, HEIGHT - 1), np.clip(xs // size * size + size // 2, 0, WIDTH - 1)
    return lambda values: np.where(mask[by, bx], values[by, bx], values)


def line(a, b, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the skin."""
    return step(half + soft, half, paintkit.polyline_distance(a, b, points)[0])


def dots(a, b, seed, cell, radius, chance):
    """Strength 0..1 of small round spots strewn at random, at most one in every cell of a net."""
    ix, iy = np.floor(a / cell), np.floor(b / cell)
    r1, r2, r3, luck = (paintkit.cell_random(ix, iy, seed + i) for i in range(4))
    away = np.hypot(a / cell - ix - 0.25 - 0.5 * r1, b / cell - iy - 0.25 - 0.5 * r2) * cell
    return (away < radius * (0.65 + 0.6 * r3)) * (luck < chance) * (0.6 + 0.4 * r3)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    s = t * girth  # distance from the middle of the back along the skin
    block = blocks(mask, 2)
    bd, bs, bt = block(d), block(s), block(t)

    wave = 0.10 * (noise(bd * 1.3, bt * 5, 1) - 0.5) + 0.05 * (noise(bd * 4, bt * 14, 2) - 0.5)
    colour = ramp(np.clip(bt + wave * step(0.06, 0.2, bt), 0, 1), [0.0, 0.10, 0.22, 0.34, 0.46, 0.58, 0.70, 0.85, 1.0], SKIN)
    upper = step(0.66, 0.54, bt + wave)
    colour = mix(colour, OLIVE, 0.30 * step(0.44, 0.70, noise(bd * 0.9 + 3, bs * 1.1, 3)) * upper)
    # behind the head the ground colour is paler and yellower between the saddles
    colour = mix(colour, SAND, 0.55 * step(6.0, 7.0, bd) * upper)

    # The large dark saddles: under the dorsal fin, under the adipose fin, at the root of the tail.
    ragged = 0.55 * (noise(bd * 1.5, bs * 1.8, 22) - 0.5) + 0.26 * (noise(bd * 4, bs * 4, 24) - 0.5)
    at = bd + ragged + 0.22 * np.sin(bs * 2.1)
    saddle = np.zeros(mask.shape)
    for front, back, down, lean in ((4.75, 6.35, 0.60, 0.05), (8.55, 10.20, 0.80, 0.10), (12.02, 13.5, 1.10, 0.0)):
        narrow = lean + 0.50 * np.clip(bt / down, 0, 1.2) ** 2 * (down < 1)
        inside = np.minimum(at - front - narrow, back - narrow - at)
        saddle = np.maximum(saddle, step(-0.03, 0.05, inside) * step(down + 0.02, down - 0.02, bt + 0.22 * ragged))
        # a pale, narrow seam round the dark
        colour = mix(colour, PALE, 0.42 * step(-0.34, -0.10, inside) * step(0.02, -0.03, inside) * step(down + 0.10, down, bt) * step(6.0, 6.3, bd))
    colour = mix(colour, DARK, 0.90 * saddle)
    colour = mix(colour, DARKER, 0.60 * saddle * step(0.48, 0.60, noise(bd * 2.6, bs * 2.6, 23)))
    colour = mix(colour, SKIN[2], 0.40 * saddle * step(0.66, 0.72, noise(bd * 3.4, bs * 3.4, 27)))
    # loose blots along the flank, as if the saddles had splashed
    blot = step(0.63, 0.68, 0.7 * noise(bd * 1.6 + 9, bs * 2.0, 31) + 0.3 * noise(bd * 5, bs * 5, 32)) * step(0.20, 0.32, bt) * step(0.66, 0.58, bt) * step(4.2, 5.0, bd)
    colour = mix(colour, DARK, 0.55 * blot * (1 - saddle))
    shadow = step(0.45, 0.70, noise(bd * 0.8, bs * 0.9, 35)) * upper * step(5.0, 3.6, bd)
    colour = mix(colour, DARK, 0.20 * shadow)

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0, 8.0],
                        [0.94, 0.98, 1.00, 1.02, 0.99, 1.04, 1.02, 1.08, 1.05, 1.08, 1.03, 1.03, 1.0, 0.98])[..., None]

    # Rough, leathery skin: short wrinkles along the body, and a pepper of small dark dots.
    grain = noise(d * 7, s * 15, 41) - 0.5
    colour *= (1 + 0.13 * grain * step(0.80, 0.66, t))[..., None]
    crowd = step(0.30, 0.70, noise(d * 0.9, s * 1.2, 55))
    pepper = np.maximum(dots(d + 0.3 * s, s, 50, 0.150, 0.027, 0.62), 0.8 * dots(d - 0.4 * s, s, 54, 0.230, 0.040, 0.45)) * (0.35 + 0.65 * crowd)
    colour = mix(colour, DARKER, 0.44 * pepper * step(0.72, 0.60, t) * step(0.7, 1.4, d) * (1 - saddle))
    colour = mix(colour, SAND, 0.22 * dots(d + 5, s, 58, 0.20, 0.034, 0.6) * saddle)
    # lateral line: a faint pale thread
    away = np.abs(s - np.interp(d, [3.3, 4.5, 7.0, 10.4, 12.2], [1.72, 1.80, 1.10, 0.50, 0.38]))
    colour = mix(colour, PALE, 0.26 * (away < 0.028) * step(3.6, 4.2, d))

    # The bony process of the nape: a dark furrow from the crown to the dorsal fin, and the knob in front of the fin.
    furrow = np.interp(d, [2.3, 2.7, 3.6, 4.1], [0.02, 0.085, 0.075, 0.02])
    colour = mix(colour, DARK, 0.55 * step(furrow + 0.03, furrow, s) * step(2.2, 2.4, d) * step(4.15, 3.95, d))
    colour = mix(colour, SAND, 0.30 * step(0.20, 0.02, np.abs(s - 0.22)) * step(2.5, 2.9, d) * step(4.3, 3.6, d))
    colour *= (1 - 0.30 * step(0.05, 0.02, s) * ((d > 4.4) & (d < 5.6) | (d > 8.6) & (d < 10.2)))[..., None]

    # Shadow under the gill cover, and the hollow over the base of the pectoral.
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.50 * step(0.42, 0.02, behind) * (behind >= 0) * step(1.9, 2.8, k) * step(7.4, 6.6, k))[..., None]
    colour = mix(colour, RUST, 0.40 * step(1.0, 0.5, np.hypot((d - 3.85) / 0.75, (y - 0.42) / 0.22)) * step(4, 4.5, k))

    head = paint_head(mask, colour, x, y, d, k, ring, s, t, block)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, colour, x, y, d, k, ring, s, t, block):
    """Darker on the crown, with a fan of fine ridges in the skin; pale lips; the gill cover's edge in relief."""
    bd, bx = block(d), block(x)
    under = step(5.5, 6.3, k) * (ring > MOUTH_RINGS - 0.4)
    head = mix(colour, (118, 106, 76), 0.45 * step(2.6, 1.6, k))
    # the crown: ridges that fan out from a place between and behind the eyes
    fan = np.arctan2(x, 2.9 - d)
    away = np.hypot(x, d - 2.5)
    broken = step(0.30, 0.55, noise(away * 6, fan * 9, 62))
    ridge = np.sin(fan * 40 + 5.0 * noise(d * 2.4, x * 4, 61)) * broken * step(1.30, 0.7, away) * step(0.20, 0.45, away) * step(2.6, 1.8, k) * step(GILL_RING - 0.1, GILL_RING - 0.7, ring)
    head *= (1 - 0.09 * step(0.0, 0.6, ridge))[..., None]
    head = mix(head, SAND, 0.13 * step(0.1, 0.8, -ridge))
    # muscles of the jaw bulge at both sides of the crown: a soft dark furrow between
    head *= (1 - 0.20 * line(bd, bx, [(1.55, 0.44), (2.1, 0.50), (2.75, 0.62)], 0.03, 0.10) * (k < 3))[..., None]
    head = mix(head, SAND, 0.26 * step(1.0, 0.2, np.hypot((bd - 2.25) / 0.55, (bx - 0.95) / 0.30)) * (k < 4))
    # cheek and gill cover
    side = step(2.6, 3.2, k) * step(7.4, 6.6, k)
    crease = ring - 6.15 - 0.10 * np.sin(k)
    head *= (1 - 0.17 * side * step(0.16, 0.04, np.abs(crease)))[..., None]
    head = mix(head, PALE, 0.20 * side * step(0.10, 0.03, np.abs(crease + 0.17)))
    edge = GILL_RING - ring
    head = mix(head, PALE, 0.50 * step(0.13, 0.05, edge) * side)
    head *= (1 - 0.16 * step(0.36, 0.22, edge) * step(0.10, 0.18, edge) * side)[..., None]
    # folds of the pale throat
    folds = np.sin(2 * np.pi * 1.5 * ring)
    head *= (1 - 0.028 * under * (1 + folds))[..., None]

    # Nostrils: two pits with a pale rim.
    for centre, wide in ((NOSTRIL[0] - 0.09, 0.052), (NOSTRIL[0] + 0.10, 0.046)):
        # round on the picture, which keeps their edges clean where the skin of the snout is unrolled askew
        away = np.where(mask & (k < 3), np.hypot(d - centre, x - NOSTRIL[1]), 9.0)
        ay, ax = np.unravel_index(np.argmin(away), away.shape)
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
        pit = np.hypot(xs - ax, ys - ay) / DENSITY
        head = mix(head, SAND, 0.45 * (pit < wide + 0.035))
        head = np.where((pit < wide)[..., None], (74, 40, 36), head)
    # The eye sits in a paler ring of skin.
    socket = np.hypot(d - EYE["d"], x - EYE["x"]) / EYE["radius"]
    head = mix(head, SAND, 0.45 * step(2.3, 1.7, socket) * (k > 1.5) * (k < 3.5))

    # The upper lip: a pale, wrinkled roll under a dark crease.
    jaw = step(MOUTH_RINGS + 0.05, MOUTH_RINGS - 0.5, ring)
    head *= (1 - 0.34 * jaw * step(0.22, 0.06, np.abs(k - 4.95)))[..., None]
    roll = ramp(k, [5.0, 5.35, 5.8, 6.0], [RUST, LIP_PALE, LIP_PALE, (150, 120, 88)])
    roll *= (1 - 0.14 * step(0.55, 0.62, noise((x + d) * 11, 0 * x, 66)))[..., None]
    return mix(head, roll, 0.90 * jaw * step(5.0, 5.2, k) * (k <= LIP + 0.01))


def paint_jaw(attrs):
    """A thick pale lip with a sheen on its roll, a crease under it, the chin as pale as the belly."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.3, 1.9, 2.6, 2.95, 3.2, 4.0, 5.0], [(140, 102, 82), (180, 150, 114), (206, 182, 144), (190, 164, 126), (146, 118, 88), (208, 188, 154), (228, 212, 180), (234, 220, 190)])
    colour *= (1 - 0.10 * step(0.55, 0.62, noise((x + d) * 11, 0 * x, 67)) * step(3.0, 2.6, k))[..., None]
    return mix(colour, RUST, 0.16 * step(0.55, 0.66, noise(d * 5, x * 5, 68)) * step(3, 3.3, k) * step(4.9, 4.2, k))


def paint_eye(attrs):
    """A small dark eye with a dull golden ring, in a rim of skin."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.broadcast_to(np.asarray((148, 128, 90), float), (*a.shape, 3)).copy()
    colour = mix(colour, (96, 82, 60), step(1.18, 0.98, radius))
    colour = np.where((radius < 0.88)[..., None], (146, 122, 82), colour)
    colour = np.where((np.hypot(a * 0.9, b * 1.1) < 0.60)[..., None], (14, 14, 18), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.26)) < 0.13)[..., None], (232, 230, 222), colour)
    return colour


def paint_fin(name, fin):
    """Membranes tinted orange-brown, dark at their roots, with loose dark bands and spots; the first ray thick and pale, its thread too."""
    inside, position, along, off, thread = fin.map(LAYOUT[name])
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    a, b = xs / DENSITY, ys / DENSITY
    lobe = 1 - np.abs(2 * position - 1) if name == "caudal" else position  # 0 at the edge that leads
    seed = {"dorsal_1": 200, "dorsal_2": 210, "anal": 220, "caudal": 230, "pectoral": 240, "pelvic": 250}[name]
    rough = 0.5 * (noise(a * 3, b * 3, seed) - 0.5) + 0.25 * (noise(a * 8, b * 8, seed + 1) - 0.5)

    colour = ramp(np.clip(along + 0.4 * rough, 0, 1), [0.0, 0.25, 0.6, 1.0], [(136, 104, 68), (172, 124, 74), (196, 138, 80), (206, 146, 88)])
    if name == "dorsal_2":  # a flap of skin, dark at its root like the saddle under it
        colour = ramp(np.clip(along + 0.7 * rough, 0, 1), [0.0, 0.18, 0.26, 0.70, 1.0], [DARK, DARK, (170, 138, 92), (200, 162, 104), (214, 168, 100)])
        colour = mix(colour, DARK, 0.50 * dots(a, b, seed + 5, 0.13, 0.034, 0.5))
        return colour, inside
    if name == "caudal":
        # as on the photographs: a dark root cut by pale rays, then dark hearts in both lobes with pale edges
        colour = mix(colour, YELLOW, 0.45 * step(0.40, 0.10, lobe))
        band = step(0.02, 0.10, 0.17 - np.abs(along + 0.35 * rough - 0.12))
        heart = step(0.04, 0.12, 0.29 - np.abs(along + 0.9 * rough - 0.66)) * step(0.16, 0.24, lobe + 0.16 * rough)
        dark = np.maximum(band * 0.95, heart * 0.85)
    elif name == "pectoral":
        dark = 0.80 * np.maximum(step(0.02, 0.10, 0.17 - np.abs(along + 0.5 * rough - 0.46)), 0.85 * step(0.02, 0.10, 0.10 - np.abs(along + 0.5 * rough - 0.84)))
        dark *= step(0.03, 0.10, lobe)
    else:
        dark = 0.82 * step(0.02, 0.10, 0.18 - np.abs(along + 0.5 * rough - (0.46 if name == "dorsal_1" else 0.52)))
        dark *= step(0.03, 0.12, lobe)
    colour = mix(colour, DARK, dark)
    colour = mix(colour, DARK, 0.45 * dots(a, b, seed + 5, 0.13, 0.030, 0.50) * (1 - dark) * step(0.05, 0.15, along))
    colour = mix(colour, ORANGE, 0.45 * step(0.80, 0.95, along) * (1 - dark))
    # rays: light lines, less bright over the dark
    colour = mix(colour, YELLOW, (0.32 - 0.24 * dark) * (off < 0.020) * step(0.03, 0.10, along))
    colour *= (1 - 0.10 * (off > 0.055))[..., None]
    # the thick first ray
    thick = np.interp(along, [0, 1], [0.085, 0.045]) * (fin.count - 1) / {"dorsal_1": 1.0, "anal": 1.3, "caudal": 1.9, "pectoral": 1.5, "pelvic": 1.0}[name] / (fin.count - 1)
    first = lobe < thick * (2 if name == "caudal" else 1)
    bars = noise(along * 9, 0 * along, seed + 8)
    colour = np.where(first[..., None], mix(np.broadcast_to(np.asarray((206, 158, 98), float), colour.shape), RUST, 0.55 * step(0.5, 0.6, bars)), colour)
    colour = np.where((thread & ~(inside & (along < 0.93)))[..., None], (222, 170, 110), colour)
    if name in ("pectoral", "pelvic"):  # they lie flat, where the light is much stronger than on the flank
        colour = colour * 0.86
    # between the tips of the rays the edge is frayed
    across = position * (fin.count - 1) % 1
    frayed = along <= 1 - 0.045 * np.sin(np.pi * across) ** 0.7 * (lobe > 0.03)
    return colour, inside & frayed | thread


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("eye", lambda mask, attrs: paint_eye(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", MOUTH), ("gills", GILLS)):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    for name, (wide, high), stops in (("barbel", BARBEL_SIZE, [(120, 104, 74), (146, 116, 76), (186, 134, 82), (206, 150, 92), (210, 160, 104)]),
                                      ("chin", CHIN_SIZE, [(214, 190, 150), (218, 188, 140), (212, 170, 116), (208, 160, 104), (206, 156, 100)])):
        px, py = LAYOUT[name]
        ys, xs = np.mgrid[0:high, 0:wide]
        strip = ramp(xs / wide, [0.0, 0.18, 0.45, 0.75, 1.0], stops)
        strip *= (1 - 0.12 * (np.minimum(ys, high - 1 - ys) < 2) - 0.10 * (noise(xs / 5, ys / 4, 77) - 0.5))[..., None]
        if name == "barbel":
            strip = mix(strip, DARK, 0.50 * (dots(xs / DENSITY, ys / DENSITY, 78, 0.14, 0.036, 0.6)) * step(0.7, 0.4, xs / wide))
        colour[py:py + high, px:px + wide], alpha[py:py + high, px:px + wide] = strip, True
    px, py = LAYOUT["nasal"]
    colour[py:py + NASAL_SIZE[1], px:px + NASAL_SIZE[0]] = ramp(np.linspace(0, 1, NASAL_SIZE[1]), [0, 0.6, 1], [(222, 196, 150), (208, 168, 112), (160, 124, 82)])[:, None]
    alpha[py:py + NASAL_SIZE[1], px:px + NASAL_SIZE[0]] = True
    colour, alpha = paintkit.bleed(colour, alpha, 2)

    px, py = LAYOUT["teeth"]
    ys, xs = np.mgrid[0:TEETH_SIZE[1], 0:TEETH_SIZE[0]]
    tooth = np.abs(xs % 6 - 2.5) <= np.interp(ys, [0, 1, 4], [0.5, 0.5, 2.5])
    colour[py:py + TEETH_SIZE[1], px:px + TEETH_SIZE[0]], alpha[py:py + TEETH_SIZE[1], px:px + TEETH_SIZE[0]] = TOOTH, tooth
    for name, fin in parts.items():
        shown, there = paint_fin(name, fin)
        used = paintkit.grow(paintkit.coverage([face for face in faces if face.island == name], WIDTH, HEIGHT) > 0, 1)
        colour[used], alpha[used] = shown[used], there[used]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    sine, clips = animkit.sine, {}

    # Lying pressed to the bottom: the jaw and the gill covers breathe, the barbels feel about slowly, the edges of the fins stir.
    idle = animkit.Clip(3.0, 36)
    breath = lambda phase, lag: max(0.0, sine(phase, 1, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (2.4 * breath(phase, 0), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.014 * breath(phase, 70), 1, 1))
    idle.rotate("barbel_right", lambda phase: (0, 5 * sine(phase, 1, 0) + 2 * sine(phase, 2, 70), 1.5 * sine(phase, 1, 110)))
    idle.rotate("barbel_left", lambda phase: (0, 5 * sine(phase, 1, 130) + 2 * sine(phase, 2, 310), 1.5 * sine(phase, 1, 300)))
    idle.rotate("chin_barbels", lambda phase: (-4.0 * breath(phase, 0), 3 * sine(phase, 1, 60), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 50)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * 1.2 * sine(phase, 1, l), s * (0.8 + 0.8 * sine(phase, 1, l + 90))))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 2.0 * sine(phase, 1, 60)))
    idle.rotate("caudal_fin", lambda phase: (0, 2.0 * sine(phase, 1, 120), 0))
    clips["idle"] = idle

    # Sluggish, one beat a second, a hand's breadth over the ground; the pectorals are held out like wings.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 12.0, 105), ("caudal_fin", 15.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 12, s * (7 + 3 * sine(phase, 1, 40 + 25 * s))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 14, s * (4 + 2 * sine(phase, 1, 90))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 11 + 4 * sine(phase, 1, 120), s * (5 + 2 * sine(phase, 1, 60 * s))))
    swim.rotate("chin_barbels", lambda phase: (8 + 2 * sine(phase, 1, 60), 3 * sine(phase, 1, 150), 0))
    swim.rotate("dorsal_fin_1", lambda phase: (-6, 0, 2 * sine(phase, 1, 90)))
    swim.track("root", "position", lambda phase: (0, 0.35 + 0.04 * sine(phase, 1, 30), 0))
    clips["swim"] = swim

    # Fleeing: five hard beats a second, the dorsal fin laid down, paired fins and barbels swept back.
    dart = animkit.Clip(0.2, 12)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 14.0, 55), ("tail", 17.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 54, sign * 5))
        dart.hold(f"pectoral_{side}", "scale", (0.82, 1, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 40, sign * 5))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 34 + 4 * sine(phase, 1, 120), s * 3))
    dart.hold("chin_barbels", "rotation", (12, 0, 0))
    dart.hold("dorsal_fin_1", "rotation", (-36, 0, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.80, 1))
    dart.hold("root", "position", (0, 0.35, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back, then a pause with a
    # twitch, gasping all the while.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.80 + 0.45 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -14), ("tail", -18), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (8 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    # what lies under the fish is pressed flat against it, what lies above hangs
    flop.hold("pectoral_left", "scale", (0.05, 1, 1))
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.hold("barbel_left", "scale", (0.45, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 34 - 14 * max(0.0, curl(phase)), 0))
    flop.rotate("pelvic_right", lambda phase: (0, 30 - 10 * max(0.0, curl(phase)), 0))
    flop.rotate("barbel_right", lambda phase: (0, 26 + 6 * curl(phase), 0))
    flop.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (26, 0, 0))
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
    replaced = sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; far bones hold {sum(len(mesh.faces) for mesh in fish.far.values())} instead of {replaced}")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
