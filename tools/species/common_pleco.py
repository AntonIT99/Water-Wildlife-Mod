"""Common pleco or suckermouth catfish (Hypostomus plecostomus): model, texture and animations.

    python tools/species/common_pleco.py            writes the three asset files
    python tools/species/common_pleco.py --layout   writes a texture that shows the layout instead

A fish of 28 cm total length at real size: 16 units to the block, so 4.48 units from the snout to the tip of the lower
lobe of the tail. Everything below is written in percent of that length and scaled at the very end (`UNIT`): `d` is the
distance behind the snout, `y` the height above the entity's origin. Measured on photographs from the side: eye at 12 %,
dorsal fin from 28 to 48 %, spine of the adipose fin at 58 %, end of the flesh at 70 %, back 16.5 % above the belly;
and from above: 21.5 % wide at the gill covers, the eyes 11.6 % apart.

The body is a half round vault over a flat floor. Five rows of bony plates lie on each flank, and the points of a ring
are the keels between them, so that the painted plates end where the shape has its edges. The mouth is no cut in the head
but a sucker of its own under it, on the bone `jaw`, which pumps while the fish holds on.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step
from raster import triangle

NAME = "common_pleco"
WIDTH, HEIGHT = 512, 256
LENGTH = 4.48
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 4.6           # texels per percent: a texel is about 0.6 mm of fish
EYE_DENSITY = 6.0


def z(d):
    return d - 50.0


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the head: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (20.0, 17.40, 1.50, 10.40),
    (24.0, 17.90, 1.50, 10.30),
    (28.0, 18.00, 1.50, 9.95),
    (35.0, 16.40, 1.50, 8.90),
    (42.0, 14.10, 1.60, 7.30),
    (49.0, 12.10, 2.10, 5.50),
    (56.0, 10.90, 3.00, 4.05),
    (62.0, 10.45, 3.75, 3.05),
    (70.0, 10.70, 4.30, 2.25),
])
JOINTS = (49.0, 62.0, 70.0)     # body | rear | tail | caudal fin
AXIS = 7.5                      # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and that of the belly, the share of the half width and of
# the depth below the back. Point 5 is the lateral keel, point 6 the edge of the flat belly.
SHAPES = [
    (22.0, [(0.21, 0.015), (0.50, 0.110), (0.79, 0.310), (0.95, 0.540), (1.00, 0.770), (0.86, 0.985)]),
    (28.0, [(0.17, 0.030), (0.47, 0.150), (0.77, 0.350), (0.94, 0.560), (1.00, 0.780), (0.85, 0.985)]),
    (42.0, [(0.19, 0.025), (0.50, 0.140), (0.80, 0.330), (0.96, 0.540), (1.00, 0.760), (0.80, 0.980)]),
    (56.0, [(0.27, 0.020), (0.60, 0.120), (0.89, 0.310), (1.00, 0.520), (0.97, 0.740), (0.72, 0.970)]),
    (70.0, [(0.32, 0.030), (0.68, 0.140), (0.94, 0.330), (1.00, 0.530), (0.94, 0.740), (0.62, 0.960)]),
]
POINTS = 8      # of a half ring
WIDEST = 5      # index at which the texture is anchored

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is the profile of the blunt snout on the
# plane of symmetry. The last two points are the flat underside, which carries the sucker.
HEAD = [
    [(1.70, 0.0, 9.30), (1.05, 0.0, 8.85), (0.45, 0.0, 8.10), (0.08, 0.0, 7.20), (0.00, 0.0, 6.20), (0.20, 0.0, 4.90), (0.90, 0.0, 3.50), (1.70, 0.0, 3.00)],
    [(2.90, 0.0, 10.20), (2.70, 1.60, 9.95), (2.15, 3.25, 9.05), (1.65, 4.40, 7.75), (1.45, 4.95, 6.35), (1.55, 5.10, 4.70), (2.20, 4.60, 3.00), (3.00, 0.0, 2.60)],
    [(5.90, 0.0, 12.30), (5.80, 1.90, 12.15), (5.40, 4.15, 11.20), (5.00, 6.05, 9.30), (4.75, 7.10, 7.05), (4.80, 7.40, 4.90), (5.40, 6.70, 2.40), (6.00, 0.0, 2.10)],
    [(9.80, 0.0, 14.40), (9.75, 2.15, 14.25), (9.60, 4.70, 13.35), (9.40, 7.20, 10.85), (9.20, 8.55, 7.80), (9.15, 8.95, 4.95), (9.50, 8.00, 2.20), (10.0, 0.0, 1.90)],
    [(14.2, 0.0, 16.20), (14.2, 2.35, 16.00), (14.1, 5.15, 14.95), (14.0, 8.10, 11.95), (13.8, 9.75, 8.20), (13.6, 10.25, 4.95), (13.2, 9.00, 1.80), (13.0, 0.0, 1.60)],
    # edge of the gill cover and of the bony helmet
    [(20.6, 0.0, 17.45), (20.4, 2.35, 17.15), (19.9, 5.35, 15.85), (19.1, 8.45, 12.60), (18.3, 10.20, 8.70), (17.6, 10.75, 5.10), (16.8, 9.40, 1.75), (16.0, 0.0, 1.50)],
]
STEP = (0.0, 0.0, 0.20, 0.38, 0.45, 0.45, 0.0, 0.0)  # how far the helmet stands out from the shoulder
EYE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 10, 12, 14


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ring, at = [], [s for s, _ in SHAPES]
    for k, d in enumerate(np.broadcast_to(np.asarray(ds, float), (POINTS,))):
        fx, fy = (0.0, float(k > 0)) if k in (0, POINTS - 1) else (np.interp(d, at, [points[k - 1][i] for _, points in SHAPES]) for i in (0, 1))
        ring.append((fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(ring)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.05 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt edge on the middle of the fin, which slants like the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.92
    end[:, 2] += (2.6, 2.9, 3.6, 4.2, 4.6, 4.8, 4.7, 4.5)
    return [*head, shoulder, section([25.0, 24.9, 24.6, 24.1, 23.6, 23.2, 22.8, 22.4]), section(29.5), section(38.5), section(JOINTS[0]),
            section(55.5), section(JOINTS[1]), section(66.0), section(JOINTS[2]), end]


EYE = dict(d=11.7, x=6.0, radius=1.45)
EYE_RIM = 1.50      # the socket bulges as far as this
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
NOSTRIL = (6.6, 2.9)

# The sucker: an oval disc of lips. Radii, heights of its neck, rim, inner rim and floor.
DISC = dict(d=7.7, across=5.3, along=4.3)
DISC_LEVELS = [(0.98, 2.90), (1.00, 1.45), (0.86, 0.95), (0.42, 1.50)]  # share of the radius, height
DISC_SHOWN = [1.30, 1.06, 0.86, 0.42]       # where the levels lie on its texture, as share of the radius
BARBEL = [(8.6, 4.6, 1.60, 0.95), (10.0, 7.2, 1.05, 0.65), (11.4, 9.0, 0.45, 0.20)]  # d, x, y, width

LAYOUT = {"skin": (2, 2), "caudal": (356, 2), "dorsal_1": (356, 104), "pectoral": (6, 164), "pelvic": (86, 164), "anal": (138, 164), "dorsal_2": (138, 200),
          "disc": (192, 178), "eye": (262, 178), "gills": (290, 178), "barbel": (300, 178)}
PATCH = 6
BARBEL_SIZE = (26, 6)


# ---------------------------------------------------------------------------------------------
# Fins.

class Sheet:
    """A fin over curved rays, described in its own plane.

    `base`, `bow` and `tip` are lines of points: where the rays begin, what they bend towards and where they end, from the
    first ray to the last. The geometry joins the rays in `columns` at some `stations` along them.
    """
    STEPS = 8

    def __init__(self, base, bow, tip, count, columns, stations, embed=1.3, pad=0.35):
        share = np.linspace(0, 1, count)
        base, bow, tip = (np.stack([np.interp(share, np.linspace(0, 1, len(line)), np.asarray(line, float)[:, i]) for i in (0, 1)], axis=1) for line in (base, bow, tip))
        t = np.linspace(0, 1, self.STEPS + 1)[None, :, None]
        self.rays = (1 - t) ** 2 * base[:, None] + 2 * t * (1 - t) * bow[:, None] + t ** 2 * tip[:, None]  # ray, step, (p, q)
        self.count, self.columns, self.stations = count, columns, stations
        self.net = self.rays.copy()
        self.net[:, 0] -= embed * self.unit(self.rays[:, 1] - self.rays[:, 0])
        self.net[:, -1] += pad * self.unit(self.rays[:, -1] - self.rays[:, -2])
        every = np.concatenate([self.net.reshape(-1, 2), self.rays.reshape(-1, 2)])
        self.low, self.high = every.min(axis=0) - 0.3, every.max(axis=0) + 0.3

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

    def add_to(self, mesh, place, name, outward, flip=(1, 1, 1), **which):
        for quad in self.quads(**which):
            mesh.add([np.asarray(place(*pq), float) * flip for pq in quad], [self.pixel(pq, LAYOUT[name]) for pq in quad],
                     outward=np.asarray(outward, float) * flip, island=name, attrs=[tuple(pq) for pq in quad], mirrored=flip[0] < 0)

    def map(self, corner):
        """For every texel: whether the fin is there, its place between the first ray (0) and the last (1), its place along
        the rays, and its distance from the next ray in percent of the fish."""
        inside = np.zeros((HEIGHT, WIDTH), bool)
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
        return inside, position, along, off

    def spots(self, spacing, start=1.4):
        """Middles of the dark spots: a row in every membrane, none closer to another than most of the spacing."""
        found = []
        for i in range(self.count - 1):
            line = (self.rays[i] + self.rays[i + 1]) / 2
            way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
            for at in np.arange(start + (i % 2) * spacing / 2, way[-1] - 0.3, spacing):
                spot = np.array([np.interp(at, way, line[:, c]) for c in (0, 1)])
                if all(np.hypot(*(spot - other[:2])) > 0.80 * spacing for other in found):
                    found.append((*spot, at / way[-1]))
        return np.array(found)


def fins():
    """The fins in their own planes: (d, y) for those on the midline, (distance from the root line, d) for the paired ones."""
    t = lambda d: float(top(d)) - 0.1
    return {
        # One spine and seven soft rays: a high sail, its hind edge rounded, the last ray lying along the back.
        "dorsal_1": Sheet([(28.2, t(28.2)), (34.0, t(34)), (41.0, t(41)), (48.0, t(48))],
                          [(29.0, 31.5), (34.0, 29.0), (40.0, 24.5), (46.0, 18.5), (51.5, 12.6)],
                          [(34.9, 37.9), (40.8, 36.9), (46.8, 32.0), (51.2, 27.2), (54.4, 22.6), (56.2, 18.6), (56.9, 15.2), (56.4, 12.6)],
                          8, [0, 1, 3, 5, 7], [0, 3, 6, 8]),
        # The adipose fin: a small slanting spine with a sail of skin behind it.
        "dorsal_2": Sheet([(57.6, t(57.6)), (61.6, t(61.6))], [(60.0, 12.6), (61.8, 11.0)], [(63.6, 13.7), (62.5, 12.2), (62.0, 10.9)], 4, [0, 3], [0, 4, 8], embed=0.8),
        "anal": Sheet([(51.0, 2.7), (54.0, 3.0)], [(53.6, 1.2), (56.0, 2.3)], [(57.6, 0.5), (58.9, 1.0), (59.0, 2.0), (58.0, 3.1)], 5, [0, 2, 4], [0, 8]),
        # Slanting and hollow: the lower lobe is the longer one and trails along the ground.
        "caudal": Sheet([(69.6, 10.3), (71.4, AXIS), (71.6, 4.7)], [(81.0, 13.6), (79.0, 10.4), (78.0, 7.4), (80.0, 4.9), (84.0, 2.6)],
                        [(95.6, 19.2), (91.6, 16.2), (88.0, 13.0), (85.6, 10.3), (84.6, 7.9), (85.2, 5.8), (88.0, 3.7), (93.0, 1.8), (99.64, 0.55)],
                        15, [0, 2, 5, 7, 9, 12, 14], [0, 4, 8]),
        # The thick spine leads, the soft rays end in a rounded edge behind it.
        "pectoral": Sheet([(0.0, 16.6), (0.2, 19.0), (0.0, 21.6)], [(7.8, 19.4), (4.6, 24.5), (0.7, 25.4)],
                          [(14.4, 29.2), (13.4, 31.6), (11.0, 33.2), (8.2, 33.6), (5.4, 32.4), (3.0, 30.0), (1.4, 27.2)], 8, [0, 1, 4, 7], [0, 4, 8]),
        "pelvic": Sheet([(0.0, 32.2), (0.0, 34.2), (0.0, 36.0)], [(4.6, 34.4), (3.0, 38.2), (0.6, 39.4)],
                        [(8.8, 40.6), (8.2, 43.0), (6.4, 44.4), (4.2, 44.2), (1.8, 42.4)], 6, [0, 2, 5], [0, 4, 8]),
    }


def midline(d, y):
    return 0.0, y, z(d)


def on_pectoral(p, d):
    """The right pectoral props the fish up: from under the edge of the gill cover it slopes to the ground."""
    return 9.0 + p, float(np.interp(p, [-1.5, 0.0, 6.0, 14.4], [3.9, 3.5, 2.1, 0.35])) - 0.05 * np.clip(d - 20, -4, 10) * np.interp(p, [0, 8, 14], [1, 0.6, 0]), z(d)


def on_pelvic(p, d):
    return 6.6 + p, float(np.interp(p, [-1.5, 0.0, 8.8], [2.3, 2.1, 0.35])), z(d)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 8.0, 0))
    body = model.bone("body", "root", (0, 8.0, z(32)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 3.0, z(DISC["d"])))
    model.bone("dorsal_fin_1", "body", (0, float(top(28.2)), z(28.2)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(57.6)), z(57.6)))
    model.bone("anal_fin", "rear", (0, 2.8, z(51.5)))
    for name, origin in (("pectoral", np.array(on_pectoral(0, 18.0))), ("pelvic", np.array(on_pelvic(0, 33.5)))):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    loft.flat[0][0] += (-2.0, -5.0)    # unrolled, the forehead folds over itself; pull its corners apart
    loft.flat[0][1] += (0.0, -2.0)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    x, y = LAYOUT["gills"]
    dark = [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]
    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:
            mesh.add(points, dark, outward=(0, 0, 1), island="gills")
        else:
            height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
            # in the snout the inner point lies further back, so that its front looks forward
            skin(mesh, points, flat, attrs, side, (0.0, height, float(np.mean([p[2] for p in points])) + (5.0 if i < 1 else 0.0)))

    # A sleeve inside each joint, moving with the hind part, fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.5 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # The sucker: neck, rolled rim, hollow face and floor, as eight sides of an oval.
    angles = np.radians(np.arange(8) * 45 + 22.5)
    disc_middle = np.array(LAYOUT["disc"]) + np.array([DISC["across"], DISC["along"]]) * DISC_SHOWN[0] * DENSITY + 1

    def disc_point(level, a):
        share, height = DISC_LEVELS[level]
        shown = DISC_SHOWN[level]
        lift = 0.45 * max(0.0, -np.sin(a)) * (level > 0)  # the upper lip, in front, sits a little higher
        return ((share * DISC["across"] * np.cos(a), height + lift, z(DISC["d"] + share * DISC["along"] * np.sin(a))),
                disc_middle + shown * DENSITY * np.array([DISC["across"] * np.cos(a), DISC["along"] * np.sin(a)]), (shown * np.cos(a), shown * np.sin(a)))

    def disc_face(corners, outward):
        jaw.add([p for p, _, _ in corners], [uv for _, uv, _ in corners], outward=outward, island="disc", attrs=[a for _, _, a in corners])
    for j in range(8):
        a, b = angles[j], angles[(j + 1) % 8]
        out = np.array([np.cos(a) + np.cos(b), 0, np.sin(a) + np.sin(b)])
        for level in range(3):
            disc_face([disc_point(level, a), disc_point(level, b), disc_point(level + 1, b), disc_point(level + 1, a)], out + (0, -0.2, 0) if level < 1 else (0, -1, 0))
    for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
        disc_face([disc_point(3, angles[j]) for j in quad], (0, -1, 0))

    # A short whisker at each corner of the mouth.
    bx, by = LAYOUT["barbel"]
    line = np.array(BARBEL)
    share = np.array([0, 0.55, 1.0]) * (BARBEL_SIZE[0] - 2)
    for side in (1, -1):
        for i, j in ((0, 1), (1, 2)):
            ends = [(i, -1), (j, -1), (j, 1), (i, 1)]
            corners = [(line[n, 1] - s * 0.35 * line[n, 3], line[n, 2] + s * 0.25 * line[n, 3], z(line[n, 0] + s * 0.35 * line[n, 3])) for n, s in ends]
            jaw.add([np.array(p) * (side, 1, 1) for p in corners], [(bx + 1 + share[n], by + (1 if s < 0 else BARBEL_SIZE[1] - 1)) for n, s in ends],
                    outward=(0.3 * side, 1, 0), island="barbel", mirrored=True)

    # Eyes, high on the head, in a low bulge.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((EYE_RING, 2), (EYE_RING + 1, 2), (EYE_RING + 1, 3), (EYE_RING, 3))])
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

    turns = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.15) for a in turns]
    inner = [eye_point(EYE["radius"] * 0.90, a, 0.48) for a in turns]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for face in [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), midline, name, (-1, 0, 0))
    fin = parts["pectoral"]

    def spine(n, s, high):
        """A point of the pectoral spine: at step n of the first ray, a share s of its thickness behind the front edge."""
        pq = fin.net[0, n] + s * np.array([-0.45, 0.9]) * (1.5 if n else 1.7)
        return np.array(on_pectoral(*pq)) + (0, high * {0: 1.0, 4: 1.0, 8: 0.35}[n], 0), fin.pixel(pq, LAYOUT["pectoral"])
    for side, flip in (("right", (1, 1, 1)), ("left", (-1, 1, 1))):
        mesh = model.mesh(f"pectoral_{side}")
        fin.add_to(mesh, on_pectoral, "pectoral", (0, 1, 0), flip)
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), on_pelvic, "pelvic", (0, 1, 0), flip)
        for a, b in ((0, 4), (4, 8)):   # the thick spine is a ridge on the front edge
            for low, high in (((0.0, 0.0), (0.5, 1.0)), ((0.5, 1.0), (1.0, 0.0))):
                corners = [spine(a, *low), spine(b, *low), spine(b, *high), spine(a, *high)]
                mesh.add([p * flip for p, _ in corners], [uv for _, uv in corners], outward=(0, 1, 0), island="pectoral", mirrored=True)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(EYE["radius"] * 1.05, a, 0.9)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0085)
    parts["caudal"].add_to(model.far["caudal_fin"], midline, "caudal", (-1, 0, 0), columns=[0, 3, 7, 11, 14], stations=[0, 8])
    model.far["dorsal_fin_1"] = Mesh()
    parts["dorsal_1"].add_to(model.far["dorsal_fin_1"], midline, "dorsal_1", (-1, 0, 0), columns=[0, 2, 4, 7], stations=[0, 8])
    for side, flip in (("right", (1, 1, 1)), ("left", (-1, 1, 1))):
        for name, place, columns in (("pectoral", on_pectoral, [0, 3, 7]), ("pelvic", on_pelvic, [0, 2, 5])):
            far = model.far[f"{name}_{side}"] = Mesh()
            parts[name].add_to(far, place, name, (0, 1, 0), flip, columns=columns, stations=[0, 8])

    for mesh in [bone.mesh for bone in model.bones.values()] + list(model.far.values()):
        split_well(mesh.faces)
        for face in mesh.faces:
            face.points = [tuple(c * UNIT for c in p) for p in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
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
# Texture. The back gets the full light in the game and the flanks the least, so the flanks are painted lighter than they
# are to appear.

SKIN = [(103, 85, 67), (107, 88, 69), (123, 101, 78), (147, 120, 92), (170, 139, 106), (188, 153, 115), (206, 176, 132), (214, 192, 152), (212, 192, 156)]
DARK, SEAM = (48, 38, 32), (66, 52, 42)
RUST, SHEEN = (184, 124, 72), (214, 188, 144)
FIN, FIN_EDGE = (174, 145, 112), (188, 150, 108)
GILLS, LIPS, LIP_EDGE, GULLET, TOOTH = (62, 44, 36), (222, 196, 160), (196, 160, 120), (120, 72, 62), (206, 150, 92)
ROWS = (0, 2, 3, 4, 5, 6)   # the points of a ring between which the five rows of plates lie
PITCH = 2.35                # length of a plate


def arcs():
    """Way along the skin from the middle of the back to every point of every ring."""
    return np.array([np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))]) for ring in rings()])


def scatter():
    """Middles (d, s) and radii of the dark spots: small and crowded on the head, larger behind, never touching."""
    rng, found = np.random.default_rng(7), []
    for d, s, wobble in rng.random((16000, 3)) * (76, 34, 1):
        gap = np.interp(d, [0, 12, 20, 28, 45, 70], [1.15, 1.25, 1.60, 2.35, 2.75, 2.45])
        if s < gap / 2:     # either on the middle of the back or clear of its mirrored twin
            s = 0.0 if s < gap / 4 else gap / 2
        if not found or min((d - o[0]) ** 2 + (s - o[1]) ** 2 for o in found) > gap ** 2:
            found.append((d, s, gap * (0.27 + 0.05 * wobble)))
    return np.array(found)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    table = arcs()
    r0 = np.clip(np.floor(ring).astype(int), 0, len(table) - 2)
    at_point = lambda p: table[r0, p] * (1 - ring + r0) + table[r0 + 1, p] * (ring - r0)
    s = t * at_point(POINTS - 1)
    trunk = ring >= GILL_RING + 0.999
    under = step(5.75, 6.15, k)

    cloud = noise(d * 0.13, s * 0.17, 1) - 0.5
    colour = ramp(np.clip(k + 0.7 * cloud * step(0.4, 1.2, k) * (1 - under), 0, 7), [0.0, 0.8, 2.0, 3.0, 4.0, 5.0, 5.8, 6.2, 7.0], SKIN)
    colour = colour * (1 + 0.14 * (noise(d * 0.30, s * 0.33, 2) - 0.5) + 0.05 * (noise(d * 1.1, s * 1.2, 3) - 0.5))[..., None]
    # faint saddles across the back, as seen on living fish
    for middle in (45.0, 55.0, 65.5):
        colour = mix(colour, SEAM, 0.26 * step(3.4, 1.2, np.abs(d - middle + 2.0 * cloud)) * step(4.6, 3.4, k))

    # The armour: plates overlap like tiles; each has a rounded hind edge with a dark seam, and is lighter before it.
    for index, (a, b) in enumerate(zip(ROWS, ROWS[1:])):
        upper, lower = at_point(a), at_point(b)
        f = np.clip((s - upper) / np.maximum(lower - upper, 1e-6), 0, 1)
        row = trunk & (k >= a) & (k < b)
        lap = (d - 22 + 0.5 * PITCH * (index % 2) - 0.62 * (1 - (2 * f - 1) ** 2) - 0.35 * f) / PITCH
        lap -= np.floor(lap)
        fade = step(21.5, 25, d) * (0.65 if index == 4 else 1.0)
        colour *= (1 + row * fade * np.interp(lap, [0, 0.12, 0.45, 0.75, 1], [-0.05, 0.01, 0.02, 0.05, 0.07]))[..., None]
        colour = mix(colour, SEAM, 0.42 * row * fade * (lap * PITCH < 0.24))
        # the keel in which the plates of a row meet the next: a lit crest above a narrow shadow
        if b < 6:
            colour = mix(colour, SHEEN, 0.30 * fade * row * (lower - s < 0.34) * (lap > 0.15))
        if a > 0:
            colour *= (1 - 0.12 * fade * row * (s - upper < 0.34))[..., None]
    colour = mix(colour, RUST, 0.20 * trunk * step(4.85, 5.05, k) * step(6.0, 5.8, k) * step(46, 34, d))   # the warmer band below the lateral keel

    # The bony helmet: sutures behind the crown, muzzle and the edge of the gill cover.
    head = ring < GILL_RING + 0.001
    for points in ([(13.2, 0.0), (14.2, 2.6), (17.0, 4.2), (20.0, 5.0)], [(14.8, 6.8), (16.2, 9.0), (18.6, 10.4)], [(20.9, 0.0), (22.6, 2.2), (22.4, 5.2)], [(23.6, 0.0), (25.0, 2.8), (24.4, 6.2)]):
        away = paintkit.polyline_distance(d, np.where(k < 4.5, s, 99.0), points)[0]
        colour = mix(colour, SEAM, 0.34 * (away < 0.20))
        colour = mix(colour, SHEEN, 0.12 * (away >= 0.20) * (away < 0.45))
    edge = GILL_RING - ring
    side = step(1.6, 2.2, k) * step(6.4, 5.9, k)
    colour = mix(colour, SHEEN, 0.34 * step(0.10, 0.04, edge) * head * side)
    colour *= (1 - 0.13 * step(0.42, 0.34, edge) * step(0.26, 0.34, edge) * head * step(3.0, 3.3, k) * step(6.2, 5.8, k))[..., None]
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * step(0.35, 0.05, behind) * (behind >= -0.001) * side)[..., None]
    # rim of the snout: a warm, naked edge over the lips
    rim = step(1.2, 0.2, np.abs(k - 5.75)) * step(3.0, 1.8, ring)
    colour = mix(colour, (196, 148, 96), 0.65 * rim)

    # Spots, crisp and round, fading towards the belly.
    ys, xs = np.nonzero(mask)
    spots, best = scatter(), np.full(mask.shape, -9.0)
    away = spots[:, 2][None] - np.hypot(d[ys, xs][:, None] - spots[:, 0][None], s[ys, xs][:, None] - spots[:, 1][None])
    best[ys, xs] = away.max(axis=1)
    strength = np.interp(d, [0, 3, 14, 26, 74], [0.30, 0.42, 0.56, 0.78, 0.80]) * step(6.35, 5.9, k) * (1 - 0.7 * rim) * step(0.3, 1.3, ring)     # none on the blunt snout, where they would smear
    strength = strength + 0.16 * under * step(0.4, 0.6, noise(d * 0.2, s * 0.2, 9))
    colour = mix(colour, DARK, strength * step(-0.10, 0.10, best))

    # Form, the same on both sides; it eases the steps between the facets.
    colour *= np.interp(k, [0, 1, 1.95, 2.05, 2.95, 3.05, 3.95, 4.05, 5, 6, 7], [0.96, 1.0, 1.02, 1.0, 1.04, 1.0, 1.04, 1.01, 1.05, 1.0, 1.0])[..., None]
    colour *= (1 - 0.30 * step(0.9, 0.2, s) * ((d > 28) & (d < 49)))[..., None]   # the groove of the dorsal fin

    # nostrils and the socket of the eye
    for ahead, wide in ((-0.55, 0.42), (0.55, 0.52)):
        pit = np.where(k < 3.2, np.hypot(d - NOSTRIL[0] - ahead, x - NOSTRIL[1]), 9.0)
        colour = mix(colour, SHEEN, 0.35 * (pit < wide + 0.40))
        colour = mix(colour, DARK, 0.85 * (pit < wide))
    socket = np.where((k > 1) & (k < 4), np.hypot(d - EYE["d"], x - EYE["x"]), 9.0) / EYE["radius"]
    colour = mix(colour, SHEEN, 0.16 * step(1.75, 1.45, socket))
    # from afar the sucker is not modelled: it shows on the skin under it
    sucker = np.hypot((d - DISC["d"]) / DISC["along"], x / DISC["across"])
    colour = mix(colour, LIP_EDGE, 0.8 * under * (sucker < 1))
    return mix(colour, GULLET, 0.8 * under * (np.hypot((d - 7.4) / 1.2, x / 2.2) < 1))


def paint_disc(attrs):
    """Pale fleshy lips set with papillae, the small mouth in the middle, a row of fine teeth in each jaw."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    px, py = a * DISC["across"], b * DISC["along"]
    colour = ramp(radius, [0.0, 0.40, 0.55, 0.84, 0.95, 1.05, 1.3], [(188, 146, 118), (198, 158, 126), LIPS, LIPS, (228, 206, 170), LIP_EDGE, (164, 128, 92)])
    # papillae: a net of small bumps
    u, v = px / 0.95 + 0.5 * (np.floor(py / 0.85) % 2), py / 0.85
    bump = np.hypot(u - np.floor(u) - 0.5, v - np.floor(v) - 0.5)
    colour *= (1 - 0.055 * (bump > 0.40) * step(0.42, 0.55, radius) * step(1.0, 0.9, radius))[..., None]
    colour = np.where((np.hypot(px / 1.9, (py + 0.15) / 0.75) < 1)[..., None], GULLET, colour)
    for side in (-1, 1):  # each jaw has two halves that meet at an angle
        line = np.abs(py + 0.15 - side * (0.95 - 0.16 * np.abs(px)))
        colour = np.where(((line < 0.20) & (np.abs(px) > 0.15) & (np.abs(px) < 1.75))[..., None], TOOTH, colour)
    return colour


def paint_eye(attrs):
    """A small eye: dark pupil, dull golden ring, pale edge of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.broadcast_to(np.asarray((150, 126, 92), float), (*a.shape, 3)).copy()
    colour = mix(colour, (182, 158, 120), step(1.25, 1.0, radius))
    colour = np.where((radius < 0.90)[..., None], (70, 54, 42), colour)
    colour = np.where((radius < 0.78)[..., None], (156, 126, 82), colour)
    colour = np.where((np.hypot(a * 0.95, b * 1.05) < 0.50)[..., None], (14, 13, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.12)[..., None], (226, 224, 214), colour)


def paint_fin(name, fin):
    """Tawny membranes with rows of round dark spots between light rays, the first ray a thick rough spine."""
    inside, position, along, off = fin.map(LAYOUT[name])
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    p = (xs + 0.5 - LAYOUT[name][0]) / DENSITY + fin.low[0]
    q = fin.high[1] - (ys + 0.5 - LAYOUT[name][1]) / DENSITY
    lobe = 1 - np.abs(2 * position - 1) if name == "caudal" else position   # 0 at the edge that leads
    if name == "dorsal_2":
        return ramp(position, [0.0, 0.30, 0.36, 1.0], [(240, 188, 122), (214, 150, 92), (178, 142, 104), (196, 158, 116)]), inside
    colour = ramp(np.clip(along + 0.25 * (noise(p * 0.4, q * 0.4, 20) - 0.5), 0, 1), [0, 0.3, 0.75, 1], [(150, 124, 96), FIN, (186, 157, 122), FIN_EDGE])
    if name in ("dorsal_1", "caudal", "anal"):     # they stand upright and get little light
        colour = colour * 1.24
    colour = mix(colour, (242, 190, 126), 0.80 * (off < 0.24) * step(0.02, 0.10, along))
    size = {"dorsal_1": 0.86, "caudal": 0.70, "pectoral": 0.60, "pelvic": 0.60, "anal": 0.45}[name]
    spacing = {"dorsal_1": 2.45, "caudal": 2.35, "pectoral": 2.1, "pelvic": 2.1, "anal": 1.7}[name]
    dark = np.zeros((HEIGHT, WIDTH))
    for sp, sq, share in fin.spots(spacing):
        shape = size * (1.0 - 0.38 * share)
        dark = np.maximum(dark, step(0.10, -0.10, np.hypot(p - sp, q - sq) - shape) * np.interp(share, [0, 0.55, 1], [0.86, 0.72, 0.34]))
    if name == "caudal":    # the lower lobe is smoky, as on most of the photographs
        colour = mix(colour, DARK, 0.42 * step(0.55, 0.85, position) * step(0.02, 0.12, lobe) * step(0.0, 0.35, along))
    colour = mix(colour, DARK, dark * step(0.0, 0.05, lobe))
    wide = {"dorsal_1": 0.55, "anal": 0.35, "caudal": 0.62, "pectoral": 1.40, "pelvic": 0.80}[name]
    leading = [fin.rays[0], fin.rays[-1]] if name == "caudal" else [fin.rays[0]]
    away = np.min([paintkit.polyline_distance(p, q, line)[0] for line in leading], axis=0)
    thick = mix(np.broadcast_to(np.asarray((186, 138, 88), float) * (1.2 if name in ("dorsal_1", "caudal") else 1.0), colour.shape), RUST, step(0.45, 1.0, along))
    thick = mix(thick, SEAM, 0.45 * (noise(p * 1.6, q * 1.6, 31) > 0.62) * step(1.0, 0.7, along))
    colour = np.where((away < wide)[..., None], thick, colour)
    if name in ("pectoral", "pelvic"):  # they lie flat, where the light is much stronger than on the flank
        colour = colour * 0.80
    across = position * (fin.count - 1) % 1
    limit = 1 - (0.05 if name == "dorsal_1" else 0.035) * np.sin(np.pi * across) ** 0.7
    return colour, inside & (along <= limit)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("disc", lambda mask, attrs: paint_disc(attrs)), ("eye", lambda mask, attrs: paint_eye(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = GILLS, True
    px, py = LAYOUT["barbel"]
    strip = ramp(np.linspace(0, 1, BARBEL_SIZE[0]), [0, 0.4, 1], [(196, 160, 118), (214, 184, 144), (232, 212, 180)])
    colour[py:py + BARBEL_SIZE[1], px:px + BARBEL_SIZE[0]], alpha[py:py + BARBEL_SIZE[1], px:px + BARBEL_SIZE[0]] = strip, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, fin in parts.items():
        shown, there = paint_fin(name, fin)
        used = paintkit.grow(paintkit.coverage([face for face in faces if face.island == name], WIDTH, HEIGHT) > 0, 1)
        colour[used], alpha[used] = shown[used], there[used]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def lower(clip, height, extra=lambda phase: 0.0):
    """Lays the dorsal fin down to a share of its height. The back slopes away under the fin, so it turns back as much as
    the flattening would lift its hind end off the back."""
    drop, reach = float(top(28.2) - top(48.0)), 48.0 - 28.2
    angle = np.degrees(np.arctan(drop / reach) - np.arctan(height * drop / reach))
    clip.hold("dorsal_fin_1", "scale", (1, height, 1))
    clip.rotate("dorsal_fin_1", lambda phase: (-angle, 0, extra(phase)))


def animations():
    sine, clips = animkit.sine, {}

    # Holding on to the ground, propped on its paired fins: only the sucker and the gills pump, twice in a loop.
    idle = animkit.Clip(3.0, 36)
    pump = lambda phase, lag=0.0: 0.5 + 0.5 * sine(phase, 2, lag)
    idle.track("jaw", "scale", lambda phase: (1 + 0.05 * pump(phase), 1 - 0.10 * pump(phase), 1 + 0.06 * pump(phase)))
    idle.track("body", "scale", lambda phase: (1 + 0.012 * pump(phase, 90), 1, 1))
    lower(idle, 0.58, lambda phase: 1.2 * sine(phase, 1, 60))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * 1.0 * sine(phase, 1, l), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 2.0 * sine(phase, 1, 120), 0))
    clips["idle"] = idle

    # Swimming just over the ground: the armoured front stays stiff, stalk and tail do the work.
    swim = animkit.Clip(0.625, 20)
    animkit.yaw_wave(swim, [("body", -2.5, 0), ("rear", 8.0, 45), ("tail", 13.0, 95), ("caudal_fin", 17.0, 150)])
    lower(swim, 0.72, lambda phase: 1.5 * sine(phase, 1, 90))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 10, s * (6 + 2.5 * sine(phase, 1, 40 + 25 * s))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 12, s * (4 + 1.5 * sine(phase, 1, 90))))
    swim.track("root", "position", lambda phase: (0, UNIT * (2.7 + 0.2 * sine(phase, 1, 30)), 0))
    clips["swim"] = swim

    # Fleeing: five hard beats a second, dorsal fin down, paired fins laid back along the body.
    dart = animkit.Clip(0.2, 12)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 12.0, 50), ("tail", 17.0, 105), ("caudal_fin", 20.0, 165)])
    lower(dart, 0.24)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 40, sign * 5))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 32, sign * 4))
    dart.hold("root", "position", (0, UNIT * 2.7, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: bursts in which the tail lifts and slaps back, then a pause with a twitch.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, UNIT * (3.6 + 4.2 * max(0.0, -curl(phase))), 0))
    for bone, degrees in (("body", 5), ("rear", -14), ("tail", -18), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.track("jaw", "scale", lambda phase: (1 + 0.05 * sine(phase, 2), 1 + 0.10 * sine(phase, 2, 180), 1))
    # what lies under the fish is pressed flat against it, what lies above hangs
    flop.hold("pectoral_left", "scale", (0.08, 1, 1))
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 30 - 12 * max(0.0, curl(phase)), 0))
    flop.rotate("pelvic_right", lambda phase: (0, 24 - 8 * max(0.0, curl(phase)), 0))
    lower(flop, 0.45)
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
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
