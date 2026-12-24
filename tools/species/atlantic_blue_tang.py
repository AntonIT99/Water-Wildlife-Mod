"""Atlantic blue tang (Acanthurus coeruleus): model, texture and animations.

    python tools/species/atlantic_blue_tang.py            writes the asset files
    python tools/species/atlantic_blue_tang.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the snout to
the tips of the tail lobes. Lengths below are `d`, units behind the tip of the snout; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured from photographs of a spread
specimen and of living fish exactly from the side: the body without fins is 43 % of the total length deep,
which makes it the deepest of the Atlantic surgeonfishes, the scales end at 78 %, the eye sits at 15 % and
high up, the spine of the tail lies between 68 and 74 %. Fin rays: dorsal IX, 27; anal III, 25.
One model carries two textures: the blue adult and the yellow young with a blue ring round the eye.
"""
import argparse
from types import SimpleNamespace

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_blue_tang"
WIDTH, HEIGHT = 512, 256
DENSITY = 92        # texels per unit: a dark line of the flank and its pale neighbour together are seven texels
SAIL_DENSITY = 84   # dorsal and anal fin
EYE_DENSITY = 150
FAR_SHARE = 4       # the skin seen from afar is a picture of its own, this many times smaller
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.910, 0.780, 0.052),
    (0.04, 0.960, 0.742, 0.082),
    (0.08, 1.020, 0.712, 0.102),
    (0.14, 1.160, 0.680, 0.126),
    (0.20, 1.285, 0.656, 0.145),
    (0.25, 1.375, 0.625, 0.158),
    (0.30, 1.455, 0.592, 0.170),
    (0.40, 1.588, 0.524, 0.190),
    (0.50, 1.690, 0.456, 0.206),
    (0.58, 1.757, 0.408, 0.216),
    (0.70, 1.830, 0.346, 0.225),
    (0.80, 1.874, 0.302, 0.231),
    (1.00, 1.920, 0.238, 0.237),
    (1.20, 1.930, 0.208, 0.238),
    (1.40, 1.918, 0.200, 0.235),
    (1.60, 1.880, 0.208, 0.228),
    (1.80, 1.822, 0.232, 0.217),
    (2.00, 1.744, 0.276, 0.201),
    (2.20, 1.634, 0.350, 0.179),
    (2.40, 1.494, 0.456, 0.152),
    (2.60, 1.318, 0.592, 0.120),
    (2.74, 1.182, 0.700, 0.096),
    (2.90, 1.098, 0.746, 0.062),
    (3.05, 1.094, 0.746, 0.022),
    (3.22, 1.094, 0.746, 0.022),
])
MOUTH_CORNER = 0.14
JOINTS = (2.05, 2.68, 3.05)       # body | rear | tail | caudal fin
AXIS = 0.920                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# widest point lies a little above half height.
BODY_SHAPE = [(0.30, 0.026), (0.61, 0.105), (0.87, 0.245), (1.00, 0.45), (0.85, 0.70), (0.48, 0.925)]
REAR_SHAPE = [(0.33, 0.035), (0.66, 0.125), (0.90, 0.27), (1.00, 0.47), (0.86, 0.69), (0.50, 0.92)]
TAIL_SHAPE = [(0.40, 0.07), (0.80, 0.14), (0.90, 0.32), (1.00, 0.50), (0.84, 0.80), (0.42, 0.90)]
END_SHAPE = [(0.50, 0.015), (1.00, 0.03), (1.00, 0.265), (1.00, 0.50), (1.00, 0.97), (0.50, 0.985)]    # flat sides, lit as the fin behind them
POINTS = 8      # of a half ring
SLENDER = (0, 2, 4, 5, 7)   # the points that count on the tail stalk; the others lie on the lines between them
WIDEST = 4      # index of the widest point: the texture is anchored there


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth low on the blunt snout, sloping down."""
    return 0.818 - d * (0.818 - 0.748) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.08], [0.030, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.36, 0.02), (0.68, 0.075), (0.88, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # Between the points 3 and 4 the head has one flat face from in front of the eye to behind it, on
    # which the eye sits. Below it the rings sweep forward, as the gill cover of a surgeonfish does.
    brow = section([0.250, 0.250, 0.252, 0.260, 0.265, 0.245, 0.225, 0.215], [(0.33, 0.018), (0.62, 0.055), (0.82, 0.125), (1.0, 0.50), (0.88, 0.75), (0.50, 0.94)])
    face = section([0.40, 0.40, 0.40, 0.41, 0.43, 0.38, 0.33, 0.31], [(0.32, 0.016), (0.60, 0.045), (0.81, 0.092), (1.0, 0.44), (0.90, 0.72), (0.52, 0.93)])
    cheek = section([0.58, 0.58, 0.61, 0.70, 0.76, 0.48, 0.41, 0.39], [(0.32, 0.022), (0.62, 0.070), (0.84, 0.150), (1.0, 0.43), (0.91, 0.71), (0.52, 0.93)])
    edge, shape = np.array([0.80, 0.80, 0.82, 0.89, 0.905, 0.690, 0.590, 0.57]), [(0.30, 0.024), (0.61, 0.088), (0.86, 0.200), (1.0, 0.45), (0.88, 0.70), (0.49, 0.925)]
    gill = section(edge, shape)
    crease = section(edge + (0.18, 0.18, 0.17, 0.100, 0.035, 0.035, 0.04, 0.05), shape) * np.array([1, 1, 1, 1, 0.94, 0.92, 0.96, 1])[:, None] ** (1, 0, 0)     # the skin behind the cover lies deeper
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], END_SHAPE) * (0.35, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += 0.10 - 0.02 * ((fork[:, 1] - AXIS) / 0.164) ** 2      # a round edge, not a block
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.045, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.948, z(0.014)), (0.042, 0.941, z(0.018)), (0.068, 0.922, z(0.028)), (0.084, mouth(0.045) + 0.058, z(0.046))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        corner,
        brow,
        face,
        cheek,
        gill,
        crease,
        section([1.16, 1.16, 1.16, 1.16, 1.14, 1.04, 0.97, 0.93], BODY_SHAPE),
        section([1.42, 1.42, 1.42, 1.42, 1.42, 1.39, 1.36, 1.34], BODY_SHAPE),
        section(1.74, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.37, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.87, TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        fork,
    ]


CORNER_RING, FACE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 6, 11, 13, 15
EYE = dict(d=0.605, y=1.428, radius=0.094)
SPINE = dict(d=2.72, end=2.97, y=0.932)     # the folded spine of the tail stalk
SOCKET = 1.30    # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (306, 2), "dorsal_2": (416, 2), "anal": (302, 122), "pectoral": (432, 122), "dorsal_1": (2, 194),
          "eye": (140, 212), "pelvic": (190, 212), "far": (306, 206), "jaw": (390, 208), "mouth": (424, 208)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SPINES, SOFT = 9, 27            # rays of the dorsal fin
SHARED = SPINES + 10            # both parts show the membrane behind this ray, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    count = SPINES + SOFT
    lengths = np.interp(np.arange(count), [0, 1, 3, 6, 9, 16, 24, 30, 33, 35], [0.08, 0.15, 0.26, 0.33, 0.360, 0.400, 0.440, 0.440, 0.370, 0.215])
    bases = np.concatenate([np.linspace(0.84, 1.42, SPINES), np.linspace(1.49, 2.82, SOFT)])
    return lean(bases, lengths, np.interp(np.arange(count), [0, 3, 9, 20, 30, 35], [38, 44, 48, 50, 50, 62]))


def anal_rays():
    count = 3 + 25
    lengths = np.interp(np.arange(count), [0, 1, 2, 5, 14, 21, 25, 27], [0.08, 0.14, 0.20, 0.270, 0.345, 0.400, 0.350, 0.205])
    bases = np.concatenate([[1.56, 1.61, 1.66], np.linspace(1.71, 2.83, 25)])
    return lean(bases, lengths, np.interp(np.arange(count), [0, 3, 20, 27], [48, 53, 58, 70]), down=True)


# The tail fin is clearly hollow behind. Outer edge: half height at each length. Trailing edge: length at each half height.
TAIL_OUTER = ([2.93, 3.05, 3.12, 3.25, 3.40, 3.55, 3.70, 3.85, 4.00], [0.162, 0.176, 0.210, 0.282, 0.362, 0.434, 0.496, 0.548, 0.588])
TAIL_INNER = ([0, 0.10, 0.18, 0.26, 0.34, 0.42, 0.49, 0.54, 0.575], [3.655, 3.660, 3.675, 3.705, 3.750, 3.815, 3.890, 3.955, 4.00])


class Crescent(Fin):
    """The tail fin, whose pointed corners no fan of straight rays would describe: quads that follow each lobe,
    with the outline cut out of them by the alpha of the texture."""

    HALF = [[(2.93, 0), (3.685, 0), (3.705, 0.235), (2.93, 0.100)],
            [(2.93, 0.100), (3.705, 0.235), (3.720, 0.530), (2.93, 0.195)],
            [(3.720, 0.530), (3.705, 0.235), (4.00, 0.550), (4.00, 0.620)]]

    def __init__(self):
        self.parts = [[(d, AXIS + sign * h) for d, h in quad] for sign in (1, -1) for quad in self.HALF]
        every = np.concatenate(self.parts)
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def quads(self):
        return self.parts


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 16):  # a pointed wing to row with: the upper rays are by far the longest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.24, 0.31, 0.40, 0.51, 0.64, 0.74, 0.76])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-58, -14, 20]))
        base = np.array([0.012 * t, 0.080 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.58, 0.022), (0.55, -0.010), (0.49, -0.045), (0.41, -0.070), (0.33, -0.085), (0.25, -0.088)]    # broader than those of a sohal
    pelvic = [((p, q), tip) for p, q, tip in zip(np.linspace(0.0, 0.14, 6), np.linspace(0.034, -0.034, 6), pelvic_tips)]    # an oblique root
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, 11, SHARED + 1]),
        "dorsal_2": Fin(second, [0, 7, 13, len(second) - 1]),
        "anal": Fin(anal, [0, 3, 10, 19, 25, 27]),
        "caudal": Crescent(),
        "pectoral": Fin(pectoral, [0, 3, 8, 15], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.214, 0.795, z(0.955)])
PECTORAL_ALONG = unit([0.42, 0.02, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.25]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.066, 0.275, z(1.09)])
PELVIC_ALONG = unit([0.10, -0.24, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.90, 0]), PELVIC_ALONG))


def on_grid(name, fin, density):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * density) % 1, y + 1 - (fin.high[1] * density) % 1])


LAP = 0.075     # so far the skin of a front part reaches over the hind one at a joint


def tucked(point):
    """A point of the hind part's first ring, moved in a hair under the skin that laps over it."""
    x, y, along = point
    middle = float(top(along + LENGTH / 2) + bot(along + LENGTH / 2)) / 2
    return np.array([x * 0.965, middle + (y - middle) * 0.990, along])


def strips(loft, segments, points):
    """As `Loft.quads`, but with faces that span from one of the given points of a ring to the next."""
    for i in segments:
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (i + 1, k), (i + 1, m), (i, m)]
            for side in (1, -1):
                yield (i, k, side, [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners],
                       [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.05, 0))
    body = model.bone("body", "root", (0, 1.05, z(1.4)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.728, z(0.145)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.84)), z(0.84)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(JOINTS[0])), z(JOINTS[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.06)) / 2, z(d)

    for i, k, side, points, flat, attrs in (*strips(loft, [0], (0, 1, 2, 3, WIDEST, POINTS - 1)), *loft.quads(range(1, FIRST_TAIL)), *strips(loft, range(FIRST_TAIL, FIRST_CAUDAL), SLENDER), *strips(loft, [FIRST_CAUDAL], (0, 2, 4, 5, POINTS - 1))):
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i in (FIRST_REAR, FIRST_TAIL):
            points = [tucked(p) if a[4] == i else p for p, a in zip(points, attrs)]
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.05, z(0.12)), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Behind these joints the front part laps a little over the hind one, which begins a hair deeper: a bend then opens
    # no gap, and what comes out from under the edge is the same painted skin.
    for index, mesh, points in ((FIRST_REAR, body, range(POINTS)), (FIRST_TAIL, rear, SLENDER)):
        share = LAP / (loft.rings[index + 1][0, 2] - loft.rings[index][0, 2])
        lap = Loft([loft.rings[index], loft.rings[index] * (1 - share) + loft.rings[index + 1] * share], DENSITY, anchor=WIDEST)
        lap.flat = [loft.flat[index], loft.flat[index] * (1 - share) + loft.flat[index + 1] * share]
        for _, k, side, corners, flat, attrs in strips(lap, [0], points):
            skin(mesh, corners, flat, attrs, side, axis(corners), borrowed=True)

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # The last joint is too thin for that. A sleeve inside it, moving with the fin, fills the gap instead.
    for index, mesh, points, narrow, deep in ((FIRST_CAUDAL, caudal, (2, 4, 5), 0.70, 0.09),):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (narrow, 0.90, 1) + centre - (0, 0, deep), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] - (deep * DENSITY, 0), loft.flat[index]]     # so that no edge of the pattern jumps at the joint
        for _, k, side, points, flat, attrs in strips(sleeve, [0], points):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The blunt end of the stalk, a hair wide, is closed: seen from behind it would let the eye into the body.
    ring, flat, girth = loft.rings[-1], loft.flat[-1], loft.girth[-1]
    for end in ([(2, 1), (4, 1), (4, -1), (2, -1)], [(4, 1), (5, 1), (5, -1), (4, -1)]):
        caudal.add([ring[j] * (side, 1, 1) for j, side in end], [flat[j] + corner - (1, 0) for j, _ in end], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.018):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.008, 0.96, tongue=0.002), jaw_ring(0.055), jaw_ring(0.152, 1.015) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.735, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        density = DENSITY if name == "caudal" else SAIL_DENSITY
        parts[name].add_to(model.mesh(bone), density=density, corner=on_grid(name, parts[name], density), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        outward = (1, 0.2, 0) if name == "pectoral" else (0.3, -1, 0)     # the pelvic fins are lit as the belly they lie on
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    add_spines(tail, corner)
    # From afar the lines are finer than the pixels of the screen and would flicker, so that skin shows a
    # smaller picture in which they have run together (`paint` makes it from the large one).
    small = Loft(loft.rings, DENSITY, anchor=WIDEST)
    small.flat = [(flat + corner - LAYOUT["skin"]) / FAR_SHARE for flat in loft.flat]
    # It does without some rings of the head, the flank and the stalk, which nobody misses from there.
    kept = [i for i in range(len(loft.rings)) if i not in (3, FACE_RING + 1, 7, 8, 10, FIRST_TAIL + 1)]
    small.rings, small.flat = [small.rings[i] for i in kept], [small.flat[i] for i in kept]
    rear_at, tail_at, caudal_at = (kept.index(i) for i in (FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL))
    model.add_far(small, np.array(LAYOUT["far"]), {"body": (0, rear_at), "rear": (rear_at, tail_at), "tail": (tail_at, caudal_at), "caudal_fin": (caudal_at, len(kept) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.016)
    return model, parts


def add_spines(tail, corner):
    """The folded scalpel on each side of the tail stalk: a low ridge, hinged behind, with its point forward.
    It shows the pale yellow sheath that is painted on the skin below it."""
    at, wide = SPINE["y"], lambda d: float(half_width(d))
    tip, upper, ridge, lower = [(x, y, z(d)) for x, y, d in ((wide(2.75) - 0.004, at - 0.006, 2.75), (wide(2.94) - 0.006, at + 0.025, 2.94),
                                                             (wide(2.93) + 0.016, at, 2.93), (wide(2.94) - 0.006, at - 0.025, 2.94))]
    place = lambda p: (corner[0] + p[2] * DENSITY, corner[1] - p[1] * DENSITY)
    for side in (1, -1):
        for face, outward in (((tip, upper, ridge), (side, 0.5, 0)), ((tip, ridge, lower), (side, -0.5, 0)), ((upper, ridge, lower), (0, 0, 1))):
            tail.add([np.multiply(p, (side, 1, 1)) for p in face], [place(p) for p in face], outward=outward, island="skin", mirrored=True)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the head and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((FACE_RING, 3), (FACE_RING + 1, 3), (FACE_RING + 1, 4), (FACE_RING, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -0.006), circle(0.86, 0.024)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.1, 0.02)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game gives a flank at most two thirds of its light, so the colours here are brighter than on a photograph.

ADULT = SimpleNamespace(
    # from the back round to the belly; face and breast are a little greyer
    back=([0.0, 0.16, 0.34, 0.55, 0.80, 1.0], [(58, 114, 188), (78, 142, 210), (110, 180, 246), (116, 188, 251), (122, 200, 255), (128, 208, 255)]),
    face=([0.0, 0.18, 0.42, 0.70, 1.0], [(74, 118, 186), (102, 152, 214), (126, 182, 240), (134, 196, 250), (136, 206, 255)]),
    cloud=(0.16, 0.10, 0.02), forehead=(122, 148, 222), stalk=(104, 170, 244),
    lines=1.0, line_dark=(62, 118, 196), line_pale=(188, 228, 255),
    root=(30, 82, 204), pit=(66, 106, 172), groove=(34, 66, 130), groove_share=0.75,
    sheath=[(255, 214, 84), (255, 240, 150), (255, 246, 176)], far_sheath=(255, 246, 176),
    crease=(38, 72, 126), fold_edge=(176, 204, 250), cover_edge=(184, 208, 250), nostril=(44, 56, 122), socket=(64, 102, 170),
    lip=(166, 204, 250), chin=[(146, 188, 246), (140, 184, 244), (144, 192, 250), (148, 200, 255)], cleft=(34, 48, 88),
    # eye: iris from below upwards, golden ring, pupil, then the ring round it all and the slope of the socket
    iris=[(62, 84, 160), (46, 58, 118), (30, 36, 80)], gold=(214, 158, 92), pupil=(8, 8, 18), pupil_to=0.50, gold_to=0.63, eye_ring=(70, 144, 228), ring_from=0.84, ring_to=1.03,
    rim=[(124, 176, 232), (102, 156, 222), (88, 140, 212), (78, 128, 202)],
    # dorsal and anal fin: pale and dark lines, rays, the bright margin and the dark line inside it
    fin=(78, 152, 255), fin_dark=(30, 82, 204), fin_stripes=(0.16, 0.70), fin_root=(70, 130, 220), fin_ray=(92, 140, 240), fin_ray_share=0.22,
    margin=(100, 172, 255), margin_width=0.034, inner=(22, 66, 184), inner_share=0.75,
    pelvic=[(104, 152, 236), (92, 170, 255), (110, 196, 255)], pelvic_ray=(48, 88, 206), pelvic_edge=(100, 172, 255), pelvic_edge_width=0.6,
    tail=(88, 164, 255), tail_ray=(36, 98, 222), tail_side=(56, 128, 246), tail_inner=(24, 72, 196), tail_edge=(100, 172, 255),
    pectoral=[(88, 140, 210), (108, 172, 246), (124, 194, 255), (140, 208, 255)], pectoral_ray=(184, 228, 255), pectoral_edge=(74, 126, 214),
)
# The young, up to about 8 cm: golden yellow, more orange on flank and head and clearer on the fins, with a light
# blue ring round the eye and a narrow blue margin on dorsal, anal and pelvic fins. The lines of the flank are only
# hinted at. Shadows are ochre. Both blue marks are a little wider than in life, or they would be lost from afar.
YOUNG = SimpleNamespace(
    back=([0.0, 0.16, 0.34, 0.55, 0.80, 1.0], [(246, 182, 24), (255, 192, 28), (255, 200, 36), (255, 205, 40), (255, 212, 48), (255, 220, 64)]),
    face=([0.0, 0.18, 0.42, 0.70, 1.0], [(248, 180, 26), (255, 188, 32), (255, 196, 40), (255, 206, 46), (255, 220, 64)]),
    cloud=(0.02, 0.14, 0.20), forehead=(255, 178, 36), stalk=(255, 206, 42),
    lines=0.38, line_dark=(232, 160, 28), line_pale=(255, 226, 84),
    root=(222, 162, 18), pit=(214, 140, 18), groove=(206, 138, 20), groove_share=0.55,
    sheath=[(255, 206, 60), (255, 222, 84), (255, 228, 98)], far_sheath=(255, 218, 72),
    crease=(184, 108, 14), fold_edge=(255, 222, 92), cover_edge=(255, 226, 100), nostril=(150, 88, 20), socket=(222, 148, 26),
    lip=(255, 178, 58), chin=[(255, 198, 46), (255, 202, 46), (255, 212, 54), (255, 220, 64)], cleft=(140, 72, 20),
    iris=[(255, 190, 70), (244, 170, 50), (220, 140, 40)], gold=(255, 186, 66), pupil=(8, 8, 14), pupil_to=0.42, gold_to=0.51, eye_ring=(72, 210, 255), ring_from=0.51, ring_to=1.17,
    rim=[(255, 204, 48), (246, 184, 36), (232, 164, 28), (222, 152, 24)],
    fin=(255, 228, 54), fin_dark=(248, 212, 42), fin_stripes=(0.42, 0.16), fin_root=(255, 208, 42), fin_ray=(216, 164, 22), fin_ray_share=0.34,
    margin=(60, 184, 255), margin_width=0.066, inner=(234, 196, 44), inner_share=0.40,
    pelvic=[(255, 216, 52), (255, 226, 56), (255, 234, 72)], pelvic_ray=(214, 172, 24), pelvic_edge=(60, 184, 255), pelvic_edge_width=0.35,
    tail=(255, 226, 52), tail_ray=(224, 174, 26), tail_side=(250, 212, 42), tail_inner=(246, 208, 42), tail_edge=(255, 232, 76),
    pectoral=[(246, 200, 32), (255, 212, 46), (255, 222, 58), (255, 228, 58)], pectoral_ray=(255, 240, 78), pectoral_edge=(232, 172, 24),
)

# Edge of the gill cover, from behind the eye round and forward under the cheek.
GILL_EDGE = [(0.845, 1.330), (0.890, 1.210), (0.905, 1.080), (0.880, 0.955), (0.805, 0.850), (0.690, 0.765), (0.550, 0.712), (0.400, 0.694), (0.250, 0.694)]
FOLD = [(0.740, 1.190), (0.690, 1.040), (0.615, 0.890), (0.515, 0.775)]      # hind edge of the cheek


def curve(points, steps=6):
    """A smooth line through the given points (Catmull-Rom)."""
    p = np.asarray(points, float)
    p = np.concatenate([p[:1], p, p[-1:]])
    t = (np.arange(steps) / steps)[:, None]
    line = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3) for a, b, c, e in zip(p, p[1:], p[2:], p[3:])]
    return np.concatenate([*line, p[-2:-1]])


def around(ring, t):
    """How far a place lies from the ridge of the back, and from the middle of the belly, measured round the body."""
    girth = [np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))) for p in rings()]
    whole = np.interp(ring, np.arange(len(girth)), girth)
    return t * whole, (1 - t) * whole


def smooth(edge0, edge1, x):
    t = step(edge0, edge1, x)
    return t * t * (3 - 2 * t)


def tail_colours(d, y, look):
    """Colour and rays of the tail fin, the same on the skin of the stalk and on the fin, so that no edge shows
    where the flesh ends. The rays fan out from the stalk."""
    fan = (y - AXIS) / np.interp(d, *TAIL_OUTER)
    colour = mix(np.broadcast_to(np.array(look.stalk, float), (*np.shape(d), 3)), look.tail, step(2.80, 3.20, d + 0.2 * np.abs(y - AXIS)))
    line = np.abs((fan * 9 + 0.5) % 1 - 0.5)                  # distance to the next ray, as a share of the gap
    colour = mix(colour, look.tail_ray, 0.55 * step(0.24, 0.10, line) * step(2.90, 3.14, d))
    return mix(colour, look.tail_side, 0.45 * step(0.55, 1.0, np.abs(fan)) * step(2.95, 3.2, d))


def paint_skin(mask, attrs, look):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    ridge, keel = around(ring, t)
    grain = paintkit.cell_random(xs // 2, ys // 2, 3)

    # Ground: deep on the back, clearer on the flank, paler towards the belly; face and breast have tones of their own.
    colour = ramp(t, *look.back)
    head = smooth(1.30, 0.55, d - 0.35 * (t - 0.4))
    colour = mix(colour, ramp(t, *look.face), 0.92 * head)
    # broad clouds of hue, so that no large face is one flat colour
    cloud = noise(d * 2.6 + 3, y * 2.8, 31) - 0.5
    colour = colour * (1 + np.stack([share * cloud for share in look.cloud], axis=-1))
    colour = mix(colour, look.forehead, 0.22 * smooth(0.35, 0.05, np.hypot(d - 0.30, (y - 1.18) * 0.7)))       # a hint of another hue on the forehead
    colour = mix(colour, look.stalk, 0.8 * step(2.55, 2.85, d))

    # The fine wavy lines. Their height is measured round the body, or they would smear where the back turns level.
    # The waves of neighbouring lines go together, as the rows of scales they follow do.
    skin = Loft(rings(), DENSITY, anchor=WIDEST)
    height = (LAYOUT["skin"][1] - skin.bounds()[0][1] - ys - 0.5) / DENSITY
    gap = np.interp(d, [0.8, 1.8, 2.5, 3.0], [0.076, 0.076, 0.070, 0.058])
    centre = np.interp(d, [0.8, 2.0, 2.8], [0.93, 0.93, 0.932])
    ripple = 0.13 * np.sin(2 * np.pi * (d / 0.190 + 0.55 * np.sin(y * 4.1) + 1.6 * noise(d * 2, y * 4, 5)))
    drift = 0.9 * (noise(d * 1.7 + y * 1.5, y * 3.0, 21) - 0.5) + 0.20 * (noise(d * 5, y * 7, 22) - 0.5)
    phase = (height - centre) / gap + ripple * (0.3 + 1.4 * noise(d * 4, y * 5, 8)) + drift
    wave = np.sin(2 * np.pi * phase)
    broken = 0.72 + 0.56 * noise(d * 7, height / gap * 0.9, 9)
    shown = smooth(0.98, 1.45, d) * smooth(0.10, 0.36, ridge) * smooth(0.12, 0.42, keel) * step(3.02, 2.86, d) * broken
    colour = mix(colour, look.line_dark, 0.32 * look.lines * shown * np.clip(wave * 1.3, 0, 1))
    colour = mix(colour, look.line_pale, 0.24 * look.lines * shown * np.clip(-wave * 1.3, 0, 1))

    # Fine dotted scales on shoulder and nape, where the lines have dissolved.
    dots = paintkit.cell_random(xs // 2 + (ys // 2) % 2, ys // 2, 12)
    colour *= (1 + 0.075 * (dots - 0.5) * (1 - shown))[..., None]

    # Form: the flank bulges, the skin sinks along the roots of the fins and behind the gill cover.
    colour *= (1 + 0.07 * smooth(0.75, 0.0, np.hypot((d - 1.45) * 0.75, y - 1.12)))[..., None]
    root = step(0.075, 0.010, ridge) * step(0.86, 1.10, d) + step(0.075, 0.010, keel) * step(1.56, 1.75, d)
    colour = mix(colour, look.root, 0.36 * np.clip(root, 0, 1) * step(2.90, 2.78, d))

    colour = paint_head(colour, d, y, ring, look)

    # Shadowed pit from which the pectoral fin springs.
    pit = np.hypot((d - 0.965) / 0.075, (y - 0.800) / 0.125)
    colour = mix(colour, look.pit, 0.55 * step(1.15, 0.6, pit))

    # The spine that gives surgeonfish their name, folded into its groove: a whitish yellow streak.
    along = (d - SPINE["d"]) / (SPINE["end"] - SPINE["d"])
    lens = 0.030 * np.sqrt(np.clip(4 * along * (1 - along), 0, 1))
    off = np.abs(y - SPINE["y"])
    groove = np.hypot((d - 2.85) / 0.175, off / 0.062)
    colour = mix(colour, look.groove, look.groove_share * step(1.05, 0.80, groove))
    sheath = ramp(along, [0.0, 0.35, 1.0], look.sheath)
    colour = np.where(((along > 0) & (along < 1) & (off < lens))[..., None], sheath, colour)

    # The scaled base of the tail fin.
    colour = mix(colour, tail_colours(d, y, look) * 0.96, step(2.84, 3.02, d))
    colour *= (1 - 0.40 * (ring > FIRST_CAUDAL) * (k < 1.98))[..., None]      # the narrow facet on top faces the light, the fin beside it does not
    colour *= (1 + 0.040 * (grain - 0.5))[..., None]
    return colour


def paint_head(colour, d, y, ring, look):
    """Cheek, gill cover, lips and nostrils."""
    line = curve(GILL_EDGE)
    low = curve(GILL_EDGE[2:])[::-1]
    here = d < np.interp(y, [0.69, 0.765, 0.850, 0.955, 1.080, 1.210, 1.330], [0.40, 0.690, 0.805, 0.880, 0.905, 0.890, 0.845])
    cover = here & (y > np.interp(d, low[:, 0], low[:, 1])) & (y < 1.36)
    edge, along = paintkit.polyline_distance(d, y, [tuple(p) for p in line])
    shown = step(0.0, 0.16, along) * step(1.0, 0.86, along)
    # the cover bulges and its border is pale; behind it lies a dark crease with a soft shadow
    cheek = np.hypot(d - 0.47, (y - 1.03) * 0.9)
    colour *= (1 + 0.09 * step(0.26, 0.04, cheek) * (d < 0.9))[..., None]
    fold, part = paintkit.polyline_distance(d, y, [tuple(p) for p in curve(FOLD)])
    colour = mix(colour, look.crease, 0.42 * step(0.017, 0.004, fold) * step(0.0, 0.2, part))
    colour = mix(colour, look.fold_edge, 0.28 * step(0.040, 0.016, fold) * step(0.012, 0.018, fold) * cover)
    colour = mix(colour, look.cover_edge, 0.42 * shown * cover * step(0.045, 0.030, edge))
    colour = mix(colour, look.crease, 0.62 * shown * ~cover * step(0.052, 0.010, edge) * (ring < GILL_RING + 1.6))
    # the nostril
    colour = mix(colour, look.nostril, 0.8 * (np.abs(d - 0.435) < 0.011) * (np.abs(y - 1.385) < 0.017))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, look.socket, 0.45 * step(1.62, 1.25, socket))

    cleft = mouth(d)
    height = np.interp(d, [0.045, 0.09, 0.145], [0.100, 0.066, 0.018])
    zone = (y > cleft - 0.012) & (d < 0.150)
    lip = zone & ((ring < 1) | (y < cleft + height))
    colour = mix(colour, look.lip, 0.88 * lip)
    colour = mix(colour, look.crease, 0.45 * (zone & ~lip & (y < cleft + height + 0.018)))
    return mix(colour, look.cleft, 0.85 * (d < 0.150) * (y > cleft - 0.020) * (y < cleft + 0.0100))


def paint_jaw(attrs, look):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.6, 2.4, 4.0], look.chin)
    lip = k < np.interp(d, [0.0, 0.03, 0.06, 0.15], [2.6, 2.3, 1.75, 1.20])
    colour = mix(colour, look.lip, 0.88 * lip)
    colour = mix(colour, look.crease, 0.40 * ~lip * (k < np.interp(d, [0.0, 0.06, 0.15], [2.9, 2.00, 1.42])))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, look.cleft, 0.55 * (k < 1.08))


def paint_eye(attrs, look):
    """The iris with a fine golden ring round the pupil and a blue ring round it all, dull on the adult, bright on the young."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.85], look.iris)
    colour = np.where(((radius > look.pupil_to) & (radius < look.gold_to))[..., None], look.gold, colour)
    colour = np.where((radius <= look.pupil_to)[..., None], look.pupil, colour)
    colour = np.where((radius > look.ring_from)[..., None], look.eye_ring, colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.5, 1.3], look.rim)
    colour = np.where((radius > look.ring_to)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.024), np.abs(b - 0.026)) < 0.0105)[..., None], (240, 246, 255), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_sail(m, rays, spines, seed, look):
    """Dorsal and anal fin: oblique lines, blue and dark in turn, that run from the root backwards and out,
    and a bright blue margin with a dark line inside it."""
    rays = np.asarray(rays, float)
    place, count = m.cell + m.across, np.arange(len(rays))
    length = np.interp(place, count, np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    root = np.interp(place, count, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rays[:, 0], axis=0), axis=1))]))
    out = m.along * length
    phase = (out - 0.40 * root) / 0.078 + 0.7 * (noise(root * 6, out * 9, seed) - 0.5)
    stripe = np.clip(0.5 + 0.95 * np.sin(2 * np.pi * phase), 0, 1)
    colour = mix(np.broadcast_to(np.array(look.fin_dark, float), (*m.cell.shape, 3)), look.fin, look.fin_stripes[0] + look.fin_stripes[1] * stripe)
    colour = mix(colour, look.fin_root, 0.75 * step(0.10, 0.0, out))              # passes into the skin of the body
    colour = rays_of(m, colour, look.fin_ray, 0.0062, look.fin_ray_share, branch=0.7, first=spines)
    limit = 1 - np.where(m.cell < spines - 1, 0.06, 0.02) * np.sin(np.pi * np.clip(m.across, 0, 1))
    margin = np.minimum((limit - m.along) * length, 9)
    colour = mix(colour, look.inner, look.inner_share * (margin < look.margin_width + 0.018))
    return np.where((margin < look.margin_width)[..., None], look.margin, colour), limit


def paint_dorsal(m, first, last, look):
    colour, limit = paint_sail(m, dorsal_rays(), SPINES, 7, look)
    return colour, (m.cell >= first) & (m.cell <= last) & (m.along <= limit)


def paint_anal(m, look):
    colour, limit = paint_sail(m, anal_rays(), 3, 11, look)
    return colour, m.inside & (m.along <= limit)


def paint_pelvic(m, look):
    """Darker rays and a light leading edge."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], look.pelvic)
    colour = rays_of(m, colour, look.pelvic_ray, 0.0075, 0.60, branch=2)
    colour = np.where(((m.cell == 0) & (m.across < look.pelvic_edge_width - 0.2 * m.along))[..., None], look.pelvic_edge, colour)
    return colour, m.inside & (m.along <= 1)


def paint_caudal(attrs, look):
    """Darker rays, which fan out from the stalk, and a bright margin along the hollow hind edge."""
    d, y = attrs[..., 0], attrs[..., 1]
    height = np.abs(y - AXIS)
    colour = tail_colours(d, y, look)
    outside, _ = paintkit.polyline_distance(d, height, list(zip(*TAIL_OUTER)))
    behind, _ = paintkit.polyline_distance(d, height, list(zip(TAIL_INNER[1], TAIL_INNER[0])))
    colour = mix(colour, look.tail_inner, 0.60 * np.maximum((outside < 0.040) * step(3.12, 3.45, d), behind < 0.060))
    colour = np.where((((outside < 0.022) & (d > 3.16)) | (behind < 0.032))[..., None], look.tail_edge, colour)
    return colour, (height < np.interp(d, *TAIL_OUTER)) & (d < np.interp(height, *TAIL_INNER))


def paint_pectoral(m, look):
    """Clear in life: as it cannot be translucent, it has the colour of the flank with pale rays and gaps
    of membrane between their tips."""
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], look.pectoral)
    colour = rays_of(m, colour, look.pectoral_ray, 0.0062, 0.65 * step(0.018, 0.030, m.gap) * step(14.0, 8.0, place), branch=0.62)
    colour = np.where((place < 0.40)[..., None], look.pectoral_edge, colour)          # the dark leading edge
    limit = 1 - 0.07 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def shrink(colour, mask, corner):
    """The skin for afar: every texel is the mean of the painted ones it stands for, softened once more from
    line to line, so that the lines have run together to an even colour."""
    share, (x0, y0) = FAR_SHARE, corner
    wide, high = 76, 48
    block = lambda a: a[y0:y0 + high * share, x0:x0 + wide * share].reshape(high, share, wide, share, -1).sum(axis=(1, 3))
    total, weight = block(colour * mask[..., None]), block(mask[..., None].astype(float))
    pad = lambda a: (np.pad(a, ((1, 1), (0, 0), (0, 0)))[:-2] + 2 * a + np.pad(a, ((1, 1), (0, 0), (0, 0)))[2:])
    softened = np.where(pad(weight) > 0, pad(total) / np.maximum(pad(weight), 1e-9), 0)
    return softened, weight[..., 0] > 0


def paint(model, parts, look):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs, look)[mask]
    alpha |= mask
    small, small_mask = shrink(colour, mask, LAYOUT["skin"])
    x, y = LAYOUT["far"]
    colour[y:y + len(small), x:x + small.shape[1]][small_mask] = small[small_mask]
    # the spine is the mark of the species and must not run together with its surroundings
    skin = Loft(rings(), DENSITY, anchor=WIDEST)
    column, row = ((np.array([z(SPINE["d"]), -SPINE["y"]]) * DENSITY - skin.bounds()[0]) / FAR_SHARE).astype(int) + (x, y)
    colour[row, column + 1:column + 6] = look.far_sheath
    alpha[y:y + len(small), x:x + small.shape[1]] |= small_mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs, look)[mask]
    alpha |= mask
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (134, 92, 112), True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs, look)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED, look), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole), look),
                "anal": lambda m: paint_anal(m, look), "pelvic": lambda m: paint_pelvic(m, look), "pectoral": lambda m: paint_pectoral(m, look)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "caudal", WIDTH, HEIGHT)
    fin_colour, fin_alpha = paint_caudal(attrs, look)
    colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.84
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: a restless fish. The pectoral fins row in turn, up and down, the body hardly moves, it breathes.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.1, 50), ("tail", 2.4, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 12 * animkit.sine(phase, 3, l + 90)), s * (2 + 22 * animkit.sine(phase, 3, l))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-3 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.3 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Patrolling: the pectoral fins are the engine. They beat like wings twice a second, swept forward on the
    # downstroke, and drift from beating together to beating in turn and back. The tail follows with a
    # moderate wave of the same beat.
    swim = animkit.Clip(2.0, 64)
    animkit.yaw_wave(swim, [("body", -0.8, 0), ("rear", 2.0, 50), ("tail", 4.6, 105), ("caudal_fin", 7.5, 165)], cycles=4)
    for side, sign in (("right", 1), ("left", -1)):
        def stroke(phase, s=sign):
            lag = s * 45 * (1 - np.cos(2 * np.pi * phase))
            return 0, s * (-22 + 14 * animkit.sine(phase, 4, lag + 90)), s * (4 + 36 * animkit.sine(phase, 4, lag))
        swim.rotate(f"pectoral_{side}", stroke)
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 6))
    swim.track("root", "position", lambda phase: (0, 0.015 * animkit.sine(phase, 4, 100) * (1 + np.cos(2 * np.pi * phase)) / 2, 0))
    fold_dorsal(swim, 0.07, 0.07)
    clips["swim"] = swim

    # Fleeing: now the tail does the work. Dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, 0)).hold(f"pectoral_{side}", "position", (-sign * 0.026, 0, 0))
        dart.hold(f"pelvic_{side}", "rotation", (13, sign * 6, sign * 8))
    fold_dorsal(dart, 0.23, 0.18)
    dart.hold("anal_fin", "position", (0, 0.12, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.80 + 0.24 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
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
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, look in (("", ADULT), ("_young", YOUNG)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, look)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
