"""Sohal surgeonfish (Acanthurus sohal): model, texture and animations.

    python tools/species/sohal_surgeonfish.py            writes the three asset files
    python tools/species/sohal_surgeonfish.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the snout to
the tips of the tail lobes. Lengths below are `d`, units behind the tip of the snout; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living
fish exactly from the side: the body without fins is 34 % of the total length deep, the scales end at
78 %, the eye sits at 15 % and high up, the spine of the tail lies between 65 and 73 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "sohal_surgeonfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 110       # texels per unit: a dark stripe and its pale line together are eight texels
SAIL_DENSITY = 90   # dorsal and anal fin are black and need less
EYE_DENSITY = 176
FAR_SHARE = 4       # the skin seen from afar is a picture of its own, this many times smaller
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.915, 0.775, 0.050),
    (0.04, 0.985, 0.725, 0.078),
    (0.08, 1.020, 0.690, 0.096),
    (0.14, 1.070, 0.638, 0.117),
    (0.255, 1.228, 0.520, 0.150),
    (0.425, 1.366, 0.398, 0.182),
    (0.60, 1.452, 0.322, 0.202),
    (0.77, 1.507, 0.264, 0.213),
    (0.95, 1.535, 0.226, 0.218),
    (1.15, 1.546, 0.206, 0.219),
    (1.40, 1.541, 0.200, 0.216),
    (1.60, 1.519, 0.204, 0.210),
    (1.80, 1.481, 0.224, 0.200),
    (2.00, 1.425, 0.264, 0.186),
    (2.20, 1.350, 0.326, 0.166),
    (2.40, 1.256, 0.412, 0.142),
    (2.60, 1.130, 0.530, 0.114),
    (2.72, 1.046, 0.602, 0.095),
    (2.86, 0.988, 0.641, 0.070),
    (3.02, 0.980, 0.640, 0.046),
    (3.20, 0.980, 0.640, 0.032),
])
MOUTH_CORNER = 0.14
JOINTS = (2.00, 2.65, 3.02)       # body | rear | tail | caudal fin
AXIS = 0.810                      # height of the middle of the tail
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
    return 0.828 - d * (0.828 - 0.755) / MOUTH_CORNER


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
    face = section([0.33, 0.33, 0.37, 0.44, 0.44, 0.36, 0.31, 0.29], [(0.32, 0.022), (0.60, 0.050), (0.80, 0.105), (1.0, 0.44), (0.90, 0.72), (0.52, 0.93)])
    cheek = section([0.66, 0.66, 0.70, 0.76, 0.76, 0.48, 0.41, 0.39], [(0.32, 0.024), (0.62, 0.066), (0.83, 0.122), (1.0, 0.43), (0.91, 0.71), (0.52, 0.93)])
    edge, shape = np.array([0.93, 0.93, 0.93, 0.92, 0.855, 0.620, 0.550, 0.54]), [(0.30, 0.026), (0.61, 0.100), (0.86, 0.24), (1.0, 0.45), (0.88, 0.70), (0.49, 0.925)]
    gill = section(edge, shape)
    crease = section(edge + (0.05, 0.05, 0.05, 0.045, 0.035, 0.035, 0.04, 0.05), shape) * np.array([1, 1, 1, 0.98, 0.93, 0.92, 0.96, 1])[:, None] ** (1, 0, 0)     # the skin behind the cover lies deeper
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], END_SHAPE) * (0.14, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += 0.17
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.045, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.962, z(0.016)), (0.040, 0.956, z(0.020)), (0.064, 0.940, z(0.030)), (0.079, mouth(0.045) + 0.055, z(0.048))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        corner,
        face,
        cheek,
        gill,
        crease,
        section([1.12, 1.12, 1.12, 1.12, 1.10, 0.98, 0.92, 0.88], BODY_SHAPE),
        section([1.36, 1.36, 1.36, 1.36, 1.36, 1.32, 1.30, 1.28], BODY_SHAPE),
        section(1.70, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.34, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.84, TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 10, 12, 14
EYE = dict(d=0.605, y=1.150, radius=0.060)
SOCKET = 1.36    # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (360, 2), "eye": (482, 2), "jaw": (484, 36), "mouth": (504, 36), "far": (358, 138),
          "dorsal_1": (2, 165), "dorsal_2": (164, 167), "anal": (2, 200), "pectoral": (278, 192), "pelvic": (366, 186)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SPINES, SOFT = 9, 30            # rays of the dorsal fin
SHARED = SPINES + 11            # both parts show the membrane behind this ray, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    count = SPINES + SOFT
    lengths = np.interp(np.arange(count), [0, 1, 3, 6, 9, 16, 24, 31, 35, 38], [0.06, 0.11, 0.175, 0.235, 0.270, 0.320, 0.360, 0.385, 0.375, 0.250])
    bases = np.concatenate([np.linspace(0.80, 1.36, SPINES), np.linspace(1.42, 2.80, SOFT)])
    return lean(bases, lengths, np.interp(np.arange(count), [0, 3, 9, 26, 34, 38], [46, 50, 53, 57, 62, 74]))


def anal_rays():
    count = 3 + 28
    lengths = np.interp(np.arange(count), [0, 1, 2, 5, 14, 23, 27, 30], [0.06, 0.10, 0.14, 0.185, 0.245, 0.295, 0.295, 0.215])
    bases = np.concatenate([[1.32, 1.37, 1.42], np.linspace(1.47, 2.80, 28)])
    return lean(bases, lengths, np.interp(np.arange(count), [0, 3, 22, 30], [50, 54, 59, 75]), down=True)


# The tail fin is a crescent. Outer edge: half height at each length. Trailing edge: length at each half height.
TAIL_OUTER = ([2.90, 3.03, 3.12, 3.25, 3.40, 3.55, 3.70, 3.85, 4.00], [0.140, 0.160, 0.226, 0.322, 0.402, 0.462, 0.505, 0.534, 0.552])
TAIL_INNER = ([0, 0.08, 0.16, 0.23, 0.29, 0.35, 0.41, 0.47, 0.515, 0.543], [3.375, 3.383, 3.408, 3.445, 3.495, 3.565, 3.66, 3.78, 3.90, 4.00])


class Crescent(Fin):
    """The tail fin, whose curved lobes no fan of straight rays would describe: quads that follow each lobe,
    with the outline cut out of them by the alpha of the texture."""

    HALF = [[(2.93, 0), (3.395, 0), (3.28, 0.365), (2.93, 0.178)],
            [(3.28, 0.365), (3.395, 0), (3.565, 0.305), (3.52, 0.478)],
            [(3.52, 0.478), (3.565, 0.305), (3.79, 0.435), (3.75, 0.545)],
            [(3.75, 0.545), (3.79, 0.435), (4.00, 0.525), (4.00, 0.570)]]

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
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.24, 0.30, 0.37, 0.46, 0.57, 0.66, 0.67])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-52, -18, 8]))
        base = np.array([0.012 * t, 0.075 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.56, 0.020), (0.47, 0.002), (0.37, -0.024), (0.30, -0.044), (0.23, -0.052)]
    pelvic = [((p, q), tip) for p, q, tip in zip(np.linspace(0.0, 0.14, 5), np.linspace(0.030, -0.030, 5), pelvic_tips)]    # an oblique root
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, 11, SHARED + 1]),
        "dorsal_2": Fin(second, [0, 7, 14, len(second) - 1]),
        "anal": Fin(anal, [0, 3, 10, 20, 27, 30]),
        "caudal": Crescent(),
        "pectoral": Fin(pectoral, [0, 3, 8, 15], embed=0.05),
        "pelvic": Fin(pelvic, [0, 4], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.186, 0.640, z(0.880)])
PECTORAL_ALONG = unit([0.42, 0.02, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.25]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.058, 0.262, z(0.92)])
PELVIC_ALONG = unit([0.10, -0.24, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.90, 0]), PELVIC_ALONG))


def on_grid(name, fin, density):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * density) % 1, y + 1 - (fin.high[1] * density) % 1])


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
    model.bone("root", None, (0, 0.85, 0))
    body = model.bone("body", "root", (0, 0.85, z(1.4)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.735, z(0.145)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.80)), z(0.80)))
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

    for i, k, side, points, flat, attrs in (*strips(loft, [0], (0, 1, 2, 3, WIDEST, POINTS - 1)), *loft.quads(range(1, FIRST_TAIL)), *strips(loft, range(FIRST_TAIL, FIRST_CAUDAL), SLENDER), *strips(loft, [FIRST_CAUDAL], (0, 2, 5, POINTS - 1))):
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.05, z(0.12)), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # Back and belly of the slender stalk do not open.
    for index, mesh, points in ((FIRST_REAR, rear, range(POINTS)), (FIRST_TAIL, tail, SLENDER), (FIRST_CAUDAL, caudal, (2, 4, 5))):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.09), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] - (0.09 * DENSITY, 0), loft.flat[index]]     # so that no edge of the pattern jumps at the joint
        for _, k, side, points, flat, attrs in strips(sleeve, [0], points):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The blunt end of the stalk, a hair wide, is closed: seen from behind it would let the eye into the body.
    ring, flat, girth = loft.rings[-1], loft.flat[-1], loft.girth[-1]
    end = [(2, 1), (5, 1), (5, -1), (2, -1)]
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
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.74, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    # From afar the stripes are finer than the pixels of the screen and would flicker, so that skin shows a
    # smaller picture in which they have run together (`paint` makes it from the large one).
    small = Loft(loft.rings, DENSITY, anchor=WIDEST)
    small.flat = [(flat + corner - LAYOUT["skin"]) / FAR_SHARE for flat in loft.flat]
    model.add_far(small, np.array(LAYOUT["far"]), {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
    return model, parts


def add_spines(tail, corner):
    """The folded scalpel on each side of the tail stalk: a low ridge, hinged behind, with its point forward.
    It shows the orange that is painted on the skin below it."""
    tip, upper, ridge, lower = [(x, y, z(d)) for x, y, d in ((0.089, 0.7435, 2.665), (0.056, 0.778, 2.915), (0.076, 0.755, 2.905), (0.056, 0.732, 2.915))]
    place = lambda p: (corner[0] + p[2] * DENSITY, corner[1] - p[1] * DENSITY)
    for side in (1, -1):
        for face, outward in (((tip, upper, ridge), (side, 0.5, 0)), ((tip, ridge, lower), (side, -0.5, 0)), ((upper, ridge, lower), (0, 0, 1))):
            tail.add([np.multiply(p, (side, 1, 1)) for p in face], [place(p) for p in face], outward=outward, island="skin", mirrored=True)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the head and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING + 1, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING + 1, 4))]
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

BLACK = (20, 19, 30)            # fins
BLACK_LIT = (52, 46, 58)        # their rays
STRIPE = (70, 66, 78)           # the dark stripes: softer than the fins, or they would flicker
LINE = (180, 192, 204)          # the pale lines between them
NAPE, NAPE_LINE = (54, 51, 56), (190, 190, 172)
OLIVE = ([0.0, 0.14, 0.34, 0.50], [(116, 112, 93), (124, 120, 99), (148, 144, 122), (150, 147, 130)])     # the back; darker on top, which gets more light
SHOULDER = ([0.42, 0.62, 0.95], [(222, 222, 219), (158, 162, 170), (92, 94, 104)])                        # between its fine lines, from below upwards
SHOULDER_LINE = ([0.42, 0.62, 0.95], [(232, 232, 228), (214, 219, 224), (190, 199, 208)])
BLUE = (84, 172, 255)           # electric blue margins
ORANGE = (255, 120, 14)
SPINE = (255, 92, 16)
YELLOW = (255, 206, 22)
PALE = (232, 232, 228)          # breast
CREAM = (232, 222, 204)         # belly
CHEEK = (188, 189, 194)
STALK = (208, 206, 204)

# The stripes are the contour lines of one phase, the same all over the body, so they run on across joints:
# the height of the stripe through the spine, and the distance from one stripe to the next.
STRIPE_AT = ([0.0, 1.10, 1.35, 1.65, 2.00, 2.35, 2.62, 2.92, 3.20], [0.625, 0.632, 0.640, 0.662, 0.697, 0.728, 0.742, 0.756, 0.762])
STRIPE_GAP = ([0.0, 1.20, 1.80, 2.40, 2.90, 3.20], [0.078, 0.079, 0.077, 0.067, 0.056, 0.052])
# Lower and upper edge of the field of clear stripes. Above it the lines go on, but follow the back more and more;
# so many of them fit in between there.
FIELD_LOW = ([1.10, 1.30, 1.60, 1.80, 2.00, 2.20, 2.40, 2.60, 2.80, 3.00], [0.385, 0.365, 0.375, 0.405, 0.455, 0.512, 0.580, 0.650, 0.695, 0.715])
FIELD_HIGH = ([0.20, 0.90, 1.40, 1.80, 2.20, 2.50, 2.75, 3.00], [1.06, 1.08, 1.13, 1.15, 1.11, 1.03, 0.94, 0.88])
BACK_LINES = ([0.20, 0.40, 0.70, 1.10, 1.80, 2.30, 2.60, 3.00], [1.9, 4.0, 6.0, 6.6, 6.4, 4.8, 3.0, 1.5])
# Lower edge of the dark, lined mask over snout, eye and nape.
MASK_LOW = ([0.10, 0.20, 0.32, 0.48, 0.62, 0.80, 0.95, 1.12, 1.30], [1.060, 1.085, 1.110, 1.105, 1.070, 1.045, 1.022, 0.988, 0.988])
# Edge of the gill cover, one round sweep from behind the eye down and forward under the cheek.
GILL_EDGE = [(0.800, 1.085), (0.836, 1.010), (0.838, 0.930), (0.806, 0.840), (0.740, 0.755), (0.650, 0.685), (0.550, 0.640), (0.440, 0.622), (0.320, 0.636), (0.190, 0.690)]


def curve(points, closed=False, steps=6):
    """A smooth line through the given points (Catmull-Rom)."""
    p = np.asarray(points, float)
    p = np.concatenate([p[-1:], p, p[:2]]) if closed else np.concatenate([p[:1], p, p[-1:]])
    t = (np.arange(steps) / steps)[:, None]
    line = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3) for a, b, c, e in zip(p, p[1:], p[2:], p[3:])]
    return np.concatenate(line if closed else [*line, p[-2:-1]])


def around(ring, t):
    """How far a place lies from the ridge of the back, measured round the body."""
    girth = [np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))) for p in rings()]
    return t * np.interp(ring, np.arange(len(girth)), girth)


def stalk_end(y):
    """Where the scales end on the tail fin: a round edge."""
    return 3.125 - 0.095 * ((y - AXIS) / 0.17) ** 2


def tail_colours(d, y):
    """The black of the tail fin and the share of the pale, scaled base, the same on the skin of the stalk and on the fin."""
    height = np.abs(y - AXIS)
    brown = 0.55 * step(3.36, 3.12, d) * step(0.30, 0.10, height)
    black = mix(np.broadcast_to(np.array(BLACK, float), (*np.shape(d), 3)), (78, 52, 44), brown)
    fringe = 0.012 * np.cos(np.arctan2(y - AXIS, d - 2.6) * 90)
    return black, step(0.012, -0.012, d - stalk_end(y) - fringe)


def stripes(phase, gap, share):
    """Cover of the pale lines, 0..1, with edges one texel soft: one line in every whole step of the phase."""
    off = np.abs(phase - np.floor(phase) - 0.5) * gap        # distance to the middle of the next pale line
    return np.clip((share * gap - off) * DENSITY + 0.5, 0, 1)


def smooth(edge0, edge1, x):
    t = step(edge0, edge1, x)
    return t * t * (3 - 2 * t)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    ridge = around(ring, t)
    grain = paintkit.cell_random(xs // 2, ys // 2, 3)

    # Ground: greyish white, warmer on the belly.
    low = np.interp(d, *FIELD_LOW)
    ground = mix(np.broadcast_to(np.array(PALE, float), (*d.shape, 3)), CREAM, step(1.0, 1.5, d))
    ground = mix(ground, (206, 204, 206), 0.45 * step(0.80, 0.62, t))

    # The lines. Their height is measured round the body, or they would smear where the back turns level.
    skin = Loft(rings(), DENSITY, anchor=WIDEST)
    height = (LAYOUT["skin"][1] - skin.bounds()[0][1] - ys - 0.5) / DENSITY
    high = np.interp(d, *FIELD_HIGH)
    above = np.maximum(height - high, 0)
    room = np.maximum(height + ridge - high, 0.02)
    flank_gap = np.interp(d, *STRIPE_GAP)
    back_gap = np.maximum(room / np.interp(d, *BACK_LINES), 0.030)
    front, upper = smooth(1.45, 1.05, d), smooth(-0.03, 0.15, height - high)
    wave = (noise(d * 6 + y * 5, y * 8 - d * 4, 21) - 0.5) + 0.6 * (noise(d * 15 + y * 9, y * 13 - d * 8, 22) - 0.5)   # slanted: no bend in all lines at once
    phase = (np.minimum(height, high) - np.interp(d, *STRIPE_AT)) / flank_gap + above / back_gap
    phase = phase + wave * (0.15 + 0.38 * np.maximum(front, 0.55 * upper))
    gap = np.where(above > 0, back_gap, flank_gap)
    number = np.floor(phase + 0.5)
    begin = 0.16 * (paintkit.cell_random(number, 0 * number, 17) - 0.5)      # every stripe changes at a place of its own
    opened = np.clip((1.36 + 1.6 * begin - d) / 0.24, 0, 1)
    line = stripes(phase, gap, 0.17 + 0.02 * opened - 0.02 * upper)

    # Flank: clear stripes. Forwards a second pale line opens like a wedge within each dark stripe, which leaves the
    # fine lines of the shoulder; only then does the dark between them grow paler.
    second = stripes(phase + 0.5, gap, 0.19 * opened - 0.06 * (opened < 0.01))
    clear = smooth(0.74, 1.34, d + begin)
    dark = mix(ramp(y, *SHOULDER), STRIPE, clear)
    pale = mix(ramp(y, *SHOULDER_LINE), LINE, clear)
    # Back: olive grey, with the same lines ever weaker towards the ridge. Nape: black and white, passing into both.
    olive = ramp(t, *OLIVE)
    weak = np.interp(above / room, [0.0, 0.25, 0.6, 1.0], [0.34, 0.27, 0.19, 0.10])[..., None]
    nape = smooth(1.62, 0.98, d + 1.4 * begin)
    mask_low = np.interp(d, *MASK_LOW)
    band = np.interp(d, [0.84, 1.00, 1.35], [0.006, 0.10, 0.24])        # sharp along the cheek, gradual behind it
    lift = smooth(-0.5, 0.5, (y - np.interp(d, [0.84, 1.10, 1.45], [0, 0, 1]) * (high - mask_low) - mask_low) / band)
    dark = mix(dark, mix(olive * (1 - weak), NAPE, nape), lift)
    pale = mix(pale, mix(np.minimum(olive * (1 + 1.6 * weak), 255), NAPE_LINE, nape), lift)
    shoulder = (number <= 4) | ((lift < 0.5) & (d < 1.12))          # the fifth dark stripe already belongs to the back
    fine = np.where(shoulder, np.maximum(line, second), line)

    mask = step(-0.004, 0.006, y - mask_low) * step(0.06, 0.13, d - 0.25 * np.maximum(1.06 - y, 0))
    nape = mask * step(1.36, 0.98, d)
    below = step(0.0, 0.12, y - np.interp(d, [0.50, 0.84, 1.10], [0.74, 0.62, 0.37])) * step(0.40, 0.55, d)
    lined = np.where(y < mask_low, np.where(d < 1.10, below, step(0.0, 0.009, y - low)), np.where(d < 1.10, mask, 1))
    colour = mix(ground, mix(dark, pale, fine), lined)

    colour = paint_head(colour, d, y, k, ring, t, nape)

    # Orange patch behind the pectoral fin: an oval through which the stripes just show.
    spot = np.hypot((d - 1.425) / 0.195, (y - (0.850 + 0.05 * (d - 1.4))) / 0.070)
    colour = mix(colour, mix(np.broadcast_to(np.array(ORANGE, float), colour.shape), (158, 60, 18), 0.75 * (1 - np.maximum(line, stripes(phase + 0.5, gap, 0.15)))), step(1.06, 0.95, spot))

    # The spine that gives surgeonfish their name, folded into its groove.
    along = (d - 2.620) / 0.300
    lens = 0.022 * np.sqrt(np.clip(4 * along * (1 - along), 0, 1)) * (0.55 + 0.45 * np.clip(along, 0, 1) * 1.2)
    off = y - np.interp(d, *STRIPE_AT)
    inside = (along > 0) & (along < 1)
    colour = mix(colour, (58, 30, 34), 0.85 * inside * step(0.012, 0.004, np.abs(off) - lens))
    colour = mix(colour, mix(np.broadcast_to(np.array(SPINE, float), colour.shape), (255, 158, 66), 0.6 * (np.abs(off) < 0.007)), inside * step(0.005, -0.004, np.abs(off) - lens))

    # The scaled base of the tail fin, and the black that begins behind it.
    colour = mix(colour, np.array(STALK, float) * (1 + 0.10 * (grain - 0.5))[..., None], step(2.88, 3.00, d))
    black, scales = tail_colours(d, y)
    colour = np.where((d > 2.99)[..., None], mix(black, colour, scales), colour)
    colour *= (1 - 0.45 * (ring > FIRST_CAUDAL) * (k < 1.98))[..., None]      # the narrow facet on top faces the light, the fin beside it does not

    # A pale seam along the roots of dorsal and anal fin.
    seam = step(0.030, 0.018, ridge) * step(1.05, 1.25, d) * step(2.84, 2.80, d)
    colour = mix(colour, (206, 220, 236), 0.25 * seam)
    colour *= (1 + 0.045 * (grain - 0.5) + 0.05 * (np.round(noise(d * 7, t * 9, 1) * 4) / 4 - 0.5))[..., None]
    return colour


def paint_head(colour, d, y, k, ring, t, nape):
    """Cheek, gill cover, lips and nostrils."""
    line = curve(GILL_EDGE)
    # its lower half, from the mouth to where it lies furthest back
    lower = np.interp(d, [0.10, 0.19, 0.32, 0.44, 0.55, 0.65, 0.74, 0.806, 0.838], [0.735, 0.690, 0.636, 0.622, 0.640, 0.685, 0.755, 0.840, 0.940])
    cheek = (y > lower) & (d < 0.840) & (ring <= GILL_RING + 0.6)
    edge, along = paintkit.polyline_distance(d, y, [tuple(p) for p in line])
    wave = 0.022 * (noise(d * 9, y * 9, 41) - 0.5)
    fine = np.cos(2 * np.pi * (y + 0.35 * (d - 0.45) ** 2 + wave) / 0.040)
    grey = np.broadcast_to(np.array(CHEEK, float), colour.shape) * (1 + 0.085 * fine)[..., None]
    grey = mix(grey, (204, 208, 214), 0.6 * step(0.20, 0.06, d))
    # form: the cheek bulges, and sinks in front of the crease of the preopercle
    fold, _ = paintkit.polyline_distance(d, y, [(0.640, 0.98), (0.625, 0.88), (0.565, 0.77), (0.480, 0.675)])
    grey *= (1 + 0.07 * step(0.20, 0.03, np.hypot(d - 0.40, (y - 0.90) * 1.1)) - 0.20 * step(0.013, 0.004, fold))[..., None]
    colour = mix(colour, grey, cheek * (1 - nape))
    # the pale border of the gill cover, with a dark crease inside and a soft shadow behind it
    shown = step(0.02, 0.12, along) * (1 - nape)
    border = cheek * step(0.040, 0.034, edge) * step(0.62, 0.52, along)
    colour = mix(colour, (236, 242, 248), 0.85 * border * shown * step(0.0, 0.25, along))
    colour = mix(colour, (112, 116, 128), 0.55 * shown * cheek * step(0.62, 0.52, along) * step(0.010, 0.003, np.abs(edge - 0.043)))
    here = ring <= GILL_RING + 0.99
    colour = np.where(here[..., None], mix(colour, (84, 84, 98), 0.62 * shown * ~cheek * step(0.030, 0.004, edge) * step(1.0, 0.8, along)), colour)
    for at in ((0.440, 1.165), (0.462, 1.190)):
        colour = mix(colour, (16, 15, 22), 0.9 * (np.hypot(d - at[0], y - at[1]) < 0.0115))

    cleft = mouth(d)
    height = np.interp(d, [0.045, 0.09, 0.145], [0.075, 0.050, 0.016])
    zone = (y > cleft - 0.012) & (d < 0.148)
    lip = zone & ((ring < 1) | (y < cleft + height))
    fold = zone & ~lip & (y < cleft + height + 0.014)
    colour = mix(colour, (226, 228, 234), 0.85 * lip)
    colour = mix(colour, (104, 106, 118), 0.55 * fold)
    return mix(colour, (66, 52, 62), 0.85 * (d < 0.148) * (y > cleft - 0.020) * (y < cleft + 0.0088))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.6, 2.4, 4.0], [(212, 215, 221), (206, 209, 215), (222, 224, 224), PALE])
    lip = k < np.interp(d, [0.0, 0.03, 0.06, 0.15], [2.4, 2.1, 1.55, 1.15])
    colour = mix(colour, (228, 230, 235), 0.85 * lip)
    colour = mix(colour, (112, 114, 126), 0.50 * ~lip * (k < np.interp(d, [0.0, 0.06, 0.15], [2.7, 1.80, 1.34])))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (66, 52, 62), 0.55 * (k < 1.08))


def paint_eye(attrs):
    """A black eye in the dark mask, with a thin pale ring round the pupil, inside a black socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.85], [(66, 58, 62), (50, 44, 50), (38, 34, 42)])
    colour = np.where(((radius > 0.50) & (radius < 0.66))[..., None], (206, 196, 176), colour)
    colour = np.where((radius <= 0.50)[..., None], (7, 7, 14), colour)
    colour = np.where((radius > 0.95)[..., None], (18, 17, 24), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.5, 1.3], [(48, 45, 54), (40, 37, 46), (46, 43, 52), (60, 56, 66)])
    colour = np.where((radius > 1.06)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.016), np.abs(b - 0.018)) < 0.0085)[..., None], (244, 248, 255), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def reach(rays):
    """Length of every ray, to give a margin the same width all along a fin."""
    rays = np.asarray(rays, float)
    return np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1)


def paint_sail(m, rays, spines, seed):
    """Dorsal and anal fin: black with barely lighter rays, a pale seam at the root and an electric blue margin."""
    place = m.cell + m.across
    length = np.interp(place, np.arange(len(rays)), reach(rays))
    colour = np.broadcast_to(np.array(BLACK, float), (*m.cell.shape, 3)) * (1 + 0.25 * (noise(m.position * 60, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, BLACK_LIT, 0.0060, 0.55, branch=0.7, first=spines)
    limit = 1 - np.where(m.cell < spines - 1, 0.05, 0.0) * np.sin(np.pi * np.clip(m.across, 0, 1))
    margin = np.minimum((limit - m.along) * length, 9)
    colour = mix(colour, (30, 70, 160), 0.7 * (margin < 0.038))
    return np.where((margin < 0.0260)[..., None], BLUE, colour), limit


def paint_dorsal(m, first, last):
    colour, limit = paint_sail(m, dorsal_rays(), SPINES, 7)
    return colour, (m.cell >= first) & (m.cell <= last) & (m.along <= limit)


def paint_anal(m):
    colour, limit = paint_sail(m, anal_rays(), 3, 11)
    return colour, m.inside & (m.along <= limit)


def paint_pelvic(m):
    """Black and pointed, with a blue leading edge."""
    colour = np.broadcast_to(np.array(BLACK, float), (*m.cell.shape, 3))
    colour = rays_of(m, colour, BLACK_LIT, 0.0060, 0.6, branch=2)
    colour = np.where(((m.cell == 0) & (m.across < 0.75 - 0.3 * m.along))[..., None], BLUE, colour)
    return colour, m.inside & (m.along <= 1)


def paint_caudal(attrs):
    """Black crescent with a blue margin, thin outside and broad along the trailing edge."""
    d, y = attrs[..., 0], attrs[..., 1]
    height = np.abs(y - AXIS)
    black, scales = tail_colours(d, y)
    # rays: they leave the stalk as a fan and bend back into the lobes
    fan = height / np.interp(d, *TAIL_OUTER)
    black = mix(black, BLACK_LIT, 0.55 * (np.abs((fan * 11) % 1 - 0.5) < 0.16) * step(3.10, 3.20, d) * step(3.75, 3.5, d))
    outside, _ = paintkit.polyline_distance(d, height, list(zip(*TAIL_OUTER)))
    behind, _ = paintkit.polyline_distance(d, height, list(zip(TAIL_INNER[1], TAIL_INNER[0])))
    colour = mix(black, (30, 70, 160), 0.7 * ((outside < 0.032) | (behind < 0.052)) * (d > 3.05))
    thin = np.interp(d, [3.3, 3.6, 3.9], [0.040, 0.026, 0.012])
    colour = np.where((((outside < 0.0225) & (d > 3.04)) | (behind < thin))[..., None], BLUE, colour)
    pale = np.array(STALK, float) * (1 + 0.10 * (paintkit.cell_random(np.floor(d * 55), np.floor(y * 55), 3) - 0.5))[..., None]
    shape = (height < np.interp(d, *TAIL_OUTER)) & (d < np.interp(height, *TAIL_INNER))
    return mix(colour, pale, scales), shape


def paint_pectoral(m):
    """Yellow-orange with black upper and hind edges; the lower rays are pale. A blue hair line runs along the leading ray."""
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(196, 140, 40), (250, 176, 20), YELLOW, (255, 222, 60)])
    colour = rays_of(m, colour, (206, 134, 12), 0.0065, 0.55, branch=0.6)
    lower = mix(np.broadcast_to(np.array((224, 228, 234), float), colour.shape), (138, 138, 150), step(0.005, 0.014, m.ray) * step(0.35, 0.7, m.along))
    colour = mix(colour, lower, step(7.6, 10.4, place + 1.6 * (0.5 - m.along)))
    colour = mix(colour, (120, 112, 104), 0.5 * step(0.10, 0.0, m.along))
    hind = 1 - np.interp(place, [0, 2, 5, 9, 15], [0.03, 0.05, 0.10, 0.22, 0.30])
    colour = np.where(((m.along > hind) | (place < 1.7 - 0.5 * m.along))[..., None], BLACK, colour)
    colour = np.where((place < 0.45)[..., None], BLUE, colour)
    limit = 1 - 0.03 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def shrink(colour, mask, corner):
    """The skin for afar: every texel is the mean of the painted ones it stands for, softened once more from
    line to line, so that the stripes have run together to an even grey."""
    share, (x0, y0) = FAR_SHARE, corner
    wide, high = 88, 44
    block = lambda a: a[y0:y0 + high * share, x0:x0 + wide * share].reshape(high, share, wide, share, -1).sum(axis=(1, 3))
    total, weight = block(colour * mask[..., None]), block(mask[..., None].astype(float))
    pad = lambda a: (np.pad(a, ((1, 1), (0, 0), (0, 0)))[:-2] + 2 * a + np.pad(a, ((1, 1), (0, 0), (0, 0)))[2:])
    softened = np.where(pad(weight) > 0, pad(total) / np.maximum(pad(weight), 1e-9), 0)
    return softened, weight[..., 0] > 0


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    small, small_mask = shrink(colour, mask, LAYOUT["skin"])
    x, y = LAYOUT["far"]
    colour[y:y + len(small), x:x + small.shape[1]][small_mask] = small[small_mask]
    alpha[y:y + len(small), x:x + small.shape[1]] |= small_mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (120, 78, 82), True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "caudal", WIDTH, HEIGHT)
    fin_colour, fin_alpha = paint_caudal(attrs)
    colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.80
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
    fold_dorsal(dart, 0.13, 0.14)
    dart.hold("anal_fin", "position", (0, 0.08, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.62 + 0.24 * max(0.0, -curl(phase)), 0))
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
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
