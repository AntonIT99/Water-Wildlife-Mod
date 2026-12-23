"""Powder blue tang (Acanthurus leucosternon): model, texture and animations.

    python tools/species/powder_blue_tang.py            writes the three asset files
    python tools/species/powder_blue_tang.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from three photographs of living
fish from the side, turned level: the body without fins is 43 % of the total length deep, the forehead
rises steeply from a small mouth low on the head, the eye sits at 12 % and high up, the tail fin starts
at 81 %, and the dorsal fin is lowest in front and highest towards the rear.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "powder_blue_tang"
WIDTH, HEIGHT = 512, 256
DENSITY = 128       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 160
LENGTH = 3.2


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.675, 0.560, 0.042),
    (0.04, 0.712, 0.527, 0.062),
    (0.07, 0.748, 0.519, 0.074),
    (0.10, 0.805, 0.514, 0.086),
    (0.13, 0.885, 0.510, 0.098),
    (0.16, 0.990, 0.505, 0.110),
    (0.19, 1.110, 0.498, 0.121),
    (0.23, 1.226, 0.482, 0.134),
    (0.28, 1.310, 0.458, 0.149),
    (0.35, 1.385, 0.422, 0.168),
    (0.44, 1.452, 0.372, 0.187),
    (0.55, 1.510, 0.312, 0.206),
    (0.65, 1.545, 0.262, 0.221),
    (0.75, 1.570, 0.228, 0.232),
    (0.90, 1.583, 0.204, 0.241),
    (1.10, 1.587, 0.200, 0.245),
    (1.30, 1.582, 0.203, 0.240),
    (1.45, 1.570, 0.226, 0.232),
    (1.60, 1.540, 0.270, 0.219),
    (1.75, 1.490, 0.330, 0.202),
    (1.90, 1.422, 0.410, 0.180),
    (2.05, 1.332, 0.510, 0.153),
    (2.20, 1.212, 0.635, 0.122),
    (2.30, 1.128, 0.728, 0.098),
    (2.40, 1.086, 0.786, 0.076),
    (2.50, 1.088, 0.802, 0.059),
    (2.60, 1.112, 0.786, 0.044),
    (2.75, 1.125, 0.770, 0.032),
])
MOUTH_CORNER = 0.10
JOINTS = (1.62, 2.30, 2.58)       # body | rear | tail | caudal fin
AXIS = 0.950                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.33, 0.024), (0.65, 0.098), (0.89, 0.235), (1.00, 0.44), (0.87, 0.69), (0.50, 0.92)]
REAR_SHAPE = [(0.34, 0.034), (0.67, 0.120), (0.90, 0.265), (1.00, 0.47), (0.86, 0.70), (0.50, 0.92)]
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
    """Height of the line where the jaws meet: a small mouth at the very tip, sloping down a little."""
    return 0.618 - d * (0.618 - 0.588) / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, 0.07], [0.026, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.03), (0.74, 0.13), (0.94, 0.40), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    bridge = section([0.165, 0.165, 0.168, 0.175, 0.18, 0.19, 0.20, 0.20], [(0.36, 0.020), (0.68, 0.075), (0.90, 0.21), (1.0, 0.56), (0.88, 0.78), (0.52, 0.94)])
    # Between the points 3 and 4 the head has one flat face from in front of the eye to behind it, on
    # which the eye sits. Only the forehead above it has a ring more, for its round outline.
    front = section([0.250, 0.250, 0.247, 0.236, 0.250, 0.26, 0.27, 0.27], [(0.36, 0.010), (0.64, 0.030), (0.84, 0.062), (1.0, 0.46), (0.90, 0.73), (0.52, 0.93)])
    behind = section([0.570, 0.570, 0.570, 0.570, 0.545, 0.44, 0.39, 0.38], [(0.33, 0.024), (0.63, 0.066), (0.84, 0.125), (1.0, 0.46), (0.90, 0.72), (0.52, 0.93)])
    brow = section(0.385, [(0.35, 0.016), (0.64, 0.046), (0.84, 0.1), (1.0, 0.45), (0.90, 0.72), (0.52, 0.93)])
    brow[3:] = (front[3:] + behind[3:]) / 2
    # The gill cover stands out a little along its rear edge.
    gill = section([0.735, 0.735, 0.735, 0.730, 0.715, 0.640, 0.540, 0.510], [(0.33, 0.024), (0.64, 0.096), (0.89, 0.235), (1.03, 0.45), (0.93, 0.69), (0.52, 0.92)])
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], END_SHAPE) * (0.14, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += 0.105
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.035, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.700, z(0.010)), (0.031, 0.696, z(0.013)), (0.051, 0.686, z(0.021)), (0.062, mouth(0.035) + 0.040, z(0.034))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        corner,
        bridge,
        front,
        brow,
        behind,
        gill,
        section([0.93, 0.93, 0.93, 0.93, 0.92, 0.86, 0.80, 0.78], BODY_SHAPE),
        section(1.27, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.95, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.42, TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        fork,
    ]


CORNER_RING, FRONT_RING, BROW_RING, BEHIND_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 6, 7, 10, 12, 14
EYE = dict(d=0.392, y=1.142, radius=0.096)
SOCKET = 1.15    # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_1": (1, 221), "dorsal_2": (373, 1), "caudal": (413, 86), "eye": (0, 0), "jaw": (2, 26), "mouth": (2, 57),
          "pectoral": (365, 69), "pelvic": (2, 193), "anal": (236, 166)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SPINES, SOFT = 9, 29            # rays of the dorsal fin
SHARED = SPINES + 9             # both parts show the membrane behind this ray, so no slit opens between them
ANAL_SPINES, ANAL_SOFT = 3, 24


def rays_along(bases, table, down=False):
    """Rays that start on the outline of the body. `table` gives for some places on it where the tip lies."""
    table = np.array(table)
    return [((d, float(bot(d) if down else top(d))), tuple(float(np.interp(d, table[:, 0], table[:, i])) for i in (1, 2))) for d in bases]


def dorsal_rays():
    bases = np.concatenate([np.linspace(0.66, 1.13, SPINES), np.linspace(1.175, 2.325, SOFT)])
    return rays_along(bases, [(0.66, 0.700, 1.590), (0.72, 0.790, 1.634), (0.81, 0.915, 1.676), (0.95, 1.075, 1.707), (1.15, 1.290, 1.722), (1.35, 1.505, 1.710), (1.50, 1.665, 1.690),
                              (1.65, 1.830, 1.656), (1.80, 1.995, 1.606), (1.95, 2.160, 1.532), (2.06, 2.280, 1.457), (2.15, 2.370, 1.379), (2.22, 2.435, 1.300), (2.27, 2.475, 1.225),
                              (2.30, 2.488, 1.165), (2.325, 2.468, 1.108)])


def anal_rays():
    bases = np.concatenate([[1.315, 1.350, 1.390], np.linspace(1.43, 2.43, ANAL_SOFT)])
    return rays_along(bases, [(1.315, 1.395, 0.178), (1.35, 1.460, 0.166), (1.39, 1.530, 0.160), (1.50, 1.670, 0.164), (1.65, 1.850, 0.196), (1.80, 2.030, 0.250), (1.95, 2.205, 0.330),
                              (2.10, 2.370, 0.446), (2.22, 2.475, 0.570), (2.32, 2.530, 0.678), (2.39, 2.535, 0.746), (2.43, 2.505, 0.792)], down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # A shallow crescent, the two tips drawn out to points.
    spread = np.linspace(-1, 1, 17)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [3.060, 3.068, 3.095, 3.132, 3.172, LENGTH + 0.002])
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [0, 0.120, 0.250, 0.350, 0.428, 0.480])
    caudal = [((2.57 + 0.03 * (1 - abs(t)), AXIS + 0.142 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 16):  # a wing to row with: the upper rays longest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.24, 0.32, 0.43, 0.53, 0.605, 0.635, 0.61])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-40, -13, 8]))
        base = np.array([0.012 * t, 0.078 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.545, 0.040), (0.555, 0.010), (0.520, -0.026), (0.455, -0.060), (0.375, -0.090), (0.29, -0.105)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.036, -0.036, 6), pelvic_tips)]
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 3, 9, SHARED + 1]),
        "dorsal_2": Fin(second, [0, 8, 14, len(second) - 1]),
        "anal": Fin(anal, [0, 9, 18, len(anal) - 1]),
        "caudal": Fin(caudal, [0, 3, 8, 13, 16], embed=0.045),
        "pectoral": Fin(pectoral, [0, 4, 9, 15], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The root of the
# pectoral fin runs down and back, so that the fin beats up and down.
PECTORAL_ORIGIN = np.array([0.212, 0.685, z(0.765)])
PECTORAL_ALONG = unit([0.42, 0.42, 0.80])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.75]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.034, 0.248, z(0.87)])
PELVIC_ALONG = unit([0.10, -0.26, 0.96])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.90, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def strips(loft, segments, points, step_=1):
    """As `Loft.quads`, but with faces that span from one of the given points of a ring to the next,
    and over `step_` rings."""
    for i in segments:
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (i + step_, k), (i + step_, m), (i, m)]
            for side in (1, -1):
                yield (i, k, side, [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners],
                       [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.89, 0))
    body = model.bone("body", "root", (0, 0.89, z(1.15)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.565, z(0.105)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.66)), z(0.66)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(1.62)), z(1.62)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    # The brow has no points of its own from the eye downwards: there one face spans past it.
    straight = (loft.flat[FRONT_RING] + loft.flat[BEHIND_RING]) / 2
    loft.flat[BROW_RING][:3] += straight[3] - loft.flat[BROW_RING][3]
    loft.flat[BROW_RING][3:] = straight[3:]
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.06)) / 2, z(d)

    whole = [i for i in range(1, FIRST_TAIL) if i not in (FRONT_RING, BROW_RING)]
    for i, k, side, points, flat, attrs in (*strips(loft, [0], (0, 1, 2, 3, WIDEST, POINTS - 1)), *loft.quads(whole),
                                            *loft.quads((FRONT_RING, BROW_RING), range(3)), *strips(loft, [FRONT_RING], range(3, POINTS), 2),
                                            *strips(loft, range(FIRST_TAIL, FIRST_CAUDAL), SLENDER), *strips(loft, [FIRST_CAUDAL], (0, 2, 5, POINTS - 1))):
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 0.90, z(0.10)), island="mouth")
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
        height = 0.66 if index == FIRST_CAUDAL else 0.88     # the stalk is waisted in front of the fin
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, height, 1) + centre - (0, 0, 0.09), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] - (0.09 * DENSITY, 0), loft.flat[index]]     # so that no edge of the pattern jumps at the joint
        for _, k, side, points, flat, attrs in strips(sleeve, [0], points):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The blunt end of the stalk, a hair wide, is closed: seen from behind it would let the eye into the body.
    ring, flat = loft.rings[-1], loft.flat[-1]
    end = [(2, 0, 1), (5, 7, 1), (5, 7, -1), (2, 0, -1)]      # as wide as the sides, as high as the ridge
    caudal.add([(ring[j, 0] * side, ring[m, 1], ring[j, 2]) for j, m, side in end], [flat[j] + corner - (1, 0) for j, _, _ in end], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.018):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.008, 0.96, tongue=0.002), jaw_ring(0.042), jaw_ring(0.112, 1.015) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.58, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        outward = (1, 0.2, 0) if name == "pectoral" else (0.3, -1, 0)     # the pelvic fins are lit as the belly they lie on
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0165)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the head and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((FRONT_RING, 3), (BEHIND_RING, 3), (BEHIND_RING, 4), (FRONT_RING, 4))]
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

    foot, dome = circle(SOCKET, -0.013), circle(0.84, 0.028)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.1, 0.02)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game gives a flank at most two thirds of its light, so the colours here are brighter than on a
# photograph.

FACE_DARK = (27, 31, 46)        # the mask is a blue-black, never pure black, so that its relief can be read
FACE_LIT = (92, 108, 126)
PALE = (206, 228, 255)
WHITE = (250, 252, 255)
YELLOW = (255, 224, 16)
YELLOW_DEEP = (232, 176, 8)
ORANGE = (255, 150, 16)
BLACK = (26, 26, 38)            # of the fins
BACK_TO_BELLY = ([0.00, 0.05, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 1.00],
                 [(84, 108, 212), (96, 124, 232), (116, 148, 250), (128, 160, 255), (124, 154, 255), (118, 146, 255), (114, 140, 254), (106, 130, 246), (90, 112, 226)])

# Rear edge of the black mask from the nape over the gill cover, then its lower edge forward to the chin.
MASK = [(0.470, 1.62), (0.505, 1.50), (0.560, 1.405), (0.600, 1.290), (0.628, 1.140), (0.648, 0.990), (0.672, 0.880), (0.700, 0.800), (0.690, 0.758),
        (0.625, 0.732), (0.545, 0.692), (0.460, 0.640), (0.380, 0.604), (0.315, 0.585), (0.262, 0.556), (0.232, 0.500), (0.225, 0.42)]
# Rear edge of the white throat and breast, from the root of the pectoral fin down to the belly.
BREAST = [(0.900, 0.735), (0.845, 0.668), (0.740, 0.634), (0.655, 0.588), (0.595, 0.515), (0.555, 0.430), (0.525, 0.330), (0.500, 0.20)]
# The white band behind the lips, down to the chin.
COLLAR = [(0.086, 0.668), (0.100, 0.622), (0.126, 0.566), (0.164, 0.508)]


def curve(points, steps=6):
    """A smooth line through the given points (Catmull-Rom)."""
    p = np.asarray(points, float)
    p = np.concatenate([p[:1], p, p[-1:]])
    t = (np.arange(steps) / steps)[:, None]
    line = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3) for a, b, c, e in zip(p, p[1:], p[2:], p[3:])]
    return np.concatenate([*line, p[-2:-1]])


def within(px, py, line):
    """Signed distance to a closed outline, positive inside."""
    inside = np.zeros(np.shape(px), bool)
    for (ax, ay), (bx, by) in zip(line, np.roll(line, -1, axis=0)):
        if ay != by:
            inside ^= ((ay > py) != (by > py)) & (px < (bx - ax) * (py - ay) / (by - ay) + ax)
    distance, _ = paintkit.polyline_distance(px, py, [tuple(p) for p in np.concatenate([line, line[:1]])])
    return np.where(inside, distance, -distance)


def stalk_colours(d, y):
    """Yellow of the tail stalk, which runs forward in a point around the scalpel, and how much of it shows."""
    front = np.interp(y - AXIS, [-0.21, -0.12, -0.075, -0.045, -0.018, 0.0, 0.022, 0.050, 0.085, 0.13, 0.20],
                      [2.42, 2.355, 2.335, 2.285, 2.205, 2.175, 2.215, 2.285, 2.325, 2.315, 2.255])
    lower = step(-0.02, -0.13, y - AXIS)
    colour = mix(np.broadcast_to(np.array(YELLOW, float), (*np.shape(d), 3)), YELLOW_DEEP, 0.75 * lower + 0.25 * step(0.06, 0.15, y - AXIS))
    soft = 0.012 + 0.075 * lower        # crisp above and at the point, fading out below
    return colour, step(-soft, 0.008, d - front)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grain = paintkit.cell_random(xs // 2, ys // 2, 3)

    # Blue: lightest on the upper flank, turning to violet below, with a breath of cloud and the finest grain.
    blue = ramp(t, *BACK_TO_BELLY)
    blue = mix(blue, (112, 124, 250), 0.35 * step(1.5, 2.2, d) * step(0.45, 0.70, t))
    cloud = np.round(noise(d * 5, t * 7, 1) * 4) / 4
    blue *= (1 + 0.045 * (cloud - 0.5) + 0.035 * (grain - 0.5))[..., None]
    # a faint paler line along the middle, that ends in the scalpel
    blue = mix(blue, (150, 180, 255), 0.35 * step(0.022, 0.006, np.abs(y - np.interp(d, [1.55, 2.2], [0.985, AXIS + 0.004]))) * step(1.55, 2.05, d))

    black_area = np.concatenate([curve(MASK), [(-0.3, 0.30), (-0.3, 1.70)]])
    edge = within(d, y, black_area)
    behind = -edge

    # The pale band behind the mask: whitest against the black, dissolving into the blue in small steps.
    width = np.interp(y, [0.74, 0.82, 0.92, 1.08, 1.22, 1.33, 1.40, 1.45], [0.050, 0.060, 0.090, 0.125, 0.120, 0.085, 0.035, 0.0])
    fade = np.clip(1.15 - behind / np.maximum(width, 1e-3) + 0.22 * (grain - 0.5), 0, 1) * (width > 0.002) * (y > 0.70)
    colour = mix(blue, PALE, np.round(fade * 6) / 6 * 0.92)

    # Throat and breast: white, shaded a little towards the belly.
    line = curve(BREAST)
    breast = within(d, y, np.concatenate([line, [(-0.3, 0.10), (-0.3, 0.735)]]))
    white = ramp(t, [0.50, 0.75, 0.90, 1.0], [WHITE, WHITE, (236, 243, 255), (222, 232, 252)])
    white *= (1 + 0.02 * (grain - 0.5))[..., None]
    colour = mix(colour, white, np.round(step(-0.030, 0.012, breast + 0.012 * (grain - 0.5)) * 4) / 4)

    # root of the pectoral fin: an orange crescent with a soft shadow behind it
    root, along = paintkit.polyline_distance(d, y, [(0.690, 0.752), (0.745, 0.738), (0.800, 0.700), (0.838, 0.640)])
    colour = mix(colour, (70, 84, 170), 0.30 * step(0.10, 0.03, np.hypot(d - 0.88, y - 0.70)))
    colour = mix(colour, ORANGE, step(0.027, 0.018, root))
    colour = mix(colour, YELLOW, step(0.010, 0.004, root) * 0.8)

    colour = mix(colour, paint_mask(y, d, k, ring, t, xs, ys, edge, grain), step(-0.0035, 0.0035, edge))
    colour = paint_lips(colour, y, d, k, ring)

    # Tail stalk: yellow, and in it the scalpel that gives surgeonfish their name, folded into its groove.
    yellow, share = stalk_colours(d, y)
    yellow *= (1 + 0.05 * (cloud - 0.5))[..., None]
    colour = mix(colour, yellow, share)
    middle, half = 2.340, 0.088
    height = (y - AXIS + 0.002) / np.maximum(0.0175 * np.sqrt(np.clip(1 - ((d - middle) / half) ** 2, 0, 1)), 1e-3)
    blade = (np.abs(d - middle) < half) & (np.abs(height) < 1)
    groove = (np.abs(d - middle) < half + 0.014) & (np.abs(y - AXIS + 0.002) < 0.028 * np.sqrt(np.clip(1 - ((d - middle) / (half + 0.014)) ** 2, 0, 1)))
    colour = mix(colour, (196, 136, 8), 0.62 * groove)
    colour = np.where(blade[..., None], np.where((height > -0.15)[..., None], (255, 250, 150), (255, 226, 40)), colour)

    # Black where the fin begins.
    rim = 2.588 + 0.35 * (y - AXIS) ** 2
    colour = mix(colour, BLACK, step(-0.004, 0.004, d - rim))
    return colour


def paint_mask(y, d, k, ring, t, xs, ys, edge, grain):
    """The black face: form in a few dark blue-greys, lighter on the snout and the cheek and along the gill cover."""
    lit = 0.30 * step(0.40, 0.05, t)
    lit += 0.50 * step(0.24, 0.05, np.hypot((d - 0.27) * 1.0, (y - 0.86) * 0.62))                     # side of the snout below the eye
    lit += 0.22 * step(0.16, 0.04, np.hypot(d - 0.47, (y - 0.84) * 0.8))                              # cheek
    preopercle, along = paintkit.polyline_distance(d, y, [(0.535, 1.02), (0.530, 0.90), (0.490, 0.80), (0.410, 0.725), (0.320, 0.690)])
    before = d < np.interp(y, [0.69, 0.725, 0.80, 0.90, 1.02], [0.32, 0.410, 0.490, 0.530, 0.535])
    lit += 0.20 * before * step(0.050, 0.012, preopercle) - 0.45 * step(0.013, 0.004, preopercle) * step(0, 0.15, along) * step(1, 0.85, along)
    lit += 0.34 * step(0.012, 0.020, edge) * step(0.050, 0.026, edge) * (y < 1.10) * (d > 0.40)        # the lighter edge of the gill cover
    lit += 0.10 * (np.round(noise(d * 12, y * 12, 5) * 3) / 3 - 0.5) + 0.06 * (grain - 0.5)
    lit -= 0.30 * step(0.165, 0.11, np.hypot(d - EYE["d"], y - EYE["y"])) * (y < EYE["y"])
    colour = mix(np.broadcast_to(np.array(FACE_DARK, float), (*np.shape(d), 3)), FACE_LIT, np.clip(lit, 0, 1))
    # the yellow hem of the gill cover above the pectoral fin
    hem, _ = paintkit.polyline_distance(d, y, [(0.655, 0.905), (0.640, 0.850), (0.608, 0.790), (0.590, 0.765)])
    colour = mix(colour, (206, 184, 60), 0.75 * step(0.0085, 0.0045, hem))
    for at, size in (((0.238, 1.075), 0.011), ((0.262, 1.052), 0.014)):        # nostrils
        colour = mix(colour, (6, 7, 14), 0.9 * (np.hypot(d - at[0], y - at[1]) < size))
    return colour


def collar(d, y):
    distance, _ = paintkit.polyline_distance(d, y, [tuple(p) for p in curve(COLLAR)])
    return distance


def paint_lips(colour, y, d, k, ring):
    """Dark, slightly brown lips and the white band behind them."""
    colour = np.where((collar(d, y) < np.interp(y, [0.51, 0.57, 0.64, 0.690], [0.025, 0.025, 0.023, 0.016]))[..., None], WHITE, colour)
    under = ((k > 5.75) & (d < 0.29) | (y < 0.588) & (d < 0.150)) & (ring >= CORNER_RING)      # below the chin the white runs through to the throat
    colour = np.where(under[..., None], (232, 240, 255), colour)
    lip = (ring < 1) | ((ring < CORNER_RING) & (y < np.interp(d, [0.03, 0.085], [0.668, 0.612])))
    colour = mix(colour, (58, 44, 46), 0.9 * lip * (d < 0.082))
    return mix(colour, (12, 10, 16), 0.7 * (ring < CORNER_RING) * (k > 3.72) * (d < 0.09))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(66, 50, 50), (54, 42, 46), (44, 36, 42), (40, 34, 42)])
    white = (d > np.interp(k, [1.0, 2.0, 3.0, 4.0], [0.084, 0.064, 0.052, 0.050]))
    colour = np.where(white[..., None], ramp(k, [1, 3, 4], [WHITE, WHITE, (230, 239, 255)]), colour)
    return mix(colour, (12, 10, 16), 0.7 * (k < 1.10) * ~white)


def paint_eye(attrs):
    """A black pupil in a brown-orange ring with a fine pale line inside, sunk in the dark of the mask."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.85], [(216, 142, 82), (188, 112, 62), (148, 84, 50)])
    colour = mix(colour, (112, 62, 42), 0.55 * step(0.84, 0.94, radius))
    colour = np.where(((radius > 0.53) & (radius < 0.64))[..., None], (236, 188, 138), colour)
    colour = np.where((radius <= 0.53)[..., None], (8, 9, 18), colour)
    colour = np.where((radius > 0.97)[..., None], (16, 17, 28), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.5, 1.3], [(26, 30, 44), (32, 37, 52), (46, 54, 72), (62, 72, 92)])
    colour = np.where((radius > 1.06)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.020), np.abs(b - 0.022)) < 0.0105)[..., None], (232, 240, 255), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def edge_distance(p, q, rays):
    """Distance from the line that joins the tips of the rays."""
    distance, _ = paintkit.polyline_distance(p, q, [tuple(tip) for _, tip in np.asarray(rays, float)])
    return distance


def paint_dorsal(m, attrs, rays, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: yellow over an orange
    hem at the back, outside a thin black line and a white edge."""
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(250, 196, 12), (255, 216, 22), (255, 224, 34), (250, 210, 24)])
    colour = mix(colour, (236, 194, 14), 0.40 * step(24, 36, place))
    colour *= (1 + 0.05 * (noise(m.position * 60, m.along * 4, 7) - 0.5))[..., None]
    colour = rays_of(m, colour, (222, 170, 8), 0.0046, 0.42, branch=2)
    base = attrs[..., 1] - top(attrs[..., 0])
    colour = mix(colour, ORANGE, 0.65 * step(0.016, 0.008, base) * (attrs[..., 0] < 2.30))
    rim = edge_distance(attrs[..., 0], attrs[..., 1], rays)
    grown = np.interp(place, [0, 1.5, 5, 34, 37], [0.0, 0.4, 1.0, 1.0, 0.6])
    colour = np.where((rim < 0.031 * grown)[..., None], BLACK, colour)
    colour = np.where((rim < 0.0165 * grown)[..., None], (224, 242, 255), colour)
    return colour, (m.cell >= first) & (m.cell <= last) & (m.along <= 1)


def paint_anal(m, attrs, rays):
    """White with a breath of blue between the rays, and a pale blue edge behind a fine darker line."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(196, 208, 244), (226, 234, 254), (240, 246, 255), (232, 240, 255)])
    colour = rays_of(m, colour, (188, 204, 240), 0.0046, 0.55, branch=2, first=2)
    rim = edge_distance(attrs[..., 0], attrs[..., 1], rays)
    colour = np.where((rim < 0.031)[..., None], (128, 158, 226), colour)
    colour = np.where((rim < 0.019)[..., None], (190, 226, 255), colour)
    return colour, m.inside & (m.along <= 1)


def paint_pelvic(m):
    """White, with a pale blue edge in front."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(226, 236, 255), (246, 250, 255), (230, 240, 255)])
    colour = rays_of(m, colour, (188, 206, 242), 0.0050, 0.6, branch=2)
    colour = np.where(((m.cell == 0) & (m.across < 0.45) | (m.along > 0.955))[..., None], (150, 196, 250), colour)
    return colour, m.inside & (m.along <= 1)


def paint_caudal(m, attrs, rays):
    """White panel in a black frame, whose rear band follows the crescent, and outside a white-blue edge."""
    d, y = attrs[..., 0], attrs[..., 1]
    outer = np.abs(y - AXIS)
    rim = edge_distance(d, y, rays)
    half = np.interp(d, [2.57, LENGTH], [0.142, 0.480])       # the upper and lower edge of the fin
    white = ramp(m.along, [0.15, 0.5, 0.75], [(222, 232, 252), (246, 250, 255), (226, 234, 250)])
    white = rays_of(m, white, (182, 194, 222), 0.0046, 0.55, branch=0.45)
    black = mix(np.broadcast_to(np.array(BLACK, float), white.shape), (54, 58, 78), 0.45 * (m.ray < 0.0046) + 0.35 * step(0.6, 0.2, outer / half))
    band = np.interp(outer / half, [0.0, 0.5, 0.8, 1.0], [0.165, 0.150, 0.105, 0.07])      # from the edge to where the panel ends
    panel = np.minimum.reduce([d - (2.705 + 0.30 * outer ** 2), rim - band, (half - outer - np.interp(d, [2.6, 3.1], [0.050, 0.062])) * 0.92])
    jagged = 0.007 * (((m.cell * 2 + (m.across > 0.5)) % 2) - 0.5)      # the band ends in fine teeth on the rays
    colour = mix(black, white, step(-0.004, 0.005, panel + jagged * (rim - band < d - 2.70)))
    colour = np.where((rim < np.interp(outer / half, [0, 0.7, 1.0], [0.030, 0.034, 0.042]))[..., None], (214, 238, 255), colour)
    return colour, m.inside & (m.along <= 1)


def paint_pectoral(m):
    """Clear membrane, painted as the blue that shines through it, between dark rays that are yellow near the root."""
    colour = ramp(m.along, [0.0, 0.10, 0.22, 0.45, 1.0], [(255, 160, 16), (250, 200, 30), (150, 160, 150), (92, 112, 196), (84, 104, 190)])
    ray = ramp(m.along, [0.0, 0.25, 0.50, 0.75, 1.0], [(255, 196, 20), (226, 196, 30), (120, 124, 60), (42, 52, 86), (34, 42, 78)])
    lines = m.ray < np.minimum(0.0062, 0.24 * m.gap)
    colour = mix(colour, ray, 0.85 * lines)
    colour = np.where(((m.cell == 0) & (m.across < 0.42) & (m.along > 0.12) | (m.along > 0.965))[..., None], (34, 42, 78), colour)
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (78, 46, 50), True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m, a: paint_dorsal(m, a, whole, 0, SHARED), "dorsal_2": lambda m, a: paint_dorsal(m, a, whole, SHARED, len(whole)),
                "anal": lambda m, a: paint_anal(m, a, parts["anal"].rays), "pelvic": lambda m, a: paint_pelvic(m),
                "caudal": lambda m, a: paint_caudal(m, a, parts["caudal"].rays), "pectoral": lambda m, a: paint_pectoral(m)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays), attrs)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.66
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the body hardly moves, the fish breathes.
    idle = animkit.Clip(2.8, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 0.9, 50), ("tail", 2.0, 100), ("caudal_fin", 3.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 12 * animkit.sine(phase, 4, l)), s * (-10 + 14 * animkit.sine(phase, 4, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-3 + 3 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the pectoral fins are the engine. Both beat up and down together like wings, twice a
    # second, swept forward on the downstroke. The body stays stiff and lifts a little with every
    # stroke; the tail only trails, once for two strokes.
    swim = animkit.Clip(2.0, 64)
    animkit.yaw_wave(swim, [("body", -0.4, 0), ("rear", 0.9, 50), ("tail", 2.6, 105), ("caudal_fin", 4.8, 165)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (-26 + 13 * animkit.sine(phase, 4, 90)), s * (-22 + 38 * animkit.sine(phase, 4))))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    swim.track("root", "position", lambda phase: (0, 0.014 * animkit.sine(phase, 4, 100), 0))
    fold_dorsal(swim, 0.035, 0.030)
    clips["swim"] = swim

    # Fleeing: now the tail does the work. Dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 23, 0)).hold(f"pectoral_{side}", "position", (-sign * 0.020, 0, 0))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 7, sign * 6))
    fold_dorsal(dart, 0.075, 0.085)
    dart.hold("anal_fin", "position", (0, 0.05, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.64 + 0.20 * max(0.0, -curl(phase)), 0))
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
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
