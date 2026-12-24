"""Longfin batfish (Platax teira), adult: model, texture and animations.

    python tools/species/longfin_batfish.py            writes the asset files
    python tools/species/longfin_batfish.py --layout   writes a texture that shows the layout instead

40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to the end of the tail.
Lengths below are `d`, units behind the tip of the snout; heights in the tables are `h` above the middle of
the tail stalk, which lies `AXIS_Y` above the entity's origin. Proportions are measured from a photograph
exactly from the side: with its fins the adult is a little higher than long, without them 73 % of its length.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "longfin_batfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 41        # texels per unit
EYE_DENSITY = 74
LENGTH = 6.4
AXIS_Y = 2.95       # the tip of the anal fin is at the entity's feet


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. Dorsal and anal fin stand on it as sheets.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, -0.350, -0.500, 0.100),
    (0.05, -0.210, -0.610, 0.145),
    (0.10, 0.200, -0.720, 0.180),
    (0.18, 0.620, -0.860, 0.216),
    (0.27, 0.920, -0.985, 0.250),
    (0.40, 1.160, -1.120, 0.290),
    (0.60, 1.460, -1.310, 0.338),
    (0.85, 1.740, -1.480, 0.384),
    (1.10, 1.960, -1.600, 0.418),
    (1.40, 2.170, -1.680, 0.446),
    (1.80, 2.400, -1.725, 0.462),
    (2.20, 2.590, -1.800, 0.456),
    (2.60, 2.690, -1.900, 0.436),
    (3.00, 2.640, -1.970, 0.402),
    (3.40, 2.440, -1.955, 0.354),
    (3.80, 2.070, -1.770, 0.300),
    (4.20, 1.550, -1.390, 0.246),
    (4.60, 0.980, -0.890, 0.196),
    (4.85, 0.640, -0.540, 0.165),
    (5.05, 0.440, -0.370, 0.138),
    (5.22, 0.410, -0.350, 0.110),
    (5.36, 0.460, -0.400, 0.075),
])
MOUTH_CORNER = 0.24
JOINTS = (3.70, 4.85, 5.22)       # body | rear | tail | caudal fin
AXIS = AXIS_Y + 0.030             # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.15, 0.030), (0.45, 0.145), (0.80, 0.325), (1.00, 0.565), (0.86, 0.775), (0.43, 0.940)]
REAR_SHAPE = [(0.13, 0.045), (0.44, 0.185), (0.82, 0.350), (1.00, 0.54), (0.80, 0.74), (0.28, 0.930)]
TAIL_SHAPE = [(0.42, 0.060), (0.78, 0.180), (0.97, 0.340), (1.00, 0.50), (0.94, 0.67), (0.58, 0.880)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.040, 0.046, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return AXIS_Y + OUTLINE("top", d)


def bot(d):
    return AXIS_Y + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the very front, sloping down a little."""
    return AXIS_Y - 0.440 - d * 0.090 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def between(a, b, share):
    return [tuple((1 - share) * np.array(p) + share * np.array(q)) for p, q in zip(a, b)]


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.94 * w, b + 0.45 * (m - b), z(d)), (0.60 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.12], [0.050, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.030), (0.76, 0.190), (0.96, 0.46), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # Between these two rings the eye sits on the flat upper side of the cheek.
    muzzle = section([0.46, 0.44, 0.40, 0.37, 0.38, 0.40, 0.42, 0.44], [(0.34, 0.030), (0.72, 0.150), (0.96, 0.345), (1.0, 0.585), (0.88, 0.79), (0.50, 0.95)])
    cheek = section([0.98, 0.96, 0.92, 0.88, 0.86, 0.76, 0.70, 0.68], [(0.26, 0.030), (0.60, 0.150), (0.92, 0.400), (1.0, 0.590), (0.89, 0.79), (0.50, 0.95)])
    # The edge of the gill cover bulges back above the pectoral fin and runs far forward to the throat.
    gill = section([1.42, 1.42, 1.40, 1.38, 1.55, 1.30, 1.06, 1.04], [(0.22, 0.028), (0.52, 0.140), (0.85, 0.385), (1.0, 0.600), (0.90, 0.790), (0.50, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.006, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.03
    fork[:, 2] += (0.10, 0.12, 0.15, 0.17, 0.18, 0.17, 0.13, 0.10)
    lip = snout(0.05, [(0.48, 0.05), (0.82, 0.24), (0.99, 0.58)])
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.11, [(0.46, 0.05), (0.80, 0.24), (0.96, 0.56)]),
        corner,
        muzzle,
        cheek,
        gill,
        shoulder,
        section([2.02, 2.02, 2.02, 2.02, 2.02, 1.98, 1.90, 1.86], BODY_SHAPE),
        section(2.60, BODY_SHAPE),
        section(3.18, between(BODY_SHAPE, REAR_SHAPE, 0.5)),
        section(JOINTS[0], REAR_SHAPE),
        section(4.28, REAR_SHAPE),
        section(JOINTS[1], between(REAR_SHAPE, TAIL_SHAPE, 0.6)),
        section(5.05, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 11, 13, 15
EYE = dict(d=0.610, y=AXIS_Y + 0.115, radius=0.158)
SOCKET = 1.22    # the raised rim of the socket reaches this far beyond the eye
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (232, 2), "anal": (392, 2), "caudal": (392, 118), "pectoral": (450, 120), "pelvic": (232, 162),
          "eye": (232, 192), "jaw": (268, 192), "mouth": (300, 192), "gills": (308, 192), "throat": (316, 192)}
PATCH = 6      # side of the plain patches for the inside of the mouth and the gill slit

# Outer edges of the two great fins, as (d, h): up along the spines to the rounded point, and down the hind edge.
CREST = [(1.78, 2.39), (2.00, 2.53), (2.20, 2.66), (2.50, 2.92), (2.80, 3.16), (3.10, 3.37), (3.50, 3.63), (3.80, 3.78), (4.08, 3.87)]
DORSAL_HIND = [(4.08, 3.87), (4.24, 3.86), (4.50, 3.65), (4.80, 3.38), (5.02, 3.08), (5.15, 2.70), (5.25, 2.30), (5.31, 1.90), (5.35, 1.45), (5.33, 1.05), (5.25, 0.72), (5.12, 0.49), (5.00, 0.40)]
KEEL = [(2.86, -1.98), (3.20, -2.11), (3.60, -2.28), (4.00, -2.50), (4.40, -2.71), (4.70, -2.86), (4.95, -2.92)]
ANAL_HIND = [(4.95, -2.92), (5.20, -2.86), (5.40, -2.71), (5.47, -2.46), (5.49, -2.10), (5.47, -1.70), (5.40, -1.31), (5.29, -0.95), (5.15, -0.58), (5.02, -0.34)]


class Sheet(Fin):
    """A fin whose few faces are given outright, in the plane (d, h) of the fish. They reach a little beyond the
    outline, which the alpha of the texture cuts out. Its rays only serve the painter."""

    def __init__(self, patches, rays):
        self.patches = [[(d, AXIS_Y + h) for d, h in patch] for patch in patches]
        self.rays = np.asarray(rays, float)
        every = np.concatenate(self.patches)
        self.low, self.high = every.min(axis=0), every.max(axis=0)
        self.used = range(len(patches))

    def quads(self):
        yield from (self.patches[i] for i in self.used)


def along_line(points, share):
    """Points at the given shares of the length of a line."""
    points = np.asarray(points, float)
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    return np.stack([np.interp(np.asarray(share) * way[-1], way, points[:, i]) for i in range(2)], axis=1)


def sweep(*stretches):
    """Rays in stretches of (line of their bases, line of their tips, number)."""
    bases, tips = (np.concatenate([along_line(stretch[i], np.linspace(0, 1, stretch[2] + 1))[:stretch[2]] for stretch in stretches] + [[stretches[-1][i][-1]]]) for i in (0, 1))
    return [((b[0], AXIS_Y + b[1]), (t[0], AXIS_Y + t[1])) for b, t in zip(bases, tips)]


DORSAL_FRONT = 3    # so many of the patches move with the body, the others with the rear; they meet on its hinge


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = [[(1.70, 2.12), (2.25, 2.40), (2.25, 2.74), (1.70, 2.36)], [(2.25, 2.40), (3.00, 2.40), (3.00, 3.35), (2.25, 2.74)], [(3.00, 2.40), (3.72, 1.95), (3.72, 3.80), (3.00, 3.35)],
              [(3.68, 1.95), (4.25, 1.22), (4.30, 3.93), (3.68, 3.78)], [(4.25, 1.22), (4.65, 0.62), (5.11, 3.14), (4.30, 3.93)],
              [(4.65, 0.62), (4.90, 0.22), (5.42, 1.50), (5.11, 3.14)], [(4.90, 0.22), (5.12, 0.34), (5.36, 0.78), (5.42, 1.50)]]
    anal = [[(2.80, -1.72), (3.50, -1.66), (3.50, -2.27), (2.80, -1.99)], [(3.50, -1.66), (4.10, -1.20), (4.20, -2.67), (3.50, -2.27)],
            [(4.10, -1.20), (4.55, -0.65), (4.95, -3.00), (4.20, -2.67)], [(4.55, -0.65), (4.85, -0.24), (5.53, -2.75), (4.95, -3.00)],
            [(4.85, -0.24), (5.10, -0.22), (5.55, -1.70), (5.53, -2.75)]]
    spread = np.linspace(-1, 1, 19)     # a broad fan with an almost straight hind edge, faintly bulging in the middle
    far = np.interp(spread, [-1.0, -0.8, -0.45, 0, 0.45, 0.8, 1.0], [6.130, 6.255, 6.350, LENGTH, 6.360, 6.275, 6.180])
    wide = np.interp(spread, [-1.0, -0.8, -0.45, 0, 0.45, 0.8, 1.0], [-1.640, -1.240, -0.660, 0, 0.640, 1.190, 1.520])
    caudal = [((5.27 + 0.04 * (1 - abs(t)), AXIS + 0.390 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # a short, rounded fan, longest near its upper edge
        length = np.interp(t, [-1, -0.6, 0, 0.5, 0.85, 1], [0.42, 0.66, 0.860, 0.960, 0.960, 0.86])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-42, -4, 26]))
        base = np.array([0.02 * t, 0.150 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.50, 0.150), (0.86, 0.200), (1.22, 0.180), (1.58, 0.105), (1.86, 0.000), (1.55, -0.120), (1.15, -0.175), (0.70, -0.165)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.070, -0.080, 8), pelvic_tips)]
    return {
        "dorsal": Sheet(dorsal, sweep(([(1.95, 2.38), (2.55, 2.60)], CREST, 6), ([(2.55, 2.60), (3.10, 2.50), (3.60, 2.15), (4.20, 1.45), (4.70, 0.76), (4.98, 0.38)], DORSAL_HIND, 28))),
        "anal": Sheet(anal, sweep(([(2.95, -1.88), (3.35, -1.88)], KEEL, 5), ([(3.35, -1.88), (4.00, -1.50), (4.50, -0.95), (5.00, -0.32)], ANAL_HIND, 21))),
        "caudal": Fin(caudal, [0, 4, 9, 14, 18], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.06),
        "pelvic": Fin(pelvic, [0, 2, 4, 7], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.405, AXIS_Y - 0.600, z(1.63)])
PECTORAL_ALONG = unit([0.40, 0.24, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.130, AXIS_Y - 1.575, z(1.45)])
PELVIC_ALONG = unit([0.15, -0.36, 0.93])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [-0.42, 0.90, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline share one grid."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS_Y, 0))
    body = model.bone("body", "root", (0, AXIS_Y, z(2.3)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, mouth(0.27) - 0.04, z(0.27)))
    model.bone("dorsal_fin_1", "body", (0, float(top(2.0)), z(2.0)))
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
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == CORNER_RING - 1 and k >= 4:  # back of the mouth; its rim shows behind the chin when the jaw drops
            x, y = LAYOUT["throat"]
            uv = [(x + 1.5 + 3 * (a[3] - k), y + 1 + (PATCH - 2) * (a[4] - i) * (a[3] > WIDEST)) for a in attrs]
            mesh.add(points, uv, inside=(0, AXIS_Y + 0.4, z(0.1)), island="mouth")
        elif i < CORNER_RING and k >= 4:    # palate
            if k == 4:                      # one face from side to middle is enough
                across = [loft.rings[a][b] * (side, 1, 1) for a, b in ((i, 4), (i + 1, 4), (i + 1, 7), (i, 7))]
                mesh.add(across, patch("mouth", 4), inside=(0, AXIS_Y + 0.3, z(0.1)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            if k in (3, 4, 5):
                mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.95, 1) + centre - (0, 0, 0.13), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # the narrow back and belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.030):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.020, 0.97, tongue=0.002), jaw_ring(0.110, 1.02) - (0, 0.004, 0), jaw_ring(0.285, 1.03) - (0, 0.014, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, AXIS_Y - 0.55, z(0.25)), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    dorsal = parts["dorsal"]
    for bone, used in (("dorsal_fin_1", range(DORSAL_FRONT)), ("dorsal_fin_2", range(DORSAL_FRONT, len(dorsal.patches)))):
        dorsal.used = used
        dorsal.add_to(model.mesh(bone), corner=on_grid("dorsal", dorsal), island="dorsal", **midline)
    for name, bone in (("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.020)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a
    flat square that stands for the right one from afar."""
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

    foot, dome = circle(SOCKET, -0.014), circle(0.76, 0.050)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.030)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. The coat is a function of the place on the side view, (d, h). Trunk and fins both ask it, so
# the bars run on from one into the other wherever the mesh or its bones end.

BRIGHT = (243, 254, 253)
BAR, BAR_DARK = (134, 127, 112), (92, 83, 72)
TAN, OLIVE = (234, 222, 172), (178, 164, 98)
YELLOW, GOLD = (238, 200, 44), (206, 166, 32)
BLACK = (26, 25, 27)
MOUTH_LINE = (74, 68, 66)

# The dark bars, as their front and hind edges by height, from below upwards.
EYE_BAR = ([-1.50, -1.10, -0.70, -0.30, 0.10, 0.50, 1.00, 1.45, 1.75],
           [0.62, 0.46, 0.42, 0.42, 0.36, 0.31, 0.33, 0.42, 0.60],
           [1.12, 0.92, 0.77, 0.74, 0.72, 0.65, 0.67, 0.76, 0.90])
SECOND_BAR = ([-1.75, -1.20, -0.70, -0.30, 0.10, 0.50, 1.00, 1.60, 2.20, 2.80],
              [1.70, 1.66, 1.62, 1.52, 1.40, 1.27, 1.29, 1.36, 1.56, 1.80],
              [2.75, 2.68, 2.50, 2.32, 2.18, 2.08, 2.05, 2.12, 2.24, 2.42])
THIRD_BAR = ([-1.25, -0.80, -0.30, 0.20, 0.80, 1.40, 2.00, 2.60, 3.30],
             [3.02, 2.99, 2.90, 2.82, 2.74, 2.69, 2.66, 2.76, 3.05],
             [3.18, 3.30, 3.40, 3.42, 3.40, 3.32, 3.22, 3.26, 3.50])


def bar(d, h, edges, soft, fade=None):
    """How far a place lies in a bar with soft edges, 0..1; `fade` is the softness of the hind edge if it differs."""
    height, front, hind = edges
    fade = fade or soft
    return step(-soft, soft, d - np.interp(h, height, front)) * step(-fade, fade, np.interp(h, height, hind) - d)


def coat(d, h):
    """Colour of the trunk and the great fins at a place of the side view: bright silver with three smoky bars."""
    cloud = noise(d * 2.0, h * 2.0, 11) - 0.5
    grain = noise(d * 9, h * 16, 12) - 0.5
    colour = ramp(h + 0.20 * cloud, [-2.4, -1.5, -0.6, 0.5, 1.6, 2.6, 3.6],
                  [(244, 240, 218), (250, 250, 238), (243, 247, 241), (232, 238, 234), (222, 229, 226), (208, 214, 210), (178, 180, 172)])
    # The bright bands in front of and behind the second bar, and the white cheek.
    band = np.maximum(step(1.75, 1.05, d + 0.25 * np.maximum(-h - 0.5, 0)) * step(0.05, 0.5, d), step(1.9, 2.3, d) * step(3.0, 2.6, d) * step(-2.0, -1.0, h))
    colour = mix(colour, BRIGHT, 0.85 * band)
    # A smoky shade behind the third bar, which rises into the dorsal fin and thins out towards the belly.
    smoke = step(3.05, 3.75, d + 0.2 * cloud) * step(-1.5, 1.5, h)
    colour = mix(colour, (170, 165, 148), 0.62 * smoke)
    colour = mix(colour, (206, 200, 174), 0.45 * step(3.4, 4.6, d) * step(-0.4, -1.8, h))
    # The bars.
    shade = 1 - 0.30 * step(0.4, 2.4, h)
    colour = mix(colour, BAR, (0.80 + 0.2 * cloud) * bar(d, h, SECOND_BAR, 0.10) * shade * step(-1.10, -0.40, h))
    colour = mix(colour, BAR_DARK, (0.74 + 0.2 * cloud) * bar(d, h, THIRD_BAR, 0.10, 0.26) * step(-1.25, -0.2, h) * (1 - 0.35 * step(1.4, 3.0, h)))
    # Below the pectoral fin the second bar turns to a warm tan, the breast to pale yellow.
    colour = mix(colour, TAN, 0.80 * bar(d, h, SECOND_BAR, 0.14) * step(-0.45, -0.95, h))
    colour = mix(colour, (226, 206, 92), 0.55 * step(-1.42, -1.72, h) * step(0.9, 1.4, d) * step(3.2, 2.5, d))
    # The marks of the species: a black blotch below the pectoral fin and a long one at the foot of the anal fin.
    ragged = 0.12 * (noise(d * 12, h * 12, 21) - 0.5)
    blotch = np.hypot((d - 2.47) / 0.290, (h + 1.27) / 0.260) + 2.2 * ragged
    colour = mix(colour, OLIVE, 0.65 * step(1.40, 1.0, blotch))
    colour = mix(colour, BLACK, step(1.10, 0.92, blotch))
    along, across = (h + 1.63) * 0.97 + (d - 2.95) * 0.25, (d - 2.95) * 0.97 - (h + 1.63) * 0.25
    second = np.hypot(along / 0.215, across / 0.082) + 2.0 * ragged
    colour = mix(colour, OLIVE, 0.50 * step(1.6, 1.0, second))
    colour = mix(colour, (62, 54, 38), step(1.20, 0.80, second))
    # The lateral line: a faint row of pores that arches high over the pectoral fin.
    line = np.interp(d, [1.42, 1.70, 2.10, 2.60, 3.10, 3.80, 4.60, 5.20], [0.55, 0.90, 1.12, 1.17, 1.06, 0.68, 0.22, 0.05])
    pore = (np.abs(h - line) < 0.6 / DENSITY) & (d > 1.42) & (d < 5.2) & (np.mod(np.floor(d * DENSITY), 3) < 2)
    colour = mix(colour, (120, 122, 118), 0.30 * pore)
    # Fine scales, just visible: they glint in rows.
    row = 0.5 * (np.floor(d * DENSITY / 3) % 2)
    glint = np.abs(np.mod(h * DENSITY / 4 + row, 1.0) - 0.5) < 0.25
    return colour * (0.975 + 0.035 * glint + 0.07 * grain)[..., None]


# The edge of the gill cover by height, and the crease of the cheek in front of it.
CREASE = ([-0.86, -0.72, -0.50, -0.20, 0.00], [0.86, 0.99, 1.06, 1.06, 1.04])


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS_Y
    colour = coat(d, h)
    head = paint_head(d, h, colour, ring, k)
    colour = np.where((ring < GILL_RING + 0.5)[..., None], head, colour)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.04, 0.15, 0.34, 0.55, 0.75, 0.90, 1.0], [0.80, 0.90, 1.00, 1.04, 1.04, 1.03, 1.02, 1.02])
    form = form * (1 - 0.16 * step(0.16, 0.06, t) * step(4.3, 4.8, d))      # the top of the stalk, which catches the light
    form = form * (1 + 0.07 * step(0.72, 0.85, t) * step(2.8, 3.4, d))     # and the slope above the anal fin, which gets none
    colour = colour * form[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.30 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (ring > GILL_RING) * step(2.9, 3.7, k) * step(5.6, 4.8, k))[..., None]
    colour = mix(colour, (150, 154, 150), 0.40 * step(5.05, 5.4, d))
    return paint_mouth(colour, y, d, ring)


def paint_head(d, h, colour, ring, k):
    """The white face with the first bar through the eye: smoky above it, olive below."""
    cloud = noise(d * 4, h * 4, 44) - 0.5
    colour = mix(colour, (186, 194, 200), 0.55 * step(0.42, 0.18, d) * step(-0.35, 0.1, h))     # bluish grey forehead and snout
    inside = bar(d, h, EYE_BAR, 0.065)
    colour = mix(colour, BAR_DARK, (0.88 + 0.2 * cloud) * inside * step(-0.05, 0.20, h) * (1 - 0.30 * step(0.9, 1.7, h)))
    colour = mix(colour, (172, 164, 118), (0.68 + 0.2 * cloud) * inside * step(0.20, -0.05, h) * (1 - 0.45 * step(-0.6, -1.3, h)))
    crease = d - np.interp(h, *CREASE)
    colour = mix(colour, (168, 178, 182), 0.60 * (np.abs(crease) < 0.012) * (h > -0.86) * (h < -0.02))
    # the lower edge of the cheek, two fine folds towards the throat
    for shift in (0.0, -0.17):
        fold = np.abs(h - np.interp(d, [0.45, 0.70, 0.95, 1.25], [-0.80, -0.905, -0.90, -0.78]) - shift) < 0.013
        colour = mix(colour, (160, 162, 148), 0.40 * fold * (d > 0.45) * (d < 0.95))
    # the free edge of the gill cover: a pale seam before the shadow
    colour = mix(colour, (92, 90, 84), 0.55 * step(GILL_RING - 0.10, GILL_RING, ring) * step(3.0, 3.35, k) * step(4.3, 3.9, k))
    # nostril
    return np.where((np.hypot(d - 0.275, h - 0.06) < 0.024)[..., None], (112, 118, 122), colour)


def paint_mouth(colour, y, d, ring):
    """Pale lips round a small mouth, and the fold that runs down from the upper lip."""
    h, cleft = y - AXIS_Y, mouth(d)
    lips = step(0.28, 0.20, d) * step(0.15, 0.07, np.abs(y - cleft)) * (ring < CORNER_RING + 0.5)
    colour = mix(colour, (232, 214, 204), 0.60 * lips)
    fold = np.abs(h - np.interp(d, [0.08, 0.20, 0.36], [-0.245, -0.285, -0.395])) < 0.015
    colour = mix(colour, (150, 156, 156), 0.55 * fold * (d < 0.36) * (d > 0.05))
    return mix(colour, MOUTH_LINE, 0.90 * (d < MOUTH_CORNER + 0.03) * (y > cleft - 0.016) * (y < cleft + 0.022))


def paint_jaw(attrs):
    k = attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 3.0, 4.0], [(226, 218, 212), (232, 236, 238), (222, 228, 230), (206, 212, 214)])
    return mix(colour, MOUTH_LINE, 0.55 * (k < 1.06))


def paint_eye(attrs):
    """A black pupil in a thin golden ring; the iris is dark above and below, where the bar crosses it, and silver in front."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.55, 0.80, 1.0], [(96, 90, 78), (74, 70, 64), (60, 57, 54)])
    colour = mix(colour, (190, 202, 206), 0.80 * step(-0.35, -0.70, a - 0.25 * b) * (radius < 1.0))
    outside = np.where((b > -0.1)[..., None], (88, 85, 80), (150, 148, 126))
    outside = np.where((a < -0.75)[..., None], (170, 178, 180), outside)
    colour = np.where((radius > 1.0)[..., None], outside, colour)
    colour = np.where((radius <= 0.59)[..., None], (232, 214, 158), colour)
    colour = np.where((radius <= 0.48)[..., None], (13, 14, 19), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.115)[..., None], (232, 240, 246), colour)


def within(p, h, corners):
    """Which points lie inside a polygon."""
    inside = np.zeros(np.shape(p), bool)
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        if ay != by:
            inside ^= ((ay > h) != (by > h)) & (p < ax + (h - ay) * (bx - ax) / (by - ay))
    return inside


def scalloped(m, depth):
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * np.clip(m.across, 0, 1)))


def blade(p, h, m, front, hind, root):
    """What both great fins share: the coat runs on over them and grows dusky between the rays; the hind edge is black."""
    colour = coat(p, h)
    away = step(0.10, 0.70, m.along)
    colour = mix(colour, (168, 166, 150), 0.40 * away)
    dark = (np.abs(np.mod(m.position * (m.count - 1), 1.0) - 0.5) < 0.24) & (m.cell >= 0)
    colour = mix(colour, (96, 94, 84), 0.24 * away * dark)
    colour = mix(colour, (222, 222, 206), 0.16 * away * ~dark)
    edge = paintkit.polyline_distance(p, h, hind)[0]
    colour = mix(colour, (74, 72, 66), 0.55 * step(0.34, 0.08, edge))
    colour = mix(colour, BLACK, step(0.090, 0.055, edge))
    return colour, within(p, h, [*front, *hind[1:], *root])


def paint_dorsal(p, q, m):
    h = q - AXIS_Y
    colour, alpha = blade(p, h, m, CREST, DORSAL_HIND, [(4.80, 0.10), (4.10, 0.90), (3.50, 1.70), (2.90, 2.20), (1.60, 1.95)])
    spine = paintkit.polyline_distance(p, h, CREST)[0]
    return mix(colour, (112, 106, 90), 0.60 * step(0.07, 0.03, spine)), alpha


def paint_anal(p, q, m):
    """Its front edge is yellow and turns dark brown towards the point."""
    h = q - AXIS_Y
    colour, alpha = blade(p, h, m, KEEL, ANAL_HIND, [(4.80, 0.0), (4.30, -0.80), (3.70, -1.40), (2.70, -1.60)])
    keel = paintkit.polyline_distance(p, h, KEEL)[0]
    hue = ramp(p, [2.8, 3.5, 4.1, 4.8], [(226, 200, 84), (196, 168, 70), (110, 92, 52), (58, 50, 40)])
    return mix(colour, hue, np.interp(p, [2.8, 4.0, 4.8], [0.75, 0.85, 0.95]) * step(np.interp(p, [2.8, 4.0, 5.0], [0.07, 0.12, 0.22]), 0.03, keel)), alpha


def paint_caudal(p, q, m):
    """Pale grey with fine rays, a smoky band across the root and a broad black hind edge."""
    colour = ramp(m.along, [0.0, 0.10, 0.22, 0.45, 0.80], [(206, 208, 198), (150, 149, 138), (162, 162, 150), (222, 225, 210), (208, 210, 192)])
    dark = np.abs(m.across - 0.5) < 0.24
    colour = mix(colour, (120, 119, 106), 0.26 * dark * step(0.05, 0.35, m.along))
    rays = fins()["caudal"].rays
    edge = paintkit.polyline_distance(p, q, rays[:, 1])[0]
    colour = mix(colour, (92, 92, 82), 0.60 * step(0.40, 0.18, edge))
    broad = np.interp(np.abs(m.position - 0.5), [0.0, 0.3, 0.5], [0.200, 0.175, 0.105])
    return mix(colour, BLACK, step(broad + 0.02, broad - 0.03, edge)), scalloped(m, 0.012)


def paint_pectoral(p, q, m):
    """Yellow, dusky between the rays near the root, on a pale fleshy base."""
    colour = ramp(m.along, [0.0, 0.30, 0.55, 1.0], [(150, 138, 76), (160, 144, 58), (216, 184, 52), YELLOW])
    colour = mix(colour, (112, 102, 58), 0.40 * (np.abs(m.across - 0.5) < 0.25) * step(0.75, 0.35, m.along))
    colour = np.where((p < 0.165 - 0.7 * q * q)[..., None], (206, 196, 178), colour)
    return colour, scalloped(m, 0.03)


def paint_pelvic(p, q, m):
    """Golden yellow, with darker membranes and a dusky point."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(232, 200, 60), YELLOW, (214, 172, 36)])
    colour = mix(colour, GOLD, 0.60 * (np.abs(m.across - 0.5) < 0.25))
    return mix(colour, (150, 122, 36), 0.45 * step(1.45, 1.85, p)), scalloped(m, 0.03)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs[mask][:, None])[:, 0]        # only the texels in use
        alpha |= mask
    for name, plain in (("mouth", (176, 126, 120)), ("gills", (118, 110, 100)), ("throat", (208, 212, 210))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["throat"]     # from the lining of the mouth to the skin under the chin
    colour[y:y + PATCH // 2, x:x + PATCH] = (176, 126, 120)
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("dorsal", paint_dorsal), ("anal", paint_anal), ("caudal", paint_caudal), ("pectoral", paint_pectoral), ("pelvic", paint_pelvic)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[mask][:, None, 0], attrs[mask][:, None, 1]
        fin_colour, fin_alpha = painter(p, q, paintkit.FinMap(p, q, parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[:, 0], fin_alpha[:, 0]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn without a pause, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.0, 50), ("tail", 2.8, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 20 * animkit.sine(phase, 3, l)), s * 11 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (-7 + 3 * animkit.sine(phase, 1, l), 0, s * (3 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.2 * animkit.sine(phase, 1, 130), 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.2 * animkit.sine(phase, 1, 140), 0))
    idle.track("root", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the stiff disc hardly moves, the stalk and the broad tail beat calmly, the pectoral fins row along.
    swim = animkit.Clip(0.6, 16)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 2.4, 50), ("tail", 6.5, 105), ("caudal_fin", 11.0, 160), ("dorsal_fin_2", 1.4, 120), ("anal_fin", 1.4, 130)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 40)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 15 * animkit.sine(phase, 1, l)), s * 9 * animkit.sine(phase, 1, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (1.5 * animkit.sine(phase, 1, l), 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, paired fins pressed on. The scaled dorsal fin cannot fold away; it only settles.
    dart = animkit.Clip(0.18, 8)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 6.0, 50), ("tail", 14.0, 105), ("caudal_fin", 19.0, 165), ("dorsal_fin_2", 1.6, 130), ("anal_fin", 1.6, 130)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 16, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (7, sign * 4, sign * 3))
    dart.hold("dorsal_fin_1", "position", (0, -0.05, 0)).hold("dorsal_fin_2", "position", (0, -0.05, 0)).hold("anal_fin", "position", (0, 0.05, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap back,
    # then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.48 - AXIS_Y + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -12), ("tail", -17), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 6 * max(0.0, curl(phase))), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
