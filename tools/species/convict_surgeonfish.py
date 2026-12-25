"""Convict surgeonfish (Acanthurus triostegus): model, texture and animations.

    python tools/species/convict_surgeonfish.py            writes the asset files
    python tools/species/convict_surgeonfish.py --layout   writes a texture that shows the layout instead

An adult of 17 cm total length at real size: 16 units to the block, so 2.72 units from the snout to
the tips of the tail fin. Lengths below are `d`, units behind the tip of the snout; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish
exactly from the side: the body without fins is 44 % of the total length deep, the tail stalk 8 %, its
narrowest place lies at 78 %, the eye sits at 17 % and high up. Fin rays: dorsal IX, 24; anal III, 21.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "convict_surgeonfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 120       # texels per unit: the widest bar is twelve texels
EYE_DENSITY = 160
LENGTH = 2.72


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.705, 0.628, 0.036),
    (0.04, 0.752, 0.600, 0.056),
    (0.075, 0.790, 0.582, 0.069),
    (0.11, 0.832, 0.570, 0.078),
    (0.15, 0.880, 0.556, 0.088),
    (0.24, 1.000, 0.514, 0.105),
    (0.33, 1.110, 0.460, 0.120),
    (0.45, 1.232, 0.388, 0.138),
    (0.57, 1.325, 0.315, 0.153),
    (0.72, 1.394, 0.246, 0.168),
    (0.90, 1.420, 0.207, 0.180),
    (1.14, 1.394, 0.200, 0.184),
    (1.35, 1.334, 0.213, 0.178),
    (1.55, 1.250, 0.248, 0.160),
    (1.70, 1.164, 0.300, 0.140),
    (1.82, 1.068, 0.358, 0.118),
    (1.94, 0.938, 0.432, 0.092),
    (2.04, 0.808, 0.500, 0.068),
    (2.11, 0.752, 0.525, 0.050),
    (2.18, 0.750, 0.524, 0.018),
    (2.32, 0.750, 0.524, 0.016),
])
MOUTH_CORNER = 0.10
JOINTS = (1.40, 1.93, 2.18)       # body | rear | tail | caudal fin
AXIS = 0.637                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.30, 0.026), (0.61, 0.100), (0.86, 0.235), (1.00, 0.52), (0.90, 0.77), (0.50, 0.945)]
REAR_SHAPE = [(0.33, 0.035), (0.66, 0.120), (0.89, 0.26), (1.00, 0.51), (0.89, 0.75), (0.51, 0.935)]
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
    """Height of the line where the jaws meet: a tiny mouth at the tip of the snout, sloping down a little."""
    return 0.664 - d * 0.24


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
                     (0.6 * w, m - 0.001, z(d)), (0.3 * w, m - 0.002, z(d)), (0, m - 0.002, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.055], [0.021, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.36, 0.02), (0.68, 0.075), (0.88, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # Between the points 3 and 4 the head has one flat face from in front of the eye to behind it, on
    # which the eye sits. Below it the rings sweep forward, as the gill cover of a surgeonfish does.
    face = section([0.31, 0.31, 0.31, 0.315, 0.325, 0.285, 0.250, 0.235], [(0.32, 0.012), (0.60, 0.032), (0.81, 0.070), (1.0, 0.50), (0.92, 0.76), (0.52, 0.93)])
    cheek = section([0.45, 0.45, 0.47, 0.570, 0.590, 0.400, 0.330, 0.310], [(0.32, 0.018), (0.62, 0.056), (0.84, 0.122), (1.0, 0.51), (0.92, 0.76), (0.52, 0.93)])
    edge, shape = np.array([0.61, 0.61, 0.62, 0.670, 0.700, 0.560, 0.470, 0.45]), [(0.30, 0.022), (0.61, 0.074), (0.85, 0.160), (1.0, 0.52), (0.91, 0.76), (0.49, 0.925)]
    gill = section(edge, shape)
    crease = section(edge + (0.13, 0.13, 0.12, 0.070, 0.028, 0.028, 0.03, 0.035), shape) * np.array([1, 1, 1, 1, 0.94, 0.92, 0.96, 1])[:, None] ** (1, 0, 0)     # the skin behind the cover lies deeper
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], END_SHAPE) * (0.35, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += 0.07 - 0.015 * ((fork[:, 1] - AXIS) / 0.106) ** 2      # a round edge, not a block
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.032, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.729, z(0.010)), (0.028, 0.724, z(0.013)), (0.046, 0.711, z(0.020)), (0.056, mouth(0.032) + 0.036, z(0.032))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        corner,
        face,
        cheek,
        gill,
        crease,
        section([0.93, 0.93, 0.93, 0.92, 0.90, 0.82, 0.76, 0.74], BODY_SHAPE),
        section([1.17, 1.17, 1.17, 1.17, 1.16, 1.14, 1.12, 1.11], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.69, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.075, TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        fork,
    ]


CORNER_RING, FACE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 9, 11, 13
EYE = dict(d=0.454, y=1.038, radius=0.088)
SOCKET = 1.26    # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (300, 2), "dorsal_2": (386, 2), "anal": (300, 112), "pectoral": (430, 112), "dorsal_1": (2, 190),
          "eye": (150, 206), "pelvic": (200, 206), "jaw": (270, 206), "mouth": (300, 206)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SPINES, SOFT = 9, 24            # rays of the dorsal fin
SHARED = SPINES + 8             # both parts show the membrane behind this ray, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """Long and low, highest near its rounded hind end."""
    count = SPINES + SOFT
    lengths = np.interp(np.arange(count), [0, 1, 3, 6, 9, 16, 24, 28, 31, 32], [0.035, 0.065, 0.105, 0.130, 0.145, 0.175, 0.225, 0.240, 0.190, 0.140])
    bases = np.concatenate([np.linspace(0.70, 1.10, SPINES), np.linspace(1.145, 2.05, SOFT)])
    return lean(bases, lengths, np.interp(np.arange(count), [0, 3, 9, 20, 28, 32], [42, 46, 46, 42, 42, 54]))


def anal_rays():
    count = 3 + 21
    lengths = np.interp(np.arange(count), [0, 1, 2, 5, 12, 18, 21, 23], [0.045, 0.085, 0.120, 0.165, 0.225, 0.265, 0.235, 0.140])
    bases = np.concatenate([[1.25, 1.285, 1.32], np.linspace(1.355, 2.05, 21)])
    return lean(bases, lengths, np.interp(np.arange(count), [0, 3, 17, 23], [50, 52, 50, 60]), down=True)


# The tail fin is slightly forked. Outer edge: half height at each length. Trailing edge: length at each half height.
TAIL_OUTER = ([2.08, 2.18, 2.24, 2.34, 2.46, 2.60, 2.72], [0.108, 0.114, 0.142, 0.198, 0.260, 0.322, 0.356])
TAIL_INNER = ([0, 0.08, 0.16, 0.24, 0.30, 0.356], [2.632, 2.636, 2.648, 2.668, 2.690, 2.72])


class Tail(Fin):
    """The tail fin: quads that follow each lobe, with the outline cut out of them by the alpha of the texture."""

    HALF = [[(2.10, 0), (2.655, 0), (2.675, 0.180), (2.10, 0.060)],
            [(2.10, 0.060), (2.675, 0.180), (2.740, 0.390), (2.10, 0.118)]]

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
    for t in np.linspace(1, -1, 15):  # a pointed wing to row with: the upper rays are by far the longest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.17, 0.22, 0.29, 0.37, 0.46, 0.52, 0.53])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-50, -8, 26]))
        base = np.array([0.010 * t, 0.058 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.385, 0.015), (0.375, -0.010), (0.340, -0.034), (0.290, -0.052), (0.230, -0.062), (0.170, -0.064)]
    pelvic = [((p, q), tip) for p, q, tip in zip(np.linspace(0.0, 0.095, 6), np.linspace(0.023, -0.023, 6), pelvic_tips)]    # an oblique root
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    pad = dict(pad=0.018, embed=0.065)
    return {
        "dorsal_1": Fin(first, [0, 3, 9, SHARED + 1], **pad),
        "dorsal_2": Fin(second, [0, 6, 12, len(second) - 1], **pad),
        "anal": Fin(anal, [0, 4, 12, 19, 23], **pad),
        "caudal": Tail(),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], **pad),
        "pelvic": Fin(pelvic, [0, 2, 5], **pad),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.158, 0.690, z(0.765)])
PECTORAL_ALONG = unit([0.42, 0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.25]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.050, 0.245, z(0.80)])
PELVIC_ALONG = unit([0.10, -0.26, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.90, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


LAP = 0.05     # so far the skin of a front part reaches over the hind one at a joint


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
    model.bone("root", None, (0, 0.80, 0))
    body = model.bone("body", "root", (0, 0.80, z(0.95)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.628, z(0.104)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.70)), z(0.70)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(JOINTS[0])), z(JOINTS[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.04)) / 2, z(d)

    for i, k, side, points, flat, attrs in (*strips(loft, [0], (0, 1, 2, 3, WIDEST, POINTS - 1)), *loft.quads(range(1, FIRST_TAIL)), *strips(loft, range(FIRST_TAIL, FIRST_CAUDAL), SLENDER), *strips(loft, [FIRST_CAUDAL], (0, 2, 4, 5, POINTS - 1))):
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i in (FIRST_REAR, FIRST_TAIL):
            points = [tucked(p) if a[4] == i else p for p, a in zip(points, attrs)]
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 0.80, z(0.08)), island="mouth")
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
    ring = loft.rings[FIRST_CAUDAL]
    centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
    sleeve = Loft([(ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.06), ring], DENSITY, anchor=WIDEST)
    sleeve.flat = [loft.flat[FIRST_CAUDAL] - (0.06 * DENSITY, 0), loft.flat[FIRST_CAUDAL]]     # so that no edge of the pattern jumps at the joint
    for _, k, side, points, flat, attrs in strips(sleeve, [0], (2, 4, 5)):
        skin(caudal, points, flat, attrs, side, centre, borrowed=True)

    # The blunt end of the stalk, a hair wide, is closed: seen from behind it would let the eye into the body.
    ring, flat = loft.rings[-1], loft.flat[-1]
    for end in ([(2, 1), (4, 1), (4, -1), (2, -1)], [(4, 1), (5, 1), (5, -1), (4, -1)]):
        caudal.add([ring[j] * (side, 1, 1) for j, side in end], [flat[j] + corner - (1, 0) for j, _ in end], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.012):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.005, 0.96, tongue=0.0015), jaw_ring(0.038), jaw_ring(0.108, 1.015) - (0, 0.002, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.622, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), density=DENSITY, corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        outward = (1, 0.2, 0) if name == "pectoral" else (0.3, -1, 0)     # the pelvic fins are lit as the belly they lie on
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    # From afar: the same picture on fewer rings. The bars are broad enough to be seen without one of their own.
    small = Loft(loft.rings, DENSITY, anchor=WIDEST)
    kept = [i for i in range(len(loft.rings)) if i not in (FACE_RING + 1, GILL_RING + 1, FIRST_TAIL + 1)]
    small.rings, small.flat = [loft.rings[i] for i in kept], [loft.flat[i] for i in kept]
    rear_at, tail_at, caudal_at = (kept.index(i) for i in (FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL))
    model.add_far(small, corner, {"body": (0, rear_at), "rear": (rear_at, tail_at), "tail": (tail_at, caudal_at), "caudal_fin": (caudal_at, len(kept) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0185)
    return model, parts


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

    foot, dome = circle(SOCKET, -0.006), circle(0.90, 0.015)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.1, 0.016)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game gives a flank at most two thirds of its light, so the colours here are brighter than on a photograph.

BAR, BAR_EDGE = (26, 17, 24), (122, 84, 82)
CREASE = (168, 152, 120)
LIP = (244, 230, 226)
CLEFT = (112, 62, 58)
WHITE = (255, 255, 252)

# The bars from top to bottom: place on the fish and half width there. The first crosses the eye, the second ends at the
# root of the pectoral fin, the others stop above the belly in a point. The first point lies above the back, so that a bar closes over it.
BARS = [
    [(0.500, 1.34, 0.022), (0.486, 1.24, 0.026), (0.457, 1.12, 0.032), (0.419, 0.93, 0.034), (0.372, 0.77, 0.032), (0.330, 0.64, 0.024), (0.315, 0.59, 0.012)],
    [(0.712, 1.48, 0.030), (0.718, 1.38, 0.036), (0.735, 1.14, 0.048), (0.733, 0.92, 0.044), (0.716, 0.76, 0.036), (0.704, 0.70, 0.026)],
    [(1.135, 1.48, 0.024), (1.127, 1.36, 0.032), (1.118, 1.08, 0.048), (1.115, 0.80, 0.044), (1.142, 0.48, 0.030), (1.176, 0.26, 0.012)],
    [(1.548, 1.34, 0.022), (1.546, 1.24, 0.030), (1.546, 0.98, 0.044), (1.526, 0.68, 0.036), (1.498, 0.31, 0.012)],
    [(1.820, 1.10, 0.018), (1.824, 1.02, 0.026), (1.822, 0.88, 0.034), (1.794, 0.62, 0.028), (1.735, 0.40, 0.011)],
]
SADDLE = (2.122, 0.735, 0.031, 0.052)    # the two spots of the tail stalk: place, half length, half height
UNDER = (2.110, 0.566, 0.024, 0.024)
PECTORAL_SPOT = (0.690, 0.612, 0.030, 0.032)

# Edge of the gill cover, from behind the eye round and forward under the cheek.
GILL_EDGE = [(0.640, 1.130), (0.676, 1.040), (0.695, 0.920), (0.694, 0.800), (0.655, 0.700), (0.560, 0.640), (0.440, 0.600), (0.320, 0.568)]
FOLD = [(0.555, 0.850), (0.520, 0.760), (0.460, 0.680), (0.385, 0.626)]      # hind edge of the cheek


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


def pattern(colour, d, y):
    """The black bars and spots, with a narrow brownish border that keeps their edge from flickering."""
    inside = np.full(np.shape(d), -1.0)       # how deep a place lies within the black
    for bar in BARS:
        line = curve(bar)
        off, along = paintkit.polyline_distance(d, y, [tuple(p) for p in line[:, :2]])
        half = np.interp(along, np.linspace(0, 1, len(line)), line[:, 2])
        inside = np.maximum(inside, half - off)
    for at, height, long, high in (SADDLE, UNDER, PECTORAL_SPOT):
        inside = np.maximum(inside, (1 - np.hypot((d - at) / long, (y - height) / high)) * min(long, high))
    colour = mix(colour, BAR_EDGE, 0.75 * step(-0.010, 0.0, inside))
    return mix(colour, BAR, step(-0.001, 0.007, inside))


def tail_colours(d, y):
    """Colour and rays of the tail fin, the same on the skin of the stalk and on the fin, so that no edge shows
    where the flesh ends. The rays fan out from the stalk."""
    fan = (y - AXIS) / np.interp(d, *TAIL_OUTER)
    colour = mix(np.broadcast_to(np.array((255, 253, 236), float), (*np.shape(d), 3)), (236, 241, 234), step(2.24, 2.48, d))
    colour = mix(colour, (222, 232, 240), step(2.46, 2.70, d))
    line = np.abs((fan * 8 + 0.5) % 1 - 0.5)                  # distance to the next ray, as a share of the gap
    return mix(colour, (176, 190, 200), 0.55 * step(0.26, 0.12, line) * step(2.20, 2.34, d))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    ridge, keel = around(ring, t)

    # Ground: greenish yellow on the back, fading into a clean silvery white below.
    wash = ramp(t, [0.0, 0.10, 0.24, 0.42, 0.62, 0.80, 1.0], [(226, 204, 62), (243, 224, 88), (253, 243, 146), (255, 251, 190), (255, 254, 214), (255, 255, 230), (255, 255, 236)])
    face = ramp(t, [0.0, 0.14, 0.34, 0.60, 1.0], [(232, 214, 104), (246, 234, 150), (255, 249, 200), (255, 253, 226), (255, 255, 238)])
    colour = mix(wash, face, 0.9 * smooth(0.70, 0.40, d))
    colour = mix(colour, (255, 251, 226), 0.55 * step(1.75, 2.05, d))
    # breast and belly with a cool shine of silver, the middle of the flank with a warm one
    colour = mix(colour, (248, 252, 255), 0.45 * smooth(0.60, 0.80, t) * smooth(1.55, 0.95, d) * smooth(0.25, 0.5, d))
    cloud = noise(d * 3.6 + 3, y * 4.0, 31) - 0.5
    colour = colour * (1 + np.stack([0.02 * cloud, 0.03 * cloud, 0.10 * cloud], axis=-1))

    # Tiny scales: a satin grain in slanted rows, hardly darker than the ground.
    grain = paintkit.cell_random((xs + ys) // 2, (xs - ys) // 2, 12)
    colour *= (1 - 0.050 * grain * smooth(0.20, 0.55, d))[..., None]

    # Form: the skin sinks along the roots of the fins.
    root = step(0.050, 0.006, ridge) * step(0.66, 0.80, d) + 0.5 * step(0.050, 0.006, keel) * step(1.22, 1.36, d)
    colour = mix(colour, (206, 180, 66), 0.40 * np.clip(root, 0, 1) * step(2.10, 2.00, d) * step(0.75, 0.35, t))
    colour = mix(colour, (206, 212, 222), 0.40 * np.clip(root, 0, 1) * step(2.10, 2.00, d) * step(0.5, 0.75, t))
    # the lateral line, high up along the curve of the back
    line = np.abs(ridge - np.interp(d, [0.70, 1.1, 1.6, 1.95], [0.30, 0.33, 0.27, 0.13]))
    colour = mix(colour, (214, 196, 110), 0.26 * (line < 0.0055) * step(0.76, 0.84, d) * step(2.0, 1.9, d))

    colour = paint_head(colour, d, y, ring)

    # Shadowed pit from which the pectoral fin springs.
    pit = np.hypot((d - 0.775) / 0.045, (y - 0.690) / 0.085)
    colour = mix(colour, (222, 204, 142), 0.55 * step(1.15, 0.6, pit))
    # the scalpel of the tail stalk: tiny in this species, a pale splinter in a faint groove
    along, off = (d - 1.985) / 0.105, np.abs(y - 0.640)
    colour = mix(colour, (206, 196, 160), 0.55 * step(1.10, 0.75, np.hypot((d - 2.037) / 0.075, off / 0.026)))
    colour = np.where(((along > 0) & (along < 1) & (off < 0.006))[..., None], WHITE, colour)

    colour = mix(colour, tail_colours(d, y), step(2.10, 2.22, d))
    colour = pattern(colour, d, y)
    return colour * (1 - 0.40 * (ring > FIRST_CAUDAL) * (k < 1.98))[..., None]      # the narrow facet on top faces the light, the fin beside it does not


def paint_head(colour, d, y, ring):
    """Cheek, gill cover, lips and nostrils."""
    line = curve(GILL_EDGE)
    low = curve(GILL_EDGE[3:])[::-1]
    high = np.array(GILL_EDGE[:5])[::-1]
    cover = (d < np.interp(y, high[:, 1], high[:, 0])) & (y > np.interp(d, low[:, 0], low[:, 1]))
    edge, along = paintkit.polyline_distance(d, y, [tuple(p) for p in line])
    shown = step(0.0, 0.16, along) * step(1.0, 0.80, along)
    fold, part = paintkit.polyline_distance(d, y, [tuple(p) for p in curve(FOLD)])
    colour = mix(colour, CREASE, 0.50 * step(0.013, 0.003, fold) * step(0.0, 0.2, part) * step(1.0, 0.85, part))
    colour = mix(colour, WHITE, 0.60 * shown * cover * step(0.034, 0.022, edge))
    colour = mix(colour, CREASE, 0.75 * shown * ~cover * step(0.034, 0.006, edge) * (ring < GILL_RING + 1.6))
    # the nostrils, a small and a smaller one in front of the eye
    for at, height, size in ((0.300, 0.990, 0.010), (0.268, 0.975, 0.006)):
        colour = mix(colour, (150, 122, 84), 0.70 * (np.maximum(np.abs(d - at), np.abs(y - height)) < size))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (212, 194, 130), 0.45 * step(1.55, 1.22, socket))

    cleft = mouth(d)
    height = np.interp(d, [0.030, 0.062, 0.100], [0.066, 0.044, 0.012])
    zone = (y > cleft - 0.008) & (d < 0.104)
    lip = zone & ((ring < 1) | (y < cleft + height))
    colour = mix(colour, LIP, 0.88 * lip)
    colour = mix(colour, CREASE, 0.50 * (zone & ~lip & (y < cleft + height + 0.012)))
    return mix(colour, CLEFT, 0.80 * (d < 0.104) * (y > cleft - 0.014) * (y < cleft + 0.0075))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 2.0, 4.0], [(250, 244, 226), (252, 250, 242), WHITE])
    lip = k < np.interp(d, [0.0, 0.02, 0.04, 0.10], [2.6, 2.3, 1.80, 1.25])
    colour = mix(colour, LIP, 0.88 * lip)
    colour = mix(colour, CREASE, 0.45 * ~lip * (k < np.interp(d, [0.0, 0.04, 0.10], [2.9, 2.10, 1.50])))      # fold under the lower lip
    return mix(colour, CLEFT, 0.55 * (k < 1.10))


def paint_eye(attrs):
    """A black pupil in a fine golden ring and a dark iris with a pale yellow border, over which the bar runs on."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = np.broadcast_to(np.array((255, 236, 150), float), (*a.shape, 3))
    colour = mix(colour, (70, 44, 34), 0.92 * np.maximum(step(0.050, 0.034, np.abs(a - 0.10 * b)), radius < 0.70))
    colour = np.where(((radius > 0.46) & (radius < 0.64))[..., None], (255, 206, 84), colour)
    colour = np.where((radius <= 0.46)[..., None], (8, 8, 14), colour)
    rim = pattern(ramp(b / EYE["radius"], [-1.3, 0.0, 1.3], [(250, 244, 206), (242, 232, 176), (232, 216, 128)]), EYE["d"] + a, EYE["y"] + b)
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.022), np.abs(b - 0.024)) < 0.0095)[..., None], (250, 252, 255), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_sail(m, rays, spines, colours, ray_colour, margin_colour, inner_colour):
    """Dorsal and anal fin: a plain membrane with fine rays, a pale hem and a faint dusky line inside it."""
    rays = np.asarray(rays, float)
    place = m.cell + m.across
    length = np.interp(place, np.arange(len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    colour = ramp(m.along * length, [0.0, 0.10, 0.26], colours)
    colour = rays_of(m, colour, ray_colour, 0.0048, 0.45, branch=2, first=spines)
    limit = 1 - np.where(m.cell < spines - 1, 0.10, 0.02) * np.sin(np.pi * np.clip(m.across, 0, 1))
    margin = (limit - m.along) * length
    colour = mix(colour, inner_colour, 0.55 * (margin < 0.026))
    return np.where((margin < 0.011)[..., None], margin_colour, colour), limit


def paint_dorsal(m, first, last):
    colour, limit = paint_sail(m, dorsal_rays(), SPINES, [(250, 230, 92), (255, 242, 112), (255, 248, 160)], (214, 190, 74), (255, 252, 214), (214, 192, 96))
    back = step(22, 32, m.cell + m.across)
    colour = mix(colour, colour * 0.5 + np.array((250, 244, 184)) * 0.5, 0.7 * back)     # paler and clearer at the hind end
    return colour, (m.cell >= first) & (m.cell <= last) & (m.along <= limit)


def paint_anal(m):
    colour, limit = paint_sail(m, anal_rays(), 3, [(255, 254, 240), (244, 247, 246), (232, 240, 248)], (190, 202, 212), WHITE, (190, 200, 214))
    return colour, m.inside & (m.along <= limit)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 1.0], [WHITE, (250, 252, 255)])
    return rays_of(m, colour, (206, 214, 226), 0.0050, 0.60, branch=2), m.inside & (m.along <= 1)


def paint_caudal(attrs):
    """Fine rays, which fan out from the stalk, and a narrow light hem along the hind edge."""
    d, y = attrs[..., 0], attrs[..., 1]
    height = np.abs(y - AXIS)
    colour = pattern(tail_colours(d, y), d, y)
    behind, _ = paintkit.polyline_distance(d, height, list(zip(TAIL_INNER[1], TAIL_INNER[0])))
    outside, _ = paintkit.polyline_distance(d, height, list(zip(*TAIL_OUTER)))
    colour = mix(colour, (176, 190, 204), 0.55 * (behind < 0.030))
    colour = np.where(((behind < 0.013) | ((outside < 0.012) & (d > 2.26)))[..., None], (250, 252, 246), colour)
    return colour, (height < np.interp(d, *TAIL_OUTER)) & (d < np.interp(height, *TAIL_INNER))


def paint_pectoral(m):
    """Clear in life: as it cannot be translucent, it has the colour of the flank, a little yellower, with fine rays."""
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(248, 230, 150), (254, 243, 176), (255, 249, 202), (255, 252, 222)])
    colour = rays_of(m, colour, (218, 200, 124), 0.0048, 0.60 * step(0.014, 0.024, m.gap), branch=2)
    colour = np.where((place < 0.40)[..., None], (206, 186, 104), colour)          # the dusky leading edge
    return colour, m.inside & (m.along <= 1 - 0.07 * np.sin(np.pi * m.across))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_skin(mask, attrs)[mask], True
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_jaw(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (176, 112, 108), True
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
    reach = JOINTS[0] - 0.70
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins row in turn, up and down, the body hardly moves, it breathes.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.1, 50), ("tail", 2.4, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 12 * animkit.sine(phase, 3, l + 90)), s * (2 + 22 * animkit.sine(phase, 3, l))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-3 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.3 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Roaming with the shoal: the body stays stiff and the pectoral fins are the engine. They beat like wings a good
    # twice a second, swept forward on the downstroke, and drift from beating together to beating in turn and back.
    swim = animkit.Clip(1.8, 64)
    animkit.yaw_wave(swim, [("body", -0.6, 0), ("rear", 1.5, 50), ("tail", 3.6, 105), ("caudal_fin", 6.0, 165)], cycles=4)
    for side, sign in (("right", 1), ("left", -1)):
        def stroke(phase, s=sign):
            lag = s * 45 * (1 - np.cos(2 * np.pi * phase))
            return 0, s * (-22 + 14 * animkit.sine(phase, 4, lag + 90)), s * (4 + 36 * animkit.sine(phase, 4, lag))
        swim.rotate(f"pectoral_{side}", stroke)
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 6))
    swim.track("root", "position", lambda phase: (0, 0.010 * animkit.sine(phase, 4, 100) * (1 + np.cos(2 * np.pi * phase)) / 2, 0))
    fold_dorsal(swim, 0.035, 0.035)
    clips["swim"] = swim

    # Fleeing: now the tail does the work. Dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, 0)).hold(f"pectoral_{side}", "position", (-sign * 0.012, 0, 0))
        dart.hold(f"pelvic_{side}", "rotation", (13, sign * 6, sign * 8))
    fold_dorsal(dart, 0.11, 0.09)
    dart.hold("anal_fin", "position", (0, 0.07, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.61 + 0.16 * max(0.0, -curl(phase)), 0))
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
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
