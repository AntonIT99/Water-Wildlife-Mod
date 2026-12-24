"""Foxface rabbitfish (Siganus vulpinus): model, texture and animations.

    python tools/species/foxface_rabbitfish.py            writes the three asset files
    python tools/species/foxface_rabbitfish.py --layout   writes a texture that shows the layout instead

An adult of 18 cm total length at real size: 16 units to the block, so 2.88 units from the snout to
the tips of the tail fin. Lengths below are `d`, units behind the tip of the snout; heights are counted
from the axis of the fish, a line from the mouth to the middle of the tail, which lies at AXIS above the
entity's origin. Proportions are measured from photographs of living fish from the side: the body without
fins is 38 % of the total length deep, the drawn-out snout fills the first 15 %, the eye sits at 20 % and
the dorsal fin begins at 31 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "foxface_rabbitfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 110       # texels per unit
EYE_DENSITY = 176
LENGTH = 2.88
AXIS = 0.685        # puts the belly at 0.2


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly above the axis, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.062, -0.056, 0.036),
    (0.05, 0.098, -0.078, 0.052),
    (0.10, 0.118, -0.088, 0.058),
    (0.20, 0.160, -0.098, 0.066),
    (0.30, 0.222, -0.112, 0.080),
    (0.38, 0.284, -0.150, 0.102),
    (0.46, 0.346, -0.236, 0.126),
    (0.54, 0.402, -0.318, 0.145),
    (0.64, 0.466, -0.384, 0.164),
    (0.74, 0.520, -0.426, 0.181),
    (0.84, 0.562, -0.452, 0.195),
    (0.94, 0.588, -0.468, 0.204),
    (1.10, 0.606, -0.482, 0.210),
    (1.30, 0.608, -0.485, 0.209),
    (1.50, 0.592, -0.474, 0.200),
    (1.66, 0.562, -0.450, 0.186),
    (1.80, 0.512, -0.408, 0.166),
    (1.92, 0.446, -0.350, 0.143),
    (2.04, 0.354, -0.270, 0.115),
    (2.14, 0.258, -0.186, 0.088),
    (2.23, 0.172, -0.110, 0.066),
    (2.31, 0.124, -0.066, 0.049),
    (2.38, 0.114, -0.056, 0.038),
    (2.55, 0.114, -0.056, 0.030),
])
MOUTH_CORNER = 0.10
JOINTS = (1.58, 2.04, 2.38)       # body | rear | tail | caudal fin
STALK = 0.029                     # height of the middle of the tail stalk above the axis
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.30, 0.024), (0.62, 0.105), (0.88, 0.250), (1.00, 0.47), (0.86, 0.71), (0.48, 0.930)]
REAR_SHAPE = [(0.33, 0.035), (0.66, 0.125), (0.90, 0.270), (1.00, 0.48), (0.86, 0.70), (0.50, 0.920)]
TAIL_SHAPE = [(0.40, 0.070), (0.80, 0.140), (0.90, 0.320), (1.00, 0.50), (0.84, 0.80), (0.42, 0.900)]
END_SHAPE = [(0.50, 0.015), (1.00, 0.030), (1.00, 0.265), (1.00, 0.50), (1.00, 0.97), (0.50, 0.985)]    # flat sides, lit as the fin behind them
POINTS = 8      # of a half ring
SLENDER = (0, 2, 4, 5, 7)   # the points that count on the tail stalk; the others lie on the lines between them
WIDEST = 4      # index of the widest point: the texture is anchored there


def top(d):
    return AXIS + OUTLINE("top", d)


def bot(d):
    return AXIS + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a tiny mouth at the end of the snout, sloping down."""
    return AXIS - 0.004 - 0.034 * d / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.92 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.07], [0.026, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                    (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))], d)


GILL = np.array([0.905, 0.905, 0.910, 0.915, 0.915, 0.770, 0.545, 0.475])
GILL_SHAPE = [(0.30, 0.024), (0.61, 0.100), (0.87, 0.245), (1.00, 0.45), (0.95, 0.665), (0.62, 0.800)]


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.03), (0.74, 0.13), (0.95, 0.34), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # Between the points 3 and 4 the head has one flat face from in front of the eye to behind it, on which the eye sits.
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.32), (0.99, 0.64)]),
        snout(0.05, [(0.46, 0.06), (0.82, 0.22), (1.00, 0.52)]),
        corner,
        section([0.27, 0.27, 0.27, 0.27, 0.27, 0.27, 0.27, 0.27], [(0.40, 0.03), (0.74, 0.12), (0.94, 0.30), (1.0, 0.58), (0.86, 0.84), (0.46, 0.965)]),
        section([0.44, 0.44, 0.44, 0.44, 0.44, 0.43, 0.39, 0.36], [(0.34, 0.022), (0.64, 0.055), (0.83, 0.115), (1.0, 0.46), (0.96, 0.71), (0.60, 0.90)]),
        section([0.70, 0.70, 0.71, 0.73, 0.73, 0.60, 0.46, 0.415], [(0.32, 0.024), (0.62, 0.070), (0.84, 0.135), (1.0, 0.45), (0.97, 0.68), (0.62, 0.84)]),
        section(GILL, GILL_SHAPE),
        # the skin behind the cover lies deeper
        section(GILL + (0.05, 0.05, 0.045, 0.040, 0.035, 0.035, 0.035, 0.035), GILL_SHAPE) * np.array([1, 1, 1, 0.97, 0.93, 0.89, 0.88, 1])[:, None] ** (1, 0, 0),
        section([1.10, 1.10, 1.10, 1.10, 1.08, 0.95, 0.72, 0.66], BODY_SHAPE),
        section([1.34, 1.34, 1.34, 1.34, 1.32, 1.24, 1.06, 1.00], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.82, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.23, TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        fork(),
    ]


def fork():
    """The flesh of the tail stalk ends in a flat, blunt edge on the fin; not quite closed, as a face in the
    plane of the fin would flicker."""
    ring = section(JOINTS[2], END_SHAPE) * (0.14, 1, 1)
    middle = AXIS + STALK
    ring[:, 1] = middle + (ring[:, 1] - middle) * 0.92
    ring[:, 2] += 0.10
    return ring


CORNER_RING, FACE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 6, 10, 12, 14
EYE = dict(d=0.588, y=AXIS + 0.222, radius=0.074)
SOCKET = 1.32    # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (290, 2), "eye": (462, 2), "jaw": (462, 44), "mouth": (490, 44),
          "dorsal_1": (2, 160), "dorsal_2": (150, 160), "anal": (290, 100), "pectoral": (374, 2), "pelvic": (290, 170)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SPINES, SOFT, ANAL_SPINES, ANAL_SOFT = 13, 10, 7, 9
SHARED = 10     # both parts of the dorsal fin show the membrane behind this ray, so no slit opens between them


def dorsal_rays():
    """13 strong spines that lean back more and more, then a rounded lobe of 10 soft rays."""
    bases = np.concatenate([np.linspace(0.900, 1.720, SPINES), np.linspace(1.790, 2.230, SOFT)])
    tips = [(0.990, 0.828), (1.140, 0.868), (1.262, 0.884), (1.372, 0.878), (1.474, 0.862), (1.570, 0.840), (1.660, 0.815),
            (1.748, 0.786), (1.834, 0.755), (1.918, 0.722), (2.000, 0.688), (2.082, 0.654), (2.164, 0.622),
            (2.262, 0.596), (2.356, 0.580), (2.440, 0.556), (2.510, 0.520), (2.556, 0.474), (2.570, 0.420), (2.552, 0.362), (2.506, 0.306), (2.440, 0.256), (2.360, 0.212)]
    return [((d, top(d) - AXIS), tip) for d, tip in zip(bases, tips)]


def anal_rays():
    bases = np.concatenate([np.linspace(1.270, 1.710, ANAL_SPINES), np.linspace(1.780, 2.200, ANAL_SOFT)])
    tips = [(1.375, -0.572), (1.500, -0.606), (1.612, -0.610), (1.718, -0.600), (1.818, -0.580), (1.912, -0.556), (2.004, -0.530),
            (2.100, -0.505), (2.194, -0.482), (2.280, -0.450), (2.346, -0.406), (2.386, -0.350), (2.394, -0.290), (2.376, -0.232), (2.336, -0.180), (2.280, -0.136)]
    return [((d, bot(d) - AXIS), tip) for d, tip in zip(bases, tips)]


def caudal_rays():
    """A broad fan with pointed corners and a barely hollow edge."""
    rays = []
    for t in np.linspace(1, -1, 13):
        h = abs(t)
        length = np.interp(h, [0, 0.33, 0.5, 0.67, 0.83, 1.0], [2.772, 2.784, 2.802, 2.830, 2.864, LENGTH])
        rays.append(((2.395, STALK + 0.098 * t), (length, STALK + (0.375 if t > 0 else 0.365) * np.sign(t) * h ** 0.96)))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, height above the axis)."""
    dorsal = dorsal_rays()
    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # broad fan, its upper rays the longest
        length = np.interp(t, [-1, -0.6, -0.2, 0.3, 0.7, 1], [0.25, 0.33, 0.42, 0.52, 0.575, 0.56])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-46, -14, 11]))
        base = np.array([0.03 * t, 0.095 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.400, 0.092), (0.408, 0.044), (0.390, -0.010), (0.348, -0.062), (0.282, -0.098)]
    pelvic = [((p, q), tip) for p, q, tip in zip(np.linspace(0.0, 0.11, 5), np.linspace(0.026, -0.040, 5), pelvic_tips)]    # an oblique root
    return {
        "dorsal_1": Fin(dorsal[:SHARED + 2], [0, 1, 3, 7, SHARED + 1]),
        "dorsal_2": Fin(dorsal[SHARED:], [0, 4, 7, 9, 12]),
        "anal": Fin(anal_rays(), [0, 2, 7, 10, 13, 15]),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 9, 12], embed=0.03),
        "pectoral": Fin(pectoral, [0, 3, 8, 12], embed=0.05),
        "pelvic": Fin(pelvic, [0, 4], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.182, AXIS - 0.235, z(0.860)])
PECTORAL_ALONG = unit([0.40, 0.05, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, -0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.062, AXIS - 0.440, z(0.850)])
PELVIC_ALONG = unit([0.16, -0.36, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.50, -0.86, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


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
    model.bone("root", None, (0, AXIS + 0.06, 0))
    body = model.bone("body", "root", (0, AXIS + 0.06, z(1.05)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, mouth(MOUTH_CORNER) - 0.01, z(MOUTH_CORNER + 0.005)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.90)), z(0.90)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(JOINTS[0])), z(JOINTS[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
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

    for i, k, side, points, flat, attrs in (*strips(loft, range(CORNER_RING), (0, 1, 2, 3, WIDEST, POINTS - 1)), *loft.quads(range(CORNER_RING, FIRST_TAIL)),
                                            *strips(loft, range(FIRST_TAIL, FIRST_CAUDAL), SLENDER), *strips(loft, [FIRST_CAUDAL], (0, 2, 5, POINTS - 1))):
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, AXIS + 0.3, z(0.10)), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, points in ((FIRST_REAR, rear, (0, 2, 3, 4, 5, 7)), (FIRST_TAIL, tail, SLENDER), (FIRST_CAUDAL, caudal, (2, 4, 5))):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.82, 0.93, 1) + centre - (0, 0, 0.08), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] - (0.08 * DENSITY, 0), loft.flat[index]]     # so that no edge of the pattern jumps at the joint
        for _, k, side, points, flat, attrs in strips(sleeve, [0], points):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The blunt end of the stalk, a hair wide, is closed: seen from behind it would let the eye into the body.
    ring, flat = loft.rings[-1], loft.flat[-1]
    end = [(2, 1), (5, 1), (5, -1), (2, -1)]
    caudal.add([ring[j] * (side, 1, 1) for j, side in end], [flat[j] + corner - (1, 0) for j, _ in end], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.012):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.006, 0.96, tongue=0.002), jaw_ring(0.108, 1.02) - (0, 0.002, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, AXIS - 0.04, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), density=DENSITY, corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.022)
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

    foot, dome = circle(SOCKET, -0.007), circle(0.86, 0.024)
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

YELLOW = ([0.0, 0.10, 0.30, 0.60, 0.85, 1.0], [(236, 190, 8), (246, 202, 8), (255, 217, 14), (255, 219, 18), (255, 210, 16), (250, 204, 22)])   # back to belly
FIN_YELLOW = (255, 216, 20)
FIN_RAY = (222, 164, 6)
BLACK = (33, 32, 43)            # the bands of the face: a warm, bluish black
BLACK_DEEP = (22, 21, 30)
WHITE = (238, 244, 247)
BLUISH = (214, 228, 238)        # the pale collar behind the head
FOREHEAD = (255, 206, 96)       # tint in the white stripe over the eye

# Lines on the head, as (d, height above the axis).
MASK_LOW = [(0.02, -0.060), (0.10, -0.072), (0.22, -0.056), (0.34, -0.018), (0.46, 0.028), (0.58, 0.064), (0.68, 0.112), (0.78, 0.186), (0.85, 0.272), (0.882, 0.350), (0.890, 0.440), (0.886, 0.640)]
GILL_EDGE = [(0.880, 0.340), (0.906, 0.250), (0.912, 0.150), (0.890, 0.040), (0.835, -0.040), (0.755, -0.108), (0.660, -0.158), (0.560, -0.178), (0.470, -0.172), (0.385, -0.140)]
# The black patch: from the throat up behind the cheek to a point, and down before the pectoral fin.
PATCH_REAR = [(0.918, 0.190), (0.952, 0.090), (0.950, 0.000), (0.918, -0.080), (0.880, -0.130), (0.830, -0.200), (0.806, -0.290), (0.822, -0.380), (0.880, -0.440), (0.980, -0.520)]
COLLAR = [(0.930, 0.640), (0.955, 0.540), (1.040, 0.470), (1.092, 0.380), (1.104, 0.250), (1.092, 0.080), (1.082, -0.080), (1.100, -0.220), (1.140, -0.340), (1.190, -0.440), (1.215, -0.520)]


def curve(points, steps=6):
    """A smooth line through the given points (Catmull-Rom)."""
    p = np.asarray(points, float)
    p = np.concatenate([p[:1], p, p[-1:]])
    t = (np.arange(steps) / steps)[:, None]
    line = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3) for a, b, c, e in zip(p, p[1:], p[2:], p[3:])]
    return np.concatenate([*line, p[-2:-1]])


def inside(px, py, points):
    """Whether places lie within a closed line."""
    result = np.zeros(np.shape(px), bool)
    for (ax, ay), (bx, by) in zip(points, np.roll(points, -1, axis=0)):
        if ay != by:
            result ^= ((ay > py) != (by > py)) & (px < (bx - ax) * (py - ay) / (by - ay) + ax)
    return result


def signed(px, py, line, *rest):
    """Distance from a line, positive on the side that the further corners `rest` enclose."""
    distance, _ = paintkit.polyline_distance(px, py, [tuple(p) for p in line])
    return np.where(inside(px, py, np.concatenate([line, rest])), distance, -distance)


def around(ring, t):
    """How far a place lies from the ridge of the back, measured round the body."""
    girth = [np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))) for p in rings()]
    return t * np.interp(ring, np.arange(len(girth)), girth)


def paint_skin(attrs, ys, xs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + LENGTH / 2, y - AXIS
    ridge = around(ring, t)
    grain = paintkit.cell_random(xs // 2, ys // 2, 3)
    soft = np.round(noise(d * 8, t * 9, 1) * 4) / 4 - 0.5

    # The yellow trunk: tiny scales that hardly show, a trace of the muscle blocks, the soft hollow at the fin roots.
    colour = ramp(t, *YELLOW)
    scales = ((xs + 2 * (ys // 2 % 2)) % 4 < 1) & (ys % 2 == 0)
    colour = colour * (1 + 0.035 * (grain - 0.5) + 0.05 * soft - 0.022 * scales)[..., None]
    side = STALK + 0.13 * np.sin(np.clip((2.2 - d) / 1.4, 0, 1) * np.pi)       # the lateral line follows the back
    colour = mix(colour, (232, 180, 0), 0.34 * (np.abs(y - side - 0.10 * step(2.0, 1.1, d)) < 0.0055) * (d > 1.05) * (d < 2.35))
    colour = mix(colour, (232, 176, 4), 0.45 * step(0.075, 0.02, ridge) * step(0.92, 1.05, d) * step(2.30, 2.20, d))
    colour = mix(colour, (238, 184, 10), 0.35 * step(2.16, 2.30, d))

    # The pale collar behind the head, passing into yellow through a narrow stippled seam.
    collar = signed(d, y, curve(COLLAR), (0.0, -0.9), (0.0, 0.9))
    pale = ramp(y, [-0.45, -0.15, 0.15, 0.45], [(236, 240, 242), (226, 235, 241), BLUISH, (202, 219, 232)])
    pale = pale * (1 + 0.03 * (grain - 0.5) - 0.05 * scales)[..., None]
    colour = mix(colour, pale, np.round(np.clip(step(-0.022, 0.022, collar + 0.026 * (grain - 0.5)), 0, 1) * 3) / 3)

    # Head: white cheek with fine dark dots, which run together to a tint from afar.
    line = curve(GILL_EDGE)
    cheek = signed(d, y, line, (0.20, -0.14), (0.0, -0.14), (0.0, 0.9), (0.880, 0.9))
    face = np.broadcast_to(np.array(WHITE, float), colour.shape)
    bulge = np.hypot((d - 0.66) / 0.24, (y + 0.02) / 0.15)
    face = face * (0.94 + 0.06 * step(1.2, 0.2, bulge))[..., None]
    dots = ((xs + 2 * (ys // 3 % 2)) % 5 < 1) & (ys % 3 == 0) & (d > 0.36)
    face = mix(face, (150, 164, 180), 0.42 * dots)
    fold, _ = paintkit.polyline_distance(d, y, [(0.795, 0.13), (0.755, 0.03), (0.680, -0.055), (0.570, -0.105)])     # edge of the preopercle
    face = mix(face, (168, 182, 198), 0.55 * step(0.012, 0.004, fold))
    colour = mix(colour, face, (cheek > 0) & (d < 0.95) & (ring < GILL_RING + 0.9))

    # The black patch from the throat up to a point behind the cheek.
    patch = np.concatenate([line[::-1], curve(PATCH_REAR), [(0.98, -0.9), (0.30, -0.9), (0.372, -0.150)]])
    patch = inside(d, y, patch) & (cheek <= 0)
    black = np.broadcast_to(np.array(BLACK, float), colour.shape) * (1 + 0.16 * soft + 0.06 * (grain - 0.5))[..., None]
    dark = mix(black, (44, 48, 66), 0.6 * step(0.75, 0.52, d) * step(-0.12, -0.24, y))
    colour = np.where(patch[..., None], dark, colour)
    rim, _ = paintkit.polyline_distance(d, y, [tuple(p) for p in line])
    colour = mix(colour, (252, 254, 255), 0.7 * (rim < 0.018) * (cheek > 0) * (d > 0.42))          # the bright border of the gill cover
    colour = mix(colour, (112, 126, 144), 0.55 * step(0.026, 0.006, rim) * (cheek <= 0) * ~patch * (y > 0.12) * (y < 0.33))

    # The band from the dorsal fin through the eye to the snout, with the white stripe over it on the ridge of the forehead.
    band = signed(d, y, curve(MASK_LOW), (0.0, 0.9), (0.0, -0.06)) > 0
    mask_black = mix(black, BLACK_DEEP, 0.5 * step(0.13, 0.05, np.hypot(d - EYE["d"], y + AXIS - EYE["y"])))
    mask_black = mix(mask_black, (56, 58, 76), 0.25 * dots * (np.hypot(d - EYE["d"], y + AXIS - EYE["y"]) > 0.11))
    colour = np.where(band[..., None], mask_black, colour)
    seam, _ = paintkit.polyline_distance(d, y, [tuple(p) for p in curve(MASK_LOW)])
    colour = mix(colour, (96, 150, 214), 0.45 * (seam < 0.010) * ~band * (d > 0.20) * (d < 0.80))       # a breath of blue under the band
    width = np.interp(d, [0.070, 0.10, 0.20, 0.36, 0.52, 0.62, 0.70], [0.0, 0.030, 0.044, 0.070, 0.082, 0.066, 0.0])
    stripe = band & (ridge < width)
    crest = np.broadcast_to(np.array(WHITE, float), colour.shape)
    crest = mix(crest, FOREHEAD, 0.75 * step(0.28, 0.40, d) * step(0.68, 0.56, d) * (ridge < 0.66 * width))
    colour = np.where(stripe[..., None], crest, colour)

    colour = mix(colour, (12, 12, 18), 0.9 * ((np.hypot(d - 0.375, y - 0.205) < 0.0125) | (np.hypot(d - 0.412, y - 0.226) < 0.010)))      # nostrils

    # Lips and the line of the mouth.
    cleft = mouth(d) - AXIS
    lip = (y > cleft - 0.012) & (d < 0.12)
    colour = mix(colour, (58, 58, 74), 0.75 * lip * (y < cleft + np.interp(d, [0.0, 0.05, 0.11], [0.050, 0.038, 0.012])))
    return mix(colour, (14, 11, 17), 0.9 * (d < 0.112) * (np.abs(y - cleft) < 0.010))


def paint_jaw(attrs, *_):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 2.0, 4.0], [(60, 60, 76), (46, 45, 60), (42, 42, 56)])
    colour = mix(colour, (150, 160, 174), step(0.098, 0.114, d) * step(2.4, 3.2, k))
    return mix(colour, (14, 11, 17), 0.7 * (k < 1.12))


def paint_eye(attrs, *_):
    """A dark eye in the black band: a thin bronze and blue ring round a large pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.85], [(92, 76, 60), (72, 61, 54), (52, 54, 72)])
    colour = np.where(((radius > 0.54) & (radius < 0.66))[..., None], (140, 114, 78), colour)
    colour = np.where((radius <= 0.54)[..., None], (6, 7, 16), colour)
    colour = np.where((radius > 0.92)[..., None], (18, 18, 28), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.5, 1.3], [(48, 48, 62), (36, 35, 47), (36, 35, 47), (54, 56, 74)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.018), np.abs(b - 0.020)) < 0.0088)[..., None], (244, 248, 255), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = (m.ray < thickness) & (m.cell >= first)
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_sail(m, spines, seed):
    """Dorsal and anal fin. Behind each spine the membrane falls from its tip to the middle of the next spine,
    so the edge is a row of sharp teeth; the soft part is a smooth lobe."""
    place = m.cell + np.clip(m.across, 0, 1)
    spiny = m.cell < spines - 1
    colour = ramp(np.clip(m.along, 0, 1), [0.0, 0.25, 1.0], [(240, 186, 8), FIN_YELLOW, (255, 226, 44)])
    colour = colour * (1 + 0.06 * (noise(m.position * 40, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, FIN_RAY, 0.0058, 0.55, branch=0.6, first=spines - 1)
    colour = mix(colour, (236, 184, 10), 0.4 * spiny * step(0.55, 1.0, m.across))                      # the membrane is thinnest before the next spine
    colour = mix(colour, (255, 234, 104), 0.7 * (place < spines - 0.5) * (m.ray < 0.0070))            # the spines themselves are bright
    limit = np.where(spiny, 1 - 0.38 * np.clip(m.across, 0, 1) ** 0.75, 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    shape = (m.along <= limit) | (spiny & (m.ray < 0.0085) & (m.along <= 1))
    return colour, m.inside & shape


def paint_dorsal(m, first, last):
    colour, shape = paint_sail(m, SPINES, 7)
    return colour, shape & (m.cell >= first) & (m.cell <= last)


def paint_caudal(m):
    colour = ramp(np.clip(m.along, 0, 1), [0.0, 0.2, 0.7, 1.0], [(238, 184, 10), (252, 206, 14), FIN_YELLOW, (255, 228, 70)])
    colour = rays_of(m, colour, FIN_RAY, 0.0056, 0.45, branch=0.5)
    outer = np.abs(m.position - 0.5) > 0.465
    colour = mix(colour, (240, 188, 14), 0.6 * outer)
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_pectoral(m):
    """White, with a dark upper edge and yellow towards the ends of the lower rays."""
    place = m.cell + m.across
    colour = ramp(np.clip(m.along, 0, 1), [0.0, 0.3, 1.0], [(244, 247, 249), (230, 237, 242), (236, 240, 240)])
    colour = rays_of(m, colour, (178, 194, 210), 0.0060, 0.62 * step(0.05, 0.45, m.along), branch=0.6)
    colour = mix(colour, (255, 222, 60), 0.75 * step(0.62, 0.95, m.along) * step(1.5, 4.0, place))
    colour = np.where((place < 0.55 + 0.25 * (m.along < 0.5))[..., None], BLACK, colour)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


def paint_pelvic(m):
    """Bluish white; the leading spine is dark at its root."""
    colour = ramp(np.clip(m.along, 0, 1), [0.0, 0.25, 1.0], [(120, 134, 156), (212, 224, 236), (230, 238, 244)])
    colour = rays_of(m, colour, (160, 180, 206), 0.0062, 0.8, branch=2)
    colour = mix(colour, (112, 150, 200), 0.7 * ((m.cell == 0) & (m.across < 0.45)))
    return colour, m.inside & (m.along <= 1 - 0.08 * np.sin(np.pi * m.across))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    # The painters see only the texels in use, as one row, which is several times faster than the whole picture.
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs[mask][None], *(place[None] for place in np.nonzero(mask)))[0]
        alpha |= mask
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 96, 98), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": lambda m: paint_sail(m, ANAL_SPINES, 11), "caudal": paint_caudal, "pelvic": paint_pelvic, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        at = attrs[mask][None]
        fin_colour, fin_alpha = painter(paintkit.FinMap(at[..., 0], at[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[0], fin_alpha[0]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.90
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the body hardly moves, it breathes through its small mouth.
    idle = animkit.Clip(2.6, 52)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.2, 50), ("tail", 2.6, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 13 * animkit.sine(phase, 3, l + 90)), s * (2 + 16 * animkit.sine(phase, 3, l))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-3 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.022 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second, a wave that grows towards the tail, with the pectoral fins rowing along.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 3.4, 50), ("tail", 7.0, 105), ("caudal_fin", 10.5, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 10 * animkit.sine(phase, 2, l + 90)), s * (3 + 14 * animkit.sine(phase, 2, l))))
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 6))
    fold_dorsal(swim, 0.06, 0.05)
    clips["swim"] = swim

    # Fleeing: dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, 0)).hold(f"pectoral_{side}", "position", (-sign * 0.010, 0, 0))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 6, sign * 8))
    fold_dorsal(dart, 0.17, 0.14)
    dart.hold("anal_fin", "position", (0, 0.06, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.22 - (AXIS + 0.06) + 0.17 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (15 + 4 * max(0.0, curl(phase))), 0))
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
