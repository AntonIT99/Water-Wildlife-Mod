"""Ayu or sweetfish (Plecoglossus altivelis), an adult in its summer colours: model, texture and animations.

    python tools/species/ayu.py            writes the three asset files
    python tools/species/ayu.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Outline and fins are measured on photographs of living and
fresh fish lying flat on their side: head 17 % of the total length, greatest depth 17 % in front of
the dorsal fin, tail stalk 7 %, mouth to 10 % and so past the eye, dorsal fin from 42 to 54 %, anal
fin from 64 to 75 %, adipose fin at 72 %, the yellow mark at 26 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "ayu"
WIDTH, HEIGHT = 512, 168
DENSITY = 130        # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 200
LENGTH = 3.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.44, 0.700, 0.314, 0.146),
    (0.56, 0.721, 0.284, 0.155),
    (0.80, 0.744, 0.230, 0.167),
    (1.05, 0.750, 0.207, 0.171),
    (1.28, 0.744, 0.203, 0.168),
    (1.51, 0.718, 0.215, 0.157),
    (1.80, 0.686, 0.236, 0.136),
    (2.12, 0.660, 0.284, 0.106),
    (2.24, 0.650, 0.328, 0.092),
    (2.46, 0.630, 0.394, 0.066),
    (2.60, 0.622, 0.408, 0.050),
    (2.70, 0.624, 0.408, 0.040),
    (2.80, 0.624, 0.408, 0.028),
])
JOINTS = (1.80, 2.46, 2.70)       # body | rear | tail | caudal fin
AXIS = 0.516                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. The upper flank leans back
# enough to catch light from above, or the olive silver would turn to dull grey.
BODY_SHAPE = [(0.36, 0.032), (0.66, 0.122), (0.840, 0.262), (1.00, 0.565), (0.930, 0.755), (0.58, 0.935)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.310), (1.00, 0.50), (0.93, 0.70), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the
# long upper jaw, which ends behind the eye.
HEAD = [
    # tip of the snout, blunt and hanging a little over the lower jaw
    [(0.000, 0.000, 0.546), (0.002, 0.017, 0.544), (0.007, 0.031, 0.535), (0.013, 0.040, 0.520), (0.018, 0.045, 0.502), (0.020, 0.043, 0.481),
     (0.012, 0.022, 0.480), (0.006, 0.000, 0.480)],
    [(0.060, 0.000, 0.585), (0.060, 0.030, 0.582), (0.063, 0.054, 0.570), (0.069, 0.067, 0.550), (0.074, 0.074, 0.500), (0.074, 0.077, 0.468),
     (0.074, 0.036, 0.467), (0.074, 0.000, 0.467)],
    # front and rear edge of the eye; the second is the corner of the mouth, whose last points are the lower jaw
    [(0.160, 0.000, 0.622), (0.160, 0.040, 0.618), (0.160, 0.069, 0.605), (0.161, 0.084, 0.582), (0.163, 0.098, 0.488), (0.163, 0.102, 0.447),
     (0.163, 0.048, 0.446), (0.163, 0.000, 0.446)],
    [(0.330, 0.000, 0.670), (0.330, 0.052, 0.665), (0.330, 0.092, 0.648), (0.332, 0.112, 0.612), (0.336, 0.129, 0.456), (0.336, 0.131, 0.404),
     (0.336, 0.116, 0.356), (0.330, 0.000, 0.338)],
    # edge of the preopercle, sweeping forward to the throat
    [(0.410, 0.000, 0.692), (0.410, 0.060, 0.687), (0.412, 0.105, 0.666), (0.416, 0.129, 0.618), (0.420, 0.145, 0.500), (0.410, 0.139, 0.402),
     (0.378, 0.112, 0.342), (0.360, 0.000, 0.330)],
    # rear edge of the gill cover
    [(0.500, 0.000, 0.711), (0.502, 0.066, 0.705), (0.510, 0.116, 0.681), (0.532, 0.143, 0.624), (0.556, 0.157, 0.510), (0.546, 0.150, 0.400),
     (0.490, 0.099, 0.320), (0.440, 0.000, 0.314)],
]
STEP = (0.0, 0.0, 0.004, 0.009, 0.014, 0.014, 0.007, 0.0)  # how far the gill cover stands out from the shoulder

# The jaws at the same lengths: half width, height where they meet, lower edge of the lower jaw.
JAW_AT = [0.020, 0.074, 0.163, 0.336]
JAW_WIDTH, JAW_LINE, JAW_LOW = [0.043, 0.077, 0.102, 0.131], [0.481, 0.468, 0.447, 0.404], [0.452, 0.424, 0.388, 0.338]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_AT, JAW_LINE)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side and lower edge of the lower jaw; at the corner of the mouth they meet the head."""
    w, m, b = scale * np.interp(d, JAW_AT, JAW_WIDTH), mouth(d), np.interp(d, JAW_AT, JAW_LOW)
    return [(w, m, z(d)), (0.885 * w, b + 0.28 * (m - b), z(d)), (0, b, z(d))]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.95
    end[:, 2] += (0.02, 0.045, 0.075, 0.095, 0.100, 0.085, 0.055, 0.02)
    return [
        *head,
        shoulder,
        section([0.80, 0.80, 0.80, 0.81, 0.82, 0.81, 0.77, 0.74], BODY_SHAPE),
        section(1.28, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.12, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 9, 11, 12
EYE = dict(d=0.238, y=0.538, radius=0.059)
EYE_RIM = 1.16   # the low dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 4

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (384, 2), "eye": (476, 2), "jaw": (384, 104), "mouth": (476, 40), "gills": (486, 40), "chin": (496, 40),
          "dorsal": (2, 100), "anal": (86, 100), "pectoral": (160, 100), "pelvic": (226, 100), "adipose": (282, 100)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the blunt front of the lower jaw

DORSAL_START, DORSAL_END = 1.345, 1.715
ANAL_START, ANAL_END = 2.055, 2.405
ADIPOSE_START, ADIPOSE_END = 2.245, 2.390


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Tall and pointed: an unbranched ray leans on the first of the ten soft rays, which are the longest.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.026], np.linspace(DORSAL_START + 0.054, DORSAL_END, 10)])
    dorsal = lean(bases, [0.17, 0.31, 0.385, 0.395, 0.365, 0.324, 0.286, 0.254, 0.227, 0.205, 0.187, 0.173],
                  np.interp(np.arange(12), [0, 2, 11], [42, 45, 65]))
    # Long at its base, with a rounded lobe in front and a hollow edge behind it.
    bases = np.linspace(ANAL_START, ANAL_END, 15)
    anal = lean(bases, [0.145, 0.225, 0.272, 0.280, 0.266, 0.240, 0.212, 0.187, 0.166, 0.149, 0.136, 0.126, 0.118, 0.112, 0.106],
                np.interp(np.arange(15), [0, 3, 14], [42, 45, 66]), down=True)
    # The adipose fin: a fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (2.250, 0.654)), (foot(2.270), (2.312, 0.705)), (foot(2.300), (2.362, 0.722)),
               (foot(2.330), (2.412, 0.712)), (foot(2.360), (2.436, 0.680)), (foot(ADIPOSE_END), (2.418, 0.648))]

    # Tail fin: deeply forked, both lobes pointed.
    spread = np.linspace(-1, 1, 19)
    share = np.abs(spread)
    # The outermost ray ends half way along the lobe, which gives the front edge its slight bulge.
    knots = np.arange(10) / 9
    far = np.interp(share, knots, [2.930, 2.944, 2.972, 3.006, 3.045, 3.084, 3.124, 3.164, LENGTH + 0.004, 3.000])
    wide = np.interp(share, knots, [0, 0.026, 0.060, 0.098, 0.140, 0.184, 0.230, 0.277, 0.325, 0.268]) * np.where(spread < 0, 1.03, 1.0)
    caudal = [((2.705 + 0.03 * (1 - s), AXIS + 0.101 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.15, 0.21, 0.275, 0.325, 0.365, 0.380, 0.350])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-27, -10, 3]))
        base = np.array([0.01 * t, 0.036 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 8):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.17, 0.225, 0.265, 0.290, 0.292, 0.260])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -8, 9]))
        pelvic.append(((0.0, 0.030 * t), (length * np.cos(angle), 0.030 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 11]),
        "anal": Fin(anal, [0, 3, 7, 14]),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.03, pad=0.015),
        "caudal": Fin(caudal, [0, 1, 5, 13, 17, 18], embed=0.07),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=0.04),
        "pelvic": Fin(pelvic, [0, 3, 7], embed=0.04),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.128, 0.352, z(0.580)])
PECTORAL_ALONG = unit([0.38, -0.16, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.066, 0.226, z(1.400)])
PELVIC_ALONG = unit([0.34, -0.36, 0.87])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def unrolled(points, density):
    """The skin with its place on the texture. The slope of the mouth is taken out there, so that the
    line where the jaws meet runs along a row of texels."""
    loft = Loft(points, density, anchor=WIDEST)
    for flat in loft.flat[:CORNER_RING]:
        flat[:, 1] += loft.flat[CORNER_RING][LIP, 1] - flat[LIP, 1]
    return loft


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.48, 0))
    body = model.bone("body", "root", (0, 0.48, z(1.10)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.395, z(0.345)))
    # The single dorsal fin stands on the front part of the body, before the joint to the rear.
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("adipose_fin", "rear", (0, float(top(ADIPOSE_START)), z(ADIPOSE_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = unrolled(rings(), DENSITY)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (1.5, -0.6 * (j >= LIP)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint
    # bends. Hidden as it is, it does with half the facets, and reaches a little way under the hind skin,
    # whose edge has more corners than the sleeve: otherwise pinholes would open between them.
    few = [0, 2, 4, 6, 7]
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring, flat, girth = loft.rings[index], loft.flat[index], loft.girth[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        under = ring + (loft.rings[index + 1] - ring) * min(0.25, 0.03 / np.mean(loft.rings[index + 1][:, 2] - ring[:, 2]))
        under = (under - centre) * (0.985, 0.992, 1) + centre
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.03 + 0.45 * ring[:, 0].max())
        for a, b in zip(few, few[1:]):
            for side in (1, -1):
                skin(mesh, [p * (side, 1, 1) for p in (inner[a], under[a], under[b], inner[b])],
                     [flat[a] - (6, 0), flat[a], flat[b], flat[b] - (6, 0)],
                     [(*ring[j], j, index, girth[j]) for j in (a, a, b, b)], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    around = [0, 1, 2, 4, 6, 7]
    for a, b in zip(around, around[1:]):
        corners = [(a, 1), (b, 1), (b, -1), (a, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a long thin wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.008):
        lip, *below = chin_points(d, scale)
        ring = np.array([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] + 0.001, z(d)), *below])
        ring[:, 2] -= np.interp(d, [0.02, 0.12], [0.014, 0.0]) * (1 - ring[:, 0] / lip[0])   # round when seen from above
        return ring
    chin = Loft([jaw_ring(0.026, 0.95, tongue=0.002), jaw_ring(0.078, 0.99), jaw_ring(0.163, 1.0), jaw_ring(0.342, 1.02) - (0, 0.003, 0)], DENSITY, anchor=1)
    for flat in chin.flat:
        flat[:, 1] -= flat[1, 1]
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([mouth(p[2] + LENGTH / 2) for p in points])) - 0.012, np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in range(4)], patch("chin"), outward=(0, 0, -1), island="chin")

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "adipose_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a
    flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING - 1, 3), (CORNER_RING, 3), (CORNER_RING, 4), (CORNER_RING - 1, 4))])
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

    rim, dome = circle(EYE_RIM, -0.003), circle(0.80, 0.015)
    faces = [[rim[j], rim[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.10, 0.012)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the belly (1): dark olive-brown, grey-green, silver with a breath of gold,
# white. Painted much lighter than the living fish looks, because a flank that faces east or west shows
# only half of it.
BACK_TO_BELLY = ([0.00, 0.10, 0.17, 0.24, 0.32, 0.42, 0.54, 0.68, 0.84, 1.00],
                 [(62, 53, 27), (71, 62, 32), (88, 79, 40), (122, 116, 62), (158, 155, 96), (194, 192, 134), (232, 229, 174), (255, 249, 202), (255, 252, 218), (255, 253, 238)])
MARK = (255, 234, 20)
MARK_AT = (0.830, 0.528, 0.066, 0.098)       # d, y, half width and half height of the yellow mark


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(t + 0.030 * (noise(d * 5.0, t * 6, 21) - 0.5), *BACK_TO_BELLY)

    # The scales are minute: a grain of single texels in staggered rows, never a net.
    line = ys // 2
    grain = 0.5 * (paintkit.cell_random((xs + line % 2) // 2, line, 23) - 0.5) + 0.5 * (((xs + line) % 2) - 0.5) * (line % 2)
    colour *= (1 + 0.075 * grain * step(0.90, 0.55, t) + 0.05 * (noise(d * 10, t * 9, 1) - 0.5))[..., None]

    # Along the lower flank the muscles shine through the thin skin as silver chevrons, open to the front.
    bend = np.abs(t - 0.66) * 0.62
    wave = ((d + bend) / 0.062) % 1.0
    silver = step(0.44, 0.54, t) * step(0.90, 0.80, t) * step(0.72, 0.95, d) * step(2.62, 2.30, d)
    colour *= (1 - 0.036 * silver * (wave > 0.70))[..., None]
    colour = mix(colour, (255, 255, 255), 0.34 * silver * (wave < 0.30))

    # A golden glow on the shoulder, and THE mark: a bright yellow upright oval, a weak second one behind it.
    colour = mix(colour, (236, 206, 78), 0.42 * np.exp(-((d - 0.62) / 0.085) ** 2 - ((y - 0.555) / 0.085) ** 2))
    along, high, half, tall = MARK_AT
    far = (np.abs((d - along) / half) ** 2.4 + np.abs((y - high) / tall) ** 2.4) ** (1 / 2.4)
    colour = mix(colour, (250, 222, 90), 0.55 * step(1.55, 1.0, far) * (k > 1.5) * (k < 5.8))
    colour = mix(colour, MARK, 0.96 * step(1.12, 0.86, far))
    second = np.hypot((d - 1.035) / 0.042, (y - 0.522) / 0.068)
    colour = mix(colour, (250, 220, 84), 0.36 * step(1.25, 0.6, second))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.86, 0.94, 1.0, 1.03, 1.02, 0.98, 0.94, 0.97, 1.0])[..., None]
    colour = mix(colour, (224, 190, 84), 0.45 * step(2.58, 2.76, d) * step(0.12, 0.30, t))      # yellow skin where the tail fin begins
    colour *= (1 - 0.07 * (ring > FIRST_CAUDAL) * (t > 0.3))[..., None]
    # shadow behind the gill cover, and a dark line where the fins stand on the body
    colour *= (1 - 0.32 * step(GILL_RING + 1.15, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 6.4))[..., None]
    colour *= (1 - 0.14 * (t < 0.018) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    root = np.hypot((d - 0.590) / 0.045, (y - 0.352) / 0.050)       # orange-red skin at the root of the pectoral fin
    colour = mix(colour, (226, 142, 84), 0.55 * step(1.05, 0.7, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a dark crown and snout, a golden bar on the cheek, plates of silver
    with a touch of pink on the gill cover, and the long pale jaw."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 18, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.8, 3.2, 3.7, 4.3, 5.2, 7.0],
                [(60, 51, 27), (66, 57, 30), (78, 70, 37), (104, 96, 54), (152, 145, 92), (204, 196, 142), (244, 234, 178), (255, 248, 204), (255, 252, 228)])
    # the snout and the skin around the eye are dark down to the jaw
    head = mix(head, (84, 75, 41), 0.85 * step(0.33, 0.20, d) * step(0.045, 0.062, y - mouth(d)))
    head *= (1 + 0.08 * (fleck - 0.5))[..., None]

    sides = (k > 2.4) * (k < 6.0)
    behind = ring > PREOPERCLE
    # Cheek: a bright golden bar between the eye and the edge of the preopercle.
    bar = np.exp(-((d - 0.362 - 0.04 * (y - 0.52)) / 0.026) ** 2) * step(0.415, 0.46, y) * step(0.640, 0.585, y)
    head = mix(head, (255, 226, 108), 0.80 * bar * ~behind)
    # Relief: the dark edge of the preopercle, light on the plates behind it.
    width = np.where(behind, (ring - PREOPERCLE) * 0.13, (PREOPERCLE - ring) * 0.082)       # about units from that edge
    head *= (1 - 0.12 * sides * ~behind * step(0.022, 0.0, width))[..., None]
    plates = noise(block(d) * 22 + 5, block(y) * 20, 4)
    head = mix(head, ramp(plates, [0.2, 0.5, 0.8], [(230, 190, 138), (250, 222, 184), (255, 248, 214)]), 0.62 * behind * sides * step(0.640, 0.575, y))
    head = mix(head, (255, 250, 236), 0.42 * sides * behind * step(0.010, 0.018, width) * step(0.050, 0.026, width) * step(0.640, 0.575, y))
    head = mix(head, (110, 86, 54), 0.56 * sides * behind * (width < 0.0095))
    seam, _ = paintkit.polyline_distance(d, y, [(0.425, 0.455), (0.480, 0.425), (0.545, 0.430)])
    head = mix(head, (168, 130, 100), 0.50 * (seam < 0.0050) * sides)
    # golden skin along the free edge of the gill cover
    head = mix(head, (238, 206, 120), 0.55 * (ring > GILL_RING - 0.13) * (k > 2.6) * (k < 6.6))
    head = mix(head, (126, 100, 62), 0.42 * (np.abs(ring - GILL_RING + 0.17) < 0.035) * (k > 2.8) * (k < 6.2))

    # The upper jaw: a long, straight, whitish band from the snout to behind the eye, under a dark fold.
    # It is drawn in whole rows of texels, which the layout has laid parallel to it.
    above = y - mouth(d)
    band = np.interp(d, [0.02, 0.06, 0.32, 0.350, 0.362], [0.024, 0.030, 0.030, 0.020, 0.0])
    lip = (above > -0.012) & (above < band) & (d > 0.012) & (d < 0.362)
    fold = ~lip & (above > 0) & (above < band + 0.0085) & (d < 0.340) & (d > 0.01)
    head = mix(head, (255, 253, 226), 0.96 * lip)
    head = mix(head, (66, 58, 32), 0.70 * fold)
    head = mix(head, (150, 100, 82), 0.85 * (above > -0.012) * (above < 0.0077) * (d > 0.012) * (d < 0.335))
    # a nostril in front of the eye
    return mix(head, (34, 30, 20), 0.80 * (np.abs(d - 0.128) < 0.0085) * (np.abs(y - 0.562) < 0.0085))


def paint_jaw(attrs):
    """Whitish lips, as conspicuous as the band above them."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.55, 2.0, 3.0], [(255, 255, 238), (255, 252, 224), (255, 246, 214), (255, 250, 228)])
    colour *= (1 + 0.04 * (noise(d * 20, k * 5, 6) - 0.5))[..., None]
    return colour


def paint_eye(attrs):
    """A silver-yellow iris, darker above, with a thin bright ring around a black pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.4, 0.1, 0.55, 0.95], [(255, 250, 214), (255, 243, 178), (250, 226, 130), (216, 188, 92), (150, 128, 62)])
    colour = mix(colour, (120, 104, 56), 0.35 * step(0.84, 0.96, radius))
    colour = np.where(((radius > 0.50) & (radius < 0.61))[..., None], (255, 250, 206), colour)
    colour = np.where((radius <= 0.50)[..., None], (10, 11, 14), colour)
    colour = np.where((radius > 0.95)[..., None], (54, 46, 28), colour)
    rim = ramp(b / EYE["radius"], [-1.2, -0.4, 0.4, 1.2], [(150, 138, 90), (118, 108, 64), (96, 88, 48), (84, 76, 40)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.013), np.abs(b - 0.015)) < 0.0055)[..., None], (250, 250, 244), colour)


THIN = 0.0042   # half the thickness of a drawn ray


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def paint_dorsal(m):
    """Dusky olive-yellow with darker rays, brighter towards the edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(134, 116, 54), (182, 158, 70), (222, 192, 82), (228, 198, 92)])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 7) - 0.5))[..., None]
    colour = mix(colour, (84, 72, 36), 0.58 * (m.ray < THIN) * step(1.05, 0.7, m.along))
    return np.where(((m.ray < 0.0078) & (m.cell + m.across < 1.5) & (m.along <= 1.0))[..., None], (112, 98, 48), colour), cut(m, 0.05)


def paint_adipose(m):
    """Olive, fleshy, without rays, with an orange edge."""
    rim, _ = paintkit.polyline_distance(m.p, m.q, [tuple(tip) for tip in m.tips])
    colour = ramp(rim, [0.010, 0.017, 0.040, 0.070], [(255, 166, 56), (228, 184, 92), (194, 170, 90), (142, 126, 64)])
    outline = [*m.tips, (ADIPOSE_END, m.tips[-1][1] - 0.04), (ADIPOSE_START, m.tips[0][1] - 0.04)]
    inside = np.zeros(m.p.shape, bool)
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        if ay != by:
            inside ^= ((ay > m.q) != (by > m.q)) & (m.p < ax + (m.q - ay) * (bx - ax) / (by - ay))
    return colour, inside


def paint_anal(m):
    """Yellow-orange, olive at its root."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(222, 200, 128), (246, 194, 84), (252, 184, 58), (250, 190, 78)])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (188, 122, 38), 0.42 * (m.ray < THIN) * step(0.06, 0.2, m.along))
    return np.where(((m.ray < 0.0070) & (m.cell + m.across < 0.6) & (m.along <= 1.0))[..., None], (255, 218, 132), colour), cut(m)


def paint_paired(seed, root):
    """Pectoral and pelvic fins: yellow, orange at the root."""
    def painter(m):
        colour = ramp(m.along, [0.0, 0.20, 0.5, 1.0], [root, (236, 178, 74), (242, 200, 86), (240, 208, 112)])
        colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5) - 0.08 * step(0.10, 0.0, m.along))[..., None]
        colour = mix(colour, (178, 122, 44), 0.40 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        colour = np.where(((m.ray < 0.0085) & (m.cell + m.across < 0.5) & (m.along <= 1.0) & (m.inside | (m.q > 0)))[..., None], (222, 164, 66), colour)
        # The sheet faces upwards and gets full light, unlike the flank beside it.
        return 0.88 * colour, cut(m)
    return painter


def paint_caudal(m):
    """Orange-yellow in the middle and olive towards the front edges and the tips."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 0.90, 1.0], [(240, 188, 76), (255, 208, 66), (255, 214, 78), (236, 202, 86), (196, 168, 80)])
    outer = np.abs(m.position * 2 - 1)
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.20 * (m.ray < THIN) * step(0.10, 0.3, m.along))[..., None]
    return mix(colour, (150, 132, 60), 0.60 * step(0.88, 0.98, outer)), cut(m, 0.0)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 146, 136)), ("gills", (112, 74, 52)), ("chin", (190, 184, 162))):      # the front of the jaw gets more light than its sides
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True

    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.62 + 0.34 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal,
                "pelvic": paint_paired(12, (240, 190, 140)), "pectoral": paint_paired(14, (214, 116, 62))}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        place.p, place.q, place.tips = attrs[..., 0], attrs[..., 1], [tuple(tip) for tip in parts[name].rays[:, 1]]
        fin_colour, fin_alpha = painter(place)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Holding its place in the current, never quite still: the pectoral fins scull in turn, the tail sways.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.6, 50), ("tail", 4.2, 100), ("caudal_fin", 6.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 13 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising against the current: two strong even beats a second with the rear half, while the head stays calm.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 7.0, 45), ("tail", 11.5, 100), ("caudal_fin", 14.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 4))
    fold_dorsal(swim, 8, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 11.5, 45), ("tail", 17.0, 100), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 13, sign * 8))
    fold_dorsal(dart, 32, 0.03)
    dart.hold("anal_fin", "position", (0, 0.03, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.31 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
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
    faces = model.faces()
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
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
