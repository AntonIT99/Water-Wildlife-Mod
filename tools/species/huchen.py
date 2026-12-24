"""Huchen or Danube salmon (Hucho hucho), the long, round hunter of the Danube's rivers: model, texture and animations.

    python tools/species/huchen.py            writes the three asset files
    python tools/species/huchen.py --layout   writes a texture that shows the layout instead

An adult of 90 cm total length at real size, 14.4 units from the chin to the tips of the tail. It is drawn in
sixteenths of its length and brought to size at the end by `to_size`. Lengths below are `d`, sixteenths behind the
foremost point; heights are `y`. Outline and fins are measured on photographs of fish from the side: head 23 % of the
total length, greatest depth 14.6 %, nearly as wide as deep, tail stalk 6 %, eye at 7 %, corner of the mouth at 11 %,
behind the eye, dorsal fin from 46 to 56 %, pelvic fins at 54 %, anal fin from 70 to 77 %, adipose fin from 72 to 78 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "huchen"
WIDTH, HEIGHT = 512, 256
DENSITY = 29        # texels per unit: a texel is about 2 mm of fish
EYE_DENSITY = 60
FAR_STEP = 4        # the picture seen from afar holds one texel for so many of these, each way
LENGTH = 16.0       # the units it is drawn in; the real fish is SIZE times as large
SIZE = 14.4 / LENGTH
LOWER = 0.07        # and stands so much lower, so that the belly is near the ground


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. A long tube, nearly as wide as
# deep, that keeps its girth from the shoulder to the dorsal fin.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.70, 2.290, 0.440, 0.890),
    (3.62, 2.480, 0.360, 0.965),
    (5.00, 2.600, 0.310, 1.010),
    (6.40, 2.635, 0.300, 1.020),
    (7.60, 2.625, 0.310, 1.000),
    (8.80, 2.550, 0.370, 0.930),
    (9.50, 2.475, 0.435, 0.870),
    (11.00, 2.235, 0.665, 0.690),
    (12.60, 1.985, 0.935, 0.465),
    (13.40, 1.945, 0.985, 0.360),
    (14.00, 1.965, 0.965, 0.250),
    (14.60, 1.965, 0.965, 0.150),
])
JOINTS = (9.50, 12.60, 14.00)     # body | rear | tail | caudal fin
AXIS = 1.465                      # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.37, 0.026), (0.69, 0.118), (0.905, 0.275), (1.00, 0.50), (0.935, 0.710), (0.700, 0.880), (0.36, 0.974)]
TAIL_SHAPE = [(0.40, 0.034), (0.72, 0.135), (0.92, 0.290), (1.00, 0.50), (0.92, 0.710), (0.700, 0.870), (0.38, 0.966)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Points 0 to 2 are the flat crown,
# point 3 is the edge of the skull over the eye; between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    # tip of the snout: the head is flat and broad, the snout blunt, the chin a little ahead of it
    [(0.050, 0.000, 1.560), (0.060, 0.160, 1.554), (0.082, 0.285, 1.528), (0.114, 0.352, 1.470), (0.142, 0.376, 1.395), (0.150, 0.360, 1.312),
     (0.135, 0.245, 1.310), (0.110, 0.115, 1.310), (0.100, 0.000, 1.310)],
    [(0.330, 0.000, 1.712), (0.332, 0.226, 1.706), (0.338, 0.388, 1.676), (0.346, 0.478, 1.604), (0.350, 0.520, 1.430), (0.350, 0.504, 1.272),
     (0.350, 0.405, 1.284), (0.350, 0.220, 1.360), (0.350, 0.000, 1.388)],
    # front and rear edge of the eye
    [(0.810, 0.000, 1.862), (0.810, 0.272, 1.856), (0.810, 0.470, 1.828), (0.812, 0.578, 1.762), (0.820, 0.672, 1.345), (0.820, 0.656, 1.168),
     (0.820, 0.550, 1.190), (0.820, 0.310, 1.306), (0.820, 0.000, 1.352)],
    [(1.380, 0.000, 1.986), (1.380, 0.304, 1.980), (1.380, 0.532, 1.948), (1.382, 0.656, 1.872), (1.380, 0.776, 1.330), (1.380, 0.756, 1.046),
     (1.380, 0.648, 1.070), (1.380, 0.364, 1.190), (1.380, 0.000, 1.236)],
    # corner of the mouth, behind the eye; the last points are the lower jaw
    [(1.720, 0.000, 2.058), (1.720, 0.324, 2.051), (1.720, 0.566, 2.014), (1.722, 0.708, 1.924), (1.730, 0.836, 1.330), (1.740, 0.812, 0.936),
     (1.740, 0.690, 0.672), (1.740, 0.388, 0.540), (1.740, 0.000, 0.512)],
    # edge of the preopercle, sweeping forward to the throat
    [(2.560, 0.000, 2.246), (2.560, 0.356, 2.238), (2.590, 0.630, 2.186), (2.660, 0.804, 2.056), (2.770, 0.930, 1.490), (2.730, 0.910, 0.990),
     (2.530, 0.780, 0.650), (2.320, 0.428, 0.472), (2.240, 0.000, 0.446)],
    # rear edge of the gill cover
    [(3.290, 0.000, 2.420), (3.300, 0.370, 2.410), (3.390, 0.675, 2.338), (3.560, 0.870, 2.166), (3.780, 1.000, 1.505), (3.690, 0.975, 0.985),
     (3.350, 0.824, 0.606), (2.960, 0.434, 0.410), (2.840, 0.000, 0.386)],
]
STEP = (0.0, 0.0, 0.024, 0.056, 0.076, 0.070, 0.044, 0.012, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.150, 0.350, 0.820, 1.380, 1.740]     # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [1.312, 1.272, 1.168, 1.046, 0.936])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.012, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.09, 0.20, 0.32, 0.42, 0.46, 0.42, 0.32, 0.20, 0.09)
    return [
        *head,
        shoulder,
        section([4.90, 4.90, 4.94, 5.02, 5.10, 5.02, 4.84, 4.66, 4.60], BODY_SHAPE),
        section(6.30, BODY_SHAPE),
        section(7.90, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(11.00, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 5, 6, 11, 13, 14
EYE = dict(d=1.095, y=1.588, radius=0.186)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (430, 2), "dorsal": (2, 132), "anal": (2, 184), "pectoral": (90, 132), "pelvic": (90, 196),
          "adipose": (178, 132), "jaw": (164, 160), "maxilla": (164, 204), "teeth": (164, 236), "eye": (232, 132), "mouth": (268, 132), "gills": (268, 142),
          "far_skin": (290, 132), "far_caudal": (420, 132), "far_dorsal": (420, 164), "far_anal": (450, 164), "far_pectoral": (420, 186), "far_pelvic": (450, 186)}
# Fins with a coarse picture of their own: from afar their rays would flicker.
COARSE_FINS = {"caudal": ["caudal_fin"], "dorsal": ["dorsal_fin_1"], "anal": ["anal_fin"],
               "pectoral": ["pectoral_right", "pectoral_left"], "pelvic": ["pelvic_right", "pelvic_left"]}
PATCH = 6           # side of the plain patch for the gill slit
MOUTH_DEPTH = 16    # texels from the lips to the throat

DORSAL_START, DORSAL_END = 7.35, 9.02
ANAL_START, ANAL_END = 11.25, 12.34
ADIPOSE_START, ADIPOSE_END = 11.56, 12.44


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three unbranched rays lean on each other in front. The corners are rounded, the hind edge falls steeply.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.11], np.linspace(DORSAL_START + 0.24, DORSAL_END, 11)])
    dorsal = lean(bases, [0.46, 0.94, 1.30, 1.41, 1.41, 1.36, 1.28, 1.19, 1.09, 0.99, 0.89, 0.79, 0.67],
                  np.interp(np.arange(13), [0, 2, 12], [38, 40, 55]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.09], np.linspace(ANAL_START + 0.18, ANAL_END, 9)])
    anal = lean(bases, [0.50, 0.92, 1.28, 1.40, 1.36, 1.25, 1.12, 0.98, 0.84, 0.70, 0.56],
                np.interp(np.arange(11), [0, 2, 10], [46, 51, 60]), down=True)
    # The adipose fin: a fleshy lobe, very large in this fish, that hangs over well behind its foot.
    foot = lambda d: (d, float(top(d)))
    over = lambda d, height: (d, float(top(min(d, 12.6))) + height)
    adipose = [(foot(ADIPOSE_START), over(11.84, 0.29)), (foot(11.74), over(12.14, 0.50)), (foot(11.92), over(12.50, 0.60)),
               (foot(12.10), over(12.84, 0.58)), (foot(12.27), over(13.02, 0.43)), (foot(ADIPOSE_END), over(12.92, 0.23))]

    # Tail fin: broad and only moderately forked.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    stops = [0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]
    far = np.interp(share, stops, [15.44, 15.51, 15.67, 15.86, 15.95, LENGTH, 15.95, 15.62])
    wide = np.interp(share, stops, [0, 0.27, 0.56, 0.86, 1.01, 1.16, 1.31, 1.385])
    caudal = [((14.07 + 0.14 * (1 - s), AXIS + 0.52 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.82, 1.16, 1.54, 1.86, 2.08, 2.12, 2.00])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-29, -11, 3]))
        base = np.array([0.05 * t, 0.17 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.76, 1.12, 1.36, 1.50, 1.53, 1.44])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -9, 9]))
        pelvic.append(((0.0, 0.15 * t), (length * np.cos(angle), 0.15 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 3, 7, 12], pad=0.05, embed=0.14),
        "anal": Fin(anal, [0, 3, 10], pad=0.05, embed=0.14),
        "adipose": Fin(adipose, [0, 2, 3, 5], pad=0.05, embed=0.12),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], pad=0.05, embed=0.26),
        "pectoral": Fin(pectoral, [0, 4, 12], pad=0.05, embed=0.26),
        "pelvic": Fin(pelvic, [0, 3, 9], pad=0.05, embed=0.17),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.730, 0.770, z(3.640)])
PECTORAL_ALONG = unit([0.44, -0.17, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.420, 0.490, z(8.620)])
PELVIC_ALONG = unit([0.35, -0.17, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.76, -0.62, 0]), PELVIC_ALONG))

# The lower jaw: a trough as long as the upper jaw. At each place of JAW_LINE the middle of the floor, the lip, the
# side, the chin beside the middle and its middle: half width, height.
JAW = [
    [(0.000, 1.314), (0.330, 1.314), (0.310, 1.180), (0.180, 1.076), (0.000, 1.050)],
    [(0.000, 1.140), (0.488, 1.284), (0.456, 1.084), (0.256, 0.958), (0.000, 0.928)],
    [(0.000, 0.990), (0.642, 1.184), (0.598, 0.938), (0.338, 0.786), (0.000, 0.756)],
    [(0.000, 0.840), (0.742, 1.062), (0.686, 0.796), (0.386, 0.644), (0.000, 0.614)],
    [(0.000, 0.740), (0.812, 0.920), (0.716, 0.662), (0.402, 0.528), (0.000, 0.500)],
]
JAW_PIVOT = np.array([0.0, 0.916, z(1.710)])
GAPE = 35   # degrees of a wide strike

# The maxilla, the plate over the edge of the mouth, broadest at its rounded end behind the eye: upper edge, lower
# edge, how far it stands out.
MAXILLA = [((0.440, 1.352), (0.420, 1.256), 0.006), ((0.960, 1.270), (0.900, 1.146), 0.030), ((1.460, 1.140), (1.380, 1.030), 0.046), ((1.880, 0.985), (1.780, 0.862), 0.034)]
TEETH = (1.60, 0.11)        # length along the jaw and height of the row of teeth


def unrolled(points, density):
    """The skin with its place on the texture. The slope of the mouth is taken out there, so that the
    line where the jaws meet runs along a row of texels."""
    loft = Loft(points, density, anchor=WIDEST)
    for flat in loft.flat[:CORNER_RING]:
        flat[:, 1] += loft.flat[CORNER_RING][LIP, 1] - flat[LIP, 1]
    return loft


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, GILL_RING), range(0, 7), sides=(1,)):
        for corners in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[i] for i in corners])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), y, 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(5.60)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = unrolled(rings(), DENSITY)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def gills():
        x, y = LAYOUT["gills"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def inside_mouth(points):
        """The lining of the mouth: lip-coloured where the chin reaches beyond the snout, then pale, dark in the throat."""
        x, y = LAYOUT["mouth"]
        return [(x + 1 + np.clip((p[2] + LENGTH / 2 - 0.1) / 1.6, 0, 1) * (MOUTH_DEPTH - 2), y + 1.5 + 3 * (i in (1, 2))) for i, p in enumerate(points)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:     # palate and back of the mouth
            mesh.add(points, inside_mouth(points if i < CORNER_RING - 1 or k > LIP else points - np.array([0, 0, 0.9])), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, gills(), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 8]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (1.5, -0.6 * (j >= LIP)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It continues the skin in front of it, turned inwards by about as much as the joint bends in flight, so that
    # it lies level with that skin just when it shows and catches the same light.
    for index, mesh, reach, inset in ((FIRST_REAR, rear, 0.42, 0.070), (FIRST_TAIL, tail, 0.30, 0.062), (FIRST_CAUDAL, caudal, 0.20, 0.050)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        ahead = ring + (loft.rings[index - 1] - ring) * reach / (ring[0, 2] - loft.rings[index - 1][0, 2])
        front = (ahead - centre) * (1 - inset / ahead[:, 0].max(), 0.975, 1) + centre
        sleeve = Loft([front, ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open.
    at = [0.085, 0.315, 0.800, 1.360, 1.810]
    jaw_rings = [np.array([(x, y, z(d)) for x, y in ring]) for d, ring in zip(at, JAW)]
    for ring in jaw_rings[:2]:      # round when seen from above
        ring[:, 2] -= (0.085 if ring is jaw_rings[0] else 0.05) * (1 - ring[:, 0] / ring[1, 0])
    chin = Loft(jaw_rings, DENSITY, anchor=1)
    for flat in chin.flat:
        flat[:, 1] -= flat[1, 1]
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, inside_mouth(points), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([ring[1, 1] for ring in jaw_rings[i:i + 2]])) - 0.05, float(np.mean([p[2] for p in points])))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([jaw_rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1.0, 0.3) for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*jaw_rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 3)
    lip = np.array([0.690, float(mouth(1.20)) + 0.02, z(1.200)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.590, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        points = [p * (side, 1, 1) for p in (np.array([0.755, 0.906, z(1.730)]), lip, folded)]
        jaw.add(points, inside_mouth(points), outward=(side, 0, 0), island="mouth")

    # Teeth: a row inside each lip, hidden while the mouth is shut.
    teeth_corner = np.array(LAYOUT["teeth"], float) + 1
    rows = ((body, [(0.200, 0.000, 1.345), (0.380, 0.415, 1.298), (0.830, 0.570, 1.198), (1.340, 0.670, 1.080)], (0.0, -0.90, 0.25)),
            (jaw, [(0.190, 0.000, 1.210), (0.380, 0.385, 1.204), (0.850, 0.550, 1.122), (1.320, 0.655, 1.010)], (0.0, 0.95, 0.18)))
    for mesh, foot, stand in rows:
        foot = np.array([(x, y, z(d)) for d, x, y in foot])
        way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))])
        for i in range(len(foot) - (1 if mesh is body else 2)):   # the hindmost ones below stay in the shade
            corners = [(foot[i], way[i], 0.0), (foot[i + 1], way[i + 1], 0.0), (foot[i + 1] + TEETH[1] * unit(stand), way[i + 1], TEETH[1]), (foot[i] + TEETH[1] * unit(stand), way[i], TEETH[1])]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p, _, _ in corners], [teeth_corner + DENSITY * np.array([a, TEETH[1] - b]) for _, a, b in corners],
                         outward=(side, 0, -1), island="teeth", attrs=[(a, b) for _, a, b in corners], mirrored=side < 0 or mesh is jaw)

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(place, out):
        d, y = place
        return np.array([wall(loft, d, y) + out, y, z(d)]), plate_corner + np.array([d - MAXILLA[0][1][0], MAXILLA[0][0][1] - y]) * DENSITY, (d, y)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.09, 0, 0), p[1], p[2])
    plates = [([upper[i], upper[i + 1], lower[i + 1], lower[i]], (1, 0, 0)) for i in range(3)]
    plates += [([upper[i], upper[i + 1], sunk(upper[i + 1]), sunk(upper[i])], (0.2, 1, 0)) for i in (1, 2)]
    plates += [([upper[3], lower[3], sunk(lower[3]), sunk(upper[3])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward in plates:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "rear"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # Spots and rays are finer than a screen pixel from afar and would flicker there. The simple skin and
    # these fins therefore show a coarse picture of their own.
    small = unrolled(rings(), DENSITY / FAR_STEP)
    model.add_far(small, np.array(LAYOUT["far_skin"]) - small.bounds()[0],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(small.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("adipose",), without=("jaw",), tolerance=0.0085)
    for bone in ("body", "rear", "tail", "caudal_fin"):
        for face in model.far[bone].faces:
            face.island = "far_skin" if face.island == "skin" else face.island
    for name, bones in COARSE_FINS.items():
        for bone in bones:
            far = model.far.setdefault(bone, Mesh())
            for face in model.mesh(bone).faces:
                if face.island == name:
                    uvs = [tuple((np.array(uv) - LAYOUT[name]) / FAR_STEP + LAYOUT[f"far_{name}"]) for uv in face.uvs]
                    far.faces.append(Face(face.points, uvs, island=f"far_{name}", mirrored=True))
    to_size(model)
    return model, parts


def to_size(model):
    """Brings the finished fish from the units it is drawn in to its real size."""
    move = lambda p: (p[0] * SIZE, p[1] * SIZE - LOWER, p[2] * SIZE)
    # A face can belong to the near and the far version alike.
    every = {id(face): face for face in all_faces(model)}
    for face in every.values():
        face.points = [move(p) for p in face.points]
    for bone in model.bones.values():
        bone.pivot = move(bone.pivot)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 3), (3, 3), (3, 4), (2, 4))])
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

    foot, rim, dome = circle(SOCKET, -0.022), circle(EYE_RIM, 0.030), circle(0.66, 0.068)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.07)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the middle of the belly (1). Painted much lighter than the living fish looks,
# because a flank that faces east or west shows only half of it.
GIRTH = [0.00, 0.10, 0.22, 0.34, 0.46, 0.58, 0.70, 0.82, 1.00]
FRONT = [(90, 80, 56), (100, 87, 61), (130, 107, 77), (168, 136, 102), (194, 160, 126), (210, 180, 150), (226, 206, 182), (240, 228, 210), (246, 238, 224)]
HIND = [(102, 70, 50), (116, 77, 55), (150, 95, 69), (186, 114, 85), (204, 130, 100), (212, 148, 120), (222, 176, 152), (238, 208, 190), (245, 224, 210)]   # redder towards the tail
DARK = (44, 40, 34)
LATERAL_LINE = ([3.75, 6.00, 9.50, 12.60, 14.30], [1.680, 1.620, 1.545, 1.470, 1.465])
# Shapes of the spots: small crosses, crescents and hooks; the last four, plain dots, are those of the head.
STAMPS = [["2.2", ".2.", "2.2"], ["12", "2.", "21"], ["21", ".2", "12"], ["22", ".2"], ["2.2", "121"], ["2.", "22"], ["2", "2"], [".2", "21"],
          ["22", "22"], ["121", "222", "121"], ["22", "22"], ["12", "22"]]
HEAD_STAMPS = 4


def strewn(mask, x, d, y, t):
    """Where the spots lie: (column, row, shape, strength), never nearer to each other than a distance that
    varies little, so that they are spread evenly but not in rows."""
    placed = []
    chance = lambda i, seed: float(paintkit.cell_random(i, 0, seed))
    x0, x1 = np.nonzero(mask.any(axis=0))[0][[0, -1]]
    y1 = np.nonzero(mask.any(axis=1))[0][-1]
    for i in range(16000):
        px, py = int(x0 + chance(i, 41) * (x1 - x0)), int(chance(i, 42) * y1)
        # A spot across a joint would tear when the fish bends, and one just before it would show twice.
        if not mask[py, px] or any(-0.42 < d[py, px] - joint < 0.12 for joint in JOINTS) or x[py, px] < 0.10:
            continue
        at, girth = d[py, px], t[py, px]
        if not (1.45 if girth < 0.3 else 1.95) < at < 13.70:
            continue
        head = at < np.interp(girth, [0.0, 0.3, 0.5, 0.8], [3.42, 3.67, 3.90, 3.45])
        line = float(np.interp(at, *LATERAL_LINE))
        # Dense above the lateral line, a few below it in front, hardly any there behind.
        below = line - y[py, px]
        if below > (0.42 if head else np.interp(at, [4, 8, 11], [0.50, 0.32, 0.12])) or below > 0 and chance(i, 47) > 0.40:
            continue
        gap = (5.4 if head else np.interp(at, [4.0, 7.0, 11.0, 13.8], [5.4, 5.8, 6.6, 8.0])) + 2.6 * chance(i, 44) + 3.0 * (below > 0)
        if all(np.hypot(px - column, py - row) > gap for column, row, _, _ in placed):
            shapes = (len(STAMPS) - HEAD_STAMPS, HEAD_STAMPS) if head else (0, len(STAMPS) - HEAD_STAMPS)
            placed.append((px, py, shapes[0] + int(chance(i, 43) * shapes[1]), np.interp(at, [4, 10, 13.8], [1.0, 0.95, 0.80]) * (0.85 if head else 1.0) * (0.75 if below > 0.1 else 1.0)))
    return placed


def paint_spots(colour, spots, coarse):
    share = np.zeros((HEIGHT, WIDTH))
    for px, py, shape, strength in spots:
        for row, line in enumerate(STAMPS[shape]):
            for column, mark in enumerate(line):
                if mark != ".":
                    share[py + row - 1, px + column - 1] = strength * (0.86 if mark == "2" else 0.42)
    return mix(colour, DARK, share * (0.85 if coarse else 1.0))


def paint_skin(mask, attrs, spots, coarse=False):
    y, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    wavy = t + 0.05 * (noise(d * 0.9, t * 6, 21) - 0.5)
    red = step(3.6, 11.0, d + 1.2 * (noise(d * 0.7, t * 4, 22) - 0.5)) * 0.92
    colour = mix(ramp(wavy, GIRTH, FRONT), ramp(wavy, GIRTH, HIND), red)
    # The scales are small: a fine grain in staggered rows, no more.
    line = ys // 2
    grain = paintkit.cell_random((xs + line % 2) // 2, line, 23) - 0.5
    colour *= (1 + 0.075 * grain * step(0.05, 0.20, t) * step(1.0, 0.7, t) + 0.06 * (noise(d * 2.1, t * 9, 1) - 0.5))[..., None]
    colour *= (1 - 0.09 * (np.abs(y - np.interp(d, *LATERAL_LINE)) < 0.018) * (d > 4.0) * (k > 2.5))[..., None]

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 1.0], [0.90, 0.95, 1.0, 1.03, 1.03, 1.0, 0.99])[..., None]
    # The flesh runs out into the reddish brown of the fin.
    colour = mix(colour, ramp(t, [0.0, 0.2, 0.5, 1.0], [(122, 80, 58), (148, 93, 70), (184, 118, 92), (200, 144, 118)]), 0.95 * step(11.9, 14.2, d) ** 1.6)
    colour *= (1 - 0.05 * (ring > FIRST_CAUDAL))[..., None]     # it turns towards the light where it ends
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)
    colour = paint_spots(colour, spots, coarse)
    # shadow behind the gill cover
    return colour * (1 - 0.38 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.8) * (k < 7.0))[..., None]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Olive, unlike the coppery body: a dark crown, a greenish gold cheek, a grey gill cover, a pale throat."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 3.5, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.4, 5.0, 5.6, 6.3, 8.0],
                [(84, 78, 52), (90, 84, 56), (104, 97, 65), (122, 114, 77), (148, 138, 95), (172, 160, 114), (192, 180, 138), (208, 198, 162), (226, 217, 192), (240, 233, 216), (246, 240, 226)])
    head = mix(head, (112, 108, 72), 0.50 * step(0.70, 0.10, d) * step(0.3, 2.0, k))                             # the dusky snout
    head = mix(head, (206, 192, 126), 0.50 * np.exp(-((d - 2.15) / 0.36) ** 2 - ((y - 1.40) / 0.34) ** 2))       # the gold of the cheek
    head = mix(head, (150, 142, 122), 0.55 * (ring > PREOPERCLE) * np.exp(-((d - 3.22) / 0.40) ** 2 - ((y - 1.45) / 0.45) ** 2))   # the greyer gill cover
    head *= (1 + 0.10 * (fleck - 0.5))[..., None]

    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    behind = ring > PREOPERCLE
    width = np.where(behind, ring - PREOPERCLE, (PREOPERCLE - ring) * 0.95)      # about units from that edge
    sides = (k > 2.4) * (k < 7.2)
    head *= (1 - 0.16 * sides * ~behind * step(0.20, 0.0, width))[..., None]
    head = mix(head, (232, 224, 190), 0.36 * sides * behind * step(0.035, 0.075, width) * step(0.24, 0.10, width))
    head = mix(head, (70, 64, 42), 0.58 * sides * behind * (width < 0.036))
    # the seam between the plates of the gill cover
    seam, _ = paintkit.polyline_distance(d, y, [(2.84, 0.97), (3.22, 0.80), (3.66, 0.91)])
    head = mix(head, (110, 100, 72), 0.45 * (seam < 0.022) * sides)
    # pale skin along the free edge of the gill cover
    head = mix(head, (226, 212, 186), 0.45 * (ring > GILL_RING - 0.065) * (k > 2.4) * (k < 7.2))
    head = mix(head, (74, 66, 46), 0.42 * (np.abs(ring - GILL_RING + 0.090) < 0.022) * (k > 2.6) * (k < 6.8))
    # a dark lip, and the shade under the jaw plate
    head = mix(head, (64, 54, 40), 0.72 * (d < 1.72) * (np.abs(y - mouth(d)) < 0.028))
    # and the crease above the jaw plate
    head = mix(head, (92, 84, 56), 0.50 * (np.abs(y - np.interp(d, [edge[0][0] for edge in MAXILLA], [edge[0][1] + 0.028 for edge in MAXILLA])) < 0.026) * (d > 0.75) * (d < 1.90) * (k > 3))
    # two nostrils in front of the eye
    for at in (0.62, 0.72):
        head = mix(head, (34, 32, 24), 0.80 * (np.abs(d - at) < 0.026) * (np.abs(y - 1.625) < 0.032))
    return head


def paint_maxilla(attrs):
    """Olive bronze, lit along its upper edge and dark where it ends."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper, lower = (np.interp(d, [edge[i][0] for edge in MAXILLA], [edge[i][1] for edge in MAXILLA]) for i in (0, 1))
    down = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(down, [0.0, 0.10, 0.22, 0.45, 0.75, 1.0], [(140, 132, 93), (166, 156, 111), (194, 183, 131), (184, 173, 122), (168, 157, 110), (142, 130, 91)])
    colour *= (1 + 0.10 * (noise(d * 9, down * 3, 8) - 0.5))[..., None]
    return mix(colour, (96, 86, 58), 0.30 * step(1.76, 1.86, d) + 0.35 * step(0.62, 0.44, d))


def paint_jaw(attrs):
    """Olive grey at the lip and the tip, white below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 1.9, 2.5, 4.0], [(150, 142, 104), (172, 164, 124), (206, 199, 168), (236, 230, 212), (246, 241, 228)])
    colour = mix(colour, (142, 136, 98), 0.62 * step(0.55, 0.15, d))
    colour *= (1 + 0.07 * (noise(d * 5, k * 4, 6) - 0.5))[..., None]
    colour *= (1 - 0.12 * step(0.40, 0.12, d))[..., None]      # its blunt front gets more light than its sides
    return mix(colour, (82, 70, 50), 0.50 * (k < 1.16))


def paint_eye(attrs):
    """A dusky iris with a thin silver-gold ring around a large black pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.2, 0.4, 0.95], [(150, 142, 112), (126, 120, 92), (96, 92, 70), (70, 68, 52)])
    colour = np.where(((radius > 0.50) & (radius < 0.66))[..., None], (232, 210, 150), colour)
    colour = np.where((radius <= 0.50)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.94)[..., None], (44, 42, 32), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(166, 156, 110), (142, 136, 96), (112, 108, 74), (90, 88, 62)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.050), np.abs(b - 0.055)) < 0.020)[..., None], (246, 246, 240), colour)


THIN = 0.0185   # half the thickness of a drawn ray


def cut(m, dip=0.015):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def paint_dorsal(m, coarse):
    """Brownish grey, amber where the light shines through, without any spots."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(158, 122, 90), (176, 144, 108), (176, 148, 116), (156, 130, 104)])
    colour *= (1 + 0.09 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, (112, 92, 70), 0.36 * (m.ray < THIN) * (m.cell >= 1))
    return mix(colour, (116, 96, 74), 0.45 * step(0.10, 0.03, m.position)), cut(m)


def paint_adipose(m, coarse):
    """Fleshy, without rays, amber brown with a dusky edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 0.85, 1.0], [(140, 88, 62), (176, 108, 72), (204, 128, 80), (190, 116, 76), (150, 92, 64)])
    return colour * (1 + 0.08 * (noise(m.position * 9, m.along * 4, 17) - 0.5))[..., None], m.inside & (m.along <= 1.0)


def paint_anal(m, coarse):
    """Reddish grey, dusky towards the tips."""
    colour = ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(222, 164, 136), (206, 146, 120), (184, 132, 112), (148, 112, 100)])
    colour *= (1 + 0.09 * (noise(m.position * 26, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (122, 82, 70), 0.36 * (m.ray < THIN) * step(0.06, 0.2, m.along))
    return mix(colour, (226, 200, 180), 0.45 * step(0.08, 0.03, m.position)), cut(m)


def paint_paired(seed, red, light=1.0):
    """Pectoral and pelvic fins: slate grey with a pale leading edge, the pelvic ones with a reddish tinge."""
    def painter(m, coarse):
        colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(176, 152, 124), (140, 130, 112), (114, 111, 102), (100, 98, 94)])
        colour = mix(colour, (204, 138, 112), red * step(0.05, 0.4, m.along))
        colour *= (1 + 0.09 * (noise(m.position * 26, m.along * 5, seed) - 0.5))[..., None]
        colour = mix(colour, (76, 74, 70), 0.26 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        return mix(colour, (206, 194, 174), 0.60 * step(0.09, 0.04, m.position)) * light, cut(m)
    return painter


def paint_caudal(m, coarse):
    """Coppery brown, redder in the lower lobe, dusky along the hind edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(188, 122, 96), (190, 120, 94), (180, 114, 92), (146, 98, 84)])
    place = m.position * 2 - 1      # -1 at the lower edge, 1 at the upper one
    colour = mix(colour, (176, 124, 92), 0.55 * step(-0.05, 0.75, place) * step(0.10, 0.45, m.along))
    colour *= (1 + 0.09 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour = mix(colour, (122, 70, 54), 0.34 * (m.ray < THIN) * step(0.12, 0.35, m.along))
    colour = mix(colour, (98, 66, 56), 0.42 * step(0.88, 0.97, m.along))
    return colour, cut(m, 0.0)


def averaged(colour, alpha, source, size):
    """A part of the texture reduced by FAR_STEP, painted texels only, and which texels hold enough of them."""
    x, y = source
    w, h = (int(np.ceil(s / FAR_STEP)) for s in size)
    small, share = np.zeros((h, w, 3)), np.zeros((h, w))
    for row in range(h):
        for column in range(w):
            box = np.s_[y + row * FAR_STEP:y + (row + 1) * FAR_STEP, x + column * FAR_STEP:x + (column + 1) * FAR_STEP]
            share[row, column] = alpha[box].mean()
            if share[row, column] > 0:
                small[row, column] = colour[box][alpha[box]].mean(axis=0)
    return small, share


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    spots = strewn(skin, skin_attrs[..., 0], skin_attrs[..., 2] + LENGTH / 2, skin_attrs[..., 1], skin_attrs[..., 5])
    colour[skin] = paint_skin(skin, skin_attrs, spots)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye), ("maxilla", paint_maxilla)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    x, y = LAYOUT["gills"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (96, 48, 40), True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + MOUTH_DEPTH] = ramp(np.linspace(0, 1, MOUTH_DEPTH), [0.0, 0.13, 0.20, 0.45, 0.8, 1.0], [(138, 126, 92), (148, 134, 102), (232, 200, 184), (222, 172, 158), (160, 98, 90), (96, 52, 50)])
    alpha[y:y + PATCH, x:x + MOUTH_DEPTH] = True

    ys, xs = np.nonzero(skin)
    x, y = LAYOUT["skin"]
    small, share = averaged(paint_skin(skin, skin_attrs, spots, coarse=True), skin, LAYOUT["skin"], (xs.max() + 1 - x, ys.max() + 1 - y))
    small, _ = paintkit.bleed(small, share > 0, 3)
    far = np.zeros_like(alpha)
    x, y = LAYOUT["far_skin"]
    h, w = share.shape
    far[y:y + h, x:x + w] = share > 0
    colour[y:y + h, x:x + w] = small
    alpha |= far

    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.66 + 0.32 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    # Teeth: small sharp points, a few texels apart.
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    along, up = attrs[..., 0] * DENSITY, attrs[..., 1] / TEETH[1]
    tooth = mask & (np.floor(along) % 3 < np.where(up < 0.5, 2, 1))
    colour[mask], alpha[mask] = (246, 240, 222), tooth[mask]
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "pelvic": paint_paired(12, 0.50, 0.95), "caudal": paint_caudal,
                "pectoral": paint_paired(14, 0.0)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_colour, fin_alpha = painter(place, False)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
        if name in COARSE_FINS:
            fin_colour, fin_alpha = painter(place, True)
            small, share = averaged(fin_colour, fin_alpha & mask, LAYOUT[name], parts[name].size(DENSITY))
            x, y = LAYOUT[f"far_{name}"]
            h, w = share.shape
            colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = small, share > 0.45
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink * SIZE, 0))


def animations():
    clips = {}

    # Holding its place in the current: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 42)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.2, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 12 * animkit.sine(phase, 2, l)), s * 8 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 2, l), 0, s * (-3 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (2.2 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.06 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: one and a half strong, slow beats a second, while the front stays calm.
    swim = animkit.Clip(0.66, 12)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 6.0, 45), ("tail", 10.5, 100), ("caudal_fin", 12.5, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 5, 0))
    fold_dorsal(swim, 6, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.5, 45), ("tail", 16.0, 100), ("caudal_fin", 18.5, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 21, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 14, sign * 6))
    fold_dorsal(dart, 32, 0.12)
    dart.hold("anal_fin", "position", (0, 0.12, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.3, 30)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.32 + 0.76 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (21 + 5 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


def all_faces(model):
    return model.faces() + [face for mesh in model.far.values() for face in mesh.faces]


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = all_faces(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = all_faces(model)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in all_faces(fish)}):
            every = np.concatenate([face.uvs for face in all_faces(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
